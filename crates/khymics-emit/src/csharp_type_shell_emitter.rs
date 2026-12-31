//! Port of `Khymics.Decompiler/Emit/CSharpTypeShellEmitter.cs`.
//!
//! Roslyn mapping (per the E1-B brief): the C# builds Roslyn syntax trees and the
//! rewriters at the bottom of the file transform them. In Rust the shell builds
//! member declarations as source text (the same text the Roslyn tree would produce
//! after `NormalizeWhitespace`), while method bodies are `khymics_cst::TokenStream`s
//! (produced by the E1-A statement emitter). The four Roslyn rewriters are
//! re-implemented over token streams:
//!
//! * `BackingFieldRenamer` — renames identifier tokens by text. C# only visits
//!   `IdentifierNameSyntax` nodes; a token stream cannot distinguish a declaration
//!   identifier from a use, so every identifier-shaped token whose text is a key is
//!   renamed. The backing field declaration itself is folded away before this runs
//!   and the sanitized backing name never coincides with a declared member name, so
//!   the difference is unobservable on generated code.
//! * `SharedSelfReferenceRewriter` — C# runs it at declaration level but only
//!   rewrites inside `Block` / arrow-clause / equals-value-clause subtrees. The
//!   token version tracks brace depth plus `=`/`=>` contexts at member level and
//!   only rewrites generic names in those contexts; signatures and field types are
//!   untouched, exactly as in C#.
//! * `InstanceTypeArguments` — rewrites generic-name type arguments. Token version
//!   matches `<...>` spans by angle-bracket balance over token texts and splits
//!   arguments at top-level commas; inner generics are rewritten before outer ones,
//!   mirroring `base.VisitGenericName`.
//! * `TypeParameterPlaceholders` — C# renames only identifiers in type-only context
//!   (`SyntaxFacts.IsInTypeOnlyContext`). The token version approximates type
//!   context by neighbouring tokens (after `<`, `,`, `(`, `.`, `::`, `typeof`, … or
//!   before `<`, `.`, `::`, `,`, `>`, `)`, `[`, `*`, `?`, `;`). The block-level
//!   guard (“a local/parameter already carries the placeholder name, leave the body
//!   alone”) is approximated by `var <placeholder>` detection.
//!
//! Statement-level helpers that pattern-match Roslyn statements
//! (`WithoutBaseCall`, `WithoutBaseFinalize`, `HasWovenAccessorBody`,
//! `IsDirectBackingReference`, `ContainsAwait`) are implemented over token
//! statement slices obtained by splitting at top-level `;` / balanced blocks.
//! `ContainsAwait` does not exclude awaits nested in lambdas (a tree walk can;
//! tokens approximate by scanning identifier tokens, which can only over-report
//! async and add a harmless `async` modifier).
//!
//! Post-passes from the C# `Emit` method:
//! * `CompilerGeneratedMembers.Mark/Prune` — ported at member-fragment level:
//!   marked members are kept only when a declared name is referenced by unmarked
//!   code (or by an already-kept marked member), iterated to a fixed point, as in
//!   C#. The C# ancestor-reachability rule is approximated by pruning each type's
//!   own member list; a pruned outer marked member takes its inner list with it.
//! * `CSharpUnsafeContexts.Mark` — ported heuristically over tokens (pointer type /
//!   cast / indirection / address-of / `->` / non-primitive `sizeof` / `fixed` /
//!   non-Span `stackalloc`); async members get statement runs wrapped in
//!   `unsafe { }` instead of the modifier (the full C# statement-wrapping,
//!   including the hoist-declared-locals refinement, is not reproduced).
//! * `CSharpShellUsings.Apply` — wired via `CSharpShellUsings` (see
//!   `CSharpTypeShellEmitter::emit`); usings are added and fully-qualified names
//!   collapse exactly as in C#.
//! * `CSharpInitializerSpacing.Collapse` / `CSharpRankSpacing.Tighten` — operate on
//!   `NormalizeWhitespace` output spacing; meaningless over a token stream (the
//!   sidecar re-normalizes), so they are no-ops here.
//! * `TightenConversionOperators` — same: token adjacency already has no space to
//!   remove; documented no-op.
//! * `CSharpRawByteArrays.Expand` — ported on the final string (it is a pure
//!   string pass in C# too).
//!
//! The C# constructor takes the frontend `CustomAttributeCatalog` directly; in
//! Rust the shell takes an optional [`IShellAttributeCatalog`] trait object
//! whose methods mirror every catalog query the C# makes (defaults reproduce
//! the C# `null` catalog). The emit-side implementation over the real
//! frontend catalog is `shell_attribute_catalog_adapter::ShellAttributeCatalogAdapter`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_cst::{Token, TokenStream, Trivia, TriviaKind};
use khymics_frontend::metadata::il2cpp_type_graph::Il2CppTypeNode;
use khymics_frontend::metadata::il2cpp_type_graph::{
    BY_REF_KIND, C_MOD_REQD, CLASS, GENERIC_INSTANCE, M_VAR, PTR, SZ_ARRAY, VALUE_TYPE, VAR,
};
use khymics_frontend::metadata::metadata_blob_reader::BlobValue;
use khymics_frontend::metadata::metadata_members::{
    DefinitionRange, MetadataEventMember, MetadataFieldMember, MetadataGenericParameter,
    MetadataMemberModel, MetadataMethodMember, MetadataParameterMember, MetadataPropertyMember,
    MetadataTypeMembers,
};
use khymics_frontend::metadata::metadata_type_naming::{MetadataTypeNaming, csharp_identifier};
use khymics_passes::semantics::compiler_generated_names::CompilerGeneratedNames;
use khymics_passes::semantics::display_class_lambda_folding::DisplayClassLambdaFolding;

use crate::csharp_operators::{CSharpOperatorKind, CSharpOperators};
use crate::csharp_shell_usings::CSharpShellUsings;
use crate::csharp_type_renderer::{concat_text, token_stream_from_text};
use crate::csharp_unsafe_contexts::CSharpUnsafeContexts;

/// 反编译出的方法体，连同它给形参起的名字——外壳的签名要照这些名字写。
/// <c>IsAsync</c>：体是从 async 状态机折回来的，没有 await 也要声明成 async。
///
/// C# `Body` is a Roslyn `BlockSyntax`; here it is the token stream producing the
/// same block text. `Initializer` is the constructor initializer (`: base(...)` /
/// `: this(...)`) including its leading colon token.
#[derive(Clone, Debug, Default)]
pub struct CSharpMethodBody {
    pub body: TokenStream,
    pub parameter_names: Vec<String>,
    pub initializer: Option<TokenStream>,
    pub is_async: bool,
    /// 构造器开头那段字段初始化（按出现顺序）。类型外壳按 metadata 决定是否写回字段声明。
    pub field_initializers: Vec<CSharpFieldInitializer>,
    /// 去掉 `FieldInitializers` 之后的构造器体（写回字段声明时用它）。
    pub without_field_initializers: Option<Box<CSharpMethodBody>>,
    /// 体是按泛型类型的哪个实例分析的：类型实参的写法（<c>uint, object, ulong</c>）。非泛型为空。
    pub instance_arguments: Vec<String>,
    /// `InstanceArguments` 的哪几位是共享的占位（按引用类型共享的 <c>object</c>、完全共享的占位类型）：这一位说的是「代码是共用的」，
    /// 不是那个形参的类型。每一位都是占位时这份体就是泛型定义本身，体里的类型已经按定义自己的形参写了。
    pub instance_shared: Vec<bool>,
}

impl CSharpMethodBody {
    pub fn new(body: TokenStream, parameter_names: Vec<String>) -> Self {
        Self {
            body,
            parameter_names,
            ..Default::default()
        }
    }
}

/// 字段初始化器：字段名、按字段类型写好的值、值是不是字面量（没有副作用，先后无关）。
/// C# `Value` is an `ExpressionSyntax`; here a token stream.
#[derive(Clone, Debug)]
pub struct CSharpFieldInitializer {
    pub field: String,
    pub value: TokenStream,
    pub pure: bool,
}

/// 一个类型发射时要用到的、按方法定义下标索引的反编译结果。
/// (C# nested record `CSharpTypeShellEmitter.Bodies`; Rust flattens it to a
/// module-level struct since Rust has no nested types.)
#[derive(Clone, Debug, Default)]
pub struct Bodies {
    pub emitted: HashMap<i32, CSharpMethodBody>,
    pub addresses: HashMap<i32, u64>,
    pub failures: HashMap<i32, String>,
}

impl Bodies {
    pub fn empty() -> Self {
        Self::default()
    }
}

/// `CustomAttributeReader.DecodedStructLayout` (the reader is not ported yet; these
/// are the decoded-fact shapes the shell emitter consumes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedStructLayout {
    pub layout_kind: i32,
    pub pack: i32,
    pub size: i32,
    pub char_set: i32,
}

/// `CustomAttributeReader.DecodedDllImport`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedDllImport {
    pub dll_name: String,
    pub entry_point: Option<String>,
    pub calling_convention: Option<i32>,
    pub char_set: Option<i32>,
    pub exact_spelling: bool,
    pub set_last_error: bool,
}

/// `CustomAttributeReader.DecodedFixedBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedFixedBuffer {
    pub element_type_index: i32,
    pub length: i32,
}

/// `CustomAttributeReader.CustomAttributeTypeRef`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CustomAttributeTypeRef {
    pub type_index: i32,
}

/// Every `CustomAttributeCatalog` query `CSharpTypeShellEmitter` makes, with
/// defaults that reproduce a `null` catalog in C#. Decimal constants are returned
/// as invariant-culture text (C# uses `decimal`; Rust has no decimal type here) —
/// the emitter appends the `m` suffix exactly like `CSharpConstants.Literal`.
pub trait IShellAttributeCatalog: Send + Sync {
    fn has_type_attribute(&self, _type_index: i32, _namespace: &str, _name: &str) -> bool {
        false
    }
    fn is_by_ref_like(&self, _type_index: i32) -> bool {
        false
    }
    fn is_read_only_struct(&self, _type_index: i32) -> bool {
        false
    }
    fn is_read_only_method(&self, _declaring_type_index: i32, _method_token: u32) -> bool {
        false
    }
    fn is_scoped_ref(&self, _declaring_type_index: i32, _parameter_token: u32) -> bool {
        false
    }
    fn is_required_member(&self, _declaring_type_index: i32, _member_token: u32) -> bool {
        false
    }
    fn is_serialize_field(&self, _declaring_type_index: i32, _field_token: u32) -> bool {
        false
    }
    fn is_serialize_reference(&self, _declaring_type_index: i32, _field_token: u32) -> bool {
        false
    }
    fn is_non_serialized(&self, _declaring_type_index: i32, _field_token: u32) -> bool {
        false
    }
    fn is_thread_static(&self, _declaring_type_index: i32, _field_token: u32) -> bool {
        false
    }
    fn is_sets_required_members(&self, _declaring_type_index: i32, _method_token: u32) -> bool {
        false
    }
    fn is_preserve_base_overrides(&self, _declaring_type_index: i32, _method_token: u32) -> bool {
        false
    }
    fn has_method_attribute(
        &self,
        _declaring_type_index: i32,
        _method_token: u32,
        _namespace: &str,
        _name: &str,
    ) -> bool {
        false
    }
    fn has_field_attribute(
        &self,
        _declaring_type_index: i32,
        _field_token: u32,
        _namespace: &str,
        _name: &str,
    ) -> bool {
        false
    }
    fn has_parameter_attribute(
        &self,
        _declaring_type_index: i32,
        _parameter_token: u32,
        _namespace: &str,
        _name: &str,
    ) -> bool {
        false
    }
    fn is_unmanaged_generic_parameter(
        &self,
        _declaring_type_index: i32,
        _generic_parameter_index: i32,
    ) -> bool {
        false
    }
    fn is_extension_method(&self, _declaring_type_index: i32, _method_token: u32) -> bool {
        false
    }
    fn is_param_array(&self, _declaring_type_index: i32, _parameter_token: u32) -> bool {
        false
    }
    fn is_param_collection(&self, _declaring_type_index: i32, _parameter_token: u32) -> bool {
        false
    }
    fn get_obsolete(
        &self,
        _declaring_type_index: i32,
        _member_token: u32,
    ) -> Option<(Option<String>, bool)> {
        None
    }
    fn get_indexer_name(&self, _declaring_type_index: i32, _property_token: u32) -> Option<String> {
        None
    }
    fn get_unmanaged_function_pointer_calling_convention(&self, _type_index: i32) -> Option<i32> {
        None
    }
    fn get_marshal_as_unmanaged_type(
        &self,
        _declaring_type_index: i32,
        _member_token: u32,
    ) -> Option<i32> {
        None
    }
    fn get_field_offset(&self, _declaring_type_index: i32, _field_token: u32) -> Option<i32> {
        None
    }
    fn get_decimal_constant(
        &self,
        _declaring_type_index: i32,
        _field_token: u32,
    ) -> Option<String> {
        None
    }
    fn get_parameter_decimal_constant(
        &self,
        _declaring_type_index: i32,
        _parameter_token: u32,
    ) -> Option<String> {
        None
    }
    fn get_inline_array_length(&self, _type_index: i32) -> Option<i32> {
        None
    }
    fn get_struct_layout(&self, _type_index: i32) -> Option<DecodedStructLayout> {
        None
    }
    fn get_fixed_buffer(
        &self,
        _declaring_type_index: i32,
        _field_token: u32,
    ) -> Option<DecodedFixedBuffer> {
        None
    }
    fn get_dll_import(
        &self,
        _declaring_type_index: i32,
        _method_token: u32,
    ) -> Option<DecodedDllImport> {
        None
    }
    fn get_async_method_builder(&self, _type_index: i32) -> Option<CustomAttributeTypeRef> {
        None
    }
    fn get_conditional_symbols(
        &self,
        _declaring_type_index: i32,
        _method_token: u32,
    ) -> Vec<String> {
        Vec::new()
    }
    /// `[DateTimeConstantAttribute(long)]` field ticks. Not queried by the C#
    /// shell emitter itself; exposed so session consumers share one adapter.
    fn get_datetime_constant_ticks(
        &self,
        _declaring_type_index: i32,
        _field_token: u32,
    ) -> Option<i64> {
        None
    }
    /// `[DateTimeConstantAttribute(long)]` parameter ticks (see above).
    fn get_parameter_datetime_constant_ticks(
        &self,
        _declaring_type_index: i32,
        _parameter_token: u32,
    ) -> Option<i64> {
        None
    }
    /// Per-image `[assembly: InternalsVisibleTo]` names (see above).
    fn get_internals_visible_to(&self) -> indexmap::IndexMap<i32, indexmap::IndexSet<String>> {
        indexmap::IndexMap::new()
    }
    /// Type-definition indices of `[Flags]` enums (see above).
    fn get_flags_enums(&self) -> indexmap::IndexSet<i32> {
        indexmap::IndexSet::new()
    }
}

// ECMA-335 type / field / method attribute bits used by the C# original.
const TYPE_VISIBILITY_MASK: i32 = 0x07;
const TYPE_NESTED_PUBLIC: i32 = 0x02;
const TYPE_NESTED_PRIVATE: i32 = 0x03;
const TYPE_NESTED_FAMILY: i32 = 0x04;
const TYPE_NESTED_ASSEMBLY: i32 = 0x05;
const TYPE_NESTED_FAM_AND_ASSEMBLY: i32 = 0x06;
const TYPE_NESTED_FAM_OR_ASSEMBLY: i32 = 0x07;
const TYPE_LAYOUT_MASK: i32 = 0x18;
const TYPE_SEQUENTIAL_LAYOUT: i32 = 0x08;
const TYPE_EXPLICIT_LAYOUT: i32 = 0x10;
const TYPE_INTERFACE: i32 = 0x20;
const TYPE_ABSTRACT: i32 = 0x80;
const TYPE_SEALED: i32 = 0x100;
const TYPE_SERIALIZABLE: i32 = 0x2000;
const TYPE_BEFORE_FIELD_INIT: u32 = 0x0010_0000;

const FIELD_ACCESS_MASK: i32 = 0x07;
const FIELD_STATIC: i32 = 0x10;
const FIELD_INIT_ONLY: i32 = 0x20;
const FIELD_LITERAL: i32 = 0x40;
const FIELD_NOT_SERIALIZED: i32 = 0x80;

const METHOD_ACCESS_MASK: i32 = 0x07;
const METHOD_STATIC: i32 = 0x10;
const METHOD_FINAL: i32 = 0x20;
const METHOD_VIRTUAL: i32 = 0x40;
const METHOD_NEW_SLOT: i32 = 0x100;
const METHOD_ABSTRACT: i32 = 0x400;
const METHOD_SPECIAL_NAME: i32 = 0x800;
const METHOD_PINVOKE: i32 = 0x2000;
/// <c>MethodImplAttributes.InternalCall</c>（ECMA-335 II.23.1.11）：方法体由运行时给（icall），源码里是 <c>extern</c>。
const METHOD_IMPL_INTERNAL_CALL: i32 = 0x1000;
const METHOD_PUBLIC: i32 = 0x06;
const METHOD_PRIVATE: i32 = 0x01;

const PARAMETER_IN: i32 = 0x01;
const PARAMETER_OUT: i32 = 0x02;

/// <c>Il2CppTypeEnum.IL2CPP_TYPE_OBJECT</c>：签名里的 <c>object</c>。
const OBJECT_KIND: i32 = 0x1C;
/// <c>Il2CppTypeEnum.IL2CPP_TYPE_VOID</c>：无返回值的签名类型。
const VOID_KIND: i32 = 0x01;

/// True when a member text is a nested type declaration (its own Declare pass
/// already ran prune + unsafe marking, so declare() must not re-run them).
fn is_nested_type_declaration(text: &str) -> bool {
    let head = text.split('{').next().unwrap_or(text);
    head.split_whitespace()
        .any(|word| matches!(word, "class" | "struct" | "interface" | "enum"))
}

/// A member declaration under construction: source text plus the
/// compiler-generated marking state (see file header on Mark/Prune).
struct Member {
    text: String,
    marked: bool,
    declared_names: Vec<String>,
}

impl Member {
    fn plain(text: String) -> Self {
        Self {
            text,
            marked: false,
            declared_names: Vec::new(),
        }
    }
    fn marked(text: String, declared_names: Vec<String>) -> Self {
        Self {
            text,
            marked: true,
            declared_names,
        }
    }
}

/// 按类型发射一份完整的 C#：类型声明 + metadata 里声明的每一个成员。
///
/// 这与"按方法发射"是两件事。一个方法反编译不出来，不等于它可以从类型里消失——那样产出的
/// <c>.cs</c> 看着像源码，其实少了一半成员，读的人无从知道少了什么。所以成员表由 metadata 定，
/// 方法体能反编译就填反编译的结果，不能就留一句 <c>throw new NotImplementedException()</c>，
/// 并在注释里写明它的地址与原因。
pub struct CSharpTypeShellEmitter<'m, 'g> {
    model: &'m MetadataMemberModel,
    naming: MetadataTypeNaming<'m, 'g>,
    attributes: Option<Arc<dyn IShellAttributeCatalog>>,
    block_scoped_namespaces: bool,
    declaring_types: HashMap<i32, i32>,
    usings: CSharpShellUsings,
}

impl<'m, 'g> CSharpTypeShellEmitter<'m, 'g> {
    pub fn new(model: &'m MetadataMemberModel, naming: MetadataTypeNaming<'m, 'g>) -> Self {
        Self::new_with(model, naming, None, false)
    }

    pub fn new_with(
        model: &'m MetadataMemberModel,
        naming: MetadataTypeNaming<'m, 'g>,
        attributes: Option<Arc<dyn IShellAttributeCatalog>>,
        block_scoped_namespaces: bool,
    ) -> Self {
        let declaring_types = model
            .declaring_types()
            .into_iter()
            .collect::<HashMap<i32, i32>>();
        let usings = CSharpShellUsings::new(model.clone(), Some(&naming));
        Self {
            model,
            naming,
            attributes,
            block_scoped_namespaces,
            declaring_types,
            usings,
        }
    }

    fn at(&self) -> Option<&dyn IShellAttributeCatalog> {
        self.attributes.as_deref()
    }

    pub fn emit(
        &self,
        type_index: i32,
        bodies: &Bodies,
        externally_referenced: Option<&HashSet<String>>,
    ) -> Result<String, String> {
        let Some(ty) = self.model.type_at(type_index) else {
            return Err(format!("typeDefinitions 里没有下标 {type_index}。"));
        };
        let ty = ty.clone();

        // C# order: Prune(Mark(...)) — Mark is folded into Member.marked during
        // construction and Prune runs per type (see file header).
        let mut declaration = self.declare(&ty, bodies, externally_referenced);

        if !ty.namespace.is_empty() {
            let escaped_namespace = ty
                .namespace
                .split('.')
                .map(|segment| csharp_identifier(segment, "Namespace"))
                .collect::<Vec<String>>()
                .join(".");
            declaration = if self.block_scoped_namespaces {
                format!("namespace {escaped_namespace} {{ {declaration} }}")
            } else {
                format!("namespace {escaped_namespace}; {declaration}")
            };
        }

        // 整个文件再统一排一次版，集合初始化器的复合项又被拆开：照方法体那边（CSharpEmitter）收回一行。
        // (Spacing passes are no-ops over a token stream; see file header.)
        // C# order: Tighten(Collapse(_usings.Apply(...))) — Apply runs first.
        let unit = token_stream_from_text(&declaration);
        let unit = self.usings.apply(unit, &ty.namespace);
        let unit = tighten_conversion_operators(unit);
        // C# Program.cs:2642 `SemanticNameSimplifier.Simplify(workTrees, ...)`:
        // strip redundant `global::` heads from the emitted unit before
        // rendering. (`simplify_all` -> `simplify` -> `simplify_stream`.)
        let mut simplified = [unit];
        crate::semantic_name_simplifier::SemanticNameSimplifier::simplify_all(
            &mut simplified,
            |_| {},
        );
        let unit = simplified.into_iter().next().unwrap_or_else(TokenStream::new);
        let header = format!(
            "// 类型外壳按 global-metadata 的成员表发射：{}（token 0x{:08X}）。方法体来自反编译；未反编译出的成员保留声明。",
            ty.full_name(),
            ty.token
        );
        Ok(format!(
            "{header}\n{}\n",
            CSharpRawByteArrays::expand(&crate::csharp_emitter::render_unit_text(&unit))
        ))
    }

    fn declare(
        &self,
        ty: &MetadataTypeMembers,
        bodies: &Bodies,
        externally_referenced: Option<&HashSet<String>>,
    ) -> String {
        let modifiers = self.type_modifiers(ty);
        if ty.is_enum() {
            return self.enumeration(ty, &modifiers);
        }
        if let Some(invoke) = self.delegate_invoke(ty) {
            let invoke = invoke.clone();
            return self.delegate(ty, &invoke, &modifiers);
        }

        let is_interface = (ty.flags as i32 & TYPE_INTERFACE) != 0;
        let backing = self.backing_fields(ty, bodies);
        let mut members = self.members(ty, bodies, is_interface, &backing);
        // C# order: Prune(Mark(members)) — Mark is folded into Member.marked
        // during construction; UnsafeContexts runs over the surviving members.
        // Nested type declarations are skipped here: their own Declare ran the
        // same passes over their own members.
        members = prune_marked_members(members, externally_referenced, &type_name_of(ty));
        for member in &mut members {
            if !is_nested_type_declaration(&member.text) {
                // `CSharpUnsafeContexts.Mark` (token form). The real
                // mark_member_tokens additionally hoists run-declared locals
                // in async unsafe runs — the previous local mirror skipped
                // that refinement; the delegation restores it.
                let stream = token_stream_from_text(&member.text);
                let marked = CSharpUnsafeContexts::mark_member_tokens(&stream.tokens);
                member.text = stream_to_source(&TokenStream { tokens: marked });
            }
        }

        let kind = if is_interface {
            "interface"
        } else if ty.is_value_type() {
            "struct"
        } else {
            "class"
        };
        let name = type_name_of(ty);
        let mut type_params = String::new();
        let mut constraints = String::new();
        let generics = self.naming.own_parameters(ty.index);
        if !generics.is_empty() {
            let records = self.naming.own_generic_parameters(ty.index);
            type_params = type_parameters_text(&generics, &records, is_interface);
            constraints = self.constraints(ty.index, &generics, &records);
        }
        let attributes_text = join_words(&self.type_attribute_lists(ty));
        let bases = self.base_list(ty);
        let base_text = if bases.is_empty() {
            String::new()
        } else {
            format!(" : {}", bases.join(", "))
        };
        let declaration = format!(
            "{attributes_text} {mods} {kind} {name}{type_params}{base_text} {constraints} {{ {body} }}",
            mods = modifiers.join(" "),
            body = members
                .iter()
                .map(|m| m.text.as_str())
                .collect::<Vec<_>>()
                .join(" ")
        );
        let declaration = declaration.trim().to_string();

        // Shared generic self-references in bodies/initializers become Owner<T>.
        let declaration = if !generics.is_empty() {
            let parameters: Vec<String> =
                generics.iter().map(|g| csharp_identifier(g, "T")).collect();
            let stream = token_stream_from_text(&declaration);
            let rewritten =
                shared_self_reference_rewriter(&stream, &name, &ty.namespace, &parameters);
            stream_to_source(&rewritten)
        } else {
            declaration
        };

        // 后备字段已经并进自动属性，别处（包括别的方法体里）对它的引用要一起改成属性名。
        if backing.is_empty() {
            return declaration;
        }
        let mut renames: HashMap<String, String> = HashMap::new();
        for (field_name, property_name) in &backing {
            renames
                .entry(csharp_identifier(field_name, "field"))
                .or_insert_with(|| property_name.clone());
        }
        let stream = token_stream_from_text(&declaration);
        let renamed = backing_field_renamer(&stream, &renames);
        stream_to_source(&renamed)
    }

    /// 自动属性的后备字段：<c>&lt;X&gt;k__BackingField</c> 配一个同名属性 <c>X</c>。这一对在源码
    /// 里本来就是一句 <c>public X { get; set; }</c>，字段是编译器生成的，只有访问器碰它。
    /// 若织入框架（Photon Fusion <c>[Networked]</c>、Mirror <c>[SyncVar]</c>、Fody 等）保留了后备字段
    /// 但改写了 <c>get_X</c> / <c>set_X</c> 访问器逻辑（包含调用/分支/循环/多条语句或非后备字段访问），
    /// 则绝不能强行折叠成空 <c>{ get; set; }</c>，必须保留织入后的完整属性体与后备字段！
    fn backing_fields(&self, ty: &MetadataTypeMembers, bodies: &Bodies) -> HashMap<String, String> {
        let mut properties_by_name: HashMap<String, MetadataPropertyMember> = HashMap::new();
        for property in range_items(&ty.properties, &self.model.properties) {
            properties_by_name
                .entry(property.name.clone())
                .or_insert(property);
        }

        let mut backing: HashMap<String, String> = HashMap::new();
        for field in range_items(&ty.fields, &self.model.fields) {
            let Some(name) = backing_name(&field.name) else {
                continue;
            };
            // 显式接口自动属性的后备字段形如 `<IFoo.X>k__BackingField`，不能简单改名为非标识符 `IFoo.X`。
            if name.contains(['.', '<', '>', '+', '/']) {
                continue;
            }
            let Some(property) = properties_by_name.get(&name) else {
                continue;
            };
            let property = property.clone();
            if self.has_woven_accessor_body(ty, &property, &field.name, bodies)
                || self.has_unsafe_direct_backing_access(ty, &property, &field.name, bodies)
            {
                continue;
            }
            backing.insert(field.name.clone(), name);
        }
        backing
    }

    /// 若属性是 virtual/override 或只读（无 setter），且其它非访问器方法体（非 .ctor）直接读写了后备字段，
    /// 把后备字段改名成属性名会绕过/改写虚派发或在只读属性上写出 CS0200；此时保留后备字段不折叠为自动属性。
    fn has_unsafe_direct_backing_access(
        &self,
        ty: &MetadataTypeMembers,
        property: &MetadataPropertyMember,
        backing_field_name: &str,
        bodies: &Bodies,
    ) -> bool {
        if bodies.emitted.is_empty() {
            return false;
        }

        let getter = self.accessor_member(ty, property.get);
        let setter = self.accessor_member(ty, property.set);
        let owner = getter.clone().or_else(|| setter.clone());
        let Some(owner) = owner else {
            return false;
        };

        let is_virtual_or_get_only = setter.is_none() || (owner.flags as i32 & METHOD_VIRTUAL) != 0;
        if !is_virtual_or_get_only {
            return false;
        }

        let sanitized_backing = csharp_identifier(backing_field_name, "field");
        for method in range_items(&ty.methods, &self.model.methods) {
            if Some(method.index) == getter.as_ref().map(|g| g.index)
                || Some(method.index) == setter.as_ref().map(|s| s.index)
                || (setter.is_none() && (method.name == ".ctor" || method.name == ".cctor"))
            {
                continue;
            }
            let Some(emitted) = bodies.emitted.get(&method.index) else {
                continue;
            };
            // Roslyn: any IdentifierNameSyntax with this text. Tokens: any
            // identifier-shaped token (declaration names included — conservative).
            if emitted
                .body
                .tokens
                .iter()
                .any(|t| t.text == sanitized_backing)
            {
                return true;
            }
        }
        false
    }

    fn has_woven_accessor_body(
        &self,
        ty: &MetadataTypeMembers,
        property: &MetadataPropertyMember,
        backing_field_name: &str,
        bodies: &Bodies,
    ) -> bool {
        let sanitized_backing = csharp_identifier(backing_field_name, "field");
        let owner_simple = MetadataTypeNaming::simple(&ty.name);

        let is_non_trivial = |accessor: Option<MetadataMethodMember>, is_getter: bool| -> bool {
            let Some(accessor) = accessor else {
                return false;
            };
            let Some(emitted) = bodies.emitted.get(&accessor.index) else {
                // 纯桩模式（Bodies.Empty）允许折叠成自动属性；若真实反编译尝试过该访问器但失败/超时，
                // 绝不能静默抹掉织入逻辑，必须按非平凡处理保留原体/报错占位。
                return bodies.failures.contains_key(&accessor.index)
                    || (!bodies.emitted.is_empty()
                        && bodies.addresses.get(&accessor.index).copied().unwrap_or(0) != 0);
            };

            let statements = body_statements(&emitted.body);
            if statements.is_empty() {
                return false;
            }
            if statements.len() > 1 {
                return true;
            }
            let only = &statements[0];

            // 严格核验单条语句确实只是平凡的 `return [this.]<backing>;` 或 `[this.]<backing> = value;`：
            // 任何额外运算、null 合并、方法调用、分支、指针解引用（Photon/Mirror/Fody 织入）均视为非平凡并保留完整属性体！
            if is_getter {
                let Some(returned) = strip_return(only) else {
                    return true;
                };
                return !is_direct_backing_reference(
                    returned,
                    &sanitized_backing,
                    &property.name,
                    &owner_simple,
                );
            }

            let Some((lhs, rhs)) = strip_simple_assignment(only) else {
                return true;
            };
            if !is_direct_backing_reference(lhs, &sanitized_backing, &property.name, &owner_simple)
            {
                return true;
            }
            let value_param = emitted
                .parameter_names
                .first()
                .cloned()
                .unwrap_or_else(|| "value".to_string());
            // rhs must be a bare identifier named `value` or the declared first parameter.
            !(rhs.len() == 1
                && is_identifier_token(&rhs[0].text)
                && (rhs[0].text == "value" || rhs[0].text == value_param))
        };

        is_non_trivial(self.accessor_member(ty, property.get), true)
            || is_non_trivial(self.accessor_member(ty, property.set), false)
    }

    fn members(
        &self,
        ty: &MetadataTypeMembers,
        bodies: &Bodies,
        is_interface: bool,
        backing: &HashMap<String, String>,
    ) -> Vec<Member> {
        let plan = self.plan_field_initializers(ty, bodies, is_interface, backing);
        let bodies = &plan.bodies;

        // 属性与事件的访问器不再单独发成方法：C# 里 `X { get; }` 已经占了 `get_X` 这个名字，
        // 两者同时出现是重复定义（CS0082）。
        let mut accessors: HashSet<i32> = HashSet::new();
        let mut members: Vec<Member> = Vec::new();
        for property in range_items(&ty.properties, &self.model.properties) {
            if let Some(declaration) =
                self.property(ty, &property, bodies, is_interface, &mut accessors, backing)
            {
                members.push(declaration);
            }
        }

        for bridge in self.bridged_interface_properties(ty, &accessors) {
            if let Some(declaration) =
                self.property(ty, &bridge, bodies, is_interface, &mut accessors, backing)
            {
                members.push(declaration);
            }
        }

        let field_names: HashSet<String> = range_items(&ty.fields, &self.model.fields)
            .iter()
            .map(|field| field.name.clone())
            .collect();
        let mut event_field_names: HashSet<String> = HashSet::new();
        for event in range_items(&ty.events, &self.model.events) {
            let has_backing_field = field_names.contains(&event.name);
            if let Some((declaration, emitted_as_field_like)) =
                self.event(ty, &event, bodies, &mut accessors, has_backing_field)
            {
                if emitted_as_field_like {
                    event_field_names.insert(event.name.clone());
                }
                members.push(declaration);
            }
        }

        let mut fields: Vec<Member> = Vec::new();
        for field in range_items(&ty.fields, &self.model.fields) {
            // 自动属性的后备字段由 `X { get; set; }` 一并声明，再单独发一遍就是重复成员。
            // 字段式事件同名：metadata 里事件和 backing field 各有一条，源码只有 `event Action Foo;`。
            if !backing.contains_key(&field.name) && !event_field_names.contains(&field.name) {
                let initializer = plan.fields.get(&field.name).cloned();
                if let Some(declaration) = self.field(ty, &field, initializer.as_deref()) {
                    fields.push(declaration);
                }
            }
        }

        let sole_constructor = range_items(&ty.methods, &self.model.methods)
            .iter()
            .filter(|method| method.name == ".ctor" && (method.flags as i32 & METHOD_STATIC) == 0)
            .count()
            == 1;
        let mut methods: Vec<Member> = Vec::new();
        for method in range_items(&ty.methods, &self.model.methods) {
            if !accessors.contains(&method.index) {
                if let Some(declaration) = self.method(
                    ty,
                    &method,
                    bodies,
                    is_interface && is_slot(&method),
                    sole_constructor,
                ) {
                    // 编译器生成的方法（lambda 体 b__、局部函数 g__、async 的 base 包装、迭代器 finally）是否保留，
                    // 取决于折叠之后产出的代码还引不引用它：这里先全部发出并标记，发射完整棵类型后按引用裁剪。
                    let member = if CompilerGeneratedNames::is_compiler_generated_method_name(Some(
                        &method.name,
                    )) {
                        Member::marked(
                            declaration,
                            vec![csharp_identifier(&method.name, "UnknownMethod")],
                        )
                    } else {
                        Member::plain(declaration)
                    };
                    methods.push(member);
                }
            }
        }

        let mut nested: Vec<Member> = Vec::new();
        for slot in range_indices(&ty.nested_types, self.model.nested_type_indices.len()) {
            let inner_index = self.model.nested_type_indices[slot as usize];
            if slot >= 0 && (slot as usize) < self.model.nested_type_indices.len() {
                if let Some(inner) = self.model.type_at(inner_index).cloned() {
                    // 编译器生成的嵌套类型（显示类、状态机、<>c）折叠消除了就不该出现；折叠没成功、
                    // 产出的代码还在引用它时必须照实声明，否则输出引用了不存在的类型。
                    if inner.index != ty.index {
                        let declared = self.declare(&inner, bodies, None);
                        let member = if is_compiler_generated_nested_type(Some(&inner.name)) {
                            Member::marked(declared, vec![type_name_of(&inner)])
                        } else {
                            Member::plain(declared)
                        };
                        nested.push(member);
                    }
                }
            }
        }

        let mut all: Vec<Member> = Vec::new();
        all.extend(fields);
        all.extend(members);
        all.extend(methods);
        all.extend(nested);
        all
    }

    fn type_modifiers(&self, ty: &MetadataTypeMembers) -> Vec<String> {
        let nested = self.declaring_types.contains_key(&ty.index);
        let mut visibility = (ty.flags as i32) & TYPE_VISIBILITY_MASK;
        if nested {
            if let Some(&outer_index) = self.declaring_types.get(&ty.index) {
                if outer_index >= 0 && (outer_index as usize) < self.model.types.len() {
                    let outer_fields: Vec<Option<Il2CppTypeNode>> = range_items(
                        &self.model.types[outer_index as usize].fields,
                        &self.model.fields,
                    )
                    .iter()
                    .map(|field| self.naming.node(field.type_index))
                    .collect();
                    visibility = Self::nested_visibility(visibility, ty.index, &outer_fields);
                }
            }
        }

        let mut modifiers: Vec<String> = Vec::new();
        match visibility {
            TYPE_NESTED_PRIVATE if nested => modifiers.push("private".to_string()),
            TYPE_NESTED_FAMILY if nested => modifiers.push("protected".to_string()),
            TYPE_NESTED_ASSEMBLY => modifiers.push("internal".to_string()),
            TYPE_NESTED_FAM_AND_ASSEMBLY if nested => {
                modifiers.push("private".to_string());
                modifiers.push("protected".to_string());
            }
            TYPE_NESTED_FAM_AND_ASSEMBLY => modifiers.push("internal".to_string()),
            TYPE_NESTED_FAM_OR_ASSEMBLY if nested => {
                modifiers.push("protected".to_string());
                modifiers.push("internal".to_string());
            }
            0 => modifiers.push("internal".to_string()),
            _ => modifiers.push("public".to_string()),
        }

        if ty.is_enum() || (ty.flags as i32 & TYPE_INTERFACE) != 0 {
            return modifiers;
        }

        if ty.is_value_type() {
            if self.at().is_some_and(|a| a.is_read_only_struct(ty.index)) {
                modifiers.push("readonly".to_string());
            }
            if self.at().is_some_and(|a| a.is_by_ref_like(ty.index))
                || (self.model.version >= 29 && ty.is_by_ref_like_bit())
            {
                modifiers.push("ref".to_string());
            }
            return modifiers;
        }

        let is_static =
            (ty.flags as i32 & TYPE_ABSTRACT) != 0 && (ty.flags as i32 & TYPE_SEALED) != 0;
        if is_static {
            modifiers.push("static".to_string());
        } else if (ty.flags as i32 & TYPE_ABSTRACT) != 0 {
            modifiers.push("abstract".to_string());
        } else if (ty.flags as i32 & TYPE_SEALED) != 0 && !ty.is_value_type() {
            modifiers.push("sealed".to_string());
        }

        modifiers
    }

    fn type_attribute_lists(&self, ty: &MetadataTypeMembers) -> Vec<String> {
        let mut lists: Vec<String> = Vec::new();
        if ty.is_enum() {
            if self
                .at()
                .is_some_and(|a| a.has_type_attribute(ty.index, "System", "FlagsAttribute"))
            {
                lists.push(simple_attribute("System.Flags"));
            }
            self.add_obsolete_attribute(&mut lists, ty.index, ty.token);
            return lists;
        }

        let is_interface = (ty.flags as i32 & TYPE_INTERFACE) != 0;
        let is_delegate = self.delegate_invoke(ty).is_some();
        if !is_interface
            && (ty.flags as i32 & TYPE_SERIALIZABLE) != 0
            && !is_compiler_generated_nested_type(Some(&ty.name))
            && !is_delegate
        {
            lists.push(simple_attribute("System.Serializable"));
        }

        if is_delegate {
            if let Some(cc) = self
                .at()
                .and_then(|a| a.get_unmanaged_function_pointer_calling_convention(ty.index))
            {
                if let Some(expr) = calling_convention_syntax(cc) {
                    lists.push(attribute(
                        "System.Runtime.InteropServices.UnmanagedFunctionPointer",
                        &[expr],
                    ));
                }
            }
        }

        if !is_interface && !is_delegate {
            if let Some(layout) = self.at().and_then(|a| a.get_struct_layout(ty.index)) {
                let mut args = vec![layout_kind_syntax(layout.layout_kind)];
                if layout.pack > 0 {
                    args.push(named_argument("Pack", &layout.pack.to_string()));
                }
                if layout.size > 0 {
                    args.push(named_argument("Size", &layout.size.to_string()));
                }
                if let Some(char_set) = char_set_syntax(layout.char_set) {
                    args.push(named_argument("CharSet", &char_set));
                }
                lists.push(attribute(
                    "System.Runtime.InteropServices.StructLayout",
                    &args,
                ));
            } else if (ty.flags as i32 & TYPE_LAYOUT_MASK) == TYPE_EXPLICIT_LAYOUT {
                lists.push(attribute(
                    "System.Runtime.InteropServices.StructLayout",
                    &[layout_kind_syntax(2)],
                ));
            } else if !ty.is_value_type()
                && (ty.flags as i32 & TYPE_LAYOUT_MASK) == TYPE_SEQUENTIAL_LAYOUT
                && !is_compiler_generated_nested_type(Some(&ty.name))
            {
                lists.push(attribute(
                    "System.Runtime.InteropServices.StructLayout",
                    &[layout_kind_syntax(0)],
                ));
            }
        }

        if ty.is_value_type() {
            if let Some(inline_len) = self.at().and_then(|a| a.get_inline_array_length(ty.index)) {
                lists.push(attribute(
                    "System.Runtime.CompilerServices.InlineArray",
                    &[inline_len.to_string()],
                ));
            }
        }

        if let Some(builder_ref) = self.at().and_then(|a| a.get_async_method_builder(ty.index)) {
            if let Some(open_builder) = self.render_open_type_of(builder_ref.type_index) {
                lists.push(attribute(
                    "System.Runtime.CompilerServices.AsyncMethodBuilder",
                    &[format!("typeof({open_builder})")],
                ));
            }
        }

        self.add_obsolete_attribute(&mut lists, ty.index, ty.token);
        lists
    }

    fn add_obsolete_attribute(
        &self,
        lists: &mut Vec<String>,
        declaring_type_index: i32,
        token: u32,
    ) {
        let Some((message, is_error)) = self
            .at()
            .and_then(|a| a.get_obsolete(declaring_type_index, token))
        else {
            return;
        };

        // C# 编译器为每个 ref struct（IsByRefLikeAttribute）在 IL 元数据中自动合成此 Obsolete(error=true)
        // 占位特性以阻挡 C# 7.2 之前的旧编译器；在 C# 源码中显式写出它会导致 Roslyn 对每次引用报 CS0619。
        if is_error
            && message.as_deref()
                == Some(
                    "Types with embedded references are not supported in this version of your compiler.",
                )
        {
            return;
        }

        let mut args: Vec<String> = Vec::new();
        if let Some(message) = &message {
            args.push(string_literal(message));
            if is_error {
                args.push("true".to_string());
            }
        }

        if args.is_empty() {
            lists.push(simple_attribute("System.Obsolete"));
        } else {
            lists.push(attribute("System.Obsolete", &args));
        }
    }

    fn render_open_type_of(&self, type_index: i32) -> Option<String> {
        let def_index = self.naming.node(type_index)?.type_definition_index?;
        let target = self.model.type_at(def_index)?;
        let tick = target.name.find('`');
        let arity = match tick {
            Some(position) => {
                let digits = &target.name[position + 1..];
                if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                    digits.parse::<i32>().unwrap_or(0)
                } else {
                    0
                }
            }
            None => 0,
        };
        let plain = csharp_identifier(
            match tick {
                Some(position) => &target.name[..position],
                None => &target.name,
            },
            "UnknownType",
        );
        let qualified = if target.namespace.is_empty() {
            plain
        } else {
            format!("{}.{}", target.namespace, plain)
        };
        if arity <= 0 {
            Some(qualified)
        } else {
            Some(format!(
                "{}<{}>",
                qualified,
                ",".repeat((arity - 1) as usize)
            ))
        }
    }

    /// C# 的可访问性一致性（§7.5.5）：字段的类型至少要和字段本身一样可访问，IL 不要求。编译器生成的
    /// <c>&lt;PrivateImplementationDetails&gt;</c> 里 <c>__StaticArrayInitTypeSize=N</c> 是 private 的嵌套结构体，
    /// 用它的静态字段却是 internal 的（五个输入每个都有，CS0052）。外层类型里有比它宽的字段用到这个嵌套类型
    /// （直接、数组 / 指针元素、泛型实参）时，照那些字段的访问级别写：只放宽、不收窄——放宽一个只有外层自己在用的类型不改语义。
    fn nested_visibility(visibility: i32, nested: i32, fields: &[Option<Il2CppTypeNode>]) -> i32 {
        let mut visibility = visibility;
        for field in fields.iter().flatten() {
            if mentions(field, nested) {
                let widened = match field.attributes & FIELD_ACCESS_MASK {
                    0x02 => TYPE_NESTED_FAM_AND_ASSEMBLY,
                    0x03 => TYPE_NESTED_ASSEMBLY,
                    0x04 => TYPE_NESTED_FAMILY,
                    0x05 => TYPE_NESTED_FAM_OR_ASSEMBLY,
                    0x06 => TYPE_NESTED_PUBLIC,
                    _ => TYPE_NESTED_PRIVATE,
                };
                visibility = join_visibility(visibility, widened);
            }
        }
        visibility
    }

    /// 基类与接口。<c>System.Object</c>／<c>ValueType</c>／<c>Enum</c> 这三个是 C# 用别的语法
    /// 表达的（不写、<c>struct</c>、<c>enum</c>），写出来反而编不过。
    fn base_list(&self, ty: &MetadataTypeMembers) -> Vec<String> {
        let mut bases: Vec<String> = Vec::new();
        if (ty.flags as i32 & TYPE_INTERFACE) == 0 && !ty.is_value_type() {
            if let Some(parent) = self.parent_of(ty) {
                if !is_implicit_base(&parent) {
                    bases.push(parent);
                }
            }
        }

        for slot in range_indices(&ty.interfaces, self.model.interface_type_indices.len()) {
            let name = self
                .naming
                .render(self.model.interface_type_indices[slot as usize]);
            if name != "object" {
                bases.push(name);
            }
        }

        bases
    }

    fn parent_of(&self, ty: &MetadataTypeMembers) -> Option<String> {
        if ty.parent_type_index >= 0 {
            Some(self.naming.render(ty.parent_type_index))
        } else {
            None
        }
    }

    fn enumeration(&self, ty: &MetadataTypeMembers, modifiers: &[String]) -> String {
        let mut members: Vec<String> = Vec::new();
        let mut underlying = "int".to_string();
        for field in range_items(&ty.fields, &self.model.fields) {
            // 枚举的实例字段只有一个 value__，它的类型就是底层类型；别的成员都是常量。
            if field.name == "value__" {
                underlying = self.naming.render(field.type_index);
                continue;
            }

            let mut member_attrs: Vec<String> = Vec::new();
            self.add_obsolete_attribute(&mut member_attrs, ty.index, field.token);
            let attr_text = join_words(&member_attrs);
            let name = csharp_identifier(&field.name, "Value");
            let member = match self.naming.field_constant(field.index) {
                Some(value) => match blob_literal(&value) {
                    Some(literal) => format!(
                        "{attr_text} {name} = {literal}",
                        attr_text = attr_text.trim()
                    ),
                    None => format!("{} {}", attr_text.trim(), name),
                },
                None => format!("{} {}", attr_text.trim(), name),
            };
            members.push(member.trim().to_string());
        }

        let base_text = if underlying == "int" {
            String::new()
        } else {
            format!(" : {underlying}")
        };
        format!(
            "{} {} enum {}{} {{ {} }}",
            join_words(&self.type_attribute_lists(ty)),
            modifiers.join(" "),
            type_name_of(ty),
            base_text,
            members.join(", ")
        )
        .trim()
        .to_string()
    }

    /// 委托类型在 C# 里只能用 <c>delegate</c> 声明：继承 <c>MulticastDelegate</c> 是编译器专属
    /// 特权（CS0644）。签名照它的 <c>Invoke</c> 写。
    fn delegate_invoke(&self, ty: &MetadataTypeMembers) -> Option<MetadataMethodMember> {
        match self.parent_of(ty).as_deref() {
            Some("System.MulticastDelegate") | Some("System.Delegate") => {}
            _ => return None,
        }
        range_items(&ty.methods, &self.model.methods)
            .into_iter()
            .find(|method| method.name == "Invoke")
    }

    fn delegate(
        &self,
        ty: &MetadataTypeMembers,
        invoke: &MetadataMethodMember,
        modifiers: &[String],
    ) -> String {
        let params = self.parameters(ty, invoke, None, false, None);
        let filtered: Vec<String> = modifiers
            .iter()
            .filter(|m| !matches!(m.as_str(), "static" | "sealed" | "abstract"))
            .cloned()
            .collect();
        let generics = self.naming.own_parameters(ty.index);
        let mut type_params = String::new();
        let mut constraints = String::new();
        if !generics.is_empty() {
            let records = self.naming.own_generic_parameters(ty.index);
            type_params = type_parameters_text(&generics, &records, true);
            constraints = self.constraints(ty.index, &generics, &records);
        }
        format!(
            "{} {} delegate {} {}{}({}){};",
            join_words(&self.type_attribute_lists(ty)),
            filtered.join(" "),
            self.return_type_of_method(ty, invoke),
            type_name_of(ty),
            type_params,
            params.text,
            constraints
        )
        .trim()
        .to_string()
    }

    fn constraints(
        &self,
        owner_type_index: i32,
        names: &[String],
        records: &[MetadataGenericParameter],
    ) -> String {
        let parameters: Vec<(String, i32, Vec<(String, bool)>, bool)> = names
            .iter()
            .enumerate()
            .map(|(slot, name)| {
                let has_record = slot < records.len();
                let flags = if has_record { records[slot].flags } else { 0 };
                let constraint_indices: Vec<i32> = if has_record {
                    (records[slot].constraints_start
                        ..records[slot].constraints_start + records[slot].constraints_count.max(0))
                        .filter(|index| {
                            *index >= 0
                                && (*index as usize)
                                    < self.model.generic_parameter_constraints.len()
                        })
                        .map(|index| self.model.generic_parameter_constraints[index as usize])
                        .collect()
                } else {
                    Vec::new()
                };
                let is_unmanaged = has_record
                    && (flags & 0x8) != 0
                    && (self.at().is_some_and(|a| {
                        a.is_unmanaged_generic_parameter(owner_type_index, records[slot].index)
                    }) || constraint_indices.iter().any(|&type_index| {
                        self.has_required_modifier(
                            type_index,
                            "System.Runtime.InteropServices",
                            "UnmanagedType",
                        ) || self.naming.render(type_index)
                            == "System.Runtime.InteropServices.UnmanagedType"
                    }));
                let types: Vec<(String, bool)> = constraint_indices
                    .iter()
                    .filter(|&&type_index| {
                        self.naming.render(type_index)
                            != "System.Runtime.InteropServices.UnmanagedType"
                    })
                    .map(|&type_index| {
                        (
                            self.naming.render(type_index),
                            self.is_interface_type(type_index),
                        )
                    })
                    .collect();
                (name.clone(), flags, types, is_unmanaged)
            })
            .collect();
        constraint_clauses_text(&parameters)
    }

    /// 类型引用落在哪个类型定义上（泛型实例取它的定义）；数组、指针、类型形参没有。
    fn definition_of(&self, type_index: i32) -> Option<i32> {
        self.naming.node(type_index)?.type_definition_index
    }

    fn is_interface_type(&self, type_index: i32) -> bool {
        match self.definition_of(type_index) {
            Some(definition) => match self.model.type_at(definition) {
                Some(constraint) => (constraint.flags as i32 & TYPE_INTERFACE) != 0,
                None => false,
            },
            None => false,
        }
    }

    fn return_type_of_method(
        &self,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
    ) -> String {
        let type_index = method.return_type_index;
        let rendered = self.naming.render(type_index);
        let node = self.naming.node(type_index);
        if is_by_ref_node(node.as_ref()) {
            let is_read_only_return = self.has_required_modifier(
                type_index,
                "System.Runtime.CompilerServices",
                "IsReadOnlyAttribute",
            ) || (!ty.is_value_type()
                && self
                    .at()
                    .is_some_and(|a| a.is_read_only_method(ty.index, method.token)));
            if is_read_only_return {
                format!("readonly ref {rendered}")
            } else {
                format!("ref {rendered}")
            }
        } else {
            rendered
        }
    }

    /// 声明里的返回类型。签名的返回类型带 byref（ECMA-335 II.23.2.11 RetType 的 BYREF）就是按引用返回：<c>ref T</c>
    /// （方法、属性、索引器、委托、接口成员都一样写）。少了它声明成按值返回 T，体里的 <c>return ref f</c> 和调用点的 <c>ref x.P</c> 都编不过。
    #[allow(dead_code)] // NOTE(E1-B): kept faithful; caller lands with session wiring
    fn return_type_of_index(&self, type_index: i32) -> String {
        let rendered = self.naming.render(type_index);
        let node = self.naming.node(type_index);
        if is_by_ref_node(node.as_ref()) {
            format!("ref {rendered}")
        } else {
            rendered
        }
    }

    fn has_required_modifier(&self, type_index: i32, namespace: &str, name: &str) -> bool {
        let mut current = self.naming.node(type_index);
        for _ in 0..16 {
            let Some(node) = current else {
                return false;
            };
            if node.kind == C_MOD_REQD {
                let mod_idx = node
                    .modifier_type_definition_index
                    .or(node.type_definition_index);
                if let Some(def_idx) = mod_idx {
                    if let Some(mod_type) = self.model.type_at(def_idx) {
                        if mod_type.namespace == namespace && mod_type.name == name {
                            return true;
                        }
                    }
                }
            }
            current = node.element.map(|e| *e);
        }
        false
    }

    fn is_volatile_field(&self, ty: &MetadataTypeMembers, field: &MetadataFieldMember) -> bool {
        self.has_required_modifier(
            field.type_index,
            "System.Runtime.CompilerServices",
            "IsVolatile",
        ) || self.at().is_some_and(|a| {
            a.has_field_attribute(
                ty.index,
                field.token,
                "System.Runtime.CompilerServices",
                "IsVolatile",
            )
        })
    }

    fn is_init_only_setter(&self, ty: &MetadataTypeMembers, setter: &MetadataMethodMember) -> bool {
        self.has_required_modifier(
            setter.return_type_index,
            "System.Runtime.CompilerServices",
            "IsExternalInit",
        ) || self.at().is_some_and(|a| {
            a.has_method_attribute(
                ty.index,
                setter.token,
                "System.Runtime.CompilerServices",
                "IsExternalInit",
            )
        })
    }

    fn parameters(
        &self,
        declaring_type: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        body: Option<&CSharpMethodBody>,
        optional_defaults: bool,
        count: Option<i32>,
    ) -> ParameterList {
        let effective_count = count.unwrap_or(method.parameter_count);
        let mut parameters: Vec<ParameterDraft> = Vec::new();
        let mut defaults: Vec<Option<String>> = Vec::new();
        for slot in 0..effective_count {
            let index = method.parameter_start + slot;
            if index < 0 || (index as usize) >= self.model.parameters.len() {
                continue;
            }
            let parameter = self.model.parameters[index as usize].clone();
            let node = self.naming.node(parameter.type_index);
            let name = match body {
                Some(emitted) if (slot as usize) < emitted.parameter_names.len() => {
                    emitted.parameter_names[slot as usize].clone()
                }
                _ => parameter.name.clone(),
            };
            let fallback_name = format!("arg{slot}");
            let identifier_text = csharp_identifier(
                if name.is_empty() {
                    &fallback_name
                } else {
                    &name
                },
                &format!("arg{slot}"),
            );
            let type_text = self.naming.render(parameter.type_index);
            let mut draft = ParameterDraft {
                attributes: self.parameter_attribute_lists(declaring_type, &parameter),
                modifiers: Vec::new(),
                type_text: type_text.clone(),
                name: identifier_text,
                default: None,
            };

            let is_by_ref = is_by_ref_node(node.as_ref());
            let is_ref_struct_param = !is_by_ref
                && node
                    .as_ref()
                    .and_then(|n| n.type_definition_index)
                    .is_some_and(|param_type_def| {
                        self.at().is_some_and(|a| a.is_by_ref_like(param_type_def))
                            || (self
                                .model
                                .type_at(param_type_def)
                                .is_some_and(|t| t.is_by_ref_like_bit())
                                && self.model.version >= 29)
                    });
            if (is_by_ref || is_ref_struct_param)
                && self
                    .at()
                    .is_some_and(|a| a.is_scoped_ref(declaring_type.index, parameter.token))
            {
                draft.modifiers.push("scoped".to_string());
            }

            if is_by_ref {
                let param_attrs = node.as_ref().map(|n| n.attributes).unwrap_or(0);
                // ECMA-335 + C# 7.2：真正的 `in T` 形参必然同时带有 `ParameterIn` 与 `[IsReadOnlyAttribute]`；
                // 仅带 `ParameterIn` 而无 `[IsReadOnlyAttribute]` 的是可变的 `[In] ref T` 互操作形参，绝不可误发射为只读 `in T`。
                let is_read_only_in_param = (param_attrs & PARAMETER_IN) != 0
                    && (param_attrs & PARAMETER_OUT) == 0
                    && (self.at().is_none()
                        || parameter.token == 0
                        || self.at().is_some_and(|a| {
                            a.has_parameter_attribute(
                                declaring_type.index,
                                parameter.token,
                                "System.Runtime.CompilerServices",
                                "IsReadOnlyAttribute",
                            )
                        }));
                let keyword =
                    if (param_attrs & PARAMETER_OUT) != 0 && (param_attrs & PARAMETER_IN) == 0 {
                        "out"
                    } else if is_read_only_in_param {
                        "in"
                    } else {
                        "ref"
                    };
                draft.modifiers.push(keyword.to_string());
            } else if slot == effective_count - 1 && self.at().is_some() {
                let at = self.at().expect("checked above");
                let is_sz_array = node.as_ref().is_some_and(|n| n.kind == SZ_ARRAY);
                if (at.is_param_array(declaring_type.index, parameter.token) && is_sz_array)
                    || at.is_param_collection(declaring_type.index, parameter.token)
                {
                    draft.modifiers.push("params".to_string());
                }
            }

            if optional_defaults && !draft.modifiers.iter().any(|m| m == "params") {
                draft.default = Some("default".to_string());
            }

            // C# 7.2+ 允许 `in` 形参带默认值（如 `in Vector3 v = default`）；仅 ref / out / params 不能带默认值。
            let can_have_default = !optional_defaults
                && !draft
                    .modifiers
                    .iter()
                    .any(|m| matches!(m.as_str(), "ref" | "out" | "params"));
            let default_clause = if can_have_default {
                self.default_value_of(index, parameter.type_index, node.as_ref())
                    .or_else(|| {
                        self.at()
                            .and_then(|a| {
                                a.get_parameter_decimal_constant(
                                    declaring_type.index,
                                    parameter.token,
                                )
                            })
                            .map(|text| format!("{text}m"))
                    })
            } else {
                None
            };
            defaults.push(default_clause);
            parameters.push(draft);
        }

        // metadata 的 parameterDefaultValues：调用处已经按它省略了尾部实参，声明里得写出来。
        // C# 4.0+ 允许可选形参紧排在末尾 `params` 之前，反向扫描需跳过末尾 `params` 参数。
        if !optional_defaults {
            let mut start_slot = parameters.len() as i32 - 1;
            if start_slot >= 0
                && parameters[start_slot as usize]
                    .modifiers
                    .iter()
                    .any(|m| m == "params")
            {
                start_slot -= 1;
            }
            let mut slot = start_slot;
            while slot >= 0 {
                match &defaults[slot as usize] {
                    Some(value) => {
                        parameters[slot as usize].default = Some(value.clone());
                        slot -= 1;
                    }
                    None => break,
                }
            }
        }

        ParameterList::from_drafts(parameters)
    }

    fn parameter_attribute_lists(
        &self,
        declaring_type: &MetadataTypeMembers,
        parameter: &MetadataParameterMember,
    ) -> Vec<String> {
        if parameter.token == 0 {
            return Vec::new();
        }
        let Some(at) = self.at() else {
            return Vec::new();
        };
        let mut lists = Vec::new();
        if at.has_parameter_attribute(
            declaring_type.index,
            parameter.token,
            "System.Runtime.CompilerServices",
            "CallerMemberNameAttribute",
        ) {
            lists.push(simple_attribute(
                "System.Runtime.CompilerServices.CallerMemberName",
            ));
        }
        if at.has_parameter_attribute(
            declaring_type.index,
            parameter.token,
            "System.Runtime.CompilerServices",
            "CallerFilePathAttribute",
        ) {
            lists.push(simple_attribute(
                "System.Runtime.CompilerServices.CallerFilePath",
            ));
        }
        if at.has_parameter_attribute(
            declaring_type.index,
            parameter.token,
            "System.Runtime.CompilerServices",
            "CallerLineNumberAttribute",
        ) {
            lists.push(simple_attribute(
                "System.Runtime.CompilerServices.CallerLineNumber",
            ));
        }
        if let Some(unmanaged_type) =
            at.get_marshal_as_unmanaged_type(declaring_type.index, parameter.token)
        {
            if let Some(expr) = unmanaged_type_syntax(unmanaged_type) {
                lists.push(attribute(
                    "System.Runtime.InteropServices.MarshalAs",
                    &[expr],
                ));
            }
        }
        lists
    }

    /// 形参默认值的字面量。枚举写成 <c>(E)n</c>；没有数据的默认值（null / default(T)）对值类型写
    /// <c>default</c>，对引用类型写 <c>null</c>。写不出的（decimal 之类）返回 null。
    fn default_value_of(
        &self,
        parameter_index: i32,
        type_index: i32,
        node: Option<&Il2CppTypeNode>,
    ) -> Option<String> {
        let value = self.naming.try_parameter_default(parameter_index)?;
        // 类型形参（`T v = default`）同样写不了 null：编译器存的就是 null（CS1750）。
        let is_value_type = is_value_type_parameter(node, self.model)
            || node.is_some_and(|n| n.kind == VAR || n.kind == M_VAR);
        match value {
            None => Some(if is_value_type {
                "default".to_string()
            } else {
                "null".to_string()
            }),
            Some(blob) => {
                let literal = blob_literal(&blob)?;
                Some(
                    self.enum_constant(node, type_index, &ConstValue::Blob(blob.clone()), &literal)
                        .unwrap_or_else(|| blob_plain_literal_text(&literal, &blob)),
                )
            }
        }
    }

    /// 枚举类型上的常量（形参默认值、const 字段初值）：正是某个成员的值时写成员名（源码 <c>Ease ease = Ease.OutSine</c>），
    /// 对不上（标志位组合）写转换 <c>(BindingFlags)52</c>——直接写数编不过（CS0266）。类型不是值类型定义时为 null
    /// （基元在类型图里不是值类型定义节点；别的值类型按 C# 规则没有非空常量默认值，到这里的就是枚举）。
    fn enum_constant(
        &self,
        node: Option<&Il2CppTypeNode>,
        type_index: i32,
        value: &ConstValue,
        literal: &str,
    ) -> Option<String> {
        // Resolve the possibly-Decimal constant to bits only for BlobValue; a
        // decimal constant is never an enum member value in practice, and the C#
        // `Bits` helper returns null for it, so TryMemberOf simply misses.
        let (definition, rendered_enum_type) = {
            let direct = node.and_then(|n| {
                if n.kind == VALUE_TYPE {
                    n.type_definition_index
                        .filter(|def| *def >= 0 && (*def as usize) < self.model.types.len())
                } else {
                    None
                }
            });
            if let Some(def) = direct {
                (def, self.naming.render(type_index))
            } else if let Some(node) = node {
                if node.kind != GENERIC_INSTANCE {
                    return None;
                }
                let generic_def = node.type_definition_index?;
                if generic_def < 0 || (generic_def as usize) >= self.model.types.len() {
                    return None;
                }
                let def_type = &self.model.types[generic_def as usize];
                if !(def_type.namespace == "System" && def_type.name == "Nullable`1") {
                    return None;
                }
                if node.generic_arguments.len() != 1 {
                    return None;
                }
                let inner = &node.generic_arguments[0];
                if inner.kind != VALUE_TYPE {
                    return None;
                }
                let inner_def = inner.type_definition_index?;
                if inner_def < 0 || (inner_def as usize) >= self.model.types.len() {
                    return None;
                }
                let nullable_rendered = self.naming.render(type_index);
                let rendered = nullable_rendered
                    .strip_suffix('?')
                    .map(str::to_string)
                    .unwrap_or(nullable_rendered);
                (inner_def, rendered)
            } else {
                return None;
            }
        };

        // C# `EnumMemberNamer.TryMemberOf(model, naming, model.Types[definition], value, out var member)`
        let member = match value {
            ConstValue::Blob(blob) => self
                .model
                .type_at(definition)
                .and_then(|ty| {
                    crate::enum_member_namer::EnumMemberNamer::try_member_of(
                        &self.model,
                        &self.naming,
                        ty,
                        blob,
                    )
                }),
            ConstValue::Decimal(_) => None,
        };
        match member {
            Some(member) => Some(format!(
                "{rendered_enum_type}.{}",
                csharp_identifier(&member, "Value")
            )),
            None => Some(format!("({rendered_enum_type})({literal})")),
        }
    }

    fn field(
        &self,
        ty: &MetadataTypeMembers,
        field: &MetadataFieldMember,
        initializer: Option<&str>,
    ) -> Option<Member> {
        let field_attrs = self
            .naming
            .node(field.type_index)
            .map(|n| n.attributes)
            .unwrap_or(0);
        let mut modifiers: Vec<String> = Vec::new();
        match field_attrs & FIELD_ACCESS_MASK {
            0x01 => modifiers.push("private".to_string()),
            0x02 => {
                modifiers.push("private".to_string());
                modifiers.push("protected".to_string());
            }
            0x03 => modifiers.push("internal".to_string()),
            0x04 => modifiers.push("protected".to_string()),
            0x05 => {
                modifiers.push("protected".to_string());
                modifiers.push("internal".to_string());
            }
            0x06 => modifiers.push("public".to_string()),
            _ => modifiers.push("private".to_string()),
        }

        let attribute_lists = self.field_attribute_lists(ty, field, field_attrs);
        let attrs_text = join_words(&attribute_lists);
        let declared_name = csharp_identifier(&field.name, "field");

        // C# 定长缓冲区字段：`[FixedBuffer(typeof(byte), 16)]` -> `public unsafe fixed byte data[16];`
        if ty.is_value_type() && (field_attrs & (FIELD_STATIC | FIELD_LITERAL)) == 0 {
            if let Some(fixed_buffer) = self
                .at()
                .and_then(|a| a.get_fixed_buffer(ty.index, field.token))
            {
                if fixed_buffer.length > 0 {
                    if let Some(element_type) = legal_fixed_buffer_element(
                        &self.naming.render(fixed_buffer.element_type_index),
                    ) {
                        modifiers.push("fixed".to_string());
                        return Some(Member::plain(
                            format!(
                                "{attrs_text} {} {element_type} {declared_name}[{}];",
                                modifiers.join(" "),
                                fixed_buffer.length
                            )
                            .trim()
                            .to_string(),
                        ));
                    }
                }
            }
        }

        let mut constant = self
            .naming
            .field_constant(field.index)
            .map(ConstValue::Blob);
        let decimal_constant = if constant.is_none()
            && (field_attrs & FIELD_STATIC) != 0
            && (field_attrs & FIELD_INIT_ONLY) != 0
        {
            self.at()
                .and_then(|a| a.get_decimal_constant(ty.index, field.token))
        } else {
            None
        };
        if let Some(decimal) = &decimal_constant {
            constant = Some(ConstValue::Decimal(decimal.clone()));
        }

        // const 必须有初值。取不到值就退成 static readonly：宁可少一个语义，也不产出编不过的
        // 声明（`const int X;` 是错的）。[DecimalConstant] 对应的 static readonly decimal 也还原成 const decimal。
        let is_const = ((field_attrs & FIELD_LITERAL) != 0 || decimal_constant.is_some())
            && constant.is_some();
        if is_const {
            modifiers.push("const".to_string());
        } else {
            if (field_attrs & FIELD_STATIC) != 0 || (field_attrs & FIELD_LITERAL) != 0 {
                modifiers.push("static".to_string());
            }
            if (field_attrs & FIELD_INIT_ONLY) != 0 {
                modifiers.push("readonly".to_string());
            } else if self.is_volatile_field(ty, field) {
                modifiers.push("volatile".to_string());
            }
            if (field_attrs & (FIELD_STATIC | FIELD_LITERAL)) == 0
                && (field_attrs & FIELD_ACCESS_MASK) != 0x01
                && self
                    .at()
                    .is_some_and(|a| a.is_required_member(ty.index, field.token))
            {
                modifiers.push("required".to_string());
            }
        }

        let mut declarator = declared_name.clone();
        if let Some(constant) = &constant {
            if modifiers.iter().any(|m| m == "const") {
                match constant.literal() {
                    Some(literal) => {
                        let value_text = self
                            .enum_constant(
                                self.naming.node(field.type_index).as_ref(),
                                field.type_index,
                                constant,
                                &literal,
                            )
                            .unwrap_or_else(|| constant.plain_text());
                        declarator = format!("{declared_name} = {value_text}");
                    }
                    None => {
                        // 无法写成编译期常量字面量时退回 static readonly，绝不向 EqualsValueClause 传 null 崩掉整个程序集导出。
                        modifiers.retain(|m| m != "const");
                        modifiers.push("static".to_string());
                        modifiers.push("readonly".to_string());
                    }
                }
            }
        } else if let Some(initializer) = initializer {
            declarator = format!("{declared_name} = {initializer}");
        }

        let mut field_type = self.naming.render(field.type_index);
        let field_node = self.naming.node(field.type_index);
        if is_by_ref_node(field_node.as_ref()) {
            // C# 11 `ref struct` 中的 `ref T` / `ref readonly T` 字段：Roslyn 语法树中表示为 RefTypeSyntax。
            let read_only = self.has_required_modifier(
                field.type_index,
                "System.Runtime.CompilerServices",
                "IsReadOnlyAttribute",
            ) || self.at().is_some_and(|a| {
                a.has_field_attribute(
                    ty.index,
                    field.token,
                    "System.Runtime.CompilerServices",
                    "IsReadOnlyAttribute",
                )
            });
            field_type = if read_only {
                format!("readonly ref {field_type}")
            } else {
                format!("ref {field_type}")
            };
        }

        Some(Member::plain(
            format!(
                "{attrs_text} {} {field_type} {declarator};",
                modifiers.join(" ")
            )
            .trim()
            .to_string(),
        ))
    }

    fn field_attribute_lists(
        &self,
        ty: &MetadataTypeMembers,
        field: &MetadataFieldMember,
        field_attrs: i32,
    ) -> Vec<String> {
        let mut lists: Vec<String> = Vec::new();
        let is_static = (field_attrs & (FIELD_STATIC | FIELD_LITERAL)) != 0;
        if !is_static
            && self
                .at()
                .is_some_and(|a| a.is_serialize_field(ty.index, field.token))
        {
            lists.push(simple_attribute("UnityEngine.SerializeField"));
        }
        if !is_static
            && self
                .at()
                .is_some_and(|a| a.is_serialize_reference(ty.index, field.token))
        {
            lists.push(simple_attribute("UnityEngine.SerializeReference"));
        }
        if !is_static
            && ((field_attrs & FIELD_NOT_SERIALIZED) != 0
                || self
                    .at()
                    .is_some_and(|a| a.is_non_serialized(ty.index, field.token)))
        {
            lists.push(simple_attribute("System.NonSerialized"));
        }
        if is_static
            && (field_attrs & FIELD_LITERAL) == 0
            && self
                .at()
                .is_some_and(|a| a.is_thread_static(ty.index, field.token))
        {
            lists.push(simple_attribute("System.ThreadStatic"));
        }
        if !is_static {
            if let Some(offset) = self
                .at()
                .and_then(|a| a.get_field_offset(ty.index, field.token))
            {
                lists.push(attribute(
                    "System.Runtime.InteropServices.FieldOffset",
                    &[offset.to_string()],
                ));
            }
        }
        if let Some(unmanaged_type) = self
            .at()
            .and_then(|a| a.get_marshal_as_unmanaged_type(ty.index, field.token))
        {
            if let Some(expr) = unmanaged_type_syntax(unmanaged_type) {
                lists.push(attribute(
                    "System.Runtime.InteropServices.MarshalAs",
                    &[expr],
                ));
            }
        }
        self.add_obsolete_attribute(&mut lists, ty.index, field.token);
        lists
    }

    /// 继承来的成员替类型实现接口属性时（<c>Component.transform</c> 实现 <c>IAbilityCaster.transform</c>），C# 编译器生成 private 的桥接方法
    /// <c>AnyRPG.IAbilityCaster.get_transform</c>，metadata 里只有方法、没有属性行。照方法发成 <c>Transform IAbilityCaster.get_transform()</c>
    /// 编不过（CS0683：显式实现的方法不能实现访问器）。按「接口限定名.属性名」把这类访问器并成一条属性记录，交给属性那条路发成显式接口属性。
    /// 只认无参 getter / 单参 setter；带下标的（<c>get_Item(int)</c>）不在这里。
    fn bridged_interface_properties(
        &self,
        ty: &MetadataTypeMembers,
        accessors: &HashSet<i32>,
    ) -> Vec<MetadataPropertyMember> {
        let mut bridged: HashMap<String, (i32, i32)> = HashMap::new();
        let mut order: Vec<String> = Vec::new();
        for method in range_items(&ty.methods, &self.model.methods) {
            if accessors.contains(&method.index)
                || explicit_of_method(&method, &method.name).is_none()
            {
                continue;
            }
            let mark = last_top_level_dot(&method.name);
            if mark <= 0 || (mark as usize) >= method.name.len() - 1 {
                continue;
            }
            let member = &method.name[(mark as usize) + 1..];
            let relative = method.index - ty.methods.start;
            let upsert = |key: String,
                          get: i32,
                          set: i32,
                          bridged: &mut HashMap<String, (i32, i32)>,
                          order: &mut Vec<String>| {
                if !bridged.contains_key(&key) {
                    order.push(key.clone());
                }
                bridged.insert(key, (get, set));
            };
            if let Some(prop) = member.strip_prefix("get_") {
                if !prop.is_empty() && method.parameter_count == 0 {
                    let key = format!("{}{prop}", &method.name[..(mark as usize) + 1]);
                    let known_set = bridged.get(&key).map(|v| v.1).unwrap_or(-1);
                    upsert(key, relative, known_set, &mut bridged, &mut order);
                }
            } else if let Some(prop) = member.strip_prefix("set_") {
                if !prop.is_empty() && method.parameter_count == 1 {
                    let key = format!("{}{prop}", &method.name[..(mark as usize) + 1]);
                    let known_get = bridged.get(&key).map(|v| v.0).unwrap_or(-1);
                    upsert(key, known_get, relative, &mut bridged, &mut order);
                }
            }
        }

        order
            .iter()
            .map(|key| {
                let (get, set) = bridged[key.as_str()];
                MetadataPropertyMember {
                    index: -1,
                    name: key.clone(),
                    get,
                    set,
                    attributes: 0,
                    token: 0,
                }
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn property(
        &self,
        ty: &MetadataTypeMembers,
        property: &MetadataPropertyMember,
        bodies: &Bodies,
        is_interface_in: bool,
        accessors: &mut HashSet<i32>,
        backing: &HashMap<String, String>,
    ) -> Option<Member> {
        // property 的 get/set 记的是"相对本类型 methodStart 的序号"，不是全局方法下标。
        let getter = self.accessor_member(ty, property.get);
        let setter = self.accessor_member(ty, property.set);
        let source = getter.clone().or_else(|| setter.clone())?;
        let mut is_interface = is_interface_in && is_slot(&source);

        if getter.as_ref().is_some_and(|g| g.parameter_count > 0)
            || setter.as_ref().is_some_and(|s| s.parameter_count > 1)
        {
            return self.indexer(
                ty,
                property,
                getter,
                setter,
                bodies,
                is_interface,
                accessors,
            );
        }

        if let Some(getter) = &getter {
            accessors.insert(getter.index);
        }
        if let Some(setter) = &setter {
            accessors.insert(setter.index);
        }

        // 属性本身按访问器里更宽的那个写，另一个窄的单独标出来：源码里的
        // `public X { get; private set; }` 就是这么来的。
        let owner = match (&getter, &setter) {
            (Some(g), Some(s)) => {
                if access_of(Some(s)) > access_of(Some(g)) {
                    s.clone()
                } else {
                    g.clone()
                }
            }
            (Some(g), None) => g.clone(),
            (None, Some(s)) => s.clone(),
            (None, None) => unreachable!("source checked above"),
        };
        let is_auto = backing.values().any(|name| name == &property.name);
        let extern_property =
            !is_auto && extern_property(getter.as_ref(), setter.as_ref(), is_interface);
        let can_struct_read_only = ty.is_value_type()
            && !is_interface
            && !extern_property
            && (owner.flags as i32 & METHOD_STATIC) == 0
            && !self.at().is_some_and(|a| a.is_read_only_struct(ty.index));
        let getter_read_only = can_struct_read_only
            && getter.as_ref().is_some_and(|g| {
                self.at()
                    .is_some_and(|a| a.is_read_only_method(ty.index, g.token))
            });
        let setter_read_only = can_struct_read_only
            && setter.as_ref().is_some_and(|s| {
                self.at()
                    .is_some_and(|a| a.is_read_only_method(ty.index, s.token))
            });
        let explicit_specifier =
            explicit_of_name(&source.name).or_else(|| explicit_of_name(&property.name));
        let property_read_only = can_struct_read_only
            && explicit_specifier.is_none()
            && !(is_auto && setter.is_some())
            && (getter.is_none() || getter_read_only)
            && (setter.is_none() || setter_read_only)
            && (getter_read_only || setter_read_only);

        let mut accessor_list: Vec<String> = Vec::new();
        if let Some(getter) = &getter {
            accessor_list.push(self.accessor_decl(
                "get",
                ty,
                getter,
                bodies,
                is_interface,
                is_auto,
                &owner,
                None,
                extern_property,
                !property_read_only && getter_read_only,
            ));
        } else if is_auto && !is_interface {
            // 自动属性必须有 get（CS8051）：后备字段在、取值器不在，是托管代码裁剪把没人调的取值器删了
            // （UIElements `private BaseSlider<T> slider { get; set; }` 只剩 set_slider）。源码里它在，补回来。
            accessor_list.push("get;".to_string());
        }

        if let Some(setter) = &setter {
            // C# (ECMA-334 / CS8341)：`readonly struct` 的自动实现实例属性只允许 `init;` 不允许 `set;`；
            // IL2CPP 元数据可能剥离 setter 返回类型上的 `modreq(IsExternalInit)`，此处按只读结构体不变量兜底为 `init;`。
            let is_read_only_struct = self.at().is_some_and(|a| a.is_read_only_struct(ty.index));
            let is_instance_property = (owner.flags as i32 & METHOD_STATIC) == 0;
            let setter_kind = if self.is_init_only_setter(ty, setter)
                || (is_auto && is_instance_property && is_read_only_struct)
            {
                "init"
            } else {
                "set"
            };
            accessor_list.push(self.accessor_decl(
                setter_kind,
                ty,
                setter,
                bodies,
                is_interface,
                is_auto,
                &owner,
                None,
                extern_property,
                !property_read_only && setter_read_only,
            ));
        }

        let property_name = if explicit_specifier.is_some() && property.name.contains('.') {
            member_of(&property.name)
        } else {
            property.name.clone()
        };
        let mut prop_attrs: Vec<String> = Vec::new();
        self.add_obsolete_attribute(&mut prop_attrs, ty.index, property.token);
        // 自动属性迁移后备字段上的 Unity/序列化特性为 `[field: SerializeField]` / `[field: NonSerialized]` / `[field: SerializeReference]`。
        if is_auto {
            if let Some(backing_field_name) = backing
                .iter()
                .find(|(_, value)| *value == &property.name)
                .map(|(key, _)| key.clone())
            {
                if let Some(backing_field) = range_items(&ty.fields, &self.model.fields)
                    .into_iter()
                    .find(|f| f.name == backing_field_name)
                {
                    let bf_attrs = self
                        .naming
                        .node(backing_field.type_index)
                        .map(|n| n.attributes)
                        .unwrap_or(0);
                    let is_static_field = (bf_attrs & (FIELD_STATIC | FIELD_LITERAL)) != 0;
                    if !is_static_field {
                        let at = self.at();
                        if at.is_some_and(|a| a.is_serialize_field(ty.index, backing_field.token)) {
                            prop_attrs.push("[field: UnityEngine.SerializeField]".to_string());
                        }
                        if at.is_some_and(|a| {
                            a.is_serialize_reference(ty.index, backing_field.token)
                        }) {
                            prop_attrs.push("[field: UnityEngine.SerializeReference]".to_string());
                        }
                        if (bf_attrs & FIELD_NOT_SERIALIZED) != 0
                            || at
                                .is_some_and(|a| a.is_non_serialized(ty.index, backing_field.token))
                        {
                            prop_attrs.push("[field: System.NonSerialized]".to_string());
                        }
                    }
                }
            }
        }

        let property_type_text = match &getter {
            Some(getter) => self.return_type_of_method(ty, getter),
            None => {
                let setter = setter.as_ref().expect("source checked above");
                format!(" {}", self.setter_value_type(setter))
            }
        };
        let name_text = csharp_identifier(&property_name, "Property");
        let accessors_text = format!("{{ {} }}", accessor_list.join(" "));
        let attrs_text = join_words(&prop_attrs);

        if let Some(specifier) = &explicit_specifier {
            return Some(Member::plain(
                format!(
                    "{attrs_text} {property_type_text} {specifier}.{name_text} {accessors_text}"
                )
                .trim()
                .to_string(),
            ));
        }

        let mut prop_modifiers = extern_modifiers(
            self.method_modifiers(ty, &owner, is_interface, false),
            extern_property,
        );
        if property_read_only {
            prop_modifiers.push("readonly".to_string());
        }
        if (owner.flags as i32 & METHOD_STATIC) == 0
            && !is_interface
            && property.token != 0
            && access_of(Some(&owner)) != METHOD_PRIVATE
            && setter.is_some()
            && self
                .at()
                .is_some_and(|a| a.is_required_member(ty.index, property.token))
        {
            prop_modifiers.push("required".to_string());
        }

        // The interface slot check above mirrors C# `isInterface = isInterface && IsSlot(source)`.
        let _ = &mut is_interface;
        Some(Member::plain(
            format!(
                "{attrs_text} {} {property_type_text} {name_text} {accessors_text}",
                prop_modifiers.join(" ")
            )
            .trim()
            .to_string(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn indexer(
        &self,
        ty: &MetadataTypeMembers,
        property: &MetadataPropertyMember,
        getter: Option<MetadataMethodMember>,
        setter: Option<MetadataMethodMember>,
        bodies: &Bodies,
        is_interface: bool,
        accessors: &mut HashSet<i32>,
    ) -> Option<Member> {
        let source = getter.clone().or_else(|| setter.clone())?;
        let arity = match &getter {
            Some(g) => g.parameter_count,
            None => source.parameter_count - 1,
        };
        if arity < 1
            || setter
                .as_ref()
                .is_some_and(|s| s.parameter_count != arity + 1)
            || getter
                .as_ref()
                .is_some_and(|g| (g.flags as i32 & METHOD_STATIC) != 0)
            || setter
                .as_ref()
                .is_some_and(|s| (s.flags as i32 & METHOD_STATIC) != 0)
        {
            return None;
        }

        let parameters = self.parameters(
            ty,
            &source,
            bodies.emitted.get(&source.index),
            false,
            Some(arity),
        );
        if parameters.drafts.len() as i32 != arity {
            return None;
        }
        let names: Vec<String> = parameters.drafts.iter().map(|p| p.name.clone()).collect();

        if let Some(getter) = &getter {
            accessors.insert(getter.index);
        }
        if let Some(setter) = &setter {
            accessors.insert(setter.index);
        }

        let owner = match (&getter, &setter) {
            (Some(g), Some(s)) => {
                if access_of(Some(s)) > access_of(Some(g)) {
                    s.clone()
                } else {
                    g.clone()
                }
            }
            (Some(g), None) => g.clone(),
            (None, Some(s)) => s.clone(),
            (None, None) => unreachable!("source checked above"),
        };
        let extern_indexer = extern_property(getter.as_ref(), setter.as_ref(), is_interface);
        let can_struct_read_only = ty.is_value_type()
            && !is_interface
            && !extern_indexer
            && !self.at().is_some_and(|a| a.is_read_only_struct(ty.index));
        let getter_read_only = can_struct_read_only
            && getter.as_ref().is_some_and(|g| {
                self.at()
                    .is_some_and(|a| a.is_read_only_method(ty.index, g.token))
            });
        let setter_read_only = can_struct_read_only
            && setter.as_ref().is_some_and(|s| {
                self.at()
                    .is_some_and(|a| a.is_read_only_method(ty.index, s.token))
            });
        let explicit_indexer = explicit_of_method(&source, &source.name);
        let indexer_read_only = can_struct_read_only
            && explicit_indexer.is_none()
            && (getter.is_none() || getter_read_only)
            && (setter.is_none() || setter_read_only)
            && (getter_read_only || setter_read_only);

        let mut accessor_list: Vec<String> = Vec::new();
        if let Some(getter) = &getter {
            accessor_list.push(self.accessor_decl(
                "get",
                ty,
                getter,
                bodies,
                is_interface,
                false,
                &owner,
                Some(&names),
                extern_indexer,
                !indexer_read_only && getter_read_only,
            ));
        }
        if let Some(setter) = &setter {
            let setter_kind = if self.is_init_only_setter(ty, setter) {
                "init"
            } else {
                "set"
            };
            accessor_list.push(self.accessor_decl(
                setter_kind,
                ty,
                setter,
                bodies,
                is_interface,
                false,
                &owner,
                Some(&names),
                extern_indexer,
                !indexer_read_only && setter_read_only,
            ));
        }

        let value_type_text = match &getter {
            Some(getter) => self.naming.render(getter.return_type_index),
            None => {
                let setter = setter.as_ref().expect("source checked above");
                let last = setter.parameter_start + arity;
                if last >= 0 && (last as usize) < self.model.parameters.len() {
                    self.naming
                        .render(self.model.parameters[last as usize].type_index)
                } else {
                    "object".to_string()
                }
            }
        };
        // C# writes the getter's return type through ReturnType (byref-aware); the
        // bare Render above is only used for the setter-only fallback via
        // ParseTypeName. Match that:
        let value_type_text = match &getter {
            Some(getter) => self.return_type_of_method(ty, getter),
            None => value_type_text,
        };

        let mut indexer_attrs: Vec<String> = Vec::new();
        if property.token != 0 {
            if let Some(custom_name) = self
                .at()
                .and_then(|a| a.get_indexer_name(ty.index, property.token))
            {
                indexer_attrs.push(attribute(
                    "System.Runtime.CompilerServices.IndexerName",
                    &[string_literal(&custom_name)],
                ));
            }
        }
        self.add_obsolete_attribute(&mut indexer_attrs, ty.index, property.token);
        let attrs_text = join_words(&indexer_attrs);
        let accessors_text = format!("{{ {} }}", accessor_list.join(" "));

        if let Some(specifier) = &explicit_indexer {
            return Some(Member::plain(
                format!(
                    "{attrs_text} {value_type_text} {specifier}.this[{}] {accessors_text}",
                    parameters.text
                )
                .trim()
                .to_string(),
            ));
        }

        let mut indexer_modifiers = extern_modifiers(
            self.method_modifiers(ty, &owner, is_interface, false),
            extern_indexer,
        );
        if indexer_read_only {
            indexer_modifiers.push("readonly".to_string());
        }

        Some(Member::plain(
            format!(
                "{attrs_text} {} {value_type_text} this[{}] {accessors_text}",
                indexer_modifiers.join(" "),
                parameters.text
            )
            .trim()
            .to_string(),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn accessor_decl(
        &self,
        kind: &str,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        bodies: &Bodies,
        is_interface: bool,
        is_auto: bool,
        owner: &MetadataMethodMember,
        indices: Option<&[String]>,
        extern_property_flag: bool,
        is_read_only_accessor: bool,
    ) -> String {
        let mut modifiers: Vec<String> = Vec::new();
        // 比属性本身窄的那个访问器要写出自己的访问级别。
        if access_of(Some(method)) < access_of(Some(owner)) {
            modifiers.extend(accessibility(method.flags as i32));
        }
        if is_read_only_accessor {
            modifiers.push("readonly".to_string());
        }
        let modifiers_text = modifiers.join(" ");

        // 自动属性：访问器就是读写后备字段，写成 `{ get; set; }` 与源码一致，也比一份
        // `return this.<X>k__BackingField;` 更准——那个字段本来就不该出现在源码里。
        if is_auto || is_interface || (method.flags as i32 & METHOD_ABSTRACT) != 0 {
            return format!("{modifiers_text} {kind};").trim().to_string();
        }

        // extern 属性的访问器没有体（`public extern float time { [MethodImpl(MethodImplOptions.InternalCall)] get; }`）。
        // 属性上的 extern 由 ExternProperty 决定：C# 不许一个访问器有体、另一个没有，所以两个访问器都是 extern 才这样写。
        if extern_property_flag && is_extern(method) {
            let attrs = join_words(&self.extern_attributes(ty, method));
            return format!("{attrs} {modifiers_text} {kind};")
                .trim()
                .to_string();
        }

        let rename = kind == "set" || kind == "init";
        let body = self.body(ty, method, bodies, rename, indices);
        format!("{modifiers_text} {kind} {}", stream_to_source(&body))
            .trim()
            .to_string()
    }

    fn setter_value_type(&self, setter: &MetadataMethodMember) -> String {
        if setter.parameter_count > 0
            && setter.parameter_start >= 0
            && (setter.parameter_start as usize) < self.model.parameters.len()
        {
            self.naming
                .render(self.model.parameters[setter.parameter_start as usize].type_index)
        } else {
            "object".to_string()
        }
    }

    fn accessor_member(
        &self,
        ty: &MetadataTypeMembers,
        relative: i32,
    ) -> Option<MetadataMethodMember> {
        if relative < 0 {
            return None;
        }
        let index = ty.methods.start + relative;
        if index >= 0 && (index as usize) < self.model.methods.len() {
            Some(self.model.methods[index as usize].clone())
        } else {
            None
        }
    }

    fn event(
        &self,
        ty: &MetadataTypeMembers,
        event: &MetadataEventMember,
        bodies: &Bodies,
        accessors: &mut HashSet<i32>,
        has_backing_field: bool,
    ) -> Option<(Member, bool)> {
        let add = self.accessor_member(ty, event.add)?;
        let remove = self.accessor_member(ty, event.remove)?;

        accessors.insert(add.index);
        accessors.insert(remove.index);
        let is_interface = (ty.flags as i32 & TYPE_INTERFACE) != 0 && is_slot(&add);
        let is_abstract = is_interface || (add.flags as i32 & METHOD_ABSTRACT) != 0;
        let explicit_specifier =
            explicit_of_method(&add, &event.name).or_else(|| explicit_of_method(&add, &add.name));

        // 自定义事件（非接口/非抽象、类型上没有同名后备字段）：
        // 只要源码没有同名后备字段，它就必然是自定义事件 `{ add { ... } remove { ... } }`；
        // 即使 add/remove 反编译失败，也应保留自定义事件壳（内含未反编译占位）而非降级成字段式事件（防 CS0070/CS0071 及丢失自定义语义）。
        // 仅当纯桩模式（bodies.Emitted.Count == 0 && bodies.Failures.Count == 0 && bodies.Addresses.Count == 0）且非显式接口事件时，
        // 仍按轻量字段式事件发射以保持桩简洁。
        let is_stub_only =
            bodies.emitted.is_empty() && bodies.failures.is_empty() && bodies.addresses.is_empty();
        if !is_abstract && !has_backing_field && (explicit_specifier.is_some() || !is_stub_only) {
            let event_name = if explicit_specifier.is_some() && event.name.contains('.') {
                member_of(&event.name)
            } else {
                event.name.clone()
            };
            let add_body = self.body(ty, &add, bodies, true, None);
            let remove_body = self.body(ty, &remove, bodies, true, None);
            let accessor_list = format!(
                "{{ add {} remove {} }}",
                stream_to_source(&add_body),
                stream_to_source(&remove_body)
            );
            let event_type = self.naming.render(event.type_index);
            let name_text = csharp_identifier(&event_name, "Event");
            if let Some(specifier) = &explicit_specifier {
                return Some((
                    Member::plain(
                        format!("event {event_type} {specifier}.{name_text} {accessor_list}")
                            .trim()
                            .to_string(),
                    ),
                    false,
                ));
            }
            let modifiers = self.method_modifiers(ty, &add, is_interface, true);
            return Some((
                Member::plain(
                    format!(
                        "{} event {event_type} {name_text} {accessor_list}",
                        modifiers.join(" ")
                    )
                    .trim()
                    .to_string(),
                ),
                false,
            ));
        }

        // 接口、抽象或字段式事件：`{ add; remove; }` 在接口里不合法；字段式事件的 add/remove 只是 Delegate.Combine/Remove + CAS。
        let modifiers = self.method_modifiers(ty, &add, is_interface, true);
        Some((
            Member::plain(
                format!(
                    "{} event {} {};",
                    modifiers.join(" "),
                    self.naming.render(event.type_index),
                    csharp_identifier(&event.name, "Event")
                )
                .trim()
                .to_string(),
            ),
            true,
        ))
    }

    fn method(
        &self,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        bodies: &Bodies,
        is_interface: bool,
        sole_constructor: bool,
    ) -> Option<String> {
        let body = bodies.emitted.get(&method.index);
        let mut parameters = self.parameters(
            ty,
            method,
            body,
            method.name == ".ctor" && needs_parameterless_construction(ty),
            None,
        );
        // 扩展方法：有 metadata 的 [ExtensionAttribute] 时对任意顶层非泛型静态类的静态方法标 `this`；
        // 无特性目录时保留对 GetAwaiter(x) 的兼容规则。
        let is_top_level_static_class = (method.flags as i32 & METHOD_STATIC) != 0
            && (ty.flags as i32 & TYPE_ABSTRACT) != 0
            && (ty.flags as i32 & TYPE_SEALED) != 0
            && ty.declaring_type_index < 0
            && self.naming.own_parameters(ty.index).is_empty();
        if is_top_level_static_class && !parameters.drafts.is_empty() {
            let first = &parameters.drafts[0];
            let first_type_is_pointer = first.type_text.trim_end().ends_with('*');
            if !first
                .modifiers
                .iter()
                .any(|m| matches!(m.as_str(), "this" | "out" | "params"))
                && first.default.is_none()
                && !first_type_is_pointer
                && (self
                    .at()
                    .is_some_and(|a| a.is_extension_method(ty.index, method.token))
                    || (method.name == "GetAwaiter" && parameters.drafts.len() == 1))
            {
                parameters.drafts[0].modifiers.insert(0, "this".to_string());
                parameters.rebuild();
            }
        }

        let mut modifiers = self.method_modifiers(ty, method, is_interface, true);
        let is_abstract = is_interface || (method.flags as i32 & METHOD_ABSTRACT) != 0;
        let is_extern = !is_abstract && is_extern(method);
        if is_extern {
            modifiers.push("extern".to_string());
        }

        let type_name = type_name_of(ty);

        if method.name == ".ctor" {
            let mut ctor_attrs: Vec<String> = Vec::new();
            if self
                .at()
                .is_some_and(|a| a.is_sets_required_members(ty.index, method.token))
            {
                ctor_attrs.push(simple_attribute(
                    "System.Diagnostics.CodeAnalysis.SetsRequiredMembers",
                ));
            }
            self.add_obsolete_attribute(&mut ctor_attrs, ty.index, method.token);
            let filtered_modifiers: Vec<String> = modifiers
                .iter()
                .filter(|token| !is_inheritance(*token))
                .cloned()
                .collect();
            let attrs_text = join_words(&ctor_attrs);
            let mods_text = filtered_modifiers.join(" ");
            if is_extern {
                // `public extern String(char[] value);`：体在运行时里（mscorlib 的 String 构造）。
                let mut all_attrs = ctor_attrs.clone();
                all_attrs.extend(self.extern_attributes(ty, method));
                return Some(
                    format!(
                        "{} {mods_text} {type_name}({});",
                        join_words(&all_attrs),
                        parameters.text
                    )
                    .trim()
                    .to_string(),
                );
            }

            let initializer_text = match (&body, &body.and_then(|b| b.initializer.clone())) {
                (Some(emitted), Some(initializer)) => {
                    let rewritten = self.declared_type_parameters_initializer(
                        initializer,
                        ty,
                        method,
                        &emitted.instance_arguments,
                        &emitted.instance_shared,
                    );
                    format!(" {} ", stream_to_source(&rewritten))
                }
                _ => String::new(),
            };

            let constructor_body = without_base_call(&self.body(ty, method, bodies, false, None));
            let body_empty = body_statements(&constructor_body).is_empty();
            // 空的、唯一的、无参的、访问级别和编译器默认的一样（非抽象类 public、抽象类 protected）：
            // 源码里不写，C# 编译器生成的就是它（ECMA-334 §15.11.5）。
            if body_empty
                && ctor_attrs.is_empty()
                && body.is_none_or(|b| b.initializer.is_none())
                && method.parameter_count == 0
                && sole_constructor
                && !ty.is_value_type()
                && !needs_parameterless_construction(ty)
                && access_of(Some(method))
                    == if (ty.flags as i32 & TYPE_ABSTRACT) != 0 {
                        0x04
                    } else {
                        0x06
                    }
            {
                return None;
            }
            return Some(
                format!(
                    "{attrs_text} {mods_text} {type_name}({}){initializer_text}{}",
                    parameters.text,
                    stream_to_source(&constructor_body)
                )
                .trim()
                .to_string(),
            );
        }

        if method.name == ".cctor" {
            let static_body = self.body(ty, method, bodies, false, None);
            // beforefieldinit 说明源码没有显式静态构造器，只有静态字段初始化器；写回字段之后剩空的就不发。
            if body_statements(&static_body).is_empty()
                && (ty.flags & TYPE_BEFORE_FIELD_INIT) != 0
                && bodies.emitted.contains_key(&method.index)
            {
                return None;
            }
            return Some(
                format!(
                    "static {type_name}({}) {}",
                    parameters.text,
                    stream_to_source(&static_body)
                )
                .trim()
                .to_string(),
            );
        }

        if is_destructor(self, ty, method) {
            let destructor_body =
                without_base_finalize(&self.body(ty, method, bodies, false, None));
            return Some(
                format!("~{type_name}() {}", stream_to_source(&destructor_body))
                    .trim()
                    .to_string(),
            );
        }

        let is_static_interface_operator =
            (ty.flags as i32 & TYPE_INTERFACE) != 0 && (method.flags as i32 & METHOD_STATIC) != 0;
        if (!is_abstract || is_static_interface_operator)
            && !is_extern
            && self
                .naming
                .parameters(method.generic_container_index)
                .is_empty()
        {
            let param_nodes: Vec<Option<Il2CppTypeNode>> = (method.parameter_start
                ..method.parameter_start + method.parameter_count.max(0))
                .map(|index| {
                    if index >= 0 && (index as usize) < self.model.parameters.len() {
                        self.naming
                            .node(self.model.parameters[index as usize].type_index)
                    } else {
                        None
                    }
                })
                .collect();
            let returned = self.naming.node(method.return_type_index);
            if let Some(sugar) = self.operator_of(ty, method, &param_nodes, returned.as_ref()) {
                let operator_body = if is_abstract {
                    None
                } else {
                    Some(self.body(ty, method, bodies, false, None))
                };
                return Some(self.operator_decl(
                    ty,
                    method,
                    &sugar,
                    &parameters,
                    operator_body.as_ref(),
                    &modifiers,
                ));
            }
        }

        let emitted_body = self.body(ty, method, bodies, false, None);
        if (CSharpUnsafeContexts::contains_await(&emitted_body) || body.is_some_and(|b| b.is_async))
            && !modifiers.iter().any(|m| m == "async")
        {
            modifiers.push("async".to_string());
        }

        let specifier = explicit_of_method(method, &method.name);
        let mut type_params = String::new();
        let mut constraints = String::new();
        let generics = self.naming.parameters(method.generic_container_index);
        if !generics.is_empty() {
            let records = self
                .naming
                .generic_parameters(method.generic_container_index);
            type_params = type_parameters_text(&generics, &records, false);
            // 重写方法和显式接口实现的约束从被重写的那个继承，C# 不许重复写接口/基类约束（CS0460），
            // 但对值类型约束的 `T?` 必须保留 `where T : struct`（防 CS0453）。
            if specifier.is_none() && !modifiers.iter().any(|m| m == "override") {
                constraints = self.constraints(ty.index, &generics, &records);
            } else {
                let override_clauses = override_constraints_text(&generics, &records);
                if !override_clauses.is_empty() {
                    constraints = override_clauses;
                }
            }
        }

        let mut method_attrs: Vec<String> = Vec::new();
        if is_extern {
            method_attrs.extend(self.extern_attributes(ty, method));
        }
        if let Some(at) = self.at() {
            for symbol in at.get_conditional_symbols(ty.index, method.token) {
                method_attrs.push(attribute(
                    "System.Diagnostics.Conditional",
                    &[string_literal(&symbol)],
                ));
            }
        }
        self.add_obsolete_attribute(&mut method_attrs, ty.index, method.token);
        let attrs_text = join_words(&method_attrs);

        let return_type = self.return_type_of_method(ty, method);
        let (modifiers_text, name_text) = if let Some(spec) = &specifier {
            let explicit_modifiers: Vec<String> = modifiers
                .iter()
                .filter(|m| matches!(m.as_str(), "async" | "unsafe"))
                .cloned()
                .collect();
            (
                explicit_modifiers.join(" "),
                format!(
                    "{spec}.{}",
                    csharp_identifier(&member_of(&method.name), "UnknownMethod")
                ),
            )
        } else {
            (
                modifiers.join(" "),
                csharp_identifier(&method.name, "UnknownMethod"),
            )
        };

        let tail = if is_abstract || is_extern {
            ";".to_string()
        } else {
            stream_to_source(&emitted_body)
        };
        Some(
            format!(
                "{attrs_text} {modifiers_text} {return_type} {name_text}{type_params}({}) {constraints} {tail}",
                parameters.text
            )
            .trim()
            .to_string(),
        )
    }

    /// <summary>
    /// 源码里没有体的方法：icall（<c>[MethodImpl(MethodImplOptions.InternalCall)] extern</c>，implFlags 的 InternalCall 位）和 P/Invoke
    /// （<c>[DllImport] extern</c>，flags 的 PinvokeImpl 位）。两个位都在 metadata 里（ECMA-335 II.23.1.10 / II.23.1.11）。
    /// 二进制里它们各有一段 il2cpp 生成的包装体（<c>static ftn; if (!ftn) ftn = il2cpp_codegen_resolve_icall("…"); return ftn(实参)</c>、
    /// P/Invoke 的封送与 <c>il2cpp_codegen_resolve_pinvoke</c>）——那是运行时的胶水，不是源码；照它反编译出来的是
    /// <c>call.indirect(实参, load.unknown(缓存指针的那一格))</c>（UnityEngine 各模块里几乎每个 extern 成员一处）。
    /// </summary>
    fn extern_attributes(
        &self,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
    ) -> Vec<String> {
        let mut lists: Vec<String> = Vec::new();
        if (method.implementation_flags as i32 & METHOD_IMPL_INTERNAL_CALL) != 0 {
            lists.push(attribute(
                "System.Runtime.CompilerServices.MethodImpl",
                &["System.Runtime.CompilerServices.MethodImplOptions.InternalCall".to_string()],
            ));
        }

        if (method.flags as i32 & METHOD_PINVOKE) != 0 {
            if let Some(dll_import) = self
                .at()
                .and_then(|a| a.get_dll_import(ty.index, method.token))
            {
                if !dll_import.dll_name.is_empty() {
                    let mut args = vec![string_literal(&dll_import.dll_name)];
                    if let Some(entry_point) = &dll_import.entry_point {
                        if !entry_point.is_empty() {
                            args.push(named_argument("EntryPoint", &string_literal(entry_point)));
                        }
                    }
                    if let Some(cc) = dll_import.calling_convention {
                        if let Some(expr) = calling_convention_syntax(cc) {
                            args.push(named_argument("CallingConvention", &expr));
                        }
                    }
                    if let Some(cs) = dll_import.char_set {
                        if let Some(expr) = char_set_syntax(cs) {
                            args.push(named_argument("CharSet", &expr));
                        }
                    }
                    if dll_import.exact_spelling {
                        args.push(named_argument("ExactSpelling", "true"));
                    }
                    if dll_import.set_last_error {
                        args.push(named_argument("SetLastError", "true"));
                    }
                    lists.push(attribute("System.Runtime.InteropServices.DllImport", &args));
                }
            }
        }

        lists
    }

    /// metadata 里的运算符方法写回运算符声明。判定集中在 `CSharpOperators.Shape`
    /// 与下面的条件里（C# `CSharpOperators.Shape/Classify` 同一套表）。
    fn operator_of(
        &self,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        parameters: &[Option<Il2CppTypeNode>],
        returned: Option<&Il2CppTypeNode>,
    ) -> Option<super::csharp_operators::CSharpOperator> {
        if (method.flags as i32 & METHOD_STATIC) == 0
            || (method.flags as i32 & METHOD_SPECIAL_NAME) == 0
            || (method.flags as i32 & METHOD_ACCESS_MASK) != METHOD_PUBLIC
        {
            return None;
        }
        let shape = CSharpOperators::shape(&method.name)?;
        if parameters.len() as i32 != shape.arity || returned.is_none() {
            return None;
        }
        // C# 7.2+ 允许运算符参数带 `in` 修饰符（byref 且仅带 ParameterIn），仅拒绝 ref / out / 指针。
        if parameters.iter().any(|parameter| match parameter {
            None => true,
            Some(p) => {
                p.kind == PTR
                    || ((p.by_ref || p.kind == BY_REF_KIND)
                        && !((p.attributes & PARAMETER_IN) != 0
                            && (p.attributes & PARAMETER_OUT) == 0))
            }
        }) {
            return None;
        }

        let operands: Vec<Il2CppTypeNode> = parameters
            .iter()
            .map(|p| p.clone().expect("checked above"))
            .collect();
        let returned = returned.expect("checked above");

        let owner = |node: &Il2CppTypeNode| {
            node.type_definition_index == Some(ty.index)
                && (node.kind == CLASS
                    || node.kind == VALUE_TYPE
                    || (node.kind == GENERIC_INSTANCE
                        && node
                            .generic_arguments
                            .iter()
                            .all(|argument| argument.kind == VAR)))
        };
        let nullable = |node: &Il2CppTypeNode| {
            node.kind == GENERIC_INSTANCE
                && node.type_definition_index.is_some_and(|definition| {
                    self.model
                        .type_at(definition)
                        .is_some_and(|t| t.namespace == "System" && t.name == "Nullable`1")
                })
        };
        let underlying = |node: &Il2CppTypeNode| -> Il2CppTypeNode {
            if nullable(node) && node.generic_arguments.len() == 1 {
                node.generic_arguments[0].clone()
            } else {
                node.clone()
            }
        };
        let value_ok = |node: &Il2CppTypeNode| node.kind != VOID_KIND && !nullable(node);
        let converts = |node: &Il2CppTypeNode| {
            let core = underlying(node);
            core.kind != VOID_KIND && core.kind != OBJECT_KIND && !nullable(&core)
        };

        let found = match shape.kind {
            CSharpOperatorKind::Conversion => {
                converts(returned)
                    && converts(&operands[0])
                    && self.naming.render_node(&underlying(returned))
                        != self.naming.render_node(&underlying(&operands[0]))
                    && (owner(returned) || owner(&operands[0]))
            }
            CSharpOperatorKind::Binary => {
                operands.iter().all(value_ok) && operands.iter().any(owner)
            }
            CSharpOperatorKind::Unary => {
                owner(&operands[0])
                    && (!CSharpOperators::must_produce_owner(shape.token) || owner(returned))
            }
        };
        if found {
            Some(super::csharp_operators::CSharpOperator {
                kind: shape.kind,
                token: shape.token.to_string(),
                metadata_name: method.name.clone(),
            })
        } else {
            None
        }
    }

    fn operator_decl(
        &self,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        sugar: &super::csharp_operators::CSharpOperator,
        parameters: &ParameterList,
        body: Option<&TokenStream>,
        base_modifiers: &[String],
    ) -> String {
        let is_interface = (ty.flags as i32 & TYPE_INTERFACE) != 0;
        let mut mod_list: Vec<String> = Vec::new();
        if !is_interface {
            mod_list.push("public".to_string());
            mod_list.push("static".to_string());
        } else {
            mod_list.extend(base_modifiers.iter().cloned());
            if !mod_list.iter().any(|t| t == "static") {
                mod_list.insert(0, "static".to_string());
            }
        }

        let is_checked = CSharpOperators::is_checked(&sugar.metadata_name);
        let checked_text = if is_checked { "checked " } else { "" };
        let tail = match body {
            Some(body) => stream_to_source(body),
            None => ";".to_string(),
        };

        if sugar.kind == CSharpOperatorKind::Conversion {
            let keyword = if sugar.token == "implicit" {
                "implicit"
            } else {
                "explicit"
            };
            // C# conversion operators are always `public static`.
            return format!(
                "public static {keyword} operator {checked_text}{}({}) {tail}",
                self.return_type_of_method(ty, method),
                parameters.text
            )
            .trim()
            .to_string();
        }

        format!(
            "{} {} {checked_text}operator {}({}) {tail}",
            mod_list.join(" "),
            self.return_type_of_method(ty, method),
            sugar.token,
            parameters.text
        )
        .trim()
        .to_string()
    }

    fn plan_field_initializers(
        &self,
        ty: &MetadataTypeMembers,
        bodies: &Bodies,
        is_interface: bool,
        backing: &HashMap<String, String>,
    ) -> InitializerPlan {
        let mut fields: HashMap<String, String> = HashMap::new();
        if is_interface
            || ty.is_value_type()
            || is_compiler_generated_nested_type(Some(&ty.name))
            || needs_parameterless_construction(ty)
        {
            return InitializerPlan {
                bodies: bodies.clone(),
                fields,
            };
        }

        // Unique field declarations by name (duplicates drop the name entirely).
        let field_items = range_items(&ty.fields, &self.model.fields);
        let mut declared: HashMap<String, (MetadataFieldMember, i32)> = HashMap::new();
        {
            let mut counts: HashMap<String, usize> = HashMap::new();
            for field in &field_items {
                *counts.entry(field.name.clone()).or_insert(0) += 1;
            }
            for (index, field) in field_items.iter().enumerate() {
                if counts[&field.name] == 1 {
                    declared.insert(field.name.clone(), (field.clone(), index as i32));
                }
            }
        }

        let mut replaced: HashMap<i32, CSharpMethodBody> = HashMap::new();
        let methods = range_items(&ty.methods, &self.model.methods);
        let constructors: Vec<MetadataMethodMember> = methods
            .iter()
            .filter(|m| m.name == ".ctor" && (m.flags as i32 & METHOD_STATIC) == 0)
            .cloned()
            .collect();

        if constructors.len() == 1 {
            self.take_initializers(
                ty,
                bodies,
                &constructors[0],
                false,
                &declared,
                backing,
                &mut fields,
                &mut replaced,
            );
        } else if constructors.len() > 1 {
            // 多构造器类：所有非 `: this(...)` 构造器在调用 `: base(...)` 前若具有完全一致的字段初始化前缀，
            // 将该公共前缀提回字段声明（否则留在构造体里会在基类虚调用后才执行，引发 NullReferenceException！）。
            self.take_shared_instance_initializers(
                ty,
                bodies,
                &constructors,
                &declared,
                backing,
                &mut fields,
                &mut replaced,
            );
        }

        let cctor = methods.iter().find(|m| m.name == ".cctor").cloned();
        if (ty.flags & TYPE_BEFORE_FIELD_INIT) != 0 {
            if let Some(cctor) = &cctor {
                let without_empty = bodies
                    .emitted
                    .get(&cctor.index)
                    .and_then(|b| b.without_field_initializers.as_deref())
                    .is_some_and(|rest| body_statements(&rest.body).is_empty());
                if without_empty {
                    self.take_initializers(
                        ty,
                        bodies,
                        cctor,
                        true,
                        &declared,
                        backing,
                        &mut fields,
                        &mut replaced,
                    );
                }
            }
        }

        if replaced.is_empty() {
            return InitializerPlan {
                bodies: bodies.clone(),
                fields,
            };
        }

        let mut new_bodies = bodies.clone();
        for (index, body) in replaced {
            new_bodies.emitted.insert(index, body);
        }
        InitializerPlan {
            bodies: new_bodies,
            fields,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn take_initializers(
        &self,
        ty: &MetadataTypeMembers,
        bodies: &Bodies,
        method: &MetadataMethodMember,
        is_static: bool,
        declared: &HashMap<String, (MetadataFieldMember, i32)>,
        backing: &HashMap<String, String>,
        fields: &mut HashMap<String, String>,
        replaced: &mut HashMap<i32, CSharpMethodBody>,
    ) {
        let Some(emitted) = bodies.emitted.get(&method.index) else {
            return;
        };
        if emitted.field_initializers.is_empty() {
            return;
        }
        let Some(rest) = &emitted.without_field_initializers else {
            return;
        };

        let mut last = -1;
        let mut ordered = true;
        for initializer in &emitted.field_initializers {
            let Some(entry) = declared.get(&initializer.field) else {
                return;
            };
            if backing.contains_key(&initializer.field) {
                return;
            }
            let attributes = self
                .naming
                .node(entry.0.type_index)
                .map(|n| n.attributes)
                .unwrap_or(0);
            if (((attributes & FIELD_STATIC) != 0) != is_static)
                || (attributes & FIELD_LITERAL) != 0
            {
                return;
            }
            ordered &= entry.1 > last;
            last = entry.1;
        }

        if !ordered && !emitted.field_initializers.iter().all(|i| i.pure) {
            return;
        }

        for initializer in &emitted.field_initializers {
            let analysed = bodies.emitted.get(&method.index);
            let instance_arguments: &[String] = analysed
                .map(|b| b.instance_arguments.as_slice())
                .unwrap_or(&[]);
            let instance_shared: &[bool] = analysed
                .map(|b| b.instance_shared.as_slice())
                .unwrap_or(&[]);
            let rewritten = self.declared_type_parameters_value(
                &initializer.value,
                ty,
                instance_arguments,
                instance_shared,
            );
            fields.insert(initializer.field.clone(), stream_to_source(&rewritten));
        }
        replaced.insert(method.index, (**rest).clone());
    }

    #[allow(clippy::too_many_arguments)]
    fn take_shared_instance_initializers(
        &self,
        ty: &MetadataTypeMembers,
        bodies: &Bodies,
        ctors: &[MetadataMethodMember],
        declared: &HashMap<String, (MetadataFieldMember, i32)>,
        backing: &HashMap<String, String>,
        fields: &mut HashMap<String, String>,
        replaced: &mut HashMap<i32, CSharpMethodBody>,
    ) {
        let mut base_chained: Vec<(MetadataMethodMember, CSharpMethodBody)> = Vec::new();
        for ctor in ctors {
            let Some(emitted_ctor) = bodies.emitted.get(&ctor.index) else {
                return;
            };
            // `: this(...)` 构造器不重复执行字段初始化器。
            if emitted_ctor
                .initializer
                .as_ref()
                .is_some_and(|init| stream_is_this_initializer(init))
            {
                continue;
            }
            if emitted_ctor.field_initializers.is_empty()
                || emitted_ctor.without_field_initializers.is_none()
            {
                return;
            }
            base_chained.push((ctor.clone(), emitted_ctor.clone()));
        }

        if base_chained.is_empty() {
            return;
        }

        let first_inits = base_chained[0].1.field_initializers.clone();
        // 仅当全部 `: base(...)` 构造器具有完全相同的字段初始化器序列时安全提回。
        for (_, other_body) in base_chained.iter().skip(1) {
            if other_body.field_initializers.len() != first_inits.len() {
                return;
            }
            for (a, b) in first_inits.iter().zip(other_body.field_initializers.iter()) {
                if a.field != b.field
                    // C# compares NormalizeWhitespace().ToFullString(); token
                    // normalized text is the token-stream equivalent.
                    || normalized_text(&a.value) != normalized_text(&b.value)
                {
                    return;
                }
            }
        }

        let mut last = -1;
        let mut ordered = true;
        for initializer in &first_inits {
            let Some(entry) = declared.get(&initializer.field) else {
                return;
            };
            if backing.contains_key(&initializer.field) {
                return;
            }
            let field_attrs = self
                .naming
                .node(entry.0.type_index)
                .map(|n| n.attributes)
                .unwrap_or(0);
            if (field_attrs & (FIELD_STATIC | FIELD_LITERAL)) != 0 {
                return;
            }
            ordered &= entry.1 > last;
            last = entry.1;
        }

        if !ordered && !first_inits.iter().all(|i| i.pure) {
            return;
        }

        let sample_body = &base_chained[0].1;
        for initializer in &first_inits {
            let rewritten = self.declared_type_parameters_value(
                &initializer.value,
                ty,
                &sample_body.instance_arguments,
                &sample_body.instance_shared,
            );
            fields.insert(initializer.field.clone(), stream_to_source(&rewritten));
        }

        for (ctor, emitted_ctor) in &base_chained {
            if let Some(rest) = &emitted_ctor.without_field_initializers {
                replaced.insert(ctor.index, (**rest).clone());
            }
        }
    }

    /// 方法体：反编译出来了就用它，没出来就留一句抛出，并把地址与原因写在注释里——读的人得
    /// 知道这里少的是什么，而不是以为这个方法本来就是空的。
    fn body(
        &self,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        bodies: &Bodies,
        rename: bool,
        indices: Option<&[String]>,
    ) -> TokenStream {
        // 状态机没有折回宿主方法、输出还引用着它时只保留声明：MoveNext 的体是为内联进宿主分析的
        // （this 已按宿主改写、状态分发保留原样），单独发出来既读不懂也编不过。
        if method.name == "MoveNext"
            && DisplayClassLambdaFolding::is_state_machine_name(Some(&ty.name))
        {
            let message = format!("{}::MoveNext 未折回宿主方法", escape(&ty.full_name()));
            let mut stream = token_stream_from_text(&format!(
                "{{ throw new System.NotImplementedException({}); }}",
                string_literal(&message)
            ));
            attach_leading_comment(
                &mut stream,
                "// 状态机没有折回宿主方法：这里只保留声明，体依赖宿主上下文，单独发出来是错的",
            );
            return stream;
        }

        if let Some(emitted) = bodies.emitted.get(&method.index) {
            let mut body = self.declared_type_parameters_block(
                &emitted.body,
                ty,
                method,
                &emitted.instance_arguments,
                &emitted.instance_shared,
            );
            if let Some(indices) = indices {
                // 索引器：下标形参按声明的名字，set 的最后一个固定叫 value；体里用的名字不同就在开头接上。
                let mut aliases: Vec<TokenStream> = Vec::new();
                for (slot, name) in emitted.parameter_names.iter().enumerate() {
                    let declared_name = if slot < indices.len() {
                        Some(indices[slot].clone())
                    } else if rename {
                        Some("value".to_string())
                    } else {
                        None
                    };
                    if let Some(declared_name) = declared_name {
                        if &declared_name != name {
                            aliases.push(token_stream_from_text(&format!(
                                "var {name} = {declared_name};"
                            )));
                        }
                    }
                }
                if !aliases.is_empty() {
                    body = prepend_statements(body, &aliases);
                }
                return body;
            }

            // set／add／remove 的形参在 C# 里固定叫 value，反编译时它叫什么都得接上去。
            if rename {
                if let Some(first) = emitted.parameter_names.first() {
                    if first != "value" {
                        let alias = token_stream_from_text(&format!("var {first} = value;"));
                        body = prepend_statements(body, &[alias]);
                    }
                }
            }
            return body;
        }

        let reason = bodies
            .failures
            .get(&method.index)
            .cloned()
            .unwrap_or_default();
        let address = bodies.addresses.get(&method.index).copied().unwrap_or(0);
        let note = if address != 0 {
            format!("// 未反编译：0x{address:X}")
        } else {
            "// 未反编译：这个方法在本二进制里没有机器码（抽象、接口或被裁剪）".to_string()
        };
        let comment = if reason.is_empty() {
            note
        } else {
            format!("{note}：{}", escape(&reason))
        };
        let mut stream = token_stream_from_text(&format!(
            "{{ throw new System.NotImplementedException(\"{}\"); }}",
            format_args!(
                "{}::{} 未反编译",
                escape(&ty.full_name()),
                escape(&method.name)
            )
        ));
        attach_leading_comment(&mut stream, &comment);
        stream
    }

    /// 方法体里的泛型形参在事实库里只有位置（<see cref="FactDbSemanticAdapters"/> 写成 <c>T</c> / <c>T1</c> / <c>T2</c>…），声明的名字在 metadata
    /// 的泛型容器里：<c>GetViewport&lt;t&gt;()</c>、<c>ToEnum&lt;TEnum&gt;()</c> 的体以前写着 <c>typeof(T)</c>、<c>sizeof(T)</c>（CS0246）。
    /// 只有一层泛型时占位指的就是那一层，类型位置上的占位换成那一层声明的名字（与形参表同一个清洗）。两层都泛型时分不出占位是哪一层的，
    /// 体里有叫占位名的局部 / 形参时也不动。
    fn declared_type_parameters_block(
        &self,
        body: &TokenStream,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        instance: &[String],
        shared: &[bool],
    ) -> TokenStream {
        let own = self.naming.parameters(method.generic_container_index);
        let outer = self.naming.parameters(ty.generic_container_index);
        if own.is_empty() && outer.is_empty() {
            return body.clone();
        }

        let mut body = body.clone();
        if own.is_empty() && instance.len() == outer.len() {
            let declared: Vec<String> = outer
                .iter()
                .map(|name| csharp_identifier(name, "T"))
                .collect();
            body = instance_type_arguments_rewriter(
                &body,
                instance,
                shared,
                &declared,
                &self.own_and_enclosing_names(ty),
            );
        }

        let mut names: HashMap<String, String> = HashMap::new();
        if !own.is_empty() && !outer.is_empty() {
            // 双重泛型 C<T>.M<U>：方法级占位 TM/TM1… 始终无歧义映射到 own；
            // 仅当方法体实际使用了消歧后的 TM 占位时，才把 T/T1… 映射到 outer（若体里只有裸 T 且无 TM，分不清来自类还是方法，保留不动）。
            let uses_method_placeholders = body.tokens.iter().any(|token| {
                let text = &token.text;
                text == "TM"
                    || (text.len() > 2
                        && text.starts_with("TM")
                        && text.as_bytes()[2].is_ascii_digit())
            });
            if uses_method_placeholders {
                for (slot, name) in outer.iter().enumerate() {
                    names.insert(
                        if slot == 0 {
                            "T".to_string()
                        } else {
                            format!("T{slot}")
                        },
                        csharp_identifier(name, "T"),
                    );
                }
            }
            for (slot, name) in own.iter().enumerate() {
                names.insert(
                    if slot == 0 {
                        "TM".to_string()
                    } else {
                        format!("TM{slot}")
                    },
                    csharp_identifier(name, "T"),
                );
            }
        } else {
            let declared = if own.is_empty() { &outer } else { &own };
            for (slot, name) in declared.iter().enumerate() {
                names.insert(
                    if slot == 0 {
                        "T".to_string()
                    } else {
                        format!("T{slot}")
                    },
                    csharp_identifier(name, "T"),
                );
            }
        }

        // Token approximation of the C# guard (a declarator/parameter token with a
        // placeholder name): only `var <placeholder>` is detected.
        let declares_placeholder = body
            .tokens
            .windows(2)
            .any(|pair| pair[0].text == "var" && names.contains_key(&pair[1].text));
        if declares_placeholder {
            return body;
        }

        type_parameter_placeholders_rewriter(&body, &names)
    }

    /// 构造器初始化器（<c>: this(...)</c> / <c>: base(...)</c>）里的泛型占位同样换成声明名。
    fn declared_type_parameters_initializer(
        &self,
        initializer: &TokenStream,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        instance: &[String],
        shared: &[bool],
    ) -> TokenStream {
        let own = self.naming.parameters(method.generic_container_index);
        let outer = self.naming.parameters(ty.generic_container_index);
        if own.is_empty() && outer.is_empty() {
            return initializer.clone();
        }

        let mut result = initializer.clone();
        if own.is_empty() && instance.len() == outer.len() {
            let declared: Vec<String> = outer
                .iter()
                .map(|name| csharp_identifier(name, "T"))
                .collect();
            result = instance_type_arguments_rewriter(
                &result,
                instance,
                shared,
                &declared,
                &self.own_and_enclosing_names(ty),
            );
        }

        let mut names: HashMap<String, String> = HashMap::new();
        if !own.is_empty() && !outer.is_empty() {
            for (slot, name) in outer.iter().enumerate() {
                names.insert(
                    if slot == 0 {
                        "T".to_string()
                    } else {
                        format!("T{slot}")
                    },
                    csharp_identifier(name, "T"),
                );
            }
            for (slot, name) in own.iter().enumerate() {
                names.insert(
                    if slot == 0 {
                        "TM".to_string()
                    } else {
                        format!("TM{slot}")
                    },
                    csharp_identifier(name, "T"),
                );
            }
        } else {
            let declared = if own.is_empty() { &outer } else { &own };
            for (slot, name) in declared.iter().enumerate() {
                names.insert(
                    if slot == 0 {
                        "T".to_string()
                    } else {
                        format!("T{slot}")
                    },
                    csharp_identifier(name, "T"),
                );
            }
        }

        type_parameter_placeholders_rewriter(&result, &names)
    }

    /// 字段初值是从构造体里提出来的，体里的占位同样要换成这个类型声明的名字（<c>_dic = new Dictionary&lt;T, T1&gt;()</c>）。
    fn declared_type_parameters_value(
        &self,
        value: &TokenStream,
        ty: &MetadataTypeMembers,
        instance: &[String],
        shared: &[bool],
    ) -> TokenStream {
        let declared_params = self.naming.parameters(ty.generic_container_index);
        if declared_params.is_empty() {
            return value.clone();
        }

        let mut names: HashMap<String, String> = HashMap::new();
        for (slot, name) in declared_params.iter().enumerate() {
            names.insert(
                if slot == 0 {
                    "T".to_string()
                } else {
                    format!("T{slot}")
                },
                csharp_identifier(name, "T"),
            );
        }

        let mut result = type_parameter_placeholders_rewriter(value, &names);
        if instance.len() == declared_params.len() {
            let declared: Vec<String> = declared_params
                .iter()
                .map(|name| csharp_identifier(name, "T"))
                .collect();
            result = instance_type_arguments_rewriter(
                &result,
                instance,
                shared,
                &declared,
                &self.own_and_enclosing_names(ty),
            );
        }
        result
    }

    /// 这个类型自己和它外面各层声明时用的名字：体里写「本类型的这个实例」时泛型名的标识符只能是其中之一。
    fn own_and_enclosing_names(&self, ty: &MetadataTypeMembers) -> HashSet<String> {
        let mut names: HashSet<String> = HashSet::new();
        let mut level = Some(ty.clone());
        for _ in 0..16 {
            let Some(current) = level else {
                break;
            };
            names.insert(type_name_of(&current));
            level = self
                .declaring_types
                .get(&current.index)
                .and_then(|outer| self.model.type_at(*outer).cloned());
        }
        names
    }

    fn method_modifiers(
        &self,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
        is_interface: bool,
        include_struct_read_only: bool,
    ) -> Vec<String> {
        if is_interface {
            // C# 11 `static abstract` 接口成员：metadata 带 Static | Abstract，绝不可丢掉 static abstract 退成实例槽！
            if (method.flags as i32 & METHOD_STATIC) != 0 {
                return vec!["static".to_string(), "abstract".to_string()];
            }
            return Vec::new();
        }

        // 状态机把 IEnumerator.MoveNext / IAsyncStateMachine.SetStateMachine 标成 private。
        // C# 里 private 不能满足接口；提到 public，导入的嵌套类型才能编过。
        if promotes_private_interface_method(ty, method) {
            return vec!["public".to_string()];
        }

        let mut modifiers = accessibility(method.flags as i32);
        if (method.flags as i32 & METHOD_STATIC) != 0 {
            modifiers.push("static".to_string());
            // C# 11 `static virtual` 接口默认实现成员（非 abstract、带 Virtual 且非 Final）。
            if (ty.flags as i32 & TYPE_INTERFACE) != 0
                && (method.flags as i32 & METHOD_VIRTUAL) != 0
                && (method.flags as i32 & METHOD_FINAL) == 0
            {
                modifiers.push("virtual".to_string());
            }
            return modifiers;
        }

        // 值类型不能声明新的虚槽（接口实现的 final|virtual 必须丢掉），但覆写 System.Object 的
        // Equals(object) / GetHashCode() / ToString() 必须保留 override（否则破坏虚分派并报 CS0114）。
        if ty.is_value_type() {
            if (method.flags as i32 & METHOD_NEW_SLOT) == 0
                && (method.flags as i32 & METHOD_VIRTUAL) != 0
                && self.overrides_object_method(method)
            {
                modifiers.push("override".to_string());
            }

            if include_struct_read_only
                && method.name != ".ctor"
                && method.name != ".cctor"
                && !self.at().is_some_and(|a| a.is_read_only_struct(ty.index))
                && self
                    .at()
                    .is_some_and(|a| a.is_read_only_method(ty.index, method.token))
            {
                modifiers.push("readonly".to_string());
            }

            return modifiers;
        }

        // 覆写的前提是这个方法自己是虚的：非虚的同名成员（`public new SphereCollider Collider`，返回类型都和基类的 Collider 不同）没有 NewSlot 位，
        // 只看「没开新槽 + 基类有同名虚成员」会写成 override（actor-controller BodySphere / BodyCapsule，CS1715）。
        // C# 9+ 协变返回覆写（`public override Derived Clone()`）在 IL 中同时带 Virtual | NewSlot 以及 [PreserveBaseOverridesAttribute]
        // 或在派生类 VTable 中覆写基类同签名不同返回类型的虚槽，同样必须发射 override 而非 virtual！
        let reuse = (method.flags as i32 & METHOD_NEW_SLOT) == 0
            && (method.flags as i32 & (METHOD_VIRTUAL | METHOD_ABSTRACT)) != 0;
        let covariant_override = (method.flags as i32 & METHOD_NEW_SLOT) != 0
            && (method.flags as i32 & METHOD_VIRTUAL) != 0
            && (self
                .at()
                .is_some_and(|a| a.is_preserve_base_overrides(ty.index, method.token))
                || self.overrides_covariantly(ty, method));
        let overrides = (reuse && self.overrides(ty, method)) || covariant_override;
        if (method.flags as i32 & METHOD_ABSTRACT) != 0 {
            // 抽象覆写（`public abstract override void Foo();`）：只写 override 会触发 CS0501（无方法体却不带 abstract）。
            modifiers.push("abstract".to_string());
            if overrides {
                modifiers.push("override".to_string());
            }
            return modifiers;
        }

        if overrides {
            if (method.flags as i32 & METHOD_FINAL) != 0 {
                modifiers.push("sealed".to_string());
            }
            modifiers.push("override".to_string());
        } else if (method.flags as i32 & METHOD_VIRTUAL) != 0
            && (method.flags as i32 & METHOD_FINAL) == 0
        {
            modifiers.push("virtual".to_string());
        }

        modifiers
    }

    /// 检测 C# 9+ 协变返回覆写（IL 标有 Virtual|NewSlot，返回类型为基类虚方法返回类型的更派生子类型）：
    /// 基类链上存在同签名非 final 虚/抽象方法、返回类型不同且派生方法返回类型可赋给基类返回类型（继承链可达）时返回 true。
    fn overrides_covariantly(
        &self,
        ty: &MetadataTypeMembers,
        method: &MetadataMethodMember,
    ) -> bool {
        if method.return_type_index < 0 {
            return false;
        }
        let Some(derived_return_def) = self.definition_of(method.return_type_index) else {
            return false;
        };
        let method_generic_arity = self.naming.parameters(method.generic_container_index).len();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = self.base_of(ty);
        while let Some(parent) = current {
            if !seen.insert(parent.index) {
                break;
            }
            for candidate in range_items(&parent.methods, &self.model.methods) {
                if candidate.name == method.name
                    && candidate.parameter_count == method.parameter_count
                    && (candidate.flags as i32 & (METHOD_VIRTUAL | METHOD_ABSTRACT)) != 0
                    && (candidate.flags as i32 & METHOD_FINAL) == 0
                    && self
                        .naming
                        .parameters(candidate.generic_container_index)
                        .len()
                        == method_generic_arity
                    && self.parameters_match_for_override(&candidate, method)
                    && candidate.return_type_index != method.return_type_index
                {
                    if let Some(base_return_def) = self.definition_of(candidate.return_type_index) {
                        if base_return_def != derived_return_def
                            && self.derives_from_type_def(derived_return_def, base_return_def)
                        {
                            return true;
                        }
                    }
                }
            }
            current = self.base_of(&parent);
        }
        false
    }

    fn derives_from_type_def(&self, derived_def_index: i32, base_def_index: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = self.model.type_at(derived_def_index).cloned();
        while let Some(current_type) = current {
            if !seen.insert(current_type.index) {
                return false;
            }
            if current_type.index == base_def_index {
                return true;
            }
            current = self.base_of(&current_type);
        }
        false
    }

    /// 这个方法是不是覆写基类的成员。只按 il2cpp 的 <c>REUSE_SLOT</c> 位写 <c>override</c> 是不够的：
    /// 基类里没有可覆写的同名且同签名成员时，<c>override</c> 直接编不过（CS0115）。
    fn overrides(&self, ty: &MetadataTypeMembers, method: &MetadataMethodMember) -> bool {
        let method_generic_arity = self.naming.parameters(method.generic_container_index).len();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = self.base_of(ty);
        while let Some(parent) = current {
            if !seen.insert(parent.index) {
                break;
            }
            for candidate in range_items(&parent.methods, &self.model.methods) {
                if candidate.name == method.name
                    && candidate.parameter_count == method.parameter_count
                    && (candidate.flags as i32 & (METHOD_VIRTUAL | METHOD_ABSTRACT)) != 0
                    && (candidate.flags as i32 & METHOD_FINAL) == 0
                    && self
                        .naming
                        .parameters(candidate.generic_container_index)
                        .len()
                        == method_generic_arity
                    && self.parameters_match_for_override(&candidate, method)
                {
                    return true;
                }
            }
            current = self.base_of(&parent);
        }

        // 基类链的尽头 System.Object 在类型图里不是类型定义节点，它的几个虚方法上面查不到（匿名类型的 Equals / ToString 写成 virtual，密封类型里 CS0549）。
        (method.flags as i32 & METHOD_VIRTUAL) != 0 && self.overrides_object_method(method)
    }

    fn overrides_object_method(&self, method: &MetadataMethodMember) -> bool {
        self.naming
            .parameters(method.generic_container_index)
            .is_empty()
            && ((matches!(
                method.name.as_str(),
                "ToString" | "GetHashCode" | "Finalize"
            ) && method.parameter_count == 0)
                || (method.name == "Equals"
                    && method.parameter_count == 1
                    && self.is_object_parameter(method, 0)))
    }

    fn is_object_parameter(&self, method: &MetadataMethodMember, slot: i32) -> bool {
        let index = method.parameter_start + slot;
        if index < 0 || (index as usize) >= self.model.parameters.len() {
            return false;
        }
        let type_index = self.model.parameters[index as usize].type_index;
        let node = self.naming.node(type_index);
        if is_by_ref_node(node.as_ref()) {
            return false;
        }
        matches!(
            self.naming.render(type_index).as_str(),
            "object" | "System.Object"
        )
    }

    fn parameters_match_for_override(
        &self,
        base_method: &MetadataMethodMember,
        derived_method: &MetadataMethodMember,
    ) -> bool {
        for slot in 0..derived_method.parameter_count {
            let base_index = base_method.parameter_start + slot;
            let derived_index = derived_method.parameter_start + slot;
            if base_index < 0
                || (base_index as usize) >= self.model.parameters.len()
                || derived_index < 0
                || (derived_index as usize) >= self.model.parameters.len()
            {
                return false;
            }
            let base_type_index = self.model.parameters[base_index as usize].type_index;
            let derived_type_index = self.model.parameters[derived_index as usize].type_index;
            if base_type_index == derived_type_index {
                continue;
            }
            let base_node = self.naming.node(base_type_index);
            let derived_node = self.naming.node(derived_type_index);
            let (Some(base_node), Some(derived_node)) = (&base_node, &derived_node) else {
                // 无 Il2CppType 图（轻量单测模型）时无法进一步比对参数类型，按个数匹配放行。
                continue;
            };
            if base_node.by_ref != derived_node.by_ref {
                return false;
            }
            // 泛型基类的形参位置（Var/MVar）在派生类里可被实例化为具体类型或对应位置形参。
            if contains_generic_var(base_node) {
                continue;
            }
            if self.naming.render(base_type_index) != self.naming.render(derived_type_index) {
                return false;
            }
        }
        true
    }

    fn base_of(&self, ty: &MetadataTypeMembers) -> Option<MetadataTypeMembers> {
        if ty.parent_type_index < 0 {
            return None;
        }
        let index = self
            .naming
            .node(ty.parent_type_index)?
            .type_definition_index?;
        self.model.type_at(index).cloned()
    }
}

// ---------------------------------------------------------------------------
// Small ports of the helpers the C# shell emitter calls from sibling Emit files:
// CSharpConstants.Literal / CSharpLiteralSuffix.Plain / EnumMemberNamer.TryMemberOf
// / CSharpOperators.Shape + IsChecked/MustProduceOwner, plus attribute text builders.
// ---------------------------------------------------------------------------

enum ConstValue {
    Blob(BlobValue),
    Decimal(String),
}

impl ConstValue {
    fn literal(&self) -> Option<String> {
        match self {
            ConstValue::Blob(blob) => blob_literal(blob),
            ConstValue::Decimal(text) => Some(format!("{text}m")),
        }
    }

    fn plain_text(&self) -> String {
        match self {
            ConstValue::Blob(blob) => blob_plain_text(blob).unwrap_or_default(),
            ConstValue::Decimal(text) => format!("{text}m"),
        }
    }
}

/// `CSharpConstants.Literal` spelling (Roslyn `SyntaxFactory.Literal` text rules):
/// uint gets `U`, long gets `L`, ulong gets `UL`; non-finite floats become
/// `float.NaN` / `float.PositiveInfinity` / … member accesses.
fn blob_literal(value: &BlobValue) -> Option<String> {
    Some(match value {
        BlobValue::Bool(truth) => {
            if *truth {
                "true".to_string()
            } else {
                "false".to_string()
            }
        }
        BlobValue::Char(character) => char_literal(*character),
        BlobValue::String(text) => string_literal(text),
        BlobValue::SByte(number) => number.to_string(),
        BlobValue::Byte(number) => number.to_string(),
        BlobValue::Int16(number) => number.to_string(),
        BlobValue::UInt16(number) => number.to_string(),
        BlobValue::Int32(number) => number.to_string(),
        BlobValue::UInt32(number) => format!("{number}U"),
        BlobValue::Int64(number) => format!("{number}L"),
        BlobValue::UInt64(number) => format!("{number}UL"),
        BlobValue::Single(number) => {
            if number.is_nan() {
                "float.NaN".to_string()
            } else if number.is_infinite() {
                if *number > 0.0 {
                    "float.PositiveInfinity".to_string()
                } else {
                    "float.NegativeInfinity".to_string()
                }
            } else {
                format_float_f32(*number)
            }
        }
        BlobValue::Double(number) => {
            if number.is_nan() {
                "double.NaN".to_string()
            } else if number.is_infinite() {
                if *number > 0.0 {
                    "double.PositiveInfinity".to_string()
                } else {
                    "double.NegativeInfinity".to_string()
                }
            } else {
                format_float_f64(*number)
            }
        }
    })
}

fn format_float_f32(number: f32) -> String {
    // .NET shortest round-trip text (`1E-06F`, `0.75F`), like Roslyn's literal.
    // `float` constants/defaults need the `F` suffix (`const float x = 0.1;` is a
    // double literal and does not compile as float).
    let text = crate::csharp_expression_primitives::dotnet_shortest(&format!("{number:e}"), 9);
    format!("{text}F")
}

fn format_float_f64(number: f64) -> String {
    crate::csharp_expression_primitives::dotnet_shortest(&format!("{number:e}"), 17)
}

/// `CSharpLiteralSuffix.Plain` applied to a BlobValue literal: strip the suffix
/// when the value fits an `int`; original text otherwise.
fn blob_plain_literal_text(literal: &str, value: &BlobValue) -> String {
    let _ = literal;
    blob_plain_text(value).unwrap_or_else(|| literal.to_string())
}

fn blob_plain_text(value: &BlobValue) -> Option<String> {
    match value {
        BlobValue::UInt32(number) if *number <= i32::MAX as u32 => Some(number.to_string()),
        BlobValue::Int64(number) if *number >= i32::MIN as i64 && *number <= i32::MAX as i64 => {
            Some(number.to_string())
        }
        BlobValue::UInt64(number) if *number <= i32::MAX as u64 => Some(number.to_string()),
        _ => blob_literal(value),
    }
}

fn string_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for character in text.chars() {
        push_escaped(&mut out, character, '"');
    }
    out.push('"');
    out
}

fn char_literal(character: char) -> String {
    let mut out = String::new();
    out.push('\'');
    push_escaped(&mut out, character, '\'');
    out.push('\'');
    out
}

fn push_escaped(out: &mut String, character: char, quote: char) {
    match character {
        '\\' => out.push_str("\\\\"),
        '\n' => out.push_str("\\n"),
        '\r' => out.push_str("\\r"),
        '\t' => out.push_str("\\t"),
        '\0' => out.push_str("\\0"),
        c if c == quote => {
            out.push('\\');
            out.push(c);
        }
        c if c.is_control() => {
            out.push_str(&format!("\\u{:04x}", c as u32));
        }
        c => out.push(c),
    }
}

// ---------------------------------------------------------------------------
// Attribute / small expression text builders (C# SyntaxFactory equivalents).
// ---------------------------------------------------------------------------

fn simple_attribute(name: &str) -> String {
    format!("[{name}]")
}

fn attribute(name: &str, args: &[String]) -> String {
    if args.is_empty() {
        simple_attribute(name)
    } else {
        format!("[{name}({})]", args.join(", "))
    }
}

fn named_argument(name: &str, expr: &str) -> String {
    format!("{name} = {expr}")
}

fn qualified_enum_member(qualified_enum: &str, member: &str) -> String {
    format!("{qualified_enum}.{member}")
}

fn layout_kind_syntax(layout_kind: i32) -> String {
    match layout_kind {
        0 => qualified_enum_member("System.Runtime.InteropServices.LayoutKind", "Sequential"),
        2 => qualified_enum_member("System.Runtime.InteropServices.LayoutKind", "Explicit"),
        3 => qualified_enum_member("System.Runtime.InteropServices.LayoutKind", "Auto"),
        _ => format!("(System.Runtime.InteropServices.LayoutKind)({layout_kind})"),
    }
}

fn char_set_syntax(char_set: i32) -> Option<String> {
    Some(match char_set {
        2 => qualified_enum_member("System.Runtime.InteropServices.CharSet", "Ansi"),
        3 => qualified_enum_member("System.Runtime.InteropServices.CharSet", "Unicode"),
        4 => qualified_enum_member("System.Runtime.InteropServices.CharSet", "Auto"),
        _ => return None,
    })
}

fn calling_convention_syntax(calling_convention: i32) -> Option<String> {
    Some(match calling_convention {
        1 => qualified_enum_member("System.Runtime.InteropServices.CallingConvention", "Winapi"),
        2 => qualified_enum_member("System.Runtime.InteropServices.CallingConvention", "Cdecl"),
        3 => qualified_enum_member(
            "System.Runtime.InteropServices.CallingConvention",
            "StdCall",
        ),
        4 => qualified_enum_member(
            "System.Runtime.InteropServices.CallingConvention",
            "ThisCall",
        ),
        5 => qualified_enum_member(
            "System.Runtime.InteropServices.CallingConvention",
            "FastCall",
        ),
        _ => return None,
    })
}

fn unmanaged_type_syntax(unmanaged_type: i32) -> Option<String> {
    let name = match unmanaged_type {
        2 => "Bool",
        3 => "I1",
        4 => "U1",
        5 => "I2",
        6 => "U2",
        7 => "I4",
        8 => "U4",
        9 => "I8",
        10 => "U8",
        11 => "R4",
        12 => "R8",
        20 => "LPStr",
        21 => "LPWStr",
        22 => "LPTStr",
        23 => "ByValTStr",
        25 => "IUnknown",
        26 => "IDispatch",
        27 => "Struct",
        28 => "Interface",
        30 => "ByValArray",
        31 => "SysInt",
        32 => "SysUInt",
        38 => "FunctionPtr",
        42 => "LPArray",
        43 => "LPStruct",
        48 => "LPUTF8Str",
        _ => return None,
    };
    Some(format!(
        "System.Runtime.InteropServices.UnmanagedType.{name}"
    ))
}

fn mentions(node: &Il2CppTypeNode, ty: i32) -> bool {
    node.type_definition_index == Some(ty)
        || node.element.as_deref().is_some_and(|e| mentions(e, ty))
        || node.generic_arguments.iter().any(|a| mentions(a, ty))
}

/// 两种嵌套可见性里都看得见的最窄一种：private protected 比 protected、internal 都窄，protected 与 internal 合起来是 protected internal。
fn join_visibility(left: i32, right: i32) -> i32 {
    if left == right {
        return left;
    }
    if left == TYPE_NESTED_PUBLIC || right == TYPE_NESTED_PUBLIC {
        return TYPE_NESTED_PUBLIC;
    }
    if left == TYPE_NESTED_PRIVATE {
        return right;
    }
    if left == TYPE_NESTED_FAM_AND_ASSEMBLY && right != TYPE_NESTED_PRIVATE {
        return right;
    }
    if right == TYPE_NESTED_PRIVATE || right == TYPE_NESTED_FAM_AND_ASSEMBLY {
        return left;
    }
    TYPE_NESTED_FAM_OR_ASSEMBLY
}

fn is_implicit_base(name: &str) -> bool {
    matches!(
        name,
        "object" | "System.ValueType" | "System.Enum" | "System.Object"
    )
}

fn is_compiler_generated_nested_type(name: Option<&str>) -> bool {
    let Some(name) = name else {
        return false;
    };
    DisplayClassLambdaFolding::is_display_class_name(Some(name))
        || DisplayClassLambdaFolding::is_state_machine_name(Some(name))
        || is_anonymous_type_name(name)
        || name.ends_with("e__FixedBuffer")
}

fn is_anonymous_type_name(name: &str) -> bool {
    !name.is_empty()
        && (name.starts_with("<>f__AnonymousType")
            || name.starts_with("__f__AnonymousType")
            || name.contains("+<>f__AnonymousType")
            || name.contains(".<>f__AnonymousType"))
}

/// 形参表；接口 / 委托的形参按 metadata 的变型位写 <c>out T</c> / <c>in T</c>（GenericParameterAttributes 的 0x1 / 0x2）。
fn type_parameters_text(
    names: &[String],
    records: &[MetadataGenericParameter],
    variant: bool,
) -> String {
    let parts: Vec<String> = names
        .iter()
        .enumerate()
        .map(|(slot, name)| {
            let flags = if variant && slot < records.len() {
                records[slot].flags & 0x3
            } else {
                0
            };
            let identifier = csharp_identifier(name, "T");
            match flags {
                1 => format!("out {identifier}"),
                2 => format!("in {identifier}"),
                _ => identifier,
            }
        })
        .collect();
    format!("<{}>", parts.join(", "))
}

/// 泛型形参的约束子句（ECMA-335 II.23.1.7 的 GenericParameterAttributes + 约束类型表）：0x8 是 <c>struct</c>（C# 编译器同时记下的
/// <c>System.ValueType</c> 约束与 0x10 不再另写），0x4 是 <c>class</c>，0x10 是 <c>new()</c>（放最后）；约束类型里先写类、再写接口，
/// <c>object</c> 不能写成约束。没有约束的形参不写子句。
fn constraint_clauses_text(parameters: &[(String, i32, Vec<(String, bool)>, bool)]) -> String {
    let mut clauses: Vec<String> = Vec::new();
    for (name, flags, types, is_unmanaged) in parameters {
        let mut constraints: Vec<String> = Vec::new();
        let value_type = (flags & 0x8) != 0;
        if *is_unmanaged {
            constraints.push("unmanaged".to_string());
        } else if value_type {
            constraints.push("struct".to_string());
        } else if (flags & 0x4) != 0 {
            constraints.push("class".to_string());
        }

        let mut sorted: Vec<&(String, bool)> = types
            .iter()
            .filter(|(type_text, _)| {
                !matches!(type_text.as_str(), "object" | "System.Object")
                    && !((value_type || *is_unmanaged)
                        && matches!(type_text.as_str(), "System.ValueType" | "ValueType"))
            })
            .collect();
        sorted.sort_by_key(|(_, is_interface)| *is_interface);
        for (type_text, _) in sorted {
            constraints.push(type_text.clone());
        }

        if (flags & 0x10) != 0 && !value_type && !*is_unmanaged {
            constraints.push("new()".to_string());
        }

        // C# 13 GenericParameterAttributes.AllowByRefLike (0x20): `allows ref struct` 必须排在所有约束末尾。
        if (flags & 0x20) != 0 {
            constraints.push("allows ref struct".to_string());
        }

        if !constraints.is_empty() {
            clauses.push(format!(
                "where {} : {}",
                csharp_identifier(name, "T"),
                constraints.join(", ")
            ));
        }
    }
    if clauses.is_empty() {
        String::new()
    } else {
        format!(" {}", clauses.join(" "))
    }
}

/// <summary>
/// override / 显式接口实现的泛型方法：C# 不允许重复基类的接口/基类/new() 约束（CS0460），
/// 但允许并要求在方法签名包含 <c>T?</c> 时写 <c>where T : struct</c>（防 CS0453）。
/// </summary>
fn override_constraints_text(names: &[String], records: &[MetadataGenericParameter]) -> String {
    let mut clauses: Vec<String> = Vec::new();
    for slot in 0..names.len().min(records.len()) {
        if (records[slot].flags & 0x8) != 0 {
            clauses.push(format!(
                "where {} : struct",
                csharp_identifier(&names[slot], "T")
            ));
        }
    }
    if clauses.is_empty() {
        String::new()
    } else {
        format!(" {}", clauses.join(" "))
    }
}

/// 可选形参的空默认值写 default（值类型）还是 null（引用类型）。泛型实例按它的泛型定义看：Dictionary&lt;,&gt; / List&lt;&gt; / Action&lt;&gt;
/// 是类，源码写 null；Nullable&lt;&gt; / KeyValuePair&lt;,&gt; 是值类型写 default。定义查不到时当值类型（default 对两种都合法）。
fn is_value_type_parameter(node: Option<&Il2CppTypeNode>, model: &MetadataMemberModel) -> bool {
    match node {
        None => false,
        Some(node) => {
            node.kind == VALUE_TYPE
                || (node.kind == GENERIC_INSTANCE
                    && match node.type_definition_index {
                        None => true,
                        Some(definition) => {
                            definition < 0
                                || (definition as usize) >= model.types.len()
                                || model.types[definition as usize].is_value_type()
                        }
                    })
        }
    }
}

fn legal_fixed_buffer_element(rendered: &str) -> Option<&'static str> {
    Some(match rendered {
        "bool" | "System.Boolean" => "bool",
        "byte" | "System.Byte" => "byte",
        "sbyte" | "System.SByte" => "sbyte",
        "short" | "System.Int16" => "short",
        "ushort" | "System.UInt16" => "ushort",
        "int" | "System.Int32" => "int",
        "uint" | "System.UInt32" => "uint",
        "long" | "System.Int64" => "long",
        "ulong" | "System.UInt64" => "ulong",
        "char" | "System.Char" => "char",
        "float" | "System.Single" => "float",
        "double" | "System.Double" => "double",
        _ => return None,
    })
}

fn type_name_of(ty: &MetadataTypeMembers) -> String {
    csharp_identifier(&MetadataTypeNaming::simple(&ty.name), "UnknownType")
}

/// <summary>访问级别的宽窄：il2cpp 的访问位就是按 private &lt; … &lt; public 递增的。</summary>
fn access_of(method: Option<&MetadataMethodMember>) -> i32 {
    match method {
        None => -1,
        Some(method) => method.flags as i32 & METHOD_ACCESS_MASK,
    }
}

fn accessibility(flags: i32) -> Vec<String> {
    match flags & METHOD_ACCESS_MASK {
        0x02 => vec!["private".to_string(), "protected".to_string()],
        0x03 => vec!["internal".to_string()],
        0x04 => vec!["protected".to_string()],
        0x05 => vec!["protected".to_string(), "internal".to_string()],
        0x06 => vec!["public".to_string()],
        _ => vec!["private".to_string()],
    }
}

fn extern_modifiers(mut modifiers: Vec<String>, is_extern: bool) -> Vec<String> {
    if is_extern {
        modifiers.push("extern".to_string());
    }
    modifiers
}

/// <summary>属性 / 索引器的访问器全是 extern（且不是接口、不是抽象的）：属性本身写 <c>extern</c>，访问器不写体。</summary>
fn extern_property(
    getter: Option<&MetadataMethodMember>,
    setter: Option<&MetadataMethodMember>,
    is_interface: bool,
) -> bool {
    !is_interface
        && (getter.is_some() || setter.is_some())
        && getter.is_none_or(|g| is_extern(g) && (g.flags as i32 & METHOD_ABSTRACT) == 0)
        && setter.is_none_or(|s| is_extern(s) && (s.flags as i32 & METHOD_ABSTRACT) == 0)
}

fn is_extern(method: &MetadataMethodMember) -> bool {
    (method.flags as i32 & METHOD_PINVOKE) != 0
        || (method.implementation_flags as i32 & METHOD_IMPL_INTERNAL_CALL) != 0
}

fn is_inheritance(token: &str) -> bool {
    matches!(
        token,
        "virtual" | "override" | "abstract" | "sealed" | "static"
    )
}

/// <summary>
/// 迭代器状态机是 class，启动方法写 <c>new d__N()</c>，但 metadata 里的构造只收
/// <c>int state</c>。给形参默认值后无参 new 才能编过。struct 自带无参构造，不用补。
/// </summary>
fn needs_parameterless_construction(ty: &MetadataTypeMembers) -> bool {
    !ty.is_value_type()
        && (DisplayClassLambdaFolding::is_state_machine_name(Some(&ty.name))
            || DisplayClassLambdaFolding::is_display_class_name(Some(&ty.name)))
}

/// <summary>
/// 编译器生成的状态机用 private 方法去填 IEnumerator / IAsyncStateMachine。
/// 名字没有接口前缀时，写成 public 才能对上接口。
/// </summary>
fn promotes_private_interface_method(
    ty: &MetadataTypeMembers,
    method: &MetadataMethodMember,
) -> bool {
    DisplayClassLambdaFolding::is_state_machine_name(Some(&ty.name))
        && matches!(method.name.as_str(), "MoveNext" | "SetStateMachine")
}

/// <summary>
/// 接口里只有声明的成员槽。成员在接口里不等于成员没有体：静态成员和默认实现在接口里有自己的体和修饰符
/// （C# 8；ECMA-335 II.12.2），调用方也按静态成员去调。有没有体由 metadata 的 Abstract 位说明，不由所在类型的种类说明。
/// </summary>
fn is_slot(method: &MetadataMethodMember) -> bool {
    (method.flags as i32 & METHOD_ABSTRACT) != 0
}

fn is_destructor(
    emitter: &CSharpTypeShellEmitter,
    ty: &MetadataTypeMembers,
    method: &MetadataMethodMember,
) -> bool {
    let _ = emitter;
    method.name == "Finalize"
        && method.parameter_count == 0
        && !ty.is_value_type()
        && (method.flags as i32
            & (METHOD_VIRTUAL | METHOD_NEW_SLOT | METHOD_ABSTRACT | METHOD_STATIC))
            == METHOD_VIRTUAL
        && access_of(Some(method)) == 0x04
        && emitter
            .naming
            .parameters(method.generic_container_index)
            .is_empty()
}

fn contains_generic_var(node: &Il2CppTypeNode) -> bool {
    node.kind == VAR
        || node.kind == M_VAR
        || node.element.as_deref().is_some_and(contains_generic_var)
        || node.generic_arguments.iter().any(contains_generic_var)
}

fn is_by_ref_node(node: Option<&Il2CppTypeNode>) -> bool {
    node.is_some_and(|n| n.by_ref || n.kind == BY_REF_KIND)
}

fn backing_name(field: &str) -> Option<String> {
    if field.starts_with('<') && field.ends_with(">k__BackingField") {
        let close = field.find('>')?;
        Some(field[1..close].to_string())
    } else {
        None
    }
}

fn escape(value: &str) -> String {
    value
        .replace('\\', "/")
        .replace('"', "'")
        .replace('\r', " ")
        .replace('\n', " ")
}

fn join_words(parts: &[String]) -> String {
    parts
        .iter()
        .filter(|part| !part.trim().is_empty())
        .cloned()
        .collect::<Vec<String>>()
        .join(" ")
}

fn range_indices(range: &DefinitionRange, table_len: usize) -> Vec<i32> {
    let end = range.start + range.count;
    (range.start..end)
        .filter(|index| *index >= 0 && (*index as usize) < table_len)
        .collect()
}

fn range_items<T: Clone>(range: &DefinitionRange, table: &[T]) -> Vec<T> {
    let end = range.start + range.count;
    let mut out = Vec::new();
    let mut index = range.start;
    while index < end {
        if index >= 0 && (index as usize) < table.len() {
            out.push(table[index as usize].clone());
        }
        index += 1;
    }
    out
}

struct ParameterDraft {
    attributes: Vec<String>,
    modifiers: Vec<String>,
    type_text: String,
    name: String,
    default: Option<String>,
}

impl ParameterDraft {
    fn render(&self) -> String {
        let attrs = join_words(&self.attributes);
        let mods = self.modifiers.join(" ");
        let mut text = format!("{attrs} {mods} {} {}", self.type_text.trim(), self.name)
            .trim()
            .to_string();
        if let Some(default) = &self.default {
            text.push_str(&format!(" = {default}"));
        }
        text
    }
}

struct ParameterList {
    drafts: Vec<ParameterDraft>,
    text: String,
}

impl ParameterList {
    fn from_drafts(drafts: Vec<ParameterDraft>) -> Self {
        let text = drafts
            .iter()
            .map(|draft| draft.render())
            .collect::<Vec<String>>()
            .join(", ");
        Self { drafts, text }
    }

    fn rebuild(&mut self) {
        self.text = self
            .drafts
            .iter()
            .map(|draft| draft.render())
            .collect::<Vec<String>>()
            .join(", ");
    }
}

struct InitializerPlan {
    bodies: Bodies,
    fields: HashMap<String, String>,
}

// ---------------------------------------------------------------------------
// Explicit interface specifiers.
// ---------------------------------------------------------------------------

/// 显式接口实现：metadata 里的名字带着接口全名（<c>System.IDisposable.Dispose</c>）。写成
/// <c>System_IDisposable_Dispose</c> 会让接口停留在未实现状态（CS0535），得用 C# 的显式实现
/// 语法把它接回接口上。
fn explicit_of_method(method: &MetadataMethodMember, name: &str) -> Option<String> {
    // 显式接口实现在 IL 里是 private 的实例方法（C# 编译器生成 private final virtual newslot）。名字带点、却是静态或不是 private 的方法
    // （Mirror weaver 往 GeneratedNetworkCode 里写的 <c>public static _Read_Mirror.ReadyMessage(NetworkReader)</c>）
    // 只是 IL 许、C# 不许的名字：照普通名字清洗，与调用处一致。写成显式实现是 CS0538 / CS0708 / CS0246。
    if (method.flags as i32 & METHOD_STATIC) == 0
        && (method.flags as i32 & METHOD_ACCESS_MASK) == METHOD_PRIVATE
    {
        explicit_of_name(name)
    } else {
        None
    }
}

fn explicit_of_name(name: &str) -> Option<String> {
    let mark = last_top_level_dot(name);
    if mark <= 0 || (mark as usize) == name.len() - 1 {
        return None;
    }
    let qualifier = &name[..mark as usize];
    if is_plausible_qualified_name(qualifier) {
        Some(qualifier.to_string())
    } else {
        None
    }
}

/// C# checks `SyntaxFactory.ParseName(qualifier).ContainsDiagnostics`; over tokens
/// this is approximated by character/shape validation of the qualifier text.
fn is_plausible_qualified_name(qualifier: &str) -> bool {
    if qualifier.is_empty() {
        return false;
    }
    let mut depth: i32 = 0;
    for character in qualifier.chars() {
        match character {
            '<' => depth += 1,
            '>' => {
                depth -= 1;
                if depth < 0 {
                    return false;
                }
            }
            c if c.is_alphanumeric()
                || matches!(c, '_' | '.' | '+' | ',' | ' ' | ':' | '@' | '?') => {}
            _ => return false,
        }
    }
    depth == 0
}

fn member_of(name: &str) -> String {
    let mark = last_top_level_dot(name);
    if mark >= 0 && (mark as usize) < name.len() - 1 {
        name[(mark as usize) + 1..].to_string()
    } else {
        name.to_string()
    }
}

/// 按尖括号深度扫描显式接口实现名（如 <c>System.Collections.Generic.IEnumerable&lt;UnityEngine.Vector3&gt;.GetEnumerator</c>），
/// 返回最外层（<c>angleDepth == 0</c>）的最后一个点号，避免把泛型实参内的命名空间点号误切为成员分隔符。
pub fn last_top_level_dot(name: &str) -> i32 {
    let mut depth: i32 = 0;
    let mut last: i32 = -1;
    for (index, character) in name.char_indices() {
        match character {
            '<' => depth += 1,
            '>' if depth > 0 => depth -= 1,
            '.' if depth == 0 => last = index as i32,
            _ => {}
        }
    }
    last
}

// ---------------------------------------------------------------------------
// Token-stream helpers + the Roslyn-rewriter equivalents.
// ---------------------------------------------------------------------------

/// Joins token texts back into source text, inserting a space only where two
/// adjacent token texts would otherwise merge into a different token.
fn stream_to_source(stream: &TokenStream) -> String {
    let mut out = String::new();
    for token in &stream.tokens {
        for trivia in &token.leading {
            if matches!(
                trivia.kind,
                TriviaKind::SingleLineComment | TriviaKind::SingleLineDocumentationComment
            ) {
                // Line comments must terminate before more code follows.
                if !out.is_empty() && !out.ends_with('\n') {
                    out.push('\n');
                }
                out.push_str(&trivia.text);
                out.push('\n');
            } else if !trivia.text.trim().is_empty() {
                out.push_str(&trivia.text);
            }
        }
        if !token.text.is_empty() {
            if needs_separator(out.chars().last(), token.text.chars().next()) {
                out.push(' ');
            }
            out.push_str(&token.text);
        }
        for trivia in &token.trailing {
            if matches!(
                trivia.kind,
                TriviaKind::SingleLineComment | TriviaKind::SingleLineDocumentationComment
            ) {
                out.push_str(&trivia.text);
                out.push('\n');
            } else if !trivia.text.trim().is_empty() {
                out.push_str(&trivia.text);
            }
        }
    }
    out.trim().to_string()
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
    // Pairs that would merge into a different multi-char operator token.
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
            | ('-', '=')
            | ('/', '/')
            | ('/', '*')
            | ('/', '=')
            | ('*', '=')
            | ('%', '=')
            | ('!', '=')
            | ('<', '=')
            | ('>', '=')
            | ('?', '?')
            | ('?', '.')
            | ('.', '.')
    ) || (previous.is_ascii_digit() && next == '.')
        || (previous == '.' && next.is_ascii_digit())
}

fn normalized_text(stream: &TokenStream) -> String {
    stream
        .tokens
        .iter()
        .map(|t| t.text.as_str())
        .collect::<Vec<&str>>()
        .join(" ")
}

fn is_identifier_token(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some(c) if c == '@' || c == '_' || c.is_alphabetic() => {}
        _ => return false,
    }
    text.chars()
        .all(|c| c == '_' || c.is_alphanumeric() || c == '@')
}

fn attach_leading_comment(stream: &mut TokenStream, comment: &str) {
    // C# attaches the comment as leading trivia of the throw statement, which is
    // the first token inside the block braces.
    let position = stream
        .tokens
        .iter()
        .position(|t| t.text == "throw")
        .unwrap_or(0);
    if let Some(token) = stream.tokens.get_mut(position) {
        token
            .leading
            .insert(0, Trivia::comment(comment.to_string()));
    }
}

fn prepend_statements(mut body: TokenStream, statements: &[TokenStream]) -> TokenStream {
    let Some(open) = body.tokens.iter().position(|t| t.text == "{") else {
        return body;
    };
    let mut inserted: Vec<Token> = Vec::new();
    for statement in statements {
        inserted.extend(statement.tokens.iter().cloned());
    }
    let tail: Vec<Token> = body.tokens.drain(open + 1..).collect();
    body.tokens.extend(inserted);
    body.tokens.extend(tail);
    body
}

/// Splits a block token stream's inner statements (top-level `;` and balanced
/// blocks). Returns the inner token slices.
fn body_statements(stream: &TokenStream) -> Vec<Vec<Token>> {
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    let Some(open) = texts.iter().position(|t| *t == "{") else {
        return Vec::new();
    };
    let Some(close) = matching_delimiter(&texts, open, "{", "}") else {
        return Vec::new();
    };
    split_statements(&stream.tokens[open + 1..close])
}

fn split_statements(tokens: &[Token]) -> Vec<Vec<Token>> {
    let mut statements: Vec<Vec<Token>> = Vec::new();
    let mut current: Vec<Token> = Vec::new();
    let mut brace_depth: i32 = 0;
    let mut paren_depth: i32 = 0;
    let mut bracket_depth: i32 = 0;
    let mut index = 0;
    while index < tokens.len() {
        let token = tokens[index].clone();
        match token.text.as_str() {
            "{" => brace_depth += 1,
            "}" => {
                brace_depth -= 1;
                current.push(token);
                index += 1;
                if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 {
                    // Block statement ends unless a continuation keyword follows.
                    let next_text = tokens.get(index).map(|t| t.text.as_str());
                    let continues =
                        matches!(next_text, Some("else" | "catch" | "finally" | "while"));
                    if !continues {
                        statements.push(std::mem::take(&mut current));
                    }
                }
                continue;
            }
            "(" => paren_depth += 1,
            ")" => paren_depth -= 1,
            "[" => bracket_depth += 1,
            "]" => bracket_depth -= 1,
            ";" if brace_depth == 0 && paren_depth == 0 && bracket_depth == 0 => {
                current.push(token);
                statements.push(std::mem::take(&mut current));
                index += 1;
                continue;
            }
            _ => {}
        }
        current.push(token);
        index += 1;
    }
    if !current.is_empty() {
        statements.push(current);
    }
    statements
}

fn matching_delimiter(
    texts: &[&str],
    open: usize,
    open_text: &str,
    close_text: &str,
) -> Option<usize> {
    let mut depth: i32 = 0;
    for (index, text) in texts.iter().enumerate().skip(open) {
        if *text == open_text {
            depth += 1;
        } else if *text == close_text {
            depth -= 1;
            if depth == 0 {
                return Some(index);
            }
        }
    }
    None
}

fn texts_of(tokens: &[Token]) -> Vec<String> {
    tokens.iter().map(|t| t.text.clone()).collect()
}

/// Strips `return <expr>;` to the expression tokens (C# requires a
/// ReturnStatementSyntax). Returns None for any other shape.
fn strip_return<'a>(statement: &'a [Token]) -> Option<&'a [Token]> {
    let texts = texts_of(statement);
    if texts.first().map(|t| t.as_str()) != Some("return") {
        return None;
    }
    let mut inner = &statement[1..];
    if inner.last().is_some_and(|t| t.text == ";") {
        inner = &inner[..inner.len() - 1];
    }
    if inner.is_empty() { None } else { Some(inner) }
}

/// Strips `<lhs> = <rhs>;` (simple assignment only). Returns None otherwise.
fn strip_simple_assignment<'a>(statement: &'a [Token]) -> Option<(&'a [Token], &'a [Token])> {
    let mut depth_paren = 0i32;
    let mut depth_bracket = 0i32;
    let mut depth_brace = 0i32;
    for (index, token) in statement.iter().enumerate() {
        match token.text.as_str() {
            "(" => depth_paren += 1,
            ")" => depth_paren -= 1,
            "[" => depth_bracket += 1,
            "]" => depth_bracket -= 1,
            "{" => depth_brace += 1,
            "}" => depth_brace -= 1,
            "=" if depth_paren == 0 && depth_bracket == 0 && depth_brace == 0 => {
                let mut rhs = &statement[index + 1..];
                if rhs.last().is_some_and(|t| t.text == ";") {
                    rhs = &rhs[..rhs.len() - 1];
                }
                if index == 0 || rhs.is_empty() {
                    return None;
                }
                return Some((&statement[..index], rhs));
            }
            _ => {}
        }
    }
    None
}

/// Token equivalent of `IsDirectBackingReference` + `IsOwnerTypeReference`:
/// `[this | OwnerType].<sanitizedBacking | propertyName>` or a bare identifier.
fn is_direct_backing_reference(
    expr: &[Token],
    sanitized_backing: &str,
    property_name: &str,
    owner_type_simple_name: &str,
) -> bool {
    let texts = texts_of(expr);
    let is_target = |text: &str| text == sanitized_backing || text == property_name;
    if texts.len() == 1 {
        return is_target(&texts[0]) && is_identifier_token(&texts[0]);
    }
    // Member access: receiver tokens, ".", member. The member must be the last
    // simple name; receiver is `this` or an owner-type reference.
    if texts.len() >= 3 && texts[texts.len() - 2] == "." && is_target(&texts[texts.len() - 1]) {
        let receiver = &texts[..texts.len() - 2];
        if receiver.len() == 1 && receiver[0] == "this" {
            return true;
        }
        // OwnerType / OwnerType<…> / Ns.OwnerType / global::Ns.OwnerType:
        // the receiver's last identifier segment (before any `<`) is the owner.
        let mut last_identifier: Option<&str> = None;
        for text in receiver {
            if text == "<" {
                break;
            }
            if is_identifier_token(text) {
                last_identifier = Some(text);
            }
        }
        return last_identifier == Some(owner_type_simple_name);
    }
    false
}

fn is_base_finalize(statement: &[Token]) -> bool {
    let texts = texts_of(statement);
    let core: Vec<&str> = texts
        .iter()
        .map(|t| t.as_str())
        .filter(|t| *t != ";")
        .collect();
    core == ["base", ".", "Finalize", "(", ")"]
}

/// C# `IsParameterlessBaseCtor` over statement tokens.
fn is_parameterless_base_ctor(statement: &[Token]) -> bool {
    let texts = texts_of(statement);
    let Some(open) = texts.iter().position(|t| t == "(") else {
        return false;
    };
    // Callee name: identifier immediately before the first "(".
    if open == 0 {
        return false;
    }
    let name = &texts[open - 1];
    if !matches!(name.as_str(), "Invoke" | "InvokeVoid" | "CallUnknown") {
        return false;
    }
    // Find the matching ")" for the invocation.
    let mut depth: i32 = 0;
    let mut close: Option<usize> = None;
    for (index, text) in texts.iter().enumerate().skip(open) {
        match text.as_str() {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => {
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
        return false;
    };
    let args = split_top_level(&statement[open + 1..close], &[","]);
    let mut has_this = false;
    let mut has_ctor = false;
    let mut extras = 0usize;
    for arg in &args {
        if arg.is_empty() {
            continue;
        }
        let arg_texts = texts_of(arg);
        let joined = arg_texts.concat();
        let single_string_literal = arg.len() == 1
            && arg[0].text.starts_with('"')
            && arg[0].text.ends_with('"')
            && arg[0].text.len() >= 2;
        if arg_texts.len() == 1 && arg_texts[0] == "this" {
            has_this = true;
        } else if single_string_literal {
            let content = &arg[0].text[1..arg[0].text.len() - 1];
            if content == "call.unknown" || content == "call.indirect" {
                // recognised noise argument
            } else if content == ".ctor" {
                has_ctor = true;
            } else {
                extras += 1;
            }
        } else if arg_texts.len() >= 2
            && arg_texts[arg_texts.len() - 2] == "."
            && matches!(
                arg_texts[arg_texts.len() - 1].as_str(),
                "_ctor" | ".ctor" | "ctor"
            )
        {
            has_ctor = true;
        } else if joined == ".ctor" || joined == "_ctor" && arg_texts.len() == 1 {
            has_ctor = true;
        } else if arg_texts.len() == 1 && arg_texts[0] == "_ctor" {
            has_ctor = true;
        } else {
            extras += 1;
        }
    }
    has_this && (has_ctor || name == "CallUnknown") && extras == 0
}

fn stream_is_this_initializer(stream: &TokenStream) -> bool {
    // `: this(...)` token shape (C# checks SyntaxKind.ThisConstructorInitializer).
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    texts
        .windows(2)
        .any(|pair| pair[0] == "this" && pair[1] == "(")
        && texts.first() == Some(&":")
}

/// C# `WithoutBaseCall`: drop parameterless-base-ctor statements from a block.
fn without_base_call(body: &TokenStream) -> TokenStream {
    let texts: Vec<&str> = body.tokens.iter().map(|t| t.text.as_str()).collect();
    let Some(open) = texts.iter().position(|t| *t == "{") else {
        return body.clone();
    };
    let Some(close) = matching_delimiter(&texts, open, "{", "}") else {
        return body.clone();
    };
    let inner = &body.tokens[open + 1..close];
    let kept: Vec<Token> = split_statements(inner)
        .iter()
        .filter(|statement| !is_parameterless_base_ctor(statement))
        .flat_map(|statement| statement.iter().cloned())
        .collect();
    let mut out: Vec<Token> = body.tokens[..=open].to_vec();
    out.extend(kept);
    out.extend(body.tokens[close..].iter().cloned());
    TokenStream { tokens: out }
}

/// C# `WithoutBaseFinalize`: unwrap `try { … } finally { base.Finalize(); }` or
/// drop a trailing bare `base.Finalize();`.
fn without_base_finalize(body: &TokenStream) -> TokenStream {
    let texts: Vec<&str> = body.tokens.iter().map(|t| t.text.as_str()).collect();
    let Some(open) = texts.iter().position(|t| *t == "{") else {
        return body.clone();
    };
    let Some(close) = matching_delimiter(&texts, open, "{", "}") else {
        return body.clone();
    };
    let inner = &body.tokens[open + 1..close];
    let mut statements = split_statements(inner);
    let Some(last) = statements.last() else {
        return body.clone();
    };

    let replacement: Option<Vec<Token>> = if is_base_finalize(last) {
        Some(Vec::new())
    } else if last.first().is_some_and(|t| t.text == "try") {
        // Pattern: try { guarded } finally { base.Finalize(); } as the whole last statement.
        let last_texts = texts_of(last);
        // Find top-level "finally" then its block.
        let finally_pos = last_texts.iter().position(|t| t == "finally");
        finally_pos.and_then(|pos| {
            let brace_pos = last_texts[pos..]
                .iter()
                .position(|t| t == "{")
                .map(|p| pos + p)?;
            let brace_end = matching_delimiter(
                &last_texts.iter().map(|t| t.as_str()).collect::<Vec<_>>(),
                brace_pos,
                "{",
                "}",
            )?;
            let finally_inner = split_statements(&last[brace_pos + 1..brace_end]);
            if finally_inner.len() == 1 && is_base_finalize(&finally_inner[0]) {
                // Guarded block: first {...} of the try statement.
                let try_brace = last_texts.iter().position(|t| t == "{")?;
                let try_end = matching_delimiter(
                    &last_texts.iter().map(|t| t.as_str()).collect::<Vec<_>>(),
                    try_brace,
                    "{",
                    "}",
                )?;
                Some(last[try_brace + 1..try_end].to_vec())
            } else {
                None
            }
        })
    } else {
        None
    };

    let Some(replacement) = replacement else {
        return body.clone();
    };
    statements.pop();
    let mut out: Vec<Token> = body.tokens[..=open].to_vec();
    for statement in &statements {
        out.extend(statement.iter().cloned());
    }
    out.extend(replacement);
    out.extend(body.tokens[close..].iter().cloned());
    TokenStream { tokens: out }
}

// ---------------------------------------------------------------------------
// Generic-name rewriting machinery shared by the three generic rewriters.
// ---------------------------------------------------------------------------

/// Splits token slices at top-level separator tokens (angle/paren/bracket/brace
/// depth zero, counting multi-char closers like `>>` by characters).
fn split_top_level(tokens: &[Token], separators: &[&str]) -> Vec<Vec<Token>> {
    let mut parts: Vec<Vec<Token>> = Vec::new();
    let mut current: Vec<Token> = Vec::new();
    let mut angle: i32 = 0;
    let mut paren: i32 = 0;
    let mut bracket: i32 = 0;
    let mut brace: i32 = 0;
    for token in tokens {
        let text = &token.text;
        let is_separator = angle == 0
            && paren == 0
            && bracket == 0
            && brace == 0
            && separators.contains(&text.as_str());
        if is_separator {
            parts.push(std::mem::take(&mut current));
            continue;
        }
        match text.as_str() {
            "<" => angle += 1,
            ">" => angle -= 1,
            ">>" => angle -= 2,
            ">>>" => angle -= 3,
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            "{" => brace += 1,
            "}" => brace -= 1,
            _ => {}
        }
        current.push(token.clone());
    }
    parts.push(current);
    parts
}

/// Finds the token index of the `>` balancing the `<` at `open`, by character.
fn matching_angle(tokens: &[Token], open: usize) -> Option<usize> {
    let mut depth: i32 = 0;
    for (index, token) in tokens.iter().enumerate().skip(open) {
        for character in token.text.chars() {
            match character {
                '<' => depth += 1,
                '>' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(index);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// Rewrites generic names in a token slice. `in_body_flags` (aligned with
/// `tokens`) restricts which identifier positions are eligible — the token
/// equivalent of the Roslyn visitor only descending into bodies. The callback
/// receives the identifier text, the full token slice up to the identifier
/// (for qualifier detection), and the recursively rewritten arguments; it
/// returns replacement arguments or `None` to keep the arguments as rewritten.
fn rewrite_generic_names(
    tokens: &[Token],
    offset: usize,
    in_body_flags: &[bool],
    // Type-erased (was generic `F` by value): the recursive call below passed
    // `&mut callback`, nesting `&mut &mut …` instantiations until the
    // recursion limit at codegen time.
    callback: &mut dyn FnMut(&str, &[Token], &[Vec<Token>]) -> Option<Vec<Vec<Token>>>,
) -> Vec<Token> {
    let mut out: Vec<Token> = Vec::new();
    let mut index = 0usize;
    while index < tokens.len() {
        let token = &tokens[index];
        let eligible = offset + index < in_body_flags.len()
            && in_body_flags[offset + index]
            && is_identifier_token(&token.text)
            && tokens.get(index + 1).is_some_and(|t| t.text == "<");
        if !eligible {
            out.push(token.clone());
            index += 1;
            continue;
        }
        let Some(close) = matching_angle(tokens, index + 1) else {
            out.push(token.clone());
            index += 1;
            continue;
        };
        let inner = &tokens[index + 2..close];
        let raw_args = split_top_level(inner, &[","]);
        // Inner generics first, mirroring base.VisitGenericName.
        let rewritten_args: Vec<Vec<Token>> = raw_args
            .iter()
            .map(|arg| {
                // Flags for the arg slice are recomputed by caller alignment:
                // args are sub-slices of the original token sequence only when
                // no splitting happened; approximate by treating the interior
                // as in-body iff the generic name itself is.
                let flags = vec![true; arg.len()];
                rewrite_generic_names(arg, 0, &flags, &mut *callback)
            })
            .collect();
        let before: Vec<Token> = out.clone();
        let replacement = callback(&token.text, &before, &rewritten_args);
        out.push(token.clone());
        out.push(Token::new("<"));
        let final_args: &[Vec<Token>] = match &replacement {
            Some(args) => args,
            None => &rewritten_args,
        };
        for (position, arg) in final_args.iter().enumerate() {
            if position > 0 {
                out.push(Token::new(","));
            }
            out.extend(arg.iter().cloned());
        }
        out.push(Token::new(">"));
        index = close + 1;
    }
    out
}

// --- BackingFieldRenamer ---------------------------------------------------

fn backing_field_renamer(stream: &TokenStream, names: &HashMap<String, String>) -> TokenStream {
    let tokens = stream
        .tokens
        .iter()
        .map(|token| {
            let mut token = token.clone();
            if is_identifier_token(&token.text) {
                if let Some(property) = names.get(&token.text) {
                    token.text = property.clone();
                }
            }
            token
        })
        .collect();
    TokenStream { tokens }
}

// --- SharedSelfReferenceRewriter -------------------------------------------

/// il2cpp 对引用类型实参只出一份 <c>__Canon</c> 共享体，体里的当前类型写成 <c>Owner&lt;object&gt;</c>：<c>method-&gt;klass</c> 上的静态字段
/// （MonoSingleton 的 <c>_lock</c>）、script.json 给共享方法起的声明类型都是这样。源码里那是 <c>Owner&lt;T&gt;</c>；写成 <c>&lt;object&gt;</c>
/// 指的是另一个封闭类型的静态字段，违反 <c>where T : MonoBehaviour</c> 时还编不过（CS0311）。只改方法体与初值里、实参个数等于本类型
/// 自己的类型形参且全是 object 的引用；签名、字段类型按 metadata 写，不碰。
fn shared_self_reference_rewriter(
    stream: &TokenStream,
    name: &str,
    own_namespace: &str,
    parameters: &[String],
) -> TokenStream {
    let flags = in_body_flags(stream);
    let tokens = rewrite_generic_names(
        &stream.tokens,
        0,
        &flags,
        &mut |identifier, before, args| {
            if identifier != name || args.len() != parameters.len() {
                return None;
            }
            if !args.iter().any(|arg| is_shared_placeholder_argument(arg)) {
                return None;
            }
            // 若带了不同命名空间的限定前缀（如 `OtherNs.Box<object>`），它不是本类型自身的共享引用，绝不可改写为 `OtherNs.Box<T>`！
            let qualifier = qualifier_of(before);
            if let Some(qualifier) = &qualifier {
                if !qualifier.is_empty()
                    && qualifier != own_namespace
                    && qualifier != &format!("global::{own_namespace}")
                    && (own_namespace.is_empty()
                        || !own_namespace.ends_with(&format!(".{qualifier}")))
                {
                    return None;
                }
            }
            // 支持部分实例化共享（如 Map<int, object> -> Map<int, TValue>）：逐位将占位实参替换回对应类类型形参，保留已特化的具体实参。
            Some(
                args.iter()
                    .enumerate()
                    .map(|(i, arg)| {
                        if is_shared_placeholder_argument(arg) {
                            vec![Token::new(parameters[i].clone())]
                        } else {
                            arg.clone()
                        }
                    })
                    .collect(),
            )
        },
    );
    TokenStream { tokens }
}

/// Computes, per token, whether it lies in a C# "body or initializer" context:
/// inside braces at depth >= 2 (member body), or after `=` / `=>` at member
/// level (depth 1) before the terminating `;`.
fn in_body_flags(stream: &TokenStream) -> Vec<bool> {
    let mut flags = vec![false; stream.tokens.len()];
    let mut brace_depth: i32 = 0;
    let mut paren_depth: i32 = 0;
    let mut in_equals = false;
    for (index, token) in stream.tokens.iter().enumerate() {
        match token.text.as_str() {
            "{" => {
                brace_depth += 1;
                flags[index] = brace_depth >= 2;
                continue;
            }
            "}" => {
                flags[index] = brace_depth >= 2;
                brace_depth -= 1;
                continue;
            }
            "(" => {
                flags[index] = brace_depth >= 2 || in_equals;
                paren_depth += 1;
                continue;
            }
            ")" => {
                flags[index] = brace_depth >= 2 || in_equals;
                paren_depth -= 1;
                continue;
            }
            "=" | "=>" if brace_depth == 1 && paren_depth == 0 => {
                flags[index] = true;
                in_equals = true;
                continue;
            }
            ";" if brace_depth == 1 && paren_depth == 0 => {
                flags[index] = brace_depth >= 2;
                in_equals = false;
                continue;
            }
            _ => {}
        }
        flags[index] = brace_depth >= 2 || in_equals;
    }
    flags
}

/// The dotted / `::` qualifier immediately preceding a generic name, if the
/// identifier is the final segment (`Ns.Box`, `global::Ns.Box`, `Ns.Box` in a
/// member access). Mirrors the C# parent-node switch over `QualifiedNameSyntax`
/// and `MemberAccessExpressionSyntax`.
fn qualifier_of(before: &[Token]) -> Option<String> {
    if before.len() < 2 {
        return None;
    }
    let separator = &before[before.len() - 1].text;
    if separator != "." && separator != "::" {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    let mut index = before.len() - 1;
    loop {
        // before[index] is the separator; the segment before it:
        if index == 0 {
            break;
        }
        let segment = &before[index - 1].text;
        if !is_identifier_token(segment) {
            break;
        }
        parts.push(segment.clone());
        if index < 2 {
            break;
        }
        let previous_separator = &before[index - 2].text;
        if previous_separator == "." || previous_separator == "::" {
            // `global::` counts as a segment here (identifier `global`).
            index -= 2;
            if index == 0 {
                break;
            }
            continue;
        }
        break;
    }
    if parts.is_empty() {
        return None;
    }
    parts.reverse();
    // Separator kinds are whatever the tokens used; reconstruct with the first
    // separator kind seen (generated code is uniform).
    let mut qualifier = String::new();
    for (position, part) in parts.iter().enumerate() {
        if position > 0 {
            qualifier.push_str(separator);
        }
        qualifier.push_str(part);
    }
    Some(qualifier)
}

fn is_shared_placeholder_argument(argument: &[Token]) -> bool {
    // Predefined `object`, a bare placeholder identifier, or a qualified name
    // whose right segment is a placeholder (C# QualifiedNameSyntax check).
    let texts: Vec<&str> = argument.iter().map(|t| t.text.as_str()).collect();
    if texts == ["object"] {
        return true;
    }
    if texts.len() == 1 {
        return matches!(
            texts[0],
            "__Il2CppFullySharedGenericType"
                | "__Il2CppFullySharedGenericStructType"
                | "Il2CppFullySharedGeneric"
                | "Il2CppFullySharedGenericStruct"
        );
    }
    // Qualified: identifier segments joined by `.` / `::`, last is a placeholder.
    let mut last_identifier: Option<&str> = None;
    let mut expect_identifier = true;
    for text in &texts {
        if expect_identifier {
            if !is_identifier_token(text) {
                return false;
            }
            last_identifier = Some(text);
            expect_identifier = false;
        } else if *text == "." || *text == "::" {
            expect_identifier = true;
        } else {
            return false;
        }
    }
    if expect_identifier {
        return false;
    }
    matches!(
        last_identifier,
        Some(
            "__Il2CppFullySharedGenericType"
                | "__Il2CppFullySharedGenericStructType"
                | "Il2CppFullySharedGeneric"
                | "Il2CppFullySharedGenericStruct"
        )
    )
}

// --- InstanceTypeArguments --------------------------------------------------

/// 体是按某个实例分析的（只有值类型实参的泛型类没有共享体，<c>KeyedPriorityQueue&lt;uint, object, ulong&gt;</c>），类型外壳上那是 <c>K, V, P</c>。
/// 实参表和这个实例一模一样的（类型自己、嵌套类型）写回形参；别的泛型上和实例里唯一一个非 object 实参相同的也是那个形参（<c>Comparer&lt;ulong&gt;.Default</c> 是 <c>Comparer&lt;P&gt;.Default</c>）。
fn instance_type_arguments_rewriter(
    stream: &TokenStream,
    instance: &[String],
    shared: &[bool],
    declared: &[String],
    owners: &HashSet<String>,
) -> TokenStream {
    // 实例的每一位都是共享占位时，这份体就是泛型定义本身（see C# doc).
    let definition =
        shared.len() == instance.len() && !shared.is_empty() && shared.iter().all(|item| *item);
    let flags = vec![true; stream.tokens.len()];
    let tokens = rewrite_generic_names(
        &stream.tokens,
        0,
        &flags,
        &mut |identifier, _before, args| {
            let argument_texts: Vec<String> = args
                .iter()
                .map(|arg| {
                    concat_text(&TokenStream {
                        tokens: arg.clone(),
                    })
                    .trim()
                    .to_string()
                })
                .collect();
            if (!definition || owners.contains(identifier)) && argument_texts == instance {
                return Some(
                    declared
                        .iter()
                        .map(|name| vec![Token::new(name.clone())])
                        .collect(),
                );
            }
            if definition {
                return None;
            }
            let owner_or_element_helper = owners.contains(identifier)
                || matches!(
                    identifier,
                    "Comparer"
                        | "EqualityComparer"
                        | "IComparer"
                        | "IEqualityComparer"
                        | "Nullable"
                        | "KeyValuePair"
                        | "ArraySegment"
                        | "Span"
                        | "ReadOnlySpan"
                        | "Memory"
                        | "ReadOnlyMemory"
                );
            let mut replaced: Vec<Vec<Token>> = Vec::with_capacity(args.len());
            let mut changed = false;
            for (arg, text) in args.iter().zip(argument_texts.iter()) {
                let matches: Vec<usize> = instance
                    .iter()
                    .enumerate()
                    .filter(|(_, item)| *item == text)
                    .map(|(i, _)| i)
                    .collect();
                if text == "object" || matches.len() != 1 {
                    replaced.push(arg.clone());
                    continue;
                }
                // 对于非宿主/非元素助手容器（如 `List<int>`、`Dictionary<string, float>`），
                // 绝不把常见基元类型实参（int/float/bool/string 等）盲目替换成外层泛型形参 TKey/TValue！
                if !owner_or_element_helper && is_common_concrete_primitive(text) {
                    replaced.push(arg.clone());
                    continue;
                }
                changed = true;
                replaced.push(vec![Token::new(declared[matches[0]].clone())]);
            }
            if changed { Some(replaced) } else { None }
        },
    );
    TokenStream { tokens }
}

fn is_common_concrete_primitive(text: &str) -> bool {
    matches!(
        text,
        "bool"
            | "byte"
            | "sbyte"
            | "short"
            | "ushort"
            | "char"
            | "int"
            | "uint"
            | "long"
            | "ulong"
            | "nint"
            | "nuint"
            | "float"
            | "double"
            | "decimal"
            | "string"
    )
}

// --- TypeParameterPlaceholders ----------------------------------------------

fn type_parameter_placeholders_rewriter(
    stream: &TokenStream,
    names: &HashMap<String, String>,
) -> TokenStream {
    // Token approximation of SyntaxFacts.IsInTypeOnlyContext (see file header).
    let tokens = stream
        .tokens
        .iter()
        .enumerate()
        .map(|(index, token)| {
            let mut token = token.clone();
            if is_identifier_token(&token.text) {
                if let Some(replacement) = names.get(&token.text) {
                    let previous = if index > 0 {
                        Some(stream.tokens[index - 1].text.as_str())
                    } else {
                        None
                    };
                    let next = stream.tokens.get(index + 1).map(|t| t.text.as_str());
                    let previous_is_type_context = matches!(
                        previous,
                        Some(
                            "<" | ","
                                | "("
                                | "."
                                | "::"
                                | "typeof"
                                | "sizeof"
                                | "default"
                                | "new"
                                | "is"
                                | "as"
                                | "catch"
                                | "base"
                        )
                    );
                    let next_is_type_context = matches!(
                        next,
                        Some(
                            "<" | "." | "::" | "," | ">" | ")" | "[" | "]" | ";" | "*" | "?" | "&"
                        )
                    );
                    if previous_is_type_context || next_is_type_context {
                        token.text = replacement.clone();
                    }
                }
            }
            token
        })
        .collect();
    TokenStream { tokens }
}

// ---------------------------------------------------------------------------
// CompilerGeneratedMembers pruning (member level) + CSharpUnsafeContexts.Mark.
// ---------------------------------------------------------------------------

fn prune_marked_members(
    mut members: Vec<Member>,
    externally_referenced: Option<&HashSet<String>>,
    header_text: &str,
) -> Vec<Member> {
    if !members.iter().any(|m| m.marked) {
        return members;
    }
    let mut referenced: HashSet<String> = externally_referenced.cloned().unwrap_or_default();
    for identifier in identifiers_in_text(header_text) {
        referenced.insert(identifier);
    }
    for member in &members {
        if !member.marked {
            for identifier in identifiers_in_text(&member.text) {
                referenced.insert(identifier);
            }
        }
    }

    let mut kept: HashSet<usize> = HashSet::new();
    loop {
        let mut changed = false;
        for (index, member) in members.iter().enumerate() {
            if member.marked
                && !kept.contains(&index)
                && member
                    .declared_names
                    .iter()
                    .any(|name| referenced.contains(name))
            {
                kept.insert(index);
                for identifier in identifiers_in_text(&member.text) {
                    referenced.insert(identifier);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut index = 0;
    members.retain(|member| {
        let keep = !member.marked || kept.contains(&index);
        index += 1;
        keep
    });
    members
}

fn identifiers_in_text(text: &str) -> Vec<String> {
    token_stream_from_text(text)
        .tokens
        .into_iter()
        .filter(|token| is_identifier_token(&token.text))
        .map(|token| {
            token
                .text
                .strip_prefix('@')
                .map(str::to_string)
                .unwrap_or(token.text)
        })
        .collect()
}

/// NormalizeWhitespace 在关键字类型后面补空格：<c>implicit operator string (JSONNode d)</c>。源码写 <c>operator string(</c>。
/// Over a token stream there is no whitespace to tighten (tokens are discrete);
/// this is kept as the named pass-through so the Emit pipeline mirrors C#.
fn tighten_conversion_operators(stream: TokenStream) -> TokenStream {
    stream
}

/// Port of `CSharpRawByteArrays.Expand` (pure string pass in C# as well).
struct CSharpRawByteArrays;

impl CSharpRawByteArrays {
    const QUOTED_PREFIX: &'static str = "\"__IL2CPP_RAW_BYTES__:";
    const BYTES_PER_LINE: usize = 16;

    fn expand(source: &str) -> String {
        if source.is_empty() || !source.contains(Self::QUOTED_PREFIX) {
            return source.to_string();
        }
        let mut builder = String::with_capacity(source.len() + 1024);
        let bytes = source.as_bytes();
        let mut cursor = 0usize;
        while cursor < source.len() {
            let Some(relative) = source[cursor..].find(Self::QUOTED_PREFIX) else {
                builder.push_str(&source[cursor..]);
                break;
            };
            let marker_start = cursor + relative;
            let payload_start = marker_start + Self::QUOTED_PREFIX.len();
            let Some(marker_end_rel) = source[payload_start..].find('"') else {
                builder.push_str(&source[cursor..]);
                break;
            };
            let marker_end = payload_start + marker_end_rel;
            builder.push_str(&source[cursor..marker_start]);

            let line_start = source[..marker_start].rfind('\n');
            let indent_start = line_start.map(|p| p + 1).unwrap_or(0);
            let mut indent_len = 0usize;
            while indent_start + indent_len < marker_start
                && matches!(bytes[indent_start + indent_len], b' ' | b'\t')
            {
                indent_len += 1;
            }
            let indent = &source[indent_start..indent_start + indent_len];
            let newline = if line_start.is_some_and(|p| p > 0 && bytes[p - 1] == b'\r') {
                "\r\n"
            } else {
                "\n"
            };

            let base64 = &source[payload_start..marker_end];
            let Ok(decoded) = decode_base64(base64) else {
                builder.push_str(&source[marker_start..=marker_end]);
                cursor = marker_end + 1;
                continue;
            };

            for (index, byte) in decoded.iter().enumerate() {
                if index > 0 {
                    if index % Self::BYTES_PER_LINE == 0 {
                        builder.push(',');
                        builder.push_str(newline);
                        builder.push_str(indent);
                    } else {
                        builder.push_str(", ");
                    }
                }
                builder.push_str(&byte.to_string());
            }
            cursor = marker_end + 1;
        }
        builder
    }
}

fn decode_base64(text: &str) -> Result<Vec<u8>, ()> {
    // Minimal standard-alphabet decoder (Convert.FromBase64String equivalent,
    // ignoring whitespace between quartets).
    let mut values: Vec<u8> = Vec::new();
    for character in text.chars() {
        let value = match character {
            'A'..='Z' => character as u8 - b'A',
            'a'..='z' => character as u8 - b'a' + 26,
            '0'..='9' => character as u8 - b'0' + 52,
            '+' => 62,
            '/' => 63,
            '=' => break,
            c if c.is_whitespace() => continue,
            _ => return Err(()),
        };
        values.push(value);
    }
    if values.len() % 4 == 1 {
        return Err(());
    }
    let mut out = Vec::with_capacity(values.len() * 3 / 4);
    for chunk in values.chunks(4) {
        let mut accumulator: u32 = 0;
        for &value in chunk {
            accumulator = (accumulator << 6) | value as u32;
        }
        accumulator <<= (4 - chunk.len()) * 6;
        let bytes = [
            (accumulator >> 16) as u8,
            (accumulator >> 8) as u8,
            accumulator as u8,
        ];
        let keep = match chunk.len() {
            4 => 3,
            3 => 2,
            2 => 1,
            _ => 0,
        };
        out.extend_from_slice(&bytes[..keep]);
    }
    Ok(out)
}
