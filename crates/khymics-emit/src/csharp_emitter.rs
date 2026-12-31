//! Port of `Khymics.Decompiler/Emit/CSharpEmitter.cs` (1429 lines).
//!
//! Roslyn → token-stream mapping (applies file-wide):
//! - Every `*Syntax` value (`BlockSyntax`, `MemberDeclarationSyntax`,
//!   `ParameterListSyntax`, …) becomes a `khymics_cst::TokenStream` producing
//!   the same source text; `CSharpMethodBody`/`CSharpFieldInitializer` are the
//!   peer E1-B port's types (`super::csharp_type_shell_emitter`), whose
//!   `body`/`value`/`initializer` fields are token streams.
//! - Where C# inspects syntax-node kinds (last statement is a
//!   `ReturnStatementSyntax`, a trailing `LocalFunctionStatementSyntax`,
//!   `yield return` descendants outside lambda/local-function bodies, an
//!   annotated ctor-chain invocation, …), Rust inspects token text instead
//!   (`is_jump_statement_tokens`-style predicates, block spans, top-level
//!   statement splitting). Each such predicate is a documented token-level
//!   equivalent; the decision logic around it is unchanged. No
//!   `SyntaxRewriter` is used by the C# original in this file.
//! - `HirLegalizer.Legalize` is mirrored by `super::hir` (minimal identity
//!   stub, NOTE(E6) there); the two C# call sites are preserved verbatim.
//! - `System.Text.Json` (indented, string-enum converters) has no serde
//!   dependency available in this crate, so the facts/diagnostics documents
//!   are written by a small hand-rolled JSON writer below reproducing the
//!   STJ shape (property order and names as in the C# anonymous objects /
//!   records, enums as strings).
//! - The C# global `CSharpCoercion.IsEnumType` swap in `EmitBody`/`Emit` is
//!   mirrored through the assumed coercion-module swap helpers (see NOTE).
//!
//! NOTE(E1-A assumed sibling surface — lead reconciles): collaborators
//! ported in other Emit waves do not exist in the crate yet. Each import is
//! used exactly at the C# call sites of the same-named C# type:
//!   DeclaredMemberCollector::{fields, local_types} + DeclaredField{name,ty,
//!     is_static,is_auto_property}, DeclaredMethod{name,return_type,
//!     parameters,is_static,is_property,operator,is_indexer,generic_arity},
//!     ExternalType{namespace,name,fields,methods}.
//!   CSharpOperators::{classify -> Option<CSharpOperator{kind,token}>},
//!     CSharpOperatorKind::{Binary,Unary,Conversion}.
//!   CSharpNames::{identifier, method_identifier, type_name, property_of,
//!     open_generic_arity_method, open_generic_arity_type,
//!     strip_shared_generic_suffix}.
//!   CSharpCoercion::{push_is_enum_type, pop_is_enum_type,
//!     is_enum_type_global, is_value_type, is_unbound_type_parameter}
//!     (the C# `IsEnumType` static delegate as a push/pop stack).
//!   CSharpLocalNaming::suggest, CSharpSymbolNames::{new, parameter, local}.
//!   CSharpBodySugar::{apply, concrete_parameter_types},
//!   CSharpReachability::terminated, CSharpTypeArgumentElision::elide,
//!   CSharpLiteralSuffix::plain_under_numeric_casts,
//!   CSharpNameShortener::shorten, CSharpShellUsings::apply,
//!   CSharpInitializerSpacing::collapse, CSharpRankSpacing::tighten,
//!   CSharpRawByteArrays::expand, CSharpSyntaxAudit::analyze +
//!   CSharpSyntaxIssue{id,message,line,column},
//!   EvidenceWalker::collect, IntrinsicSupportSource::source.
//!   IParameterDefaultLookup: combined Rust face of the C#
//!     IParameterDefaultLookup + IParameterNameLookup +
//!     IMethodSignatureLookup (one C# class implements all three; Rust
//!     trait objects cannot downcast).

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::{EvidenceRef, EvidenceSet};
use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{DecompilerDiagnostic, DiagnosticSeverity, MethodKey, TargetAbi, TypeKey};
use khymics_cst::TokenStream;
use khymics_passes::semantics::async_state_machine_folding::AsyncStateMachineFolding;
use khymics_passes::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;
use khymics_passes::semantics::semantic_resolvers::IDeclaredFieldAccessibility;
use khymics_passes::structuring::structured_ast::StructuredMethod;
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

use super::csharp_body_sugar::CSharpBodySugar;
use super::csharp_coercion::CSharpCoercion;
use super::csharp_initializer_spacing::CSharpInitializerSpacing;
use super::csharp_literal_suffix::CSharpLiteralSuffix;
use super::csharp_local_naming::CSharpLocalNaming;
use super::csharp_name_shortener::CSharpNameShortener;
use super::csharp_names::CSharpNames;
use super::csharp_operators::{CSharpOperatorKind, CSharpOperators};
use super::csharp_rank_spacing::CSharpRankSpacing;
use super::csharp_raw_byte_arrays::CSharpRawByteArrays;
use super::csharp_reachability::CSharpReachability;
use super::csharp_shell_usings::CSharpShellUsings;
use super::csharp_statement_emitter::{
    CSharpStatementEmitter, extend_stream, is_assignment_like, is_empty_statement_tokens,
    is_invocation_like, parenthesize_if_needed, split_block_statements, split_top_level,
    statement_variant_name, top_level_index, ts,
};
use super::csharp_symbol_names::CSharpSymbolNames;
use super::csharp_syntax_audit::{CSharpSyntaxAudit, CSharpSyntaxIssue};
use super::csharp_type_argument_elision::CSharpTypeArgumentElision;
use super::csharp_type_renderer::CSharpTypeRenderer;
use super::csharp_type_shell_emitter::{CSharpFieldInitializer, CSharpMethodBody};
use super::declared_member_collector::{
    DeclaredField, DeclaredMemberCollector, DeclaredMethod, ExternalType,
};
use super::evidence_walker::EvidenceWalker;
use super::hir::HirLegalizer;
use super::intrinsic_support_source::IntrinsicSupportSource;
use super::parameter_default_lookup::{IParameterDefaultLookup, IParameterNameLookup};

/// C# `public sealed record CSharpEmission(string Source, string IntrinsicSupport, string FactsJson, string DiagnosticsJson)`.
#[derive(Clone, Debug)]
pub struct CSharpEmission {
    pub source: String,
    pub intrinsic_support: String,
    pub facts_json: String,
    pub diagnostics_json: String,
}

/// C# `public sealed class CSharpEmitter(IEnumMemberNamer? enumMembers = null,
/// IParameterDefaultLookup? parameterDefaults = null, CSharpShellUsings? usings = null,
/// IDeclaredFieldAccessibility? fieldAccess = null, IParameterNameLookup? parameterNames = null)`.
pub struct CSharpEmitter {
    enums: Option<Arc<dyn IEnumMemberNamer>>,
    parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
    usings: Option<Arc<CSharpShellUsings>>,
    field_access: Option<Arc<dyn IDeclaredFieldAccessibility>>,
    parameter_names: Option<Arc<dyn IParameterNameLookup>>,
    target_abi: Option<TargetAbi>,
}

impl CSharpEmitter {
    pub fn new(
        enum_members: Option<Arc<dyn IEnumMemberNamer>>,
        parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
        usings: Option<Arc<CSharpShellUsings>>,
        field_access: Option<Arc<dyn IDeclaredFieldAccessibility>>,
        parameter_names: Option<Arc<dyn IParameterNameLookup>>,
    ) -> Self {
        // C# primary-constructor field initializer:
        //   _parameterNames = parameterNames ?? parameterDefaults as IParameterNameLookup;
        let resolved_names = match parameter_names {
            Some(names) => Some(names),
            None => parameter_defaults.as_ref().map(|defaults| {
                // Trait-object upcast: IParameterDefaultLookup extends
                // IParameterNameLookup (assumed combined face, see NOTE).
                let lowered: Arc<dyn IParameterNameLookup> = defaults.clone();
                lowered
            }),
        };
        Self {
            enums: enum_members,
            parameter_defaults,
            usings,
            field_access,
            parameter_names: resolved_names,
            target_abi: None,
        }
    }

    /// C# `CSharpEmitter(..., TargetAbi? targetAbi = null)` builder face.
    pub fn with_target_abi(mut self, target_abi: TargetAbi) -> Self {
        self.target_abi = Some(target_abi);
        self
    }

    fn enums_ref(&self) -> Option<&dyn IEnumMemberNamer> {
        self.enums.as_deref()
    }

    fn parameter_names_ref(&self) -> Option<&dyn IParameterNameLookup> {
        self.parameter_names.as_deref()
    }

    /// <summary>单方法预览只补本类型里真正用到的字段。外类型、外方法一律不造
    /// <c>throw NotSupportedException("声明桩")</c>——那不是源码，完整游戏看按类型导出。</summary>
    /// Faithful to C# `DeclaredMembers` (`CSharpEmitter.cs:44-54`): fields
    /// only. The collector's `Methods`/`ExternalStatics` faces and the
    /// `ExternalTypeStubs`/`NestedTypeStubs` builders also exist in C# but
    /// have no callers in `EmitCore` (it hardcodes `externals` empty,
    /// `CSharpEmitter.cs:1122`); they are ported below as dead members.
    fn declared_members(&self, method: &StructuredMethod) -> Vec<TokenStream> {
        let fields = DeclaredMemberCollector::fields(
            &method.body,
            &method.method.declaring_type,
            Some(&method.method.name),
        );
        fields
            .iter()
            .map(|field| self.stub_field(field, false, Some(&method.method.declaring_type)))
            .collect()
    }

    fn stub_field(
        &self,
        field: &DeclaredField,
        force_static: bool,
        owner: Option<&TypeKey>,
    ) -> TokenStream {
        let modifiers = self.field_modifiers(force_static || field.is_static, owner, &field.name);

        // 访问点已经写成属性名了，声明也得是属性——自动属性在源码里就是这一行。
        if field.is_auto_property {
            let mut out = TokenStream::new();
            extend_stream(&mut out, modifiers);
            extend_stream(&mut out, CSharpTypeRenderer::render_storage(&field.ty));
            out.token(field.name.clone());
            extend_stream(&mut out, ts(&["{"]));
            extend_stream(&mut out, Self::auto_accessor("get"));
            extend_stream(&mut out, Self::auto_accessor("set"));
            extend_stream(&mut out, ts(&["}"]));
            return out;
        }

        let mut out = TokenStream::new();
        extend_stream(&mut out, modifiers);
        extend_stream(&mut out, CSharpTypeRenderer::render_storage(&field.ty));
        out.token(field.name.clone());
        out.token(";");
        out
    }

    /// <summary>il2cpp 的字段访问位与 <c>FieldAttributes</c> 相同：private < … < public。
    /// 查不到就保持 public，单文件桩才编得过。</summary>
    fn field_modifiers(&self, is_static: bool, owner: Option<&TypeKey>, name: &str) -> TokenStream {
        let mut access = self.field_access_tokens(owner, name);
        if is_static {
            access.token("static");
        }
        access
    }

    fn field_access_tokens(&self, owner: Option<&TypeKey>, name: &str) -> TokenStream {
        let mask = owner.and_then(|ty| {
            self.field_access
                .as_ref()
                .and_then(|access| access.field_access_mask(ty, name))
        });
        let Some(mask) = mask else {
            return ts(&["public"]);
        };
        match mask {
            0x02 | 0x03 => ts(&["internal"]),
            0x04 => ts(&["protected"]),
            0x05 => ts(&["protected", "internal"]),
            0x06 => ts(&["public"]),
            _ => ts(&["private"]),
        }
    }

    /// <summary>自动属性的访问器：这个成员在源码里就是自动属性，桩也照自动属性写——它有真实存储，
    /// 抛异常的访问器会把"读写这个属性"变成不可执行。</summary>
    fn auto_accessor(kind: &str) -> TokenStream {
        // C# AutoAccessor: `AccessorDeclaration(kind).WithSemicolonToken(...)` → `get;`
        let mut out = TokenStream::new();
        out.token(kind.to_string());
        out.token(";");
        out
    }

    /// <summary>桩方法只为让这一个文件自洽，绝不冒充实现——体内直接抛，避免被误读成已恢复的逻辑。</summary>
    fn stub_method(stub: &DeclaredMethod, extra_modifier: Option<&str>) -> TokenStream {
        if let Some(sugar) = &stub.operator {
            Self::stub_operator(stub, sugar)
        } else if stub.is_indexer {
            Self::stub_indexer(stub)
        } else if stub.is_property {
            Self::stub_property(stub, extra_modifier)
        } else {
            Self::stub_method_core(stub, extra_modifier)
        }
    }

    /// <summary>索引器桩。调用点写成了 <c>x[i]</c>，只有索引器声明接得住；索引器不能是静态的。</summary>
    fn stub_indexer(stub: &DeclaredMethod) -> TokenStream {
        let mut out = ts(&["public"]);
        extend_stream(
            &mut out,
            CSharpTypeRenderer::render_storage(&stub.return_type),
        );
        extend_stream(&mut out, ts(&["this", "["]));
        let mut first = true;
        for (index, ty) in stub.parameters.iter().enumerate() {
            if !first {
                out.token(",");
            }
            first = false;
            extend_stream(&mut out, CSharpTypeRenderer::render_storage(ty));
            out.token(format!("index{index}"));
        }
        extend_stream(&mut out, ts(&["]", "{"]));
        extend_stream(&mut out, Self::accessor("get"));
        extend_stream(&mut out, Self::accessor("set"));
        extend_stream(&mut out, ts(&["}"]));
        out
    }

    /// <summary>运算符桩。调用点已经写成 <c>a + b</c>、<c>(int)x</c>，只有真正的运算符声明才接得住。</summary>
    fn stub_operator(
        stub: &DeclaredMethod,
        sugar: &super::csharp_operators::CSharpOperator,
    ) -> TokenStream {
        let mut out = ts(&["public", "static"]);
        if matches!(sugar.kind, CSharpOperatorKind::Conversion) {
            out.token("explicit");
            extend_stream(
                &mut out,
                CSharpTypeRenderer::render_storage(&stub.return_type),
            );
        } else {
            extend_stream(
                &mut out,
                CSharpTypeRenderer::render_storage(&stub.return_type),
            );
            out.token("operator");
            out.token(sugar.token.clone());
        }
        out.token("(");
        let mut first = true;
        for (index, ty) in stub.parameters.iter().enumerate() {
            if !first {
                out.token(",");
            }
            first = false;
            extend_stream(&mut out, CSharpTypeRenderer::render_storage(ty));
            out.token(format!("arg{index}"));
        }
        extend_stream(&mut out, ts(&[")", "=>"]));
        extend_stream(&mut out, Self::stub_throw());
        out.token(";");
        out
    }

    /// <summary>属性桩两个访问器都补上：调用点只用到一侧时另一侧无害，而只补一侧会在另一侧
    /// 出现时变成 CS0154/CS0200。</summary>
    fn stub_property(stub: &DeclaredMethod, extra_modifier: Option<&str>) -> TokenStream {
        let mut out = ts(&["public"]);
        if let Some(modifier) = extra_modifier {
            out.token(modifier.to_string());
        }
        extend_stream(
            &mut out,
            CSharpTypeRenderer::render_storage(&stub.return_type),
        );
        out.token(stub.name.clone());
        extend_stream(&mut out, ts(&["{"]));
        extend_stream(&mut out, Self::accessor("get"));
        extend_stream(&mut out, Self::accessor("set"));
        extend_stream(&mut out, ts(&["}"]));
        out
    }

    fn accessor(kind: &str) -> TokenStream {
        let mut out = TokenStream::new();
        out.token(kind.to_string());
        extend_stream(&mut out, ts(&["=>"]));
        extend_stream(&mut out, Self::stub_throw());
        out.token(";");
        out
    }

    fn stub_throw() -> TokenStream {
        let mut out = ts(&[
            "throw",
            "new",
            "System.NotSupportedException",
            "(",
            "\"声明桩：该成员定义在本方法之外\"",
            ")",
        ]);
        let _ = &mut out;
        out
    }

    fn stub_method_core(stub: &DeclaredMethod, extra_modifier: Option<&str>) -> TokenStream {
        let mut out = ts(&["public"]);
        if let Some(modifier) = extra_modifier {
            out.token(modifier.to_string());
        }
        if stub.generic_arity == 1
            && matches!(stub.return_type, TypeConstraint::ManagedReference { .. })
        {
            out.token("T");
        } else {
            extend_stream(
                &mut out,
                CSharpTypeRenderer::render_storage(&stub.return_type),
            );
        }
        out.token(stub.name.clone());
        if stub.generic_arity == 1 {
            extend_stream(&mut out, ts(&["<", "T", ">"]));
        }
        out.token("(");
        let mut first = true;
        for (index, ty) in stub.parameters.iter().enumerate() {
            if !first {
                out.token(",");
            }
            first = false;
            extend_stream(&mut out, CSharpTypeRenderer::render_storage(ty));
            out.token(format!("arg{index}"));
        }
        extend_stream(&mut out, ts(&[")", "=>"]));
        extend_stream(&mut out, Self::stub_throw());
        out.token(";");
        out
    }

    /// <summary>宿主类型里的嵌套类型桩。<c>Outer.Inner</c> 在 script.json 里写成"命名空间 Outer + 类型
    /// Inner"，而 Outer 就是本文件的宿主类：发成命名空间会与类名撞车，发成嵌套类才对。</summary>
    // NOTE(port): dead in C# too — `NestedTypeStubs` (`CSharpEmitter.cs:271`)
    // has no call sites anywhere in the C# Emit layer; kept as the faithful
    // port of that member (see the deviation NOTE at the assembly site).
    #[allow(dead_code)]
    fn nested_type_stubs(&self, nested: &[ExternalType]) -> Vec<TokenStream> {
        nested
            .iter()
            .map(|item| {
                let mut out = ts(&["public", "class"]);
                out.token(CSharpNames::identifier(Some(&item.name), "type"));
                extend_stream(&mut out, ts(&["{"]));
                for field in item.fields.iter() {
                    let stub = self.stub_field(field, false, None);
                    extend_stream(&mut out, stub);
                }
                for declared in item.methods.iter() {
                    let extra = if declared.is_static {
                        Some("static")
                    } else {
                        None
                    };
                    let stub = Self::stub_method(declared, extra);
                    extend_stream(&mut out, stub);
                }
                extend_stream(&mut out, ts(&["}"]));
                out
            })
            .collect()
    }

    /// <summary>为外部程序集里被静态调用的类型补桩，让 <c>DG.Tweening.ShortcutExtensions.DOKill(...)</c>
    /// 这种贴近源码的写法能原样保留下来，而不是退回成不可读的 intrinsic 调用。</summary>
    // NOTE(port): dead in C# too — `ExternalTypeStubs` (`CSharpEmitter.cs:293`)
    // has no call sites; `EmitCore` hardcodes `externals` empty (line 1122).
    // Kept as the faithful port of that member.
    #[allow(dead_code)]
    fn external_type_stubs(&self, externals: &[ExternalType]) -> Vec<TokenStream> {
        // 嵌套类型的外层类型落在命名空间位（`A.B` 下的 `C`）。外层自己也要发桩时，同一个名字
        // 就既是类又是命名空间（CS0101）。按包含关系发成真正的嵌套类，引用处写 `A.B.C` 照样
        // 解析得到，而且这本来就是 C# 里嵌套类型的写法。
        let outer: HashSet<String> = externals.iter().map(Self::external_full_name).collect();
        let mut inner: HashMap<String, Vec<ExternalType>> = HashMap::new();
        for item in externals.iter() {
            if outer.contains(&item.namespace) {
                inner
                    .entry(item.namespace.clone())
                    .or_default()
                    .push(item.clone());
            }
        }

        fn build(
            emitter: &CSharpEmitter,
            external: &ExternalType,
            inner: &HashMap<String, Vec<ExternalType>>,
        ) -> TokenStream {
            // 类本身不能是 static：同一个外部类型往往还出现在返回位、参数位和变量声明上，
            // 静态类在那些位置一律非法。方法保持 static 即可满足调用点的写法。
            let mut out = ts(&["public", "class"]);
            out.token(CSharpNames::identifier(Some(&external.name), "type"));
            extend_stream(&mut out, ts(&["{"]));
            for field in external.fields.iter() {
                let stub = emitter.stub_field(field, false, None);
                extend_stream(&mut out, stub);
            }
            // 实例成员也会进来（`((T)x).M()` 这种调用点），各按自己的静态性发。
            for item in external.methods.iter() {
                let suppressed = item.is_property
                    && external
                        .fields
                        .iter()
                        .any(|field| field.is_auto_property && field.name == item.name);
                if suppressed {
                    continue;
                }
                let extra = if item.is_static { Some("static") } else { None };
                let stub = CSharpEmitter::stub_method(item, extra);
                extend_stream(&mut out, stub);
            }
            let children = inner
                .get(&CSharpEmitter::external_full_name(external))
                .cloned()
                .unwrap_or_default();
            for child in children.iter() {
                let built = build(emitter, child, inner);
                extend_stream(&mut out, built);
            }
            extend_stream(&mut out, ts(&["}"]));
            out
        }

        let mut result = Vec::new();
        for external in externals.iter() {
            if outer.contains(&external.namespace) {
                continue;
            }
            let built = build(self, external, &inner);
            if external.namespace.trim().is_empty() {
                result.push(built);
            } else {
                let mut out = ts(&["namespace"]);
                out.token(CSharpNames::type_name(&external.namespace));
                extend_stream(&mut out, ts(&["{"]));
                extend_stream(&mut out, built);
                extend_stream(&mut out, ts(&["}"]));
                result.push(out);
            }
        }
        result
    }

    /// <summary>这个文件里真实存在的命名空间与类型全名。省略前缀之前要拿它核对：省掉之后剩下的名字
    /// 得仍然指向同一个东西，而在单方法导出文件里，除了宿主类型就只有桩，能数得清。</summary>
    fn declared_names(
        method: &StructuredMethod,
        externals: &[ExternalType],
    ) -> (Vec<String>, Vec<String>) {
        let mut types: Vec<String> = Vec::new();
        let mut namespaces: Vec<String> = Vec::new();
        fn add(
            enclosing_namespace: &str,
            type_name: &str,
            types: &mut Vec<String>,
            namespaces: &mut Vec<String>,
        ) {
            let mut value = enclosing_namespace.to_string();
            while !value.is_empty() {
                namespaces.push(value.clone());
                value = match value.rfind('.') {
                    Some(dot) => value[..dot].to_string(),
                    None => String::new(),
                };
            }
            if enclosing_namespace.is_empty() {
                types.push(type_name.to_string());
            } else {
                types.push(format!("{enclosing_namespace}.{type_name}"));
            }
        }

        add(
            &method.method.declaring_type.namespace,
            &Self::declaring_type_name(method),
            &mut types,
            &mut namespaces,
        );
        for external in externals.iter() {
            add(
                &external.namespace,
                &external.name,
                &mut types,
                &mut namespaces,
            );
        }
        (types, namespaces)
    }

    fn external_full_name(external: &ExternalType) -> String {
        if external.namespace.trim().is_empty() {
            external.name.clone()
        } else {
            format!("{}.{}", external.namespace, external.name)
        }
    }
}

// ---------------------------------------------------------------------------
// Token-level block surgery for TrimTrailingReturn / GroupDeclarations /
// HasYieldReturn. C# walks Roslyn statement nodes; here statements are the
// token streams produced by `split_block_statements`, and nested blocks are
// located by brace matching — the token equivalents of the C#
// `BlockSyntax`/`IfStatementSyntax`/`TryStatementSyntax`/`Using`/`Lock`
// pattern matches in `TrimTailStatement`.
// ---------------------------------------------------------------------------

fn wrap_statements(statements: &[TokenStream]) -> TokenStream {
    let mut out = ts(&["{"]);
    for stmt in statements.iter() {
        extend_stream(&mut out, stmt.clone());
    }
    out.token("}");
    out
}

/// Span (open, close) of the first `{…}` block at brace depth 0 in `stream`
/// at or after `from`. None when there is no top-level block.
fn first_block_span(stream: &TokenStream, from: usize) -> Option<(usize, usize)> {
    let mut i = from;
    while i < stream.tokens.len() {
        if stream.tokens[i].text == "{" {
            let close = matching_close_pub(stream, i);
            return if close < stream.tokens.len() {
                Some((i, close))
            } else {
                None
            };
        }
        i += 1;
    }
    None
}

fn matching_close_pub(stream: &TokenStream, open_at: usize) -> usize {
    let mut depth = 0i32;
    for (i, token) in stream.tokens.iter().enumerate().skip(open_at) {
        match token.text.as_str() {
            "{" | "(" | "[" => depth += 1,
            "}" | ")" | "]" => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    stream.tokens.len()
}

/// Replace token range `span` (inclusive) with `replacement`.
fn replace_span(
    stream: &TokenStream,
    span: (usize, usize),
    replacement: &TokenStream,
) -> TokenStream {
    let mut out = TokenStream::new();
    out.tokens.extend_from_slice(&stream.tokens[..span.0]);
    out.tokens.extend(replacement.tokens.iter().cloned());
    out.tokens.extend_from_slice(&stream.tokens[span.1 + 1..]);
    out
}

fn block_inner(stream: &TokenStream, span: (usize, usize)) -> TokenStream {
    TokenStream {
        tokens: stream.tokens[span.0..=span.1].to_vec(),
    }
}

fn is_local_function_tokens(statement: &TokenStream) -> bool {
    // Token equivalent of `LocalFunctionStatementSyntax`: a statement of the
    // shape `<type-or-modifiers*> <name> (<params>) <type-param-list?> {…}`
    // that is not a control-flow statement and does not end with `;`.
    if statement_is_empty(statement) {
        return false;
    }
    let first = statement
        .tokens
        .first()
        .map(|t| t.text.as_str())
        .unwrap_or("");
    if matches!(
        first,
        "if" | "for"
            | "foreach"
            | "while"
            | "do"
            | "switch"
            | "try"
            | "using"
            | "lock"
            | "return"
            | "throw"
            | "break"
            | "continue"
            | "goto"
            | "else"
            | "catch"
            | "finally"
            | "yield"
            | "checked"
            | "unchecked"
    ) {
        return false;
    }
    // ends with a block, and has a top-level parameter list before that block
    if statement.tokens.last().map(|t| t.text.as_str()) != Some("}") {
        return false;
    }
    let Some((open, _close)) = first_block_span(statement, 0) else {
        return false;
    };
    // a '(' at depth 0 before the block, with at least the name token before it
    let mut depth_paren = 0i32;
    let mut saw_paren = false;
    for token in statement.tokens[..open].iter() {
        match token.text.as_str() {
            "(" => {
                if depth_paren == 0 && !saw_paren {
                    saw_paren = true;
                }
                depth_paren += 1;
            }
            ")" => depth_paren -= 1,
            _ => {}
        }
    }
    saw_paren
}

fn statement_is_empty(statement: &TokenStream) -> bool {
    is_empty_statement_tokens(statement)
}

fn is_void_return_tokens(statement: &TokenStream) -> bool {
    // `return;` — ReturnStatementSyntax with Expression == null.
    statement.tokens.len() == 2
        && statement.tokens[0].text == "return"
        && statement.tokens[1].text == ";"
}

fn is_yield_break_tokens(statement: &TokenStream) -> bool {
    statement.tokens.len() == 3
        && statement.tokens[0].text == "yield"
        && statement.tokens[1].text == "break"
        && statement.tokens[2].text == ";"
}

impl CSharpEmitter {
    /// <summary>方法体末尾那条空 <c>return;</c>：…（C# doc 注释见原文件）</summary>
    /// <param name="iterator">迭代器体（另有 <c>yield return</c>）：末尾的 <c>yield break;</c> 同样多余。</param>
    pub(crate) fn trim_trailing_return(body: &TokenStream, iterator: bool) -> TokenStream {
        // 末尾的局部函数声明（放在块末）不挡落出的 return：先拿开，修剪完再接回去。
        let mut statements = split_block_statements(body);
        let mut declarations: Vec<TokenStream> = Vec::new();
        while matches!(statements.last(), Some(last) if is_local_function_tokens(last)) {
            declarations.insert(0, statements.pop().unwrap());
        }

        while !statements.is_empty() {
            let last_index = statements.len() - 1;
            let trimmed = Self::trim_tail_statement(&statements[last_index].clone(), iterator);
            statements[last_index] = trimmed;
            let removable = is_void_return_tokens(&statements[last_index])
                || (iterator && is_yield_break_tokens(&statements[last_index]));
            if !removable {
                break;
            }
            statements.pop();
        }

        statements.extend(declarations);
        wrap_statements(&statements)
    }

    fn trim_tail_statement(statement: &TokenStream, iterator: bool) -> TokenStream {
        // C# pattern order: BlockSyntax, If (no else / with else), Try,
        // Using, Lock — all with BlockSyntax bodies.
        let first = statement
            .tokens
            .first()
            .map(|t| t.text.as_str())
            .unwrap_or("");
        let first_is_block =
            first == "{" && matching_close_pub(statement, 0) == statement.tokens.len() - 1;
        if first_is_block {
            return Self::trim_trailing_return(statement, iterator);
        }
        match first {
            "if" => Self::trim_if_tail(statement, iterator),
            "try" => Self::trim_try_tail(statement, iterator),
            "using" | "lock" => Self::trim_scoped_tail(statement, iterator),
            _ => statement.clone(),
        }
    }

    fn trim_if_tail(statement: &TokenStream, iterator: bool) -> TokenStream {
        let Some(then_span) = first_block_span(statement, 0) else {
            return statement.clone();
        };
        let then_block = block_inner(statement, then_span);
        let trimmed_then = Self::trim_trailing_return(&then_block, iterator);
        let mut out = replace_span(statement, then_span, &trimmed_then);
        // look for `else` right after the then-block (in the replaced stream)
        let after_then = then_span.0 + trimmed_then.tokens.len();
        if out.tokens.get(after_then).map(|t| t.text.as_str()) != Some("else") {
            return out;
        }
        // C# requires Else.Statement to be a BlockSyntax; `else if` is untouched.
        let else_start = after_then + 1;
        if out.tokens.get(else_start).map(|t| t.text.as_str()) == Some("if") {
            return out;
        }
        if let Some(else_span) = first_block_span(&out, else_start) {
            let else_block = block_inner(&out, else_span);
            let trimmed_else = Self::trim_trailing_return(&else_block, iterator);
            out = replace_span(&out, else_span, &trimmed_else);
        }
        out
    }

    fn trim_try_tail(statement: &TokenStream, iterator: bool) -> TokenStream {
        let mut out = statement.clone();
        // try block first, then each catch block (finally block is not trimmed in C#).
        let mut search_from = 0usize;
        loop {
            let Some(span) = first_block_span(&out, search_from) else {
                break;
            };
            let block = block_inner(&out, span);
            let trimmed = Self::trim_trailing_return(&block, iterator);
            out = replace_span(&out, span, &trimmed);
            search_from = span.0 + trimmed.tokens.len();
            // stop before `finally`: find its block span and end there
            let mut i = search_from;
            let mut stop = false;
            while i < out.tokens.len() {
                if out.tokens[i].text == "finally" {
                    stop = true;
                    break;
                }
                if out.tokens[i].text == "catch" {
                    break;
                }
                i += 1;
            }
            if stop {
                break;
            }
            search_from = i;
            if i >= out.tokens.len() {
                break;
            }
        }
        out
    }

    fn trim_scoped_tail(statement: &TokenStream, iterator: bool) -> TokenStream {
        // Using/Lock with a block body: trim that block (header untouched).
        if let Some(span) = first_block_span(statement, 0) {
            let block = block_inner(statement, span);
            let trimmed = Self::trim_trailing_return(&block, iterator);
            replace_span(statement, span, &trimmed)
        } else {
            statement.clone()
        }
    }

    /// <summary>体里（不算 lambda / 局部函数）有 <c>yield return</c>：去掉末尾的 yield break 之后仍是迭代器。</summary>
    pub(crate) fn has_yield_return(body: &TokenStream) -> bool {
        fn scan(stream: &TokenStream) -> bool {
            let mut i = 0usize;
            while i + 1 < stream.tokens.len() {
                let text = stream.tokens[i].text.as_str();
                if text == "=>" {
                    // skip the lambda body (block or expression) — C# excludes
                    // AnonymousFunctionExpressionSyntax subtrees.
                    i += 1;
                    if stream.tokens.get(i).map(|t| t.text.as_str()) == Some("{") {
                        i = matching_close_pub(stream, i) + 1;
                        continue;
                    }
                    continue;
                }
                if text == "yield" && stream.tokens[i + 1].text == "return" {
                    return true;
                }
                i += 1;
            }
            false
        }
        for statement in split_block_statements(body).iter() {
            if is_local_function_tokens(statement) {
                continue;
            }
            if scan(statement) {
                return true;
            }
            // nested blocks (if/try bodies etc.) are scanned by the flat token
            // scan above; local functions nested deeper are excluded by the
            // statement-level check only at this level — documented token
            // approximation of the C# descendant walk.
        }
        false
    }

    /// <summary>方法开头那一长串 <c>T x = default(T);</c>：…按类型并成几条即可。</summary>
    fn group_declarations(body: &TokenStream) -> TokenStream {
        let statements = split_block_statements(body);
        let mut prefix_end = 0usize;
        while prefix_end < statements.len() {
            match parse_local_declaration(&statements[prefix_end]) {
                Some(decl)
                    if decl
                        .variables
                        .iter()
                        .all(|v| is_zero_initializer_tokens(&v.init)) =>
                {
                    prefix_end += 1;
                }
                _ => break,
            }
        }
        if prefix_end < 2 {
            return body.clone();
        }

        // group by type text (var stays per-statement, keyed like C#)
        let mut order: Vec<String> = Vec::new();
        let mut groups: HashMap<String, Vec<TokenStream>> = HashMap::new();
        let mut var_groups: HashMap<String, Vec<TokenStream>> = HashMap::new();
        for (index, statement) in statements[..prefix_end].iter().enumerate() {
            let decl = parse_local_declaration(statement).unwrap();
            if decl.is_var {
                let first_name = decl
                    .variables
                    .first()
                    .map(|v| v.name.clone())
                    .unwrap_or_default();
                let key = format!("__var__{index}_{first_name}");
                order.push(key.clone());
                var_groups.insert(key, vec![statement.clone()]);
            } else {
                let key = decl.type_text.clone();
                if !groups.contains_key(&key) && !order.contains(&key) {
                    order.push(key.clone());
                }
                groups.entry(key).or_default().push(statement.clone());
            }
        }

        let mut grouped: Vec<TokenStream> = Vec::new();
        for key in order.iter() {
            if let Some(items) = var_groups.get(key) {
                grouped.extend(items.iter().cloned());
                continue;
            }
            let items = groups.get(key).cloned().unwrap_or_default();
            let first_decl = parse_local_declaration(&items[0]).unwrap();
            let mut out = TokenStream::new();
            out.tokens.extend(first_decl.type_tokens.iter().cloned());
            let mut first_var = true;
            for item in items.iter() {
                let decl = parse_local_declaration(item).unwrap();
                for variable in decl.variables.iter() {
                    if !first_var {
                        out.token(",");
                    }
                    first_var = false;
                    out.token(variable.name.clone());
                    out.token("=");
                    // default(T) 在声明里已经写了 T，写成 default；null / 0 / false 原样留着。
                    if is_default_of_tokens(&variable.init.tokens) {
                        out.token("default");
                    } else {
                        extend_stream(&mut out, variable.init.clone());
                    }
                }
            }
            out.token(";");
            grouped.push(out);
        }

        grouped.extend(statements[prefix_end..].iter().cloned());
        wrap_statements(&grouped)
    }
}

struct LocalDeclarationTokens {
    type_tokens: Vec<khymics_cst::Token>,
    type_text: String,
    is_var: bool,
    variables: Vec<DeclaratorTokens>,
}

struct DeclaratorTokens {
    name: String,
    init: TokenStream,
}

/// Token equivalent of `LocalDeclarationStatementSyntax`: `<type> a = <init>, b = <init>;`
/// (a single declarator list ending in `;`, each declarator `<name> = <expr>`).
/// Returns None for anything else (including declarations without initializers).
fn parse_local_declaration(statement: &TokenStream) -> Option<LocalDeclarationTokens> {
    if statement.tokens.last().map(|t| t.text.as_str()) != Some(";") {
        return None;
    }
    let first = statement.tokens.first()?.text.as_str();
    if matches!(
        first,
        "return"
            | "if"
            | "for"
            | "foreach"
            | "while"
            | "do"
            | "switch"
            | "try"
            | "using"
            | "lock"
            | "throw"
            | "break"
            | "continue"
            | "goto"
            | "else"
            | "yield"
            | "case"
            | "default"
            | "checked"
            | "unchecked"
    ) {
        return None;
    }
    // find first top-level '=' — declarators start after the type tokens.
    // Type tokens end where the first declarator name begins: scan for a
    // top-level '=' whose preceding token is an identifier-ish name and
    // everything before that name is the type. Type may itself contain
    // `[]`, `<…>`, `?`, `.`, `*`, `::` — all single tokens here.
    let eq = top_level_index(statement, &["="])?;
    if eq < 2 {
        return None;
    }
    let name_index = eq - 1;
    let name = statement.tokens[name_index].text.clone();
    if !is_identifier_token(&name) {
        return None;
    }
    // init runs to the next top-level ',' or the trailing ';'
    let mut variables = Vec::new();
    let mut current_name = name;
    let mut current_name_index = name_index;
    let body_end = statement.tokens.len() - 1; // exclude ';'
    loop {
        let init_start = current_name_index + 2; // skip name and '='
        // find next top-level comma after init_start
        let mut depth = 0i32;
        let mut comma: Option<usize> = None;
        for i in init_start..body_end {
            match statement.tokens[i].text.as_str() {
                "(" | "[" | "{" | "<" => depth += 1,
                ")" | "]" | "}" | ">" => depth -= 1,
                "," if depth == 0 => {
                    comma = Some(i);
                    break;
                }
                _ => {}
            }
        }
        let init_end = comma.unwrap_or(body_end);
        if init_start >= init_end {
            return None;
        }
        let init = TokenStream {
            tokens: statement.tokens[init_start..init_end].to_vec(),
        };
        variables.push(DeclaratorTokens {
            name: current_name,
            init,
        });
        let Some(comma) = comma else { break };
        // next declarator: `<name> = …`
        if comma + 2 >= body_end {
            return None;
        }
        let next_name = statement.tokens[comma + 1].text.clone();
        if !is_identifier_token(&next_name) || statement.tokens[comma + 2].text != "=" {
            return None;
        }
        current_name = next_name;
        current_name_index = comma + 1;
    }
    let type_tokens = statement.tokens[..name_index].to_vec();
    // Roslyn only groups `LocalDeclarationStatementSyntax`: `this.X = 0;` /
    // `a.b = 0;` are expression statements, not declarations. The token read
    // must reject a "type" that is really a member-access receiver (`this.`,
    // `base.`, `a.`) or any non-type token.
    if !is_type_name_tokens(&type_tokens) {
        return None;
    }
    let type_text: String = type_tokens
        .iter()
        .map(|t| t.text.clone())
        .collect::<Vec<_>>()
        .join(" ");
    let is_var = type_tokens.len() == 1 && type_tokens[0].text == "var";
    Some(LocalDeclarationTokens {
        type_tokens,
        type_text,
        is_var,
        variables,
    })
}

/// Token shape of a C# type name: a dotted identifier chain (optionally
/// `global::`-rooted) with generic arguments, `[]`, `?`, `*` suffixes.
/// Rejects member-access receivers (`this.`, `base.`, `a.`) and expression
/// tokens so `this.X = 0;` is not mistaken for a local declaration.
fn is_type_name_tokens(tokens: &[khymics_cst::Token]) -> bool {
    if tokens.is_empty() {
        return false;
    }
    let last = tokens.last().map(|t| t.text.as_str()).unwrap_or("");
    if matches!(last, "." | "::" | "," | "=" | "(" | ")" | ";" | "{" | "}") {
        return false;
    }
    let first = tokens[0].text.as_str();
    if matches!(first, "this" | "base" | "new" | "return" | "throw" | "if" | "else" | "for" | "foreach" | "while" | "do" | "switch" | "case" | "break" | "continue" | "goto" | "try" | "catch" | "finally" | "using" | "lock" | "yield" | "await") {
        return false;
    }
    let mut depth = 0i32;
    for token in tokens {
        match token.text.as_str() {
            "<" | "[" => depth += 1,
            ">" | "]" => depth -= 1,
            "?" | "*" | "." | "::" => {}
            "," if depth > 0 => {}
            text if is_identifier_token(text) => {}
            _ => return false,
        }
        if depth < 0 {
            return false;
        }
    }
    depth == 0
}

fn is_identifier_token(text: &str) -> bool {
    let mut chars = text.chars();
    match chars.next() {
        Some(c) if c.is_alphabetic() || c == '_' || c == '@' => {
            chars.all(|c| c.is_alphanumeric() || c == '_')
        }
        _ => false,
    }
}

/// <summary>零值初值：<c>default(T)</c> / <c>default</c> / <c>null</c> / 数值零 / <c>false</c>。</summary>
fn is_zero_initializer_tokens(init: &TokenStream) -> bool {
    if init.tokens.is_empty() {
        return false;
    }
    if is_default_of_tokens(&init.tokens) {
        return true;
    }
    if init.tokens.len() == 1 {
        let text = init.tokens[0].text.as_str();
        return matches!(text, "default" | "null" | "false") || is_numeric_zero_token(text);
    }
    false
}

fn is_default_of_tokens(tokens: &[khymics_cst::Token]) -> bool {
    // `default` `(` … `)` covering the whole initializer
    tokens.len() >= 3
        && tokens[0].text == "default"
        && tokens[1].text == "("
        && tokens.last().map(|t| t.text.as_str()) == Some(")")
}

fn is_numeric_zero_token(text: &str) -> bool {
    let cleaned: String = text
        .trim_end_matches(['f', 'F', 'd', 'D', 'm', 'M', 'l', 'L', 'u', 'U'])
        .replace('_', "");
    if cleaned.is_empty() {
        return false;
    }
    cleaned.parse::<f64>().map(|v| v == 0.0).unwrap_or(false)
        || matches!(cleaned.as_str(), "0x0" | "0X0" | "0b0" | "0B0" | "0o0")
        || cleaned.chars().all(|c| c == '0' || c == '.')
}

struct Prologue {
    count: usize,
    fields: Vec<SemanticExpression>,
    pure: Vec<bool>,
}

impl CSharpEmitter {
    /// <summary>只发方法体。按类型发射时，签名由 metadata 的成员表定（那才是完整的），方法体接到那份
    /// 签名上；形参名跟着方法体走，否则体里引用的名字对不上声明。</summary>
    pub fn emit_body(
        method: &StructuredMethod,
        enum_members: Option<Arc<dyn IEnumMemberNamer>>,
        parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
        parameter_names: Option<Arc<dyn IParameterNameLookup>>,
    ) -> CSharpMethodBody {
        // C# ArgumentNullException.ThrowIfNull(method) — Rust callers hand a &.
        // C# global swap: `previousIsEnum = CSharpCoercion.IsEnumType;
        // if (enumMembers is not null) CSharpCoercion.IsEnumType = enumMembers.IsEnum;`
        // finally restore. The Rust coercion-module mirror is a push/pop
        // stack of enum predicates (assumed surface, see file header NOTE).
        let pushed = enum_members.is_some();
        if pushed {
            CSharpCoercion::push_is_enum_type(enum_members.clone());
        }
        let result =
            Self::emit_body_core(method, enum_members, parameter_defaults, parameter_names);
        if pushed {
            CSharpCoercion::pop_is_enum_type();
        }
        result
    }

    fn emit_body_core(
        method: &StructuredMethod,
        enum_members: Option<Arc<dyn IEnumMemberNamer>>,
        parameter_defaults: Option<Arc<dyn IParameterDefaultLookup>>,
        parameter_names: Option<Arc<dyn IParameterNameLookup>>,
    ) -> CSharpMethodBody {
        let enum_ref: Option<&dyn IEnumMemberNamer> = enum_members.as_deref();
        let defaults_ref: Option<&dyn IParameterDefaultLookup> = parameter_defaults.as_deref();
        let names_ref: Option<&dyn IParameterNameLookup> = parameter_names
            .as_deref()
            .or_else(|| defaults_ref.map(|d| d as &dyn IParameterNameLookup));
        // NOTE(E6): minimal mirror, full Hir port in wave E6 (see hir.rs).
        let method = HirLegalizer::legalize(method, enum_ref, names_ref);
        // 与 EmitCore 保持一致：在真实元数据上下文中，非泛型或多泛型形参方法体里残留的全共享占位类型与泄漏裸形参（如 T[]）
        // 绝不可写成未定义的 "T"（CS0246），统一按作用域安全降级为 "object"。
        let total_generic_arity = Self::declaring_type_arity(&method)
            + Self::effective_method_generic_arity(&method.method);
        let _shared_scope = if parameter_defaults.is_some() && total_generic_arity != 1 {
            Some(CSharpTypeRenderer::enter_shared_type_parameter_scope(
                Some("object"),
                total_generic_arity == 0,
            ))
        } else {
            None
        };
        let local_types =
            DeclaredMemberCollector::local_types(&method.body, method.locals.as_ref());
        let names = Arc::new(CSharpSymbolNames::new(
            &method.parameters,
            !method.is_static,
            &method.body,
            CSharpLocalNaming::suggest(&method.body, &local_types, names_ref),
        ));
        let make_emitter = || {
            CSharpStatementEmitter::new(
                names.clone(),
                Self::body_return_type(&method, enum_ref),
                Some(local_types.clone()),
                Some(method.method.declaring_type.clone()),
                Some(method.method.name.to_string()),
                enum_members.clone(),
                parameter_defaults.clone(),
            )
        };
        let statement_emitter = make_emitter();
        let emitted = statement_emitter.emit_block(&method.body);
        let type_argument_annotations = statement_emitter.take_type_argument_annotations();
        let parameters: Vec<String> = method
            .parameters
            .iter()
            .map(|p| names.parameter(p))
            .collect();
        let result = Self::finish(
            &method,
            emitted,
            &parameters,
            enum_ref,
            defaults_ref,
            &type_argument_annotations,
        );
        let Some(prologue) = Self::initializer_prologue(&method) else {
            return result;
        };

        // 构造器开头的字段初始化：另起发射器（那几句不碰局部，DeclaredLocals 从空开始），值按字段类型写好，
        // 剩下的体单独再发一遍。用不用由类型外壳按 metadata 决定。
        let body_statements = block_statements_of(&method.body);
        let Some(body_statements) = body_statements else {
            return result;
        };
        let prologue_block = StructuredMethodBlock {
            statements: body_statements[..prologue.count.min(body_statements.len())].to_vec(),
        };
        let stores = make_emitter().emit_block(&prologue_block.to_statement());
        let store_statements = split_block_statements(&stores);
        if store_statements.len() != prologue.fields.len() {
            return result;
        }

        let mut initializers: Vec<CSharpFieldInitializer> = Vec::new();
        for (index, field_expr) in prologue.fields.iter().enumerate() {
            let Some((field_name, value)) = field_name_and_value(field_expr) else {
                return result;
            };
            let Some(assignment) = simple_assignment_parts(&store_statements[index]) else {
                return result;
            };
            let _ = field_name;
            initializers.push(CSharpFieldInitializer {
                field: field_key_name_of(field_expr),
                value: assignment.1,
                pure: prologue.pure[index],
            });
            let _ = value;
        }

        let rest_block = StructuredMethodBlock {
            statements: body_statements[prologue.count.min(body_statements.len())..].to_vec(),
        };
        let rest_emitter = make_emitter();
        let rest = rest_emitter.emit_block(&rest_block.to_statement());
        let rest_annotations = rest_emitter.take_type_argument_annotations();
        CSharpMethodBody {
            field_initializers: initializers,
            without_field_initializers: Some(Box::new(Self::finish(
                &method,
                rest,
                &parameters,
                enum_ref,
                defaults_ref,
                &rest_annotations,
            ))),
            ..result
        }
    }

    fn finish(
        method: &StructuredMethod,
        mut block: TokenStream,
        parameters: &[String],
        enum_members: Option<&dyn IEnumMemberNamer>,
        parameter_defaults: Option<&dyn IParameterDefaultLookup>,
        type_argument_annotations: &[super::csharp_type_argument_elision::CallAnnotation],
    ) -> CSharpMethodBody {
        let initializer = if method.method.name.as_ref() == ".ctor" {
            Self::constructor_chain(method, &mut block)
        } else {
            None
        };
        let body_return = Self::body_return_type(method, enum_members);
        let returns_non_void = !matches!(method.method.name.as_ref(), ".ctor" | ".cctor")
            && matches!(&body_return, Some(ty) if !matches!(ty, TypeConstraint::Unknown { .. }))
            && body_return
                .as_ref()
                .map(|ty| CSharpTypeRenderer::render_name(ty) != "void")
                .unwrap_or(false);
        let body = CSharpReachability::terminated(
            Self::group_declarations(&Self::trim_trailing_return(
                &block,
                Self::has_yield_return(&block),
            )),
            returns_non_void,
        );
        let normalized = PrintedGenericTypeKeys::normalize(method.method.declaring_type.clone());
        CSharpMethodBody {
            body: CSharpBodySugar::apply(
                body,
                method,
                parameters,
                parameter_defaults
                    .map(|d| d as &dyn super::method_signature_lookup::IMethodSignatureLookup),
                type_argument_annotations,
            ),
            parameter_names: parameters.to_vec(),
            initializer,
            is_async: AsyncStateMachineFolding::is_folded(&method.diagnostics),
            field_initializers: Vec::new(),
            without_field_initializers: None,
            instance_arguments: normalized
                .generic_arguments
                .iter()
                .map(CSharpTypeRenderer::render_name_key)
                .collect(),
            instance_shared: normalized
                .generic_arguments
                .iter()
                .map(|argument| {
                    (argument.namespace.as_ref() == "System" && argument.name.as_ref() == "Object")
                        || argument.name.as_ref()
                            == khymics_passes::semantics::fully_shared_generic_abi::ANY_TYPE_NAME
                        || argument.name.as_ref()
                            == khymics_passes::semantics::fully_shared_generic_abi::STRUCT_TYPE_NAME
                })
                .collect(),
        }
    }

    /// <summary>C# 把字段初始化器编进构造器开头、基类构造调用之前（ECMA-334 §15.11.3），静态的编进 <c>.cctor</c>。
    /// 这里找出那一段：…同一字段只写一次。返回这一段的长度、字段，以及各值是不是字面量（没有副作用）。</summary>
    fn initializer_prologue(method: &StructuredMethod) -> Option<Prologue> {
        let instance = method.method.name.as_ref() == ".ctor" && !method.is_static;
        if !instance && !(method.method.name.as_ref() == ".cctor" && method.is_static) {
            return None;
        }

        let statements = block_statements_of(&method.body)?;
        let mut fields: Vec<SemanticExpression> = Vec::new();
        let mut pure: Vec<bool> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        let mut index = 0usize;
        while index < statements.len() {
            let Some((field_expr, value)) = prologue_field_assign(&statements[index]) else {
                break;
            };
            let (field_key, field_static, field_receiver) = match &field_expr.kind {
                SemanticExpressionKind::Field {
                    key,
                    is_static,
                    receiver,
                } => (key, *is_static, receiver.clone()),
                _ => break,
            };
            if !TypeKey::same_definition(&field_key.declaring_type, &method.method.declaring_type) {
                break;
            }
            let shape_ok = if instance {
                !field_static
                    && matches!(&field_receiver, Some(r) if matches!(&r.kind, SemanticExpressionKind::Parameter { index: -1, .. }))
            } else {
                field_static
            };
            if !shape_ok
                || !Self::is_initializer_value(&value)
                || !seen.insert(field_key.name.to_string())
            {
                break;
            }
            fields.push(field_expr);
            pure.push(matches!(
                &value.kind,
                SemanticExpressionKind::Constant { .. }
            ) || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"));
            index += 1;
        }

        if fields.is_empty() {
            return None;
        }

        let rest: Vec<&StructuredStatementRef> = statements[index.min(statements.len())..]
            .iter()
            .filter(|stmt| !is_void_return_statement(stmt))
            .collect();
        let ends = rest.is_empty()
            || (instance
                && rest
                    .first()
                    .map(|stmt| is_base_ctor_call(stmt, &method.method.declaring_type))
                    .unwrap_or(false));
        if ends {
            Some(Prologue {
                count: index,
                fields,
                pure,
            })
        } else {
            None
        }
    }

    /// <summary>能写进字段初始化器的值：字面量、零值、静态字段及其上的字段读、静态调用、构造、数组、这些的运算。
    /// 碰到 this、形参、局部、lambda、未解析的 intrinsic 就不行。</summary>
    fn is_initializer_value(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref() == "Default",
            SemanticExpressionKind::Field {
                is_static: true, ..
            } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_initializer_value(receiver),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                structure_return,
                ..
            } => {
                (receiver.is_none()
                    || receiver
                        .as_ref()
                        .map(|r| Self::is_initializer_value(r))
                        .unwrap_or(false))
                    && structure_return.is_none()
                    && arguments.iter().all(Self::is_initializer_value)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                arguments.iter().all(Self::is_initializer_value)
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                Self::is_initializer_value(length)
                    && extra_lengths.iter().all(Self::is_initializer_value)
                    && elements.iter().all(Self::is_initializer_value)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_initializer_value(operand),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_initializer_value(left) && Self::is_initializer_value(right)
            }
            _ => false,
        }
    }
}

type StructuredStatementRef = khymics_passes::structuring::structured_ast::StructuredStatement;

struct StructuredMethodBlock {
    statements: Vec<StructuredStatementRef>,
}

impl StructuredMethodBlock {
    fn to_statement(&self) -> StructuredStatementRef {
        StructuredStatementRef::Block {
            statements: Arc::from(self.statements.clone()),
            evidence: EvidenceSet::empty(),
        }
    }
}

fn block_statements_of(body: &StructuredStatementRef) -> Option<Vec<StructuredStatementRef>> {
    match body {
        StructuredStatementRef::Block { statements, .. } => Some(statements.to_vec()),
        _ => None,
    }
}

fn prologue_field_assign(
    statement: &StructuredStatementRef,
) -> Option<(SemanticExpression, SemanticExpression)> {
    match statement {
        StructuredStatementRef::Semantic { statement, .. } => match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                if matches!(&target.kind, SemanticExpressionKind::Field { .. }) {
                    Some(((**target).clone(), (**value).clone()))
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

fn is_void_return_statement(statement: &StructuredStatementRef) -> bool {
    match statement {
        StructuredStatementRef::Semantic { statement, .. } => {
            matches!(
                &statement.kind,
                SemanticStatementKind::Return { value: None }
            )
        }
        _ => false,
    }
}

fn is_base_ctor_call(statement: &StructuredStatementRef, declaring_type: &TypeKey) -> bool {
    let value = match statement {
        StructuredStatementRef::Semantic { statement, .. } => match &statement.kind {
            SemanticStatementKind::Expression { value } => value.as_ref(),
            _ => return false,
        },
        _ => return false,
    };
    match &value.kind {
        SemanticExpressionKind::Call {
            method: Some(m),
            receiver: Some(r),
            ..
        } => {
            m.name.as_ref() == ".ctor"
                && matches!(&r.kind, SemanticExpressionKind::Parameter { index: -1, .. })
                && !TypeKey::same_definition(&m.declaring_type, declaring_type)
        }
        _ => false,
    }
}

fn field_name_and_value(field_expr: &SemanticExpression) -> Option<(String, SemanticExpression)> {
    match &field_expr.kind {
        SemanticExpressionKind::Field { key, .. } => {
            Some((key.name.to_string(), field_expr.clone()))
        }
        _ => None,
    }
}

fn field_key_name_of(field_expr: &SemanticExpression) -> String {
    match &field_expr.kind {
        SemanticExpressionKind::Field { key, .. } => key.name.to_string(),
        _ => String::new(),
    }
}

/// `x = <rhs>;` token parts: (lhs tokens, rhs tokens without `;`).
fn simple_assignment_parts(statement: &TokenStream) -> Option<(TokenStream, TokenStream)> {
    if !is_simple_assignment_tokens(statement) {
        return None;
    }
    let eq = top_level_index(statement, &["="])?;
    let mut rhs_tokens = statement.tokens[eq + 1..].to_vec();
    if rhs_tokens.last().map(|t| t.text.as_str()) == Some(";") {
        rhs_tokens.pop();
    }
    Some((
        TokenStream {
            tokens: statement.tokens[..eq].to_vec(),
        },
        TokenStream { tokens: rhs_tokens },
    ))
}

fn is_simple_assignment_tokens(statement: &TokenStream) -> bool {
    let Some(eq) = top_level_index(statement, &["="]) else {
        return false;
    };
    // not `==`, `=>`, `<=`…: the token text is exactly "=" (top_level_index
    // matches whole token texts).
    let _ = eq;
    is_assignment_like(statement)
}

impl CSharpEmitter {
    /// <summary>构造体顶层一句 this 上的基类 / 本类构造调用、实参里没有 this：那是 <c>: base(…)</c> / <c>: this(…)</c>，从体里摘下来。
    /// 它前面的语句是字段初始化（IL 里先于基类构造）：C# 写不出「先写字段再调基类」，这些写留在体里，只改了它们与基类构造的先后；
    /// 实参用到前面算出来的局部就提不上去。</summary>
    ///
    /// Roslyn→token mapping: the C# node carries the
    /// `il2cpp.ctor-chain` annotation (data `this`/`base`) placed by the
    /// expression emitter; token streams cannot carry annotations, so the
    /// chain kind is recovered from the structured AST (the first top-level
    /// `.ctor` call on the `this` parameter — same declaring type means a
    /// `this(…)` chain, otherwise `base(…)`), and the call statement is
    /// located in the emitted tokens by its `InvokeVoid("…", this, …)`
    /// shape (arguments[1] is `this`, exactly as the C# code checks).
    fn constructor_chain(method: &StructuredMethod, body: &mut TokenStream) -> Option<TokenStream> {
        let chain = Self::constructor_chain_kind(method)?;
        let mut statements = split_block_statements(body);
        let first_index = statements
            .iter()
            .position(|s| ctor_chain_call_parts(s).is_some())?;
        let (_, mut rest_args) = ctor_chain_call_parts(&statements[first_index])?;
        // 实参里没有 this/base
        if rest_args.iter().any(|arg| {
            arg.tokens
                .iter()
                .any(|t| matches!(t.text.as_str(), "this" | "base"))
        }) {
            return None;
        }

        let pre_count = first_index;
        let mut inlined: HashSet<usize> = HashSet::new();

        // 构造器调用前为实参算出的单次使用局部临时量…将其内联进 `: base(...)` / `: this(...)` 并删去临时声明。
        for i in (0..pre_count).rev() {
            let Some(decl) = parse_local_declaration(&statements[i]) else {
                continue;
            };
            if decl.variables.len() != 1 {
                continue;
            }
            let variable = &decl.variables[0];
            let local_name = variable.name.clone();
            let init_expr = variable.init.clone();
            if init_expr.tokens.len() == 1 && is_identifier_token(&init_expr.tokens[0].text) {
                continue;
            }

            // refs of the local inside the remaining chain arguments
            let mut refs: Vec<(usize, usize)> = Vec::new(); // (arg index, token index)
            for (arg_index, arg) in rest_args.iter().enumerate() {
                for (tok_index, token) in arg.tokens.iter().enumerate() {
                    if token.text == local_name && is_simple_reference(&arg.tokens, tok_index) {
                        refs.push((arg_index, tok_index));
                    }
                }
            }
            if refs.is_empty() {
                continue;
            }
            if refs.len() != 1
                || init_expr
                    .tokens
                    .iter()
                    .any(|t| matches!(t.text.as_str(), "this" | "base"))
                || is_ref_kind_argument(&rest_args[refs[0].0], refs[0].1)
                || statements[first_index + 1..]
                    .iter()
                    .any(|stmt| stmt.tokens.iter().any(|t| t.text == local_name))
                || (0..pre_count).any(|idx| {
                    idx != i
                        && !inlined.contains(&idx)
                        && statements[idx].tokens.iter().enumerate().any(|(ti, t)| {
                            t.text == local_name && is_simple_reference(&statements[idx].tokens, ti)
                        })
                })
            {
                continue;
            }

            let (target_arg_index, target_token_index) = refs[0];

            // 若初值可能有副作用…绝不可越过前面任一有副作用的实参，或越过后面尚未内联的有副作用语句
            if may_have_side_effects_tokens(&init_expr) {
                let mut reorders = false;
                for prev_arg in rest_args[..target_arg_index].iter() {
                    if may_have_side_effects_tokens(prev_arg) {
                        reorders = true;
                        break;
                    }
                }
                if !reorders {
                    for later in (i + 1)..pre_count {
                        if !inlined.contains(&later)
                            && statement_may_have_side_effects_tokens(&statements[later])
                        {
                            reorders = true;
                            break;
                        }
                    }
                }
                if reorders {
                    continue;
                }
            }

            let replacement = if needs_explicit_initializer_type(&init_expr) && !decl.is_var {
                let mut cast = ts(&["("]);
                cast.tokens.extend(decl.type_tokens.iter().cloned());
                extend_stream(&mut cast, ts(&[")"]));
                extend_stream(&mut cast, parenthesize_if_needed(&init_expr));
                cast
            } else {
                parenthesize_if_needed(&init_expr)
            };

            // replace the single reference token in the target argument
            let arg = &mut rest_args[target_arg_index];
            let mut new_tokens = arg.tokens[..target_token_index].to_vec();
            new_tokens.extend(replacement.tokens.iter().cloned());
            new_tokens.extend_from_slice(&arg.tokens[target_token_index + 1..]);
            arg.tokens = new_tokens;

            inlined.insert(i);
        }

        let mut declared: HashSet<String> = HashSet::new();
        for (idx, stmt) in statements[..pre_count].iter().enumerate() {
            if inlined.contains(&idx) {
                continue;
            }
            if let Some(decl) = parse_local_declaration(stmt) {
                for variable in decl.variables.iter() {
                    declared.insert(variable.name.clone());
                }
            }
        }
        if rest_args.iter().any(|arg| {
            arg.tokens
                .iter()
                .enumerate()
                .any(|(ti, t)| declared.contains(&t.text) && is_simple_reference(&arg.tokens, ti))
        }) {
            return None;
        }

        let mut remaining: Vec<TokenStream> = Vec::new();
        for (idx, stmt) in statements.iter().enumerate() {
            if idx == first_index || (idx < pre_count && inlined.contains(&idx)) {
                continue;
            }
            remaining.push(stmt.clone());
        }
        *body = wrap_statements(&remaining);
        statements.clear();

        let mut out = ts(&[":"]);
        out.token(chain.to_string());
        out.token("(");
        for (i, arg) in rest_args.into_iter().enumerate() {
            if i > 0 {
                out.token(",");
            }
            extend_stream(&mut out, arg);
        }
        out.token(")");
        Some(out)
    }

    fn constructor_chain_kind(method: &StructuredMethod) -> Option<&'static str> {
        let statements = block_statements_of(&method.body)?;
        for statement in statements.iter() {
            let value = match statement {
                StructuredStatementRef::Semantic { statement, .. } => match &statement.kind {
                    SemanticStatementKind::Expression { value } => value.as_ref(),
                    _ => continue,
                },
                _ => continue,
            };
            if let SemanticExpressionKind::Call {
                method: Some(m),
                receiver: Some(r),
                ..
            } = &value.kind
            {
                if m.name.as_ref() == ".ctor"
                    && matches!(&r.kind, SemanticExpressionKind::Parameter { index: -1, .. })
                {
                    return Some(
                        if TypeKey::same_definition(
                            &m.declaring_type,
                            &method.method.declaring_type,
                        ) {
                            "this"
                        } else {
                            "base"
                        },
                    );
                }
            }
        }
        None
    }
}

/// Parse `InvokeVoid(<string>, this, <args…>)` tokens: returns
/// (chain token shape marker, rest argument streams). The C# checks
/// `Arguments.Count >= 2 && Arguments[1] is ThisExpressionSyntax` and takes
/// `Arguments.Skip(2)` — token equivalent here.
fn ctor_chain_call_parts(statement: &TokenStream) -> Option<(&'static str, Vec<TokenStream>)> {
    let invoke_at = statement
        .tokens
        .iter()
        .position(|t| matches!(t.text.as_str(), "InvokeVoid" | "CallUnknown"))?;
    let mut open_at = invoke_at + 1;
    if statement.tokens.get(open_at).map(|t| t.text.as_str()) == Some("<") {
        let mut depth = 0i32;
        while open_at < statement.tokens.len() {
            match statement.tokens[open_at].text.as_str() {
                "<" => depth += 1,
                ">" => {
                    depth -= 1;
                    if depth == 0 {
                        open_at += 1;
                        break;
                    }
                }
                _ => {}
            }
            open_at += 1;
        }
    }
    if statement.tokens.get(open_at).map(|t| t.text.as_str()) != Some("(") {
        return None;
    }
    let close_at = matching_close_pub(statement, open_at);
    if close_at >= statement.tokens.len() {
        return None;
    }
    let inner = TokenStream {
        tokens: statement.tokens[open_at + 1..close_at].to_vec(),
    };
    let parts = split_top_level(&inner, ",");
    if parts.len() < 2 {
        return None;
    }
    if !(parts[1].tokens.len() == 1 && parts[1].tokens[0].text == "this") {
        return None;
    }
    Some(("ctor", parts.into_iter().skip(2).collect()))
}

fn is_simple_reference(tokens: &[khymics_cst::Token], index: usize) -> bool {
    // C# SimpleVariableReferences: skip identifiers that are the Name of a
    // MemberAccess, a NameColon, or the Right of a QualifiedName.
    if index == 0 {
        return true;
    }
    !matches!(tokens[index - 1].text.as_str(), "." | ":")
}

fn is_ref_kind_argument(arg: &TokenStream, token_index: usize) -> bool {
    // `ArgumentSyntax.RefKindKeyword` — a ref/out/in keyword directly
    // precedes the referenced identifier in argument position.
    token_index > 0
        && matches!(
            arg.tokens[token_index - 1].text.as_str(),
            "ref" | "out" | "in"
        )
}

fn needs_explicit_initializer_type(expr: &TokenStream) -> bool {
    // AnonymousFunction or null/default literal.
    expr.tokens.iter().any(|t| t.text == "=>")
        || (expr.tokens.len() == 1 && matches!(expr.tokens[0].text.as_str(), "null" | "default"))
}

fn may_have_side_effects_tokens(expr: &TokenStream) -> bool {
    // Invocation / object creation / assignment / await / throw / ++/--.
    // Lambda bodies are excluded in C# (node predicate stops descent).
    let mut i = 0usize;
    while i < expr.tokens.len() {
        let text = expr.tokens[i].text.as_str();
        if text == "=>" {
            if expr.tokens.get(i + 1).map(|t| t.text.as_str()) == Some("{") {
                i = matching_close_pub(expr, i + 1) + 1;
                continue;
            }
        }
        match text {
            "new" | "await" | "throw" | "++" | "--" | "=" => return true,
            "(" => {
                if i > 0 {
                    let prev = expr.tokens[i - 1].text.as_str();
                    let prev_is_callable_end =
                        prev == ")" || prev == "]" || is_identifier_token(prev);
                    if prev_is_callable_end {
                        return true;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    false
}

fn statement_may_have_side_effects_tokens(statement: &TokenStream) -> bool {
    if let Some(decl) = parse_local_declaration(statement) {
        return decl
            .variables
            .iter()
            .any(|v| may_have_side_effects_tokens(&v.init));
    }
    // ExpressionStatement or anything else: C# defaults other shapes to true.
    if is_assignment_like(statement) || is_invocation_like(statement) {
        return may_have_side_effects_tokens(statement);
    }
    true
}

impl CSharpEmitter {
    /// <summary><c>return e</c> 汇合的目标类型。async 方法（方法体自己含 await，不算嵌套的 lambda）返回的是任务类型…</summary>
    fn body_return_type(
        method: &StructuredMethod,
        enum_members: Option<&dyn IEnumMemberNamer>,
    ) -> Option<TypeConstraint> {
        // 折回的 async 方法即使一次 await 都没有，return 的也是任务结果。
        if !Self::awaits_in_body(&method.body)
            && !AsyncStateMachineFolding::is_folded(&method.diagnostics)
        {
            return Some(method.return_type.clone());
        }
        Self::unwrap_task_return_type(&method.return_type, enum_members)
    }

    /// Lambda overload of `BodyReturnType` in C# (`CSharpEmitter.cs:941`),
    /// called from the typed-lambda block callback in
    /// `csharp_expression_emitter.rs` (`CSharpExpressionEmitter.cs:7578`).
    pub(crate) fn body_return_type_of_lambda(
        lambda: &SemanticExpression,
        enum_members: Option<&dyn IEnumMemberNamer>,
    ) -> Option<TypeConstraint> {
        let (graph, _parameters, _body, structured_body) = match &lambda.kind {
            SemanticExpressionKind::Lambda {
                parameters,
                body,
                graph,
                structured_body,
                ..
            } => (graph.as_ref()?, parameters, body, structured_body),
            _ => return None,
        };
        let is_async = AsyncStateMachineFolding::is_folded(&graph.diagnostics.items())
            || structured_body
                .as_deref()
                .is_some_and(Self::awaits_in_body);
        if is_async {
            Self::unwrap_task_return_type(&graph.return_type, enum_members)
        } else {
            Some(graph.return_type.clone())
        }
    }

    pub(crate) fn unwrap_task_return_type(
        return_type: &TypeConstraint,
        enum_members: Option<&dyn IEnumMemberNamer>,
    ) -> Option<TypeConstraint> {
        if AsyncStateMachineFolding::is_async_iterator_return(return_type) {
            return None;
        }
        match return_type {
            TypeConstraint::ManagedReference {
                ty: Some(task),
                evidence,
                ..
            } if task.generic_arguments.len() == 1 => {
                Self::task_result_target(&task.generic_arguments[0], evidence, enum_members)
            }
            TypeConstraint::ManagedValue { ty: task, evidence }
                if task.generic_arguments.len() == 1 =>
            {
                Self::task_result_target(&task.generic_arguments[0], evidence, enum_members)
            }
            _ => None,
        }
    }

    fn task_result_target(
        result: &TypeKey,
        evidence: &EvidenceSet,
        enum_members: Option<&dyn IEnumMemberNamer>,
    ) -> Option<TypeConstraint> {
        let int_ty =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };
        match result.full_name().as_str() {
            "System.Boolean" => return Some(int_ty(1, Signedness::Unsigned, false)),
            "System.Byte" => return Some(int_ty(8, Signedness::Unsigned, false)),
            "System.SByte" => return Some(int_ty(8, Signedness::Signed, false)),
            "System.Char" => return Some(int_ty(16, Signedness::Unsigned, true)),
            "System.UInt16" => return Some(int_ty(16, Signedness::Unsigned, false)),
            "System.Int16" => return Some(int_ty(16, Signedness::Signed, false)),
            "System.UInt32" => return Some(int_ty(32, Signedness::Unsigned, false)),
            "System.Int32" => return Some(int_ty(32, Signedness::Signed, false)),
            "System.UInt64" => return Some(int_ty(64, Signedness::Unsigned, false)),
            "System.Int64" => return Some(int_ty(64, Signedness::Signed, false)),
            "System.Single" => {
                return Some(TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                });
            }
            "System.Double" => {
                return Some(TypeConstraint::Float {
                    width: 64,
                    evidence: evidence.clone(),
                });
            }
            "System.String" | "System.Object" => {
                return Some(TypeConstraint::ManagedReference {
                    ty: Some(result.clone()),
                    evidence: evidence.clone(),
                });
            }
            _ => {}
        }

        if CSharpCoercion::is_enum_type_global(result)
            || enum_members.map(|e| e.is_enum(result)).unwrap_or(false)
        {
            let (width, signed) = enum_members
                .and_then(|e| e.underlying(result))
                .unwrap_or((32, true));
            return Some(TypeConstraint::Enum {
                ty: result.clone(),
                underlying: Box::new(int_ty(
                    width,
                    if signed {
                        Signedness::Signed
                    } else {
                        Signedness::Unsigned
                    },
                    false,
                )),
                evidence: evidence.clone(),
            });
        }

        if CSharpCoercion::is_unbound_type_parameter(result)
            || ManagedArrayType::is_array_key(result)
        {
            return Some(TypeConstraint::ManagedReference {
                ty: Some(result.clone()),
                evidence: evidence.clone(),
            });
        }

        match CSharpCoercion::is_value_type(result) {
            Some(true) => Some(TypeConstraint::ManagedValue {
                ty: result.clone(),
                evidence: evidence.clone(),
            }),
            Some(false) => Some(TypeConstraint::ManagedReference {
                ty: Some(result.clone()),
                evidence: evidence.clone(),
            }),
            None => None,
        }
    }

    /// <summary>方法体自己有没有 await：lambda / 局部函数体里的 await 只让那个 lambda 变 async。</summary>
    pub(crate) fn awaits_in_body(statement: &StructuredStatementRef) -> bool {
        use khymics_passes::structuring::structured_ast::StructuredStatement as S;
        match statement {
            S::Semantic { statement, .. } => SemanticExpressionWalk::roots(statement)
                .iter()
                .any(|root| Self::awaits_outside_lambdas(root)),
            S::Block { statements, .. } => statements.iter().any(Self::awaits_in_body),
            S::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::awaits_outside_lambdas(condition)
                    || Self::awaits_in_body(then)
                    || otherwise
                        .as_ref()
                        .map(|o| Self::awaits_in_body(o))
                        .unwrap_or(false)
            }
            S::While {
                condition, body, ..
            } => Self::awaits_outside_lambdas(condition) || Self::awaits_in_body(body),
            S::DoWhile {
                body, condition, ..
            } => Self::awaits_in_body(body) || Self::awaits_outside_lambdas(condition),
            S::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                SemanticExpressionWalk::roots(initializer)
                    .iter()
                    .any(|r| Self::awaits_outside_lambdas(r))
                    || Self::awaits_outside_lambdas(condition)
                    || SemanticExpressionWalk::roots(iterator)
                        .iter()
                        .any(|r| Self::awaits_outside_lambdas(r))
                    || Self::awaits_in_body(body)
            }
            S::ForEach {
                collection, body, ..
            } => Self::awaits_outside_lambdas(collection) || Self::awaits_in_body(body),
            S::Using {
                initializer, body, ..
            } => Self::awaits_outside_lambdas(initializer) || Self::awaits_in_body(body),
            S::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::awaits_outside_lambdas(selector)
                    || cases.iter().any(|entry| match entry {
                        S::SwitchCase { body, .. } => Self::awaits_in_body(body),
                        _ => Self::awaits_in_body(entry),
                    })
                    || Self::awaits_in_body(default)
            }
            S::Try {
                body,
                catches,
                finally,
                is_finally,
                handler,
                ..
            } => {
                Self::awaits_in_body(body)
                    || catches.iter().any(|c| Self::awaits_in_body(&c.body))
                    || finally
                        .as_ref()
                        .map(|fin| Self::awaits_in_body(fin))
                        .unwrap_or(false)
                    || (*is_finally && Self::awaits_in_body(handler))
            }
            _ => false,
        }
    }

    fn awaits_outside_lambdas(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Lambda { .. } => false,
            SemanticExpressionKind::Await { .. } => true,
            _ => SemanticExpressionWalk::children(expression)
                .iter()
                .any(|child| Self::awaits_outside_lambdas(child)),
        }
    }

    pub fn emit(&self, method: &StructuredMethod) -> CSharpEmission {
        // C# global swap around EmitCore (previous value restored in finally).
        let pushed = self.enums.is_some();
        if pushed {
            CSharpCoercion::push_is_enum_type(self.enums.clone());
        }
        let result = self.emit_core(method);
        if pushed {
            CSharpCoercion::pop_is_enum_type();
        }
        let _ = &result;
        result
    }

    fn emit_core(&self, method: &StructuredMethod) -> CSharpEmission {
        // C# `HirLegalizer.Legalize(method, ctx.Enums, ctx.ParameterNames,
        // ctx.TargetAbi, ctx.InstanceFields, ctx.Signatures, ...)`.
        let signatures_ref: Option<&dyn super::method_signature_lookup::IMethodSignatureLookup> =
            self.parameter_defaults
                .as_ref()
                .map(|d| d.as_ref() as &dyn super::method_signature_lookup::IMethodSignatureLookup);
        let method = HirLegalizer::legalize_with_context(
            method,
            self.enums_ref(),
            self.parameter_names_ref(),
            self.target_abi.as_ref(),
            None,
            signatures_ref,
            None,
            None,
        );
        // 在真实元数据上下文中，非泛型或多泛型形参方法体里残留的全共享占位类型绝不可硬写成未定义的 "T"（CS0246，如 CollectionUtils.CreateAndPopulateList）；
        // 当 totalGenericArity == 0 时，任何从开放泛型成员泄漏的裸类型形参（如 `T[]`）亦安全降级为 `object`。
        let total_generic_arity = Self::declaring_type_arity(&method)
            + Self::effective_method_generic_arity(&method.method);
        let _shared_scope = if self.parameter_defaults.is_some() && total_generic_arity != 1 {
            Some(CSharpTypeRenderer::enter_shared_type_parameter_scope(
                Some("object"),
                total_generic_arity == 0,
            ))
        } else {
            None
        };
        let local_types =
            DeclaredMemberCollector::local_types(&method.body, method.locals.as_ref());
        let accessor_parameters = Self::property_accessor_parameters(&method);
        let names = Arc::new(CSharpSymbolNames::new(
            &accessor_parameters,
            !method.is_static,
            &method.body,
            CSharpLocalNaming::suggest(&method.body, &local_types, self.parameter_names_ref()),
        ));
        let statement_emitter = CSharpStatementEmitter::new(
            names.clone(),
            Self::body_return_type(&method, None),
            Some(local_types.clone()),
            Some(method.method.declaring_type.clone()),
            Some(method.method.name.to_string()),
            self.enums.clone(),
            self.parameter_defaults.clone(),
        );
        let emitted = statement_emitter.emit_block(&method.body);
        let type_argument_annotations = statement_emitter.take_type_argument_annotations();
        let body = CSharpReachability::terminated(
            Self::group_declarations(&Self::trim_trailing_return(
                &emitted,
                Self::has_yield_return(&emitted),
            )),
            false,
        );
        // this. 由下面整份类型的 Shorten 一并处理（形参、泛型形参都在那棵树上）。
        let parameter_names: Vec<String> = method
            .parameters
            .iter()
            .map(|p| names.parameter(p))
            .collect();
        let concrete = CSharpBodySugar::concrete_parameter_types(&method, &parameter_names);
        let body = CSharpTypeArgumentElision::elide(
            body,
            &parameter_names,
            concrete.as_deref().unwrap_or(&[]),
            self.parameter_defaults
                .as_deref()
                .map(|d| d as &dyn super::method_signature_lookup::IMethodSignatureLookup),
            &type_argument_annotations,
        );
        let body = CSharpLiteralSuffix::plain_under_numeric_casts(body);
        let compiler_embedded_attribute = Self::is_compiler_embedded_attribute(&method);
        let member = Self::create_member(&method, &body, &names, compiler_embedded_attribute);

        let mut type_tokens = TokenStream::new();
        if compiler_embedded_attribute {
            extend_stream(&mut type_tokens, ts(&["internal", "sealed", "class"]));
        } else {
            extend_stream(&mut type_tokens, ts(&["public", "partial", "class"]));
        }
        type_tokens.token(Self::declaring_type_name(&method));
        let type_arity = Self::declaring_type_arity(&method);
        if type_arity > 0 {
            extend_stream(&mut type_tokens, Self::type_parameters(type_arity, "T"));
        }
        if compiler_embedded_attribute {
            extend_stream(&mut type_tokens, ts(&[":", "global::System.Attribute"]));
        }
        extend_stream(&mut type_tokens, ts(&["{"]));
        for stub in self.declared_members(&method).iter() {
            extend_stream(&mut type_tokens, stub.clone());
        }
        extend_stream(&mut type_tokens, member);
        extend_stream(&mut type_tokens, ts(&["}"]));

        // C# `EmitCore` (`CSharpEmitter.cs:1122-1138`): `externals` is
        // hardcoded empty and `DeclaredNames(method, [])` — external-type
        // stubs are never emitted in the single-method preview, so the
        // root member is always a file-scoped namespace.
        let externals: Vec<TokenStream> = Vec::new();
        let declared = Self::declared_names(&method, &[]);
        let type_tokens = CSharpNameShortener::shorten(
            type_tokens,
            &method.method.declaring_type.namespace,
            &declared.0,
            &declared.1,
            &Self::declaring_type_name(&method),
        );
        let root_member = if !method.method.declaring_type.namespace.trim().is_empty() {
            let mut out = TokenStream::new();
            // file-scoped namespace (`externals.Length == 0` in C#)
            out.token("namespace");
            out.token(CSharpNames::type_name(
                &method.method.declaring_type.namespace,
            ));
            out.token(";");
            extend_stream(&mut out, type_tokens);
            out
        } else {
            type_tokens.clone()
        };

        // 从普通入口不可达的块几乎都是 LSDA 落地点…（C# 注释见原文件；`dropped` 在 C# 里恒为 0。）
        let dropped = 0usize;
        let header = if dropped == 0 {
            format!(
                "// 反编译方法：{}；控制流：{}",
                method.method,
                fallback_name(method.fallback)
            )
        } else {
            format!(
                "// 反编译方法：{}；控制流：{}\n// ⚠ 不完整：{} 个基本块从普通入口不可达，未纳入输出（通常是异常落地点，需要 LSDA 事实补边）。",
                method.method,
                fallback_name(method.fallback),
                dropped
            )
        };

        let mut unit = ts(&["using", "System", ";"]);
        extend_stream(&mut unit, root_member);
        for external in externals.iter() {
            extend_stream(&mut unit, external.clone());
        }
        if let Some(usings) = &self.usings {
            let own = method.method.declaring_type.namespace.to_string();
            unit = usings.apply(unit, &own);
        }
        // NormalizeWhitespace(eol: "\n") equivalent, then the spacing passes.
        let collapsed = CSharpInitializerSpacing::collapse(unit);
        let normalized = render_unit_text(&collapsed);
        let source =
            CSharpRawByteArrays::expand(&format!("{}\n", CSharpRankSpacing::tighten(&normalized)));
        let source = format!("{header}\n{source}");
        let syntax_issues = CSharpSyntaxAudit::analyze(&source);

        let evidence = EvidenceWalker::collect(&method.body);
        let facts = facts_json(&method, &evidence);
        let diagnostics = diagnostics_json(&method, &syntax_issues);
        CSharpEmission {
            source,
            intrinsic_support: IntrinsicSupportSource::SOURCE.to_string(),
            facts_json: format!("{facts}\n"),
            diagnostics_json: format!("{diagnostics}\n"),
        }
    }

    fn create_member(
        method: &StructuredMethod,
        body: &TokenStream,
        names: &Arc<CSharpSymbolNames>,
        compiler_embedded_attribute: bool,
    ) -> TokenStream {
        let name = method.method.name.clone();
        if name.as_ref() == ".cctor" {
            let mut out = ts(&["static"]);
            out.token(Self::declaring_type_name(method));
            extend_stream(&mut out, ts(&["(", ")"]));
            extend_stream(&mut out, body.clone());
            return out;
        }

        let mut modifiers: Vec<&str> = vec![if compiler_embedded_attribute {
            "internal"
        } else {
            "public"
        }];
        if method.is_static {
            modifiers.push("static");
        }

        let parameters = parameter_list_tokens(method, names);
        if name.as_ref() == ".ctor" {
            let mut out = TokenStream::new();
            for m in modifiers.iter() {
                out.token(m.to_string());
            }
            out.token(Self::declaring_type_name(method));
            extend_stream(&mut out, parameters);
            extend_stream(&mut out, body.clone());
            return out;
        }

        // 反编译的这个方法自己就是运算符时，按运算符发。写成 `public static Vector3 op_Addition`
        // 既不像源码，也接不住别处已经写成 `a + b` 的调用点。
        let param_types: Vec<TypeConstraint> =
            method.parameters.iter().map(|p| p.ty.clone()).collect();
        if let Some(sugar) = CSharpOperators::classify(
            &method.method,
            method.parameters.len() as i32,
            !method.is_static,
            &param_types,
            &method.return_type,
        ) {
            return Self::own_operator(method, &sugar, body, &parameters, &modifiers);
        }

        if let Some(property) =
            CSharpNames::property_of(Some(&method.method.name), method.parameters.len() as i32)
        {
            return Self::own_property(method, &property, body, &modifiers);
        }

        let arity = CSharpNames::open_generic_arity_method(&method.method);
        let type_has_generics = Self::declaring_type_arity(method) > 0;
        let method_type_param_prefix = if type_has_generics { "TM" } else { "T" };
        let identifier = CSharpNames::method_identifier(Some(&method.method.name), "UnknownMethod");
        let mut out = TokenStream::new();
        for m in modifiers.iter() {
            out.token(m.to_string());
        }
        // C# adds the async modifier to the same modifier list when folded.
        if AsyncStateMachineFolding::is_folded(&method.diagnostics) {
            out.token("async");
        }
        if arity == 1 && Self::is_object_like(&method.return_type) {
            out.token(method_type_param_prefix.to_string());
        } else {
            extend_stream(
                &mut out,
                CSharpTypeRenderer::render_return(&method.return_type),
            );
        }
        out.token(identifier);
        if arity > 0 {
            extend_stream(
                &mut out,
                Self::method_type_parameters(arity, method_type_param_prefix),
            );
        }
        extend_stream(&mut out, parameters);
        extend_stream(&mut out, body.clone());
        out
    }

    /// <summary>把正在反编译的运算符发成 <c>public static R operator +(...)</c>。转换运算符统一发成
    /// <c>explicit</c>：调用点写的是显式转换，隐式声明能接住显式写法，反之不成立。</summary>
    fn own_operator(
        method: &StructuredMethod,
        sugar: &super::csharp_operators::CSharpOperator,
        body: &TokenStream,
        parameters: &TokenStream,
        modifiers: &[&str],
    ) -> TokenStream {
        let mut out = TokenStream::new();
        let has_static = modifiers.iter().any(|m| *m == "static");
        for m in modifiers.iter() {
            out.token(m.to_string());
        }
        if !has_static {
            out.token("static");
        }
        if matches!(sugar.kind, CSharpOperatorKind::Conversion) {
            out.token("explicit");
            extend_stream(&mut out, CSharpTypeRenderer::render(&method.return_type));
        } else {
            extend_stream(&mut out, CSharpTypeRenderer::render(&method.return_type));
            out.token("operator");
            out.token(sugar.token.clone());
        }
        extend_stream(&mut out, parameters.clone());
        extend_stream(&mut out, body.clone());
        out
    }

    /// <summary>正在反编译的方法自己就是属性访问器时，按属性发。<c>get_IsReceivingInput()</c>
    /// 不是源码写法，C# 里这个名字已经被属性 <c>IsReceivingInput</c> 占了。</summary>
    fn own_property(
        method: &StructuredMethod,
        property_name: &str,
        body: &TokenStream,
        modifiers: &[&str],
    ) -> TokenStream {
        let is_getter = method.method.name.starts_with("get_");
        let property_type = if is_getter {
            method.return_type.clone()
        } else if !method.parameters.is_empty() {
            method.parameters[0].ty.clone()
        } else {
            method.return_type.clone()
        };
        let mut out = TokenStream::new();
        for m in modifiers.iter() {
            out.token(m.to_string());
        }
        if is_getter {
            extend_stream(&mut out, CSharpTypeRenderer::render_return(&property_type));
        } else {
            extend_stream(&mut out, CSharpTypeRenderer::render(&property_type));
        }
        out.token(property_name.to_string());
        extend_stream(&mut out, ts(&["{"]));
        out.token(if is_getter { "get" } else { "set" });
        extend_stream(&mut out, body.clone());
        extend_stream(&mut out, ts(&["}"]));
        out
    }

    /// <summary>属性赋值器的隐式形参在 C# 里必须叫 <c>value</c>。</summary>
    fn property_accessor_parameters(method: &StructuredMethod) -> Vec<SemanticExpression> {
        let is_setter = method.method.name.starts_with("set_")
            && CSharpNames::property_of(Some(&method.method.name), method.parameters.len() as i32)
                .is_some();
        if !is_setter {
            return method.parameters.to_vec();
        }
        method
            .parameters
            .iter()
            .map(|parameter| {
                let mut renamed = parameter.clone();
                if let SemanticExpressionKind::Parameter { index, .. } = &parameter.kind {
                    renamed.kind = SemanticExpressionKind::Parameter {
                        index: *index,
                        name: Arc::from("value"),
                    };
                }
                renamed
            })
            .collect()
    }

    fn declaring_type_name(method: &StructuredMethod) -> String {
        let name =
            CSharpNames::strip_shared_generic_suffix(Some(&method.method.declaring_type.name))
                .unwrap_or_else(|| method.method.declaring_type.name.to_string());
        let name = match name.find('`') {
            Some(tick) => &name[..tick],
            None => &name[..],
        };
        CSharpNames::identifier(Some(name), "UnknownType")
    }

    fn declaring_type_arity(method: &StructuredMethod) -> i32 {
        CSharpNames::open_generic_arity_type(&method.method.declaring_type)
    }

    fn effective_method_generic_arity(method: &MethodKey) -> i32 {
        std::cmp::max(
            std::cmp::max(method.generic_arity, method.generic_arguments.len() as i32),
            CSharpTypeRenderer::parse_printed_method_arguments(
                &method.name,
                &method.declaring_type.assembly,
            )
            .len() as i32,
        )
    }

    fn is_compiler_embedded_attribute(method: &StructuredMethod) -> bool {
        method.method.declaring_type.namespace.as_ref() == "Microsoft.CodeAnalysis"
            && method.method.declaring_type.name.as_ref() == "EmbeddedAttribute"
            && Self::declaring_type_arity(method) == 0
    }

    /// <summary>类型的类型形参按位置起名：第 0 个 T、第 k 个 Tk（与语义层给共享实参的占位同名，体里写的就是它们）。</summary>
    fn type_parameters(count: i32, prefix: &str) -> TokenStream {
        let mut out = ts(&["<"]);
        for index in 0..count {
            if index > 0 {
                out.token(",");
            }
            out.token(if index == 0 && prefix == "T" {
                "T".to_string()
            } else {
                format!("{prefix}{index}")
            });
        }
        out.token(">");
        out
    }

    fn method_type_parameters(count: i32, prefix: &str) -> TokenStream {
        Self::type_parameters_prefixed(count, prefix)
    }

    fn type_parameters_prefixed(count: i32, prefix: &str) -> TokenStream {
        let mut out = ts(&["<"]);
        for index in 0..count {
            if index > 0 {
                out.token(",");
            }
            out.token(if index == 0 {
                prefix.to_string()
            } else {
                format!("{prefix}{index}")
            });
        }
        out.token(">");
        out
    }

    fn is_object_like(ty: &TypeConstraint) -> bool {
        CSharpTypeRenderer::render_name(ty) == "object"
    }
}

/// <summary>形参若是 byref，写成 <c>out T</c> / <c>ref T</c>。C# 视图里这个槽是值，
/// 签名上的方向来自 metadata 的 PARAM_OUT / PARAM_IN，不能丢。</summary>
fn declare_parameter(
    parameter: &SemanticExpression,
    names: &Arc<CSharpSymbolNames>,
) -> TokenStream {
    let mut out = TokenStream::new();
    if let TypeConstraint::ManagedByRef {
        ty,
        evidence,
        direction,
        ..
    } = &parameter.ty
    {
        let inner = match ty {
            Some(key) => TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            },
            None => TypeConstraint::Unknown {
                evidence: evidence.clone(),
            },
        };
        out.token(by_ref_keyword(*direction));
        extend_stream(&mut out, CSharpTypeRenderer::render_storage(&inner));
        out.token(names.parameter(parameter));
        return out;
    }
    extend_stream(&mut out, CSharpTypeRenderer::render_storage(&parameter.ty));
    out.token(names.parameter(parameter));
    out
}

fn by_ref_keyword(direction: khymics_core::ir::ByRefDirection) -> &'static str {
    use khymics_core::ir::ByRefDirection;
    match direction {
        ByRefDirection::Out => "out",
        ByRefDirection::In => "in",
        ByRefDirection::Ref => "ref",
    }
}

fn parameter_list_tokens(method: &StructuredMethod, names: &Arc<CSharpSymbolNames>) -> TokenStream {
    let mut out = ts(&["("]);
    for (index, parameter) in method.parameters.iter().enumerate() {
        if index > 0 {
            out.token(",");
        }
        extend_stream(&mut out, declare_parameter(parameter, names));
    }
    out.token(")");
    out
}

fn fallback_name(
    fallback: khymics_passes::structuring::structured_ast::StructuringFallback,
) -> &'static str {
    use khymics_passes::structuring::structured_ast::StructuringFallback as F;
    match fallback {
        F::Structured => "Structured",
        F::Goto => "Goto",
        F::DominatorTree => "DominatorTree",
    }
}

/// Token-stream → source text approximation of Roslyn `NormalizeWhitespace`
/// (eol "\n"), in the shape of the C# reference output (`libs/out`): Allman
/// braces for type/member/statement/switch/enum bodies, four-space indent,
/// one statement/member per line, a blank line after a `}`-terminated
/// member (and after a block statement inside a method body), no blank
/// between consecutive `;`-terminated fields/declarations. The C# pipeline
/// (Collapse/Tighten/Expand) runs on this text exactly as in C#; Tighten
/// only deletes single spaces in rank specifiers / before `)`, so the
/// newlines produced here survive it.
///
/// Invariant: only whitespace is inserted between tokens — token texts
/// (string/char literals included, verbatim prefixes and all) are emitted
/// untouched and in order, so the token sequence is unchanged and the
/// rendered text re-parses clean.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum UnitRenderBraceKind {
    /// Method/if/for/try/… block.
    Block,
    /// Class/struct/interface/record/namespace body.
    TypeBody,
    /// Property accessor list holding accessor bodies.
    AccessorList,
    EnumBody,
    SwitchStmt,
    SwitchExpr,
    /// Object/array/anonymous initializer, kept on one line.
    Initializer,
    /// Initializer too wide to stay on one line: elements one per line.
    ExpandedInitializer,
    /// `{ get; set; }` — accessor list with no bodies, kept on one line.
    InlineAccessors,
}

impl UnitRenderBraceKind {
    fn is_inline(self) -> bool {
        matches!(
            self,
            UnitRenderBraceKind::Initializer | UnitRenderBraceKind::InlineAccessors
        )
    }
}

#[derive(Clone, Copy)]
struct UnitRenderFrame {
    kind: UnitRenderBraceKind,
    paren_at_open: i32,
    bracket_at_open: i32,
    is_do_body: bool,
    /// SwitchStmt only: a `case …:` label has been seen, so statements of
    // the section sit one indent level past the label.
    in_case_section: bool,
    /// TypeBody only: the body belongs to an `interface` (its `;`-terminated
    /// members are method declarations, not fields).
    is_interface: bool,
}

fn unit_render_word_start(text: &str) -> bool {
    text.chars()
        .next()
        .map(|c| c.is_alphanumeric() || c == '_' || c == '@' || c == '$')
        .unwrap_or(false)
}

fn unit_render_word_end(text: &str) -> bool {
    text.chars()
        .last()
        .map(|c| c.is_alphanumeric() || c == '_' || c == '"' || c == '\'')
        .unwrap_or(false)
}

fn unit_render_operand_end(text: &str) -> bool {
    unit_render_word_end(text) || matches!(text, ")" | "]" | ">" | "++" | "--" | "?")
}

/// Keywords after which `+`/`-` starts a prefix unary expression, not a
/// binary operator (`return -1`, `case -1:`, `= -1` is covered by `=`).
fn unit_render_prefix_keyword(text: &str) -> bool {
    matches!(
        text,
        "return"
            | "throw"
            | "case"
            | "new"
            | "await"
            | "yield"
            | "in"
            | "is"
            | "as"
            | "else"
            | "do"
            | "goto"
            | "when"
            | "where"
            | "not"
            | "and"
            | "or"
            | "typeof"
            | "sizeof"
            | "default"
            | "checked"
            | "unchecked"
            | "stackalloc"
            | "ref"
            | "out"
            | "params"
            | "if"
            | "while"
            | "for"
            | "foreach"
            | "switch"
            | "lock"
            | "using"
            | "fixed"
            | "catch"
            | "finally"
            | "try"
            | "operator"
            | "implicit"
            | "explicit"
            | "delegate"
            | "event"
            | "add"
            | "remove"
            | "set"
            | "get"
            | "init"
            | "static"
            | "readonly"
            | "const"
            | "volatile"
            | "virtual"
            | "override"
            | "abstract"
            | "sealed"
            | "extern"
            | "unsafe"
            | "async"
            | "partial"
            | "class"
            | "struct"
            | "interface"
            | "enum"
            | "record"
            | "namespace"
            | "select"
            | "from"
            | "let"
            | "orderby"
            | "group"
            | "by"
            | "into"
            | "on"
            | "equals"
            | "join"
            | "ascending"
            | "descending"
            | "nameof"
    )
}

fn unit_render_is_ident_end(text: &str) -> bool {
    let text = text.strip_prefix('@').unwrap_or(text);
    !text.is_empty()
        && text
            .chars()
            .next()
            .is_some_and(|c| c == '_' || c.is_alphabetic())
}

fn unit_render_match_map(texts: &[&str], open: &str, close: &str) -> Vec<Option<usize>> {
    let mut map: Vec<Option<usize>> = vec![None; texts.len()];
    let mut stack: Vec<usize> = Vec::new();
    for (index, text) in texts.iter().enumerate() {
        if *text == open {
            stack.push(index);
        } else if *text == close {
            if let Some(open_index) = stack.pop() {
                map[open_index] = Some(index);
                map[index] = Some(open_index);
            }
        }
    }
    map
}

/// Start index of the declaration header preceding the `{` at `open`:
/// everything back to the previous `;` / `{` / `}` boundary (bounded).
fn unit_render_header_start(texts: &[&str], open: usize) -> usize {
    let mut start = open;
    while start > 0 {
        if matches!(texts[start - 1], ";" | "{" | "}") {
            break;
        }
        start -= 1;
        if open - start >= 160 {
            break;
        }
    }
    start
}

/// Whether the `{` at `open` starts an initializer expression (same shape
/// test as `CSharpInitializerSpacing::is_initializer_open`, plus the
/// `new (…)` / `new Type { … }` chain walk).
fn unit_render_is_initializer_open(
    texts: &[&str],
    open: usize,
    parent: Option<UnitRenderBraceKind>,
    paren_match: &[Option<usize>],
    bracket_match: &[Option<usize>],
    angle_match: &[Option<usize>],
) -> bool {
    if open == 0 {
        return false;
    }
    let prev = texts[open - 1];
    match prev {
        "=" | "(" | "[" | "," | "return" | "new" | "?" | ":" => return true,
        "{" => {
            return matches!(
                parent,
                Some(UnitRenderBraceKind::Initializer)
                    | Some(UnitRenderBraceKind::ExpandedInitializer)
            );
        }
        ")" => {
            // `new() { … }` (target-typed creation).
            return match paren_match[open - 1] {
                Some(opener) => opener > 0 && texts[opener - 1] == "new",
                None => false,
            };
        }
        _ => {}
    }
    if unit_render_is_ident_end(prev) || prev == "]" || prev == ">" {
        // Walk the type chain back (`new Dictionary<string, object> { … }`,
        // `new int[] { … }`); an initializer iff the chain starts at `new`.
        // A type body (`class Foo { … }`) walks into `class`, not `new`.
        let mut index = open - 1;
        for _ in 0..96 {
            if texts[index] == "new" {
                return true;
            }
            let text = texts[index];
            if text == "]" {
                match bracket_match[index] {
                    Some(opener) if opener > 0 => index = opener - 1,
                    _ => return false,
                }
            } else if text == ">" {
                match angle_match[index] {
                    Some(opener) if opener > 0 => index = opener - 1,
                    _ => return false,
                }
            } else if unit_render_is_ident_end(text) || matches!(text, "." | "::" | "?" | "*") {
                if index == 0 {
                    return false;
                }
                index -= 1;
            } else {
                return false;
            }
        }
    }
    false
}

/// Whether `[open, close]` holds `needle` at brace/paren/bracket depth 0.
fn unit_render_range_has_top_level(
    texts: &[&str],
    open: usize,
    close: usize,
    needle: &str,
) -> bool {
    let (mut brace, mut paren, mut bracket) = (0i32, 0i32, 0i32);
    for index in open + 1..close {
        let text = texts[index];
        if text == needle && brace == 0 && paren == 0 && bracket == 0 {
            return true;
        }
        match text {
            "{" => brace += 1,
            "}" => brace -= 1,
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            _ => {}
        }
    }
    false
}

/// Index of the `new` token that starts the creation expression whose
/// initializer brace is at `open`, if any.
fn unit_render_creation_new(
    texts: &[&str],
    open: usize,
    paren_match: &[Option<usize>],
    bracket_match: &[Option<usize>],
    angle_match: &[Option<usize>],
) -> Option<usize> {
    if open == 0 {
        return None;
    }
    let prev = texts[open - 1];
    if prev == ")" {
        // `new() { … }` (target-typed creation).
        let opener = paren_match[open - 1]?;
        return (opener > 0 && texts[opener - 1] == "new").then_some(opener - 1);
    }
    if !(unit_render_is_ident_end(prev) || prev == "]" || prev == ">") {
        return None;
    }
    let mut index = open - 1;
    for _ in 0..96 {
        if texts[index] == "new" {
            return Some(index);
        }
        let text = texts[index];
        if text == "]" {
            let opener = bracket_match[index]?;
            if opener == 0 {
                return None;
            }
            index = opener - 1;
        } else if text == ">" {
            let opener = angle_match[index]?;
            if opener == 0 {
                return None;
            }
            index = opener - 1;
        } else if unit_render_is_ident_end(text) || matches!(text, "." | "::" | "?" | "*") {
            if index == 0 {
                return None;
            }
            index -= 1;
        } else {
            return None;
        }
    }
    None
}

/// Whether the creation expression starting at `new_index` is directly an
/// argument of a call / object creation (Roslyn keeps such initializers
/// inline).
fn unit_render_is_argument_creation(texts: &[&str], new_index: usize) -> bool {
    if new_index == 0 {
        return false;
    }
    let before = texts[new_index - 1];
    let opener = if before == "(" {
        new_index - 1
    } else if before == "," {
        let mut depth = 0i32;
        let mut index = new_index - 1;
        loop {
            if index == 0 {
                return false;
            }
            index -= 1;
            match texts[index] {
                ")" | "]" | "}" => depth += 1,
                "(" | "[" | "{" => {
                    if depth == 0 {
                        if texts[index] == "(" {
                            break index;
                        }
                        return false;
                    }
                    depth -= 1;
                }
                _ => {}
            }
        }
    } else {
        return false;
    };
    if opener == 0 {
        return false;
    }
    let callee = texts[opener - 1];
    unit_render_is_ident_end(callee) || matches!(callee, ")" | ">" | "]" | "this" | "base" | "new")
}

/// Single-line width of `texts[start..=end]` under the same spacing rules the
/// renderer applies.
fn unit_render_single_line_width(
    texts: &[&str],
    start: usize,
    end: usize,
    angle_match: &[Option<usize>],
    bracket_match: &[Option<usize>],
) -> usize {
    let empty: HashSet<usize> = HashSet::new();
    let mut width = 0usize;
    let mut prev_binary = false;
    for index in start..=end {
        if index > start
            && unit_render_needs_space(
                texts,
                index,
                prev_binary,
                &empty,
                &empty,
                &empty,
                angle_match,
                bracket_match,
            )
        {
            width += 1;
        }
        width += texts[index].chars().count();
        prev_binary = unit_render_is_binary_at(texts, index, angle_match);
    }
    width
}

/// `CSharpInitializerSpacing.VisitInitializerExpression`: a complex element
/// initializer `{ k, v }` collapses to one line when it has at most 32 items
/// and every item fits on one line.
fn unit_render_complex_element_collapsible(texts: &[&str], open: usize, close: usize) -> bool {
    let mut items = 1usize;
    let mut item_len = 0usize;
    let (mut brace, mut paren, mut bracket) = (0i32, 0i32, 0i32);
    for index in open + 1..close {
        let text = texts[index];
        if text.contains('\n') {
            return false;
        }
        if text == "," && brace == 0 && paren == 0 && bracket == 0 {
            if item_len > 2048 {
                return false;
            }
            items += 1;
            item_len = 0;
            continue;
        }
        item_len += text.chars().count();
        match text {
            "{" => brace += 1,
            "}" => brace -= 1,
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            _ => {}
        }
    }
    item_len <= 2048 && items <= 32
}

/// Roslyn `NormalizeWhitespace` expands initializer expressions (one element
/// per line) except inside an argument list; `CSharpInitializerSpacing`
/// collapses complex element initializers and creation elements that fit in
/// 120 characters on one line.
fn unit_render_initializer_should_expand(
    texts: &[&str],
    open: usize,
    close: usize,
    parent: Option<UnitRenderBraceKind>,
    paren_match: &[Option<usize>],
    bracket_match: &[Option<usize>],
    angle_match: &[Option<usize>],
) -> bool {
    let in_initializer = matches!(
        parent,
        Some(UnitRenderBraceKind::Initializer) | Some(UnitRenderBraceKind::ExpandedInitializer)
    );
    if parent == Some(UnitRenderBraceKind::Initializer) {
        return false;
    }
    if in_initializer && matches!(texts[open - 1], "{" | ",") {
        return !unit_render_complex_element_collapsible(texts, open, close);
    }
    let Some(new_index) =
        unit_render_creation_new(texts, open, paren_match, bracket_match, angle_match)
    else {
        return unit_render_initializer_should_expand_legacy(texts, open, close);
    };
    if unit_render_is_argument_creation(texts, new_index) {
        return false;
    }
    if in_initializer && new_index > 0 && matches!(texts[new_index - 1], "{" | ",") {
        let width =
            unit_render_single_line_width(texts, new_index, close, angle_match, bracket_match);
        let has_lambda = texts[new_index..=close].iter().any(|text| *text == "=>");
        return width > 120 || has_lambda;
    }
    true
}

/// Legacy width heuristic for initializer braces that are not part of a
/// `new` creation expression.
fn unit_render_initializer_should_expand_legacy(texts: &[&str], open: usize, close: usize) -> bool {
    let mut width = 0usize;
    let mut prev_word = false;
    let mut multiline = false;
    let (mut brace, mut paren, mut bracket) = (0i32, 0i32, 0i32);
    let mut elements = 1usize;
    for index in open..=close {
        let text = texts[index];
        if text.contains('\n') {
            multiline = true;
        }
        if index > open && text == "," && brace == 1 && paren == 0 && bracket == 0 {
            elements += 1;
        }
        match text {
            "{" => brace += 1,
            "}" => brace -= 1,
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            _ => {}
        }
        let word_start = unit_render_word_start(text);
        if prev_word && word_start {
            width += 1;
        }
        width += text.chars().count();
        prev_word = unit_render_word_end(text);
    }
    width > 120 && (elements > 8 || multiline)
}

/// Whether the `<` at `open` is a generic-open matched by `angle_match`
/// (a type-argument list) rather than a comparison. The angle stack alone
/// mispairs comparisons (`a < b && c > d` pairs the `<` with the `>`), so
/// the matched content must also look like a type list: no literals, no
/// top-level binary/assignment/statement tokens. A comparison whose whole
/// span is bare identifiers (`a < b > c`) is still misread as generic and
/// stays glued — parseable either way, only the spacing differs.
fn unit_render_is_generic_open(texts: &[&str], open: usize, angle_match: &[Option<usize>]) -> bool {
    let Some(close) = angle_match.get(open).copied().flatten() else {
        return false;
    };
    if close <= open + 1 {
        return false;
    }
    let (mut angle, mut paren, mut bracket, mut brace) = (0i32, 0i32, 0i32, 0i32);
    for index in open + 1..close {
        let text = texts[index];
        if angle == 0 && paren == 0 && bracket == 0 && brace == 0 {
            let first = text.chars().next().unwrap_or(' ');
            if first == '"' || first == '\'' || first.is_ascii_digit() {
                return false;
            }
            if matches!(
                text,
                "&&" | "||"
                    | "=="
                    | "!="
                    | "<="
                    | ">="
                    | "="
                    | "+="
                    | "-="
                    | "*="
                    | "/="
                    | "%="
                    | "&="
                    | "|="
                    | "^="
                    | "??"
                    | "??="
                    | "=>"
                    | ";"
                    | "{"
                    | "}"
                    | "+"
                    | "-"
                    | "/"
                    | "%"
                    | "&"
                    | "|"
                    | "^"
                    | "return"
                    | "throw"
                    | "await"
                    | "yield"
                    | "new"
                    | "typeof"
                    | "sizeof"
            ) {
                return false;
            }
        }
        match text {
            "<" => angle += 1,
            ">" => angle -= 1,
            "(" => paren += 1,
            ")" => paren -= 1,
            "[" => bracket += 1,
            "]" => bracket -= 1,
            "{" => brace += 1,
            "}" => brace -= 1,
            _ => {}
        }
        if paren < 0 || bracket < 0 || brace < 0 {
            return false;
        }
    }
    true
}

/// Whether the operator token at `index` is binary (spaced on both sides,
/// Roslyn-style). A `<` that `unit_render_is_generic_open` accepts is a
/// generic bracket and stays glued; any other `<` after an operand is a
/// comparison and is spaced. `->` (`-` directly before `>`) stays glued.
fn unit_render_is_binary_at(texts: &[&str], index: usize, angle_match: &[Option<usize>]) -> bool {
    if index == 0 {
        return false;
    }
    let prev = texts[index - 1];
    match texts[index] {
        "=" | "==" | "!=" | "<=" | ">=" | "&&" | "||" | "<<" | "+=" | "-=" | "*=" | "/=" | "%="
        | "&=" | "|=" | "^=" | "<<=" | ">>=" | "??" | "??=" => true,
        "<" => {
            !unit_render_is_generic_open(texts, index, angle_match) && unit_render_operand_end(prev)
        }
        "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^" => {
            if texts[index] == "-" && matches!(texts.get(index + 1), Some(&">")) {
                return false;
            }
            let member_name = index >= 2 && matches!(texts[index - 2], "." | "?." | "::");
            unit_render_operand_end(prev) && (member_name || !unit_render_prefix_keyword(prev))
        }
        _ => false,
    }
}

/// Intra-line spacing between the previous token and token `index`
/// (only consulted when both sit on the same line).
/// Whether a `:` token at `index` takes a space before it: base clauses
/// (`class C : B`), constraints (`where T : class`), constructor
/// initialisers and ternary branches do; case labels, goto labels,
/// named arguments and pattern members (`{ X: 1 }`) do not.
fn unit_render_colon_spaced_before(
    texts: &[&str],
    index: usize,
    ternary_colons: &HashSet<usize>,
    label_colons: &HashSet<usize>,
) -> bool {
    if label_colons.contains(&index) {
        return false;
    }
    if ternary_colons.contains(&index) {
        return true;
    }
    let mut saw_paren_close = false;
    let mut saw_keyword = false;
    let mut depth = 0i32;
    let mut back = index;
    while back > 0 {
        back -= 1;
        let text = texts[back];
        match text {
            ")" | "]" | ">" => {
                if text == ")" {
                    saw_paren_close = true;
                }
                depth += 1;
            }
            "(" | "[" | "<" => {
                if depth > 0 {
                    depth -= 1;
                } else {
                    return false;
                }
            }
            _ if depth > 0 => {}
            "," | "{" | ";" | "}" => return saw_paren_close || saw_keyword,
            _ if unit_render_is_ident_end(text) || matches!(text, "." | "::" | "?" | "*") => {
                if matches!(text, "class" | "struct" | "interface" | "record" | "where") {
                    saw_keyword = true;
                }
            }
            _ => return saw_paren_close || saw_keyword,
        }
    }
    saw_paren_close || saw_keyword
}

fn unit_render_needs_space(
    texts: &[&str],
    index: usize,
    prev_binary: bool,
    ternary_questions: &HashSet<usize>,
    ternary_colons: &HashSet<usize>,
    label_colons: &HashSet<usize>,
    angle_match: &[Option<usize>],
    bracket_match: &[Option<usize>],
) -> bool {
    let prev = texts[index - 1];
    let cur = texts[index];
    // Angle brackets first: a generic `<` glues on both sides
    // (`List<int>`), a comparison `<` is spaced on both sides (`a < b`).
    // Adjacent split `<` `<` (shift source tokens) glue into `<<`.
    if prev == "<" {
        return cur != "<" && !unit_render_is_generic_open(texts, index - 1, angle_match);
    }
    if cur == "<" {
        return !unit_render_is_generic_open(texts, index, angle_match)
            && unit_render_operand_end(prev);
    }
    // Glued-after contexts.
    if matches!(prev, "(" | "[" | "." | "?." | "::" | "!" | "~") {
        return false;
    }
    // Glued-before contexts.
    if matches!(cur, "." | "?." | "::" | "," | ";" | ")" | "]") {
        return false;
    }
    if cur == ":" {
        return unit_render_colon_spaced_before(texts, index, ternary_colons, label_colons);
    }
    if cur == ">" {
        // Generic close (`List<int>`) stays glued; a `>` that is unmatched
        // or matched to a comparison `<` is spaced — except `>>`, kept one
        // operator (the second `>` glues to the first).
        let generic_close = angle_match[index]
            .is_some_and(|open| unit_render_is_generic_open(texts, open, angle_match));
        return prev != ">" && !generic_close && unit_render_operand_end(prev);
    }
    if cur == "?" {
        // Ternary `?` is spaced; nullable `int?` is glued to its type.
        return ternary_questions.contains(&index) && unit_render_operand_end(prev);
    }
    if cur == "=>" || prev == "=>" {
        return true;
    }
    if unit_render_is_binary_at(texts, index, angle_match) {
        return true;
    }
    // A prefix unary operator after a keyword keeps the keyword's space
    // (`return -1`, `return !flag`, `case -1:`).
    if unit_render_prefix_keyword(prev)
        && matches!(cur, "+" | "-" | "!" | "~" | "*" | "&" | "++" | "--")
    {
        return true;
    }
    if prev_binary {
        return true;
    }
    if cur == "{" || cur == "}" {
        // Inline initializer / accessor braces: `{ … }`.
        return true;
    }
    if prev == "," || prev == ":" {
        return true;
    }
    if prev == ">" {
        // Generic close before a declarator (`Dictionary<…> dict`), or a
        // comparison / shift (`a > b`, `a >> (b)`).
        let generic_close = angle_match[index - 1]
            .is_some_and(|open| unit_render_is_generic_open(texts, open, angle_match));
        if generic_close {
            return unit_render_word_start(cur);
        }
        return unit_render_word_start(cur)
            || matches!(cur, "(" | "!" | "~" | "-" | "+" | "*" | "&")
            || cur.starts_with('"')
            || cur.starts_with('\'');
    }
    if prev == "}" {
        // Same-line after a close: the `while` of a do-body.
        return cur == "while";
    }
    if prev == "?" {
        // Nullable suffix before a declarator name (`int? x`), or the
        // spaced ternary branch (`a ? b`, `a ? (int)b : c`, `a ? "s" : t`).
        return unit_render_word_start(cur)
            || cur.starts_with('(')
            || cur.starts_with('"')
            || cur.starts_with('\'');
    }
    if prev == ";" {
        // Same-line contexts only (`for` header, `{ get; set; }`).
        return true;
    }
    if prev == "{" {
        return true;
    }
    if prev == "]" {
        if !unit_render_word_start(cur) {
            return false;
        }
        // `int[] xs` (declarator) is spaced; a cast `(int[])x` stays glued.
        // Walk the `[`'s type chain back: a cast's chain starts after an
        // operator/keyword/`(`, a declaration's after a boundary or a
        // parameter-list `(` whose own predecessor is an identifier.
        if let Some(open) = bracket_match[index - 1] {
            // `arr[i] as T`: a non-empty indexer is an expression, not a
            // type's rank specifier — the following word is always spaced.
            if open + 1 != index - 1 {
                return true;
            }
            let mut back = open;
            let mut depth = 0i32;
            while back > 0 {
                let text = texts[back - 1];
                match text {
                    "]" | ")" | ">" => {
                        depth += 1;
                        back -= 1;
                    }
                    "[" | "(" | "<" => {
                        if depth == 0 {
                            break;
                        }
                        depth -= 1;
                        back -= 1;
                    }
                    _ if depth > 0 => {
                        back -= 1;
                    }
                    _ if (unit_render_is_ident_end(text)
                        && !matches!(
                            text,
                            "ref"
                                | "out"
                                | "in"
                                | "params"
                                | "this"
                                | "static"
                                | "public"
                                | "private"
                                | "protected"
                                | "internal"
                                | "readonly"
                                | "const"
                                | "volatile"
                                | "virtual"
                                | "override"
                                | "abstract"
                                | "sealed"
                                | "extern"
                                | "unsafe"
                                | "async"
                                | "partial"
                                | "event"
                                | "new"
                                | "return"
                                | "throw"
                                | "case"
                                | "await"
                                | "yield"
                                | "else"
                                | "do"
                                | "using"
                                | "lock"
                                | "fixed"
                                | "checked"
                                | "unchecked"
                                | "typeof"
                                | "sizeof"
                                | "nameof"
                                | "is"
                                | "as"
                                | "base"
                                | "delegate"
                                | "operator"
                                | "implicit"
                                | "explicit"
                        ))
                        || matches!(text, "." | "::" | "?" | "*") =>
                    {
                        back -= 1;
                    }
                    _ => break,
                }
            }
            if back > 0 {
                let before = texts[back - 1];
                let cast_context = matches!(
                    before,
                    "=" | "return"
                        | "throw"
                        | "case"
                        | "new"
                        | "await"
                        | "yield"
                        | "=>"
                        | "?"
                        | "=="
                        | "!="
                        | "&&"
                        | "||"
                        | "!"
                        | "~"
                ) || (before == ":" && !label_colons.contains(&(back - 1)))
                    || (before == "("
                    && (back < 2
                        || !unit_render_is_ident_end(texts[back - 2])
                        || matches!(
                            texts[back - 2],
                            "return" | "throw" | "case" | "new" | "await" | "yield"
                        )));
                if cast_context {
                    return false;
                }
            }
        }
        return true;
    }
    if prev == ")" {
        // After a parenthesised head a keyword gets a space
        // (`if (x) return …`); casts stay glued (`(int)x`).
        return unit_render_word_start(cur)
            && matches!(
                cur,
                "return"
                    | "throw"
                    | "new"
                    | "await"
                    | "yield"
                    | "goto"
                    | "case"
                    | "is"
                    | "as"
                    | "and"
                    | "or"
                    | "in"
                    | "where"
            );
    }
    if cur == "(" {
        return matches!(
            prev,
            "if" | "for"
                | "foreach"
                | "while"
                | "switch"
                | "catch"
                | "using"
                | "lock"
                | "fixed"
                | "when"
                | "where"
                | "return"
                | "in"
                | "is"
                | "as"
                | "and"
                | "or"
                | "not"
                | "?"
        );
    }
    if cur == "[" {
        return false;
    }
    // A keyword before a plain string/char literal: `return "x";` (the
    // literal is not a word start, but NormalizeWhitespace separates them).
    if unit_render_word_end(prev) && (cur.starts_with('"') || cur.starts_with('\'')) {
        return true;
    }
    // Word-boundary rule (the original renderer's): two word-like tokens
    // that would merge get exactly one space. A type token rendered whole
    // (`object[]`) ends in `]` but still needs the space before its name.
    (unit_render_word_end(prev) || prev.ends_with(']')) && unit_render_word_start(cur)
}

/// Tokens that stay on the same line as a preceding expanded `}`:
/// statement punctuation, member access, invocation/indexing of the
/// just-closed value, `while` of a do-body, and binary continuations.
fn unit_render_same_line_after_close(text: &str, _closed_do_body: bool) -> bool {
    matches!(
        text,
        ";" | "," | ")" | "]" | "." | "?." | "::" | "(" | "[" | "?" | "=>"
    ) || matches!(
        text,
        "=" | "=="
            | "!="
            | "<="
            | ">="
            | "&&"
            | "||"
            | "<<"
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | "&"
            | "|"
            | "^"
            | "+="
            | "-="
            | "*="
            | "/="
            | "%="
            | "&="
            | "|="
            | "^="
            | "<<="
            | ">>="
            | "??"
            | "??="
    )
}

/// 从 `start` 起下一个成员是不是「字段式」成员（字段声明或 `{ get; set; }` 自动属性）：
/// 字段与自动属性之间不空行，自动属性后面接方法 / 带体属性才空一行。
fn next_member_is_field_like(texts: &[&str], start: usize) -> bool {
    let count = texts.len();
    let mut index = start;
    let mut depth = 0i32;
    while index < count {
        match texts[index] {
            "(" | "[" => depth += 1,
            ")" | "]" => depth -= 1,
            "{" if depth == 0 => {
                let mut inner = index + 1;
                let mut brace_depth = 1i32;
                while inner < count && brace_depth > 0 {
                    match texts[inner] {
                        "{" => brace_depth += 1,
                        "}" => brace_depth -= 1,
                        _ => {}
                    }
                    inner += 1;
                }
                let close = inner - 1;
                let accessor_only = (index + 1..close).all(|i| {
                    matches!(
                        texts[i],
                        "get"
                            | "set"
                            | "init"
                            | "add"
                            | "remove"
                            | "private"
                            | "protected"
                            | "internal"
                            | ";"
                            | "virtual"
                            | "override"
                            | "abstract"
                            | "sealed"
                            | "new"
                            | "static"
                            | "extern"
                            | "unsafe"
                            | "async"
                    )
                });
                if !accessor_only {
                    return false;
                }
                // A getter-only `{ get; }` property is field-like only when it
                // is `abstract` (class abstract property); interface properties
                // are separated by blank lines.
                let has_setter = (index + 1..close)
                    .any(|i| matches!(texts[i], "set" | "init" | "add" | "remove"));
                if !has_setter {
                    let has_abstract = (start..index).any(|i| texts[i] == "abstract");
                    if !has_abstract {
                        return false;
                    }
                }
                return true;
            }
            ";" if depth == 0 => return true,
            "}" if depth == 0 => return true,
            _ => {}
        }
        index += 1;
    }
    false
}

fn unit_render_ensure_newline(out: &mut String, blank: bool) {
    if out.is_empty() {
        return;
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    if blank && !out.ends_with("\n\n") {
        out.push('\n');
    }
}

pub(crate) fn render_unit_text(stream: &TokenStream) -> String {
    let texts: Vec<&str> = stream
        .tokens
        .iter()
        .map(|token| token.text.as_str())
        .collect();
    let count = texts.len();
    if count == 0 {
        return String::new();
    }
    let paren_match = unit_render_match_map(&texts, "(", ")");
    let bracket_match = unit_render_match_map(&texts, "[", "]");
    let angle_match = unit_render_match_map(&texts, "<", ">");
    let brace_match = unit_render_match_map(&texts, "{", "}");

    // ---- classify every `{` -------------------------------------------------
    let mut brace_kind: Vec<UnitRenderBraceKind> = vec![UnitRenderBraceKind::Block; count];
    let mut do_body_at: Vec<bool> = vec![false; count];
    let mut interface_body_at: Vec<bool> = vec![false; count];
    let mut classify_stack: Vec<UnitRenderBraceKind> = Vec::new();
    for index in 0..count {
        match texts[index] {
            "{" => {
                let parent = classify_stack.last().copied();
                let header_start = unit_render_header_start(&texts, index);
                let header = &texts[header_start..index];
                let kind = if unit_render_is_initializer_open(
                    &texts,
                    index,
                    parent,
                    &paren_match,
                    &bracket_match,
                    &angle_match,
                ) && !header.iter().any(|text| {
                    // A constraint `new()` (`where T : new() { … }`) is not a
                    // target-typed creation: the brace is the body.
                    matches!(
                        *text,
                        "class"
                            | "struct"
                            | "interface"
                            | "record"
                            | "namespace"
                            | "extension"
                            | "where"
                    )
                }) {
                    match brace_match[index] {
                        Some(close)
                            if unit_render_initializer_should_expand(
                                &texts,
                                index,
                                close,
                                parent,
                                &paren_match,
                                &bracket_match,
                                &angle_match,
                            ) =>
                        {
                            UnitRenderBraceKind::ExpandedInitializer
                        }
                        _ => UnitRenderBraceKind::Initializer,
                    }
                } else if header.iter().any(|text| *text == "enum") {
                    UnitRenderBraceKind::EnumBody
                } else if header.iter().any(|text| *text == "switch") {
                    match brace_match[index] {
                        Some(close)
                            if unit_render_range_has_top_level(&texts, index, close, "=>") =>
                        {
                            UnitRenderBraceKind::SwitchExpr
                        }
                        _ => UnitRenderBraceKind::SwitchStmt,
                    }
                } else if parent == Some(UnitRenderBraceKind::TypeBody)
                    && index + 2 < count
                    && matches!(texts[index + 1], "get" | "set" | "init" | "add" | "remove")
                    && matches!(texts[index + 2], ";" | "{")
                {
                    // Property accessor list: inline iff it holds only
                    // `;`-terminated accessors (`{ get; set; }`).
                    let mut kind = UnitRenderBraceKind::AccessorList;
                    if let Some(close) = brace_match[index] {
                        if (index + 1..close).all(|inner| {
                            matches!(
                                texts[inner],
                                "get"
                                    | "set"
                                    | "init"
                                    | "add"
                                    | "remove"
                                    | "private"
                                    | "protected"
                                    | "internal"
                                    | ";"
                                    | "virtual"
                                    | "override"
                                    | "abstract"
                                    | "sealed"
                                    | "new"
                                    | "static"
                                    | "extern"
                                    | "unsafe"
                                    | "async"
                            )
                        }) {
                            kind = UnitRenderBraceKind::InlineAccessors;
                        }
                    }
                    kind
                } else if header.iter().any(|text| {
                    matches!(
                        *text,
                        "class" | "struct" | "interface" | "record" | "namespace" | "extension"
                    )
                }) {
                    UnitRenderBraceKind::TypeBody
                } else {
                    UnitRenderBraceKind::Block
                };
                if header.len() == 1 && header[0] == "do" {
                    do_body_at[index] = true;
                }
                brace_kind[index] = kind;
                interface_body_at[index] = kind == UnitRenderBraceKind::TypeBody
                    && header.iter().any(|text| *text == "interface");
                classify_stack.push(kind);
            }
            "}" => {
                classify_stack.pop();
            }
            _ => {}
        }
    }
    // `case …:` / `default:` label colons of switch statements: the
    // statement following a label starts on the next line.
    let mut label_colons: HashSet<usize> = HashSet::new();
    // The `case` / `default` tokens that really start a label (a `default`
    // expression or `goto case` inside a section must not reset it).
    let mut label_starts: HashSet<usize> = HashSet::new();
    for index in 0..count {
        if texts[index] != "{" || brace_kind[index] != UnitRenderBraceKind::SwitchStmt {
            continue;
        }
        let Some(close) = brace_match[index] else {
            continue;
        };
        let (mut brace, mut paren, mut bracket) = (0i32, 0i32, 0i32);
        let mut segment_start = true;
        let mut pending_label = false;
        for inner in index + 1..close {
            let text = texts[inner];
            if brace == 0 && paren == 0 && bracket == 0 {
                if segment_start && matches!(text, "case" | "default") {
                    pending_label = true;
                    label_starts.insert(inner);
                } else if pending_label && text == ":" {
                    label_colons.insert(inner);
                    pending_label = false;
                    segment_start = true;
                } else if text == ";" {
                    pending_label = false;
                    segment_start = true;
                } else if segment_start {
                    segment_start = false;
                }
            }
            match text {
                "{" => brace += 1,
                "}" => {
                    brace -= 1;
                    // A nested block at switch level ended: the next token
                    // starts a new segment (a following `case` is a label).
                    if brace == 0 && paren == 0 && bracket == 0 {
                        segment_start = true;
                        pending_label = false;
                    }
                }
                "(" => paren += 1,
                ")" => paren -= 1,
                "[" => bracket += 1,
                "]" => bracket -= 1,
                _ => {}
            }
        }
    }

    // Ternary `?`s (a `:` at the same relative depth before the segment
    // ends); every other `?` after an operand is a nullable suffix.
    let mut ternary_questions: HashSet<usize> = HashSet::new();
    let mut ternary_colons: HashSet<usize> = HashSet::new();
    for index in 0..count {
        if texts[index] != "?" || index == 0 || !unit_render_operand_end(texts[index - 1]) {
            continue;
        }
        let (mut brace, mut paren, mut bracket) = (0i32, 0i32, 0i32);
        for inner in index + 1..count {
            match texts[inner] {
                "(" => paren += 1,
                ")" => {
                    if paren == 0 {
                        break;
                    }
                    paren -= 1;
                }
                "[" => bracket += 1,
                "]" => {
                    if bracket == 0 {
                        break;
                    }
                    bracket -= 1;
                }
                "{" => brace += 1,
                "}" => {
                    if brace == 0 {
                        break;
                    }
                    brace -= 1;
                }
                ":" if paren == 0 && bracket == 0 && brace == 0 => {
                    ternary_questions.insert(index);
                    ternary_colons.insert(inner);
                    break;
                }
                ";" | "," if paren == 0 && bracket == 0 && brace == 0 => break,
                _ => {}
            }
        }
    }

    // Semicolons ending file-scope `using …;` directives: the declaration
    // after the using block (file-scoped namespace or the type) is set off
    // by a blank line, and consecutive usings are not.
    let mut using_semicolons: HashSet<usize> = HashSet::new();
    {
        let mut depth = 0i32;
        let mut segment_start: Option<usize> = None;
        for index in 0..count {
            match texts[index] {
                "{" => {
                    depth += 1;
                    segment_start = None;
                }
                "}" => {
                    depth -= 1;
                    segment_start = None;
                }
                ";" if depth == 0 => {
                    if segment_start.is_some_and(|start| texts[start] == "using") {
                        using_semicolons.insert(index);
                    }
                    segment_start = None;
                }
                _ => {
                    if depth == 0 && segment_start.is_none() {
                        segment_start = Some(index);
                    }
                }
            }
        }
    }

    // Attribute brackets at a declaration start (`[Serializable]` on its
    // own line): `[` after a boundary (or a chained attribute `]`), whose
    // matching `]` is followed by the decorated declaration.
    let mut attr_opens: HashSet<usize> = HashSet::new();
    let mut attr_closes: HashSet<usize> = HashSet::new();
    for index in 0..count {
        if texts[index] != "[" {
            continue;
        }
        let is_open = index == 0
            || matches!(texts[index - 1], ";" | "{" | "}" | ",")
            || (texts[index - 1] == "]"
                && bracket_match[index - 1].is_some_and(|open| attr_opens.contains(&open)));
        if !is_open {
            continue;
        }
        attr_opens.insert(index);
        if let Some(close) = bracket_match[index] {
            let next_is_declaration = texts.get(close + 1).is_some_and(|next| {
                !matches!(*next, ";" | "," | ")" | "]" | "." | "(")
                    && !unit_render_is_binary_at(&texts, close + 1, &angle_match)
            });
            if next_is_declaration {
                attr_closes.insert(close);
            }
        }
    }

    // ---- render -------------------------------------------------------------
    let mut out = String::new();
    let mut stack: Vec<UnitRenderFrame> = Vec::new();
    let mut paren_depth = 0i32;
    let mut bracket_depth = 0i32;
    // Nothing on the current line yet (deferred newline pending).
    let mut line_empty = true;
    let mut force_newline = false;
    // Expanded frame closed by the previous token, if any.
    let mut prev_closed: Option<UnitRenderBraceKind> = None;
    let mut prev_closed_do = false;
    let mut prev_binary = false;
    let mut prev_index: Option<usize> = None;
    // Inside a line-start attribute bracket list (see attr_closes).
    let mut in_line_attr = false;

    for index in 0..count {
        let text = texts[index];
        let token = &stream.tokens[index];
        let closed_kind = prev_closed.take();
        let closed_do = prev_closed_do;
        prev_closed_do = false;
        let is_close = text == "}";
        let closing_frame: Option<UnitRenderFrame> = if is_close {
            stack.last().copied()
        } else {
            None
        };
        let inline_close = closing_frame.is_some_and(|frame| frame.kind.is_inline());
        let parent_kind = stack.last().map(|frame| frame.kind);

        // Line-break decision before this token.
        let mut newline_before = false;
        if !out.is_empty() {
            if force_newline && !inline_close {
                newline_before = true;
            }
            if is_close && closing_frame.is_some() && !inline_close {
                newline_before = true;
            }
            if text == "{" && !brace_kind[index].is_inline() {
                // Allman: a lambda block (`=>` then `{` on the next line) too.
                newline_before = true;
            }
            if matches!(text, "else" | "catch" | "finally") && !line_empty {
                newline_before = true;
            }
            if text == "where" && !line_empty {
                newline_before = true;
            }
            if matches!(text, "case" | "default")
                && parent_kind == Some(UnitRenderBraceKind::SwitchStmt)
                && !line_empty
            {
                newline_before = true;
            }
            if closed_kind.is_some()
                && text != "}"
                && !unit_render_same_line_after_close(text, closed_do)
            {
                newline_before = true;
            }
            // An attribute list after a closed member/type starts its own line
            // (`}` then `[Serializable]`), even though `[` is otherwise
            // same-line (indexer access).
            if closed_kind.is_some() && attr_opens.contains(&index) {
                newline_before = true;
            }
        }
        // Blank-line decision: after a `}`-terminated member/statement, and
        // between the using block and what follows it at file scope.
        let mut want_blank = false;
        if newline_before {
            let in_interface = stack.last().is_some_and(|frame| frame.is_interface);
            if closed_kind.is_some()
                && !(closed_kind == Some(UnitRenderBraceKind::InlineAccessors)
                    && !in_interface
                    && next_member_is_field_like(&texts, index))
                && text != "}"
                && !matches!(text, "else" | "catch" | "finally" | "case" | "default")
                && !(closed_do && text == "while")
                && (!unit_render_same_line_after_close(text, closed_do)
                    || attr_opens.contains(&index))
            {
                want_blank = match parent_kind {
                    None => true,
                    Some(kind) => matches!(
                        kind,
                        UnitRenderBraceKind::TypeBody
                            | UnitRenderBraceKind::AccessorList
                            | UnitRenderBraceKind::Block
                            | UnitRenderBraceKind::SwitchStmt
                    ),
                };
            }
            if parent_kind.is_none()
                && text != "using"
                && text != "}"
                && prev_index.is_some_and(|prev| using_semicolons.contains(&prev))
            {
                want_blank = true;
            }
        }

        let mut popped_frame: Option<UnitRenderFrame> = None;
        if is_close {
            popped_frame = stack.pop();
        }
        if label_starts.contains(&index)
            && parent_kind == Some(UnitRenderBraceKind::SwitchStmt)
        {
            if let Some(frame) = stack.last_mut() {
                frame.in_case_section = false;
            }
        }
        let expanded_depth = || {
            stack.iter().filter(|frame| !frame.kind.is_inline()).count()
                + stack
                    .iter()
                    .filter(|frame| {
                        frame.kind == UnitRenderBraceKind::SwitchStmt && frame.in_case_section
                    })
                    .count()
        };

        // Emit: deferred newline + indent (if at a line start), then any
        // leading comment trivia verbatim, then the token itself.
        let mut line_start_now = out.is_empty() || newline_before || line_empty;
        if !out.is_empty() && (newline_before || line_empty) {
            unit_render_ensure_newline(&mut out, want_blank);
        }
        let mut emitted_leading = false;
        let mut leading_ended_line = false;
        for trivia in token.leading.iter() {
            if matches!(
                trivia.kind,
                khymics_cst::TriviaKind::Whitespace | khymics_cst::TriviaKind::EndOfLine
            ) {
                continue;
            }
            if line_start_now {
                for _ in 0..expanded_depth() {
                    out.push_str("    ");
                }
            } else if !out.ends_with(' ')
                && !out.ends_with('(')
                && !out.ends_with('[')
                && !out.ends_with('{')
            {
                out.push(' ');
            }
            out.push_str(&trivia.text);
            emitted_leading = true;
            if trivia.kind.needs_line_break() {
                out.push('\n');
                line_start_now = true;
                leading_ended_line = true;
            } else {
                line_start_now = false;
                leading_ended_line = false;
            }
        }
        if line_start_now && !out.is_empty() {
            let depth = expanded_depth() + usize::from(text == "where");
            for _ in 0..depth {
                out.push_str("    ");
            }
        } else if !line_start_now && !out.is_empty() && !leading_ended_line {
            let spaced = if emitted_leading {
                // A block comment is a separator in itself.
                unit_render_word_start(text) || unit_render_operand_end(text)
            } else {
                prev_index.is_some()
                    && unit_render_needs_space(
                        &texts,
                        index,
                        prev_binary,
                        &ternary_questions,
                        &ternary_colons,
                        &label_colons,
                        &angle_match,
                        &bracket_match,
                    )
            };
            if spaced {
                out.push(' ');
            }
        }
        out.push_str(text);
        line_empty = false;
        force_newline = false;

        // Book-keeping for following tokens.
        match text {
            "(" => paren_depth += 1,
            ")" => paren_depth = (paren_depth - 1).max(0),
            "[" => bracket_depth += 1,
            "]" => bracket_depth = (bracket_depth - 1).max(0),
            _ => {}
        }
        if text == "{" {
            let kind = brace_kind[index];
            stack.push(UnitRenderFrame {
                kind,
                paren_at_open: paren_depth,
                bracket_at_open: bracket_depth,
                is_do_body: do_body_at[index],
                in_case_section: false,
                is_interface: interface_body_at[index],
            });
            if !kind.is_inline() {
                force_newline = true;
                line_empty = true;
            }
        }
        if is_close {
            if let Some(frame) = popped_frame {
                // Inline frames count too: an auto-property's `}` ends a
                // member (blank line before the next), while initializers
                // are followed by `;` / `,` / `)` on the same line.
                prev_closed = Some(frame.kind);
                prev_closed_do = frame.is_do_body;
            }
        }
        if text == ";" {
            let innermost_inline = stack.last().is_some_and(|frame| frame.kind.is_inline());
            let at_frame_depth = match stack.last() {
                Some(frame) => {
                    paren_depth == frame.paren_at_open && bracket_depth == frame.bracket_at_open
                }
                None => paren_depth == 0 && bracket_depth == 0,
            };
            if at_frame_depth && !innermost_inline {
                force_newline = true;
                line_empty = true;
            }
        }
        if text == "," {
            if let Some(frame) = stack.last() {
                if matches!(
                    frame.kind,
                    UnitRenderBraceKind::EnumBody
                        | UnitRenderBraceKind::SwitchExpr
                        | UnitRenderBraceKind::ExpandedInitializer
                ) && paren_depth == frame.paren_at_open
                    && bracket_depth == frame.bracket_at_open
                {
                    force_newline = true;
                    line_empty = true;
                }
            }
        }
        if text == "[" && line_start_now && attr_opens.contains(&index) {
            in_line_attr = true;
        }
        if text == "]" && in_line_attr && attr_closes.contains(&index) {
            in_line_attr = false;
            force_newline = true;
            line_empty = true;
        }
        if label_colons.contains(&index) {
            force_newline = true;
            line_empty = true;
            if let Some(frame) = stack.last_mut() {
                if frame.kind == UnitRenderBraceKind::SwitchStmt {
                    frame.in_case_section = true;
                }
            }
        }
        prev_binary = unit_render_is_binary_at(&texts, index, &angle_match);
        prev_index = Some(index);

        // Trailing comment trivia verbatim (whitespace trivia is
        // regenerated by the layout above).
        for trivia in token.trailing.iter() {
            if matches!(
                trivia.kind,
                khymics_cst::TriviaKind::Whitespace | khymics_cst::TriviaKind::EndOfLine
            ) {
                continue;
            }
            if !line_empty
                && !out.ends_with(' ')
                && !out.ends_with('\n')
                && !out.ends_with('(')
                && !out.ends_with('[')
                && !out.ends_with('{')
            {
                out.push(' ');
            }
            out.push_str(&trivia.text);
            if trivia.kind.needs_line_break() {
                out.push('\n');
                line_empty = true;
                force_newline = false;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Hand-rolled JSON (STJ WriteIndented + JsonStringEnumConverter shape; no
// serde dependency in this crate). Property names/order mirror the C#
// anonymous objects and records exactly.
// ---------------------------------------------------------------------------

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn evidence_ref_json(item: &EvidenceRef, indent: usize) -> String {
    let pad = "  ".repeat(indent);
    let pad2 = "  ".repeat(indent + 1);
    let opt_num = |v: Option<u64>| {
        v.map(|n| n.to_string())
            .unwrap_or_else(|| "null".to_string())
    };
    let opt_str = |v: &Option<Arc<str>>| match v {
        Some(s) => json_escape(s),
        None => "null".to_string(),
    };
    format!(
        "{{\n{pad2}\"SourceKind\": {},\n{pad2}\"Confidence\": {},\n{pad2}\"RuleId\": {},\n{pad2}\"Note\": {},\n{pad2}\"AddressStart\": {},\n{pad2}\"AddressEnd\": {},\n{pad2}\"MetadataToken\": {},\n{pad2}\"ImageHash\": {},\n{pad2}\"UnityProfile\": {}\n{pad}}}",
        json_escape(&format!("{:?}", item.source_kind)),
        json_escape(&format!("{:?}", item.confidence)),
        json_escape(&item.rule_id),
        json_escape(&item.note),
        opt_num(item.address_start),
        opt_num(item.address_end),
        item.metadata_token
            .map(|n| n.to_string())
            .unwrap_or_else(|| "null".to_string()),
        opt_str(&item.image_hash),
        opt_str(&item.unity_profile),
    )
}

fn evidence_set_json(set: &EvidenceSet, indent: usize) -> String {
    let pad = "  ".repeat(indent);
    let pad2 = "  ".repeat(indent + 1);
    let items = set.items();
    if items.is_empty() {
        return format!(
            "{{\n{pad2}\"Items\": [],\n{pad2}\"Confidence\": {}\n{pad}}}",
            json_escape(&format!("{:?}", set.confidence()))
        );
    }
    let rendered: Vec<String> = items
        .iter()
        .map(|item| {
            format!(
                "{}  {}",
                "  ".repeat(indent + 2),
                evidence_ref_json(item, indent + 2)
            )
        })
        .collect();
    format!(
        "{{\n{pad2}\"Items\": [\n{}\n{pad2}],\n{pad2}\"Confidence\": {}\n{pad}}}",
        rendered.join(",\n"),
        json_escape(&format!("{:?}", set.confidence()))
    )
}

fn evidence_array_json(items: &[EvidenceRef], indent: usize) -> String {
    if items.is_empty() {
        return "[]".to_string();
    }
    let pad = "  ".repeat(indent);
    let rendered: Vec<String> = items
        .iter()
        .map(|item| {
            format!("{}  {}", "  ".repeat(indent + 1), "") + &evidence_ref_json(item, indent + 1)
        })
        .collect();
    format!("[\n{}\n{pad}]", rendered.join(",\n"))
}

fn edge_identity_json(
    edge: &khymics_passes::structuring::control_flow_coverage_verifier::ControlFlowEdgeIdentity,
    indent: usize,
) -> String {
    let pad = "  ".repeat(indent);
    let pad2 = "  ".repeat(indent + 1);
    format!(
        "{{\n{pad2}\"Source\": {},\n{pad2}\"Target\": {},\n{pad2}\"Kind\": {},\n{pad2}\"CaseIndex\": {}\n{pad}}}",
        edge.source,
        edge.target,
        json_escape(&format!("{:?}", edge.kind)),
        edge.case_index
            .map(|n| n.to_string())
            .unwrap_or_else(|| "null".to_string()),
    )
}

fn edge_array_json(
    edges: &[khymics_passes::structuring::control_flow_coverage_verifier::ControlFlowEdgeIdentity],
    indent: usize,
) -> String {
    if edges.is_empty() {
        return "[]".to_string();
    }
    let pad = "  ".repeat(indent);
    let rendered: Vec<String> = edges
        .iter()
        .map(|edge| {
            format!(
                "{}  {}",
                "  ".repeat(indent + 1),
                edge_identity_json(edge, indent + 1)
            )
        })
        .collect();
    format!("[\n{}\n{pad}]", rendered.join(",\n"))
}

fn facts_json(method: &StructuredMethod, evidence: &[EvidenceRef]) -> String {
    let edge_coverage = match &method.edge_coverage {
        None => "null".to_string(),
        Some(report) => {
            let pad2 = "  ";
            let pad3 = "    ";
            format!(
                "{{\n{pad2}\"SourceEdges\": {},\n{pad2}\"CoveredEdges\": {},\n{pad2}\"MissingEdges\": {},\n{pad2}\"ExtraEdges\": {}\n{pad3}}}",
                edge_array_json(&report.source_edges, 1),
                edge_array_json(&report.covered_edges, 1),
                edge_array_json(&report.missing_edges, 1),
                edge_array_json(&report.extra_edges, 1),
            )
            .replace(&format!("\n{pad3}}}"), &format!("\n}}"))
        }
    };
    format!(
        "{{\n  \"schema\": \"il2cpp-decompiler-facts/1\",\n  \"method\": {},\n  \"controlFlow\": {},\n  \"edgeCoverage\": {},\n  \"evidence\": {}\n}}",
        json_escape(&method.method.to_string()),
        json_escape(fallback_name(method.fallback)),
        edge_coverage,
        evidence_array_json(evidence, 1),
    )
}

fn diagnostic_json(diagnostic: &DecompilerDiagnostic, indent: usize) -> String {
    let pad = "  ".repeat(indent);
    let pad2 = "  ".repeat(indent + 1);
    let severity = match diagnostic.severity {
        DiagnosticSeverity::Info => "Info",
        DiagnosticSeverity::Warning => "Warning",
        DiagnosticSeverity::Error => "Error",
    };
    let evidence = match &diagnostic.evidence {
        Some(set) => evidence_set_json(set, indent + 1),
        None => "null".to_string(),
    };
    format!(
        "{{\n{pad2}\"Code\": {},\n{pad2}\"Severity\": {},\n{pad2}\"Message\": {},\n{pad2}\"Address\": {},\n{pad2}\"Evidence\": {}\n{pad}}}",
        json_escape(&diagnostic.code),
        json_escape(severity),
        json_escape(&diagnostic.message),
        diagnostic
            .address
            .map(|n| n.to_string())
            .unwrap_or_else(|| "null".to_string()),
        evidence,
    )
}

fn syntax_issue_json(issue: &CSharpSyntaxIssue, indent: usize) -> String {
    let pad = "  ".repeat(indent);
    let pad2 = "  ".repeat(indent + 1);
    format!(
        "{{\n{pad2}\"Id\": {},\n{pad2}\"Message\": {},\n{pad2}\"Line\": {},\n{pad2}\"Column\": {}\n{pad}}}",
        json_escape(&issue.id),
        json_escape(&issue.message),
        issue.line,
        issue.column,
    )
}

fn diagnostics_json(method: &StructuredMethod, syntax: &[CSharpSyntaxIssue]) -> String {
    let items = if method.diagnostics.is_empty() {
        "[]".to_string()
    } else {
        let rendered: Vec<String> = method
            .diagnostics
            .iter()
            .map(|d| format!("{}    {}", "", diagnostic_json(d, 2)))
            .collect();
        format!("[\n{}\n  ]", rendered.join(",\n"))
    };
    let syntax_json = if syntax.is_empty() {
        "[]".to_string()
    } else {
        let rendered: Vec<String> = syntax
            .iter()
            .map(|issue| format!("    {}", syntax_issue_json(issue, 2)))
            .collect();
        format!("[\n{}\n  ]", rendered.join(",\n"))
    };
    format!(
        "{{\n  \"schema\": \"il2cpp-decompiler-diagnostics/1\",\n  \"method\": {},\n  \"items\": {},\n  \"syntax\": {}\n}}",
        json_escape(&method.method.to_string()),
        items,
        syntax_json,
    )
}

// keep statement_variant_name referenced for parity with the statement
// emitter's unsupported-statement panic message shape (unused here).
#[allow(dead_code)]
fn _variant_name_marker(statement: &StructuredStatementRef) -> &'static str {
    statement_variant_name(statement)
}
