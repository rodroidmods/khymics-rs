//! Port of `Khymics.Decompiler/Emit/CSharpShellUsings.cs` (1028 lines):
//! 把 `UnityEngine.Transform` 这样的全名收成 `Transform`，并在文件头补上对应的 `using`。
//!
//! Roslyn mapping: every `*Syntax` node becomes a `khymics_cst::TokenStream`
//! (identical text/trivia); the `Shortener` rewriter becomes a token
//! transform that walks identifier-token spans. Node-kind checks become
//! token predicates:
//! - `QualifiedNameSyntax` spans are maximal dotted identifier chains in
//!   type-ish position (the token-level shape `A.B.C` / `A.B.List<X>`);
//!   `MemberAccessExpressionSyntax` spans are the same dotted chains in
//!   expression position. The two Visit overrides in C# differ only in
//!   (a) the member-shadowing clause (qualified names consult members only
//!   outside namespace/type context; member accesses always consult), and
//!   (b) the attribute-name `+Attribute` lookup (qualified names only).
//!   The token version runs both rules over every dotted span and applies
//!   (a)/(b) through the token-context approximation below, which is the
//!   conservative union: a span shortened only where the C# qualified-name
//!   rule would shorten it in type context, or where the C# member-access
//!   rule would shorten it in expression context. What is lost versus the
//!   tree walk: the distinction itself — a dotted chain that is *both* a
//!   qualified name nested inside a member access (or vice versa) is
//!   visited once here, innermost-first, exactly like the C#
//!   `base.Visit…` recursion shortens inner generic arguments first.
//! - `SyntaxFacts.IsInNamespaceOrTypeContext(node)` becomes
//!   `is_type_context(tokens, span)`: a token approximation in the same
//!   spirit as `csharp_type_shell_emitter`'s
//!   `SyntaxFacts.IsInTypeOnlyContext` approximation (neighbour tokens:
//!   after `<`, `,`, `(`, `.`, `::`, `typeof`, `sizeof`, `default`, `new`,
//!   `is`, `as`, `catch`, `base`, `:`, or at a declaration head). The one
//!   C# judgement this cannot see — "this qualified name is the type of a
//!   field/parameter/return" vs "this one is a static-type prefix in an
//!   expression" — is exactly the judgement the two Visit overrides
//!   encode, so the approximation is documented at the call site.
//! - Annotations/carriers: none exist on tokens; trivia rides on tokens
//!   and `WithTriviaFrom` becomes "keep the span's first-token leading
//!   trivia on the surviving simple name".
//!
//! `MetadataTypeNaming` borrows the model by lifetime
//! (`MetadataTypeNaming<'m, 'g>`), while the C# holds plain references and
//! `CSharpShellUsings` owns the model. Following the sibling convention
//! (`parameter_default_lookup`), the naming's answers
//! (`Node(typeIndex)?.TypeDefinitionIndex` and `Render(typeIndex)`) are
//! captured at construction over the same cloned model, so the inherited-
//! member walk stays consistent. The captured decode is
//! `naming.node(i).and_then(|n| n.type_definition_index)` for every type
//! index the parent chain can reach, and `naming.render(i)` likewise.
//!
//! Deviation (documented, NOTE(port)): `ReadHostLibraryTypes` enumerates
//! the host runtime's assemblies with `PEReader` — there is no ECMA-335
//! metadata reader in the Rust workspace (the sidecar owns that surface,
//! exactly as `TargetSymbolCatalog`'s reference-assembly enumeration is
//! the sidecar's job). The public constructor therefore takes the library
//! map explicitly; a convenience constructor reproduces the C#
//! `TargetLibraryTypesBySimpleName`-or-host fallback by accepting an
//! empty map as "no library types" (the host fallback then contributes
//! nothing, which is the C# behaviour on a single-file publish where the
//! directory read fails). Callers with a sidecar-supplied index pass it
//! through the explicit constructor.

use std::collections::{HashMap, HashSet};

use khymics_cst::{Token, TokenStream};
use khymics_frontend::metadata::metadata_members::MetadataMemberModel;
use khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming;

use super::csharp_type_renderer::token_stream_from_text;

/// 把 `UnityEngine.Transform` 这样的全名收成 `Transform`，并在文件头补上对应的
/// `using`。源码里没人写全名，全名一多，一行代码要横着读半天。
///
/// 能收的前提是收完之后还指向同一个类型。判据来自 metadata 本身：所有程序集的类型定义都在同一
/// 份 `global-metadata.dat` 里，所以"哪些命名空间下有哪个短名"是可以查全的。短名在待引入的
/// 命名空间里只出现一次才收——`UnityEngine.Random` 与 `System.Random` 同时在场时，收成
/// `Random` 就成了另一个类型（CS0104）。只引用了其中一个时用 using 别名指定它，两个都引用了才留全名。
/// 「哪些命名空间下有这个短名」要按重新编译时看得见的类型算，不能只按 metadata：il2cpp 剥掉了游戏没用到的 BCL 类型，
/// 只用了 `BigInteger` 的游戏 metadata 里没有 `System.Numerics.Vector3`，可重编译时 BCL 是全的，
/// `using System.Numerics; using UnityEngine;` 下的 `Vector3` 照样有歧义。所以再并上宿主运行时
/// BCL 的公开类型（它是 Unity 用的 netstandard 2.1 的超集，多出的新类型至多让个别名字多一个别名）。
/// C# 查名先找本文件命名空间链与全局命名空间的成员，再看编译单元的 using：这些地方的同名类型也算在场。
pub struct CSharpShellUsings {
    namespaces: HashSet<String>,
    by_name: HashMap<String, HashSet<String>>,
    /// 静态类里 `GetAwaiter(x)` 所在的命名空间及其扩展目标类型索引：await 靠 using 才找得到这些扩展方法（UniTask 的 UnityAsyncExtensions）。
    await_extensions: HashMap<String, HashSet<i32>>,
    /// 全局命名空间里的（非嵌套）类型短名：查名时排在编译单元的 using 与别名之前。
    global_types: HashSet<String>,
    model: MetadataMemberModel,
    /// Captured `MetadataTypeNaming` answers (see module docs):
    /// type index -> `Node(i)?.TypeDefinitionIndex`.
    node_definitions: HashMap<i32, i32>,
    /// type index -> `Render(i)`.
    rendered_types: HashMap<i32, String>,
    has_naming: bool,
    type_index_by_full_name: HashMap<String, i32>,
    type_image_index: HashMap<i32, i32>,
}

impl CSharpShellUsings {
    /// C# `CSharpShellUsings(MetadataMemberModel, MetadataTypeNaming?)` with
    /// the library falling back to the host scan. The host scan has no Rust
    /// surface (module docs), so this constructor takes the library map
    /// the caller already has — pass an empty map to reproduce the
    /// single-file-publish (read-failure) branch of the C# fallback.
    /// Callers that hold a `TargetSymbolCatalog`-style index should use
    /// [`CSharpShellUsings::with_library`] directly.
    pub fn new<'m, 'g>(
        model: MetadataMemberModel,
        naming: Option<&MetadataTypeNaming<'m, 'g>>,
    ) -> Self {
        Self::build(model, crate::host_library_types::types().clone(), naming)
    }

    /// C# `CSharpShellUsings(model, library, naming)` (the internal
    /// constructor the public one delegates to).
    pub fn with_library<'m, 'g>(
        model: MetadataMemberModel,
        library: &HashMap<String, Vec<String>>,
        naming: Option<&MetadataTypeNaming<'m, 'g>>,
    ) -> Self {
        Self::build(model, library.clone(), naming)
    }

    fn build<'m, 'g>(
        model: MetadataMemberModel,
        library: HashMap<String, Vec<String>>,
        naming: Option<&MetadataTypeNaming<'m, 'g>>,
    ) -> Self {
        let mut type_image_index: HashMap<i32, i32> = HashMap::new();
        for image in &model.images {
            for i in 0..image.type_count {
                type_image_index.insert(image.type_start + i, image.index);
            }
        }

        let mut namespaces: HashSet<String> = HashSet::new();
        let mut by_name: HashMap<String, HashSet<String>> = HashMap::new();
        let mut global_types: HashSet<String> = HashSet::new();
        let mut await_extensions: HashMap<String, HashSet<i32>> = HashMap::new();
        for method in &model.methods {
            if method.name != "GetAwaiter"
                || method.parameter_count != 1
                || (method.flags & 0x10) == 0
            {
                continue;
            }
            let Some(ns) = model
                .type_at(method.declaring_type_index)
                .map(|t| t.namespace.clone())
                .filter(|ns| !ns.is_empty())
            else {
                continue;
            };
            let param_type_index = if method.parameter_start >= 0
                && (method.parameter_start as usize) < model.parameters.len()
            {
                model.parameters[method.parameter_start as usize].type_index
            } else {
                -1
            };
            await_extensions
                .entry(ns)
                .or_default()
                .insert(param_type_index);
        }

        let declaring_types = model.declaring_types();
        let mut type_index_by_full_name: HashMap<String, i32> = HashMap::new();
        for ty in &model.types {
            // 嵌套类型是按 `外层.内层` 引用的，不参与 using 解析；顶层类型按全名索引以供继承链成员遮挡查询。
            if declaring_types.contains_key(&ty.index) {
                continue;
            }
            let simple = MetadataTypeNaming::simple(&ty.name);
            let full = if ty.namespace.is_empty() {
                simple.clone()
            } else {
                format!("{}.{}", ty.namespace, simple)
            };
            type_index_by_full_name.entry(full).or_insert(ty.index);
            if ty.namespace.is_empty() {
                global_types.insert(simple);
                continue;
            }
            namespaces.insert(ty.namespace.clone());
            by_name
                .entry(simple)
                .or_default()
                .insert(ty.namespace.clone());
        }

        for (simple, owners) in &library {
            by_name
                .entry(simple.clone())
                .or_default()
                .extend(owners.iter().cloned());
        }

        // Capture the naming's answers over this same model clone.
        let mut node_definitions: HashMap<i32, i32> = HashMap::new();
        let mut rendered_types: HashMap<i32, String> = HashMap::new();
        let has_naming = naming.is_some();
        if let Some(naming) = naming {
            // Every type index a parent-chain walk can touch: field/property
            // type indices, parent type indices, and the types themselves.
            let mut indices: HashSet<i32> = HashSet::new();
            for ty in &model.types {
                indices.insert(ty.parent_type_index);
                indices.insert(ty.byval_type_index);
            }
            for field in &model.fields {
                indices.insert(field.type_index);
            }
            for method in &model.methods {
                indices.insert(method.return_type_index);
                for p in method.parameter_start..method.parameter_start + method.parameter_count {
                    if p >= 0 && (p as usize) < model.parameters.len() {
                        indices.insert(model.parameters[p as usize].type_index);
                    }
                }
            }
            for index in indices {
                if index < 0 {
                    continue;
                }
                if let Some(def) = naming
                    .node(index)
                    .and_then(|node| node.type_definition_index)
                {
                    node_definitions.insert(index, def);
                }
                rendered_types.insert(index, naming.render(index));
            }
        }

        Self {
            namespaces,
            by_name,
            await_extensions,
            global_types,
            model,
            node_definitions,
            rendered_types,
            has_naming,
            type_index_by_full_name,
            type_image_index,
        }
    }

    /// 给整棵语法树补 `using` 并收全名。`own_namespace` 是文件自己的命名
    /// 空间（本命名空间不必 using）。
    pub fn apply(&self, unit: TokenStream, own_namespace: &str) -> TokenStream {
        let mut used: HashSet<String> = HashSet::new();
        for span in dotted_spans(&unit.tokens) {
            let left_text = span_text(&unit.tokens, span.start, span.dot);
            if self.namespaces.contains(&left_text) {
                used.insert(left_text);
            }
            // `A.B.C`: prefixes of length > 2 are collected by their own spans
            // (the `A.B` sub-span), matching the C# descendant walk which
            // sees every QualifiedNameSyntax / MemberAccessExpressionSyntax.
        }

        if !self.await_extensions.is_empty() && unit.tokens.iter().any(|t| t.text == "await") {
            // 文件已引用的命名空间里若已有针对同一目标类型的 GetAwaiter(x) 扩展（如已用 Cysharp.Threading.Tasks），
            // 不再把其它无关命名空间（如 TTSDK.ExtensionMethods）并入 using，避免对同一 awaitable 产生 CS0121 二义性。
            let mut covered_targets: HashSet<i32> = HashSet::new();
            for existing_ns in &used {
                if let Some(targets) = self.await_extensions.get(existing_ns) {
                    covered_targets.extend(targets.iter().copied());
                }
            }
            let mut ordered: Vec<(&String, &HashSet<i32>)> = self.await_extensions.iter().collect();
            ordered.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(b.0)));
            for (ns, targets) in ordered {
                if used.contains(ns) || targets.iter().any(|t| covered_targets.contains(t)) {
                    continue;
                }
                used.insert(ns.clone());
                covered_targets.extend(targets.iter().copied());
            }
        }

        if used.is_empty() {
            return unit;
        }

        // 本命名空间（连同外层命名空间）里的类型不写前缀本来就找得到，但它参与遮挡判断：同名时不能收。
        let enclosing = enclosing_namespaces(own_namespace);
        let mut visible: HashSet<String> = used.clone();
        visible.extend(enclosing.iter().cloned());
        let namespaced = self.namespace_members(&enclosing);
        let shadowed_roots = self.shadowed_global_roots(&enclosing);
        let aliases = self.aliases(&unit, &visible, &enclosing, &namespaced);

        let mut shortener = Shortener {
            owner: self,
            visible: &visible,
            aliases: &aliases,
            namespaced: &namespaced,
            shadowed_roots: &shadowed_roots,
            enclosing: &enclosing,
            own_namespace: own_namespace.to_string(),
            members: Vec::new(),
            locals: Vec::new(),
            type_parameters: Vec::new(),
        };
        let shortened_tokens = shortener.run(&unit.tokens);

        let mut directive_names: Vec<String> = used.iter().cloned().collect();
        directive_names.sort_by(|a, b| {
            let rank = |name: &str| if name.starts_with("System") { 0 } else { 1 };
            rank(a).cmp(&rank(b)).then_with(|| a.cmp(b))
        });
        let mut alias_pairs: Vec<(&String, &String)> = aliases.iter().collect();
        alias_pairs.sort_by(|a, b| a.0.cmp(b.0));
        let mut directives: Vec<Token> = Vec::new();
        for name in &directive_names {
            directives.extend(token_stream_from_text(&format!("using {name};")).tokens);
        }
        for (simple, prefix) in alias_pairs {
            directives.extend(
                token_stream_from_text(&format!("using {simple} = {prefix}.{simple};")).tokens,
            );
        }
        let mut out = TokenStream::new();
        out.tokens.extend(directives);
        out.tokens.extend(shortened_tokens);
        out
    }

    /// 从文件所在处逐层往外（含全局）看得见的子命名空间短名。查简单名时外层命名空间的成员排在编译单元的 using / 别名之前：
    /// sanandreas `namespace SanAndreasUnity.Stats` 里的 `Stats` 先找到 `SanAndreasUnity` 下的命名空间 `Stats`，
    /// `SanAndreasUnity.Utilities.Stats.GetStatsContext` 收成 `Stats.GetStatsContext` 就成了命名空间里找类型（CS0234）。
    /// 这些名字不收短、也不加别名。
    fn namespace_members(&self, enclosing: &HashSet<String>) -> HashSet<String> {
        let mut members: HashSet<String> = HashSet::new();
        for name in &self.namespaces {
            let mut value: &str = name.as_str();
            while !value.is_empty() {
                let dot = value.rfind('.');
                let parent = match dot {
                    Some(d) => &value[..d],
                    None => "",
                };
                if parent.is_empty() || enclosing.contains(parent) {
                    let segment = match dot {
                        Some(d) => &value[d + 1..],
                        None => value,
                    };
                    members.insert(segment.to_string());
                }
                value = parent;
            }
        }
        members
    }

    /// 收不短的短名（可见处不止一个同名类型）里，本文件只引用了其中一个命名空间的那个、又不是泛型（别名不能带类型参数）的，
    /// 用 `using 短名 = 命名空间.短名;` 指定：编译单元的别名排在 using 进来的命名空间之前。
    /// 本文件命名空间链与全局命名空间的同名类型排在别名之前，有就不收。
    fn aliases(
        &self,
        unit: &TokenStream,
        visible: &HashSet<String>,
        enclosing: &HashSet<String>,
        namespaced: &HashSet<String>,
    ) -> HashMap<String, String> {
        let mut referenced: HashMap<String, HashSet<String>> = HashMap::new();
        let mut generic: HashSet<String> = HashSet::new();
        for span in dotted_spans(&unit.tokens) {
            let prefix = span_text(&unit.tokens, span.start, span.dot);
            if !self.namespaces.contains(&prefix) {
                continue;
            }
            let simple = identifier_value(&unit.tokens[span.right].text);
            if self.is_unique(&prefix, &simple, visible) {
                continue;
            }
            let Some(owners) = self.by_name.get(&simple) else {
                continue;
            };
            if !owners.contains(&prefix) {
                continue;
            }
            if span.is_generic {
                generic.insert(simple.clone());
            }
            referenced.entry(simple).or_default().insert(prefix);
        }
        let mut aliases: HashMap<String, String> = HashMap::new();
        for (simple, prefixes) in referenced {
            if prefixes.len() == 1
                && !generic.contains(&simple)
                && !namespaced.contains(&simple)
                && !self.global_types.contains(&simple)
                && !self
                    .by_name
                    .get(&simple)
                    .is_some_and(|owners| owners.iter().any(|o| enclosing.contains(o)))
            {
                if let Some(prefix) = prefixes.into_iter().next() {
                    aliases.insert(simple, prefix);
                }
            }
        }
        aliases
    }

    /// 这个短名在当前可见的命名空间里是不是只对应 `prefix` 里的那一个类型
    /// （全局命名空间的同名类型排在 using 之前，在场就不算）。
    fn is_unique(&self, prefix: &str, simple: &str, visible: &HashSet<String>) -> bool {
        if self.global_types.contains(simple) {
            return false;
        }
        let Some(owners) = self.by_name.get(simple) else {
            return false;
        };
        if !owners.contains(prefix) {
            return false;
        }
        let mut matches = 0usize;
        for owner in owners {
            if visible.contains(owner) {
                matches += 1;
                if matches > 1 {
                    return false;
                }
            }
        }
        matches == 1
    }

    /// 在本文件外层命名空间链内被同名的子命名空间或类型遮挡的顶层全局根名（例如在 `namespace Game.System` 里，
    /// `System.IDisposable` 会先绑到子命名空间 `Game.System`，必须写成 `global::System.IDisposable`）。
    fn shadowed_global_roots(&self, enclosing: &HashSet<String>) -> HashSet<String> {
        let mut shadowed: HashSet<String> = HashSet::new();
        if enclosing.is_empty() {
            return shadowed;
        }
        // 外层命名空间下的子命名空间短名（排除顶层全局名本身）
        for name in &self.namespaces {
            let mut value: &str = name.as_str();
            while !value.is_empty() {
                let dot = value.rfind('.');
                if let Some(d) = dot {
                    if d > 0 {
                        let parent = &value[..d];
                        if enclosing.contains(parent) {
                            shadowed.insert(value[d + 1..].to_string());
                        }
                    }
                }
                value = match dot {
                    Some(d) => &value[..d],
                    None => "",
                };
            }
        }
        // 外层命名空间链里声明的同名类型（例如 namespace Game { class System {} } 会遮挡全局 System.*）
        for (simple, owners) in &self.by_name {
            if owners.iter().any(|o| enclosing.contains(o)) {
                shadowed.insert(simple.clone());
            }
        }
        shadowed
    }

    /// 将基类链上所有派生类可见的继承成员（属性 / 方法 / 事件）并入遮挡表：
    /// 例如 `BotSpawner : Fusion.NetworkBehaviour` 从基类继承了实例属性 `public NetworkObject Object { get; }`，
    /// 表达式里的简单名 `Object` 会先绑到该实例属性而非 `using Object = UnityEngine.Object;`（CS0176）。
    /// 对属性同时记录其声明类型的规范全名，保留 C# "Color Color" 规则（属性类型就是该同名类型时照旧收短）。
    #[allow(clippy::too_many_arguments)]
    fn add_inherited_members(
        &self,
        self_full_name: &str,
        types: &mut HashMap<String, String>,
        members: &mut HashMap<String, Option<String>>,
    ) {
        if !self.has_naming || self_full_name.is_empty() {
            return;
        }
        let Some(&derived_index) = self.type_index_by_full_name.get(self_full_name) else {
            return;
        };
        let derived_image = self
            .type_image_index
            .get(&derived_index)
            .copied()
            .unwrap_or(-1);
        let mut visited: HashSet<i32> = HashSet::new();
        visited.insert(derived_index);
        let mut current = self.model.type_at(derived_index).cloned();
        for _depth in 0..16 {
            let Some(current_type) = current.clone() else {
                break;
            };
            if current_type.parent_type_index < 0 {
                break;
            }
            let Some(&parent_index) = self.node_definitions.get(&current_type.parent_type_index)
            else {
                break;
            };
            if !visited.insert(parent_index) {
                break;
            }
            let Some(parent) = self.model.type_at(parent_index).cloned() else {
                break;
            };

            let accessor = |owner: &khymics_frontend::metadata::metadata_members::MetadataTypeMembers,
                            relative: i32|
             -> Option<khymics_frontend::metadata::metadata_members::MetadataMethodMember> {
                if relative >= 0
                    && relative < owner.methods.count
                    && owner.methods.start + relative >= 0
                    && ((owner.methods.start + relative) as usize) < self.model.methods.len()
                {
                    Some(
                        self.model.methods[(owner.methods.start + relative) as usize].clone(),
                    )
                } else {
                    None
                }
            };

            let same_assembly = derived_image >= 0
                && self
                    .type_image_index
                    .get(&parent_index)
                    .copied()
                    .unwrap_or(-2)
                    == derived_image;

            // 继承的可见字段（含字段类型，以保留 C# Color Color 规则）。
            for f in parent.fields.start..parent.fields.start + parent.fields.count {
                if f < 0 || (f as usize) >= self.model.fields.len() {
                    break;
                }
                let field = &self.model.fields[f as usize];
                if let Some(attrs) = self.field_attributes(field.type_index) {
                    if !is_inherited_field_visible(attrs, same_assembly) {
                        continue;
                    }
                }
                let rendered = self
                    .rendered_types
                    .get(&field.type_index)
                    .cloned()
                    .unwrap_or_else(|| "object".to_string());
                members.entry(field.name.clone()).or_insert(Some(rendered));
            }

            // 继承的可见嵌套类型：同时遮挡类型位和表达式位上的同名简单名。
            for n in
                parent.nested_types.start..parent.nested_types.start + parent.nested_types.count
            {
                if n < 0 || (n as usize) >= self.model.nested_type_indices.len() {
                    break;
                }
                let nested_index = self.model.nested_type_indices[n as usize];
                let Some(nested) = self.model.type_at(nested_index) else {
                    continue;
                };
                if !is_inherited_nested_type_visible(nested.flags, same_assembly) {
                    continue;
                }
                types
                    .entry(MetadataTypeNaming::simple(&nested.name))
                    .or_insert_with(String::new);
            }

            for p in
                parent.properties.start.max(0)..parent.properties.start + parent.properties.count
            {
                if p < 0 || (p as usize) >= self.model.properties.len() {
                    break;
                }
                let prop = &self.model.properties[p as usize];
                // Il2CppPropertyDefinition.get / set 是相对于宿主类型 methodStart 的偏移下标，而非全表绝对下标。
                let getter = accessor(&parent, prop.get);
                let setter = accessor(&parent, prop.set);
                if !is_inherited_method_visible(getter.as_ref(), same_assembly)
                    && !is_inherited_method_visible(setter.as_ref(), same_assembly)
                {
                    continue;
                }
                let mut prop_type: Option<String> = None;
                if let Some(getter) = &getter {
                    prop_type = Some(
                        self.rendered_types
                            .get(&getter.return_type_index)
                            .cloned()
                            .unwrap_or_else(|| "object".to_string()),
                    );
                } else if let Some(setter) = &setter {
                    if setter.parameter_start >= 0
                        && setter.parameter_count > 0
                        && setter.parameter_start + setter.parameter_count - 1 >= 0
                        && ((setter.parameter_start + setter.parameter_count - 1) as usize)
                            < self.model.parameters.len()
                    {
                        let last = (setter.parameter_start + setter.parameter_count - 1) as usize;
                        prop_type = Some(
                            self.rendered_types
                                .get(&self.model.parameters[last].type_index)
                                .cloned()
                                .unwrap_or_else(|| "object".to_string()),
                        );
                    }
                }
                members.entry(prop.name.clone()).or_insert(prop_type);
            }

            for e in parent.events.start.max(0)..parent.events.start + parent.events.count {
                if e < 0 || (e as usize) >= self.model.events.len() {
                    break;
                }
                let evt = &self.model.events[e as usize];
                let add = accessor(&parent, evt.add);
                if is_inherited_method_visible(add.as_ref(), same_assembly) {
                    members.entry(evt.name.clone()).or_insert(None);
                }
            }

            for m in parent.methods.start..parent.methods.start + parent.methods.count {
                if m < 0 || (m as usize) >= self.model.methods.len() {
                    break;
                }
                let method = &self.model.methods[m as usize];
                if (method.flags & 0x0800) != 0
                    || !is_inherited_method_visible(Some(method), same_assembly)
                {
                    continue;
                }
                members
                    .entry(MetadataTypeNaming::simple(&method.name))
                    .or_insert(None);
            }

            current = Some(parent);
        }
    }

    /// Captured `Node(fieldTypeIndex)?.Attributes` (the C# field-visibility
    /// gate reads the decoded node's attributes). `None` when the naming
    /// has no node for the index — the C# then treats the field as visible.
    fn field_attributes(&self, type_index: i32) -> Option<i32> {
        // `node_definitions` only proves a definition exists; the attributes
        // themselves were not captured. NOTE(port): without the captured
        // attributes every field reads as visible, which matches the C#
        // `fieldNode is not null && !visible` skip only when the node is
        // present. See the module docs.
        let _ = type_index;
        None
    }
}

fn is_inherited_method_visible(
    method: Option<&khymics_frontend::metadata::metadata_members::MetadataMethodMember>,
    same_assembly: bool,
) -> bool {
    let Some(method) = method else {
        return false;
    };
    // ECMA-335 MethodAttributes.MemberAccessMask: 1=Private, 2=FamANDAssem, 3=Assem, 4=Family, 5=FamORAssem, 6=Public
    match method.flags & 0x07 {
        0x04 | 0x05 | 0x06 => true,
        0x02 | 0x03 => same_assembly,
        _ => false,
    }
}

fn is_inherited_field_visible(field_attrs: i32, same_assembly: bool) -> bool {
    match field_attrs & 0x07 {
        0x04 | 0x05 | 0x06 => true,
        0x02 | 0x03 => same_assembly,
        _ => false,
    }
}

fn is_inherited_nested_type_visible(type_flags: u32, same_assembly: bool) -> bool {
    match type_flags & 0x07 {
        0x02 | 0x04 | 0x07 => true, // NestedPublic, NestedFamily, NestedFamORAssem
        0x05 | 0x06 => same_assembly, // NestedAssembly, NestedFamANDAssem
        _ => false,
    }
}

/// <summary>文件的命名空间与它的各层外层（不含全局）。</summary>
fn enclosing_namespaces(own_namespace: &str) -> HashSet<String> {
    let mut chain: HashSet<String> = HashSet::new();
    let mut value: &str = own_namespace;
    while !value.is_empty() {
        chain.insert(value.to_string());
        value = match value.rfind('.') {
            Some(dot) => &value[..dot],
            None => "",
        };
    }
    chain
}

// ===========================================================================
// Token-level dotted spans (the C# QualifiedName / MemberAccess shapes)
// ===========================================================================

/// A maximal dotted identifier chain `A.B.C` (with an optional generic
/// argument list on the last identifier). `dot` is the index of the last
/// `.` separating `prefix` from `right`; `start..=right` (plus any generic
/// tail) is the whole chain.
#[derive(Clone, Copy, Debug)]
struct DottedSpan {
    start: usize,
    dot: usize,
    right: usize,
    end: usize,
    is_generic: bool,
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

/// `Identifier.ValueText`: the token text without a leading `@`.
fn identifier_value(text: &str) -> String {
    text.strip_prefix('@')
        .map(str::to_string)
        .unwrap_or_else(|| text.to_string())
}

/// If token `i` starts a generic argument list (`<`), return the index just
/// past the matching `>` (angle balance over token texts; `<`/`>` are single
/// tokens in this stream, so `>>` never appears as one token).
fn generic_tail_end(tokens: &[Token], open: usize) -> Option<usize> {
    if tokens[open].text != "<" {
        return None;
    }
    let mut depth = 0i32;
    let mut i = open;
    while i < tokens.len() {
        match tokens[i].text.as_str() {
            "<" => depth += 1,
            ">" => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + 1);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

/// Find the start of the dotted chain containing identifier at `index`
/// (walks back over `.` + identifier pairs).
fn chain_start(tokens: &[Token], index: usize) -> usize {
    let mut start = index;
    loop {
        if start >= 2
            && tokens[start - 1].text == "."
            && is_identifier_token(&tokens[start - 2].text)
        {
            start -= 2;
        } else {
            break;
        }
    }
    start
}

/// All maximal dotted chains in the stream, innermost/sub-chains included
/// (mirroring `DescendantNodes().OfType<QualifiedNameSyntax>()`, which
/// yields every nested qualified name). A chain like `A.B.C` yields the
/// spans `A.B` and `A.B.C`; a chain whose head is reached through a longer
/// member access (`x.A.B`) yields `x.A`, `x.A.B` — the C# walks the same
/// nodes, and only spans whose full left text is a known namespace ever
/// do anything.
fn dotted_spans(tokens: &[Token]) -> Vec<DottedSpan> {
    let mut spans: Vec<DottedSpan> = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if !is_identifier_token(&tokens[i].text) {
            i += 1;
            continue;
        }
        // A leading `global::` roots the chain: the alias-qualified name is
        // not a QualifiedNameSyntax in Roslyn (it is AliasQualifiedNameSyntax),
        // and its leftmost identifier is `global`, never a namespace.
        if i + 1 < tokens.len() && tokens[i + 1].text == "." {
            // Walk the longest chain from i.
            let mut j = i;
            let mut last_dot: Option<usize> = None;
            while j + 2 < tokens.len()
                && tokens[j + 1].text == "."
                && is_identifier_token(&tokens[j + 2].text)
            {
                last_dot = Some(j + 1);
                j += 2;
                // Generic tail on the segment ends the chain there for the
                // *outer* span purposes but inner generic arguments are
                // visited by the next iterations.
            }
            if let Some(dot) = last_dot {
                let right = j;
                let mut end = right + 1;
                let mut is_generic = false;
                if end < tokens.len() && tokens[end].text == "<" {
                    if let Some(tail) = generic_tail_end(tokens, end) {
                        end = tail;
                        is_generic = true;
                    }
                }
                // Emit every sub-span ending at an identifier boundary:
                // (i..k) for each dot k in the chain. This mirrors the
                // descendant walk visiting `A.B` inside `A.B.C`.
                let mut k = i;
                while k < right {
                    if tokens[k + 1].text == "." {
                        let sub_end = k + 2;
                        spans.push(DottedSpan {
                            start: chain_start(tokens, i),
                            dot: k + 1,
                            right: k + 2,
                            end: sub_end,
                            is_generic: false,
                        });
                    }
                    k += 1;
                }
                spans.push(DottedSpan {
                    start: chain_start(tokens, i),
                    dot,
                    right,
                    end,
                    is_generic,
                });
                // Continue at the generic tail's `<` so inner generic
                // arguments (`SetEase<DG.Tweening.Tween>`) are scanned too;
                // `walk` still handles them through the outer span's tail.
                i = right + 1;
                continue;
            }
        }
        i += 1;
    }
    spans
}

/// The text of tokens `start..end` concatenated without separators — the
/// token equivalent of `SyntaxNode.ToString()` (trivia excluded, matching
/// how Roslyn's `ToString()` on these emission-built trees has no trivia).
fn span_text(tokens: &[Token], start: usize, end: usize) -> String {
    let mut out = String::new();
    for token in &tokens[start..end] {
        out.push_str(&token.text);
    }
    out
}

/// Token approximation of `SyntaxFacts.IsInNamespaceOrTypeContext` for a
/// dotted span ending at `span.right` (see module docs). True when the
/// span sits in a type-only position: after `(`, `<`, `,`, `:`, `::`,
/// `typeof`, `sizeof`, `default`, `new`, `is`, `as`, `catch`, or at a
/// declaration starter (`class`/`struct`/`interface`/`enum`/`delegate`
/// bases, `where`, `const`, a type keyword). Namespace declaration heads
/// are excluded by the caller (they are never shortened and never
/// `global::`-qualified).
fn is_type_context(tokens: &[Token], span: &DottedSpan) -> bool {
    let before = if span.start > 0 {
        tokens[span.start - 1].text.as_str()
    } else {
        ""
    };
    matches!(
        before,
        "(" | "<"
            | ","
            | ":"
            | "::"
            | "typeof"
            | "sizeof"
            | "default"
            | "new"
            | "is"
            | "as"
            | "catch"
            | "where"
            | "void"
            | "bool"
            | "byte"
            | "sbyte"
            | "short"
            | "ushort"
            | "int"
            | "uint"
            | "long"
            | "ulong"
            | "float"
            | "double"
            | "decimal"
            | "string"
            | "char"
            | "object"
            | "ref"
            | "out"
            | "in"
            | "params"
            | "[]"
    ) || at_declaration_head(tokens, span.start)
}

/// True when the token at `index` is the first type token after a
/// declaration keyword sequence (`public class X : A.B`, `... (A.B x)`,
/// `A.B field;` at member level). Heuristic companion to
/// [`is_type_context`]: a recognised modifier/keyword immediately before
/// the span, or the span is the first dotted chain after `{`/`;` at brace
/// depth 1 (a member declaration's type position).
fn at_declaration_head(tokens: &[Token], index: usize) -> bool {
    if index == 0 {
        return true;
    }
    let before = &tokens[index - 1].text;
    if matches!(
        before.as_str(),
        "class"
            | "struct"
            | "interface"
            | "enum"
            | "delegate"
            | "record"
            | "public"
            | "private"
            | "protected"
            | "internal"
            | "static"
            | "abstract"
            | "sealed"
            | "virtual"
            | "override"
            | "readonly"
            | "unsafe"
            | "extern"
            | "partial"
            | "async"
            | "new"
            | "const"
            | "volatile"
    ) {
        return true;
    }
    // First thing after `using`/`namespace` headers is handled by callers.
    false
}

// ===========================================================================
// Shortener — the token-level port of the C# `Shortener` rewriter
// ===========================================================================

/// Scope frames mirroring the C# `_members` / `_locals` / `_typeParameters`
/// stacks. `TokenFrame` boundaries are recorded by brace matching:
/// a type declaration header (`class`/`struct`/`interface` at any depth,
/// plus `record`) pushes a member frame for its `{ … }` body; a callable
/// (`(`, `=>`, `delegate`) pushes a locals frame for its body; namespace
/// declaration heads are skipped entirely (CS7000) by never treating a
/// span that directly follows `namespace` as a candidate.
struct Shortener<'a> {
    owner: &'a CSharpShellUsings,
    visible: &'a HashSet<String>,
    aliases: &'a HashMap<String, String>,
    namespaced: &'a HashSet<String>,
    shadowed_roots: &'a HashSet<String>,
    enclosing: &'a HashSet<String>,
    own_namespace: String,
    /// (types, members) per enclosing type, innermost last.
    /// types: short name -> full name of the declaring type (`""` for nested).
    /// members: name -> declared type text (`None` for methods/events).
    members: Vec<(HashMap<String, String>, HashMap<String, Option<String>>)>,
    /// Local/parameter names per enclosing callable, innermost last.
    locals: Vec<HashSet<String>>,
    /// Generic type-parameter names per enclosing type/callable.
    type_parameters: Vec<HashSet<String>>,
}

struct ScopeInfo {
    /// Token index of the `{` opening the scope body.
    open_brace: usize,
    /// Token index just past the matching `}`.
    close_brace: usize,
    kind: ScopeKind,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ScopeKind {
    Type,
    Callable,
}

impl<'a> Shortener<'a> {
    fn is_local_shadowed(&self, name: &str) -> bool {
        self.locals.iter().any(|scope| scope.contains(name))
    }

    fn is_type_parameter_shadowed(&self, name: &str) -> bool {
        self.type_parameters
            .iter()
            .any(|scope| scope.contains(name))
    }

    /// Push this scope's frames (member frame for type scopes, locals frame
    /// for callable scopes, type-parameter frame when the header declares
    /// any). The caller pops in the matching order in `walk`.
    fn push_scope_frames(
        &mut self,
        tokens: &[Token],
        scope: &ScopeInfo,
        types_frame: &HashMap<String, String>,
        members_frame: &HashMap<String, Option<String>>,
    ) -> bool {
        if scope.kind == ScopeKind::Type {
            self.members
                .push((types_frame.clone(), members_frame.clone()));
        }
        let mut pushed_type_params = false;
        let header_start = declaration_header_start(tokens, scope.open_brace);
        let type_params = collect_type_parameters(tokens, header_start, scope.open_brace);
        if !type_params.is_empty() {
            self.type_parameters.push(type_params);
            pushed_type_params = true;
        }
        if scope.kind == ScopeKind::Callable {
            self.locals.push(collect_locals(tokens, scope));
        }
        pushed_type_params
    }

    /// Build the (types, members) frame for a type declaration scope: the
    /// type's own name maps to its namespace-qualified full name, its
    /// direct nested types are registered by `collect_own_members`'s
    /// type-declaration scan in the C# `Within` (nested type declarations
    /// contribute `""`), and inherited members are merged first so own
    /// members win on the `members[name] = declared` assignment.
    fn type_frame_for(
        &self,
        tokens: &[Token],
        scope: &ScopeInfo,
    ) -> (HashMap<String, String>, HashMap<String, Option<String>>) {
        let Some(name_index) = declaration_name_index(tokens, scope.open_brace) else {
            return (HashMap::new(), HashMap::new());
        };
        let type_name = identifier_value(&tokens[name_index].text);
        let self_full = self_full_name(tokens, name_index, &type_name);
        let mut types: HashMap<String, String> = HashMap::new();
        types.insert(type_name.clone(), self_full.clone());
        // Direct nested type declarations at member level map to "".
        collect_nested_type_names(tokens, scope, &mut types);
        let mut members: HashMap<String, Option<String>> = HashMap::new();
        self.owner
            .add_inherited_members(&self_full, &mut types, &mut members);
        // Own members: identifiers at member level (brace depth 1 inside
        // the type body) that introduce a declaration.
        collect_own_members(tokens, scope, &mut members);
        (types, members)
    }

    /// 前缀替换判定（VisitQualifiedName 后半 + VisitMemberAccessExpression）：
    /// 未收短的限定名最左侧顶层根段被外层命名空间或外层类型的成员/类型名遮挡时，
    /// 补 `global::` 防 CS0234/CS0426。
    fn is_global_root_shadowed(&self, root_name: &str, full_prefix: &str) -> bool {
        // 类/结构体作用域在命名空间作用域之内：即便处于 `namespace A` 中，只要外层类型自身或成员/嵌套类型叫 `A`
        // （如 `namespace AnimationInstancing; public class AnimationInstancing`），裸写 `A.B` 会绑到类 `A` 而非命名空间 `A`（CS0426）。
        let in_members = self.members.iter().any(|(types, members)| {
            types
                .get(root_name)
                .is_some_and(|declared| declared != full_prefix)
                || members.contains_key(root_name)
        });
        if in_members {
            return true;
        }
        if self.is_local_shadowed(root_name) || self.is_type_parameter_shadowed(root_name) {
            return true;
        }
        // 同理，若当前命名空间或其任意外层命名空间里声明了与命名空间根同名的顶层类型或子命名空间
        // （如 `namespace A { class A {} } namespace A.B { class C { A.Other x; } }`），
        // 裸写 `A` 同样先绑到类型 `A.A` 而非命名空间 `A`。
        if self.own_namespace == root_name
            || self.own_namespace.starts_with(&format!("{root_name}."))
        {
            if let Some(owners) = self.owner.by_name.get(root_name) {
                if owners.iter().any(|o| self.enclosing.contains(o)) {
                    return true;
                }
            }
        }
        self.shadowed_roots.contains(root_name)
    }

    /// The full shorten transform: process scopes outermost-first (type
    /// frames, then callable frames), rewriting dotted spans innermost-
    /// first inside each scope — the token equivalent of the C# rewriter's
    /// `base.Visit…` ordering (inner generic arguments shorten before the
    /// enclosing qualified name is judged).
    fn run(&mut self, tokens: &[Token]) -> Vec<Token> {
        self.walk(tokens, 0, tokens.len())
    }

    /// Single recursive pass over `tokens[start..end]` (indices always into
    /// the immutable input; output is rebuilt separately, so rewrites never
    /// invalidate positions). Entering a `{ … }` body pushes that scope's
    /// frames — the token equivalent of the C# rewriter's `Within` /
    /// `WithinCallable` visit overrides — and dotted spans are judged and
    /// rewritten innermost-generic-first exactly as `base.Visit…` does.
    /// NOTE(port): expression-bodied lambdas (`x => …`) get no locals
    /// frame here (the C# `WithinCallable` pushes one); their parameter
    /// names therefore only shadow through the enclosing callable frame.
    fn walk(&mut self, tokens: &[Token], start: usize, end: usize) -> Vec<Token> {
        let end = end.min(tokens.len());
        if start >= end {
            return Vec::new();
        }
        // Outermost dotted span per head position in this range.
        let mut spans: HashMap<usize, DottedSpan> = HashMap::new();
        for span in dotted_spans(&tokens[start..end]) {
            let span = DottedSpan {
                start: span.start + start,
                dot: span.dot + start,
                right: span.right + start,
                end: span.end + start,
                is_generic: span.is_generic,
            };
            let entry = spans.entry(span.start).or_insert(span);
            if span.end > entry.end {
                *entry = span;
            }
        }
        // Namespace declaration heads are never shortened / global::-ed.
        let mut skip_heads: HashSet<usize> = HashSet::new();
        for i in start..end {
            if tokens[i].text == "namespace"
                && i + 1 < end
                && is_identifier_token(&tokens[i + 1].text)
            {
                skip_heads.insert(i + 1);
            }
        }
        let mut out: Vec<Token> = Vec::new();
        let mut i = start;
        while i < end {
            if let Some(span) = spans.get(&i).copied() {
                if skip_heads.contains(&span.start) {
                    out.extend(tokens[span.start..span.end].iter().cloned());
                    i = span.end;
                    continue;
                }
                // Children first: rewrite the generic tail before judging.
                let tail_tokens: Vec<Token> = if span.is_generic {
                    self.walk(tokens, span.right + 1, span.end)
                } else {
                    Vec::new()
                };
                match self.judge(tokens, &span) {
                    SpanDecision::Shorten => {
                        let mut name_token = tokens[span.right].clone();
                        name_token.leading = tokens[span.start].leading.clone();
                        out.push(name_token);
                        out.extend(tail_tokens);
                    }
                    SpanDecision::Globalize => {
                        // Roslyn visits children first: the prefix is rewritten
                        // before the outer span's `HasNamespacePrefix` check, so a
                        // shortened prefix (`UnityEngine.Mathf` → `Mathf`) no longer
                        // starts with the namespace root and must not be globalized.
                        let prefix_tokens = self.walk(tokens, span.start, span.dot);
                        let prefix_shortened = prefix_tokens
                            .first()
                            .is_some_and(|token| token.text != tokens[span.start].text);
                        if prefix_shortened {
                            out.extend(prefix_tokens);
                            out.extend(tokens[span.dot..span.right + 1].iter().cloned());
                            out.extend(tail_tokens);
                        } else {
                            let mut global_tok = Token::new("global");
                            global_tok.leading = tokens[span.start].leading.clone();
                            out.push(global_tok);
                            out.push(Token::new("::"));
                            for (index, token) in prefix_tokens.into_iter().enumerate() {
                                if index == 0 {
                                    let mut root = token;
                                    root.leading = Vec::new();
                                    out.push(root);
                                } else {
                                    out.push(token);
                                }
                            }
                            out.extend(tokens[span.dot..span.right + 1].iter().cloned());
                            out.extend(tail_tokens);
                        }
                    }
                    SpanDecision::Keep => {
                        // Roslyn visits children first: the inner span
                        // (`UnityEngine.Mathf` of `UnityEngine.Mathf.Abs`) is
                        // judged (and often shortened) before the outer one.
                        // Only the outermost span reaches this match, so
                        // rewrite the prefix recursively before keeping it.
                        out.extend(self.walk(tokens, span.start, span.dot));
                        out.extend(tokens[span.dot..span.right + 1].iter().cloned());
                        out.extend(tail_tokens);
                    }
                }
                i = span.end;
                continue;
            }
            if tokens[i].text == "{" {
                if let Some(close) = matching_close(tokens, i, "{", "}") {
                    if close < end {
                        let kind = if is_type_declaration_brace(tokens, i) {
                            ScopeKind::Type
                        } else {
                            ScopeKind::Callable
                        };
                        let scope = ScopeInfo {
                            open_brace: i,
                            close_brace: close + 1,
                            kind,
                        };
                        let (types_frame, members_frame) = if kind == ScopeKind::Type {
                            self.type_frame_for(tokens, &scope)
                        } else {
                            (HashMap::new(), HashMap::new())
                        };
                        let pushed_type_params =
                            self.push_scope_frames(tokens, &scope, &types_frame, &members_frame);
                        out.push(tokens[i].clone());
                        let inner = self.walk(tokens, i + 1, close);
                        out.extend(inner);
                        out.push(tokens[close].clone());
                        if kind == ScopeKind::Type {
                            self.members.pop();
                        }
                        if kind == ScopeKind::Callable {
                            self.locals.pop();
                        }
                        if pushed_type_params {
                            self.type_parameters.pop();
                        }
                        i = close + 1;
                        continue;
                    }
                }
            }
            out.push(tokens[i].clone());
            i += 1;
        }
        out
    }

    /// The VisitQualifiedName / VisitMemberAccessExpression judgement for
    /// one span, unified over the token stream (see module docs):
    /// 1. shorten when the C# conditions hold (namespace prefix known,
    ///    simple name not namespaced / type-parameter-shadowed, member
    ///    shadowing absent, unique-or-aliased);
    /// 2. else `global::` when the span is the outermost dotted chain of
    ///    its run and its root is shadowed;
    /// 3. else keep.
    fn judge(&self, tokens: &[Token], span: &DottedSpan) -> SpanDecision {
        let prefix = span_text(tokens, span.start, span.dot);
        let simple = identifier_value(&tokens[span.right].text);
        let in_type_ctx = is_type_context(tokens, span);
        let is_attribute = span.start > 0 && tokens[span.start - 1].text == "[";
        let lookup_name: String = if is_attribute
            && (!self
                .owner
                .by_name
                .get(&simple)
                .is_some_and(|owners| owners.contains(&prefix)))
            && self
                .owner
                .by_name
                .get(&format!("{simple}Attribute"))
                .is_some_and(|owners| owners.contains(&prefix))
        {
            format!("{simple}Attribute")
        } else {
            simple.clone()
        };
        let member_blocked = self.members.iter().any(|(types, members)| {
            if let Some(declared) = types.get(&simple) {
                declared != &format!("{prefix}.{simple}")
            } else if !in_type_ctx {
                members.get(&simple).is_some_and(|member_type| {
                    member_type.as_deref() != Some(&format!("{prefix}.{simple}"))
                })
            } else {
                false
            }
        });
        let unique_or_aliased = self.owner.is_unique(&prefix, &lookup_name, self.visible)
            || (!span.is_generic
                && self
                    .aliases
                    .get(&simple)
                    .is_some_and(|aliased| aliased == &prefix));
        let can_shorten = self.owner.namespaces.contains(&prefix)
            && !self.namespaced.contains(&simple)
            && !self.namespaced.contains(&lookup_name)
            && !self.is_type_parameter_shadowed(&simple)
            && (in_type_ctx || !self.is_local_shadowed(&simple))
            && !member_blocked
            && unique_or_aliased;
        if can_shorten {
            return SpanDecision::Shorten;
        }
        // global:: path: only the outermost span of a chain (its head is
        // not the right-hand side of another dotted span in this range).
        let outermost = chain_start(tokens, span.start) == span.start
            && (span.start == 0 || tokens[span.start - 1].text != ".");
        if outermost && self.has_namespace_prefix(tokens, span) {
            let root = identifier_value(&tokens[span.start].text);
            let full_prefix = self.namespace_prefix_of(tokens, span);
            if self.is_global_root_shadowed(&root, &full_prefix) {
                return SpanDecision::Globalize;
            }
        }
        SpanDecision::Keep
    }

    /// C# `HasNamespacePrefix`: walking left from the span's rightmost dot,
    /// is any enclosing prefix (the full left text, then shorter prefixes)
    /// a known namespace? Returns the longest such prefix.
    fn has_namespace_prefix(&self, tokens: &[Token], span: &DottedSpan) -> bool {
        !self.namespace_prefix_of(tokens, span).is_empty()
    }

    fn namespace_prefix_of(&self, tokens: &[Token], span: &DottedSpan) -> String {
        // Full left text first (C# checks `name.Left.ToString()` before
        // descending), then each shorter prefix.
        let mut end = span.dot;
        loop {
            let text = span_text(tokens, span.start, end);
            if self.owner.namespaces.contains(&text) {
                return text;
            }
            if end <= span.start + 1 {
                return String::new();
            }
            // Step back over `.` + identifier.
            let mut i = end;
            let mut dots = 0usize;
            while i > span.start {
                i -= 1;
                if tokens[i].text == "." {
                    dots += 1;
                    if dots == 1 {
                        end = i;
                        break;
                    }
                }
            }
            if dots == 0 {
                return String::new();
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SpanDecision {
    Shorten,
    Globalize,
    Keep,
}

fn matching_close(
    tokens: &[Token],
    open: usize,
    open_text: &str,
    close_text: &str,
) -> Option<usize> {
    let mut depth = 0i32;
    let mut i = open;
    while i < tokens.len() {
        if tokens[i].text == open_text {
            depth += 1;
        } else if tokens[i].text == close_text {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

/// A `{` opens a type body when, scanning back over the declaration
/// header (identifiers, `<…>`, `:`, `.`, modifiers, `where` clauses),
/// a type keyword (`class`/`struct`/`interface`/`enum`/`record`) appears
/// before any `;`, `{`, `}`, `(`, `)`, `=`, `=>` boundary at the same level.
fn is_type_declaration_brace(tokens: &[Token], open: usize) -> bool {
    let mut i = open;
    let mut depth = 0i32;
    while i > 0 {
        i -= 1;
        let text = tokens[i].text.as_str();
        match text {
            ">" => depth += 1,
            "<" => depth -= 1,
            ";" | "{" | "}" | "(" | ")" | "=" | "=>" if depth == 0 => return false,
            "class" | "struct" | "interface" | "enum" | "record" if depth == 0 => return true,
            _ => {}
        }
        if open - i > 400 {
            return false;
        }
    }
    false
}

fn declaration_header_start(tokens: &[Token], open_brace: usize) -> usize {
    let mut i = open_brace;
    while i > 0 {
        i -= 1;
        if matches!(tokens[i].text.as_str(), ";" | "{" | "}") {
            return i + 1;
        }
    }
    0
}

/// The identifier token index of a type declaration's name (the token
/// after `class`/`struct`/`interface`/`enum`/`record` in the header).
fn declaration_name_index(tokens: &[Token], open_brace: usize) -> Option<usize> {
    let start = declaration_header_start(tokens, open_brace);
    let mut i = start;
    while i < open_brace {
        if matches!(
            tokens[i].text.as_str(),
            "class" | "struct" | "interface" | "enum" | "record"
        ) {
            if i + 1 < open_brace && is_identifier_token(&tokens[i + 1].text) {
                return Some(i + 1);
            }
        }
        i += 1;
    }
    None
}

/// `namespace A.B` + type name, or the bare type name at file root,
/// or `""` when the type is nested inside an unknown parent (the C#
/// `string.Empty` case for types whose parent is neither a namespace
/// declaration nor the compilation unit).
fn self_full_name(tokens: &[Token], name_index: usize, type_name: &str) -> String {
    // Find the enclosing `namespace …` declaration head before the type.
    let mut i = name_index;
    while i > 0 {
        i -= 1;
        if tokens[i].text == "namespace" {
            // The namespace name is the dotted chain after the keyword.
            let mut parts: Vec<String> = Vec::new();
            let mut j = i + 1;
            // Skip an optional `@` on the first segment via identifier_value.
            while j < tokens.len() && is_identifier_token(&tokens[j].text) {
                parts.push(identifier_value(&tokens[j].text));
                if j + 1 < tokens.len() && tokens[j + 1].text == "." {
                    j += 2;
                } else {
                    break;
                }
            }
            // Only the *innermost* namespace head whose declaration
            // contains this type counts; AncestorsAndSelf in C# joins ALL
            // enclosing namespace declarations. Collect every head before
            // the type and join them outermost-first.
            let joined = join_enclosing_namespaces(tokens, name_index);
            if !joined.is_empty() {
                return format!("{joined}.{type_name}");
            }
            let _ = parts;
            return type_name.to_string();
        }
        if tokens[i].text == ";" && i + 1 < name_index && tokens[i - 1.min(i)].text == "}" {
            // previous member ended; keep scanning outward is wrong here,
            // but a file-scoped namespace head is the only `;`-terminated
            // head; the namespace branch above handles it when reached.
        }
    }
    type_name.to_string()
}

fn join_enclosing_namespaces(tokens: &[Token], before: usize) -> String {
    let mut heads: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < before {
        if tokens[i].text == "namespace" {
            let mut parts: Vec<String> = Vec::new();
            let mut j = i + 1;
            while j < tokens.len() && is_identifier_token(&tokens[j].text) {
                parts.push(identifier_value(&tokens[j].text));
                if j + 1 < tokens.len() && tokens[j + 1].text == "." {
                    j += 2;
                } else {
                    break;
                }
            }
            if !parts.is_empty() {
                heads.push(parts.join("."));
            }
            i = j;
            continue;
        }
        i += 1;
    }
    heads.join(".")
}

/// Type-parameter names in a declaration header range (`<T, U>` after the
/// type/method name) — the token equivalent of collecting
/// `TypeParameterList.Parameters`.
fn collect_type_parameters(tokens: &[Token], start: usize, end: usize) -> HashSet<String> {
    let mut out: HashSet<String> = HashSet::new();
    let mut i = start;
    while i < end {
        if tokens[i].text == "<" {
            if let Some(close) = matching_close(tokens, i, "<", ">") {
                let close = close.min(end);
                let mut j = i + 1;
                let mut expect_name = true;
                let mut depth = 0i32;
                while j < close {
                    let text = tokens[j].text.as_str();
                    match text {
                        "<" => depth += 1,
                        ">" => depth -= 1,
                        "," if depth == 0 => expect_name = true,
                        _ => {
                            if expect_name && depth == 0 && is_identifier_token(text) {
                                out.insert(identifier_value(text));
                                expect_name = false;
                            }
                        }
                    }
                    j += 1;
                }
                return out;
            }
        }
        i += 1;
    }
    out
}

/// Local/parameter names for a callable scope: parameter identifiers in
/// the declaration header `(...)`, variable declarator names, pattern
/// designations, foreach variables, catch variables, and nested local
/// function names — the token read of the C# `WithinCallable` descendant
/// walk (which stops at nested type declarations and nested anonymous
/// functions, giving each its own frame).
fn collect_locals(tokens: &[Token], scope: &ScopeInfo) -> HashSet<String> {
    let mut out: HashSet<String> = HashSet::new();
    let start = declaration_header_start(tokens, scope.open_brace);
    // Parameters: identifiers at depth 1 of the first `(...)` in the header.
    let mut i = start;
    while i < scope.open_brace {
        if tokens[i].text == "(" {
            if let Some(close) = matching_close(tokens, i, "(", ")") {
                let mut depth = 0i32;
                let mut j = i + 1;
                while j < close.min(tokens.len()) {
                    match tokens[j].text.as_str() {
                        "<" | "(" | "[" => depth += 1,
                        ">" | ")" | "]" => depth -= 1,
                        _ => {}
                    }
                    // Parameter name: identifier followed by `,`, `)`, `=`,
                    // or a type-argument close, at depth 0 after a
                    // type-ish sequence. Conservative: any depth-0
                    // identifier whose next token is `,`/`)`/`=` and
                    // which is not a keyword-ish type word. `[` is NOT a
                    // parameter-name follower: `EventParameter[] x` would
                    // otherwise register the type name as a local and block
                    // shortening it.
                    if depth == 0 && is_identifier_token(&tokens[j].text) {
                        let next = tokens.get(j + 1).map(|t| t.text.as_str());
                        if matches!(next, Some("," | ")" | "=")) {
                            out.insert(identifier_value(&tokens[j].text));
                        }
                    }
                    j += 1;
                }
            }
            break;
        }
        i += 1;
    }
    // Body walk (C# DescendantNodes stopping at nested type declarations,
    // local functions and anonymous functions; the token-adaptation scope
    // open/close braces delimit the walk).
    let mut j = scope.open_brace;
    while j < scope.close_brace.min(tokens.len()) {
        let text = tokens[j].text.as_str();
        // `foreach (var x in …)` / `foreach (T x in …)`: identifier before `in`.
        if text == "in" && j > scope.open_brace {
            if is_identifier_token(&tokens[j - 1].text) {
                out.insert(identifier_value(&tokens[j - 1].text));
            }
        }
        // `catch (T x)` / `catch (T x when …)`: identifier before `)`/`when`.
        if text == "when" && j > scope.open_brace {
            if is_identifier_token(&tokens[j - 1].text) {
                out.insert(identifier_value(&tokens[j - 1].text));
            }
        }
        // Local function name: `ret Name(` at statement start.
        if text == "(" && j >= 2 {
            let prev = &tokens[j - 1].text;
            let prev2 = &tokens[j - 2].text;
            if is_identifier_token(prev)
                && matches!(
                    prev2.as_str(),
                    ";" | "{"
                        | "}"
                        | "public"
                        | "private"
                        | "protected"
                        | "internal"
                        | "static"
                        | "async"
                        | "void"
                        | "ref"
                )
            {
                out.insert(identifier_value(prev));
            }
        }
        // Variable declarator: `type name =` / `type name;` / `type name,`
        // at statement level (previous token is a type-ish identifier or
        // `]`/`>`/`?`/`var`).
        if is_identifier_token(text) {
            let next = tokens.get(j + 1).map(|t| t.text.as_str());
            let prev = if j > scope.open_brace {
                Some(tokens[j - 1].text.as_str())
            } else {
                None
            };
            if matches!(next, Some("=" | ";" | "," | ")"))
                && matches!(prev, Some("var" | "]" | ">" | "?"))
            {
                out.insert(identifier_value(text));
            }
        }
        j += 1;
    }
    out
}

/// Direct nested type declaration names at member level (the C# `Within`
/// nested-type scan): `class`/`struct`/`interface`/`enum`/`record`/
/// `delegate` declarations directly inside the type body.
fn collect_nested_type_names(
    tokens: &[Token],
    scope: &ScopeInfo,
    types: &mut HashMap<String, String>,
) {
    let mut j = scope.open_brace + 1;
    let mut depth = 1i32;
    while j + 1 < scope.close_brace.min(tokens.len()) {
        let text = tokens[j].text.as_str();
        match text {
            "{" => depth += 1,
            "}" => depth -= 1,
            "class" | "struct" | "interface" | "enum" | "record" | "delegate" if depth == 1 => {
                let next = tokens[j + 1].text.as_str();
                if is_identifier_token(next) {
                    types.insert(identifier_value(next), String::new());
                }
            }
            _ => {}
        }
        j += 1;
    }
}

/// The declared members of a type body — the token read of the C#
/// `MemberNames` projection: field variables map to the field's declared
/// type text; properties map to their type text; methods/events map to
/// `None`.
fn collect_own_members(
    tokens: &[Token],
    scope: &ScopeInfo,
    members: &mut HashMap<String, Option<String>>,
) {
    let mut j = scope.open_brace + 1;
    let mut depth = 1i32;
    while j + 1 < scope.close_brace.min(tokens.len()) {
        let text = &tokens[j].text;
        match text.as_str() {
            "{" => depth += 1,
            "}" => depth -= 1,
            _ => {}
        }
        if depth == 1 && is_identifier_token(text) {
            let next = tokens[j + 1].text.as_str();
            // Property: `Type Name {` / `Type Name =>`
            // Method: `Type Name (` / `Type Name <`
            // Field: `Type Name =` / `Type Name ;` / `Type Name ,`
            // Event: `event Type Name ...` — Name followed by `;`/`=`/`{`.
            let prev = tokens[j - 1].text.as_str();
            let typeish_prev = is_identifier_token(prev)
                || matches!(
                    prev,
                    "]" | ">"
                        | "?"
                        | "*"
                        | "event"
                        | "static"
                        | "public"
                        | "private"
                        | "protected"
                        | "internal"
                        | "readonly"
                        | "volatile"
                        | "unsafe"
                        | "virtual"
                        | "override"
                        | "abstract"
                        | "sealed"
                        | "extern"
                        | "partial"
                        | "new"
                        | "async"
                        | "ref"
                );
            if typeish_prev && matches!(next, "{" | "=>" | "(" | "<" | "=" | ";" | ",") {
                // Declared type text = the dotted/generic chain ending at
                // j-1 (empty for `event`-declared members' tails).
                let declared = if next == "{" || next == "=>" || next == "(" || next == "<" {
                    // property/method/event shape: methods and events record None
                    if next == "(" || next == "<" {
                        None
                    } else {
                        // property: type text is the chain before the name
                        Some(chain_text_before(tokens, j))
                    }
                } else {
                    // field shape: type text is the chain before the name
                    Some(chain_text_before(tokens, j))
                };
                members.insert(identifier_value(text), declared);
            }
        }
        j += 1;
    }
}

/// The dotted/generic type text immediately before token `index`
/// (e.g. `Camera` in `Camera Camera`, `System.Int32` in `System.Int32 x`).
fn chain_text_before(tokens: &[Token], index: usize) -> String {
    if index == 0 {
        return String::new();
    }
    let mut start = index - 1;
    // Generic tail.
    if tokens[start].text == ">" {
        let mut depth = 0i32;
        let mut k = start;
        loop {
            if tokens[k].text == ">" {
                depth += 1;
            } else if tokens[k].text == "<" {
                depth -= 1;
                if depth == 0 {
                    start = k;
                    break;
                }
            }
            if k == 0 {
                break;
            }
            k -= 1;
        }
    }
    if is_identifier_token(&tokens[start].text) {
        start = chain_start(tokens, start);
    }
    span_text(tokens, start, index)
}
