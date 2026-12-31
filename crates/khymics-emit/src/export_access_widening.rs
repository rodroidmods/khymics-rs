//! Port of `Khymics.Decompiler/Emit/ExportAccessWidening.cs` (745 lines).
//!
//! **Not-mappable core (evidence):** the C# class is a façade over a live
//! Roslyn `CSharpCompilation` built from the exported `.cs` files on disk
//! (`CSharpCompilation.Create(...).GetDiagnostics()`, `SemanticModel`
//! symbol binding, `compilation.ContainsSyntaxTree`, `ReplaceNodes`).
//! None of those surfaces exist in the Rust workspace: there is no Roslyn
//! compilation (it lives in the `.NET` sidecar, which re-parses the token
//! stream), and the exported text files are the sidecar's domain. Following
//! the precedent of `target_symbol_catalog.rs` /
//! `semantic_name_simplifier.rs`, this port therefore has two halves:
//!
//! - The **decision core** ([`AccessWideningPlan`]): the C# `Plan` nested
//!   class ported 1:1 over plain symbol descriptors ([`WidenSymbol`]) that
//!   the caller (sidecar) pre-resolves from the diagnostic's bound symbols —
//!   diagnostic-id classification, `AddMember`/`AddHierarchy`/`AddType`/
//!   `AddContaining`, override-chain collection, signature widening
//!   (`NoteSignature`/`NoteTypes`), and the Unity-serialization /
//!   cross-assembly-virtual guards, all field-for-field.
//! - The **token transforms** ([`with_access_tokens`], [`without_access`],
//!   [`without_readonly`], [`with_setter`], [`without_readonly_struct`]):
//!   the C# `Public`/`Internal`/`ProtectedInternal`/`WithoutAccess`/
//!   `WithoutReadOnly`/`WithSetter`/`WithoutReadOnlyStruct` token edits,
//!   ported over `khymics_cst::TokenStream` modifier runs at a member
//!   span (the sidecar re-parses and normalizes whitespace, so modifier
//!   trivia differences are unobservable).
//!
//! The `Apply(directory, references, companions)` disk loop and
//! `PlatformReferences()` (`TRUSTED_PLATFORM_ASSEMBLIES`) have no Rust
//! equivalent as compilation entry points; [`platform_reference_paths`]
//! ports their pure filter logic over a caller-supplied TPA string, and
//! [`AccessWidening::apply_to_stream`] is the per-stream equivalent of one
//! `Apply` round's `ReplaceNodes` step. Wiring the multi-round
//! compile→diagnose→edit loop is the sidecar's job (see module docs of
//! `target_symbol_catalog.rs`).

use std::collections::{HashMap, HashSet};

use khymics_cst::{Token, TokenStream};

// ---------------------------------------------------------------------------
// Roslyn `Accessibility` mirror (subset the C# switches on).
// ---------------------------------------------------------------------------

/// C# `Microsoft.CodeAnalysis.Accessibility`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Accessibility {
    NotApplicable,
    Private,
    ProtectedAndInternal,
    Protected,
    Internal,
    ProtectedOrInternal,
    Public,
}

// ---------------------------------------------------------------------------
// Plain symbol descriptors standing in for Roslyn symbols.
// ---------------------------------------------------------------------------

/// C# symbol flavor the plan switches on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WidenSymbolKind {
    Method,
    Property,
    Field,
    Event,
    NamedType,
    /// Accessor method (`IMethodSymbol` with `AssociatedSymbol` set).
    Accessor,
}

/// Method kind subset (`IMethodSymbol.MethodKind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidenMethodKind {
    Ordinary,
    Constructor,
    Conversion,
    UserDefinedOperator,
    ExplicitInterfaceImplementation,
    Other,
}

/// A resolved symbol (C# `ISymbol` after `Bound`/`GetDeclaredSymbol`).
/// Identity is `key` (the `OriginalDefinition` identity the C# `HashSet`s
/// deduplicate on).
#[derive(Clone, Debug)]
pub struct WidenSymbol {
    pub key: String,
    pub kind: WidenSymbolKind,
    pub method_kind: WidenMethodKind,
    pub name: String,
    pub declared_accessibility: Accessibility,
    /// `DeclaringSyntaxReferences` non-empty.
    pub has_declaring_syntax: bool,
    /// `ContainingAssembly.Equals(compilation.Assembly)`.
    pub in_own_assembly: bool,
    // hierarchy facts
    pub is_override: bool,
    pub is_virtual: bool,
    pub is_abstract: bool,
    pub is_static: bool,
    pub is_const: bool,
    pub is_sealed: bool,
    /// `ExplicitInterfaceImplementations` non-empty / explicit impl kind.
    pub is_explicit_interface: bool,
    /// For accessors: the associated property's key.
    pub associated_key: Option<String>,
    /// For accessors: getter vs setter (`prop.GetMethod/SetMethod` identity).
    pub is_getter: bool,
    pub is_setter: bool,
    /// The symbol this one overrides (`OverriddenMethod/Property/Event`),
    /// by key; `Root()` walks this chain.
    pub overridden_key: Option<String>,
    // field facts
    pub field_is_readonly: bool,
    // property facts
    pub property_has_setter: bool,
    pub property_has_getter: bool,
    /// Accessor-list bodies all null (auto-property shape, `Edits` check).
    pub property_is_auto_shape: bool,
    // containing-type facts
    pub containing_type_key: Option<String>,
    pub containing_type_accessibility: Accessibility,
    pub containing_type_is_sealed: bool,
    /// Containing type `{ IsValueType: true, IsReadOnly: true }`.
    pub owner_is_readonly_value_struct: bool,
    /// Own attribute class simple names (e.g. `SerializeField`).
    pub attribute_class_names: Vec<String>,
    /// Containing type's attribute class simple names.
    pub owner_attribute_class_names: Vec<String>,
    /// Base-type chain of the containing type, innermost first:
    /// `(name, namespace_display)` — the Unity-serialization ancestry check.
    pub owner_base_chain: Vec<(String, Option<String>)>,
    /// Containing type's `BaseType` is an error type.
    pub owner_base_is_error: bool,
    /// Declared base-list type texts when the base type is unresolved.
    pub owner_base_syntax_texts: Vec<String>,
    // signature-type graph (for `NoteTypes`), keyed by type key in the
    // plan's type table.
    pub signature_type_key: Option<String>,
}

impl WidenSymbol {
    /// Minimal constructor; callers fill the fact fields they know
    /// (defaults reproduce the C# `null`/false facts).
    pub fn new(key: impl Into<String>, kind: WidenSymbolKind, name: impl Into<String>) -> Self {
        Self {
            key: key.into(),
            kind,
            method_kind: WidenMethodKind::Other,
            name: name.into(),
            declared_accessibility: Accessibility::NotApplicable,
            has_declaring_syntax: true,
            in_own_assembly: true,
            is_override: false,
            is_virtual: false,
            is_abstract: false,
            is_static: false,
            is_const: false,
            is_sealed: false,
            is_explicit_interface: false,
            associated_key: None,
            is_getter: false,
            is_setter: false,
            overridden_key: None,
            field_is_readonly: false,
            property_has_setter: false,
            property_has_getter: false,
            property_is_auto_shape: false,
            containing_type_key: None,
            containing_type_accessibility: Accessibility::Public,
            containing_type_is_sealed: false,
            owner_is_readonly_value_struct: false,
            attribute_class_names: Vec::new(),
            owner_attribute_class_names: Vec::new(),
            owner_base_chain: Vec::new(),
            owner_base_is_error: false,
            owner_base_syntax_texts: Vec::new(),
            signature_type_key: None,
        }
    }
}

/// A type in the signature-type graph (`NoteTypes` walk): named types carry
/// type arguments and (for the `AddType` guard) their own accessibility +
/// containing type; array/pointer types unwrap to their element type.
#[derive(Clone, Debug)]
pub struct WidenType {
    pub key: String,
    pub kind: WidenTypeKind,
    /// Named types: type-argument keys.
    pub type_argument_keys: Vec<String>,
    /// Array element / pointer pointee key.
    pub element_key: Option<String>,
    pub declared_accessibility: Accessibility,
    pub has_containing_type: bool,
    pub has_declaring_syntax: bool,
    pub in_own_assembly: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidenTypeKind {
    Named,
    Array,
    Pointer,
    Other,
}

// Diagnostic-id sets (C# static HashSets).
const MEMBER_ACCESS: &[&str] = &["CS0122", "CS1540"];
const ACCESSOR: &[&str] = &["CS0272", "CS0271"];
const READ_ONLY: &[&str] = &["CS0191", "CS1648", "CS0192", "CS1649"];
const GET_ONLY: &[&str] = &["CS0200"];
const INCONSISTENT: &[&str] = &[
    "CS0050", "CS0051", "CS0052", "CS0053", "CS0054", "CS0055", "CS0056", "CS0057", "CS0058",
    "CS0059", "CS0060", "CS0061", "CS0065", "CS0703",
];

/// C# `ExportAccessWidening.Plan` (constructed per round with the round's
/// compilation; here the caller supplies the symbol/type tables the C#
/// semantic model would resolve).
pub struct AccessWideningPlan {
    members: HashSet<String>,
    accessors: HashSet<String>,
    readonly_fields: HashSet<String>,
    get_only: HashSet<String>,
    readonly_structs: HashSet<String>,
    symbols: HashMap<String, WidenSymbol>,
    types: HashMap<String, WidenType>,
    overrides: Option<HashMap<String, Vec<String>>>,
}

impl AccessWideningPlan {
    pub fn new(
        symbols: impl IntoIterator<Item = WidenSymbol>,
        types: impl IntoIterator<Item = WidenType>,
    ) -> Self {
        Self {
            members: HashSet::new(),
            accessors: HashSet::new(),
            readonly_fields: HashSet::new(),
            get_only: HashSet::new(),
            readonly_structs: HashSet::new(),
            symbols: symbols.into_iter().map(|s| (s.key.clone(), s)).collect(),
            types: types.into_iter().map(|t| (t.key.clone(), t)).collect(),
            overrides: None,
        }
    }

    fn symbol(&self, key: &str) -> Option<&WidenSymbol> {
        self.symbols.get(key)
    }

    /// C# `Plan.Note(diagnostic, tree)`: `Bound(node, model)` resolution is
    /// the caller's (sidecar) job; `symbols` are the bound symbols in
    /// `Bound` order. Inconsistent-accessibility diagnostics route to
    /// [`Self::note_signature`] with the noted type keys instead.
    pub fn note_diagnostic(&mut self, diagnostic_id: &str, symbols: &[String]) {
        let id = diagnostic_id;
        if !MEMBER_ACCESS.contains(&id)
            && !ACCESSOR.contains(&id)
            && !READ_ONLY.contains(&id)
            && !GET_ONLY.contains(&id)
            && !INCONSISTENT.contains(&id)
        {
            return;
        }
        if INCONSISTENT.contains(&id) {
            return;
        }
        for key in symbols {
            let Some(symbol) = self.symbol(key).cloned() else {
                continue;
            };
            if MEMBER_ACCESS.contains(&id) {
                self.add_member(&symbol);
            } else if ACCESSOR.contains(&id) && symbol.kind == WidenSymbolKind::Property {
                // 这个诊断只说读或写够不着：哪个访问器没写 public 就放宽哪个，写的那个有 private 时读不必动。
                if id == "CS0272" && symbol.property_has_setter {
                    if let Some(setter) = self.accessor_of(&symbol.key, true) {
                        self.accessors.insert(setter);
                    }
                } else if id == "CS0271" && symbol.property_has_getter {
                    if let Some(getter) = self.accessor_of(&symbol.key, false) {
                        self.accessors.insert(getter);
                    }
                }
            } else if READ_ONLY.contains(&id)
                && symbol.kind == WidenSymbolKind::Field
                && symbol.field_is_readonly
            {
                self.readonly_fields.insert(symbol.key.clone());
            } else if GET_ONLY.contains(&id)
                && symbol.kind == WidenSymbolKind::Property
                && !symbol.property_has_setter
            {
                self.get_only.insert(symbol.key.clone());
            }
        }
    }

    /// Find the getter/setter accessor symbol key for a property symbol
    /// (C# `property.SetMethod`/`GetMethod` identity).
    fn accessor_of(&self, property_key: &str, _is_setter: bool) -> Option<String> {
        self.symbols
            .values()
            .find(|s| {
                s.kind == WidenSymbolKind::Accessor
                    && s.associated_key.as_deref() == Some(property_key)
                    && ((_is_setter && s.is_setter) || (!_is_setter && s.is_getter))
            })
            .map(|s| s.key.clone())
    }

    fn add_member(&mut self, symbol: &WidenSymbol) {
        match symbol.kind {
            WidenSymbolKind::Method
                if symbol.method_kind == WidenMethodKind::ExplicitInterfaceImplementation
                    || symbol.is_explicit_interface =>
            {
                // 显式接口实现不能加访问修饰符（CS0106）。
            }
            WidenSymbolKind::Property | WidenSymbolKind::Event if symbol.is_explicit_interface => {
                // 显式接口实现不能加访问修饰符（CS0106）。
            }
            WidenSymbolKind::Accessor => {
                if let Some(associated) = symbol.associated_key.clone() {
                    // C# `AddMember(associated)` then records the accessor too.
                    if let Some(assoc) = self.symbol(&associated).cloned() {
                        self.add_member(&assoc);
                    }
                    self.accessors.insert(symbol.key.clone());
                }
            }
            WidenSymbolKind::Method
                if matches!(
                    symbol.method_kind,
                    WidenMethodKind::Constructor
                        | WidenMethodKind::Ordinary
                        | WidenMethodKind::Conversion
                        | WidenMethodKind::UserDefinedOperator
                ) =>
            {
                let key = symbol.key.clone();
                self.add_hierarchy(&key);
            }
            WidenSymbolKind::Property | WidenSymbolKind::Event => {
                let key = symbol.key.clone();
                self.add_hierarchy(&key);
            }
            WidenSymbolKind::Field => {
                self.members.insert(symbol.key.clone());
                self.add_containing(symbol.containing_type_key.clone());
            }
            WidenSymbolKind::NamedType => {
                self.add_type(&symbol.key.clone());
            }
            // C# switch has no arm for accessor-shaped methods outside
            // the AssociatedSymbol case (Other kinds) — no-op.
            _ => {}
        }
    }

    fn add_type(&mut self, type_key: &str) {
        let Some(ty) = self.types.get(type_key) else {
            return;
        };
        if ty.has_declaring_syntax && ty.in_own_assembly {
            self.members.insert(type_key.to_string());
            // `AddContaining(type.ContainingType)` — the containing-type
            // chain is carried on the symbol table entry when present.
            let containing = self
                .symbols
                .get(type_key)
                .and_then(|s| s.containing_type_key.clone());
            self.add_containing(containing);
        }
    }

    fn add_containing(&mut self, mut current: Option<String>) {
        while let Some(key) = current {
            let Some(sym) = self.symbol(&key).cloned() else {
                break;
            };
            if sym.has_declaring_syntax && sym.declared_accessibility != Accessibility::Public {
                self.members.insert(key.clone());
            }
            current = sym.containing_type_key.clone();
        }
    }

    /// 虚成员连同整条覆写链：覆写不能改访问级别。链根不在这次导出里（覆写的是引擎 / 第三方的成员）就动不了。
    fn add_hierarchy(&mut self, member_key: &str) {
        let root_key = self.root(member_key);
        let Some(root) = self.symbol(&root_key).cloned() else {
            return;
        };
        // 还是 override 却找不到被覆写的，或链根不在本程序集：访问级别不能动（CS0507）。
        if !root.has_declaring_syntax || root.is_override || !root.in_own_assembly {
            return;
        }
        self.members.insert(root_key.clone());
        self.add_containing(root.containing_type_key.clone());
        if root.is_virtual || root.is_abstract || root.is_override {
            if self.overrides.is_none() {
                self.overrides = Some(self.collect_overrides());
            }
            if let Some(overriding) = self
                .overrides
                .as_ref()
                .and_then(|map| map.get(&root_key))
                .cloned()
            {
                for item in overriding {
                    self.members.insert(item.clone());
                    let containing = self
                        .symbol(&item)
                        .and_then(|s| s.containing_type_key.clone());
                    self.add_containing(containing);
                }
            }
        }
    }

    /// C# `Root(member)`: walk `Overridden*` to the chain root, returning
    /// its `OriginalDefinition` key.
    fn root(&self, member_key: &str) -> String {
        let mut current = member_key.to_string();
        loop {
            match self.symbol(&current).and_then(|s| s.overridden_key.clone()) {
                Some(next) => current = next,
                None => return current,
            }
        }
    }

    fn collect_overrides(&self) -> HashMap<String, Vec<String>> {
        let mut result: HashMap<String, Vec<String>> = HashMap::new();
        for symbol in self.symbols.values() {
            if !symbol.is_override || !symbol.has_declaring_syntax {
                continue;
            }
            if !matches!(
                symbol.kind,
                WidenSymbolKind::Method | WidenSymbolKind::Property | WidenSymbolKind::Event
            ) {
                continue;
            }
            let root = self.root(&symbol.key);
            result.entry(root).or_default().push(symbol.key.clone());
        }
        result
    }

    /// C# `NoteSignature` + `NoteTypes`, over caller-supplied signature
    /// type keys (the C# walks `GetDeclaredSymbol(current)` for the
    /// member/base-list at the diagnostic node and notes every type in
    /// its signature): each root type is walked by [`Self::note_types`].
    pub fn note_signature(&mut self, signature_type_keys: &[String]) {
        for key in signature_type_keys {
            self.note_types(Some(key));
        }
    }

    // NOTE(port): C# `NoteTypeParameters` walks each type parameter's
    // constraint types; in this decision-core adaptation the caller supplies
    // every signature type key (constraints included) flat to
    // `note_signature`, so this member is the unrouted C#-shaped duplicate.
    #[allow(dead_code)]
    fn note_type_parameters(&mut self, constraint_type_keys: &[String]) {
        for key in constraint_type_keys {
            self.note_types(Some(key));
        }
    }

    fn note_types(&mut self, type_key: Option<&str>) {
        let Some(key) = type_key else { return };
        let Some(ty) = self.types.get(key).cloned() else {
            return;
        };
        match ty.kind {
            WidenTypeKind::Array | WidenTypeKind::Pointer => {
                let element = ty.element_key.clone();
                self.note_types(element.as_deref());
            }
            WidenTypeKind::Named => {
                for argument in &ty.type_argument_keys {
                    self.note_types(Some(argument));
                }
                if ty.declared_accessibility != Accessibility::Public || ty.has_containing_type {
                    self.add_type(key);
                }
            }
            WidenTypeKind::Other => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Plan.Edits() decision core + the static guards (C# Plan nested class).
// ---------------------------------------------------------------------------

/// One planned declaration edit (C# `edits[node] = edit`): which access
/// token(s) to install, or which special strip to apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlannedEdit {
    /// `Public(member)` — `public` + kept modifiers.
    Public,
    /// `Internal(member)` — `internal` + kept modifiers.
    Internal,
    /// `ProtectedInternal(member)` — `protected internal` + kept modifiers.
    ProtectedInternal,
    /// `WithoutAccess(accessor)` — strip accessor modifiers.
    WithoutAccess,
    /// `WithoutReadOnly(field)`.
    WithoutReadOnly,
    /// `WithSetter(property)` (+ strip property `readonly`).
    WithSetter,
    /// `WithoutReadOnlyStruct(struct)` — strip the struct's `readonly`.
    WithoutReadOnlyStruct,
}

impl AccessWideningPlan {
    /// C# `Plan.Edits()`: the per-symbol/per-declaration edit decisions.
    /// `symbol_keys` are the plan's member set; returns (symbol key, edit)
    /// pairs in C# iteration order (member set, accessors, readonly fields,
    /// get-only properties, readonly structs). Multiple edits on one
    /// declaration compose in the C# (`edit(earlier(changed))`); here they
    /// are recorded as separate entries in composition order — the caller
    /// applies them back-to-front per declaration.
    pub fn edits(&mut self) -> Vec<(String, PlannedEdit)> {
        let mut out: Vec<(String, PlannedEdit)> = Vec::new();

        // Snapshot to avoid borrow conflicts (C# iterates the live sets;
        // `_readonlyStructs` grows during the get-only loop below).
        let members: Vec<String> = self.members.iter().cloned().collect();
        for key in &members {
            let Some(symbol) = self.symbol(key).cloned() else {
                continue;
            };
            if symbol.declared_accessibility == Accessibility::Public {
                continue;
            }
            // 跨程序集虚方法保护：非 sealed public 类型上的 protected virtual/abstract 放宽到 public 会破坏
            // 其它程序集里已有的 protected override（CS0507）；改为放宽到 protected internal，既满足同程序集调用又不破坏跨程序集覆写。
            let keep_protected_internal_virtual =
                self.should_widen_virtual_to_protected_internal(&symbol);
            // Unity 序列化保护：MonoBehaviour / ScriptableObject / UnityEngine.Object / [Serializable] 上的非静态字段
            // （或带 [SerializeField] / [SerializeReference] 的字段）不能放宽为 public；
            // 原来是 protected / private protected 的必须升为 protected internal，绝不能把 protected 剥成纯 internal！
            let keep_internal =
                symbol.kind == WidenSymbolKind::Field && should_widen_to_internal_only(&symbol);
            if (keep_internal || keep_protected_internal_virtual)
                && matches!(
                    symbol.declared_accessibility,
                    Accessibility::Internal | Accessibility::ProtectedOrInternal
                )
            {
                continue;
            }
            let preserve_protected = keep_protected_internal_virtual
                || (keep_internal
                    && matches!(
                        symbol.declared_accessibility,
                        Accessibility::Protected | Accessibility::ProtectedAndInternal
                    ));
            let edit = if preserve_protected {
                PlannedEdit::ProtectedInternal
            } else if keep_internal {
                PlannedEdit::Internal
            } else {
                PlannedEdit::Public
            };
            out.push((key.clone(), edit));
        }

        let accessors: Vec<String> = self.accessors.iter().cloned().collect();
        for key in accessors {
            out.push((key, PlannedEdit::WithoutAccess));
        }

        let readonly_fields: Vec<String> = self.readonly_fields.iter().cloned().collect();
        for key in &readonly_fields {
            let Some(symbol) = self.symbol(key) else {
                continue;
            };
            // readonly struct 的字段不能单独剥掉 readonly（CS8340），维持只读声明不破坏不可变结构体契约。
            if symbol.owner_is_readonly_value_struct {
                continue;
            }
            out.push((key.clone(), PlannedEdit::WithoutReadOnly));
        }

        let get_only: Vec<String> = self.get_only.iter().cloned().collect();
        for key in &get_only {
            let Some(symbol) = self.symbol(key).cloned() else {
                continue;
            };
            // 若 readonly struct 上的自动属性确实被写并需补 set;，同步去掉 struct 的 readonly 修饰符（防 CS8341）。
            if symbol.owner_is_readonly_value_struct {
                if let Some(owner) = symbol.containing_type_key.clone() {
                    self.readonly_structs.insert(owner);
                }
            }
            if symbol.property_is_auto_shape {
                out.push((key.clone(), PlannedEdit::WithSetter));
            }
        }

        let structs: Vec<String> = self.readonly_structs.iter().cloned().collect();
        for key in structs {
            out.push((key, PlannedEdit::WithoutReadOnlyStruct));
        }

        out
    }

    fn should_widen_virtual_to_protected_internal(&self, symbol: &WidenSymbol) -> bool {
        if !matches!(
            symbol.kind,
            WidenSymbolKind::Method | WidenSymbolKind::Property | WidenSymbolKind::Event
        ) {
            return false;
        }
        if !(symbol.is_virtual || symbol.is_abstract || symbol.is_override) {
            return false;
        }
        let root_key = self.root(&symbol.key);
        let Some(root) = self.symbol(&root_key) else {
            return false;
        };
        matches!(
            root.declared_accessibility,
            Accessibility::Protected | Accessibility::ProtectedAndInternal
        ) && root.containing_type_accessibility == Accessibility::Public
            && !root.containing_type_is_sealed
    }

    /// Read-only views used by callers/tests.
    pub fn members(&self) -> impl Iterator<Item = &String> {
        self.members.iter()
    }
    pub fn accessors(&self) -> impl Iterator<Item = &String> {
        self.accessors.iter()
    }
    pub fn readonly_fields(&self) -> impl Iterator<Item = &String> {
        self.readonly_fields.iter()
    }
    pub fn get_only(&self) -> impl Iterator<Item = &String> {
        self.get_only.iter()
    }
    pub fn readonly_structs(&self) -> impl Iterator<Item = &String> {
        self.readonly_structs.iter()
    }
    pub fn is_empty(&self) -> bool {
        self.members.is_empty()
            && self.accessors.is_empty()
            && self.readonly_fields.is_empty()
            && self.get_only.is_empty()
            && self.readonly_structs.is_empty()
    }
}

/// C# `Plan.ShouldWidenToInternalOnly(IFieldSymbol)`.
///
/// Unity 序列化保护，逐条照 C#：
/// 1. `static`/`const` 字段不算（直接 `false`）；
/// 2. 字段带 `[SerializeField]`/`[SerializeReference]` 特性（类名安全包含
///    `Attribute` 后缀变体）→ `true`；
/// 3. 宿主类型带 `[Serializable]` → `true`（放宽为 public 会开始被
///    Unity/JsonUtility 序列化，改变 Prefab 行为）；
/// 4. 基类链上有 UnityEngine 的 `MonoBehaviour`/`ScriptableObject`/`Object`
///    （`Object` 必须命名空间是 `UnityEngine`，其余名字空间允许
///    `UnityEngine`/空/`null`，且名字是 `Object` 而命名空间不是
///    `UnityEngine` 时继续往上走）→ `true`；
/// 5. 基类未解析（error type）时退回查声明语法上的基类列表名。
pub fn should_widen_to_internal_only(field: &WidenSymbol) -> bool {
    if field.is_static || field.is_const {
        return false;
    }
    if field.attribute_class_names.iter().any(|name| {
        matches!(
            name.as_str(),
            "SerializeField"
                | "SerializeFieldAttribute"
                | "SerializeReference"
                | "SerializeReferenceAttribute"
        )
    }) {
        return true;
    }
    // [System.Serializable] 类型里的 private 字段在 Unity 中默认不序列化，但一旦被改成 public 就会开始被 Unity/JsonUtility 序列化，
    // 直接改变运行时序列化/Prefab 行为，因此最多放宽到 internal / protected internal。
    if field
        .owner_attribute_class_names
        .iter()
        .any(|name| matches!(name.as_str(), "Serializable" | "SerializableAttribute"))
    {
        return true;
    }
    for (name, namespace) in &field.owner_base_chain {
        if matches!(
            name.as_str(),
            "MonoBehaviour" | "ScriptableObject" | "Object"
        ) && matches!(namespace.as_deref(), Some("UnityEngine") | Some("") | None)
        {
            if name == "Object" && namespace.as_deref() != Some("UnityEngine") {
                continue;
            }
            return true;
        }
    }
    // 若外部基类桩未解析（IErrorTypeSymbol），退回检查声明语法上的基类列表名，防止误将 UnityEngine.Object/MonoBehaviour/ScriptableObject 字段放宽为 public。
    if field.owner_base_is_error {
        for text in &field.owner_base_syntax_texts {
            if matches!(
                text.as_str(),
                "MonoBehaviour"
                    | "UnityEngine.MonoBehaviour"
                    | "global::UnityEngine.MonoBehaviour"
                    | "ScriptableObject"
                    | "UnityEngine.ScriptableObject"
                    | "global::UnityEngine.ScriptableObject"
                    | "UnityEngine.Object"
                    | "global::UnityEngine.Object"
            ) {
                return true;
            }
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Token transforms (C# WithAccessTokens / WithoutAccess / WithoutReadOnly /
// WithSetter / WithoutReadOnlyStruct) over a member's token slice.
// ---------------------------------------------------------------------------

/// C# `IsAccess(token)`: private/protected/internal/public keywords.
pub fn is_access_token(text: &str) -> bool {
    matches!(text, "private" | "protected" | "internal" | "public")
}

/// C# `WithAccessTokens(member, accessKinds...)`: replace the access
/// modifiers at the head of `modifiers` (the member's modifier tokens,
/// in declaration order) with `access_kinds`, keeping the rest, each with
/// trailing-space trivia (the sidecar normalizes whitespace). The C#
/// leading-trivia preservation (first token's leading trivia rides over)
/// is noted in the deviation list: token-stream trivia before the first
/// token lives on that token and is untouched here.
pub fn with_access_tokens(modifiers: &[String], access_kinds: &[&str]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for kind in access_kinds {
        out.push(kind.to_string());
    }
    for token in modifiers {
        if !is_access_token(token) {
            out.push(token.clone());
        }
    }
    out
}

/// C# `Public` / `Internal` / `ProtectedInternal`.
pub fn public_modifiers(modifiers: &[String]) -> Vec<String> {
    with_access_tokens(modifiers, &["public"])
}
pub fn internal_modifiers(modifiers: &[String]) -> Vec<String> {
    with_access_tokens(modifiers, &["internal"])
}
pub fn protected_internal_modifiers(modifiers: &[String]) -> Vec<String> {
    with_access_tokens(modifiers, &["protected", "internal"])
}

/// C# `WithoutAccess(accessor)`: strip all access modifiers.
pub fn without_access_modifiers(modifiers: &[String]) -> Vec<String> {
    modifiers
        .iter()
        .filter(|token| !is_access_token(token))
        .cloned()
        .collect()
}

/// C# `WithoutReadOnly(field)`: remove the `readonly` modifier token.
pub fn without_readonly_modifiers(modifiers: &[String]) -> Vec<String> {
    modifiers
        .iter()
        .filter(|token| token.as_str() != "readonly")
        .cloned()
        .collect()
}

/// Splits a member declaration token span into its leading modifier run
/// and the rest: modifiers are the leading run of keyword-shaped tokens
/// before the type/name tokens. Approximation of Roslyn's `Modifiers`
/// list over a token stream: a run of identifier tokens (optionally with
/// `@` prefix) at the head, ending at the first non-identifier token or
/// at a token that cannot be a modifier. Callers that know the declaration
/// shape pass the modifier count explicitly instead.
pub fn split_modifier_run(tokens: &[Token]) -> usize {
    let mut index = 0;
    while index < tokens.len() {
        let text = tokens[index].text.trim_start_matches('@');
        if is_modifier_keyword(text) {
            index += 1;
        } else {
            break;
        }
    }
    index
}

fn is_modifier_keyword(text: &str) -> bool {
    matches!(
        text,
        "public"
            | "private"
            | "protected"
            | "internal"
            | "static"
            | "virtual"
            | "abstract"
            | "override"
            | "sealed"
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
    )
}

/// Applies a [`PlannedEdit`] access change to the modifier run at the
/// start of `stream` (the member declaration's tokens), returning the
/// rewritten stream. Access edits replace the leading access tokens;
/// `WithoutReadOnly` strips `readonly`; `WithoutAccess` strips access
/// tokens. `WithSetter`/`WithoutReadOnlyStruct` need member-level shape
/// (accessor list / struct head) and are handled by
/// [`with_setter_stream`]/[`without_readonly_struct_stream`].
pub fn apply_access_edit(stream: &TokenStream, edit: PlannedEdit) -> TokenStream {
    let run = split_modifier_run(&stream.tokens);
    let modifiers: Vec<String> = stream.tokens[..run]
        .iter()
        .map(|t| t.text.clone())
        .collect();
    let replaced = match edit {
        PlannedEdit::Public => public_modifiers(&modifiers),
        PlannedEdit::Internal => internal_modifiers(&modifiers),
        PlannedEdit::ProtectedInternal => protected_internal_modifiers(&modifiers),
        PlannedEdit::WithoutAccess => without_access_modifiers(&modifiers),
        PlannedEdit::WithoutReadOnly | PlannedEdit::WithoutReadOnlyStruct => {
            without_readonly_modifiers(&modifiers)
        }
        PlannedEdit::WithSetter => return with_setter_stream(stream),
    };
    let mut tokens: Vec<Token> = replaced
        .iter()
        .map(|text| Token::new(text.clone()))
        .collect();
    tokens.extend(stream.tokens[run..].iter().cloned());
    TokenStream { tokens }
}

/// C# `WithoutReadOnlyStruct` over a struct declaration stream: strip the
/// `readonly` modifier (leading-trivia carry-over is unobservable after
/// sidecar normalization).
pub fn without_readonly_struct_stream(stream: &TokenStream) -> TokenStream {
    apply_access_edit(stream, PlannedEdit::WithoutReadOnlyStruct)
}

/// C# `WithSetter(property)`: append a `set;` accessor to the property's
/// accessor list and strip the property's `readonly` modifier. Token
/// version: finds the accessor-list `{ ... }` (the first balanced brace
/// group holding accessor keywords) and inserts `set ;` before its close,
/// then strips `readonly` from the modifier run.
pub fn with_setter_stream(stream: &TokenStream) -> TokenStream {
    let mut tokens = stream.tokens.clone();
    // Strip property `readonly` (C# WithSetter tail).
    let filtered: Vec<Token> = tokens
        .iter()
        .filter(|t| t.text != "readonly")
        .cloned()
        .collect();
    tokens = filtered;
    // Find accessor list: `{` whose content contains `get`/`set`/`init`
    // accessor keywords at depth 1 (or is empty-headed `=>` absent).
    let mut open: Option<usize> = None;
    for (index, token) in tokens.iter().enumerate() {
        if token.text == "{" {
            open = Some(index);
            break;
        }
        if token.text == "=>" {
            return TokenStream { tokens };
        }
    }
    let Some(open) = open else {
        return TokenStream { tokens };
    };
    let mut depth = 0i32;
    let mut close: Option<usize> = None;
    for (index, token) in tokens.iter().enumerate().skip(open) {
        match token.text.as_str() {
            "{" => depth += 1,
            "}" => {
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
        return TokenStream { tokens };
    };
    tokens.insert(close, Token::new(";"));
    tokens.insert(close, Token::new("set"));
    TokenStream { tokens }
}

/// `TRUSTED_PLATFORM_ASSEMBLIES` filter (C# `PlatformReferences`): keep
/// `mscorlib`/`netstandard`/`System.*` assembly paths, by file name
/// without extension. `separator` is `Path.PathSeparator` (`;` on
/// Windows, `:` on Unix — the caller passes the host separator, as C#
//  reads `Path.PathSeparator`).
pub fn platform_reference_paths(tpa: &str, separator: char) -> Vec<String> {
    let mut references = Vec::new();
    for path in tpa.split(separator) {
        if path.is_empty() {
            continue;
        }
        let name = file_name_without_extension(path);
        if name == "mscorlib" || name == "netstandard" || name.starts_with("System.") {
            references.push(path.to_string());
        }
    }
    references
}

fn file_name_without_extension(path: &str) -> String {
    let file = path.rsplit(['/', '\\']).next().unwrap_or(path);
    match file.rfind('.') {
        Some(dot) => file[..dot].to_string(),
        None => file.to_string(),
    }
}

/// The `ExportAccessWidening` façade (C# `Apply` overloads are compilation
/// loops; see module docs for the sidecar wiring).
pub struct ExportAccessWidening;

impl ExportAccessWidening {
    /// C# `MaxRounds = 6`.
    pub const MAX_ROUNDS: usize = 6;

    /// C# `PlatformReferences()`: the TPA passed by the caller is
    /// `AppContext.GetData("TRUSTED_PLATFORM_ASSEMBLIES")` on the .NET
    /// side; the Rust caller supplies the same string.
    pub fn platform_references(tpa: &str) -> Vec<String> {
        platform_reference_paths(tpa, ';')
    }

    /// One `Apply` round's `ReplaceNodes` step over a single member stream:
    /// apply the composed planned edits (composition order = back-to-front,
    /// mirroring `edit(earlier(changed))`).
    pub fn apply_to_stream(stream: &TokenStream, edits: &[PlannedEdit]) -> TokenStream {
        let mut current = stream.clone();
        for edit in edits.iter().rev() {
            current = match edit {
                PlannedEdit::WithSetter => with_setter_stream(&current),
                PlannedEdit::WithoutReadOnlyStruct => without_readonly_struct_stream(&current),
                other => apply_access_edit(&current, *other),
            };
        }
        current
    }
}
