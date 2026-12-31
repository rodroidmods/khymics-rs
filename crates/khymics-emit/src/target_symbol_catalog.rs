//! Port of `Khymics.Decompiler/Emit/TargetSymbolCatalog.cs` (585 lines).
//!
//! **Not-mappable core (evidence):** the C# class is a façade over a live
//! Roslyn `CSharpCompilation` (`GetTypeByMetadataName`, `ClassifyConversion`,
//! `SemanticModel.GetSymbolInfo`, `ExportStubReferences.
//! GetTargetFrameworkReferences`, `PEReader` over reference assemblies).
//! None of those surfaces exist in the Rust workspace: there is no Roslyn
//! compilation, no ECMA-335 `PEReader` dependency (workspace deps are only
//! indexmap/thiserror/serde/rmp-serde), and `ExportStubReferences` itself
//! is not yet ported. The compilation lives on the .NET sidecar.
//!
//! What is ported faithfully here, over plain descriptors the future
//! sidecar/caller supplies:
//! - [`StubVisibilityPlan`] — field-for-field the C# record sets, with
//!   `IsEmpty`/`TotalItems`.
//! - The diagnostic-id classification (`CS0122/CS1540` member access,
//!   `CS0271/CS0272` accessors, `CS0191/CS0192/CS1648/CS1649` read-only,
//!   `CS0200` get-only) and the `RecordStubSymbol` decision tree
//!   ([`TargetSymbolCatalog::collect_inaccessible_stub_symbols`] over
//!   [`StubDiagnosticInput`]/[`StubSymbol`]), including accessor→property
//!   recursion, container-chain recording and signature-type recording.
//! - `ValidateTypeArguments` constraint logic over
//!   [`TargetTypeDescriptor`]/[`TargetTypeParameterDescriptor`] with the
//!   catalog's conversion relation standing in for
//!   `CSharpCompilation.ClassifyConversion`.
//! - `MetadataKey` (namespace + `+`-joined nested metadata names) and the
//!   `MembersNamedIncludingConstraints` BFS over a plain
//!   [`TypeRelationGraph`].
//! - `BuildTargetLibraryTypesIndex` grouping (public top-level types,
//!   arity stripped) over caller-supplied `(simple_name, namespace,
//!   is_public)` triples — enumerating the target-framework reference
//!   assemblies from disk is the sidecar's job (see above).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use khymics_core::model::TypeKey;

/// C# `StubVisibilityPlan`: minimal, reference-driven visibility widening
/// for the synthesized stub assembly.
#[derive(Clone, Debug, Default)]
pub struct StubVisibilityPlan {
    pub types_to_public: HashSet<String>,
    pub members_to_public: HashSet<(String, String)>,
    /// `(type_full_name, property_name, getter, setter)`.
    pub accessors_to_widen: HashSet<(String, String, bool, bool)>,
    pub fields_to_remove_readonly: HashSet<(String, String)>,
    pub properties_to_add_setter: HashSet<(String, String)>,
    pub structs_to_remove_readonly: HashSet<String>,
}

impl StubVisibilityPlan {
    pub fn is_empty(&self) -> bool {
        self.types_to_public.is_empty()
            && self.members_to_public.is_empty()
            && self.accessors_to_widen.is_empty()
            && self.properties_to_add_setter.is_empty()
            && self.fields_to_remove_readonly.is_empty()
            && self.structs_to_remove_readonly.is_empty()
    }

    pub fn total_items(&self) -> usize {
        self.types_to_public.len()
            + self.members_to_public.len()
            + self.accessors_to_widen.len()
            + self.fields_to_remove_readonly.len()
            + self.properties_to_add_setter.len()
            + self.structs_to_remove_readonly.len()
    }
}

// ---------------------------------------------------------------------------
// Diagnostic-id classification (C# static HashSets).
// ---------------------------------------------------------------------------

pub fn is_member_access_id(id: &str) -> bool {
    matches!(id, "CS0122" | "CS1540")
}

pub fn is_accessor_id(id: &str) -> bool {
    matches!(id, "CS0271" | "CS0272")
}

pub fn is_readonly_id(id: &str) -> bool {
    matches!(id, "CS0191" | "CS0192" | "CS1648" | "CS1649")
}

pub fn is_get_only_id(id: &str) -> bool {
    id == "CS0200"
}

fn is_tracked_id(id: &str) -> bool {
    is_member_access_id(id) || is_accessor_id(id) || is_readonly_id(id) || is_get_only_id(id)
}

// ---------------------------------------------------------------------------
// Plain descriptors standing in for Roslyn symbols.
// ---------------------------------------------------------------------------

/// One container in a type's `OriginalDefinition` chain (C#
/// `RecordTypeAndContainers` walk, innermost first).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StubContainer {
    /// `MetadataKey` of this container type.
    pub metadata_key: String,
    pub declared_public: bool,
    pub containing_assembly: Arc<str>,
}

/// A resolved diagnostic symbol (C# `ISymbol` after
/// `ResolveDiagnosticSymbols`). `signature_types` is the flattened
/// `RecordSignatureTypes` visit (named types reachable from the member's
/// signature, each with its own container chain).
#[derive(Clone, Debug)]
pub struct StubSymbol {
    pub kind: StubSymbolKind,
    pub containing_assembly: Arc<str>,
    /// Type symbols: own `MetadataKey`. Member symbols: owner's key is in
    /// `containers[0]` (still carried here for parity when known).
    pub metadata_key: String,
    pub member_name: String,
    /// Innermost-first container chain used by `RecordTypeAndContainers`
    /// (for member symbols: the containing type chain).
    pub containers: Vec<StubContainer>,
    /// Accessor methods (`IMethodSymbol.AssociatedSymbol`): the property.
    pub associated: Option<Box<StubSymbol>>,
    /// For accessor symbols: whether this accessor is the getter/setter
    /// (C# compares against `prop.GetMethod/SetMethod.OriginalDefinition`).
    pub accessor_is_getter: bool,
    pub accessor_is_setter: bool,
    /// `IFieldSymbol.IsReadOnly`.
    pub is_readonly: bool,
    /// `IPropertySymbol.SetMethod is not null`.
    pub has_setter: bool,
    /// Containing type is `{ IsValueType: true, IsReadOnly: true }`.
    pub owner_is_readonly_value_struct: bool,
    pub signature_types: Vec<StubSymbol>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StubSymbolKind {
    Type,
    Accessor,
    Field,
    Property,
    Method,
    Event,
}

/// One compilation diagnostic, pre-resolved to symbols (C#:
/// `diagnostic + ResolveDiagnosticSymbols(node, model)`; trees that are
/// companions are pre-filtered by the caller via `is_companion_tree`).
#[derive(Clone, Debug)]
pub struct StubDiagnosticInput {
    pub id: String,
    /// `diagnostic.Severity == Error`.
    pub is_error: bool,
    /// `ExportStubReferences.IsCompanion(tree)`.
    pub is_companion_tree: bool,
    pub symbols: Vec<StubSymbol>,
}

/// Plain type descriptor for `ResolveType` / conversion queries /
/// `ValidateTypeArguments` (C# `INamedTypeSymbol` + conversion facts).
#[derive(Clone, Debug, Default)]
pub struct TargetTypeDescriptor {
    /// `GetTypeByMetadataName` key (e.g. `System.Nullable\`1`).
    pub metadata_name: String,
    /// `OriginalDefinition.ToDisplayString()`.
    pub display_name: String,
    pub is_void: bool,
    pub is_value_type: bool,
    pub is_readonly: bool,
    pub is_static: bool,
    pub is_abstract: bool,
    pub is_interface: bool,
    pub is_reference_type: bool,
    pub is_pointer_or_function_pointer: bool,
    /// `OriginalDefinition.SpecialType == System_Nullable_T`.
    pub is_nullable_t: bool,
    /// Any public parameterless instance constructor.
    pub has_public_parameterless_ctor: bool,
    /// Attribute class simple names on the type.
    pub attribute_class_names: Vec<String>,
}

/// C# `ITypeParameterSymbol` constraint facts for `ValidateTypeArguments`.
#[derive(Clone, Debug, Default)]
pub struct TargetTypeParameterDescriptor {
    pub has_value_type_constraint: bool,
    pub has_reference_type_constraint: bool,
    pub has_constructor_constraint: bool,
    /// `(constraint metadata name, is_type_parameter)`; type-parameter
    /// constraints are skipped (C# `TypeKind.TypeParameter → continue`).
    pub constraint_types: Vec<(String, bool)>,
}

/// C# `Conversion` subset the catalog reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetConversion {
    pub exists: bool,
    pub is_identity: bool,
    pub is_implicit: bool,
}

/// Plain type-relation graph for `MembersNamedIncludingConstraints`.
#[derive(Clone, Debug, Default)]
pub struct TypeRelationGraph {
    /// type metadata/display name → base type name.
    pub base_type: HashMap<String, String>,
    /// type → interface names.
    pub interfaces: HashMap<String, Vec<String>>,
    /// (type, member name) → member ids found there.
    pub members: HashMap<(String, String), Vec<String>>,
    /// type-parameter name → constraint type names.
    pub constraints: HashMap<String, Vec<String>>,
}

// ---------------------------------------------------------------------------
// The catalog.
// ---------------------------------------------------------------------------

/// C# `TargetSymbolCatalog` over plain descriptors (see module docs for
/// the Roslyn surfaces that the sidecar must supply).
#[derive(Clone, Debug, Default)]
pub struct TargetSymbolCatalog {
    types_by_metadata_name: HashMap<String, TargetTypeDescriptor>,
    /// `(from_metadata_name, to_metadata_name)` implicit conversions the
    /// caller recorded from the target compilation (identity is implicit).
    implicit_conversions: HashSet<(String, String)>,
    /// `(from_metadata_name, to_metadata_name)` explicit-only conversions.
    explicit_conversions: HashSet<(String, String)>,
}

impl TargetSymbolCatalog {
    pub fn new(
        types: impl IntoIterator<Item = TargetTypeDescriptor>,
        implicit_conversions: impl IntoIterator<Item = (String, String)>,
        explicit_conversions: impl IntoIterator<Item = (String, String)>,
    ) -> Self {
        Self {
            types_by_metadata_name: types
                .into_iter()
                .map(|ty| (ty.metadata_name.clone(), ty))
                .collect(),
            implicit_conversions: implicit_conversions.into_iter().collect(),
            explicit_conversions: explicit_conversions.into_iter().collect(),
        }
    }

    /// C# `ResolveType(string metadataName)`.
    pub fn resolve_type(&self, metadata_name: &str) -> Option<&TargetTypeDescriptor> {
        if metadata_name.trim().is_empty() {
            return None;
        }
        self.types_by_metadata_name.get(metadata_name)
    }

    /// C# `ResolveType(TypeKey)` via `key.FullName` as metadata name.
    pub fn resolve_type_key(&self, key: &TypeKey) -> Option<&TargetTypeDescriptor> {
        if key.name.is_empty() {
            return None;
        }
        self.resolve_type(&key.full_name())
    }

    /// C# `ClassifyConversion` over descriptor identity + recorded facts.
    pub fn classify_conversion(
        &self,
        source: &TargetTypeDescriptor,
        target: &TargetTypeDescriptor,
    ) -> TargetConversion {
        if source.metadata_name == target.metadata_name {
            return TargetConversion {
                exists: true,
                is_identity: true,
                is_implicit: true,
            };
        }
        let pair = (source.metadata_name.clone(), target.metadata_name.clone());
        if self.implicit_conversions.contains(&pair) {
            TargetConversion {
                exists: true,
                is_identity: false,
                is_implicit: true,
            }
        } else if self.explicit_conversions.contains(&pair) {
            TargetConversion {
                exists: true,
                is_identity: false,
                is_implicit: false,
            }
        } else {
            TargetConversion {
                exists: false,
                is_identity: false,
                is_implicit: false,
            }
        }
    }

    pub fn can_implicitly_convert(
        &self,
        source: &TargetTypeDescriptor,
        target: &TargetTypeDescriptor,
    ) -> bool {
        let conv = self.classify_conversion(source, target);
        conv.exists && (conv.is_identity || conv.is_implicit)
    }

    pub fn can_explicitly_convert(
        &self,
        source: &TargetTypeDescriptor,
        target: &TargetTypeDescriptor,
    ) -> bool {
        self.classify_conversion(source, target).exists
    }

    /// C# `IsReadOnlyStruct`: `{ IsValueType: true, IsReadOnly: true }`.
    pub fn is_readonly_struct(ty: Option<&TargetTypeDescriptor>) -> bool {
        ty.is_some_and(|ty| ty.is_value_type && ty.is_readonly)
    }

    /// C# `IsTaskLikeReturnType`.
    pub fn is_task_like_return_type(ty: Option<&TargetTypeDescriptor>) -> bool {
        let Some(ty) = ty else {
            return false;
        };
        if ty.is_void {
            return true;
        }
        if matches!(
            ty.display_name.as_str(),
            "System.Threading.Tasks.Task"
                | "System.Threading.Tasks.Task<TResult>"
                | "System.Threading.Tasks.ValueTask"
                | "System.Threading.Tasks.ValueTask<TResult>"
                | "Cysharp.Threading.Tasks.UniTask"
                | "Cysharp.Threading.Tasks.UniTask<T>"
                | "Cysharp.Threading.Tasks.UniTaskVoid"
                | "UnityEngine.Awaitable"
                | "UnityEngine.Awaitable<T>"
        ) {
            return true;
        }
        ty.attribute_class_names
            .iter()
            .any(|name| name == "AsyncMethodBuilderAttribute" || name == "AsyncMethodBuilder")
    }

    /// C# `ValidateTypeArguments`.
    pub fn validate_type_arguments(
        &self,
        parameters: &[TargetTypeParameterDescriptor],
        arguments: &[TargetTypeDescriptor],
    ) -> bool {
        if parameters.len() != arguments.len() {
            return false;
        }
        for (param, arg) in parameters.iter().zip(arguments.iter()) {
            if arg.is_static {
                return false;
            }
            if arg.is_pointer_or_function_pointer {
                return false;
            }
            if param.has_value_type_constraint && (!arg.is_value_type || arg.is_nullable_t) {
                return false;
            }
            if param.has_reference_type_constraint && !arg.is_reference_type {
                return false;
            }
            if param.has_constructor_constraint
                && !(arg.is_value_type
                    || (!arg.is_abstract && !arg.is_interface && arg.has_public_parameterless_ctor))
            {
                return false;
            }
            for (constraint_name, is_type_parameter) in &param.constraint_types {
                if *is_type_parameter {
                    continue;
                }
                let Some(constraint) = self.types_by_metadata_name.get(constraint_name) else {
                    return false;
                };
                if !self.can_implicitly_convert(arg, constraint) {
                    return false;
                }
            }
        }
        true
    }

    /// C# `CollectInaccessibleStubSymbols`: fold error diagnostics over
    /// stub-assembly symbols into a minimal [`StubVisibilityPlan`].
    /// Symbol resolution from diagnostic locations (`ResolveDiagnosticSymbols`)
    /// is Roslyn/SemanticModel work supplied by the caller in
    /// `StubDiagnosticInput::symbols`.
    pub fn collect_inaccessible_stub_symbols(
        diagnostics: &[StubDiagnosticInput],
        stub_assembly_name: &str,
    ) -> StubVisibilityPlan {
        let mut plan = StubVisibilityPlan::default();
        for diagnostic in diagnostics {
            if !diagnostic.is_error || diagnostic.is_companion_tree {
                continue;
            }
            if !is_tracked_id(&diagnostic.id) {
                continue;
            }
            for symbol in &diagnostic.symbols {
                if symbol.containing_assembly.as_ref() != stub_assembly_name {
                    continue;
                }
                Self::record_stub_symbol(&mut plan, &diagnostic.id, symbol, stub_assembly_name);
            }
        }
        plan
    }

    fn record_stub_symbol(
        plan: &mut StubVisibilityPlan,
        diagnostic_id: &str,
        symbol: &StubSymbol,
        stub_assembly_name: &str,
    ) {
        if is_member_access_id(diagnostic_id) {
            match symbol.kind {
                StubSymbolKind::Type => {
                    record_type_and_containers(plan, &symbol.containers, stub_assembly_name);
                }
                StubSymbolKind::Accessor => {
                    if let Some(associated) = &symbol.associated {
                        Self::record_stub_symbol(
                            plan,
                            diagnostic_id,
                            associated,
                            stub_assembly_name,
                        );
                        if associated.kind == StubSymbolKind::Property {
                            record_type_and_containers(
                                plan,
                                &associated.containers,
                                stub_assembly_name,
                            );
                            if let Some(owner) = associated.containers.first() {
                                plan.accessors_to_widen.insert((
                                    owner.metadata_key.clone(),
                                    associated.member_name.clone(),
                                    symbol.accessor_is_getter,
                                    symbol.accessor_is_setter,
                                ));
                            }
                        }
                    }
                }
                StubSymbolKind::Field
                | StubSymbolKind::Property
                | StubSymbolKind::Method
                | StubSymbolKind::Event => {
                    if let Some(owner) = symbol.containers.first() {
                        // C# records only when the owner chain was entered
                        // (member.ContainingType non-null); `containers` is
                        // empty for a member with no containing type.
                        record_type_and_containers(plan, &symbol.containers, stub_assembly_name);
                        plan.members_to_public
                            .insert((owner.metadata_key.clone(), symbol.member_name.clone()));
                        for sig_type in &symbol.signature_types {
                            record_type_and_containers(
                                plan,
                                &sig_type.containers,
                                stub_assembly_name,
                            );
                        }
                    }
                }
            }
        } else if is_accessor_id(diagnostic_id) && symbol.kind == StubSymbolKind::Property {
            if let Some(owner) = symbol.containers.first() {
                record_type_and_containers(plan, &symbol.containers, stub_assembly_name);
                plan.accessors_to_widen.insert((
                    owner.metadata_key.clone(),
                    symbol.member_name.clone(),
                    diagnostic_id == "CS0271",
                    diagnostic_id == "CS0272",
                ));
            }
        } else if is_readonly_id(diagnostic_id)
            && symbol.kind == StubSymbolKind::Field
            && symbol.is_readonly
        {
            if let Some(owner) = symbol.containers.first() {
                plan.fields_to_remove_readonly
                    .insert((owner.metadata_key.clone(), symbol.member_name.clone()));
                if symbol.owner_is_readonly_value_struct {
                    plan.structs_to_remove_readonly
                        .insert(owner.metadata_key.clone());
                }
            }
        } else if is_get_only_id(diagnostic_id)
            && symbol.kind == StubSymbolKind::Property
            && !symbol.has_setter
        {
            if let Some(owner) = symbol.containers.first() {
                record_type_and_containers(plan, &symbol.containers, stub_assembly_name);
                plan.properties_to_add_setter
                    .insert((owner.metadata_key.clone(), symbol.member_name.clone()));
                if symbol.owner_is_readonly_value_struct {
                    plan.structs_to_remove_readonly
                        .insert(owner.metadata_key.clone());
                }
            }
        }
    }
}

/// C# `RecordTypeAndContainers`: walk innermost-out, stop at the first
/// container outside the stub assembly, record non-public ones.
fn record_type_and_containers(
    plan: &mut StubVisibilityPlan,
    containers: &[StubContainer],
    stub_assembly_name: &str,
) {
    for container in containers {
        if container.containing_assembly.as_ref() != stub_assembly_name {
            break;
        }
        if !container.declared_public {
            plan.types_to_public.insert(container.metadata_key.clone());
        }
    }
}

/// C# `MetadataKey(INamedTypeSymbol)`: `ns.Outer+Inner` from the
/// `OriginalDefinition` chain. `chain_innermost_first` is
/// `[Inner.MetadataName, Outer.MetadataName, …]`; `namespace_display` is
/// `ContainingNamespace.ToDisplayString()` (`None`/global → no prefix).
pub fn metadata_key(chain_innermost_first: &[&str], namespace_display: Option<&str>) -> String {
    let nested = chain_innermost_first
        .iter()
        .rev()
        .copied()
        .collect::<Vec<_>>()
        .join("+");
    match namespace_display {
        None | Some("") => nested,
        Some(ns) => format!("{ns}.{nested}"),
    }
}

/// C# `MembersNamedIncludingConstraints`: BFS over the owner, its base
/// type, (for type parameters) its constraints, and its interfaces;
/// returns the first non-empty member set found.
pub fn members_named_including_constraints(
    graph: &TypeRelationGraph,
    owner: &str,
    name: &str,
) -> Vec<String> {
    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(owner.to_string());
    while let Some(current) = queue.pop_front() {
        if !visited.insert(current.clone()) {
            continue;
        }
        if let Some(found) = graph.members.get(&(current.clone(), name.to_string())) {
            if !found.is_empty() {
                return found.clone();
            }
        }
        if let Some(base) = graph.base_type.get(&current) {
            queue.push_back(base.clone());
        }
        if let Some(constraints) = graph.constraints.get(&current) {
            for constraint in constraints {
                queue.push_back(constraint.clone());
            }
        }
        if let Some(interfaces) = graph.interfaces.get(&current) {
            for iface in interfaces {
                queue.push_back(iface.clone());
            }
        }
    }
    Vec::new()
}

/// C# `BuildTargetLibraryTypesIndex` grouping step: public top-level
/// types only, `` `N `` arity stripped from the simple name, grouped by
/// namespace (sorted for determinism). Reference-assembly enumeration
/// itself is the sidecar's `PEReader` work (see module docs).
pub fn build_target_library_types_index(
    reference_types: impl IntoIterator<Item = (String, String, bool)>,
) -> HashMap<String, Vec<String>> {
    let mut by_name: HashMap<String, HashSet<String>> = HashMap::new();
    for (raw_name, namespace, is_public) in reference_types {
        if !is_public {
            continue;
        }
        let simple = match raw_name.find('`') {
            Some(tick) => &raw_name[..tick],
            None => &raw_name,
        };
        by_name
            .entry(simple.to_string())
            .or_default()
            .insert(namespace);
    }
    by_name
        .into_iter()
        .map(|(simple, mut namespaces)| {
            let mut list: Vec<String> = namespaces.drain().collect();
            list.sort();
            (simple, list)
        })
        .collect()
}
