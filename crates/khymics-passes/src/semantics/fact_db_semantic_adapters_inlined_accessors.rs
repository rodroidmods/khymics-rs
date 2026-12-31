//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.InlinedAccessors.cs`
//! (all 1066 lines: accessibility gates `CanAccessFieldDirectly` /
//! `CanCallDirectly` / `CanAccessMember` / `TypeAccessible` /
//! `PubliclyVisible`, `FindForwarder` / `FindShortOverloads` /
//! `OverloadTailOf` / `LiftOverload` / `Range` / `SameReturnType` /
//! `ReturnCategory` / `ExtensionMethodsOf` / `ForwardedSourcesOf` /
//! `MethodDefinitionOf`, `IsTrivialAccessor`, `FindTransformingSetters`,
//! `FindParameterGetter` / `FindWrappingFactory` / `FindParameterAccessor` /
//! `IsOwnType`, `FindTrivialAccessor` / `SearchTrivialAccessor` x2 /
//! `ReturnsSupertypeOfField` / `AccessedField` / `FieldNamed` /
//! `AccessorSlot` / `EnclosingTypes` / `ReceiverWithin` / `DefinitionKey` /
//! `SameAssemblyName` / `StripDll`, plus the central helpers from
//! `FactDbSemanticAdapters.cs` 10395-10495 (`SameFieldReturnType` /
//! `SameFieldParameterType` / `SameTypeIndex` / `IsBooleanLike` /
//! `GetterStem` / `SetterStem` / `GetterNameMatches`) that this partial
//! calls).
//!
//! NOTE(port): C# these are partials of the central `FactDbSemanticAdapters`
//! type. The stand-in below mirrors the central type's relevant handles
//! (`adapters: Option<Arc<FactDbSemanticAdapters>>`, mirroring `_facts` plus
//! the central helpers `match_unique_type` / `types_matching` /
//! `try_parse_printed_generic_definition` / `field_definition_by_token`
//! (the `OutliningFieldByToken` scan) / `resolve_type` /
//! `value_type_instance_fields_port` / `assignable_by_hierarchy`) and every
//! C# cache field (`_trivialAccessors`, `_verifyingAccessors`,
//! `_accessedFields`, `_verifiedAccessors`, `_searchingAccessors`,
//! `_extensionMethods`, `_staticMethodsByFirstParam`, `_forwardedSources`,
//! `_shortOverloads`, `_overloadTails`, `_parameterAccessors`,
//! `_transformingSetters`, `_transformingSetterTemplates`). The lead folds
//! these fields and this trait impl into the central type at pipeline
//! wiring; then `new`/`from_adapters` and the `adapters` field go away.
//!
//! NOTE(port): C# `StructuredAccessorBodyLifter` returns a Structuring-layer
//! `StructuredMethod`; no such Rust type exists yet (the
//! `transforming_setter_template` StructuredMethod overload in
//! `inlined_accessors.rs` is likewise deferred). Exact missing signatures:
//! `structured_accessor_body_lifter: Option<Arc<dyn Fn(&MethodKey) -> Option<StructuredMethod> + Send + Sync>>`
//! and `InlinedAccessorBodies::transforming_setter_template_structured(structured: &StructuredMethod, field_name: &str) -> Option<Arc<SemanticExpression>>`.
//! The structured fallback arm of `FindTransformingSetters` therefore stays
//! out; the semantic-body arm is ported in full.
//!
//! NOTE(port): C# `CustomAttributes` (`CustomAttributeCatalog`) has no Rust
//! frontend type yet (the central slot is an opaque `Arc<()>`; the frontend
//! only ports the `InlineArrayAttribute` decode slice). Exact missing
//! signature: `CustomAttributeCatalog::is_extension_method(&self, declaring_type_index: i32, token: u32) -> bool`.
//! `ExtensionMethodsOf` therefore runs its `attributes is null` branch
//! (unfiltered same-assembly candidates) unconditionally.
//!
//! NOTE(port): `FieldAccess` / `IsStaticField` below are the C# central
//! bodies (FactDbSemanticAdapters.cs 6737-6753) read off the field's type
//! model `Attributes`. The Rust frontend never populates `TypeModel.attributes`
//! for field type indices today (the same gap documented on the central
//! `field_is_static_candidate` / `IDeclaredFieldAccessibility`), so masks
//! read 0 until `FieldDefinition.attrs: i32` (or populated
//! `TypeModel.attributes`) lands in `metadata_member_reader`.
//!
//! NOTE(port): C# `IsAssignableTo` (FactDbSemanticAdapters.cs 656+) has no
//! central Rust counterpart; `IInstanceFieldLookup::is_assignable_to` is
//! left at its default `None` there. The local `is_assignable_to` below
//! mirrors the hierarchy partial's note: exact equality, else
//! `assignable_by_hierarchy`. The C#-only `Some(false)` verdicts (unrelated
//! interfaces, both-directions-false in `SameReturnType`) therefore never
//! fire until the broad entry is ported centrally.
//!
//! NOTE(port): the C# lifter calls catch `KeyNotFoundException` /
//! `InvalidDataException` / `NotSupportedException` /
//! `InvalidOperationException`; Rust has no equivalent taxonomy, so
//! `try_lift` mirrors them with `catch_unwind` (any panic -> no body),
//! following the precedent in `access_path_folding_cursors.rs`.
//!
//! With no adapters installed (`Default`) every query answers C#'s
//! "no facts" defaults: `can_access_field_directly` -> false,
//! `can_call_directly` -> true, the finders -> `None`/empty, and
//! `is_trivial_accessor` -> true when no lifter is installed (workers
//! without a session keep folding by pairing, per C#).

use rustc_hash::FxHashSet as HashSet;
use std::sync::{Arc, Mutex};

thread_local! {
    /// C# `_verifyingAccessors` / `_searchingAccessors`：找访问器时的防重入集。并行 worker
    /// 共用一个适配器，共享一张集会把别的 worker 正在找的同一个访问器当成重入（不折、不认），
    /// 输出随调度变，按线程记。
    static VERIFYING_ACCESSORS: std::cell::RefCell<IndexSet<MethodKey>> =
        std::cell::RefCell::new(IndexSet::default());
    static SEARCHING_ACCESSORS: std::cell::RefCell<IndexSet<(TypeKey, Arc<str>, bool)>> =
        std::cell::RefCell::new(IndexSet::default());
    /// `find_parameter_accessor` 的防环集。原来把占位 `None` 先塞进共享缓存：并行 worker
    /// 在这段窗口里读到占位 `None`，就把别的线程「正在找」当成「没有」，输出随调度变。
    static ACTIVE_PARAMETER_ACCESSORS: std::cell::RefCell<IndexSet<(TypeKey, Arc<str>, bool)>> =
        std::cell::RefCell::new(IndexSet::default());
}

use khymics_core::{FxIndexMap as IndexMap, FxIndexSet as IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, SemanticExpression, SemanticMethod, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};
use khymics_frontend::metadata::DefinitionRange;
use khymics_frontend::metadata::fact_db::FactDb;
use khymics_frontend::metadata::fact_models::{FieldDefinition, MethodDefinition, TypeDefinition};

use super::fact_db_semantic_adapters::{
    FIELD_ATTRIBUTE_FIELD_ACCESS_MASK, FIELD_ATTRIBUTE_PUBLIC, FIELD_ATTRIBUTE_STATIC,
    FactDbSemanticAdapters,
};
use super::inlined_accessors::{
    IInlinedAccessorPolicy, InlinedAccessorBodies, InlinedForwarder, InlinedOverload,
    InlinedTransformingSetter,
};
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::semantic_dump::SemanticDump;

const FIELD_ACCESS_FAMILY_AND_ASSEMBLY: i32 = 0x0002;
const FIELD_ACCESS_ASSEMBLY: i32 = 0x0003;
const FIELD_ACCESS_FAMILY: i32 = 0x0004;
const FIELD_ACCESS_FAMILY_OR_ASSEMBLY: i32 = 0x0005;

// TYPE_ATTRIBUTE_VISIBILITY_MASK 的取值（ECMA-335 II.23.1.15）。
const TYPE_NOT_PUBLIC: i32 = 0;
const TYPE_PUBLIC: i32 = 1;
const TYPE_NESTED_PUBLIC: i32 = 2;
const TYPE_NESTED_PRIVATE: i32 = 3;
const TYPE_NESTED_FAMILY: i32 = 4;
const TYPE_NESTED_ASSEMBLY: i32 = 5;
const TYPE_NESTED_FAMILY_AND_ASSEMBLY: i32 = 6;
const TYPE_NESTED_FAMILY_OR_ASSEMBLY: i32 = 7;

/// System.Object 的成员：返回类型对得上（string ToString、int GetHashCode）也不是访问器，不必提升。
const OBJECT_MEMBERS: [&str; 8] = [
    "ToString",
    "GetHashCode",
    "GetType",
    "Equals",
    "Finalize",
    "MemberwiseClone",
    ".ctor",
    ".cctor",
];

type AccessorBodyLifter = Arc<dyn Fn(&MethodKey) -> Option<SemanticMethod> + Send + Sync>;

/// F3 stand-in for the F8-owned central adapter type (see header note).
pub struct FactDbSemanticAdaptersInlinedAccessors {
    /// NOTE(port): mirrors the central type's `_facts` handle; the lead
    /// folds this into `FactDbSemanticAdapters` at pipeline wiring.
    adapters: Option<Arc<FactDbSemanticAdapters>>,
    /// 提升访问器本体（C# `AccessorBodyLifter`）。
    pub accessor_body_lifter: Option<AccessorBodyLifter>,
    // NOTE(port): C# `StructuredAccessorBodyLifter` returns a Structuring-layer
    // type; deferred to the structuring wave (see header NOTE).
    trivial_accessors: Mutex<IndexMap<MethodKey, bool>>,
    accessed_fields: Mutex<IndexMap<(MethodKey, bool), Option<FieldKey>>>,
    verified_accessors: Mutex<IndexMap<(TypeKey, Arc<str>, bool), Option<MethodKey>>>,
    extension_methods: Mutex<IndexMap<i32, Vec<MethodDefinition>>>,
    static_methods_by_first_param: Mutex<Option<IndexMap<i32, Vec<MethodDefinition>>>>,
    forwarded_sources: Mutex<IndexMap<(u32, String, String), Option<Arc<[i32]>>>>,
    short_overloads: Mutex<IndexMap<(MethodKey, i32, i32), Arc<[InlinedOverload]>>>,
    overload_tails: Mutex<IndexMap<(MethodKey, MethodKey), Option<Arc<[SemanticExpression]>>>>,
    parameter_accessors: Mutex<IndexMap<(TypeKey, Arc<str>, bool), Option<MethodKey>>>,
    transforming_setters:
        Mutex<IndexMap<(i32, String, bool, i32), Arc<[InlinedTransformingSetter]>>>,
    transforming_setter_templates:
        Mutex<IndexMap<(MethodKey, String), Option<Arc<SemanticExpression>>>>,
    can_access_field_cache: Mutex<IndexMap<(FieldKey, TypeKey, Option<TypeKey>), bool>>,
}

impl Default for FactDbSemanticAdaptersInlinedAccessors {
    fn default() -> Self {
        Self {
            adapters: None,
            accessor_body_lifter: None,
            trivial_accessors: Mutex::new(IndexMap::default()),
            accessed_fields: Mutex::new(IndexMap::default()),
            verified_accessors: Mutex::new(IndexMap::default()),
            extension_methods: Mutex::new(IndexMap::default()),
            static_methods_by_first_param: Mutex::new(None),
            forwarded_sources: Mutex::new(IndexMap::default()),
            short_overloads: Mutex::new(IndexMap::default()),
            overload_tails: Mutex::new(IndexMap::default()),
            parameter_accessors: Mutex::new(IndexMap::default()),
            transforming_setters: Mutex::new(IndexMap::default()),
            transforming_setter_templates: Mutex::new(IndexMap::default()),
            can_access_field_cache: Mutex::new(IndexMap::default()),
        }
    }
}

impl FactDbSemanticAdaptersInlinedAccessors {
    /// 诊断：全部缓存的条目数（`IL2CPP_TRACE_CACHES=1`）。
    pub fn cache_sizes(&self) -> String {
        macro_rules! len {
            ($name:literal, $field:ident) => {
                format!(
                    "{}={} ",
                    $name,
                    self.$field.lock().map(|m| m.len()).unwrap_or(0)
                )
            };
        }
        let mut out = String::new();
        out.push_str(&len!("trivial_accessors", trivial_accessors));
        out.push_str(&len!("accessed_fields", accessed_fields));
        out.push_str(&len!("verified_accessors", verified_accessors));
        out.push_str(&len!("extension_methods", extension_methods));
        out.push_str(&len!("forwarded_sources", forwarded_sources));
        out.push_str(&len!("short_overloads", short_overloads));
        out.push_str(&len!("overload_tails", overload_tails));
        out.push_str(&len!("parameter_accessors", parameter_accessors));
        out.push_str(&len!("transforming_setters", transforming_setters));
        out.push_str(&len!("transforming_setter_templates", transforming_setter_templates));
        out
    }

    /// Stand-in constructor over a bare fact db (central adapters built with
    /// all-default callbacks, mirroring C# default parameters).
    pub fn new(facts: Arc<FactDb>) -> Self {
        Self {
            adapters: Some(Arc::new(FactDbSemanticAdapters::from_facts(facts))),
            ..Self::default()
        }
    }

    /// Stand-in constructor over an already-built central adapter instance.
    pub fn from_adapters(adapters: Arc<FactDbSemanticAdapters>) -> Self {
        Self {
            adapters: Some(adapters),
            ..Self::default()
        }
    }

    fn adapters(&self) -> Option<&FactDbSemanticAdapters> {
        self.adapters.as_deref()
    }

    fn trace_accessors() -> bool {
        crate::cached_env!("IL2CPP_TRACE_ACCESSORS") == Some("1")
    }

    /// C# 的提升异常兜底（见 header NOTE(port)）：提升失败按「无本体」处理。
    fn try_lift(lift: &AccessorBodyLifter, accessor: &MethodKey) -> Option<SemanticMethod> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lift(accessor)))
            .ok()
            .flatten()
    }

    fn verifying_insert(&self, accessor: &MethodKey) -> bool {
        VERIFYING_ACCESSORS.with(|set| set.borrow_mut().insert(accessor.clone()))
    }

    fn verifying_remove(&self, accessor: &MethodKey) {
        VERIFYING_ACCESSORS.with(|set| {
            set.borrow_mut().shift_remove(accessor);
        });
    }

    fn resolve_type(&self, index: i32) -> TypeConstraint {
        self.adapters().map_or_else(
            || TypeConstraint::unknown(EvidenceSet::empty()),
            |adapters| adapters.resolve_type(index, &EvidenceSet::empty(), 0),
        )
    }

    fn match_unique_type(&self, key: &TypeKey) -> Option<TypeDefinition> {
        self.adapters()
            .and_then(|adapters| adapters.match_unique_type(key))
            .map(|fact| fact.value)
    }

    fn types_matching(&self, owner: &TypeKey, context: Option<&TypeKey>) -> Vec<TypeDefinition> {
        self.adapters().map_or_else(Vec::new, |adapters| {
            adapters
                .types_matching(owner, context)
                .into_iter()
                .map(|fact| fact.value)
                .collect()
        })
    }

    /// 声明类型键解析不到唯一定义时的回退（`TryParsePrintedGenericDefinition`）。
    fn field_declaring_type(&self, key: &TypeKey) -> Option<TypeDefinition> {
        self.match_unique_type(key).or_else(|| {
            PrintedGenericTypeKeys::looks_generic(key)
                .then(|| {
                    self.adapters()
                        .and_then(|adapters| adapters.try_parse_printed_generic_definition(key))
                        .map(|fact| fact.value)
                })
                .flatten()
        })
    }

    fn type_definition(&self, index: i32) -> Option<TypeDefinition> {
        self.adapters()
            .and_then(|adapters| adapters.type_definition(index))
            .map(|fact| fact.value)
    }

    fn method_definition_at(&self, index: i32) -> Option<MethodDefinition> {
        self.adapters()
            .and_then(|adapters| adapters.method_definition(index))
            .map(|fact| fact.value)
    }

    fn field_definition_at(&self, index: i32) -> Option<FieldDefinition> {
        self.adapters()
            .and_then(|adapters| adapters.field_definition(index))
            .map(|fact| fact.value)
    }

    fn outlining_field_by_token(&self, assembly: &str, token: u32) -> Option<FieldDefinition> {
        self.adapters()
            .and_then(|adapters| adapters.field_definition_by_token(assembly, token))
    }

    fn range(&self, methods: DefinitionRange) -> Vec<MethodDefinition> {
        let mut found: Vec<MethodDefinition> = Vec::new();
        let mut index = methods.start;
        let end = methods.start + methods.count;
        while index < end {
            if let Some(method) = self.method_definition_at(index) {
                found.push(method);
            }
            index += 1;
        }
        found
    }

    fn field_named(&self, ty: &TypeDefinition, field_name: &str) -> Option<FieldDefinition> {
        let mut index = ty.fields.start;
        let end = ty.fields.start + ty.fields.count;
        while index < end {
            if let Some(field) = self.field_definition_at(index)
                && field.name == field_name
            {
                return Some(field);
            }
            index += 1;
        }
        None
    }

    /// C# central `FieldAccess` (FactDbSemanticAdapters.cs 6749-6753); see the
    /// header NOTE(port) on the unpopulated `Attributes` gap.
    fn field_access(&self, field: &FieldDefinition) -> Option<i32> {
        let index = field.type_index?;
        let model = self
            .adapters()
            .and_then(|adapters| adapters.type_model(index))?;
        Some(model.value.attributes & FIELD_ATTRIBUTE_FIELD_ACCESS_MASK)
    }

    /// C# central `IsStaticField` (FactDbSemanticAdapters.cs 6737-6740); see
    /// the header NOTE(port) on the unpopulated `Attributes` gap.
    fn is_static_field(&self, field: &FieldDefinition) -> bool {
        let Some(index) = field.type_index else {
            return false;
        };
        self.adapters()
            .and_then(|adapters| adapters.type_model(index))
            .is_some_and(|model| model.value.attributes & FIELD_ATTRIBUTE_STATIC != 0)
    }

    fn enclosing_types(&self, site: &TypeDefinition) -> Vec<TypeDefinition> {
        let mut chain: Vec<TypeDefinition> = vec![site.clone()];
        let mut seen: HashSet<i32> = HashSet::default();
        seen.insert(site.index);
        let mut current = site.clone();
        while let Some(outer) = current.declaring_type_index {
            if !seen.insert(outer) {
                break;
            }
            let Some(next) = self.type_definition(outer) else {
                break;
            };
            current = next;
            chain.push(current.clone());
        }
        chain
    }

    fn definition_key(ty: &TypeDefinition) -> TypeKey {
        TypeKey::new(
            ty.assembly_name.clone(),
            ty.namespace.clone(),
            ty.name.clone(),
        )
    }

    /// 字段的声明类型键：嵌套类型带外层全名作命名空间（`List`1.Enumerator`）。
    /// Mirrors the central `declaring_type_key` helper (generic-constraints
    /// partial); `type_key_for` is the nested-aware spelling.
    fn declaring_type_key(&self, declaring: &TypeDefinition) -> TypeKey {
        self.adapters()
            .and_then(|adapters| adapters.type_key_for(declaring.index))
            .unwrap_or_else(|| Self::definition_key(declaring))
    }

    /// NOTE(port): local mirror of C# `IsAssignableTo` (see header NOTE).
    fn is_assignable_to(&self, ty: &TypeKey, target: &TypeKey) -> Option<bool> {
        if ty == target {
            return Some(true);
        }
        self.adapters()
            .and_then(|adapters| adapters.assignable_by_hierarchy(ty, target))
    }

    fn same_assembly_name(left: &str, right: &str) -> bool {
        !left.is_empty()
            && !right.is_empty()
            && Self::strip_dll(left).eq_ignore_ascii_case(Self::strip_dll(right))
    }

    fn strip_dll(name: &str) -> &str {
        match name.len().checked_sub(4) {
            Some(cut) if name[cut..].eq_ignore_ascii_case(".dll") => &name[..cut],
            _ => name,
        }
    }

    fn receiver_within(
        &self,
        receiver_type: Option<&TypeConstraint>,
        site: &TypeDefinition,
    ) -> bool {
        matches!(receiver_type, Some(TypeConstraint::ManagedReference { ty: Some(receiver), .. })
            if self.is_assignable_to(receiver, &Self::definition_key(site)) == Some(true))
    }

    fn can_access_member(
        &self,
        owner: &TypeDefinition,
        mask: i32,
        is_static: bool,
        site: &TypeDefinition,
        receiver_type: Option<&TypeConstraint>,
    ) -> bool {
        // 声明类型与它的嵌套类型（显示类、状态机、手写内部类）里任何访问级别都可见。
        let enclosing = self.enclosing_types(site);
        if enclosing.iter().any(|ty| ty.index == owner.index) {
            return true;
        }

        let same_assembly = Self::same_assembly_name(&owner.assembly_name, &site.assembly_name);
        // 接收者的约束只管实例成员；protected 静态成员在派生类型里直接可见。
        let derived = |enclosing: &[TypeDefinition]| {
            enclosing.iter().any(|ty| {
                self.is_assignable_to(&Self::definition_key(ty), &Self::definition_key(owner))
                    == Some(true)
                    && (is_static || self.receiver_within(receiver_type, ty))
            })
        };
        let member = match mask {
            FIELD_ACCESS_ASSEMBLY => same_assembly,
            FIELD_ACCESS_FAMILY_AND_ASSEMBLY => same_assembly && derived(&enclosing),
            FIELD_ACCESS_FAMILY => derived(&enclosing),
            FIELD_ACCESS_FAMILY_OR_ASSEMBLY => same_assembly || derived(&enclosing),
            FIELD_ATTRIBUTE_PUBLIC => true,
            _ => false,
        };
        member && self.type_accessible(owner, site, &enclosing)
    }

    /// <summary>
    /// 成员的可访问域还要与声明类型（及其各层外层）的可访问域相交（C# 规范 §7.5.3）：私有嵌套类里的公开字段
    /// （`<c>private static class HelperHolder { public static T Helper; }</c>`）只在外层类型里写得出来。
    /// 沿外层链逐层看可见性位：private 要使用处在外层类型里，protected 要在外层类型或它的派生类型里（外层自己也算），
    /// internal 要同程序集。可见性位或程序集名缺失的不设限（照旧）。
    /// </summary>
    fn type_accessible(
        &self,
        owner: &TypeDefinition,
        site: &TypeDefinition,
        enclosing: &[TypeDefinition],
    ) -> bool {
        let same_assembly = owner.assembly_name.is_empty()
            || site.assembly_name.is_empty()
            || Self::same_assembly_name(&owner.assembly_name, &site.assembly_name);
        self.enclosing_types(owner).iter().all(|ty| {
            let container = ty
                .declaring_type_index
                .and_then(|outer| self.type_definition(outer));
            let within = || {
                container.as_ref().is_some_and(|container| {
                    enclosing.iter().any(|item| item.index == container.index)
                })
            };
            let derived = || {
                container.as_ref().is_some_and(|container| {
                    enclosing.iter().any(|item| {
                        self.is_assignable_to(
                            &Self::definition_key(item),
                            &Self::definition_key(container),
                        ) == Some(true)
                    })
                })
            };
            match ty.visibility {
                Some(TYPE_NOT_PUBLIC) | Some(TYPE_NESTED_ASSEMBLY) => same_assembly,
                Some(TYPE_NESTED_PRIVATE) => within(),
                Some(TYPE_NESTED_FAMILY) => derived(),
                Some(TYPE_NESTED_FAMILY_AND_ASSEMBLY) => same_assembly && derived(),
                Some(TYPE_NESTED_FAMILY_OR_ASSEMBLY) => same_assembly || derived(),
                _ => true,
            }
        })
    }

    /// 声明类型及各层外层都是公开的（可见性位缺失的不设限）：公开字段在哪儿都写得出来。
    fn publicly_visible(&self, ty: &TypeDefinition) -> bool {
        self.enclosing_types(ty).iter().all(|item| {
            matches!(
                item.visibility,
                None | Some(TYPE_PUBLIC) | Some(TYPE_NESTED_PUBLIC)
            )
        })
    }

    fn method_key(declaring: TypeKey, method: &MethodDefinition) -> MethodKey {
        let mut key = MethodKey::new(declaring, method.name.clone());
        if let Some(token) = method.token {
            key = key.with_token(token);
        }
        key
    }

    /// 键对上的方法定义（按 token；调用目标解出来的键都带 token）。
    fn method_definition_of(&self, key: &MethodKey) -> Option<MethodDefinition> {
        let token = key.token?;
        let ty = self.match_unique_type(&key.declaring_type)?;
        self.range(ty.methods)
            .into_iter()
            .find(|method| method.token == Some(token))
    }

    fn lift_overload(&self, overload: &MethodKey) -> Option<SemanticMethod> {
        let lift = self.accessor_body_lifter.clone()?;
        if !self.verifying_insert(overload) {
            return None;
        }
        let body = Self::try_lift(&lift, overload);
        self.verifying_remove(overload);
        body
    }

    /// 较短重载本体补上的固定尾部；与使用处无关，按两头缓存。
    fn overload_tail_of(
        &self,
        overload: &MethodKey,
        callee: &MethodKey,
        callee_is_static: bool,
        parameters: i32,
    ) -> Option<Arc<[SemanticExpression]>> {
        let cache_key = (overload.clone(), callee.clone());
        if let Some(known) = self
            .overload_tails
            .lock()
            .expect("overload_tails poisoned")
            .get(&cache_key)
            .cloned()
        {
            return known;
        }

        let body = self.lift_overload(overload);
        let tail = body
            .as_ref()
            .map(|body| {
                InlinedAccessorBodies::overload_tail(body, callee, callee_is_static, parameters)
            })
            .flatten();
        if body.is_some() {
            self.overload_tails
                .lock()
                .expect("overload_tails poisoned")
                .insert(cache_key, tail.clone());
        }

        if Self::trace_accessors() {
            let suffix = match (&body, &tail) {
                (None, _) => "no-body".to_string(),
                (Some(_), Some(values)) => format!("tail {}", values.len()),
                (Some(_), None) => "not-forwarder".to_string(),
            };
            eprintln!(
                "[overload] {}::{} → {} {}",
                overload.declaring_type.name, overload.name, callee.name, suffix
            );
            if body.is_some() && tail.is_none() {
                if let Some(body) = &body {
                    eprintln!("{}", SemanticDump::render(body));
                }
            }
        }

        tail
    }

    /// <summary>
    /// 返回类型先粗筛一道（只为少提升几个本体，判据是本体核验）：两边都归得了类时要同类——void、几位的整数（含 bool / 枚举）、
    /// 几位的浮点、同名的值类型、引用、托管引用（byref）、原生指针。引用类型双方均已知具体类型且双向均不可赋时直接排除。
    /// </summary>
    fn same_return_type(&self, method: &MethodDefinition, return_type: &TypeConstraint) -> bool {
        let Some(index) = method.return_type_index else {
            return true;
        };

        let declared_type = self.resolve_type(index);
        let (Some(declared), Some(actual)) = (
            Self::return_category(&declared_type),
            Self::return_category(return_type),
        ) else {
            return true;
        };

        if declared != actual {
            return false;
        }

        if let (
            TypeConstraint::ManagedReference {
                ty: Some(declared_ref),
                ..
            },
            TypeConstraint::ManagedReference {
                ty: Some(actual_ref),
                ..
            },
        ) = (&declared_type, return_type)
            && !TypeKey::same_definition(declared_ref, actual_ref)
            && self.is_assignable_to(actual_ref, declared_ref) == Some(false)
            && self.is_assignable_to(declared_ref, actual_ref) == Some(false)
        {
            return false;
        }

        true
    }

    fn return_category(ty: &TypeConstraint) -> Option<String> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Void" =>
            {
                Some("void".to_string())
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Boolean" =>
            {
                Some("int1".to_string())
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Byte" | "SByte") =>
            {
                Some("int8".to_string())
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Int16" | "UInt16" | "Char") =>
            {
                Some("int16".to_string())
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Int32" | "UInt32") =>
            {
                Some("int32".to_string())
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Int64" | "UInt64") =>
            {
                Some("int64".to_string())
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Single" =>
            {
                Some("float32".to_string())
            }
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Double" =>
            {
                Some("float64".to_string())
            }
            TypeConstraint::ManagedValue { ty: value, .. } => {
                let stem = value.name.split(['`', '<']).next().unwrap_or_default();
                Some(format!("value {stem}"))
            }
            TypeConstraint::Integer { width, .. } => Some(format!("int{width}")),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } => Some(format!("int{width}")),
                _ => None,
            },
            TypeConstraint::Float { width, .. } => Some(format!("float{width}")),
            TypeConstraint::ManagedReference { .. } => Some("ref".to_string()),
            TypeConstraint::ManagedByRef { .. } => Some("byref".to_string()),
            TypeConstraint::NativePointer { .. } | TypeConstraint::FunctionPointer { .. } => {
                Some("ptr".to_string())
            }
            _ => None,
        }
    }

    /// <summary>同程序集里头一个形参就是 <paramref name="owner"/> 的静态扩展方法（有自定义特性目录时按 <c>[ExtensionAttribute]</c> 精确筛，避免把 <c>File.Exists(string)</c> / <c>Profiler.GetRuntimeMemorySizeLong(Object)</c> 等普通静态工具误当扩展方法全量反编译）。按类型缓存。</summary>
    fn extension_methods_of(&self, owner: &TypeDefinition) -> Vec<MethodDefinition> {
        if let Some(known) = self
            .extension_methods
            .lock()
            .expect("extension_methods poisoned")
            .get(&owner.index)
            .cloned()
        {
            return known;
        }

        let needs_build = self
            .static_methods_by_first_param
            .lock()
            .expect("static_methods_by_first_param poisoned")
            .is_none();
        if needs_build {
            let mut index: IndexMap<i32, Vec<MethodDefinition>> = IndexMap::default();
            if let Some(adapters) = self.adapters() {
                for fact in adapters.facts().methods().values() {
                    let method = &fact.value;
                    let Some(first_index) = method.parameter_type_indices.first().copied() else {
                        continue;
                    };
                    if method.is_static != Some(true) {
                        continue;
                    }
                    let Some(first) = adapters.type_model(first_index) else {
                        continue;
                    };
                    let Some(first_type_index) = first.value.type_definition_index else {
                        continue;
                    };
                    let Some(host) = self.type_definition(method.declaring_type_index) else {
                        continue;
                    };
                    if host.is_value_type_flag == Some(true) {
                        continue;
                    }
                    index
                        .entry(first_type_index)
                        .or_default()
                        .push(method.clone());
                }
            }
            *self
                .static_methods_by_first_param
                .lock()
                .expect("static_methods_by_first_param poisoned") = Some(index);
        }

        let candidates: Vec<MethodDefinition> = {
            let guard = self
                .static_methods_by_first_param
                .lock()
                .expect("static_methods_by_first_param poisoned");
            guard
                .as_ref()
                .and_then(|index| index.get(&owner.index))
                .cloned()
                .unwrap_or_default()
        };

        let mut found: Vec<MethodDefinition> = Vec::new();
        // NOTE(port): C# filters through `CustomAttributes.IsExtensionMethod`
        // when a catalog is installed; no Rust catalog type exists (see
        // header NOTE), so the unfiltered branch runs unconditionally.
        for method in &candidates {
            let Some(host) = self.type_definition(method.declaring_type_index) else {
                continue;
            };
            if !Self::same_assembly_name(&host.assembly_name, &owner.assembly_name) {
                continue;
            }
            found.push(method.clone());
        }

        self.extension_methods
            .lock()
            .expect("extension_methods poisoned")
            .insert(owner.index, found.clone());
        found
    }

    /// <summary>转发方法本体里各形参的来处（<see cref="InlinedAccessorBodies.ForwardedSources"/>）；提升不了或不是转发为 null。按两头缓存。</summary>
    fn forwarded_sources_of(
        &self,
        forwarder: &MethodKey,
        callee: &MethodKey,
        callee_is_static: bool,
        parameters: i32,
        dispatch: Option<CallDispatch>,
    ) -> Option<Arc<[i32]>> {
        let arguments = callee
            .generic_arguments
            .iter()
            .map(|argument| argument.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let dispatch_text = dispatch
            .map(|dispatch| format!("{dispatch:?}"))
            .unwrap_or_default();
        let key = (
            forwarder.token.unwrap_or(0),
            format!(
                "{}::{}",
                forwarder.declaring_type.full_name(),
                forwarder.name
            ),
            format!("{callee}<{arguments}>/{dispatch_text}"),
        );
        if let Some(known) = self
            .forwarded_sources
            .lock()
            .expect("forwarded_sources poisoned")
            .get(&key)
            .cloned()
        {
            return known;
        }

        let lift = self.accessor_body_lifter.clone()?;
        if !self.verifying_insert(forwarder) {
            return None;
        }
        let body = Self::try_lift(&lift, forwarder);
        let sources = body
            .as_ref()
            .map(|body| {
                InlinedAccessorBodies::forwarded_sources(
                    body,
                    callee,
                    callee_is_static,
                    parameters,
                    dispatch,
                )
            })
            .flatten();
        self.forwarded_sources
            .lock()
            .expect("forwarded_sources poisoned")
            .insert(key, sources.clone());
        if Self::trace_accessors() {
            let suffix = match (&body, &sources) {
                (None, _) => "no-body".to_string(),
                (Some(_), Some(found)) => format!(
                    "[{}]",
                    found
                        .iter()
                        .map(|source| source.to_string())
                        .collect::<Vec<_>>()
                        .join(",")
                ),
                (Some(_), None) => "not-forwarder".to_string(),
            };
            eprintln!(
                "[forwarder] {}::{} → {}::{} {}",
                forwarder.declaring_type.name,
                forwarder.name,
                callee.declaring_type.name,
                callee.name,
                suffix
            );
        }
        self.verifying_remove(forwarder);
        sources
    }

    fn accessor_slot(&self, accessor: &MethodKey) -> Option<u16> {
        let ty = self.match_unique_type(&accessor.declaring_type)?;
        for method in self.range(ty.methods) {
            if method.token == accessor.token && method.name.as_str() == &*accessor.name {
                return method.slot;
            }
        }
        None
    }

    /// 类型下标解出来就是 <paramref name="type"/> 自己（值类型或类）。
    fn is_own_type(&self, type_index: Option<i32>, ty: &TypeDefinition) -> bool {
        let Some(index) = type_index else {
            return false;
        };
        let resolved = match self.resolve_type(index) {
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference),
            _ => None,
        };
        resolved
            .is_some_and(|resolved| TypeKey::same_definition(&resolved, &Self::definition_key(ty)))
    }

    fn find_parameter_accessor(&self, field: &FieldKey, factory: bool) -> Option<MethodKey> {
        let key = (field.declaring_type.clone(), field.name.clone(), factory);
        if let Some(known) = self
            .parameter_accessors
            .lock()
            .expect("parameter_accessors poisoned")
            .get(&key)
            .cloned()
        {
            return known;
        }
        let lift = self.accessor_body_lifter.clone()?;
        let ty = self.match_unique_type(&field.declaring_type)?;
        let definition = self.field_named(&ty, &field.name)?;
        if self.is_static_field(&definition) {
            self.parameter_accessors
                .lock()
                .expect("parameter_accessors poisoned")
                .insert(key, None);
            return None;
        }

        // 候选的本体里又碰到同一个字段：这次不折（防环按线程记，不往共享缓存塞占位 None）。
        if !ACTIVE_PARAMETER_ACCESSORS.with(|active| active.borrow_mut().insert(key.clone())) {
            return None;
        }
        // 只有这一个实例字段的结构体：读它就是把整颗值换个类型看、写它就是写整颗值，两种访问器编出来都可以是恒等。
        let wrapper = self
            .adapters()
            .and_then(|adapters| {
                adapters.value_type_instance_fields_port(&Self::definition_key(&ty), None)
            })
            .is_some_and(|fields| fields.len() == 1);
        if factory && !wrapper {
            ACTIVE_PARAMETER_ACCESSORS.with(|active| {
                active.borrow_mut().shift_remove(&key);
            });
            self.parameter_accessors
                .lock()
                .expect("parameter_accessors poisoned")
                .insert(key, None);
            return None;
        }

        let mut candidates = self.range(ty.methods);
        if !factory {
            let mut extensions: Vec<MethodDefinition> = self
                .extension_methods_of(&ty)
                .into_iter()
                .filter(|method| method.declaring_type_index != ty.index)
                .collect();
            extensions.sort_by(|left, right| {
                let left_rank = left.access == Some(FIELD_ATTRIBUTE_PUBLIC)
                    && self
                        .type_definition(left.declaring_type_index)
                        .is_some_and(|host| self.publicly_visible(&host));
                let right_rank = right.access == Some(FIELD_ATTRIBUTE_PUBLIC)
                    && self
                        .type_definition(right.declaring_type_index)
                        .is_some_and(|host| self.publicly_visible(&host));
                right_rank.cmp(&left_rank).then_with(|| {
                    left.token
                        .unwrap_or(u32::MAX)
                        .cmp(&right.token.unwrap_or(u32::MAX))
                })
            });
            candidates.extend(extensions);
        }

        for method in &candidates {
            if method.is_static != Some(true)
                || method.generic_arity != 0
                || method.parameter_type_indices.len() != 1
            {
                continue;
            }
            let Some(host) = self.type_definition(method.declaring_type_index) else {
                continue;
            };
            let signature_mismatch = if factory {
                !self.same_field_parameter_type(&definition, method)
                    || !self.is_own_type(method.return_type_index, &ty)
            } else {
                !self.is_own_type(method.parameter_type_indices.first().copied(), &ty)
                    || !self.same_field_return_type(&definition, method)
            };
            if signature_mismatch {
                continue;
            }

            let accessor = Self::method_key(Self::definition_key(&host), method);
            if !self.verifying_insert(&accessor) {
                continue;
            }
            let body = Self::try_lift(&lift, &accessor);
            self.verifying_remove(&accessor);

            let verified = body.as_ref().is_some_and(|body| {
                if InlinedAccessorBodies::returns_its_parameter(body) {
                    wrapper && host.index == ty.index
                } else {
                    InlinedAccessorBodies::parameter_getter_field(body)
                        .is_some_and(|read| read.name == field.name)
                }
            });
            if Self::trace_accessors() {
                let verdict = match (&body, verified) {
                    (None, _) => "no-body",
                    (Some(_), true) => "yes",
                    (Some(_), false) => "no",
                };
                eprintln!(
                    "[accessor-parameter] {}::{} {} {} → {}",
                    host.name,
                    method.name,
                    if factory { "factory" } else { "get" },
                    field.name,
                    verdict
                );
                if body.is_some() && !verified {
                    if let Some(body) = &body {
                        eprintln!("{}", SemanticDump::render(body));
                    }
                }
            }

            if verified {
                ACTIVE_PARAMETER_ACCESSORS.with(|active| {
                    active.borrow_mut().shift_remove(&key);
                });
                self.parameter_accessors
                    .lock()
                    .expect("parameter_accessors poisoned")
                    .insert(key.clone(), Some(accessor.clone()));
                return Some(accessor);
            }
        }

        ACTIVE_PARAMETER_ACCESSORS.with(|active| {
            active.borrow_mut().shift_remove(&key);
        });
        self.parameter_accessors
            .lock()
            .expect("parameter_accessors poisoned")
            .insert(key, None);
        None
    }

    /// <summary>
    /// 声明类型上同静态性、签名对得上的方法逐个提升，留下本体恰好读写这个字段的。
    /// 几个都是时语义一样，按非虚优先（虚的那个可能被派生类型改写）、再按名字对得上，同级取 token 小的。
    /// 静态字段在声明类型上找不到时再由内向外找各层外层：私有嵌套类的字段由外层的静态方法转出去
    /// （`<c>public static T GetInstance() =&gt; HelperHolder.Helper;</c>`）。
    /// </summary>
    fn search_trivial_accessor(
        &self,
        ty: &TypeDefinition,
        field_name: &str,
        is_static: bool,
        setter: bool,
    ) -> Option<MethodKey> {
        // 公开字段（外层也都公开）在哪儿都写得出来：使用处的类型认不出（闸门因此放行）时也不找。
        let definition = self.field_named(ty, field_name)?;
        if self.is_static_field(&definition) != is_static
            || (self.field_access(&definition) == Some(FIELD_ATTRIBUTE_PUBLIC)
                && self.publicly_visible(ty))
        {
            return None;
        }

        let hosts = if is_static {
            self.enclosing_types(ty)
        } else {
            vec![ty.clone()]
        };
        for host in &hosts {
            if let Some(found) =
                self.search_trivial_accessor_in_host(host, ty, &definition, is_static, setter)
            {
                return Some(found);
            }
        }

        None
    }

    fn search_trivial_accessor_in_host(
        &self,
        host: &TypeDefinition,
        ty: &TypeDefinition,
        definition: &FieldDefinition,
        is_static: bool,
        setter: bool,
    ) -> Option<MethodKey> {
        let field_name = &definition.name;
        let mut best: Option<MethodKey> = None;
        let mut best_rank: i32 = -1;
        let mut index = host.methods.start;
        let end = host.methods.start + host.methods.count;
        while index < end {
            let Some(method) = self.method_definition_at(index) else {
                index += 1;
                continue;
            };
            index += 1;

            // 静态与否不知道（BCL 的方法表常没这一位）的也提升：本体自己会说（静态字段只认静态本体读）。
            if method.is_static.is_some_and(|known| known != is_static)
                || method.generic_arity != 0
                || Self::is_object_member(&method.name)
            {
                continue;
            }
            // setter 不按返回类型筛：链式 setter 写完返回 this（config.enableUserPrivacyDialog(true)），本体核验认它。
            let signature_matches = if setter {
                method.parameters.count == 1 && self.same_field_parameter_type(definition, &method)
            } else {
                method.parameters.count == 0
                    && (self.same_field_return_type(definition, &method)
                        || self.returns_supertype_of_field(definition, &method))
            };
            if !signature_matches {
                continue;
            }

            let accessor = Self::method_key(self.declaring_type_key(host), &method);
            // 静态本体读写的 T.f 要是这个字段自己的类型（同名字段别的类型也可能有）。
            let Some(accessed) = self.accessed_field(&accessor, setter) else {
                continue;
            };
            if &*accessed.name != field_name.as_str()
                || (is_static
                    && !TypeKey::same_definition(
                        &accessed.declaring_type,
                        &Self::definition_key(ty),
                    )
                    && self
                        .match_unique_type(&accessed.declaring_type)
                        .is_none_or(|matched| matched.index != ty.index))
            {
                continue;
            }

            let stem = if setter {
                Self::setter_stem(&method.name)
            } else {
                Self::getter_stem(&method.name)
            };
            let rank = (if method.slot.is_none() { 2 } else { 0 })
                + stem.is_some_and(|stem| Self::getter_name_matches(&stem, field_name)) as i32;
            if rank > best_rank {
                best = Some(accessor);
                best_rank = rank;
            }
        }

        best
    }

    /// <summary>
    /// getter 返回的是字段类型的基类 / 接口（`<c>StringComparer Ordinal =&gt; s_ordinal</c>`，字段是 OrdinalComparer）：
    /// 两边都是引用类型、字段类型能赋给返回类型。本体照样要核验恰好读这个字段。
    /// </summary>
    fn returns_supertype_of_field(
        &self,
        field: &FieldDefinition,
        method: &MethodDefinition,
    ) -> bool {
        let (Some(field_index), Some(return_index)) = (field.type_index, method.return_type_index)
        else {
            return false;
        };
        let field_type = self.resolve_type(field_index);
        let return_type = self.resolve_type(return_index);
        matches!((&field_type, &return_type),
            (TypeConstraint::ManagedReference { ty: Some(field_key), .. },
             TypeConstraint::ManagedReference { ty: Some(return_key), .. })
            if self.is_assignable_to(field_key, return_key) == Some(true))
    }

    /// <summary>访问器本体恰好读（setter：写）的那个字段；提升不了、或不止一次读写时为 null。按访问器缓存。</summary>
    fn accessed_field(&self, accessor: &MethodKey, setter: bool) -> Option<FieldKey> {
        let cache_key = (accessor.clone(), setter);
        if let Some(known) = self
            .accessed_fields
            .lock()
            .expect("accessed_fields poisoned")
            .get(&cache_key)
            .cloned()
        {
            return known;
        }

        let lift = self.accessor_body_lifter.clone()?;
        if !self.verifying_insert(accessor) {
            return None;
        }
        let body = Self::try_lift(&lift, accessor);
        let field = body.as_ref().and_then(|body| {
            if setter {
                InlinedAccessorBodies::trivial_setter_field(body)
            } else {
                InlinedAccessorBodies::trivial_getter_field(body)
            }
        });
        self.accessed_fields
            .lock()
            .expect("accessed_fields poisoned")
            .insert(cache_key, field.clone());
        if Self::trace_accessors() {
            let suffix = match (&body, &field) {
                (None, _) => "no-body".to_string(),
                (Some(_), Some(accessed)) => accessed.name.to_string(),
                (Some(_), None) => "not-trivial".to_string(),
            };
            eprintln!(
                "[accessor-body] {}::{} {} → {}",
                accessor.declaring_type.name,
                accessor.name,
                if setter { "set" } else { "get" },
                suffix
            );
            if body.is_some() && field.is_none() {
                if let Some(body) = &body {
                    eprintln!("{}", SemanticDump::render(body));
                }
            }
        }
        self.verifying_remove(accessor);
        field
    }

    fn same_field_return_type(&self, field: &FieldDefinition, method: &MethodDefinition) -> bool {
        self.same_type_index(field.type_index, method.return_type_index)
    }

    fn same_field_parameter_type(
        &self,
        field: &FieldDefinition,
        method: &MethodDefinition,
    ) -> bool {
        method.parameter_type_indices.len() == 1
            && self.same_type_index(
                field.type_index,
                method.parameter_type_indices.first().copied(),
            )
    }

    fn same_type_index(&self, left: Option<i32>, right: Option<i32>) -> bool {
        if let (Some(a), Some(b)) = (left, right)
            && a == b
        {
            return true;
        }

        let (Some(first), Some(second)) = (left, right) else {
            return false;
        };

        let left_type = self.resolve_type(first);
        let right_type = self.resolve_type(second);
        if TypeConstraintShape::same(Some(&left_type), Some(&right_type)) && !left_type.is_unknown()
        {
            return true;
        }

        // CLI：System.Boolean 和 ELEMENT_TYPE_BOOLEAN（宽 1 的无符号整数）是同一种。
        Self::is_boolean_like(&left_type) && Self::is_boolean_like(&right_type)
    }

    fn is_boolean_like(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { width: 1, .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => {
                key.namespace.as_ref() == "System" && key.name.as_ref() == "Boolean"
            }
            TypeConstraint::Enum { ty: key, .. } => {
                key.namespace.as_ref() == "System" && key.name.as_ref() == "Boolean"
            }
            _ => false,
        }
    }

    fn getter_stem(name: &str) -> Option<String> {
        if name.starts_with("get_") && name.len() > 4 {
            return Some(name[4..].to_string());
        }

        if name.len() > 3
            && name.starts_with("Get")
            && name[3..].chars().next().is_some_and(|ch| ch.is_uppercase())
        {
            return Some(name[3..].to_string());
        }

        // IsEnabled / IsActive：C# 里常见的布尔查询，il2cpp 会内联成读 _isEnabled。
        (name.len() > 2
            && name.starts_with("Is")
            && name[2..].chars().next().is_some_and(|ch| ch.is_uppercase()))
        .then(|| name.to_string())
    }

    fn setter_stem(name: &str) -> Option<String> {
        if name.starts_with("set_") && name.len() > 4 {
            return Some(name[4..].to_string());
        }

        (name.len() > 3
            && name.starts_with("Set")
            && name[3..].chars().next().is_some_and(|ch| ch.is_uppercase()))
        .then(|| name[3..].to_string())
    }

    fn getter_name_matches(stem: &str, field: &str) -> bool {
        let folded = field.to_lowercase();
        let stem_folded = stem.to_lowercase();
        if folded == stem_folded || folded == format!("_{stem_folded}") {
            return true;
        }

        // BCL 集合：get_Count 内联成读 _size / _count，不是 _Count。
        if stem == "Count" && matches!(field, "_size" | "_count") {
            return true;
        }

        if field.len() > stem.len() && folded.ends_with(&stem_folded) {
            return true;
        }

        let mut chars = stem.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        let camel: String = first.to_lowercase().chain(chars).collect();
        field == format!("_{camel}") || field.ends_with(&camel)
    }

    fn is_object_member(name: &str) -> bool {
        OBJECT_MEMBERS.contains(&name)
    }
}

impl IInlinedAccessorPolicy for FactDbSemanticAdaptersInlinedAccessors {
    fn can_access_field_directly(
        &self,
        field: &FieldKey,
        context: &TypeKey,
        receiver_type: Option<&TypeConstraint>,
    ) -> bool {
        let receiver_key: Option<TypeKey> = match receiver_type {
            Some(TypeConstraint::ManagedReference { ty: Some(receiver), .. }) => {
                Some(receiver.clone())
            }
            _ => None,
        };
        let cache_key = (field.clone(), context.clone(), receiver_key);
        if let Some(cached) = self
            .can_access_field_cache
            .lock()
            .ok()
            .and_then(|cache| cache.get(&cache_key).copied())
        {
            return cached;
        }
        let computed = self.can_access_field_directly_uncached(field, context, receiver_type);
        if let Ok(mut cache) = self.can_access_field_cache.lock() {
            cache.insert(cache_key, computed);
        }
        computed
    }

    fn is_trivial_accessor(&self, accessor: &MethodKey, field: &FieldKey, setter: bool) -> bool {
        let Some(lift) = self.accessor_body_lifter.clone() else {
            return true;
        };

        if let Some(known) = self
            .trivial_accessors
            .lock()
            .expect("trivial_accessors poisoned")
            .get(accessor)
            .copied()
        {
            return known;
        }

        // 正在核验它自己（本体里又碰到同一字段）：这次不折，也不缓存。
        if !self.verifying_insert(accessor) {
            return false;
        }

        let body = Self::try_lift(&lift, accessor);
        let verdict = body.as_ref().is_some_and(|body| {
            if setter {
                InlinedAccessorBodies::is_trivial_setter(body, &field.name)
            } else {
                InlinedAccessorBodies::is_trivial_getter(body, &field.name)
            }
        });
        self.trivial_accessors
            .lock()
            .expect("trivial_accessors poisoned")
            .insert(accessor.clone(), verdict);
        if Self::trace_accessors() {
            let state = match (&body, verdict) {
                (None, _) => "no-body",
                (Some(_), true) => "trivial",
                (Some(_), false) => "non-trivial",
            };
            let slot = self
                .accessor_slot(accessor)
                .map(|slot| slot.to_string())
                .unwrap_or_else(|| "-".to_string());
            eprintln!(
                "[accessor] {}::{} ← {}.{} {} {} slot={}",
                accessor.declaring_type.full_name(),
                accessor.name,
                field.declaring_type.name,
                field.name,
                if setter { "set" } else { "get" },
                state,
                slot
            );
            if body.is_some() && !verdict {
                if let Some(body) = &body {
                    eprintln!("{}", SemanticDump::render(body));
                }
            }
        }
        self.verifying_remove(accessor);
        verdict
    }

    fn find_trivial_accessor(
        &self,
        field: &FieldKey,
        is_static: bool,
        setter: bool,
    ) -> Option<MethodKey> {
        // 自动属性的后备字段与名字配对一致不折：发射端本来就把它写成属性名。
        if self.accessor_body_lifter.is_none()
            || field.name.is_empty()
            || field.name.contains("k__BackingField")
        {
            return None;
        }
        let key = (field.declaring_type.clone(), field.name.clone(), setter);
        if let Some(known) = self
            .verified_accessors
            .lock()
            .expect("verified_accessors poisoned")
            .get(&key)
            .cloned()
        {
            return known;
        }
        let Some(ty) = self.field_declaring_type(&field.declaring_type) else {
            return None;
        };

        // 正在找它（候选的本体里又读写了同一字段）：这次不折，也不缓存。
        if !SEARCHING_ACCESSORS.with(|set| set.borrow_mut().insert(key.clone())) {
            return None;
        }

        let started = std::time::Instant::now();
        let found = self.search_trivial_accessor(&ty, &field.name, is_static, setter);
        if crate::cached_env!("IL2CPP_TRACE_PERF") == Some("1") {
            eprintln!(
                "[accessor-search] {}.{} {} -> {} ({}ms)",
                ty.name,
                field.name,
                if setter { "set" } else { "get" },
                found.as_ref().map(|m| m.name.to_string()).unwrap_or_else(|| "-".to_string()),
                started.elapsed().as_millis()
            );
        }
        self.verified_accessors
            .lock()
            .expect("verified_accessors poisoned")
            .insert(key.clone(), found.clone());
        if Self::trace_accessors() {
            let found_name = found.as_ref().map(|method| &*method.name).unwrap_or("-");
            eprintln!(
                "[accessor-search] {}.{} {}{} @{}/{} → {}",
                ty.name,
                field.name,
                if is_static { "static " } else { "" },
                if setter { "set" } else { "get" },
                field.declaring_type.full_name(),
                field.declaring_type.generic_arguments.len(),
                found_name
            );
        }
        SEARCHING_ACCESSORS.with(|set| {
            set.borrow_mut().shift_remove(&key);
        });
        found
    }

    fn find_parameter_getter(&self, field: &FieldKey) -> Option<MethodKey> {
        self.find_parameter_accessor(field, false)
    }

    fn find_wrapping_factory(&self, field: &FieldKey) -> Option<MethodKey> {
        self.find_parameter_accessor(field, true)
    }

    /// 方法的访问位与字段的同值（ECMA-335 II.23.1.10 / II.23.1.5），判法相同。查不到事实时照旧写调用。
    fn can_call_directly(
        &self,
        callee: &MethodKey,
        context: &TypeKey,
        receiver_type: Option<&TypeConstraint>,
    ) -> bool {
        let Some(method) = self.method_definition_of(callee) else {
            return true;
        };
        let Some(mask) = method.access else {
            return true;
        };
        let Some(owner) = self.type_definition(method.declaring_type_index) else {
            return true;
        };
        let Some(site) = self.match_unique_type(context) else {
            return true;
        };
        self.can_access_member(
            &owner,
            mask,
            method.is_static == Some(true),
            &site,
            receiver_type,
        )
    }

    /// <summary>
    /// 见 <see cref="IInlinedAccessorPolicy.FindForwarder"/>。候选按层找：callee 的声明类型、各层外层、同程序集的扩展方法；
    /// 一层里几个都转发（`<c>NetworkReader.ReadByte()</c>` 与扩展的 `<c>ReadByte(this NetworkReader)</c>`）时语义一样，取 token 小的。
    /// 静态转发方法把 callee 的接收者当形参收（扩展方法），接收者是值类型时那是一份拷贝、不是同一颗，不认。
    /// </summary>
    fn find_forwarder(
        &self,
        callee: &MethodKey,
        callee_is_static: bool,
        arguments: i32,
        return_type: &TypeConstraint,
        dispatch: CallDispatch,
        context: &TypeKey,
    ) -> Option<InlinedForwarder> {
        if self.accessor_body_lifter.is_none() || callee.declaring_type.is_constructed() {
            return None;
        }
        let definition = self.method_definition_of(callee)?;
        let owner = self.type_definition(definition.declaring_type_index)?;
        let site = self.match_unique_type(context)?;

        let by_reference = owner.is_value_type_flag != Some(true);
        // 非虚方法直接调、虚分派一个意思；虚方法要同样分派（base.M() 与 this.M() 不是一回事）。
        let required = if definition.slot.is_none() {
            None
        } else {
            Some(dispatch)
        };
        let mut hosts: Vec<Vec<MethodDefinition>> = self
            .enclosing_types(&owner)
            .iter()
            .map(|host| self.range(host.methods))
            .collect();
        hosts.push(self.extension_methods_of(&owner));
        for candidates in &hosts {
            let mut best: Option<InlinedForwarder> = None;
            let mut best_token: Option<u32> = None;
            for method in candidates {
                // 转发方法的形参恰好是那次调用的各个值：静态的还要收接收者，实例的 this 就是接收者。
                let is_static = method.is_static == Some(true);
                let values = if is_static && !callee_is_static {
                    arguments + 1
                } else {
                    arguments
                };
                let Some(access) = method.access else {
                    continue;
                };
                if method.generic_arity != 0
                    || method.slot.is_some()
                    || method.parameters.count != values
                    || (is_static && !callee_is_static && !by_reference)
                    || (!is_static && method.declaring_type_index != owner.index)
                    || !self.same_return_type(method, return_type)
                {
                    continue;
                }
                let Some(host) = self.type_definition(method.declaring_type_index) else {
                    continue;
                };
                if !self.can_access_member(&host, access, is_static, &site, None) {
                    continue;
                }
                if let (Some(token), Some(known)) = (method.token, best_token)
                    && token >= known
                {
                    continue;
                }

                let forwarder = Self::method_key(Self::definition_key(&host), method);
                if let Some(sources) = self.forwarded_sources_of(
                    &forwarder,
                    callee,
                    callee_is_static,
                    values,
                    required,
                ) {
                    best = Some(InlinedForwarder {
                        method: forwarder,
                        is_static,
                        sources,
                    });
                    best_token = method.token;
                }
            }

            if best.is_some() {
                return best;
            }
        }

        None
    }

    fn find_transforming_setters(
        &self,
        field: &FieldKey,
        is_static: bool,
        context: &TypeKey,
    ) -> Vec<InlinedTransformingSetter> {
        if self.accessor_body_lifter.is_none()
            || field.name.is_empty()
            || field.name.contains("k__BackingField")
        {
            return Vec::new();
        }
        let Some(ty) = self.field_declaring_type(&field.declaring_type) else {
            return Vec::new();
        };
        let Some(definition) = self.field_named(&ty, &field.name) else {
            return Vec::new();
        };
        if self.is_static_field(&definition) != is_static
            || (self.field_access(&definition) == Some(FIELD_ATTRIBUTE_PUBLIC)
                && self.publicly_visible(&ty))
        {
            return Vec::new();
        }
        let Some(site) = self.match_unique_type(context) else {
            return Vec::new();
        };

        let cache_key = (ty.index, field.name.to_string(), is_static, site.index);
        if let Some(cached) = self
            .transforming_setters
            .lock()
            .expect("transforming_setters poisoned")
            .get(&cache_key)
            .cloned()
        {
            return cached.to_vec();
        }

        // 防止递归提升自身。
        self.transforming_setters
            .lock()
            .expect("transforming_setters poisoned")
            .insert(cache_key.clone(), Arc::from(Vec::new()));
        let mut found: Vec<InlinedTransformingSetter> = Vec::new();
        let mut index = ty.methods.start;
        let end = ty.methods.start + ty.methods.count;
        while index < end {
            let Some(method) = self.method_definition_at(index) else {
                index += 1;
                continue;
            };
            index += 1;

            let stem = Self::setter_stem(&method.name);
            if method.is_static.is_some_and(|known| known != is_static)
                || method.generic_arity != 0
                || method.parameters.count != 1
                || Self::is_object_member(&method.name)
                || (!method.name.starts_with("set_")
                    && !(stem.is_some_and(|stem| Self::getter_name_matches(&stem, &field.name))))
            {
                continue;
            }
            let Some(access) = method.access else {
                continue;
            };
            if !self.can_access_member(&ty, access, is_static, &site, None) {
                continue;
            }

            let accessor = Self::method_key(Self::definition_key(&ty), &method);
            let template_key = (accessor.clone(), field.name.to_string());
            // 缓存守卫必须先释放：`lift_overload` 会递归提升访问器本体（整条语义流水线），
            // 期间可能再次进到这里；`Mutex` 不可重入，守卫若随 match 存活到分支结束就自锁。
            let cached_template = self
                .transforming_setter_templates
                .lock()
                .expect("transforming_setter_templates poisoned")
                .get(&template_key)
                .cloned();
            let template = match cached_template {
                Some(template) => template,
                None => {
                    let body = self.lift_overload(&accessor);
                    let template = body.as_ref().and_then(|body| {
                        InlinedAccessorBodies::transforming_setter_template(body, &field.name)
                    });
                    // NOTE(port): C# falls back here to
                    // `StructuredAccessorBodyLifter` when the semantic template
                    // is null, the body has <= 16 blocks, and lifting the
                    // structured body yields a template (e.g.
                    // `Vector3.normalized`). No Rust `StructuredMethod` type or
                    // structured template extractor exists yet; exact missing
                    // signatures are named in the header NOTE.
                    self.transforming_setter_templates
                        .lock()
                        .expect("transforming_setter_templates poisoned")
                        .insert(template_key, template.clone());
                    template
                }
            };

            if let Some(template) = template {
                let param_type = match method.parameter_type_indices.first() {
                    Some(parameter_index) => self.resolve_type(*parameter_index),
                    None => template.ty.clone(),
                };
                found.push(InlinedTransformingSetter {
                    method: accessor,
                    value_template: template,
                    parameter_type: param_type,
                });
            }
        }

        let result: Arc<[InlinedTransformingSetter]> = Arc::from(found.clone());
        self.transforming_setters
            .lock()
            .expect("transforming_setters poisoned")
            .insert(cache_key, result);
        found
    }

    /// <summary>
    /// 见 <see cref="IInlinedAccessorPolicy.FindShortOverloads"/>。只在被调方法自己的声明类型里找（默认实参的重载都写在一起），按两头与使用处缓存。
    /// </summary>
    fn find_short_overloads(
        &self,
        callee: &MethodKey,
        callee_is_static: bool,
        arguments: i32,
        context: &TypeKey,
    ) -> Vec<InlinedOverload> {
        if self.accessor_body_lifter.is_none()
            || callee.declaring_type.is_constructed()
            || callee.generic_arity != 0
        {
            return Vec::new();
        }
        let Some(definition) = self.method_definition_of(callee) else {
            return Vec::new();
        };
        let Some(owner) = self.type_definition(definition.declaring_type_index) else {
            return Vec::new();
        };
        let Some(site) = self.match_unique_type(context) else {
            return Vec::new();
        };

        let key = (callee.clone(), arguments, site.index);
        if let Some(known) = self
            .short_overloads
            .lock()
            .expect("short_overloads poisoned")
            .get(&key)
            .cloned()
        {
            return known.to_vec();
        }

        let mut found: Vec<InlinedOverload> = Vec::new();
        for method in self.range(owner.methods) {
            let Some(access) = method.access else {
                continue;
            };
            if method.name.as_str() != &*callee.name
                || method.token == definition.token
                || method.generic_arity != 0
                || (method.is_static == Some(true)) != callee_is_static
                || method.parameters.count >= arguments
                || !self.can_access_member(&owner, access, callee_is_static, &site, None)
            {
                continue;
            }

            let overload = Self::method_key(Self::definition_key(&owner), &method);
            if let Some(tail) =
                self.overload_tail_of(&overload, callee, callee_is_static, method.parameters.count)
            {
                let parameter_types: Arc<[TypeConstraint]> =
                    if method.parameter_type_indices.is_empty() {
                        Arc::from(Vec::new())
                    } else {
                        Arc::from(
                            method
                                .parameter_type_indices
                                .iter()
                                .map(|index| self.resolve_type(*index))
                                .collect::<Vec<_>>(),
                        )
                    };
                found.push(InlinedOverload {
                    method: overload,
                    parameters: method.parameters.count,
                    tail,
                    parameter_types,
                });
            }
        }

        found.sort_by_key(|overload| overload.parameters);
        let result: Arc<[InlinedOverload]> = Arc::from(found.clone());
        self.short_overloads
            .lock()
            .expect("short_overloads poisoned")
            .insert(key, result);
        found
    }
}

impl FactDbSemanticAdaptersInlinedAccessors {
    fn can_access_field_directly_uncached(
        &self,
        field: &FieldKey,
        context: &TypeKey,
        receiver_type: Option<&TypeConstraint>,
    ) -> bool {
        let Some(site) = self.match_unique_type(context) else {
            return false;
        };

        // 带 token 的键优先按 token 解析（嵌套类型键可能只带短名，按名字匹配可能撞上同名类型而失败）。
        let mut definition = field
            .token
            .and_then(|token| self.outlining_field_by_token(&field.declaring_type.assembly, token));
        let owner: Option<TypeDefinition>;
        let token_owner = definition
            .as_ref()
            .filter(|definition| definition.name.as_str() == &*field.name)
            .and_then(|definition| self.type_definition(definition.declaring_type_index));
        if let Some(found) = token_owner {
            owner = Some(found);
        } else {
            owner = self.match_unique_type(&field.declaring_type).or_else(|| {
                let scoped = self.types_matching(&field.declaring_type, Some(context));
                (scoped.len() == 1).then(|| scoped.into_iter().next().expect("len == 1"))
            });

            definition = owner
                .as_ref()
                .and_then(|owner| self.field_named(owner, &field.name));
        }

        let (Some(owner), Some(definition)) = (owner, definition) else {
            return false;
        };
        let Some(mask) = self.field_access(&definition) else {
            return false;
        };

        self.can_access_member(
            &owner,
            mask,
            self.is_static_field(&definition),
            &site,
            receiver_type,
        )
    }
}
