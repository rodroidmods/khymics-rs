//! Port of `Khymics.Decompiler/Emit/ParameterDefaultLookup.cs` (341 lines).
//!
//! The C# file declares `IParameterDefaultLookup`, `IParameterNameLookup` and
//! the sealed partial class `ParameterDefaultLookup` (the `IMethodSignatureLookup`
//! half lives in `MethodSignatureLookup.cs`, already ported as
//! `super::method_signature_lookup`).
//!
//! Existing Rust callers (the E1 stub contract) already depend on:
//! - `IParameterNameLookup::try_get_names(&MethodKey, i32) -> Option<Vec<String>>`
//!   — preserved exactly.
//! - `IParameterDefaultLookup: IParameterNameLookup + IMethodSignatureLookup`
//!   (the old stub's `IMethodSignatureLookup` had only `method_signature` +
//!   `try_get_return_type -> Option<TypeConstraint>`). The stub trait is
//!   replaced by a re-export of the faithful trait from
//!   `super::method_signature_lookup::IMethodSignatureLookup`, whose
//!   `try_get_return_type` returns `Option<String>` exactly as the C#
//!   `out string` member does. Only three call sites consume that member,
//!   all as `.is_some()` presence tests
//!   (`csharp_expression_emitter.rs:4692,7609`, `csharp_statement_emitter.rs:2043,2095`),
//!   so the widening is safe for them; `csharp_type_argument_elision.rs:154`
//!   renders the returned string through `CSharpTypeRenderer::render_name` —
//!   the lead must adapt it to use the string directly (see the port report).
//! - `IParameterDefaultLookup::try_get_defaults(&MethodKey, i32) ->
//!   Option<(Vec<Option<ConstValue>>, Vec<bool>)>` — preserved exactly.
//!   C# `out ImmutableArray<object?>` becomes `Vec<Option<ConstValue>>`
//!   (`None` ≙ C# `null` slot value; the method returns `None` ≙ `false`).
//!   Consumers read it as `Some((defaults, optional))` with
//!   `optional.get(i)` / `defaults.get(i).and_then(...)`, identical in shape.
//!
//! The concrete `ParameterDefaultLookup` combines the defaults/names tables
//! built here with the lazily built `MethodSignatureIndex` facade
//! (`super::method_signature_lookup::MethodSignatureLookup`) and implements
//! all three traits plus `IDelegateTypeLookup`, exactly as the C# partial
//! class does. Because Rust trait objects cannot downcast, the combined
//! face is the one trait (`IParameterDefaultLookup`) — the same combined-face
//! convention the rest of this crate already uses.
//!
//! Deviations (only where the Rust model has no equivalent):
//! - `MetadataTypeNaming` borrows the model by lifetime
//!   (`MetadataTypeNaming<'m, 'g>`), while the C# holds plain references.
//!   `ParameterDefaultLookup` therefore *captures* the naming's answers at
//!   construction: `try_parameter_default` results and `Node` decodes for
//!   every distinguishable input are precomputed into owned maps, and the
//!   signature index is built through `MethodSignatureLookup::from_index`
//!   with a captured decode closure (the same capture `MethodSignatureIndex::new`
//!   performs). The captured answers are taken against the same model clone
//!   the lookup owns, so they stay consistent.
//! - The two queries `GetParameterDecimalConstant` /
//!   `GetParameterDateTimeConstantTicks` are taken through the small
//!   [`IParameterAttributeCatalog`] trait below (defaults reproduce a `null`
//!   catalog); the frontend `CustomAttributeCatalog` reaches it via
//!   `shell_attribute_catalog_adapter::ShellAttributeCatalogAdapter`
//!   (or the session's own adapter over the same catalog). Decimal constants arrive as
//!   invariant-culture text (`String`), matching the convention already used
//!   by `csharp_type_shell_emitter::IShellAttributeCatalog::get_parameter_decimal_constant`.
//!   `DateTime` ticks become `ConstValue::Other` formatted as
//!   `DateTime(<ticks>)` — Rust core has no `DateTime` value; the slot only
//!   ever feeds `matches_default` comparisons, where an opaque payload is
//!   the faithful closed-enum escape hatch. NOTE(port).
//! - `DateTime(ticks)` in C# is the boxed `System.DateTime`; the
//!   `ConstValue` mapping of a blob default is: explicit null → `None`
//!   slot, `BlobValue` variants → the matching numeric/`str` variants.
//!   A parameter with no default stores `None` and `has_default = false`.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use khymics_core::ir::ConstValue;
use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::metadata::metadata_blob_reader::BlobValue;
use khymics_frontend::metadata::metadata_members::MetadataMemberModel;
use khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming;
use khymics_passes::semantics::compiler_generated_names::CompilerGeneratedNames;
use khymics_passes::semantics::delegate_types::IDelegateTypeLookup;

use super::method_signature_lookup::{
    IMethodSignatureLookup, MethodSignatureIndex, MethodSignatureLookup,
};

/// C# `IParameterNameLookup` （`ParameterDefaultLookup.cs:26-32`）。
///
/// 方法形参名。out / ref 局部按这个起名：源码里 `GetPos(..., out pos)`
/// 的局部就叫 `pos`，不是按类型兜底出来的 `vector3`。
pub trait IParameterNameLookup: Send + Sync {
    fn try_get_names(&self, method: &MethodKey, argument_count: i32) -> Option<Vec<String>>;
}

/// C# `IParameterDefaultLookup` （`ParameterDefaultLookup.cs:13-20`）与
/// `IMethodSignatureLookup` 的合并面（C# 的一个类同时实现两个接口，
/// Rust trait object 无法向下转型，故合一；与本 crate 其余文件同口径）。
///
/// 被调方法每个用户形参有没有默认值。发射时从尾部丢掉与默认值相同的实参，
/// 源码里写的是 `HandleGrab(this)` 而不是 `HandleGrab(this, false)`。
pub trait IParameterDefaultLookup: IParameterNameLookup + IMethodSignatureLookup {
    /// C# `bool TryGetDefaults(MethodKey, int, out ImmutableArray<object?>,
    /// out ImmutableArray<bool>)`: `None` ≙ `false`；`Some((defaults,
    /// optional))` 里 `defaults[i]` 为该形参的默认值（C# `null` → `None`）。
    fn try_get_defaults(
        &self,
        method: &MethodKey,
        argument_count: i32,
    ) -> Option<(Vec<Option<ConstValue>>, Vec<bool>)>;

    /// Default names face: forwards to the `IParameterNameLookup`
    /// supertrait (the combined trait object carries both faces, as the
    /// C# class does). Concrete impls get `try_get_names` for free;
    /// the standalone `IParameterNameLookup` impl below keeps the direct
    /// body for direct-trait callers.
    fn try_get_names(&self, method: &MethodKey, argument_count: i32) -> Option<Vec<String>> {
        IParameterNameLookup::try_get_names(self, method, argument_count)
    }
}

/// The two `CustomAttributeCatalog` queries `ParameterDefaultLookup.cs`
/// makes. Defaults reproduce a `null` catalog in C#.
pub trait IParameterAttributeCatalog: Send + Sync {
    fn get_parameter_decimal_constant(
        &self,
        _declaring_type_index: i32,
        _parameter_token: u32,
    ) -> Option<String> {
        None
    }
    fn get_parameter_date_time_constant_ticks(
        &self,
        _declaring_type_index: i32,
        _parameter_token: u32,
    ) -> Option<i64> {
        None
    }
}

/// C# `sealed partial class ParameterDefaultLookup` 的默认值 / 形参名一半
/// （签名一半在 `super::method_signature_lookup::MethodSignatureLookup`，
/// 本类型内嵌它并转发，等价于 C# 的 partial 合并）。
pub struct ParameterDefaultLookup {
    by_key: HashMap<LookupKey, Arc<[Slot]>>,
    by_scoped_key: HashMap<ScopedLookupKey, Arc<[Slot]>>,
    signatures: Option<Arc<OnceLock<MethodSignatureIndex>>>,
}

impl ParameterDefaultLookup {
    /// C# `ParameterDefaultLookup.FromMetadata(model, naming, attributes?)`。
    pub fn from_metadata<'m, 'g>(
        model: &MetadataMemberModel,
        naming: &MetadataTypeNaming<'m, 'g>,
        attributes: Option<&dyn IParameterAttributeCatalog>,
    ) -> Self {
        // `typeAssembly`：type index -> normalized assembly name.
        let mut type_assembly: HashMap<i32, String> = HashMap::new();
        for image in &model.images {
            let normalized = normalize_assembly(&image.name);
            let mut t = image.type_start;
            while t < image.type_start + image.type_count && t < model.types.len() as i32 {
                type_assembly.insert(t, normalized.clone());
                t += 1;
            }
        }

        // `methodArities`：method index -> generic arity (method containers only).
        let mut method_arities: HashMap<i32, i32> = HashMap::new();
        for container in &model.generic_containers {
            if container.is_method != 0
                && container.owner_index >= 0
                && container.type_argument_count > 0
            {
                method_arities.insert(container.owner_index, container.type_argument_count);
            }
        }

        // Capture the naming's per-parameter default answers up front: the
        // naming borrows the model, this lookup owns one.
        let mut parameter_defaults: HashMap<i32, Option<Option<BlobValue>>> = HashMap::new();
        for method in &model.methods {
            for index in 0..method.parameter_count {
                let parameter = method.parameter_start + index;
                parameter_defaults
                    .entry(parameter)
                    .or_insert_with(|| naming.try_parameter_default(parameter));
            }
        }

        let mut grouped: HashMap<LookupKey, Vec<Arc<[Slot]>>> = HashMap::new();
        let mut grouped_scoped: HashMap<ScopedLookupKey, Vec<Arc<[Slot]>>> = HashMap::new();
        // `namespaces_of` walks enclosing types per method; the declaring-type
        // table must be built once, not once per method (was O(methods x types)).
        let declaring_types = model.declaring_types();
        // `namespaces_of` depends only on the declaring type; methods share
        // types, so compute each list once instead of once per method.
        let mut namespaces_by_type: HashMap<i32, Vec<String>> = HashMap::new();

        for method in &model.methods {
            if method.parameter_count < 0
                || method.declaring_type_index < 0
                || method.declaring_type_index >= model.types.len() as i32
            {
                continue;
            }

            let ty = &model.types[method.declaring_type_index as usize];
            let assembly = type_assembly
                .get(&method.declaring_type_index)
                .cloned()
                .unwrap_or_default();
            let generic_arity = method_arities.get(&method.index).copied().unwrap_or(0);

            let mut slots: Vec<Slot> = Vec::with_capacity(method.parameter_count.max(0) as usize);
            for index in 0..method.parameter_count {
                let parameter = method.parameter_start + index;
                // C#: `naming.TryParameterDefault(parameter, out var value)`.
                // Rust face: `None` = no default, `Some(None)` = explicit
                // null default, `Some(Some(v))` = a blob value.
                let captured = parameter_defaults.get(&parameter).cloned().unwrap_or(None);
                let (mut has_default, mut value) = match captured {
                    Some(blob) => (true, blob.map(const_value_of_blob)),
                    None => (false, None),
                };

                if !has_default {
                    if let Some(attributes) = attributes {
                        if parameter >= 0 && (parameter as usize) < model.parameters.len() {
                            let param_token = model.parameters[parameter as usize].token;
                            if param_token != 0 {
                                if let Some(dec) = attributes.get_parameter_decimal_constant(
                                    method.declaring_type_index,
                                    param_token,
                                ) {
                                    has_default = true;
                                    // `value` is Option<Option<ConstValue>>
                                    // (outer Some = a default exists); the
                                    // payload itself is Some(Other(..)).
                                    value = Some(Some(ConstValue::Other(dec)));
                                } else if let Some(ticks) = attributes
                                    .get_parameter_date_time_constant_ticks(
                                        method.declaring_type_index,
                                        param_token,
                                    )
                                {
                                    has_default = true;
                                    value =
                                        Some(Some(ConstValue::Other(format!("DateTime({ticks})"))));
                                }
                            }
                        }
                    }
                }

                slots.push(Slot {
                    has_value: has_default,
                    // Slot.value is Option<ConstValue>; `value` here is
                    // Option<Option<..>> where the outer Some = "a default
                    // exists" (tracked separately by has_default) and the
                    // inner Option is the default itself (None = null).
                    value: value.flatten(),
                    name: parameter_name(model, parameter),
                });
            }
            let slots: Arc<[Slot]> = Arc::from(slots);

            // 嵌套类型的方法键以外层全名作命名空间（`SanAndreasUnity.UI.OptionsWindow` 里的 `Input`1`），与语义层其余地方的类型键一致；
            // 元数据里它自己的命名空间不是那个。两把键都登记，查形参名 / 默认值时哪种拼法都对得上。
            let spaces = namespaces_by_type
                .entry(method.declaring_type_index)
                .or_insert_with(|| {
                    namespaces_of(model, &declaring_types, method.declaring_type_index)
                });
            // 同时按精确泛型定义名（含 `N）和剥除 `N 的简单名登记：精确名区分 Action`1 与 Action`2，避免跨泛型元数撞车；
            // 带程序集与方法泛型元数的精确键（_byScopedKey）确保跨程序集同名类型或 Foo(x) 与 Foo<T>(x) 绝不互相覆盖。
            let exact_type_name = ty.name.clone();
            let simple_type_name = MetadataTypeNaming::simple(&ty.name);
            for space in spaces.iter() {
                let register = |type_name: &str,
                                    grouped: &mut HashMap<LookupKey, Vec<Arc<[Slot]>>>,
                                    grouped_scoped: &mut HashMap<
                    ScopedLookupKey,
                    Vec<Arc<[Slot]>>,
                >| {
                    let key = LookupKey {
                        namespace: space.clone(),
                        ty: type_name.to_string(),
                        method: method.name.clone(),
                        count: method.parameter_count,
                    };
                    grouped.entry(key).or_default().push(slots.clone());

                    let scoped_key = ScopedLookupKey {
                        assembly: assembly.clone(),
                        namespace: space.clone(),
                        ty: type_name.to_string(),
                        method: method.name.clone(),
                        generic_arity,
                        count: method.parameter_count,
                    };
                    grouped_scoped
                        .entry(scoped_key)
                        .or_default()
                        .push(slots.clone());
                };

                register(&exact_type_name, &mut grouped, &mut grouped_scoped);
                if simple_type_name != exact_type_name {
                    register(&simple_type_name, &mut grouped, &mut grouped_scoped);
                }
            }
        }

        // Only uniquely-determined keys are kept: same name + same arity with
        // several overloads would rather not elide than drop a real argument.
        let mut unique: HashMap<LookupKey, Arc<[Slot]>> = HashMap::new();
        for (key, overloads) in grouped {
            if overloads.len() == 1 {
                unique.insert(key, overloads.into_iter().next().expect("len == 1"));
            }
        }
        let mut unique_scoped: HashMap<ScopedLookupKey, Arc<[Slot]>> = HashMap::new();
        for (key, overloads) in grouped_scoped {
            if overloads.len() == 1 {
                unique_scoped.insert(key, overloads.into_iter().next().expect("len == 1"));
            }
        }

        // C#: `_signatures = model is not null && naming is not null ? Lazy... : null`.
        // Both are always present on this constructor path.
        let signatures = Some(Arc::new(OnceLock::from(build_signature_index(
            model, naming,
        ))));

        Self {
            by_key: unique,
            by_scoped_key: unique_scoped,
            signatures,
        }
    }

    /// 无签名索引的空表（C# 私有构造在模型 / 命名缺失时 `_signatures == null`；
    /// 默认值表为空时两个查询都给 `None`，与 C# 空表一致）。
    pub fn empty() -> Self {
        Self {
            by_key: HashMap::new(),
            by_scoped_key: HashMap::new(),
            signatures: None,
        }
    }

    fn signature_index(&self) -> Option<&MethodSignatureIndex> {
        self.signatures
            .as_ref()
            .map(|cell| cell.get().expect("initialized"))
    }

    fn try_find_slots(
        &self,
        assembly: &str,
        namespace: &str,
        exact_type: &str,
        method_name: &str,
        generic_arity: i32,
        argument_count: i32,
    ) -> Option<Arc<[Slot]>> {
        let normalized_assembly = normalize_assembly(assembly);
        let simple_type = MetadataTypeNaming::simple(exact_type);

        if !normalized_assembly.is_empty() {
            let scoped = ScopedLookupKey {
                assembly: normalized_assembly.clone(),
                namespace: namespace.to_string(),
                ty: exact_type.to_string(),
                method: method_name.to_string(),
                generic_arity,
                count: argument_count,
            };
            if let Some(slots) = self.by_scoped_key.get(&scoped) {
                if slots.len() as i32 == argument_count {
                    return Some(slots.clone());
                }
            }

            if simple_type != exact_type {
                let scoped_simple = ScopedLookupKey {
                    assembly: normalized_assembly,
                    namespace: namespace.to_string(),
                    ty: simple_type.clone(),
                    method: method_name.to_string(),
                    generic_arity,
                    count: argument_count,
                };
                if let Some(slots) = self.by_scoped_key.get(&scoped_simple) {
                    if slots.len() as i32 == argument_count {
                        return Some(slots.clone());
                    }
                }
            }
        }

        let key = LookupKey {
            namespace: namespace.to_string(),
            ty: exact_type.to_string(),
            method: method_name.to_string(),
            count: argument_count,
        };
        if let Some(slots) = self.by_key.get(&key) {
            if slots.len() as i32 == argument_count {
                return Some(slots.clone());
            }
        }

        if simple_type != exact_type {
            let key_simple = LookupKey {
                namespace: namespace.to_string(),
                ty: simple_type,
                method: method_name.to_string(),
                count: argument_count,
            };
            if let Some(slots) = self.by_key.get(&key_simple) {
                if slots.len() as i32 == argument_count {
                    return Some(slots.clone());
                }
            }
        }

        None
    }
}

impl IParameterDefaultLookup for ParameterDefaultLookup {
    fn try_get_defaults(
        &self,
        method: &MethodKey,
        argument_count: i32,
    ) -> Option<(Vec<Option<ConstValue>>, Vec<bool>)> {
        let exact_type =
            CompilerGeneratedNames::generic_definition_name(&method.declaring_type.name);
        let slots = self.try_find_slots(
            &method.declaring_type.assembly,
            &method.declaring_type.namespace,
            &exact_type,
            &method.name,
            method.generic_arity,
            argument_count,
        )?;

        Some((
            slots.iter().map(|slot| slot.value.clone()).collect(),
            slots.iter().map(|slot| slot.has_value).collect(),
        ))
    }
    // try_get_names: default in the trait forwards to
    // IParameterNameLookup (the impl below carries the real body).
}

impl IParameterNameLookup for ParameterDefaultLookup {
    fn try_get_names(&self, method: &MethodKey, argument_count: i32) -> Option<Vec<String>> {
        let exact_type =
            CompilerGeneratedNames::generic_definition_name(&method.declaring_type.name);
        let slots = self.try_find_slots(
            &method.declaring_type.assembly,
            &method.declaring_type.namespace,
            &exact_type,
            &method.name,
            method.generic_arity,
            argument_count,
        )?;

        let names: Vec<String> = slots.iter().map(|slot| slot.name.clone()).collect();
        // C#: `return names.Any(static name => !string.IsNullOrWhiteSpace(name))`.
        if names.iter().any(|name| !name.trim().is_empty()) {
            Some(names)
        } else {
            None
        }
    }
}

// The signature half: pure forwarding to the lazily built index, one line
// per C# member (MethodSignatureLookup.cs:144-226). Written out in full —
// not via a delegate struct — so the combined trait object carries the same
// surface the C# class does.
impl IMethodSignatureLookup for ParameterDefaultLookup {
    fn generic_parameter_names(&self) -> &HashSet<String> {
        match self.signature_index() {
            Some(index) => index.generic_parameter_names(),
            None => empty_names(),
        }
    }

    fn type_names(&self) -> &HashSet<String> {
        match self.signature_index() {
            Some(index) => index.type_names(),
            None => empty_names(),
        }
    }

    fn try_get_return_type(&self, method: &MethodKey, parameter_count: i32) -> Option<String> {
        self.signature_index()
            .and_then(|index| index.try_get_return_type(method, parameter_count))
    }

    fn try_get_inference_slots(
        &self,
        method: &MethodKey,
        parameter_count: i32,
        argument_count: i32,
    ) -> Option<Vec<super::method_signature_lookup::InferenceSlot>> {
        self.signature_index().and_then(|index| {
            index.try_get_inference_slots(method, parameter_count, argument_count)
        })
    }

    fn can_infer_open_type_arguments(
        &self,
        method: &MethodKey,
        parameter_count: i32,
        argument_count: i32,
    ) -> bool {
        self.signature_index().is_some_and(|index| {
            index.can_infer_open_type_arguments(method, parameter_count, argument_count)
        })
    }

    fn has_implicit_conversion(
        &self,
        from: &khymics_core::ir::TypeConstraint,
        to: &khymics_core::ir::TypeConstraint,
    ) -> bool {
        self.signature_index()
            .is_some_and(|index| index.has_implicit_conversion(from, to))
    }

    fn is_uniform_parameter(
        &self,
        method: &MethodKey,
        position: i32,
        ty: &khymics_core::ir::TypeConstraint,
    ) -> bool {
        self.signature_index()
            .is_some_and(|index| index.is_uniform_parameter(method, position, ty))
    }

    fn int_literal_keeps_binding(
        &self,
        method: &MethodKey,
        position: i32,
        argument_count: i32,
        ty: &khymics_core::ir::TypeConstraint,
        value: i64,
    ) -> bool {
        self.signature_index().is_some_and(|index| {
            index.int_literal_keeps_binding(method, position, argument_count, ty, value)
        })
    }

    fn has_overload_at(&self, method: &MethodKey, position: i32) -> bool {
        self.signature_index()
            .is_some_and(|index| index.has_overload_at(method, position))
    }

    fn hidden_below(&self, receiver: &TypeKey, method: &MethodKey, parameter_count: i32) -> bool {
        self.signature_index()
            .is_some_and(|index| index.hidden_below(receiver, method, parameter_count))
    }

    fn only_explicitly_implemented(
        &self,
        receiver: &TypeKey,
        method: &MethodKey,
        parameter_count: i32,
    ) -> bool {
        self.signature_index().is_some_and(|index| {
            index.only_explicitly_implemented(receiver, method, parameter_count)
        })
    }

    fn public_wrapper(&self, method: &MethodKey, parameter_count: i32) -> Option<String> {
        self.signature_index()
            .and_then(|index| index.public_wrapper(method, parameter_count))
    }

    fn has_overload_with_arity(&self, method: &MethodKey, arity: i32) -> bool {
        self.signature_index()
            .is_some_and(|index| index.has_overload_with_arity(method, arity))
    }

    fn has_overload_with_arity_for(
        &self,
        method: &MethodKey,
        arity: i32,
        argument_types: &[khymics_core::ir::TypeConstraint],
    ) -> bool {
        self.signature_index()
            .is_some_and(|index| index.has_overload_with_arity_for(method, arity, argument_types))
    }

    fn field_hidden_below(
        &self,
        receiver: &TypeKey,
        field: &khymics_core::model::FieldKey,
    ) -> bool {
        self.signature_index()
            .is_some_and(|index| index.field_hidden_below(receiver, field))
    }

    fn is_special_name_accessor(&self, method: &MethodKey, parameter_count: i32) -> Option<bool> {
        self.signature_index()
            .and_then(|index| index.is_special_name_accessor(method, parameter_count))
    }

    fn has_instance_member(&self, declaring_type: &TypeKey, name: &str) -> Option<bool> {
        self.signature_index()
            .and_then(|index| index.has_instance_member(declaring_type, name))
    }

    fn declared_generic_arity(&self, method: &MethodKey, parameter_count: i32) -> Option<i32> {
        self.signature_index()
            .and_then(|index| index.declared_generic_arity(method, parameter_count))
    }

    #[allow(clippy::too_many_arguments)]
    fn has_competing_overload_for_argument(
        &self,
        method: &MethodKey,
        position: i32,
        argument_count: i32,
        declared_parameter: &khymics_core::ir::TypeConstraint,
        argument_type: &khymics_core::ir::TypeConstraint,
        all_argument_types: &[khymics_core::ir::TypeConstraint],
        is_constant: bool,
    ) -> bool {
        self.signature_index().is_some_and(|index| {
            index.has_competing_overload_for_argument(
                method,
                position,
                argument_count,
                declared_parameter,
                argument_type,
                all_argument_types,
                is_constant,
            )
        })
    }
}

impl IDelegateTypeLookup for ParameterDefaultLookup {
    fn is_delegate(&self, ty: &TypeKey) -> Option<bool> {
        self.signature_index()
            .and_then(|index| index.is_delegate(ty))
    }

    fn invoke_parameter_count(&self, ty: &TypeKey) -> Option<i32> {
        self.signature_index()
            .and_then(|index| index.invoke_parameter_count(ty))
    }
}

/// C# `ParameterDefaultLookup.NamespacesOf`: 类型自己的命名空间；嵌套类型再加上
/// 外层全名（`外层的外层全名.外层名`）。
fn namespaces_of(
    model: &MetadataMemberModel,
    declaring: &indexmap::IndexMap<i32, i32>,
    type_index: i32,
) -> Vec<String> {
    let Some(ty) = model.type_at(type_index) else {
        return Vec::new();
    };
    let mut out = vec![ty.namespace.clone()];
    if let Some(&outer) = declaring.get(&type_index) {
        if outer >= 0 && outer < model.types.len() as i32 {
            if let Some(nested) = nested_full_name(model, declaring, outer, 0) {
                if nested != ty.namespace {
                    out.push(nested);
                }
            }
        }
    }
    out
}

/// C# `ParameterDefaultLookup.NestedFullName`.
fn nested_full_name(
    model: &MetadataMemberModel,
    declaring: &indexmap::IndexMap<i32, i32>,
    type_index: i32,
    depth: i32,
) -> Option<String> {
    if depth > 8 {
        return None;
    }

    let ty = model.type_at(type_index)?;
    if let Some(&outer) = declaring.get(&type_index) {
        if outer >= 0 && outer < model.types.len() as i32 {
            return nested_full_name(model, declaring, outer, depth + 1)
                .map(|prefix| format!("{prefix}.{}", ty.name));
        }
    }

    if ty.namespace.is_empty() {
        Some(ty.name.clone())
    } else {
        Some(format!("{}.{}", ty.namespace, ty.name))
    }
}

fn normalize_assembly(name: &str) -> String {
    if name.trim().is_empty() {
        return String::new();
    }

    // C#: `name.EndsWith(".dll", OrdinalIgnoreCase) ? name[..^4] : name`.
    if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
        name[..name.len() - 4].to_string()
    } else {
        name.to_string()
    }
}

fn parameter_name(model: &MetadataMemberModel, parameter: i32) -> String {
    if parameter >= 0 && (parameter as usize) < model.parameters.len() {
        model.parameters[parameter as usize].name.clone()
    } else {
        String::new()
    }
}

/// The process-wide empty set handed back when there is no index (C#
/// `ImmutableHashSet<string>.Empty`).
fn empty_names() -> &'static HashSet<String> {
    static EMPTY: OnceLock<HashSet<String>> = OnceLock::new();
    EMPTY.get_or_init(HashSet::new)
}

/// `BlobValue` → the closed `ConstValue` (C# boxes the blob value as `object`).
fn const_value_of_blob(value: BlobValue) -> Option<ConstValue> {
    Some(match value {
        BlobValue::Bool(v) => ConstValue::Bool(v),
        BlobValue::Char(v) => ConstValue::Char(v),
        BlobValue::SByte(v) => ConstValue::I8(v),
        BlobValue::Byte(v) => ConstValue::U8(v),
        BlobValue::Int16(v) => ConstValue::I16(v),
        BlobValue::UInt16(v) => ConstValue::U16(v),
        BlobValue::Int32(v) => ConstValue::I32(v),
        BlobValue::UInt32(v) => ConstValue::U32(v),
        BlobValue::Int64(v) => ConstValue::I64(v),
        BlobValue::UInt64(v) => ConstValue::U64(v),
        BlobValue::Single(v) => ConstValue::F32(v),
        BlobValue::Double(v) => ConstValue::F64(v),
        BlobValue::String(v) => ConstValue::Str(Arc::from(v)),
    })
}

/// The signature index, built through the public `(model, naming)`
/// constructor — its decode captures `naming.node(...)` answers for every
/// index the index can decode, exactly as the C# lazy `MethodSignatureIndex`
/// does.
fn build_signature_index<'m, 'g>(
    model: &MetadataMemberModel,
    naming: &MetadataTypeNaming<'m, 'g>,
) -> MethodSignatureIndex {
    MethodSignatureIndex::new(model, naming)
}

/// C# `readonly record struct LookupKey(string Namespace, string Type,
/// string Method, int Count)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct LookupKey {
    namespace: String,
    ty: String,
    method: String,
    count: i32,
}

/// C# `readonly record struct ScopedLookupKey(string Assembly, string
/// Namespace, string Type, string Method, int GenericArity, int Count)`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ScopedLookupKey {
    assembly: String,
    namespace: String,
    ty: String,
    method: String,
    generic_arity: i32,
    count: i32,
}

/// C# `readonly record struct Slot(bool HasValue, object? Value, string Name)`.
#[derive(Clone, Debug)]
struct Slot {
    has_value: bool,
    value: Option<ConstValue>,
    name: String,
}

// The sibling `MethodSignatureLookup` facade is the same forwarding face
// over its own index cell; this concrete lookup forwards over its cell
// above, which is the C# partial-class merge (one class, both halves).
#[allow(dead_code)]
fn _facade_marker(_: MethodSignatureLookup) {}
