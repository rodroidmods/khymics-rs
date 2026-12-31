//! Port of `Khymics.Decompiler/Emit/MethodSignatureLookup.cs`.
//!
//! The C# file declares the `IMethodSignatureLookup` interface, the
//! `InferenceSlot` record struct, the `ParameterDefaultLookup` partial-class
//! halves that forward to a lazy `MethodSignatureIndex`, and the index itself
//! (built from `MetadataMemberModel` + `MetadataTypeNaming`).
//!
//! Separation kept here to match the existing Rust crate layout:
//! - [`IMethodSignatureLookup`] is the faithful trait with the C# interface
//!   defaults (false / None). The pre-existing E3 stub trait of the same name
//!   in `parameter_default_lookup.rs` (only `method_signature` +
//!   `try_get_return_type -> Option<TypeConstraint>`) is *not* reused: it
//!   diverges from the C# interface and cannot express
//!   `TryGetReturnType(..., out string)`. The lead re-points that stub at
//!   this trait (see the port report).
//! - [`MethodSignatureIndex`] is the faithful index; it also implements
//!   `khymics_passes::semantics::delegate_types::IDelegateTypeLookup`, which
//!   is the Rust home of the C# `IDelegateTypeLookup` half of
//!   `ParameterDefaultLookup` (C# `IsDelegate` / `InvokeParameterCount`).
//! - [`MethodSignatureLookup`] is the `ParameterDefaultLookup` facade: an
//!   optional lazy index (`Option<Lazy<...>>` in C# is
//!   `Option<Arc<OnceLock<...>>>` here) forwarding every member, exactly like
//!   the C# partial class. It also implements `IDelegateTypeLookup`.
//!
//! Dependencies are called at their real homes, not duplicated:
//! - `CSharpTypeRenderer::render_name` (`csharp_type_renderer.rs`) for
//!   `CSharpTypeRenderer.RenderName` (both the `TypeConstraint` and, via
//!   `render_name_key`, the `TypeKey` overload).
//! - `CSharpCoercion::is_numeric_name` (`csharp_coercion.rs`) for
//!   `CSharpCoercion.IsNumericName`. NOTE: that file is currently an E4 stub
//!   (`todo!()`), so every numeric-name branch below will panic until the
//!   coercion wave lands; the call sites are faithful regardless.
//! - `MetadataTypeNaming` (`khymics-frontend::metadata::metadata_type_naming`)
//!   for `DefinitionName` / `Render(node)` / `Node(typeIndex)` / `Simple`.
//! - `MetadataMemberModel` (`khymics-frontend::metadata::metadata_members`)
//!   for `TypeAt`, `DeclaringTypes`, ranges, `ParameterDefaults`.
//!
//! Deviations (only where the Rust model has no equivalent):
//! - C# `Func<int, Il2CppTypeNode?> decode` becomes
//!   `Arc<dyn Fn(i32) -> Option<Il2CppTypeNode> + Send + Sync>`. The public
//!   constructor keeps the C# `(model, naming)` shape and decodes through
//!   `naming.node(...)` (C# `naming.Node`); tests inject a synthetic decoder
//!   through [`MethodSignatureIndex::with_decode`].
//! - `DefinitionRange.End` throws in C# on negative bounds; the Rust
//!   `end()` returns `Result`. Ranges are iterated with the same
//!   `start..start+count` arithmetic the sibling shell emitter uses
//!   (`range_items`), with every index bounds-checked against the table
//!   before use, so negative starts simply yield nothing (the Rust model
//!   never produces negative ranges; metadata with negative counts is
//!   rejected at read time).
//! - `string[]?` class/method argument lists become
//!   `Option<Arc<[String]>>` (`None` ≙ C# `null`); the empty array is
//!   `Some(empty)`.
//! - `ImmutableArray<TypeConstraint>` becomes `&[TypeConstraint]` (empty
//!   slice ≙ `default`); `out` parameters become `Option<...>` returns.

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};

use khymics_core::ir::{ManagedArrayType, TypeConstraint};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};
use khymics_frontend::metadata::il2cpp_type_graph::{
    ARRAY, CLASS, GENERIC_INSTANCE, Il2CppTypeNode, M_VAR, SZ_ARRAY, VALUE_TYPE, VAR,
};
use khymics_frontend::metadata::metadata_members::{
    MetadataMemberModel, MetadataMethodMember, MetadataTypeMembers,
};
use khymics_frontend::metadata::metadata_type_naming::MetadataTypeNaming;
use khymics_passes::semantics::delegate_types::IDelegateTypeLookup;

use super::csharp_coercion::CSharpCoercion;
use super::csharp_type_renderer::CSharpTypeRenderer;

/// C# `IMethodSignatureLookup`（`MethodSignatureLookup.cs:13-133`），含接口默认实现。
pub trait IMethodSignatureLookup: Send + Sync {
    /// metadata 里出现过的全部泛型形参名（类型的与方法的）。
    fn generic_parameter_names(&self) -> &HashSet<String>;

    /// metadata 里全部类型定义的简单名（去掉 arity 后缀）。
    fn type_names(&self) -> &HashSet<String>;

    /// 静态调用 `method`（`parameter_count` 个形参）的静态类型：声明的返回类型代入
    /// 调用的类型实参后写成 C# 类型名（命名空间全称，与发射端的类型名同一写法）。
    /// 宿主类型及其基类里的同名方法返回类型不全一样，或有代入不了的形参时给 false。
    fn try_get_return_type(&self, method: &MethodKey, parameter_count: i32) -> Option<String> {
        let _ = (method, parameter_count);
        None
    }

    /// C# `TryGetInferenceSlots(method, parameterCount, argumentCount, out slots)`。
    /// 这里返回 `Option<Vec<InferenceSlot>>`：`None` ≙ C# 的 `false`（槽位不可信），
    /// `Some(slots)` ≙ C# 的 `true` 且 `out slots`。
    fn try_get_inference_slots(
        &self,
        method: &MethodKey,
        parameter_count: i32,
        argument_count: i32,
    ) -> Option<Vec<InferenceSlot>> {
        let _ = (method, parameter_count, argument_count);
        None
    }

    fn can_infer_open_type_arguments(
        &self,
        method: &MethodKey,
        parameter_count: i32,
        argument_count: i32,
    ) -> bool {
        let _ = (method, parameter_count, argument_count);
        false
    }

    fn has_implicit_conversion(&self, from: &TypeConstraint, to: &TypeConstraint) -> bool {
        let _ = (from, to);
        false
    }

    fn is_uniform_parameter(&self, method: &MethodKey, position: i32, ty: &TypeConstraint) -> bool {
        let _ = (method, position, ty);
        false
    }

    fn int_literal_keeps_binding(
        &self,
        method: &MethodKey,
        position: i32,
        argument_count: i32,
        ty: &TypeConstraint,
        value: i64,
    ) -> bool {
        let _ = (method, position, argument_count, ty, value);
        false
    }

    fn has_overload_at(&self, method: &MethodKey, position: i32) -> bool {
        let _ = (method, position);
        false
    }

    fn hidden_below(&self, receiver: &TypeKey, method: &MethodKey, parameter_count: i32) -> bool {
        let _ = (receiver, method, parameter_count);
        false
    }

    fn only_explicitly_implemented(
        &self,
        receiver: &TypeKey,
        method: &MethodKey,
        parameter_count: i32,
    ) -> bool {
        let _ = (receiver, method, parameter_count);
        false
    }

    fn public_wrapper(&self, method: &MethodKey, parameter_count: i32) -> Option<String> {
        let _ = (method, parameter_count);
        None
    }

    fn has_overload_with_arity(&self, method: &MethodKey, arity: i32) -> bool {
        let _ = (method, arity);
        false
    }

    fn has_overload_with_arity_for(
        &self,
        method: &MethodKey,
        arity: i32,
        argument_types: &[TypeConstraint],
    ) -> bool {
        let _ = (method, arity, argument_types);
        false
    }

    fn field_hidden_below(&self, receiver: &TypeKey, field: &FieldKey) -> bool {
        let _ = (receiver, field);
        false
    }

    fn is_special_name_accessor(&self, method: &MethodKey, parameter_count: i32) -> Option<bool> {
        let _ = (method, parameter_count);
        None
    }

    fn has_instance_member(&self, declaring_type: &TypeKey, name: &str) -> Option<bool> {
        let _ = (declaring_type, name);
        None
    }

    fn declared_generic_arity(&self, method: &MethodKey, parameter_count: i32) -> Option<i32> {
        let _ = (method, parameter_count);
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn has_competing_overload_for_argument(
        &self,
        method: &MethodKey,
        position: i32,
        argument_count: i32,
        declared_parameter: &TypeConstraint,
        argument_type: &TypeConstraint,
        _all_argument_types: &[TypeConstraint],
        _is_constant: bool,
    ) -> bool {
        let _ = (
            method,
            position,
            argument_count,
            declared_parameter,
            argument_type,
        );
        false
    }
}

/// C# `readonly record struct InferenceSlot(int TypeParameter, bool ByRef)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct InferenceSlot {
    pub type_parameter: i32,
    pub by_ref: bool,
}

impl InferenceSlot {
    pub const CLOSED: InferenceSlot = InferenceSlot {
        type_parameter: -1,
        by_ref: false,
    };

    pub fn new(type_parameter: i32, by_ref: bool) -> Self {
        Self {
            type_parameter,
            by_ref,
        }
    }

    pub fn is_closed(&self) -> bool {
        self.type_parameter < 0
    }
}

/// C# `sealed partial class ParameterDefaultLookup : IMethodSignatureLookup,
/// IDelegateTypeLookup` 的签名一半（另一半在 `ParameterDefaultLookup.cs`）。
/// `_signatures` 为 `Lazy<MethodSignatureIndex>?`：C# 里模型/命名缺失时为 null，
/// 这里 `signatures: None` 对应同一情形。
pub struct MethodSignatureLookup {
    signatures: Option<Arc<OnceLock<MethodSignatureIndex>>>,
}

impl MethodSignatureLookup {
    /// C# 私有构造经 `ParameterDefaultLookup.FromMetadata` 传入 `Lazy`；Rust 里唯一
    /// 的带模型构造口。`model`/`naming` 缺一即无索引（C# `model is not null &&
    /// naming is not null`）。
    pub fn from_metadata<'m, 'g>(
        model: Option<&'m MetadataMemberModel>,
        naming: Option<&MetadataTypeNaming<'m, 'g>>,
    ) -> Self {
        let signatures = match (model, naming) {
            (Some(model), Some(naming)) => Some(Arc::new(OnceLock::from(
                MethodSignatureIndex::new(model, naming),
            ))),
            _ => None,
        };
        Self { signatures }
    }

    /// 直接给定已建好的索引（测试 / 已有模型所有权的调用方）。
    pub fn from_index(index: MethodSignatureIndex) -> Self {
        Self {
            signatures: Some(Arc::new(OnceLock::from(index))),
        }
    }

    /// 无模型（C# `_signatures == null`）。
    pub fn empty() -> Self {
        Self { signatures: None }
    }

    fn index(&self) -> Option<&MethodSignatureIndex> {
        self.signatures
            .as_ref()
            .map(|cell| cell.get().expect("initialized"))
    }
}

impl IMethodSignatureLookup for MethodSignatureLookup {
    fn generic_parameter_names(&self) -> &HashSet<String> {
        // SAFETY of the return shape: C# returns `ImmutableHashSet.Empty` when
        // there is no index. Rust must hand back a reference, so the empty
        // case leaks a process-wide empty set (built once, never mutated).
        match self.index() {
            Some(index) => index.generic_parameter_names(),
            None => empty_names(),
        }
    }

    fn type_names(&self) -> &HashSet<String> {
        match self.index() {
            Some(index) => index.type_names(),
            None => empty_names(),
        }
    }

    fn try_get_return_type(&self, method: &MethodKey, parameter_count: i32) -> Option<String> {
        self.index()
            .and_then(|index| index.try_get_return_type(method, parameter_count))
    }

    fn try_get_inference_slots(
        &self,
        method: &MethodKey,
        parameter_count: i32,
        argument_count: i32,
    ) -> Option<Vec<InferenceSlot>> {
        self.index().and_then(|index| {
            index.try_get_inference_slots(method, parameter_count, argument_count)
        })
    }

    fn can_infer_open_type_arguments(
        &self,
        method: &MethodKey,
        parameter_count: i32,
        argument_count: i32,
    ) -> bool {
        self.index().is_some_and(|index| {
            index.can_infer_open_type_arguments(method, parameter_count, argument_count)
        })
    }

    fn has_implicit_conversion(&self, from: &TypeConstraint, to: &TypeConstraint) -> bool {
        self.index()
            .is_some_and(|index| index.has_implicit_conversion(from, to))
    }

    fn is_uniform_parameter(&self, method: &MethodKey, position: i32, ty: &TypeConstraint) -> bool {
        self.index()
            .is_some_and(|index| index.is_uniform_parameter(method, position, ty))
    }

    fn int_literal_keeps_binding(
        &self,
        method: &MethodKey,
        position: i32,
        argument_count: i32,
        ty: &TypeConstraint,
        value: i64,
    ) -> bool {
        self.index().is_some_and(|index| {
            index.int_literal_keeps_binding(method, position, argument_count, ty, value)
        })
    }

    fn has_overload_at(&self, method: &MethodKey, position: i32) -> bool {
        self.index()
            .is_some_and(|index| index.has_overload_at(method, position))
    }

    fn hidden_below(&self, receiver: &TypeKey, method: &MethodKey, parameter_count: i32) -> bool {
        self.index()
            .is_some_and(|index| index.hidden_below(receiver, method, parameter_count))
    }

    fn only_explicitly_implemented(
        &self,
        receiver: &TypeKey,
        method: &MethodKey,
        parameter_count: i32,
    ) -> bool {
        self.index().is_some_and(|index| {
            index.only_explicitly_implemented(receiver, method, parameter_count)
        })
    }

    fn public_wrapper(&self, method: &MethodKey, parameter_count: i32) -> Option<String> {
        self.index()
            .and_then(|index| index.public_wrapper(method, parameter_count))
    }

    fn has_overload_with_arity(&self, method: &MethodKey, arity: i32) -> bool {
        self.index()
            .is_some_and(|index| index.has_overload_with_arity(method, arity))
    }

    fn has_overload_with_arity_for(
        &self,
        method: &MethodKey,
        arity: i32,
        argument_types: &[TypeConstraint],
    ) -> bool {
        self.index()
            .is_some_and(|index| index.has_overload_with_arity_for(method, arity, argument_types))
    }

    fn field_hidden_below(&self, receiver: &TypeKey, field: &FieldKey) -> bool {
        self.index()
            .is_some_and(|index| index.field_hidden_below(receiver, field))
    }

    fn is_special_name_accessor(&self, method: &MethodKey, parameter_count: i32) -> Option<bool> {
        self.index()
            .and_then(|index| index.is_special_name_accessor(method, parameter_count))
    }

    fn has_instance_member(&self, declaring_type: &TypeKey, name: &str) -> Option<bool> {
        self.index()
            .and_then(|index| index.has_instance_member(declaring_type, name))
    }

    fn declared_generic_arity(&self, method: &MethodKey, parameter_count: i32) -> Option<i32> {
        self.index()
            .and_then(|index| index.declared_generic_arity(method, parameter_count))
    }

    #[allow(clippy::too_many_arguments)]
    fn has_competing_overload_for_argument(
        &self,
        method: &MethodKey,
        position: i32,
        argument_count: i32,
        declared_parameter: &TypeConstraint,
        argument_type: &TypeConstraint,
        all_argument_types: &[TypeConstraint],
        is_constant: bool,
    ) -> bool {
        self.index().is_some_and(|index| {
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

impl IDelegateTypeLookup for MethodSignatureLookup {
    fn is_delegate(&self, ty: &TypeKey) -> Option<bool> {
        self.index().and_then(|index| index.is_delegate(ty))
    }

    fn invoke_parameter_count(&self, ty: &TypeKey) -> Option<i32> {
        self.index()
            .and_then(|index| index.invoke_parameter_count(ty))
    }
}

/// The process-wide empty set handed back when there is no index (C#
/// `ImmutableHashSet<string>.Empty`).
fn empty_names() -> &'static HashSet<String> {
    static EMPTY: OnceLock<HashSet<String>> = OnceLock::new();
    EMPTY.get_or_init(HashSet::new)
}

/// C# `internal sealed class MethodSignatureIndex`：按 metadata 的类型定义 / 方法定义
/// 建的签名索引。类型按"命名空间.外层.内层"（去掉 arity 后缀）对上 `TypeKey`；
/// 对不上唯一一个定义就一律放弃。
pub struct MethodSignatureIndex {
    model: MetadataMemberModel,
    naming: Naming,
    decode: Arc<dyn Fn(i32) -> Option<Il2CppTypeNode> + Send + Sync>,
    types_by_name: HashMap<String, Vec<i32>>,
    generic_parameter_names: HashSet<String>,
    type_names: HashSet<String>,
    /// C# `DeclaringTypes`（`ImmutableDictionary<int,int>`），一次算好存着：
    /// `MetadataMemberModel::declaring_types()` 每次调用都重建整表，逐调用点调用
    /// 会把热路径拖垮。内容与现算逐键相同。
    declaring_types: HashMap<i32, i32>,
}

/// The `MetadataTypeNaming` calls this index needs, behind the two things the
/// C# constructor actually touches: `DefinitionName(typeIndex, withNamespace:
/// true, withGenerics: false)` and `Render(node)`. The frontend's
/// `MetadataTypeNaming<'m, 'g>` borrows the model (and graph) by lifetime,
/// while this index owns its model; a borrowed naming cannot be stored.
/// The public constructor therefore takes a borrowed naming and captures its
/// answers into this owned helper (see [`Naming::capture`]).
struct Naming {
    definition_names: HashMap<i32, String>,
    // NOTE(port): the C# `default` arm's `_naming.Render(node)` for primitive
    // kinds is answered directly by `render_node`'s kind table below; an
    // earlier capture-per-index cache was deleted as dead duplicate state.
}

impl Naming {
    fn capture(model: &MetadataMemberModel, naming: &MetadataTypeNaming) -> Self {
        let mut definition_names = HashMap::new();
        for ty in &model.types {
            definition_names.insert(ty.index, naming.definition_name(ty.index, true, false));
        }
        Self { definition_names }
    }

    fn definition_name(&self, type_index: i32) -> String {
        self.definition_names
            .get(&type_index)
            .cloned()
            .unwrap_or_else(|| "object".to_string())
    }

    fn render_node(&self, node: &Il2CppTypeNode) -> String {
        // Only primitive kinds reach here (the `default` arm of the C#
        // `Render`); the keyword spelling is fixed by kind — the frontend's
        // `BY_KIND` table restricted to `PRIMITIVE_KINDS`.
        match node.kind {
            0x01 => "void".to_string(),
            0x02 => "bool".to_string(),
            0x03 => "char".to_string(),
            0x04 => "sbyte".to_string(),
            0x05 => "byte".to_string(),
            0x06 => "short".to_string(),
            0x07 => "ushort".to_string(),
            0x08 => "int".to_string(),
            0x09 => "uint".to_string(),
            0x0A => "long".to_string(),
            0x0B => "ulong".to_string(),
            0x0C => "float".to_string(),
            0x0D => "double".to_string(),
            0x0E => "string".to_string(),
            0x16 => "System.TypedReference".to_string(),
            0x18 => "nint".to_string(),
            0x19 => "nuint".to_string(),
            0x1B => "nint".to_string(),
            0x1C => "object".to_string(),
            _ => "object".to_string(),
        }
    }
}

const TYPE_INTERFACE: u32 = 0x20;
const OBJECT_KIND: i32 = 0x1C;

/// System.Object 上的方法：静态类也从 object 继承它们，同名时候选集合里会多出一个非泛型方法。
fn object_methods() -> &'static HashSet<&'static str> {
    static METHODS: OnceLock<HashSet<&'static str>> = OnceLock::new();
    METHODS.get_or_init(|| {
        [
            "Equals",
            "ReferenceEquals",
            "GetHashCode",
            "GetType",
            "ToString",
            "MemberwiseClone",
            "Finalize",
        ]
        .into_iter()
        .collect()
    })
}

fn is_object_method(name: &str) -> bool {
    object_methods().contains(name)
}

const PRIMITIVE_KINDS: &[i32] = &[
    0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x0E, 0x18, 0x19, 0x1C,
];

/// `DefinitionName(typeIndex, withNamespace: true, withGenerics: false)`
/// synthesized without a borrowed naming (see [`MethodSignatureIndex::with_decode`]):
/// outermost namespace, then outer-to-inner simple names joined with `.`.
fn synthetic_definition_name(
    model: &MetadataMemberModel,
    declaring: &indexmap::IndexMap<i32, i32>,
    type_index: i32,
) -> String {
    let Some(ty) = model.type_at(type_index) else {
        return "object".to_string();
    };
    let mut chain: Vec<&MetadataTypeMembers> = vec![ty];
    let mut current = type_index;
    let mut depth = 0;
    while depth < 32 {
        match declaring.get(&current) {
            Some(&outer) if outer != current => {
                let Some(outer_ty) = model.type_at(outer) else {
                    break;
                };
                chain.insert(0, outer_ty);
                current = outer;
                depth += 1;
            }
            _ => break,
        }
    }
    let mut builder = String::new();
    if let Some(root) = chain.first() {
        if !root.namespace.is_empty() {
            builder.push_str(&root.namespace);
            builder.push('.');
        }
    }
    for (level, link) in chain.iter().enumerate() {
        if level > 0 {
            builder.push('.');
        }
        builder.push_str(&MetadataTypeNaming::simple(&link.name));
    }
    builder
}

impl MethodSignatureIndex {
    /// C# `public MethodSignatureIndex(MetadataMemberModel model,
    /// MetadataTypeNaming naming)`：`decode` 就是 `naming.Node`。
    ///
    /// The C# index borrows the model and naming. The Rust index owns the
    /// model (cloned — the metadata model is a plain data table, and every
    /// sibling frontend port treats it as cloneable data), so the naming
    /// answers it needs are captured up front in [`Naming::capture`]; the
    /// decode closure falls back to a naming over the *caller's* model
    /// borrow — which the clone keeps consistent because the model is never
    /// mutated after construction.
    pub fn new<'m, 'g>(
        model: &'m MetadataMemberModel,
        naming: &MetadataTypeNaming<'m, 'g>,
    ) -> Self {
        let decode = {
            // The naming borrows `model`; the closure must therefore borrow
            // the same model. Leak-free way: rebuild the graph-backed decode
            // is impossible without the graph, so decode through a fresh
            // naming over the owned clone is only possible when the caller
            // also hands us the graph — use `with_decode` for that. Here we
            // capture decode *answers* for every type index the model can
            // reference (parameters, returns, parents, interfaces, field
            // types are all decode inputs) by invoking `naming.node` now.
            let mut answers: HashMap<i32, Option<Il2CppTypeNode>> = HashMap::new();
            let mut note = |index: i32| {
                answers.entry(index).or_insert_with(|| naming.node(index));
            };
            for method in &model.methods {
                note(method.return_type_index);
                for position in 0..method.parameter_count {
                    let parameter = method.parameter_start + position;
                    if parameter >= 0 && (parameter as usize) < model.parameters.len() {
                        note(model.parameters[parameter as usize].type_index);
                    }
                }
            }
            for ty in &model.types {
                note(ty.parent_type_index);
                for slot in ty.interfaces.start..ty.interfaces.start + ty.interfaces.count {
                    if slot >= 0 && (slot as usize) < model.interface_type_indices.len() {
                        note(model.interface_type_indices[slot as usize]);
                    }
                }
            }
            Arc::new(move |type_index: i32| answers.get(&type_index).cloned().flatten())
                as Arc<dyn Fn(i32) -> Option<Il2CppTypeNode> + Send + Sync>
        };
        Self::from_parts(model.clone(), Naming::capture(model, naming), decode)
    }

    /// C# `internal MethodSignatureIndex(model, naming, decode)`：`<paramref
    /// name="decode"/>` 把 metadata 的 TypeIndex 解成类型结构（测试里直接给）。
    pub fn with_decode(
        model: MetadataMemberModel,
        decode: Arc<dyn Fn(i32) -> Option<Il2CppTypeNode> + Send + Sync>,
    ) -> Self {
        // No borrowed naming in the test constructor: definition names are
        // synthesized locally as `Namespace.Simple(Name)` chains (the same
        // shape `MetadataTypeNaming::definition_name(.., true, false)`
        // produces for non-nested types, and the nested walk below for
        // nested ones). Production callers use `new`, which captures the
        // real naming.
        let declaring = model.declaring_types_cached();
        let mut definition_names = HashMap::new();
        for ty in &model.types {
            definition_names.insert(
                ty.index,
                synthetic_definition_name(&model, declaring, ty.index),
            );
        }
        let naming = Naming { definition_names };
        Self::from_parts(model, naming, decode)
    }

    fn from_parts(
        model: MetadataMemberModel,
        naming: Naming,
        decode: Arc<dyn Fn(i32) -> Option<Il2CppTypeNode> + Send + Sync>,
    ) -> Self {
        let mut types_by_name: HashMap<String, Vec<i32>> = HashMap::new();
        for ty in &model.types {
            let name = naming.definition_name(ty.index);
            types_by_name.entry(name).or_default().push(ty.index);
        }

        let generic_parameter_names = model
            .generic_parameters
            .iter()
            .map(|parameter| parameter.name.clone())
            .filter(|name| !name.is_empty())
            .collect::<HashSet<String>>();
        let type_names = model
            .types
            .iter()
            .map(|ty| MetadataTypeNaming::simple(&ty.name))
            .filter(|name| !name.is_empty())
            .collect::<HashSet<String>>();

        let declaring_types = model
            .declaring_types_cached()
            .iter()
            .map(|(key, value)| (*key, *value))
            .collect::<HashMap<i32, i32>>();

        Self {
            model,
            naming,
            decode,
            types_by_name,
            generic_parameter_names,
            type_names,
            declaring_types,
        }
    }

    pub fn generic_parameter_names(&self) -> &HashSet<String> {
        &self.generic_parameter_names
    }

    pub fn type_names(&self) -> &HashSet<String> {
        &self.type_names
    }

    fn type_at(&self, index: i32) -> Option<&MetadataTypeMembers> {
        self.model.type_at(index)
    }

    fn container_count(&self, container: i32) -> i32 {
        if container >= 0 && (container as usize) < self.model.generic_containers.len() {
            self.model.generic_containers[container as usize]
                .type_argument_count
                .max(0)
        } else {
            0
        }
    }

    fn arity_of_method(&self, method: &MetadataMethodMember) -> i32 {
        self.container_count(method.generic_container_index)
    }

    fn generic_arity(&self, ty: i32) -> i32 {
        match self.type_at(ty) {
            Some(definition) => self.container_count(definition.generic_container_index),
            None => 0,
        }
    }

    /// 按实参定了型的泛型调用，方法名里带着类型实参（`SetSyncVar<Vector3>`）；元数据里的名字没有。
    fn declared_name(name: &str) -> &str {
        match name.find('<') {
            Some(generic) if generic > 0 => &name[..generic],
            _ => name,
        }
    }

    fn methods(&self, ty: i32, name: &str) -> Vec<MetadataMethodMember> {
        let name = Self::declared_name(name);
        let Some(definition) = self.type_at(ty) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let mut index = definition.methods.start;
        while index < definition.methods.start + definition.methods.count {
            if index >= 0
                && (index as usize) < self.model.methods.len()
                && self.model.methods[index as usize].name == name
            {
                out.push(self.model.methods[index as usize].clone());
            }
            index += 1;
        }
        out
    }

    fn has_non_method_member(&self, ty: i32, name: &str) -> bool {
        let Some(definition) = self.type_at(ty) else {
            return true;
        };

        let mut index = definition.fields.start;
        while index < definition.fields.start + definition.fields.count {
            if index >= 0
                && (index as usize) < self.model.fields.len()
                && self.model.fields[index as usize].name == name
            {
                return true;
            }
            index += 1;
        }

        let mut index = definition.properties.start;
        while index < definition.properties.start + definition.properties.count {
            if index >= 0
                && (index as usize) < self.model.properties.len()
                && self.model.properties[index as usize].name == name
            {
                return true;
            }
            index += 1;
        }

        let mut index = definition.events.start;
        while index < definition.events.start + definition.events.count {
            if index >= 0
                && (index as usize) < self.model.events.len()
                && self.model.events[index as usize].name == name
            {
                return true;
            }
            index += 1;
        }

        let mut slot = definition.nested_types.start;
        while slot < definition.nested_types.start + definition.nested_types.count {
            if slot >= 0 && (slot as usize) < self.model.nested_type_indices.len() {
                let nested_index = self.model.nested_type_indices[slot as usize];
                if let Some(nested) = self.type_at(nested_index) {
                    if MetadataTypeNaming::simple(&nested.name) == name {
                        return true;
                    }
                }
            }
            slot += 1;
        }

        false
    }

    /// 类型自己加各级基类；有一级解不出来就给 null。接口没有基类，成员查找连同各级基接口一起找
    /// （`ICmpSdk : ISpSdk`：`CMP.Instance.Initialize(…)` 绑的是 ISpSdk 上声明的 Initialize）。
    fn chain(&self, ty: i32) -> Option<Vec<i32>> {
        if let Some(root) = self.type_at(ty) {
            if (root.flags & TYPE_INTERFACE) != 0 {
                return self.base_interfaces(ty);
            }
        }

        let mut chain = Vec::new();
        let mut current = ty;
        while current >= 0 && chain.len() < 64 {
            if chain.contains(&current) {
                return None;
            }
            let Some(definition) = self.type_at(current) else {
                return None;
            };
            chain.push(current);
            if definition.parent_type_index < 0 {
                return Some(chain);
            }

            // System.Object 在签名里按 IL2CPP_TYPE_OBJECT 编码，没有 typeDefinition 下标。它的成员
            // 只有 ObjectMethods 那几个名字，调用方已经排除。
            let node = (self.decode)(definition.parent_type_index);
            if let Some(node) = &node {
                if node.kind == OBJECT_KIND {
                    return Some(chain);
                }
            }
            let Some(parent) = node.and_then(|node| node.type_definition_index) else {
                return None;
            };
            current = parent;
        }

        None
    }

    /// 接口自己加它继承的全部接口（逐级展开、去重）；有一个解不出来就给 null。
    fn base_interfaces(&self, ty: i32) -> Option<Vec<i32>> {
        let mut result = vec![ty];
        let mut at = 0;
        while at < result.len() && result.len() < 64 {
            let Some(definition) = self.type_at(result[at]) else {
                return None;
            };
            let mut slot = definition.interfaces.start;
            while slot < definition.interfaces.start + definition.interfaces.count {
                if slot < 0 || (slot as usize) >= self.model.interface_type_indices.len() {
                    return None;
                }
                let type_index = self.model.interface_type_indices[slot as usize];
                let Some(inherited) =
                    (self.decode)(type_index).and_then(|node| node.type_definition_index)
                else {
                    return None;
                };
                if !result.contains(&inherited) {
                    result.push(inherited);
                }
                slot += 1;
            }
            at += 1;
        }

        Some(result)
    }

    fn parameter_node(
        &self,
        method: &MetadataMethodMember,
        position: i32,
    ) -> Option<Il2CppTypeNode> {
        let index = method.parameter_start + position;
        if index >= 0 && (index as usize) < self.model.parameters.len() {
            (self.decode)(self.model.parameters[index as usize].type_index)
        } else {
            None
        }
    }

    /// C# private `Parameter(...)` — identical to `ParameterNode` (C# keeps both
    /// spellings: `ParameterNode` in the `PublicWrapper`/`OnlyExplicitlyImplemented`
    /// paths, `Parameter` elsewhere). One implementation serves both.
    fn parameter(&self, method: &MetadataMethodMember, position: i32) -> Option<Il2CppTypeNode> {
        self.parameter_node(method, position)
    }

    /// 同一个类型（不看 byref 与形参属性）。
    fn same_type(left: Option<&Il2CppTypeNode>, right: Option<&Il2CppTypeNode>) -> bool {
        let (Some(left), Some(right)) = (left, right) else {
            return false;
        };
        left.kind == right.kind
            && left.type_definition_index == right.type_definition_index
            && left.array_rank == right.array_rank
            && left.generic_parameter_index == right.generic_parameter_index
            && match (&left.element, &right.element) {
                (None, None) => true,
                (Some(a), Some(b)) => Self::same_type(Some(a), Some(b)),
                _ => false,
            }
            && left.arguments().len() == right.arguments().len()
            && left
                .arguments()
                .iter()
                .zip(right.arguments().iter())
                .all(|(a, b)| Self::same_type(Some(a), Some(b)))
    }

    fn generic_number(&self, node: &Il2CppTypeNode) -> Option<i32> {
        let parameter = node.generic_parameter_index?;
        if parameter >= 0 && (parameter as usize) < self.model.generic_parameters.len() {
            Some(self.model.generic_parameters[parameter as usize].number)
        } else {
            None
        }
    }

    fn mentions_method_parameter(node: &Il2CppTypeNode) -> bool {
        node.kind == M_VAR
            || node
                .element
                .as_deref()
                .is_some_and(Self::mentions_method_parameter)
            || node.arguments().iter().any(Self::mentions_method_parameter)
    }

    /// 形参在某一位上的形态：不含方法类型形参（-1），或者就是第 k 个方法类型形参本身。
    /// 嵌套在别的类型里（`IEnumerable<T>`、`T[]`、`Func<T>`）给 null：
    /// 那要走 C# 推断的结构化分支，这里不去复刻。
    fn slot(&self, method: &MetadataMethodMember, position: i32) -> Option<InferenceSlot> {
        let index = method.parameter_start + position;
        if index < 0 || (index as usize) >= self.model.parameters.len() {
            return None;
        }
        let node = (self.decode)(self.model.parameters[index as usize].type_index)?;
        if node.kind == M_VAR {
            return self
                .generic_number(&node)
                .map(|number| InferenceSlot::new(number, node.by_ref));
        }
        if Self::mentions_method_parameter(&node) {
            None
        } else {
            Some(InferenceSlot::CLOSED)
        }
    }

    fn type_index(&self, key: &TypeKey) -> Option<i32> {
        let name = Self::canonical_name(key)?;
        let list = self.types_by_name.get(&name)?;
        if list.len() == 1 {
            return Some(list[0]);
        }

        // 同名只差泛型元数的几个定义（Task 与 Task`1、Action 与 Action`1）：按键上的元数挑唯一的那个；说不出元数、挑不出唯一的照旧放弃。
        let arity = Self::key_arity(key)?;
        let matching: Vec<i32> = list
            .iter()
            .copied()
            .filter(|index| self.generic_arity(*index) == arity)
            .collect();
        if matching.len() == 1 {
            Some(matching[0])
        } else {
            None
        }
    }

    /// 键上的泛型元数：实参个数，或名字末尾的 `` `n ``；都没有是 0。名字里带尖括号写法的说不清。
    fn key_arity(key: &TypeKey) -> Option<i32> {
        if !key.arguments().is_empty() {
            return Some(key.arguments().len() as i32);
        }

        if key.name.contains('<') {
            return None;
        }

        let Some(tick) = key.name.rfind('`') else {
            return Some(0);
        };
        Some(key.name[tick + 1..].parse::<i32>().ok()?)
    }

    /// `TypeKey` 的定义名写成 metadata 那一侧的形状：`命名空间.外层.内层`，
    /// 每段去掉反引号 arity、尖括号换成下划线（与 `MetadataTypeNaming.Simple` 一致），
    /// 名字尾巴上的实参（`Enumerator<object>`）去掉，`+` 当作嵌套分隔。
    pub fn canonical_name(key: &TypeKey) -> Option<String> {
        let mut name: &str = &key.name;
        let open = name.find('<');
        if let Some(open) = open {
            if open > 0 && name.ends_with('>') {
                name = &name[..open];
            }
        }

        if name.is_empty() {
            return None;
        }

        let full = if key.namespace.is_empty() {
            name.to_string()
        } else {
            format!("{}.{}", key.namespace, name)
        };
        Some(
            full.replace('+', ".")
                .split('.')
                .map(MetadataTypeNaming::simple)
                .collect::<Vec<String>>()
                .join("."),
        )
    }

    /// 把声明类型写成 C# 类型名，类型形参代入调用的实参。写法与发射端的类型名一致
    /// （命名空间全称、基元写关键字、`Nullable<X>` 写 `X?`）；拿不准的结构给 null。
    ///
    /// Deviation: the C# `Class`/`ValueType` arm ends in `_naming.Render(node)`.
    /// This port evaluates the same rendering from captured data:
    /// `MetadataTypeNaming::render_node`'s class/value arm is
    /// `named(definition, true)` = primitive-keyword table, else
    /// `DefinitionName(..., withNamespace: true, withGenerics: true)`.
    /// The `withGenerics: true` suffix (own parameter names) is *not*
    /// reproduced for the container-count-zero types this arm is restricted
    /// to — a type with container count 0 has no own parameters, so
    /// `withGenerics` adds nothing there. The primitive keyword table is
    /// applied via the public `MetadataTypeNaming` behaviour mirrored in
    /// `naming_render_class_value` (System.* keywords; everything else is the
    /// full definition name).
    fn render(
        &self,
        node: &Il2CppTypeNode,
        class_arguments: Option<&Arc<[String]>>,
        method_arguments: Option<&Arc<[String]>>,
    ) -> Option<String> {
        if node.by_ref {
            return None;
        }

        match node.kind {
            SZ_ARRAY => {
                let single = node.element.as_deref()?;
                let element = self.render(single, class_arguments, method_arguments)?;
                Some(format!("{element}[]"))
            }
            ARRAY => {
                let multi = node.element.as_deref()?;
                let inner = self.render(multi, class_arguments, method_arguments)?;
                Some(format!(
                    "{}[{}]",
                    inner,
                    ",".repeat((node.array_rank.max(1) - 1) as usize)
                ))
            }
            VAR => {
                let class_slot = self.generic_number(node)?;
                let class_arguments = class_arguments?;
                if class_slot >= 0 && (class_slot as usize) < class_arguments.len() {
                    Some(class_arguments[class_slot as usize].clone())
                } else {
                    None
                }
            }
            M_VAR => {
                let method_slot = self.generic_number(node)?;
                let method_arguments = method_arguments?;
                if method_slot >= 0 && (method_slot as usize) < method_arguments.len() {
                    Some(method_arguments[method_slot as usize].clone())
                } else {
                    None
                }
            }
            GENERIC_INSTANCE => {
                let definition = node.type_definition_index?;
                let generic = self.type_at(definition)?;
                if self.in_generic_outer(definition) {
                    return None;
                }

                let mut arguments: Vec<String> = Vec::new();
                for argument in node.arguments() {
                    arguments.push(self.render(argument, class_arguments, method_arguments)?);
                }
                if arguments.is_empty() {
                    return None;
                }

                if generic.full_name() == "System.Nullable`1" {
                    return if arguments.len() == 1 {
                        Some(format!("{}?", arguments[0]))
                    } else {
                        None
                    };
                }

                Some(format!(
                    "{}<{}>",
                    self.naming.definition_name(definition),
                    arguments.join(", ")
                ))
            }
            CLASS | VALUE_TYPE => {
                let plain = node.type_definition_index?;
                let ty = self.type_at(plain)?;
                if self.container_count(ty.generic_container_index) == 0
                    && !self.in_generic_outer(plain)
                {
                    Some(self.naming_render_class_value(node))
                } else {
                    None
                }
            }
            _ => {
                if PRIMITIVE_KINDS.contains(&node.kind) {
                    Some(self.naming.render_node(node))
                } else {
                    None
                }
            }
        }
    }

    /// `MetadataTypeNaming.Render(node)` restricted to the C# class/value arm:
    /// primitive full names become C# keywords, everything else the full
    /// definition name (types reaching here have container count 0, so
    /// `withGenerics: true` appends nothing).
    fn naming_render_class_value(&self, node: &Il2CppTypeNode) -> String {
        let definition = node.type_definition_index.expect("class/value node");
        if let Some(ty) = self.type_at(definition) {
            let full = ty.full_name();
            let keyword = match full.as_str() {
                "System.Void" => Some("void"),
                "System.Boolean" => Some("bool"),
                "System.Char" => Some("char"),
                "System.SByte" => Some("sbyte"),
                "System.Byte" => Some("byte"),
                "System.Int16" => Some("short"),
                "System.UInt16" => Some("ushort"),
                "System.Int32" => Some("int"),
                "System.UInt32" => Some("uint"),
                "System.Int64" => Some("long"),
                "System.UInt64" => Some("ulong"),
                "System.Single" => Some("float"),
                "System.Double" => Some("double"),
                "System.String" => Some("string"),
                "System.Object" => Some("object"),
                "System.IntPtr" => Some("nint"),
                "System.UIntPtr" => Some("nuint"),
                "System.Decimal" => Some("decimal"),
                _ => None,
            };
            if let Some(keyword) = keyword {
                return keyword.to_string();
            }
        }
        self.naming.definition_name(definition)
    }

    /// 嵌套在泛型外层里的类型：实参分属哪一层的写法两边未必一致，不比。
    fn in_generic_outer(&self, definition: i32) -> bool {
        let mut current = definition;
        let mut depth = 0;
        while depth < 32 {
            let Some(outer) = self.declaring_types.get(&current).copied() else {
                return false;
            };
            if outer == current {
                return true;
            }
            let Some(ty) = self.type_at(outer) else {
                return true;
            };
            if self.container_count(ty.generic_container_index) > 0 {
                return true;
            }
            current = outer;
            depth += 1;
        }

        false
    }

    fn class_arguments(&self, ty: i32, key: &TypeKey) -> Option<Arc<[String]>> {
        let count = match self.type_at(ty) {
            Some(definition) => self.container_count(definition.generic_container_index),
            None => 0,
        };
        if count == 0 {
            return Some(Arc::from(Vec::<String>::new()));
        }

        if key.arguments().len() == count as usize {
            Some(Arc::from(
                key.arguments()
                    .iter()
                    .map(CSharpTypeRenderer::render_name_key)
                    .collect::<Vec<String>>(),
            ))
        } else {
            None
        }
    }

    fn method_arguments(method: &MethodKey) -> Option<Arc<[String]>> {
        if method.is_constructed() {
            Some(Arc::from(
                method
                    .arguments()
                    .iter()
                    .map(CSharpTypeRenderer::render_name_key)
                    .collect::<Vec<String>>(),
            ))
        } else if method.generic_arity == 0 {
            Some(Arc::from(Vec::<String>::new()))
        } else {
            None
        }
    }

    fn collect_method_type_parameters(
        &self,
        node: &Il2CppTypeNode,
        slots: &mut HashSet<i32>,
        depth: i32,
    ) {
        if depth > 8 {
            return;
        }

        if node.kind == M_VAR {
            if let Some(mvar_slot) = self.generic_number(node) {
                if mvar_slot >= 0 {
                    slots.insert(mvar_slot);
                    return;
                }
            }
        }

        if let Some(element) = &node.element {
            self.collect_method_type_parameters(element, slots, depth + 1);
        }

        for argument in node.arguments() {
            self.collect_method_type_parameters(argument, slots, depth + 1);
        }
    }

    /// 第 `from` 位起的形参在调用点都能不写：metadata 里带默认值，或者是最后一个数组形参（可能是 params）。
    /// 写不全的候选对少给了实参的调用不适用，不进重载决议。
    fn omittable_from(&self, candidate: &MetadataMethodMember, from: i32) -> bool {
        let mut position = from.max(0);
        while position < candidate.parameter_count {
            let is_sz_array_last = position == candidate.parameter_count - 1
                && self
                    .parameter(candidate, position)
                    .is_some_and(|node| node.kind == SZ_ARRAY);
            if !self
                .model
                .parameter_defaults
                .contains_key(&(candidate.parameter_start + position))
                && !is_sz_array_last
            {
                return false;
            }
            position += 1;
        }

        true
    }
}

impl IMethodSignatureLookup for MethodSignatureIndex {
    fn generic_parameter_names(&self) -> &HashSet<String> {
        &self.generic_parameter_names
    }

    fn type_names(&self) -> &HashSet<String> {
        &self.type_names
    }

    fn try_get_return_type(&self, method: &MethodKey, parameter_count: i32) -> Option<String> {
        if is_object_method(&method.name) || self.type_index(&method.declaring_type).is_none() {
            return None;
        }
        let ty = self.type_index(&method.declaring_type)?;
        let chain = self.chain(ty)?;

        // 静态调用 `C.M(...)` 最终绑到哪个重载由 C# 按实参决定，未必是 IR 里那一个。要求 C 及其
        // 基类里所有叫 M 的方法（不论形参个数）返回类型都一样，静态类型才与绑定结果无关。
        let arity = if method.is_constructed() {
            method.arguments().len() as i32
        } else {
            method.generic_arity
        };
        let class_arguments = self.class_arguments(ty, &method.declaring_type);
        let method_arguments = Self::method_arguments(method);
        let mut found: Option<String> = None;
        let mut target = false;
        for level in &chain {
            if self.has_non_method_member(*level, &method.name) {
                return None;
            }

            for candidate in self.methods(*level, &method.name) {
                target |= *level == ty
                    && candidate.parameter_count == parameter_count
                    && self.arity_of_method(&candidate) == arity;
                let rendered = match (self.decode)(candidate.return_type_index) {
                    Some(node) if !node.by_ref => self.render(
                        &node,
                        if *level == ty {
                            class_arguments.as_ref()
                        } else {
                            None
                        },
                        if self.arity_of_method(&candidate) == arity {
                            method_arguments.as_ref()
                        } else {
                            None
                        },
                    ),
                    _ => None,
                };
                let Some(rendered) = rendered else {
                    return None;
                };
                if let Some(found) = &found {
                    if found != &rendered {
                        return None;
                    }
                } else {
                    found = Some(rendered);
                }
            }
        }

        if !target {
            return None;
        }
        found
    }

    fn try_get_inference_slots(
        &self,
        method: &MethodKey,
        parameter_count: i32,
        argument_count: i32,
    ) -> Option<Vec<InferenceSlot>> {
        let arity = method.arguments().len() as i32;
        if arity == 0 || argument_count > parameter_count || is_object_method(&method.name) {
            return None;
        }
        let ty = self.type_index(&method.declaring_type)?;
        let declaring = self.type_at(ty)?;
        if (declaring.flags & TYPE_INTERFACE) != 0 {
            return None;
        }
        let chain = self.chain(ty)?;

        // 静态调用 `C.M(...)` 的候选是 C 及其各级基类里所有叫 M 的方法（静态与实例都算，
        // 重载决议之后才查静态性）。同名的字段 / 属性 / 事件 / 嵌套类型会参与成员查找，直接放弃。
        let mut candidates: Vec<MetadataMethodMember> = Vec::new();
        for level in &chain {
            if self.has_non_method_member(*level, &method.name) {
                return None;
            }
            candidates.extend(self.methods(*level, &method.name));
        }

        let mut result: Vec<Option<InferenceSlot>> = vec![None; argument_count.max(0) as usize];
        let mut target = false;
        for candidate in &candidates {
            // 显式写法只看 arity 相同的方法；省掉之后非泛型和别的 arity 也进来了，候选集合就变了。
            if self.arity_of_method(candidate) != arity {
                return None;
            }

            target |= candidate.declaring_type_index == ty
                && candidate.parameter_count == parameter_count;
            let mut position = 0;
            while position < candidate.parameter_count {
                let Some(slot) = self.slot(candidate, position) else {
                    return None;
                };

                if position >= argument_count {
                    // 靠默认值补上的形参若含类型形参，推断就少了一条来源；显式写法里它照样可用。
                    if !slot.is_closed() {
                        return None;
                    }
                    position += 1;
                    continue;
                }

                if let Some(seen) = result[position as usize] {
                    if seen != slot {
                        return None;
                    }
                }
                result[position as usize] = Some(slot);
                position += 1;
            }
        }

        let built: Vec<InferenceSlot> = result
            .into_iter()
            .map(|slot| slot.unwrap_or(InferenceSlot::CLOSED))
            .collect();
        if !target {
            return None;
        }
        for parameter in 0..arity {
            if !built.iter().any(|slot| slot.type_parameter == parameter) {
                return None;
            }
        }

        Some(built)
    }

    fn can_infer_open_type_arguments(
        &self,
        method: &MethodKey,
        parameter_count: i32,
        argument_count: i32,
    ) -> bool {
        let arity = method.arguments().len() as i32;
        if arity == 0
            || argument_count <= 0
            || argument_count > parameter_count
            || is_object_method(&method.name)
        {
            return false;
        }
        let Some(ty) = self.type_index(&method.declaring_type) else {
            return false;
        };
        let Some(declaring) = self.type_at(ty) else {
            return false;
        };
        if (declaring.flags & TYPE_INTERFACE) != 0 {
            return false;
        }
        let Some(chain) = self.chain(ty) else {
            return false;
        };

        let mut candidates: Vec<MetadataMethodMember> = Vec::new();
        for level in &chain {
            if self.has_non_method_member(*level, &method.name) {
                return false;
            }
            candidates.extend(self.methods(*level, &method.name));
        }

        // 仅当目标方法名在继承链上无重载竞争（唯一候选）且至少有一位可见形参直接为裸方法类型形参（MVar）时省略开放类型实参：
        // 既避免改变重载决议，又保留 ICollection<T>/IList<T>/IEnumerable<T> 等容器 RGCTX 调用的显式 `<T>` 实例化。
        if candidates.len() != 1 {
            return false;
        }

        let candidate = &candidates[0];
        if self.arity_of_method(candidate) != arity
            || candidate.declaring_type_index != ty
            || candidate.parameter_count != parameter_count
        {
            return false;
        }

        let mut inferred: HashSet<i32> = HashSet::new();
        let mut has_bare_mvar = false;
        let mut position = 0;
        while position < argument_count {
            let Some(param_node) = self.parameter(candidate, position) else {
                return false;
            };

            if param_node.kind == M_VAR {
                has_bare_mvar = true;
            }

            self.collect_method_type_parameters(&param_node, &mut inferred, 0);
            position += 1;
        }

        if !has_bare_mvar {
            return false;
        }

        let mut k = 0;
        while k < arity {
            if !inferred.contains(&k) {
                return false;
            }
            k += 1;
        }

        let mut position = argument_count;
        while position < candidate.parameter_count {
            let Some(defaulted) = self.parameter(candidate, position) else {
                return false;
            };

            let mut defaulted_mvars: HashSet<i32> = HashSet::new();
            self.collect_method_type_parameters(&defaulted, &mut defaulted_mvars, 0);
            if !defaulted_mvars.is_empty() {
                return false;
            }
            position += 1;
        }

        true
    }

    fn has_implicit_conversion(&self, from: &TypeConstraint, to: &TypeConstraint) -> bool {
        let (source, target) = match (from, to) {
            (
                TypeConstraint::ManagedValue { ty: source, .. },
                TypeConstraint::ManagedValue { ty: target, .. },
            ) => (source, target),
            _ => return false,
        };
        if source == target {
            return false;
        }

        let parameter = CSharpTypeRenderer::render_name(from);
        let result = CSharpTypeRenderer::render_name(to);
        for key in [source, target] {
            let Some(ty) = self.type_index(key) else {
                continue;
            };
            let Some(arguments) = self.class_arguments(ty, key) else {
                continue;
            };

            for candidate in self.methods(ty, "op_Implicit") {
                if candidate.parameter_count == 1
                    && self.arity_of_method(&candidate) == 0
                    && self.parameter(&candidate, 0).is_some_and(|input| {
                        self.render(&input, Some(&arguments), None).as_deref()
                            == Some(parameter.as_str())
                    })
                    && (self.decode)(candidate.return_type_index).is_some_and(|output| {
                        self.render(&output, Some(&arguments), None).as_deref()
                            == Some(result.as_str())
                    })
                {
                    return true;
                }
            }
        }

        false
    }

    fn is_uniform_parameter(&self, method: &MethodKey, position: i32, ty: &TypeConstraint) -> bool {
        if position < 0 || is_object_method(&method.name) {
            return false;
        }
        let Some(host) = self.type_index(&method.declaring_type) else {
            return false;
        };
        let Some(chain) = self.chain(host) else {
            return false;
        };

        let expected = CSharpTypeRenderer::render_name(ty);
        let arity = if method.is_constructed() {
            method.arguments().len() as i32
        } else {
            method.generic_arity
        };
        let class_arguments = self.class_arguments(host, &method.declaring_type);
        let method_arguments = Self::method_arguments(method);
        let mut target = false;
        for level in &chain {
            if self.has_non_method_member(*level, &method.name) {
                return false;
            }

            for candidate in self.methods(*level, &method.name) {
                if candidate.parameter_count <= position {
                    continue;
                }

                let matches = self.parameter(&candidate, position).is_some_and(|node| {
                    self.render(
                        &node,
                        if *level == host {
                            class_arguments.as_ref()
                        } else {
                            None
                        },
                        if self.arity_of_method(&candidate) == arity {
                            method_arguments.as_ref()
                        } else {
                            None
                        },
                    )
                    .as_deref()
                        == Some(expected.as_str())
                });
                if !matches {
                    return false;
                }

                target = true;
            }
        }

        target
    }

    fn int_literal_keeps_binding(
        &self,
        method: &MethodKey,
        position: i32,
        argument_count: i32,
        ty: &TypeConstraint,
        value: i64,
    ) -> bool {
        if position < 0 || is_object_method(&method.name) {
            return false;
        }
        let Some(host) = self.type_index(&method.declaring_type) else {
            return false;
        };
        let Some(chain) = self.chain(host) else {
            return false;
        };

        let expected = CSharpTypeRenderer::render_name(ty);
        let arity = if method.is_constructed() {
            method.arguments().len() as i32
        } else {
            method.generic_arity
        };
        let class_arguments = self.class_arguments(host, &method.declaring_type);
        let method_arguments = Self::method_arguments(method);
        let mut target = false;
        for level in &chain {
            if self.has_non_method_member(*level, &method.name) {
                return false;
            }

            for candidate in self.methods(*level, &method.name) {
                // 形参比实参少：除非最后一个是数组（可能是 params），不适用。形参比实参多：多出来的都能省（带默认值 / params）才适用
                // （DateTime(int year, int month, int day) 接不了一个实参，不和 DateTime(long ticks) 争 `new DateTime(0)`）。
                if candidate.parameter_count < argument_count {
                    if candidate.parameter_count > 0
                        && self
                            .parameter(&candidate, candidate.parameter_count - 1)
                            .is_none_or(|node| node.kind == SZ_ARRAY)
                    {
                        return false;
                    }

                    continue;
                }

                if !self.omittable_from(&candidate, argument_count) {
                    continue;
                }

                let Some(node) = self.parameter(&candidate, position) else {
                    return false;
                };

                let rendered = self.render(
                    &node,
                    if *level == host {
                        class_arguments.as_ref()
                    } else {
                        None
                    },
                    if self.arity_of_method(&candidate) == arity {
                        method_arguments.as_ref()
                    } else {
                        None
                    },
                );
                if rendered.as_deref() == Some(expected.as_str()) {
                    target = true;
                } else if !self.declared_beats_int_literal(
                    &expected,
                    &node,
                    rendered.as_deref(),
                    value,
                ) {
                    return false;
                }
            }
        }

        target
    }

    /// C# `PublicWrapper`：Unity 绑定的私有包装 `Internal_X`（公开的 `X` 体里就是转调它；
    /// il2cpp 把公开方法内联掉、调用点只剩包装）。
    fn public_wrapper(&self, method: &MethodKey, parameter_count: i32) -> Option<String> {
        const PREFIX: &str = "Internal_";
        const ACCESS_MASK: u16 = 0x0007;
        const PUBLIC_ACCESS: u16 = 0x0006;
        const IS_STATIC: u16 = 0x0010;
        const INTERNAL_CALL: u16 = 0x1000;
        if !method.name.starts_with(PREFIX) || method.name.len() <= PREFIX.len() {
            return None;
        }
        let ty = self.type_index(&method.declaring_type)?;

        let is_unity_binding_namespace = {
            let ns: &str = &method.declaring_type.namespace;
            ns == "UnityEngine" || ns.starts_with("UnityEngine.")
        };
        let name = &method.name[PREFIX.len()..];
        let inner: Vec<MetadataMethodMember> = self
            .methods(ty, &method.name)
            .into_iter()
            .filter(|candidate| candidate.parameter_count == parameter_count)
            .collect();
        let outer: Vec<MetadataMethodMember> = self
            .methods(ty, name)
            .into_iter()
            .filter(|candidate| candidate.parameter_count == parameter_count)
            .collect();
        if inner.len() != 1 || outer.len() != 1 {
            return None;
        }
        let (wrapped, exposed) = (&inner[0], &outer[0]);
        if (!is_unity_binding_namespace && (wrapped.implementation_flags & INTERNAL_CALL) == 0)
            || (wrapped.flags & IS_STATIC) == 0
            || (wrapped.flags & ACCESS_MASK) == PUBLIC_ACCESS
            || (exposed.flags & IS_STATIC) == 0
            || (exposed.flags & ACCESS_MASK) != PUBLIC_ACCESS
            || self.arity_of_method(wrapped) != 0
            || self.arity_of_method(exposed) != 0
            || self.has_non_method_member(ty, name)
        {
            return None;
        }
        let wrapped_return = (self.decode)(wrapped.return_type_index);
        let exposed_return = (self.decode)(exposed.return_type_index);
        if !Self::same_type(wrapped_return.as_ref(), exposed_return.as_ref()) {
            return None;
        }

        let mut position = 0;
        while position < parameter_count {
            // 公开方法按值传，包装按 [In] ref 传同一个类型（被调方只读）；按 ref / out 传的不是同一种调用。
            let Some(passed) = self.parameter_node(wrapped, position) else {
                return None;
            };
            let Some(declared) = self.parameter_node(exposed, position) else {
                return None;
            };
            if declared.by_ref {
                return None;
            }
            if passed.by_ref
                && ((passed.attributes & 0x0001) == 0 || (passed.attributes & 0x0002) != 0)
            {
                return None;
            }
            if !Self::same_type(Some(&passed), Some(&declared)) {
                return None;
            }
            position += 1;
        }

        Some(name.to_string())
    }

    fn has_overload_with_arity(&self, method: &MethodKey, arity: i32) -> bool {
        self.has_overload_with_arity_for(method, arity, &[])
    }

    fn has_overload_with_arity_for(
        &self,
        method: &MethodKey,
        arity: i32,
        argument_types: &[TypeConstraint],
    ) -> bool {
        if arity < 0 {
            return false;
        }
        let Some(host) = self.type_index(&method.declaring_type) else {
            return false;
        };
        let Some(chain) = self.chain(host) else {
            return false;
        };

        let method_arity = if method.is_constructed() {
            method.arguments().len() as i32
        } else {
            method.generic_arity
        };
        let class_arguments = self.class_arguments(host, &method.declaring_type);
        let method_arguments = Self::method_arguments(method);
        for level in &chain {
            if method.name.as_ref() == ".ctor" && *level != host {
                continue;
            }

            for candidate in self.methods(*level, &method.name) {
                if candidate.parameter_count != arity {
                    continue;
                }

                if argument_types.is_empty()
                    || self.all_positions_compatible(
                        &candidate,
                        if *level == host {
                            class_arguments.as_ref()
                        } else {
                            None
                        },
                        if self.arity_of_method(&candidate) == method_arity {
                            method_arguments.as_ref()
                        } else {
                            None
                        },
                        argument_types,
                        -1,
                        arity.min(argument_types.len() as i32),
                    )
                {
                    return true;
                }
            }
        }

        false
    }

    fn field_hidden_below(&self, receiver: &TypeKey, field: &FieldKey) -> bool {
        let Some(low) = self.type_index(receiver) else {
            return false;
        };
        let Some(high) = self.type_index(&field.declaring_type) else {
            return false;
        };
        if low == high {
            return false;
        }
        let Some(chain) = self.chain(low) else {
            return false;
        };
        if !chain.contains(&high) {
            return false;
        }

        for level in chain.iter().take_while(|level| **level != high) {
            let Some(definition) = self.type_at(*level) else {
                continue;
            };

            let mut index = definition.fields.start;
            while index < definition.fields.start + definition.fields.count {
                if index >= 0
                    && (index as usize) < self.model.fields.len()
                    && self.model.fields[index as usize].name == field.name.as_ref()
                {
                    return true;
                }
                index += 1;
            }
        }

        false
    }

    fn is_special_name_accessor(&self, method: &MethodKey, parameter_count: i32) -> Option<bool> {
        const SPECIAL_NAME: u16 = 0x0800;
        let host = self.type_index(&method.declaring_type)?;
        let chain = self.chain(host)?;

        let mut found_any = false;
        for level in &chain {
            for candidate in self.methods(*level, &method.name) {
                if candidate.parameter_count != parameter_count {
                    continue;
                }

                found_any = true;
                if (candidate.flags & SPECIAL_NAME) != 0 {
                    return Some(true);
                }
            }
        }

        if found_any { Some(false) } else { None }
    }

    fn has_overload_at(&self, method: &MethodKey, position: i32) -> bool {
        if position < 0 {
            return false;
        }
        let Some(host) = self.type_index(&method.declaring_type) else {
            return false;
        };
        let Some(chain) = self.chain(host) else {
            return false;
        };

        let mut reaching = 0;
        for level in &chain {
            if method.name.as_ref() == ".ctor" && *level != host {
                continue;
            }

            for candidate in self.methods(*level, &method.name) {
                if candidate.parameter_count > position {
                    reaching += 1;
                    if reaching > 1 {
                        return true;
                    }
                }
            }
        }

        false
    }

    fn declared_generic_arity(&self, method: &MethodKey, parameter_count: i32) -> Option<i32> {
        if parameter_count < 0 {
            return None;
        }
        let host = self.type_index(&method.declaring_type)?;
        let chain = self.chain(host)?;

        let mut unique_arity: Option<i32> = None;
        for level in &chain {
            if method.name.as_ref() == ".ctor" && *level != host {
                continue;
            }

            for candidate in self.methods(*level, &method.name) {
                if candidate.parameter_count != parameter_count {
                    continue;
                }

                let candidate_arity = self.arity_of_method(&candidate);
                match unique_arity {
                    None => unique_arity = Some(candidate_arity),
                    Some(existing) if existing != candidate_arity => return None,
                    _ => {}
                }
            }
        }

        unique_arity
    }

    #[allow(clippy::too_many_arguments)]
    fn has_competing_overload_for_argument(
        &self,
        method: &MethodKey,
        position: i32,
        argument_count: i32,
        declared_parameter: &TypeConstraint,
        argument_type: &TypeConstraint,
        all_argument_types: &[TypeConstraint],
        is_constant: bool,
    ) -> bool {
        if position < 0 || argument_count <= position {
            return false;
        }
        let Some(host) = self.type_index(&method.declaring_type) else {
            return false;
        };
        let Some(chain) = self.chain(host) else {
            return false;
        };

        let expected = CSharpTypeRenderer::render_name(declared_parameter);
        let arg_name = CSharpTypeRenderer::render_name(argument_type);
        if expected.is_empty() {
            return false;
        }

        let arg_is_array = arg_name.ends_with("[]") || ManagedArrayType::is_array(argument_type);
        let expected_is_numeric = CSharpCoercion::is_numeric_name(expected.as_str());
        let arg_is_numeric = CSharpCoercion::is_numeric_name(arg_name.as_str());
        let arity = if method.is_constructed() {
            method.arguments().len() as i32
        } else {
            method.generic_arity
        };
        let class_arguments = self.class_arguments(host, &method.declaring_type);
        let method_arguments = Self::method_arguments(method);

        for level in &chain {
            if method.name.as_ref() == ".ctor" && *level != host {
                continue;
            }

            for candidate in self.methods(*level, &method.name) {
                // 仅检查对 argumentCount 可适用的同/变长/缺省重载。
                if candidate.parameter_count < argument_count {
                    if candidate.parameter_count <= 0
                        || self
                            .parameter(&candidate, candidate.parameter_count - 1)
                            .is_none_or(|node| node.kind != SZ_ARRAY)
                    {
                        continue;
                    }

                    // ECMA-334 §12.6.4.3：普通形式恒优于展开的 params 形式。非数组实参传给 object 形参绝不会抢绑 params object[]。
                    if expected == "object" && !arg_is_array {
                        continue;
                    }

                    if position >= candidate.parameter_count - 1 {
                        if expected == "object" && arg_is_array {
                            return true;
                        }

                        continue;
                    }
                } else if candidate.parameter_count > argument_count
                    && !self.omittable_from(&candidate, argument_count)
                {
                    continue;
                }

                if position >= candidate.parameter_count {
                    continue;
                }
                let Some(node) = self.parameter(&candidate, position) else {
                    continue;
                };

                let cand_class_args = if *level == host {
                    class_arguments.as_ref()
                } else {
                    None
                };
                let cand_method_args = if self.arity_of_method(&candidate) == arity {
                    method_arguments.as_ref()
                } else {
                    None
                };

                // ECMA-334 §12.6.4.2：其它实参位若与候选重载明显不兼容（如 string 传给 string.Format(IFormatProvider, string, object) 第 0 位），
                // 该重载根本不适用，不参与第 position 位竞争。
                if !all_argument_types.is_empty()
                    && !self.all_positions_compatible(
                        &candidate,
                        cand_class_args,
                        cand_method_args,
                        all_argument_types,
                        position,
                        argument_count
                            .min(candidate.parameter_count)
                            .min(all_argument_types.len() as i32),
                    )
                {
                    continue;
                }

                let rendered = self.render(&node, cand_class_args, cand_method_args);
                if rendered.as_deref() == Some(expected.as_str()) {
                    continue;
                }

                if expected == "object" {
                    if node.kind == SZ_ARRAY && position == candidate.parameter_count - 1 {
                        if arg_is_array {
                            return true;
                        }

                        continue;
                    }

                    let Some(rendered) = rendered.as_deref() else {
                        return true;
                    };

                    if rendered == arg_name {
                        return true;
                    }

                    if arg_is_numeric {
                        if CSharpCoercion::is_numeric_name(rendered)
                            && Self::numeric_widens(&arg_name, rendered)
                        {
                            return true;
                        }

                        if matches!(node.kind, VALUE_TYPE | CLASS | GENERIC_INSTANCE)
                            && !matches!(rendered, "string" | "bool" | "char")
                        {
                            return true;
                        }

                        continue;
                    }

                    if !matches!(rendered, "string" | "bool" | "char")
                        && !CSharpCoercion::is_numeric_name(rendered)
                        && !matches!(node.kind, SZ_ARRAY | ARRAY)
                    {
                        return true;
                    }

                    continue;
                }

                if expected_is_numeric {
                    let rendered_opt = rendered.as_deref();
                    if matches!(rendered_opt, Some("string" | "bool" | "object"))
                        || matches!(node.kind, SZ_ARRAY | ARRAY)
                    {
                        continue;
                    }

                    if let Some(rendered) = rendered_opt {
                        if CSharpCoercion::is_numeric_name(rendered) {
                            if is_constant
                                || rendered == arg_name
                                || (arg_is_numeric && Self::numeric_widens(&arg_name, rendered))
                            {
                                return true;
                            }

                            continue;
                        }
                    }

                    if rendered.is_none()
                        || matches!(
                            node.kind,
                            VALUE_TYPE | CLASS | GENERIC_INSTANCE | VAR | M_VAR
                        )
                    {
                        return true;
                    }

                    continue;
                }

                // 引用上行 / 值类型隐式转换位：存在另一个接受不同且可能兼容实参的可适用重载时才保留显式转型。
                if matches!(node.kind, SZ_ARRAY | ARRAY) {
                    if arg_is_array {
                        return true;
                    }

                    continue;
                }

                if matches!(rendered.as_deref(), Some("bool" | "char" | "string"))
                    && arg_name != rendered.as_deref().unwrap_or_default()
                {
                    continue;
                }

                if rendered.is_some_and(|rendered| {
                    CSharpCoercion::is_numeric_name(rendered.as_str()) && !arg_is_numeric
                }) {
                    continue;
                }

                return true;
            }
        }

        false
    }

    fn hidden_below(&self, receiver: &TypeKey, method: &MethodKey, parameter_count: i32) -> bool {
        let Some(low) = self.type_index(receiver) else {
            return false;
        };
        let Some(high) = self.type_index(&method.declaring_type) else {
            return false;
        };
        if low == high {
            return false;
        }
        let Some(chain) = self.chain(low) else {
            return false;
        };
        if !chain.contains(&high) {
            return false;
        }
        let declared = self
            .methods(high, &method.name)
            .into_iter()
            .find(|candidate| candidate.parameter_count == parameter_count);
        let Some(declared) = declared else {
            return false;
        };

        for level in chain.iter().take_while(|level| **level != high) {
            for candidate in self.methods(*level, &method.name) {
                if candidate.parameter_count == parameter_count
                    && (declared.slot == u16::MAX || candidate.slot != declared.slot)
                {
                    return true;
                }
            }
        }

        false
    }

    fn only_explicitly_implemented(
        &self,
        receiver: &TypeKey,
        method: &MethodKey,
        parameter_count: i32,
    ) -> bool {
        let Some(declaring) = self.type_index(&method.declaring_type) else {
            return false;
        };
        let Some(definition) = self.type_at(declaring) else {
            return false;
        };
        if (definition.flags & TYPE_INTERFACE) == 0 {
            return false;
        }
        let Some(held) = self.type_index(receiver) else {
            return false;
        };
        if held == declaring {
            return false;
        }
        let Some(holder) = self.type_at(held) else {
            return false;
        };
        if (holder.flags & TYPE_INTERFACE) != 0 {
            return false;
        }
        let Some(chain) = self.chain(held) else {
            return false;
        };

        const ACCESS_MASK: u16 = 0x0007;
        const PUBLIC_ACCESS: u16 = 0x0006;
        let interface_matches: Vec<MetadataMethodMember> = self
            .methods(declaring, &method.name)
            .into_iter()
            .filter(|candidate| candidate.parameter_count == parameter_count)
            .collect();
        let iface_method: Option<&MetadataMethodMember> = if interface_matches.len() == 1 {
            Some(&interface_matches[0])
        } else {
            None
        };
        let generic_interface = definition.generic_container_index >= 0;

        for level in &chain {
            for candidate in self.methods(*level, &method.name) {
                if candidate.parameter_count != parameter_count
                    || (candidate.flags & ACCESS_MASK) != PUBLIC_ACCESS
                {
                    continue;
                }

                // 隐式接口实现不仅必须为 public 且形参个数相同，非泛型接口下各形参类型也必须一致。
                let Some(iface_method) = iface_method else {
                    return false;
                };
                if generic_interface {
                    return false;
                }

                let mut all_match = true;
                let mut i = 0;
                while i < parameter_count {
                    let cand_param = self.parameter_node(&candidate, i);
                    let iface_param = self.parameter_node(iface_method, i);
                    let pair_ok = match (&cand_param, &iface_param) {
                        (Some(cand), Some(iface)) => {
                            cand.by_ref == iface.by_ref && Self::same_type(Some(cand), Some(iface))
                        }
                        _ => false,
                    };
                    if !pair_ok {
                        all_match = false;
                        break;
                    }
                    i += 1;
                }

                if all_match {
                    return false;
                }
            }
        }

        true
    }

    fn has_instance_member(&self, declaring_type: &TypeKey, name: &str) -> Option<bool> {
        if name.is_empty() {
            return None;
        }
        let start = self.type_index(declaring_type)?;
        let chain = self.chain(start)?;

        for type_index in &chain {
            let ty = self.type_at(*type_index)?;

            if !self.methods(*type_index, name).is_empty() {
                return Some(true);
            }

            let mut f = ty.fields.start;
            while f < ty.fields.start + ty.fields.count && f < self.model.fields.len() as i32 {
                if f >= 0 && self.model.fields[f as usize].name == name {
                    return Some(true);
                }
                f += 1;
            }

            let mut p = ty.properties.start;
            while p < ty.properties.start + ty.properties.count
                && p < self.model.properties.len() as i32
            {
                if p >= 0 && self.model.properties[p as usize].name == name {
                    return Some(true);
                }
                p += 1;
            }

            let mut e = ty.events.start;
            while e < ty.events.start + ty.events.count && e < self.model.events.len() as i32 {
                if e >= 0 && self.model.events[e as usize].name == name {
                    return Some(true);
                }
                e += 1;
            }
        }

        Some(matches!(
            name,
            "ToString" | "Equals" | "GetHashCode" | "GetType" | "MemberwiseClone"
        ))
    }
}

impl MethodSignatureIndex {
    /// int 字面量对形参类型 `expected` 的转换不比对这个候选形参的差（候选用不了，或 expected 更好）。说不清的算不行。
    fn declared_beats_int_literal(
        &self,
        expected: &str,
        node: &Il2CppTypeNode,
        rendered: Option<&str>,
        value: i64,
    ) -> bool {
        if node.by_ref {
            return true;
        }

        match node.kind {
            SZ_ARRAY | ARRAY => return true,
            // 引用类型：接口可能被 int 实现（如 IEquatable<int> / IComparable<int> / IConvertible），与 long 重载可能产生 CS0121 二义性；
            // 类本身可能声明了 implicit operator T(int)（如 Newtonsoft.Json.Linq.JToken），需与结构体一样检查用户定义隐式转换。
            CLASS => {
                if let Some(class_idx) = node.type_definition_index {
                    if let Some(class_def) = self.type_at(class_idx) {
                        if (class_def.flags & TYPE_INTERFACE) != 0 {
                            return false;
                        }

                        return rendered.is_some_and(|rendered| {
                            self.struct_loses_to_numeric(class_idx, rendered, expected)
                        });
                    }
                }

                return true;
            }
            GENERIC_INSTANCE => {
                if let Some(definition) = node.type_definition_index {
                    if let Some(generic) = self.type_at(definition) {
                        if generic.is_value_type() || (generic.flags & TYPE_INTERFACE) != 0 {
                            return false;
                        }

                        return rendered.is_some_and(|rendered| {
                            self.struct_loses_to_numeric(definition, rendered, expected)
                        });
                    }
                }

                return false;
            }
            // 枚举：只有字面量 0 才转得过去。结构体看它自己声明的 op_Implicit（见 StructLosesToNumeric）。
            VALUE_TYPE => {
                let Some(structure) = node.type_definition_index else {
                    return false;
                };
                let Some(declared) = self.type_at(structure) else {
                    return false;
                };
                return if declared.is_enum() {
                    value != 0
                } else {
                    rendered.is_some_and(|rendered| {
                        self.struct_loses_to_numeric(structure, rendered, expected)
                    })
                };
            }
            VAR | M_VAR => return false,
            _ => {}
        }

        // 数值：int 字面量都转得过去，谁能隐式转到对方谁更好；有符号比无符号好。
        match (expected, rendered) {
            ("uint", Some("long" | "ulong" | "float" | "double" | "decimal")) => true,
            ("long", Some("ulong" | "float" | "double" | "decimal")) => true,
            ("ulong", Some("float" | "double" | "decimal")) => true,
            (_, Some("string" | "object" | "bool" | "char")) => true,
            _ => false,
        }
    }

    /// 结构体候选 S 对 int 字面量不比 `expected` 好：S 没有 int 能隐式转过去的 op_Implicit（这一位绑不上 S）；
    /// 或者 expected 能经 S 的 op_Implicit 隐式转到 S、S 却没有隐式转回 expected 的——按 C# 的「更好的转换目标」，expected 胜出
    /// （BigInteger 的 `x < 0` 绑 op_LessThan(BigInteger, long)，不用写 `0L`）。泛型结构体、读不出转换签名的说不清，算不行。
    fn struct_loses_to_numeric(&self, structure: i32, self_name: &str, expected: &str) -> bool {
        let mut conversions: Vec<(String, String)> = Vec::new();
        for candidate in self.methods(structure, "op_Implicit") {
            let rendered = (|| {
                if candidate.parameter_count != 1 {
                    return None;
                }
                let input = self.parameter(&candidate, 0)?;
                let output = (self.decode)(candidate.return_type_index)?;
                let input_name = self.render(&input, None, None)?;
                let output_name = self.render(&output, None, None)?;
                Some((input_name, output_name))
            })();
            let Some(pair) = rendered else {
                return false;
            };
            conversions.push(pair);
        }

        if !conversions
            .iter()
            .any(|item| item.1 == self_name && Self::numeric_widens("int", &item.0))
        {
            return true;
        }

        conversions
            .iter()
            .any(|item| item.1 == self_name && Self::numeric_widens(expected, &item.0))
            && !conversions
                .iter()
                .any(|item| item.0 == self_name && Self::numeric_widens(&item.1, expected))
    }

    /// 数值类型之间的恒等或隐式转换（ECMA-334 §10.2.3）。
    fn numeric_widens(from: &str, to: &str) -> bool {
        if from == to {
            return true;
        }
        match (from, to) {
            ("sbyte", "short" | "int" | "long" | "float" | "double" | "decimal") => true,
            (
                "byte",
                "short" | "ushort" | "int" | "uint" | "long" | "ulong" | "float" | "double"
                | "decimal",
            ) => true,
            ("short", "int" | "long" | "float" | "double" | "decimal") => true,
            ("ushort", "int" | "uint" | "long" | "ulong" | "float" | "double" | "decimal") => true,
            ("int", "long" | "float" | "double" | "decimal") => true,
            ("uint", "long" | "ulong" | "float" | "double" | "decimal") => true,
            ("long" | "ulong", "float" | "double" | "decimal") => true,
            (
                "char",
                "ushort" | "int" | "uint" | "long" | "ulong" | "float" | "double" | "decimal",
            ) => true,
            ("float", "double") => true,
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn all_positions_compatible(
        &self,
        candidate: &MetadataMethodMember,
        class_arguments: Option<&Arc<[String]>>,
        method_arguments: Option<&Arc<[String]>>,
        argument_types: &[TypeConstraint],
        skip_position: i32,
        limit: i32,
    ) -> bool {
        let mut i = 0;
        while i < limit {
            if i == skip_position {
                i += 1;
                continue;
            }

            let arg_type = &argument_types[i as usize];
            if matches!(
                arg_type,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            ) {
                i += 1;
                continue;
            }

            let Some(node) = self.parameter(candidate, i) else {
                i += 1;
                continue;
            };

            if matches!(node.kind, VAR | M_VAR | OBJECT_KIND) {
                i += 1;
                continue;
            }

            let rendered = self.render(&node, class_arguments, method_arguments);
            match rendered.as_deref() {
                None | Some("") | Some("object") => {
                    i += 1;
                    continue;
                }
                _ => {}
            }
            let rendered = rendered.expect("checked above");

            let arg_name = CSharpTypeRenderer::render_name(arg_type);
            if arg_name.is_empty() || arg_name == rendered || arg_name == "object" {
                i += 1;
                continue;
            }

            // 两个不同数值类型：仅当存在隐式数值加宽时兼容。
            let cand_is_numeric = CSharpCoercion::is_numeric_name(&rendered);
            let arg_is_numeric = CSharpCoercion::is_numeric_name(&arg_name);
            if cand_is_numeric && arg_is_numeric {
                if !Self::numeric_widens(&arg_name, &rendered) {
                    return false;
                }

                i += 1;
                continue;
            }

            // string 只能隐式转给 string / object / 少数内置接口（不含 IFormatProvider 等）。
            if arg_name == "string" {
                if cand_is_numeric
                    || matches!(
                        rendered.as_str(),
                        "bool" | "char" | "System.IFormatProvider"
                    )
                    || matches!(node.kind, VALUE_TYPE | SZ_ARRAY | ARRAY)
                {
                    return false;
                }

                i += 1;
                continue;
            }

            // 数值不能隐式转给 string / bool / 数组 / 枚举。
            if arg_is_numeric {
                if matches!(rendered.as_str(), "string" | "bool")
                    || matches!(node.kind, SZ_ARRAY | ARRAY)
                    || (node.kind == VALUE_TYPE
                        && node.type_definition_index.is_some_and(|enum_def| {
                            self.type_at(enum_def).is_some_and(|ty| ty.is_enum())
                        }))
                {
                    return false;
                }

                i += 1;
                continue;
            }

            // 两个不同值类型（含枚举与结构体）：既不是同型也无用户定义隐式转换时不兼容；
            // 值类型/枚举也不能隐式转给无关具体类（如 BombType → ArtifactItem），只可能装箱给 object/ValueType/Enum/接口。
            if matches!(
                arg_type,
                TypeConstraint::Enum { .. } | TypeConstraint::ManagedValue { .. }
            ) {
                if cand_is_numeric || matches!(rendered.as_str(), "string" | "bool" | "char") {
                    return false;
                }

                if node.kind == CLASS {
                    if let Some(cand_cls_idx) = node.type_definition_index {
                        if let Some(cand_cls_def) = self.type_at(cand_cls_idx) {
                            if (cand_cls_def.flags & TYPE_INTERFACE) == 0
                                && !matches!(
                                    rendered.as_str(),
                                    "object" | "System.Object" | "System.ValueType" | "System.Enum"
                                )
                            {
                                return false;
                            }
                        }
                    }
                }

                if node.kind == VALUE_TYPE {
                    if let Some(cand_val_idx) = node.type_definition_index {
                        if let Some(cand_val_def) = self.type_at(cand_val_idx) {
                            if cand_val_def.is_enum()
                                || matches!(arg_type, TypeConstraint::Enum { .. })
                            {
                                return false;
                            }

                            // 两个不同结构体且无用户定义隐式转换时不兼容（如 BombType vs ArtifactItem）。
                            let cand_key = TypeKey::new(
                                "",
                                cand_val_def.namespace.clone(),
                                cand_val_def.name.clone(),
                            );
                            if !self.has_implicit_conversion(
                                arg_type,
                                &TypeConstraint::ManagedValue {
                                    ty: cand_key,
                                    evidence: arg_type.evidence().clone(),
                                },
                            ) {
                                return false;
                            }
                        }
                    }
                }
            }

            i += 1;
        }

        true
    }
}

impl IDelegateTypeLookup for MethodSignatureIndex {
    /// 委托：类型自己或某一级基类是 System.MulticastDelegate（ECMA-335 II.14.6）；类型或基类链解不出来为 null。
    fn is_delegate(&self, key: &TypeKey) -> Option<bool> {
        let index = self.type_index(key)?;
        let chain = self.chain(index)?;
        Some(chain.iter().any(|link| {
            self.type_at(*link)
                .is_some_and(|ty| ty.namespace == "System" && ty.name == "MulticastDelegate")
        }))
    }

    /// 委托的 `Invoke` 方法的形参个数。
    fn invoke_parameter_count(&self, key: &TypeKey) -> Option<i32> {
        if self.is_delegate(key) != Some(true) {
            return None;
        }
        let index = self.type_index(key)?;
        let ty = self.type_at(index)?;

        let mut method = ty.methods.start;
        while method < ty.methods.start + ty.methods.count {
            if method >= 0 && (method as usize) < self.model.methods.len() {
                let invoke = &self.model.methods[method as usize];
                if invoke.name == "Invoke" {
                    return Some(invoke.parameter_count);
                }
            }
            method += 1;
        }

        None
    }
}

// Evidence is carried by the `TypeConstraint` values this index consumes
// (the `ManagedValue` reconstruction in `all_positions_compatible` clones
// the argument's own evidence, exactly as C# `argType.Evidence`); the index
// itself never mints evidence.
