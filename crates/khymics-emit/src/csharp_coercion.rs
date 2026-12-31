//! Port of `Khymics.Decompiler/Emit/CSharpCoercion.cs` (1680 lines).
//!
//! Roslyn mapping (project convention, file-wide):
//! - Every `*Syntax` becomes a `khymics_cst::TokenStream` with the same token
//!   texts; node-kind checks (`is ParenthesizedExpressionSyntax`,
//!   `LiteralExpressionSyntax { Token.Value: … }`, …) become token predicates.
//!   Syntax annotations are dropped: the C# `EnumValueAnnotation` arm of
//!   `Apply` reads an annotation no Rust stream carries, so it is kept as a
//!   `NOTE(port)` / `#[allow(dead_code)]` mirror below (see `try_enum_value_read`).
//!   Trivia is likewise carried verbatim on the tokens (the one C# `.WithTriviaFrom`
//!   in the object-creation arm has no token-stream carrier and is dropped — the
//!   sidecar re-parses anyway).
//! - The C# `AsyncLocal<CSharpCoercionHooks?>` scope
//!   (`EnterScope`/`ScopeRestore`, the 11 static hook properties) becomes a
//!   thread-local slot holding [`CSharpCoercionHooks`]; emission is synchronous
//!   per thread in the Rust pipeline, so the observable behaviour matches.
//!   `enter_scope` returns a [`CoercionScopeRestore`] RAII guard (drop restores
//!   the previous hooks). The C# `Current` fallback (`?? Empty`) is the empty
//!   hooks record.
//! - `CSharpCoercionHooks` mirrors the C# record 1:1. It is the *session-hook
//!   design* for must-fix item 3: the session factory (native-decompiler
//!   pipeline, C# `NativeDecompilerSession.BuildCoercionHooks`) installs
//!   `type_hierarchy` / `is_value_type` / … from the adapter surface
//!   (`_adapters.IsAssignableTo`, `_adapters.IsValueType`, …). Nothing in the
//!   emit crate constructs the real hooks today — every arm whose C# text is
//!   `Hook?.Invoke(…) == true/false` therefore yields the C#-with-no-hook
//!   answer (`None`/unset). When the lead wires the session, the two local
//!   re-implementations in `csharp_type_renderer.rs`
//!   (`is_unbound_type_parameter`) and `csharp_expression_emitter.rs`
//!   (`sole_field_of`, `type_hierarchy`) should delegate here.
//!
//! The stub's public signatures are preserved exactly (`push_is_enum_type` /
//! `pop_is_enum_type` / `is_enum_type_global` / `is_value_type` /
//! `is_unbound_type_parameter` / `is_numeric_name` / `is_implicit_numeric` /
//! `boxes_type_parameter_zero` / `boxes_value_type_zero` / `apply`); the
//! `IsEnumType` push/pop pair is the C# `CSharpCoercion.IsEnumType` static
//! swap from `CSharpEmitter.EmitBody`/`Emit` (a thread-local stack).
//!
//! Chinese comments/strings are faithful to the C# as in the sibling ports.

use std::cell::RefCell;
use std::sync::Arc;

use khymics_core::ir::{ManagedArrayType, Signedness, TypeConstraint};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};
use khymics_cst::TokenStream;
use khymics_passes::semantics::fully_shared_generic_abi::{ANY_TYPE_NAME, STRUCT_TYPE_NAME};
use khymics_passes::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;
use khymics_passes::structuring::structuring_options::IEnumMemberNamer;

use super::csharp_expression_primitives::CSharpExpressionPrimitives;
use super::csharp_statement_emitter::{
    extend_stream, is_parenthesized, matching_close, slice_stream, top_level_index, ts,
};
use super::csharp_type_renderer::{CSharpTypeRenderer, token_stream_from_text};

// ---------------------------------------------------------------------------
// C# `internal sealed record CSharpCoercionHooks(...)` (lines 14–28).
// ---------------------------------------------------------------------------

/// C# `CSharpCoercionHooks`: the eleven emit-session hook delegates, installed
/// by the session factory (`NativeDecompilerSession.BuildCoercionHooks`).
/// Every field defaults to unset (= C# `null`), which encodes "说不清".
#[derive(Default)]
pub struct CSharpCoercionHooks {
    /// 类型继承关系的查询（`(from, to) => from 能否赋给 to`；说不清返回 null），由发射会话按 metadata 装上。
    pub type_hierarchy: Option<Arc<dyn Fn(&TypeKey, &TypeKey) -> Option<bool> + Send + Sync>>,
    /// `CommonSupertype`：`IReadOnlyList<TypeKey>` → 最小公共超类型（找不到为 null）。
    pub common_supertype: Option<Arc<dyn Fn(&[TypeKey]) -> Option<TypeKey> + Send + Sync>>,
    /// `IsEnumType`：按 metadata 认这个键是不是枚举（`bool`，无 null 臂）。
    pub is_enum_type: Option<Arc<dyn Fn(&TypeKey) -> bool + Send + Sync>>,
    /// `IsValueType`：metadata 里是不是值类型；查不到返回 null（`bool?`）。
    pub is_value_type: Option<Arc<dyn Fn(&TypeKey) -> Option<bool> + Send + Sync>>,
    /// `FieldType`：按字段键取声明类型。
    pub field_type: Option<Arc<dyn Fn(&FieldKey) -> Option<TypeConstraint> + Send + Sync>>,
    /// `SoleField`：值类型唯一实例字段（名字、类型）。
    pub sole_field: Option<Arc<dyn Fn(&TypeKey) -> Option<(String, TypeConstraint)> + Send + Sync>>,
    /// `IsSoleFieldPublic`：唯一字段是不是 public。
    pub is_sole_field_public: Option<Arc<dyn Fn(&TypeKey, &str) -> bool + Send + Sync>>,
    /// `IsSoleFieldWritable`：唯一字段是不是 public 且非 init-only。
    pub is_sole_field_writable: Option<Arc<dyn Fn(&TypeKey, &str) -> bool + Send + Sync>>,
    /// `HasUserNumericConversion`：值类型是否声明了用户数值转换运算符。
    pub has_user_numeric_conversion: Option<Arc<dyn Fn(&TypeKey) -> bool + Send + Sync>>,
    /// `MatchingUnionField`：显式布局联合体上与源同基元类型的唯一公开字段。
    pub matching_union_field: Option<
        Arc<dyn Fn(&TypeKey, &TypeConstraint) -> Option<(String, TypeConstraint)> + Send + Sync>,
    >,
    /// `ReturnType`：按方法键取 metadata 声明的返回类型。
    pub return_type: Option<Arc<dyn Fn(&MethodKey) -> Option<TypeConstraint> + Send + Sync>>,
}

impl CSharpCoercionHooks {
    /// C# `CSharpCoercionHooks.Empty`.
    pub fn empty() -> Self {
        Self::default()
    }
}

// ---------------------------------------------------------------------------
// C# `AsyncLocal` scope (lines 32–116, `s_hooks` / `EnterScope` / properties).
// ---------------------------------------------------------------------------

thread_local! {
    /// C# `AsyncLocal<CSharpCoercionHooks?> s_hooks`.
    static CURRENT_HOOKS: RefCell<Option<CSharpCoercionHooks>> = RefCell::new(None);
    /// C# `CSharpCoercion.IsEnumType` static swap (`CSharpEmitter.EmitBody`/
    /// `Emit` save/restore it). The stub's push/pop pair is a stack of the
    /// enum predicates installed by those two entry points; the top answers
    /// `is_enum_type_global`, and popping the last one restores "unset".
    static ENUM_TYPE_STACK: RefCell<Vec<Arc<dyn IEnumMemberNamer>>> = RefCell::new(Vec::new());
}

fn current_hooks() -> CSharpCoercionHooks {
    CURRENT_HOOKS.with(|cell| match &*cell.borrow() {
        Some(hooks) => CSharpCoercionHooks::empty_from(hooks),
        None => CSharpCoercionHooks::empty(),
    })
}

/// Rebuild C# `Current with { X = value }` for the one-field-at-a-time setters
/// below: clone every delegate `Arc` out of the installed hooks.
impl CSharpCoercionHooks {
    // Rebuilds the hooks for `current with { X = value }` (the C# static setters).
    fn empty_from(hooks: &CSharpCoercionHooks) -> Self {
        Self {
            type_hierarchy: hooks.type_hierarchy.clone(),
            common_supertype: hooks.common_supertype.clone(),
            is_enum_type: hooks.is_enum_type.clone(),
            is_value_type: hooks.is_value_type.clone(),
            field_type: hooks.field_type.clone(),
            sole_field: hooks.sole_field.clone(),
            is_sole_field_public: hooks.is_sole_field_public.clone(),
            is_sole_field_writable: hooks.is_sole_field_writable.clone(),
            has_user_numeric_conversion: hooks.has_user_numeric_conversion.clone(),
            matching_union_field: hooks.matching_union_field.clone(),
            return_type: hooks.return_type.clone(),
        }
    }
}

fn with_hooks<F: FnOnce(&mut CSharpCoercionHooks)>(update: F) {
    CURRENT_HOOKS.with(|cell| {
        let mut hooks = current_hooks();
        update(&mut hooks);
        *cell.borrow_mut() = Some(hooks);
    });
}

/// C# `ScopeRestore : IDisposable`: disposing restores the previous hooks.
pub struct CoercionScopeRestore {
    previous: Option<CSharpCoercionHooks>,
    restored: bool,
}

impl CoercionScopeRestore {
    pub fn restore(&mut self) {
        if !self.restored {
            self.restored = true;
            CURRENT_HOOKS.with(|cell| *cell.borrow_mut() = self.previous.take());
        }
    }
}

impl Drop for CoercionScopeRestore {
    fn drop(&mut self) {
        self.restore();
    }
}

pub struct CSharpCoercion;

impl CSharpCoercion {
    /// 类型继承关系的查询，由发射会话按 metadata 装上（C# static delegate 镜像）。
    pub fn type_hierarchy() -> Option<Arc<dyn Fn(&TypeKey, &TypeKey) -> Option<bool> + Send + Sync>>
    {
        current_hooks().type_hierarchy
    }

    pub fn set_type_hierarchy(
        value: Option<Arc<dyn Fn(&TypeKey, &TypeKey) -> Option<bool> + Send + Sync>>,
    ) {
        with_hooks(|hooks| hooks.type_hierarchy = value);
    }

    pub fn common_supertype() -> Option<Arc<dyn Fn(&[TypeKey]) -> Option<TypeKey> + Send + Sync>> {
        current_hooks().common_supertype
    }

    pub fn set_common_supertype(
        value: Option<Arc<dyn Fn(&[TypeKey]) -> Option<TypeKey> + Send + Sync>>,
    ) {
        with_hooks(|hooks| hooks.common_supertype = value);
    }

    /// C# `Func<TypeKey, bool>? IsEnumType`: the enum predicate. Consulted as
    /// `is_enum_type?.Invoke(key) == true` (unset ⇒ false).
    pub fn is_enum_type(key: &TypeKey) -> bool {
        current_hooks()
            .is_enum_type
            .as_ref()
            .is_some_and(|hook| hook(key))
    }

    pub fn set_is_enum_type(value: Option<Arc<dyn Fn(&TypeKey) -> bool + Send + Sync>>) {
        with_hooks(|hooks| hooks.is_enum_type = value);
    }

    /// C# `Func<TypeKey, bool?>? IsValueType`: metadata 里是不是值类型，
    /// 说不清返回 null；钩子未装时整条为 null。Stub signature preserved.
    pub fn is_value_type(key: &TypeKey) -> Option<bool> {
        current_hooks()
            .is_value_type
            .as_ref()
            .and_then(|hook| hook(key))
    }

    /// `CSharpCoercion.IsValueType is not { }`：钩子是否已装（供
    /// `HasUnityMathf` / 泄漏形参检查区分「钩子缺席」与「钩子返回 null」）。
    pub fn is_value_type_hook_present() -> bool {
        current_hooks().is_value_type.is_some()
    }

    pub fn set_is_value_type(value: Option<Arc<dyn Fn(&TypeKey) -> Option<bool> + Send + Sync>>) {
        with_hooks(|hooks| hooks.is_value_type = value);
    }

    pub fn field_type() -> Option<Arc<dyn Fn(&FieldKey) -> Option<TypeConstraint> + Send + Sync>> {
        current_hooks().field_type
    }

    pub fn set_field_type(
        value: Option<Arc<dyn Fn(&FieldKey) -> Option<TypeConstraint> + Send + Sync>>,
    ) {
        with_hooks(|hooks| hooks.field_type = value);
    }

    pub fn sole_field_key(key: &TypeKey) -> Option<(String, TypeConstraint)> {
        current_hooks()
            .sole_field
            .as_ref()
            .and_then(|hook| hook(key))
    }

    pub fn set_sole_field(
        value: Option<Arc<dyn Fn(&TypeKey) -> Option<(String, TypeConstraint)> + Send + Sync>>,
    ) {
        with_hooks(|hooks| hooks.sole_field = value);
    }

    pub fn is_sole_field_public(owner: &TypeKey, field_name: &str) -> Option<bool> {
        current_hooks()
            .is_sole_field_public
            .as_ref()
            .map(|hook| hook(owner, field_name))
    }

    pub fn set_is_sole_field_public(
        value: Option<Arc<dyn Fn(&TypeKey, &str) -> bool + Send + Sync>>,
    ) {
        with_hooks(|hooks| hooks.is_sole_field_public = value);
    }

    pub fn is_sole_field_writable(owner: &TypeKey, field_name: &str) -> Option<bool> {
        current_hooks()
            .is_sole_field_writable
            .as_ref()
            .map(|hook| hook(owner, field_name))
    }

    pub fn set_is_sole_field_writable(
        value: Option<Arc<dyn Fn(&TypeKey, &str) -> bool + Send + Sync>>,
    ) {
        with_hooks(|hooks| hooks.is_sole_field_writable = value);
    }

    pub fn has_user_numeric_conversion(key: &TypeKey) -> Option<bool> {
        current_hooks()
            .has_user_numeric_conversion
            .as_ref()
            .map(|hook| hook(key))
    }

    pub fn set_has_user_numeric_conversion(
        value: Option<Arc<dyn Fn(&TypeKey) -> bool + Send + Sync>>,
    ) {
        with_hooks(|hooks| hooks.has_user_numeric_conversion = value);
    }

    pub fn matching_union_field(
        owner: &TypeKey,
        source: &TypeConstraint,
    ) -> Option<(String, TypeConstraint)> {
        current_hooks()
            .matching_union_field
            .as_ref()
            .and_then(|hook| hook(owner, source))
    }

    pub fn set_matching_union_field(
        value: Option<
            Arc<
                dyn Fn(&TypeKey, &TypeConstraint) -> Option<(String, TypeConstraint)> + Send + Sync,
            >,
        >,
    ) {
        with_hooks(|hooks| hooks.matching_union_field = value);
    }

    pub fn return_type() -> Option<Arc<dyn Fn(&MethodKey) -> Option<TypeConstraint> + Send + Sync>>
    {
        current_hooks().return_type
    }

    pub fn set_return_type(
        value: Option<Arc<dyn Fn(&MethodKey) -> Option<TypeConstraint> + Send + Sync>>,
    ) {
        with_hooks(|hooks| hooks.return_type = value);
    }

    /// C# `internal static IDisposable EnterScope(CSharpCoercionHooks hooks)`;
    /// dropping the returned guard restores the previous hooks.
    pub fn enter_scope(hooks: CSharpCoercionHooks) -> CoercionScopeRestore {
        let previous = CURRENT_HOOKS.with(|cell| cell.borrow_mut().replace(hooks));
        CoercionScopeRestore {
            previous,
            restored: false,
        }
    }

    /// C# `EmitBody`/`Emit`'s `CSharpCoercion.IsEnumType = enumMembers.IsEnum`
    /// swap, as the stack the E1 stub assumed (stub signature preserved).
    pub fn push_is_enum_type(enums: Option<Arc<dyn IEnumMemberNamer>>) {
        if let Some(enums) = enums {
            ENUM_TYPE_STACK.with(|cell| cell.borrow_mut().push(enums));
        }
    }

    pub fn pop_is_enum_type() {
        ENUM_TYPE_STACK.with(|cell| {
            cell.borrow_mut().pop();
        });
    }

    /// C# `CSharpCoercion.IsEnumType?.Invoke(key) == true` over the push/pop
    /// stack (unset ⇒ false). Stub signature preserved.
    pub fn is_enum_type_global(key: &TypeKey) -> bool {
        ENUM_TYPE_STACK.with(|cell| cell.borrow().last().is_some_and(|enums| enums.is_enum(key)))
    }
}

// ---------------------------------------------------------------------------
// C# `Apply` and its helpers.
// ---------------------------------------------------------------------------

// C# `s_traceObjectCasts` (line 954): evaluated once at static init.
#[allow(dead_code)]
fn trace_object_casts() -> bool {
    khymics_passes::cached_env!("IL2CPP_TRACE_OBJECTCAST") == Some("1")
}

impl CSharpCoercion {
    /// 把一个已发射的表达式接到目标类型上（C# `Apply`, lines 118–829）。
    pub fn apply(expr: TokenStream, from: &TypeConstraint, to: &TypeConstraint) -> TokenStream {
        // `source`/`target` are the C# `TypeConstraint` parameters.
        let source = from;
        let target = to;
        let to_name = CSharpTypeRenderer::render_name(target);
        let from_name = CSharpTypeRenderer::render_name(source);

        // C# 按引用返回属性/方法及 AAPCS64 >16B 间接传值形参在 IR 中带 ManagedByRef(T)，
        // 在右值位置上它本身即是 T，无需包成 FromPointer<T>((long)expr)。
        if let TypeConstraint::ManagedByRef {
            ty: Some(referent), ..
        } = source
        {
            let same = match target {
                TypeConstraint::ManagedValue {
                    ty: target_value, ..
                } => TypeKey::same_definition(referent, target_value),
                TypeConstraint::ManagedReference {
                    ty: Some(target_ref),
                    ..
                } => TypeKey::same_definition(referent, target_ref),
                _ => false,
            };
            if same {
                return expr;
            }
        }

        if (CSharpTypeRenderer::is_pointer(target) || CSharpTypeRenderer::is_pointer(source))
            && to_name != from_name
        {
            return Self::pointer(expr, source, target, &to_name, &from_name);
        }

        // 被调方不读的实参（LLVM 删了死参，调用前寄存器里什么也没放）留成占位：接到数值 / bool 形参上就是那个类型的零，
        // `(int)default(object)` 运行时反而会抛（Yodo1U3dBannerAdSize 的 `new …(0, 0, Type.Banner)`）。
        if is_default_expression(&expr) && to_name != from_name {
            match to_name.as_str() {
                "int" | "uint" | "long" | "ulong" | "short" | "ushort" | "byte" | "sbyte" => {
                    return ts(&["0"]);
                }
                "float" => return ts(&["0f"]),
                "double" => return ts(&["0.0"]),
                "bool" => return ts(&["false"]),
                "char" => return char_null_literal(),
                _ => {}
            }
        }

        // 清零接到别的值类型上还是清零：共享代码按占位定型的 default(Int32Enum?) 接到 NavMeshPathStatus? 形参上，转一层既多余也编不过。
        if is_default_expression(&expr)
            && to_name != from_name
            && matches!(target, TypeConstraint::ManagedValue { ty, .. }
                if (ty.name.len() > 0 && ty.namespace.as_ref() != "System") || ty.name.as_ref() == "Nullable`1")
        {
            return default_of(target);
        }

        // 丢失值的占位按 object 定型：接到引用上就是 null（`UpdateView(null)`，不写 `(BaseEvent)(default(object))`）。类型形参上可能是值类型，照旧。
        if is_default_expression(&expr)
            && from_name == "object"
            && matches!(target, TypeConstraint::ManagedReference { ty: Some(reference), .. }
                if !Self::is_unbound_type_parameter(reference))
            && Self::is_value_type(match target {
                TypeConstraint::ManagedReference { ty: Some(key), .. } => key,
                _ => unreachable!(),
            }) != Some(true)
        {
            return ts(&["null"]);
        }

        // null / 0 接到类型形参上：T 可能是值类型，C# 只认 default(T)（CS0403），类形参上也写得通。
        let param_target = matches!(target,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !key.name.is_empty() && Self::is_unbound_type_parameter(key))
            || matches!(target,
                TypeConstraint::ManagedValue { ty: key, .. }
                    if !key.name.is_empty() && Self::is_unbound_type_parameter(key));
        if param_target && (is_null_literal(&expr) || is_zero_literal(&expr)) {
            return default_of(target);
        }

        // null 接到引用上还是 null，转不转都一样。
        if matches!(target, TypeConstraint::ManagedReference { .. }) && is_null_literal(&expr) {
            return expr;
        }

        // 引用返回位上的整数 0 是空指针，不是装箱后的 0（但浮点 0f / 0.0、bool false 以及显式装箱 `(object)0` 绝不是空指针！）。
        if matches!(target, TypeConstraint::ManagedReference { .. })
            && Self::is_numeric_name(&from_name)
            && !matches!(from_name.as_str(), "float" | "double" | "decimal")
            && !matches!(source, TypeConstraint::Float { .. })
            && !matches!(source, TypeConstraint::Integer { width: 1, .. })
            && !is_object_cast(&expr)
            && is_zero_literal(&expr)
        {
            return ts(&["null"]);
        }

        // 共享代码里按 object 定型的值接到类型形参上：源码里它就是 T（`RaiseHeadChangedEvent(value2, item.Value)`），这里要转一下。
        let object_to_param = from_name == "object"
            && (matches!(target, TypeConstraint::ManagedValue { ty: key, .. }
                if !key.name.is_empty() && Self::is_unbound_type_parameter(key))
                || matches!(target, TypeConstraint::ManagedReference { ty: Some(key), .. }
                    if !key.name.is_empty() && Self::is_unbound_type_parameter(key)));
        if object_to_param {
            let operand = if is_identifier_or_member_access(&expr) {
                expr
            } else {
                paren(expr)
            };
            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), operand);
        }

        // 整数 / 浮点接到类型形参上：方法体按实例（KeyedPriorityQueue<uint, object, ulong>）分析，类型外壳上那是 K / P，源码里值本来就是这个类型。
        let is_param_target = matches!(target, TypeConstraint::ManagedValue { ty: key, .. }
            if key.assembly.is_empty() && key.namespace.is_empty())
            || matches!(target, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.assembly.is_empty() && key.namespace.is_empty() && !key.name.is_empty());
        if (matches!(
            source,
            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
        ) || Self::is_numeric_name(&from_name))
            && is_param_target
        {
            return expr;
        }

        // 值本来就是类型形参（`(T)Enum.Parse(typeof(T), s)`）：方法体按枚举共享的实例分析，返回位上写着占位，类型外壳上那是 T，再转一层是错的。
        let source_is_param = matches!(source, TypeConstraint::ManagedValue { ty: key, .. }
            if key.assembly.is_empty() && key.namespace.is_empty())
            || matches!(source, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.assembly.is_empty() && key.namespace.is_empty() && !key.name.is_empty());
        let target_is_shared_enum_placeholder = matches!(target, TypeConstraint::ManagedValue { ty: key, .. }
            if key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(),
                    "SByteEnum" | "Int16Enum" | "Int32Enum" | "Int64Enum"
                    | "ByteEnum" | "UInt16Enum" | "UInt32Enum" | "UInt64Enum"));
        if source_is_param && target_is_shared_enum_placeholder {
            return expr;
        }

        // 类型形参转不到基元（CS0030）：枚举按底层整数共享的实例把这个值定成了整数，它本来就是 T（`return (T)Enum.Parse(typeof(T), s);`）。
        if Self::is_numeric_name(&to_name) && source_is_param {
            return expr;
        }

        // 共享代码按占位实参写的构造（`new KeyValuePair<object, object>(k, v)`）接到闭合实例上：构造的就是这个实例，泛型实例之间没有转换。
        if is_object_creation(&expr)
            && matches!(target, TypeConstraint::ManagedValue { .. })
            && to_name != from_name
        {
            if let Some(open) = to_name.find('<') {
                if open > 0 && from_name.starts_with(&to_name[..open + 1]) {
                    // C# `.WithType(RenderStorage(target).WithTriviaFrom(creation.Type))` — trivia has
                    // no token-stream carrier (sidecar re-parses), so only the type tokens are
                    // replaced: `new <type>` + the original argument list.
                    let arguments = object_creation_arguments(&expr);
                    let mut out = ts(&["new"]);
                    extend_stream(&mut out, CSharpTypeRenderer::render_storage(target));
                    extend_stream(&mut out, arguments);
                    return out;
                }
            }
        }

        // 共享实例的 new Nullable<Int32Enum>(x) 写出来只是 x（整数）；接到 E? 上这层整数到枚举要写出来（`return (OGActionType?)2;`）。
        if matches!(
            from_name.as_str(),
            "SByteEnum?"
                | "Int16Enum?"
                | "Int32Enum?"
                | "Int64Enum?"
                | "ByteEnum?"
                | "UInt16Enum?"
                | "UInt32Enum?"
                | "UInt64Enum?"
        ) && to_name.ends_with('?')
            && to_name != from_name
        {
            let operand = if is_literal(&expr) || is_identifier_name(&expr) {
                expr
            } else {
                paren(expr)
            };
            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), operand);
        }

        if to_name == from_name
            || matches!(to_name.as_str(), "object" | "void")
            // 全共享占位就是类型形参（单方法分析按共享实例写签名）：T[] 的元素接上去不用转。
            || to_name.ends_with(ANY_TYPE_NAME)
            || to_name.ends_with(STRUCT_TYPE_NAME)
            || !Self::are_distinct_known_types(source, target)
                && (Self::same_nested_reference(source, target)
                    || Self::same_nested_rendered_name_for(source, target, &from_name, &to_name))
            || Self::same_generic_definition(source, target)
        {
            return expr;
        }

        // 读枚举底层值的 (int)e 又要转回同一个枚举：源码就是 e。
        // NOTE(port): `expr.GetAnnotations(EnumValueAnnotation)` + `CastExpressionSyntax` —
        // token streams carry no Roslyn annotations, so this arm is unreachable
        // in Rust (the emission side, `TryEmitEnumValue`, likewise drops its
        // annotation). Kept as the faithful mirror `try_enum_value_read`.
        if let Some(enum_value) = Self::try_enum_value_read(&expr, &to_name) {
            return enum_value;
        }

        // 目标是没有实参的泛型定义（签名里的 T? / List<T> 没解出 T）：写出来的 Nullable<object> 只是占位，不知道是哪个实例。
        // 只有来源毫无泛型信息（object 下行，DictionaryExtension 的 (Dictionary<object, object>)item.Value）时转过去才和同样按占位
        // 写出来的声明对得上；值接到 T? 上（Voodoo 的 AddIfNotNull<double>(d, "cpm", (Nullable<object>)Cpm)，CS0030）、来源是类型形参
        // 或别的实例（VoodooSauce 的 return GetItems<T>() 曾写成 (List<object>)((object)…)，CS0029）时转到占位上反而编不过，也不是源码，不转。
        if CSharpTypeRenderer::is_open_definition(target)
            && !matches!(source, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object")
        {
            return expr;
        }

        // ECMA CHAR 和 uint16 同宽。il2cpp 把 StringBuilder.Append(char)
        // 的形参标成 ushort；再套 (ushort)c 会绑到 Append(ushort)，源码是 char。
        // 注意 char -> short 在 C# 中不是隐式转换（CS0266），仅对无符号 16 位 ushort 省略转换。
        if matches!(
            source,
            TypeConstraint::Integer {
                is_character: true,
                ..
            }
        ) && matches!(
            target,
            TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Unsigned,
                is_character: false,
                ..
            }
        ) {
            return expr;
        }

        // T → T? 是 C# 隐式转换。il2cpp 把赋值收成 new Nullable<T>(x)，
        // 类型名对齐成 T? 之后不应再套 (T?)((object)x)。
        if to_name.ends_with('?') && &to_name[..to_name.len() - 1] == from_name {
            return expr;
        }

        // 任意枚举接到 System.Enum：隐式装箱。源码写 `Enum x = Foo.Bar`，
        // 不要套 (Enum)((object)Foo.Bar)。
        if Self::is_system_enum(target) && matches!(source, TypeConstraint::Enum { .. }) {
            return expr;
        }

        if let Some(type_of) = Self::try_typeof(&expr) {
            if Self::is_system_type_name(&to_name) || Self::is_runtime_type_handle_name(&to_name) {
                return type_of;
            }
        }

        let wrapped = Self::wrap(expr.clone());

        // lambda 传给委托形参时不必写转换：C# 会从形参类型推断委托，连 lambda 的形参类型一起
        // 推。硬写一层 `(Comparison<object>)` 反而把形参钉死在共享泛型的 object 上，体内的
        // `p.Field` 就编不过了。lambda 本来也只能出现在委托上下文里，没有别的合法目标。
        if Self::is_lambda(&wrapped) {
            return wrapped;
        }

        // 从 object 出发到任何类型都有合法写法：值类型是拆箱，引用类型是下行转换。
        // 这条必须排在数值/引用的分流之前，否则 object→int 这类会被误判成不可转换。
        //
        // SSA 把无关类型并成 Conflict 时 RenderName 也是 object。字面量 0 接到
        // 非 System 值类型上是 default(T)（Vector3.zero 的机器码就是清寄存器），
        // 接到引用上是 null；不要写成 (Point)0UL 那种编不过的拆箱。
        if from_name == "object" {
            if is_zero_literal(&expr) {
                if matches!(target, TypeConstraint::ManagedValue { ty: key, .. }
                    if key.namespace.as_ref() != "System")
                {
                    return default_of(target);
                }

                if matches!(target, TypeConstraint::ManagedReference { .. }) {
                    return ts(&["null"]);
                }

                if let Some(zero) = Self::try_numeric_zero(target) {
                    return zero;
                }
            }

            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
        }

        // il2cpp 的 bool 就是 0/1 字节，整数与它之间不是强制转换而是真值判断；
        // C# 也不允许 (bool) 一个整数。
        if to_name == "bool" && Self::is_numeric_name(&from_name) {
            if let Some(condition) = Self::try_condition_from_bits(&expr) {
                return condition;
            }

            // `(a == 0 || a == 5)` 写出来已经是 bool。语义类型还停在整数上时再套 `!= 0`，返回值就多一层。
            if Self::is_boolean_syntax(&expr) {
                return unwrap(&expr);
            }

            if is_integer_literal(&expr, 0) || is_zero_literal(&expr) {
                return ts(&["false"]);
            }

            if is_integer_literal(&expr, 1) {
                return ts(&["true"]);
            }

            let mut out = wrapped.clone();
            out.token("!=");
            extend_stream(&mut out, ts(&["0"]));
            return out;
        }

        // `c ? 1 : 0` 本身就是 int：接到 int 上不再包 `(int)(…)`。别的数值类型照旧转换（窄类型没有从 int 的隐式转换，
        // long / float 去掉转换会改变重载选择）。
        if from_name == "bool" && to_name == "int" {
            return paren(conditional(wrapped, "1", "0"));
        }

        if from_name == "bool" && Self::is_numeric_name(&to_name) {
            return cast_to_stream(
                &CSharpTypeRenderer::render_storage(target),
                paren(conditional(wrapped, "1", "0")),
            );
        }

        // bool → 枚举：cset 的 0/1 接到枚举上，源码是 (E)(cond ? 1 : 0)，不是指针重解释。
        if from_name == "bool" && Self::is_enum_constraint(target) {
            return cast_to_stream(
                &CSharpTypeRenderer::render_storage(target),
                paren(conditional(wrapped, "1", "0")),
            );
        }

        // 枚举 → bool：真值测试就是不等于 0（字面量 0 能隐式转成任何枚举）。
        if to_name == "bool" && Self::is_enum_constraint(source) {
            let mut out = paren(wrapped.clone());
            out.token("!=");
            extend_stream(&mut out, ts(&["0"]));
            return out;
        }

        // 托管引用的真值测试：机器码测的是"这个指针非零"，il2cpp 的 null 引用就是零指针，
        // 所以它恰好是 C# 的 `x != null`。
        if to_name == "bool" && matches!(source, TypeConstraint::ManagedReference { .. }) {
            let mut out = wrapped.clone();
            out.token("!=");
            extend_stream(&mut out, ts(&["null"]));
            return out;
        }

        // 剩下的 bool 一侧对的是引用：φ 归并把某条路上的引用和另一条路上的 0/1 合到同一个
        // 局部上了。C# 里这两者之间没有任何转换写法，而机器码测的就是"这个指针非零"——
        // 按指针写出来既编得过，也没有假装类型已经恢复。
        if to_name == "bool" {
            let mut out = Self::to_pointer(wrapped);
            out.token("!=");
            extend_stream(&mut out, ts(&["0"]));
            return out;
        }

        if from_name == "bool" {
            // SSA 把 bool / op_Implicit 并进值类型局部之后，FromPointer 会把
            // `arr[i]` 收成 `FromPointer<T>((long)flag ? 1L : 0L)`。
            if matches!(target, TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() != "System")
            {
                return wrapped;
            }

            return Self::from_pointer(target, conditional(wrapped, "1L", "0L"));
        }

        // 只有一个公开字段的值类型接到数值上：寄存器里就是那个字段。
        // 若该结构体声明了用户自定义转换运算符（op_Implicit/op_Explicit，如定点数 Fixed16），绝不绕过转换直接读裸字段！
        if Self::is_numeric_name(&to_name) {
            if let TypeConstraint::ManagedValue { ty: single, .. } = source {
                if Self::has_user_numeric_conversion(single) != Some(true) {
                    if let Some((sole_name, sole_type)) = Self::sole_field_key(single) {
                        let public_ok = match Self::is_sole_field_public(single, &sole_name) {
                            None => true,
                            Some(ok) => ok,
                        };
                        if public_ok
                            && Self::is_numeric_name(&CSharpTypeRenderer::render_name(&sole_type))
                        {
                            let read = {
                                let mut out = wrapped.clone();
                                out.token(".");
                                out.token(sole_name.clone());
                                out
                            };
                            return Self::apply(read, &sole_type, target);
                        }
                    }
                }
            }
        }

        // 带隐式转换的值类型接到数值上：源码是 `energy < 5f` / `(float)energy`，
        // 走 ToPointer 会把一次合法转换写成指针重解释。
        if Self::is_numeric_name(&to_name)
            && matches!(source, TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() != "System")
        {
            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
        }

        // 枚举在机器层是整数，接到枚举定型上就是一次强制转换，不是指针重解释。
        // 0 更不是 null：`interpolation = null` 对 RigidbodyInterpolation 根本编不过。
        // C++ 把枚举写成类型名时形参是 ManagedValue，仍按枚举收。
        if Self::is_numeric_name(&from_name) && Self::is_enum_constraint(target) {
            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
        }

        // 反过来：连续枚举 switch 会收成 `(int)e - first`。C# 不允许 `e - 63`，
        // 走 ToPointer 会把一次合法的底层值运算写成指针重解释。
        if Self::is_enum_constraint(source) && Self::is_numeric_name(&to_name) {
            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
        }

        // 其它值类型同样不能是 null。零写成 default，非零仍标成 FromPointer——
        // 那是还没恢复成字段/运算的栈上 struct，假装 (T)整数 会编不过。
        // System 基元（Single/Int32）走后面的数值转换，不要收成 default/FromPointer。
        //
        // 32 位及以下的整数 / bool / Length / 三元选择是计数，不是指针。
        // SSA 把它们并进 ObscuredInt 一类值类型局部之后，FromPointer 会把
        // `arr[i] ? 1 : 2` 收成 `FromPointer<T>((long)…)`。64 位整数仍可能
        // 是寄存器里的地址，继续走 FromPointer。
        // 数值接到声明了用户转换运算符的值类型上：直接显式转换 `(S)x`，避免绕过转换或对 readonly 字段写出 CS0191。
        if Self::is_numeric_name(&from_name) {
            if let TypeConstraint::ManagedValue {
                ty: user_converted, ..
            } = target
            {
                if !is_zero_literal(&expr)
                    && Self::has_user_numeric_conversion(user_converted) == Some(true)
                {
                    return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
                }
            }
        }

        // 数值接到只有一个公开可写字段的值类型上：就是造一颗（readonly 字段不能在对象初始化器赋值，CS0191）。
        if Self::is_numeric_name(&from_name) {
            if let TypeConstraint::ManagedValue { ty: built, .. } = target {
                if !is_zero_literal(&expr) && Self::has_user_numeric_conversion(built) != Some(true)
                {
                    if let Some((field_name, field_type)) = Self::sole_field_key(built) {
                        let writable_ok = match Self::is_sole_field_writable(built, &field_name) {
                            Some(ok) => ok,
                            None => match Self::is_sole_field_public(built, &field_name) {
                                None => true,
                                Some(ok) => ok,
                            },
                        };
                        if writable_ok
                            && Self::is_numeric_name(&CSharpTypeRenderer::render_name(&field_type))
                        {
                            let value = Self::apply(expr.clone(), source, &field_type);
                            return object_creation_with_initializer(target, &field_name, value);
                        }
                    }
                }
            }
        }

        // 显式布局联合体（所有实例字段均位于偏移 0，例如 UnityEngine.jvalue）：
        // 若存在唯一同基元类型的公开字段（如 long → j、int → i、float → f），写成 `new S { f = value }`，避免退回 FromPointer。
        // 注意：数组元素（如 `jvalue[][0]`）在 IR 中偶见带 ManagedReference 约束，MatchingUnionField 本身会严格核验 IsValueType。
        let candidate_union_type: Option<TypeKey> = match target {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        };
        if Self::is_numeric_name(&from_name) {
            if let Some(union_type) = &candidate_union_type {
                if !is_zero_literal(&expr) {
                    if let Some((union_field, union_field_type)) =
                        Self::matching_union_field(union_type, source)
                    {
                        let value = Self::apply(expr.clone(), source, &union_field_type);
                        return object_creation_with_initializer(target, &union_field, value);
                    }
                }
            }
        }

        if Self::is_numeric_name(&from_name)
            && matches!(target, TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() != "System")
        {
            if Self::is_known_integer_value(&expr, source) {
                return wrapped;
            }

            return if is_zero_literal(&expr) {
                default_of(target)
            } else {
                Self::from_pointer(target, wrapped)
            };
        }

        // Nullable<T> 与其底层类型 T / 数值类型 / 枚举 / 另一个 Nullable<U> 之间的隐式提升与显式转换
        // （绝不能让 `int? -> long?`、`MyEnum? -> int?` 落到底部绕 `(U?)(object)expr`，那会在运行时必抛 InvalidCastException！）。
        if from_name.ends_with('?') && to_name.ends_with('?') {
            let inner_from = &from_name[..from_name.len() - 1];
            let inner_to = &to_name[..to_name.len() - 1];
            let from_numeric = Self::is_numeric_name(inner_from);
            let to_numeric = Self::is_numeric_name(inner_to);
            if (from_numeric || Self::is_nullable_enum(source))
                && (to_numeric || Self::is_nullable_enum(target))
            {
                if from_numeric && to_numeric && Self::is_implicit_numeric(inner_from, inner_to) {
                    return expr;
                }

                return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
            }
        }

        if to_name.ends_with('?') && !from_name.ends_with('?') {
            let inner_to = &to_name[..to_name.len() - 1];
            if from_name == inner_to
                || (Self::is_numeric_name(&from_name)
                    && Self::is_numeric_name(inner_to)
                    && Self::is_implicit_numeric(&from_name, inner_to))
            {
                return expr;
            }

            if (Self::is_numeric_name(&from_name) || Self::is_enum_constraint(source))
                && (Self::is_numeric_name(inner_to) || Self::is_nullable_enum(target))
            {
                return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
            }
        }

        if from_name.ends_with('?') && !to_name.ends_with('?') {
            let inner_from = &from_name[..from_name.len() - 1];
            if to_name == inner_from
                || ((Self::is_numeric_name(inner_from) || Self::is_nullable_enum(source))
                    && (Self::is_numeric_name(&to_name) || Self::is_enum_constraint(target)))
            {
                return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
            }
        }

        if Self::is_numeric_name(&from_name) != Self::is_numeric_name(&to_name) {
            if Self::is_numeric_name(&from_name) {
                // il2cpp 的引用就是一枚 64 位指针，常量整数 0 指针即 C# 的 null（浮点 0f/0.0 绝不是空指针）。
                if is_zero_literal(&expr)
                    && !matches!(from_name.as_str(), "float" | "double" | "decimal")
                    && !matches!(source, TypeConstraint::Float { .. })
                {
                    return ts(&["null"]);
                }

                if (Self::is_known_integer_value(&expr, source)
                    && Self::can_receive_integer_directly(target))
                    || Self::is_boxable_float_to_reference(source, target)
                {
                    return wrapped;
                }

                // 其余数值→引用没有合法写法：用显式重解释函数标出，比 (T)(object)someLong
                // 那种装箱假象诚实——那种写法编得过、一跑就炸，还会让人以为类型已经恢复。
                return Self::from_pointer(target, wrapped);
            }

            return cast_to_stream(
                &CSharpTypeRenderer::render_storage(target),
                paren(il2cpp_to_pointer(wrapped)),
            );
        }

        // C# 允许的隐式数值转换（int→double、float→double…）。il2cpp 的
        // float_convert / 赋值定型会再套一层 (double)，源码里没有。
        // 变窄或有符号变化（uint→int、long→int）仍要显式转换。
        if Self::is_numeric_name(&from_name)
            && Self::is_numeric_name(&to_name)
            && Self::is_implicit_numeric(&from_name, &to_name)
        {
            return expr;
        }

        // 整数 0 接到 float：源码是 `float x = 0` / `return 0f`，不要写成 `(float)0UL`。
        if Self::is_numeric_name(&from_name) && is_zero_literal(&expr) {
            if let Some(typed_zero) = Self::try_numeric_zero(target) {
                return typed_zero;
            }
        }

        // Unity 没有 Vector2→Vector3 的强制转换。源码写的是补 z=0 的构造。
        if let Some(widened) = Self::try_unity_vector_widen(&expr, source, target) {
            return widened;
        }

        // 结构体方法里的 this（IR 按「指向这颗值」定成引用视图）接到同一个结构体定义的值上：C# 里 this 就是那颗值，不用转。
        // 绕 object 是装箱再拆回同型（`(UniTask<T>)((object)this)`），运行时不错，只是多一次装箱，也不是源码。
        if is_this_expression(&expr) {
            if let TypeConstraint::ManagedReference {
                ty: Some(this_key), ..
            } = source
            {
                if let TypeConstraint::ManagedValue { ty: value_key, .. } = target {
                    if TypeKey::same_definition(this_key, value_key) {
                        return expr;
                    }
                }
            }
        }

        // 两个枚举之间是 C# 的显式枚举转换（按底层整数换类型），直接写 `(B)a`。枚举有时定成引用 / 值类型键（按 metadata 认是不是枚举），
        // 落到下面「绕 object」那一支就成了 `(FormatterAssemblyStyle)((object)handling)`：拆箱要求类型完全一致，运行时必抛 InvalidCastException。
        if Self::is_enum_constraint(source) && Self::is_enum_constraint(target) {
            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
        }

        // 值类型之间的转换（更大 HFA 截成更小的那种）是强制转换，不能装箱：
        // `(Vector2)((object)vector3)` 拆箱会炸，源码也不是这么写的。
        if matches!(source, TypeConstraint::ManagedValue { .. })
            && matches!(target, TypeConstraint::ManagedValue { .. })
        {
            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
        }

        // null 接到只有一个（引用）字段的值类型上：寄存器里的就是那个字段，为空就是整颗 default（CancellationToken 的 _source 为空，
        // `TrySetCanceled(default(CancellationToken))`）。以前绕 object 写成 `(CancellationToken)((object)null)`，运行时拆箱必抛。
        if is_null_literal(&expr) {
            if let TypeConstraint::ManagedValue { ty: nulled, .. } = target {
                if let Some((_, nulled_field)) = Self::sole_field_key(nulled) {
                    if matches!(nulled_field, TypeConstraint::ManagedReference { .. }) {
                        return default_of(target);
                    }
                }
            }
        }

        // this 接到基类或自身实现的接口上是 C# 的隐式引用转换，源码里就写 this。
        // 但若元数据明确显示 `fromKey` 不可赋给 `toKey`（例如基类方法里向下转型 `(Derived)this`），
        // 绝不可吞掉转型！互不相关的两个局部仍然必须绕 object，见 UnrelatedReferenceTypesGoThroughObject。
        if is_this_expression(&expr) {
            if let TypeConstraint::ManagedReference {
                ty: this_target_key,
                ..
            } = target
            {
                let is_known_non_upcast = if let (
                    TypeConstraint::ManagedReference {
                        ty: Some(this_source_key),
                        ..
                    },
                    Some(target_ref_key),
                ) = (source, this_target_key)
                {
                    !Self::is_unbound_type_parameter(this_source_key)
                        && !Self::is_unbound_type_parameter(target_ref_key)
                        && Self::type_hierarchy_answers(this_source_key, target_ref_key)
                            == Some(false)
                } else {
                    false
                };
                if !is_known_non_upcast {
                    return expr;
                }
            }
        }

        // 数组到 System.Array、object 和非泛型集合接口是隐式引用转换（`ref T[]` 形参的值视图也是数组）：源码写 `array.CopyTo(newArray, 0)`，
        // 不是 `(Array)((object)newArray)`。数组不在元数据的继承链里，下面查不到。
        if Self::is_array_to_system_collection(source, target) {
            return expr;
        }

        // 一维数组 S[] 到 IList<S> 及它的基接口（ICollection<S>、IEnumerable<S>、IReadOnlyList<S>、IReadOnlyCollection<S>）同样是隐式引用转换：
        // 源码写 `Enumerable.ToList<T>(array)`，不是 `(IEnumerable<T>)((object)array)`。
        if Self::is_array_to_its_generic_collection(source, target) {
            return expr;
        }

        // 继承链查得到时：上行是隐式转换，源码不写；下行直接 `(T)x`。
        if let (
            TypeConstraint::ManagedReference {
                ty: Some(from_key), ..
            },
            TypeConstraint::ManagedReference {
                ty: Some(to_key), ..
            },
        ) = (source, target)
        {
            if !Self::is_unbound_type_parameter(from_key)
                && !Self::is_unbound_type_parameter(to_key)
            {
                if Self::type_hierarchy_answers(from_key, to_key) == Some(true) {
                    return expr;
                }

                if Self::type_hierarchy_answers(to_key, from_key) == Some(true) {
                    return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
                }
            }
        }

        // 引用之间未必存在直接转换（互不相关的类型、泛型形参都会被拒），绕一次 object
        // 总是合法，语义上也就是一次下行转换。lambda 是例外：它只能直接转成委托类型，
        // 绕 object 之后委托类型就无从推断了。
        if trace_object_casts() && !Self::is_numeric_name(&to_name) && !Self::is_lambda(&wrapped) {
            // IL2CPP_TRACE_OBJECTCAST=1：绕 object 的转换。源是值类型、目标是另一种类型时拆箱 / 转换在运行时必然失败（值类型的装箱只能拆回它自己），
            // 是错值的强信号（多半是首字段 / 整颗、实例代换一类的上游错误被这里兜住了）。
            let text = concat_text(&expr);
            let shown = if text.chars().count() > 120 {
                text.chars().take(120).collect::<String>()
            } else {
                text
            };
            eprintln!(
                "[objcast] {}->{} {} -> {} : {}",
                Self::cast_kind(source),
                Self::cast_kind(target),
                from_name,
                to_name,
                shown
            );
        }

        // 编译期无符号最大值/越界整型常量强转到有符号整型（如 `(int)uint.MaxValue` / `(long)ulong.MaxValue`）在默认编译上下文下触发 CS0221；
        // 直接按补码写回有符号常量（如 `-1`）或 `unchecked((T)...)`，既消除编译错误也更贴近源码（Unity layer mask `-1`）。
        if Self::is_numeric_name(&from_name) && Self::is_numeric_name(&to_name) {
            if let Some(safe_cast) = Self::try_checked_constant_cast(&expr, &to_name) {
                return safe_cast;
            }
        }

        let operand = if Self::is_numeric_name(&to_name) || Self::is_lambda(&wrapped) {
            wrapped
        } else {
            paren(cast_to_stream(&ts(&["object"]), wrapped))
        };
        cast_to_stream(&CSharpTypeRenderer::render_storage(target), operand)
    }

    /// C# `TryCheckedConstantCast` (lines 831–897).
    fn try_checked_constant_cast(
        expression: &TokenStream,
        target_name: &str,
    ) -> Option<TokenStream> {
        let inner = unwrap(expression);
        // Member access `uint.MaxValue` / `ulong.MinValue` shaped streams:
        // `<predefined-keyword> . MaxValue|MinValue` at depth 0.
        if let Some((keyword, bound_name)) = member_access_bound(&inner) {
            if bound_name == "MaxValue" && keyword == "uint" && target_name == "int" {
                return Some({
                    let mut out = ts(&["-"]);
                    extend_stream(&mut out, ts(&["1"]));
                    out
                });
            }

            if bound_name == "MaxValue" && keyword == "ulong" && target_name == "long" {
                return Some({
                    let mut out = ts(&["-"]);
                    extend_stream(&mut out, ts(&["1L"]));
                    out
                });
            }

            if matches!(
                target_name,
                "sbyte"
                    | "byte"
                    | "short"
                    | "ushort"
                    | "char"
                    | "int"
                    | "uint"
                    | "long"
                    | "ulong"
                    | "nint"
                    | "nuint"
            ) {
                // The C# switch keys on the predefined keyword SyntaxKind; the
                // stream carries the same keyword text.
                let bound_value: Option<i128> = match (keyword.as_str(), bound_name.as_str()) {
                    ("sbyte", "MinValue") => Some(i8::MIN as i128),
                    ("sbyte", "MaxValue") => Some(i8::MAX as i128),
                    ("byte", "MinValue") => Some(u8::MIN as i128),
                    ("byte", "MaxValue") => Some(u8::MAX as i128),
                    ("short", "MinValue") => Some(i16::MIN as i128),
                    ("short", "MaxValue") => Some(i16::MAX as i128),
                    ("ushort", "MinValue") => Some(u16::MIN as i128),
                    ("ushort", "MaxValue") => Some(u16::MAX as i128),
                    ("char", "MinValue") => Some(u16::MIN as i128),
                    ("char", "MaxValue") => Some(u16::MAX as i128),
                    ("int", "MinValue") => Some(i32::MIN as i128),
                    ("int", "MaxValue") => Some(i32::MAX as i128),
                    ("uint", "MinValue") => Some(u32::MIN as i128),
                    ("uint", "MaxValue") => Some(u32::MAX as i128),
                    ("long", "MinValue") => Some(i64::MIN as i128),
                    ("long", "MaxValue") => Some(i64::MAX as i128),
                    ("ulong", "MinValue") => Some(0),
                    ("ulong", "MaxValue") => Some(u64::MAX as i128),
                    _ => None,
                };
                if let Some(num) = bound_value {
                    if constant_overflows_integral_target_i128(num, target_name) {
                        return Some(unchecked_cast(target_name, expression));
                    }
                }
            }
        }

        if let Some(constant_value) = Self::try_constant_integral_decimal(&inner) {
            if constant_overflows_integral_target_i128(constant_value, target_name) {
                return Some(unchecked_cast(target_name, expression));
            }
        }

        None
    }

    /// C# `TryConstantIntegralDecimal` (lines 899–936). The token stream carries
    /// the literal token text; the numeric value is recovered by parsing it
    /// (the C# `Token.Value` object is the same integer). C# works in
    /// `decimal`; `i128` is exact over the whole integral range (including
    /// `ulong.MaxValue` and `long.MinValue`), so the overflow tests below are
    /// the C# decimal comparisons verbatim.
    fn try_constant_integral_decimal(expression: &TokenStream) -> Option<i128> {
        let inner = unwrap(expression);
        if inner.tokens.len() == 1 {
            return match parse_numeric_token(&inner.tokens[0].text) {
                Some(NumericValue::Int(value)) => Some(value),
                _ => None,
            };
        }
        if inner.tokens.len() >= 2 && inner.tokens[0].text == "-" {
            let operand = slice_stream(&inner, 1, inner.tokens.len());
            return Self::try_constant_integral_decimal(&operand).map(|v| -v);
        }
        if inner.tokens.len() >= 2 && inner.tokens[0].text == "~" {
            let operand = slice_stream(&inner, 1, inner.tokens.len());
            if let Some(raw_bits) = Self::try_constant_integral_decimal(&operand) {
                if (i64::MIN as i128..=i64::MAX as i128).contains(&raw_bits) {
                    return Some((!(raw_bits as i64)) as i128);
                }
            }
            return None;
        }
        None
    }

    /// C# `CastKind` (lines 956–965).
    fn cast_kind(ty: &TypeConstraint) -> &'static str {
        if Self::is_enum_constraint(ty) {
            return "enum";
        }
        match ty {
            TypeConstraint::ManagedValue { .. } => "value",
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if Self::is_unbound_type_parameter(key) =>
            {
                "typeparam"
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if Self::is_value_type(key) == Some(true) =>
            {
                "value"
            }
            TypeConstraint::ManagedReference { .. } => "ref",
            TypeConstraint::Integer { .. } | TypeConstraint::Float { .. } => "scalar",
            _ => "other",
        }
    }

    /// C# `IsArrayToItsGenericCollection` (lines 972–1000).
    fn is_array_to_its_generic_collection(
        source: &TypeConstraint,
        target: &TypeConstraint,
    ) -> bool {
        let collection = match target {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System.Collections.Generic" =>
            {
                key
            }
            _ => return false,
        };
        if !ManagedArrayType::is_single_dimensional(source) {
            return false;
        }
        let Some(element) = ManagedArrayType::try_element(source) else {
            return false;
        };

        let constructed = if collection.is_constructed() {
            collection
        } else {
            match PrintedGenericTypeKeys::try_parse(collection) {
                Some(parsed) => {
                    return Self::is_array_to_its_generic_collection_parsed(
                        &parsed, &element, target,
                    );
                }
                None => collection,
            }
        };
        Self::is_array_to_its_generic_collection_parsed(constructed, &element, target)
    }

    fn is_array_to_its_generic_collection_parsed(
        constructed: &TypeKey,
        element: &TypeConstraint,
        target: &TypeConstraint,
    ) -> bool {
        let name = constructed.name.as_ref();
        let stem = match name.find('`') {
            Some(tick) => &name[..tick],
            None => name,
        };
        if !matches!(
            stem,
            "IEnumerable" | "ICollection" | "IList" | "IReadOnlyCollection" | "IReadOnlyList"
        ) || constructed.arguments().len() != 1
        {
            return false;
        }
        let argument = &constructed.arguments()[0];

        // 引用共享的方法体里宿主自己的类型形参按 object 分析：`T[] array` 在体里是 `object[]`，而被调签名按实例闭合之后写的是 `IEnumerable<T>`。
        // 两边是同一个 T（体里的 object[] 若真是 object[]，源码交给 IEnumerable<T> 之前必有显式转换，那次转换会留在机器码里）。
        if Self::is_unbound_type_parameter(argument)
            && matches!(element, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object")
        {
            return true;
        }

        // C# compares the two rendered type *names* (`RenderStorage(…).ToString()`).
        let left = CSharpTypeRenderer::render_name(element);
        let right = CSharpTypeRenderer::render_name(&ManagedArrayType::constraint_of(
            argument,
            target.evidence(),
        ));
        left == right
    }

    /// The `ManagedArrayType.IsArray` + `System.Array`/`Object`/non-generic
    /// collection arm of `Apply` (lines 767–775).
    fn is_array_to_system_collection(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        let is_array = matches!(source, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if ManagedArrayType::is_array_key(key))
            || matches!(source, TypeConstraint::ManagedValue { ty: key, .. }
                if ManagedArrayType::is_array_key(key));
        if !is_array {
            return false;
        }
        match target {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                (key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Array" | "Object"))
                    || (key.namespace.as_ref() == "System.Collections"
                        && matches!(key.name.as_ref(), "IEnumerable" | "ICollection" | "IList"))
            }
            _ => false,
        }
    }

    /// C# `SameGenericDefinition` (lines 1006–1012).
    fn same_generic_definition(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        match (source, target) {
            (
                TypeConstraint::ManagedValue { ty: left, .. },
                TypeConstraint::ManagedValue { ty: right, .. },
            ) => Self::same_definition_with_open_side(left, right),
            (
                TypeConstraint::ManagedReference { ty: Some(left), .. },
                TypeConstraint::ManagedReference {
                    ty: Some(right), ..
                },
            ) => Self::same_definition_with_open_side(left, right),
            _ => false,
        }
    }

    /// C# `SameDefinitionWithOpenSide` (lines 1014–1017).
    fn same_definition_with_open_side(left: &TypeKey, right: &TypeKey) -> bool {
        TypeKey::same_definition(left, right)
            && (left.arguments().is_empty()
                || right.arguments().is_empty()
                || left.arguments().iter().any(Self::holds_type_parameter)
                || right.arguments().iter().any(Self::holds_type_parameter))
    }

    /// C# `HoldsTypeParameter` (lines 1019–1020).
    fn holds_type_parameter(key: &TypeKey) -> bool {
        Self::is_unbound_type_parameter(key)
            || (!key.arguments().is_empty()
                && key.arguments().iter().any(Self::holds_type_parameter))
    }

    /// 泛型形参占位（`T`）没有程序集、没有命名空间、不是构造/嵌套/指针/数组类型，继承链上查不到，也不该按名字硬对。
    /// 若元数据 `IsValueType` 明确认出它是已定义的全局命名空间类型（如 `Player` / `GameManager`），绝不误判为类型形参。
    /// (C# lines 1022–1030.) Stub signature preserved.
    pub fn is_unbound_type_parameter(key: &TypeKey) -> bool {
        let marker = key.name.as_ref() == ANY_TYPE_NAME || key.name.as_ref() == STRUCT_TYPE_NAME;
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && !key.name.is_empty()
            && key.arguments().is_empty()
            && !key.name.contains(['.', '+', '/', '[', '*', '`', '<'])
            && (marker || Self::is_value_type(key).is_none())
    }

    /// 类型形参 T（或完全共享实例的占位类型）的零值接到别的引用类型上：T → object 是装箱，值类型 T 的零装箱后是个对象，不是 null。
    /// 「零值按被赋的一侧定型」只在不换表示时成立，这里不成立（bdg BattleUtil.ParseExtra<T> 循环找不到时的 `return default(T);`
    /// 曾写成 `return null;`）。
    /// (C# lines 1032–1046.) Stub signature preserved.
    pub fn boxes_type_parameter_zero(zero: &TypeConstraint, target: &TypeConstraint) -> bool {
        let own = match zero {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key),
            _ => None,
        };
        let Some(own) = own else { return false };
        (Self::is_unbound_type_parameter(own) || own.name.as_ref() == ANY_TYPE_NAME)
            && matches!(target, TypeConstraint::ManagedReference { ty: Some(reference), .. }
                if reference != own)
    }

    /// 元数据里确实是值类型（不是 Nullable）的零值接到 `object` / `ValueType` 上：同样是装箱，装出来的是一个对象，不是 null
    /// （`var m = new Module(); return m;`，返回类型是 object——g3 firstpass ES3Type_XxxModule.Read<T> 曾写成 `return null;`）。
    /// Nullable 的零值装箱就是 null，照旧按目标写。目标是别的类时值类型根本接不上去，那是零值的类型定错了，也照旧。
    /// (C# lines 1048–1057.) Stub signature preserved.
    pub fn boxes_value_type_zero(zero: &TypeConstraint, target: &TypeConstraint) -> bool {
        let own = match zero {
            TypeConstraint::ManagedValue { ty: key, .. } => key,
            _ => return false,
        };
        Self::is_value_type(own) == Some(true)
            && !CSharpTypeRenderer::is_nullable(own)
            && matches!(target, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Object" | "ValueType"))
    }

    /// lambda 与方法组只能直接转成委托类型。`(Comparison<T>)((a, b) => …)` 合法，
    /// 而 `(Comparison<T>)((object)((a, b) => …))` 编不过——委托类型无从推断。
    /// (C# lines 1059–1068.)
    fn is_lambda(expression: &TokenStream) -> bool {
        if expression.tokens.iter().any(|token| token.text == "=>")
            && top_level_index(expression, &["=>"]).is_some()
        {
            return true;
        }
        if is_parenthesized(expression) {
            return Self::is_lambda(&slice_stream(expression, 1, expression.tokens.len() - 1));
        }
        false
    }

    /// metadata 里嵌套类型常只有叶子名（`BuyCallBack`，Namespace 空），
    /// 另一处写成 `MenuBuyPopup.BuyCallBack`。那是同一个类型，不是
    /// 互不相关的两个引用。框架类型（`Object` / `Exception`）不靠短名合并。
    /// (C# lines 1070–1084.)
    pub fn same_nested_reference(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        let (from, to) = match (source, target) {
            (
                TypeConstraint::ManagedReference { ty: Some(from), .. },
                TypeConstraint::ManagedReference { ty: Some(to), .. },
            ) => (from, to),
            _ => return false,
        };
        Self::same_nested_type(from, to)
    }

    /// C# `AreDistinctKnownTypes` (lines 1086–1104).
    fn are_distinct_known_types(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        let (from_key, to_key) = match (source, target) {
            (
                TypeConstraint::ManagedReference { ty: Some(from), .. },
                TypeConstraint::ManagedReference { ty: Some(to), .. },
            ) => (from, to),
            _ => return false,
        };
        if Self::is_unbound_type_parameter(from_key) || Self::is_unbound_type_parameter(to_key) {
            return false;
        }

        if !Self::assemblies_compatible(from_key, to_key) {
            return true;
        }

        Self::type_hierarchy_answers(from_key, to_key) == Some(false)
            && Self::type_hierarchy_answers(to_key, from_key) == Some(false)
    }

    /// C# `TypeHierarchy?.Invoke(a, b)` — the installed hook answers, or None.
    /// `pub(crate)`: the expression emitter's conditional-type inference
    /// consults the same hook (C# `CSharpCoercion.TypeHierarchy`).
    pub(crate) fn type_hierarchy_answers(a: &TypeKey, b: &TypeKey) -> Option<bool> {
        current_hooks()
            .type_hierarchy
            .as_ref()
            .and_then(|hook| hook(a, b))
    }

    /// C# `SameNestedRenderedNameFor` (lines 1106–1128).
    fn same_nested_rendered_name_for(
        source: &TypeConstraint,
        target: &TypeConstraint,
        left: &str,
        right: &str,
    ) -> bool {
        if !Self::same_nested_rendered_name(left, right) {
            return false;
        }

        let (
            TypeConstraint::ManagedReference {
                ty: Some(from_key), ..
            },
            TypeConstraint::ManagedReference {
                ty: Some(to_key), ..
            },
        ) = (source, target)
        else {
            return false;
        };
        if Self::is_framework_type(from_key)
            || Self::is_framework_type(to_key)
            || !Self::assemblies_compatible(from_key, to_key)
        {
            return false;
        }

        // 两个不同的非空命名空间（如 Game.AI.State 与 AI.State）绝非同一嵌套类型。
        if !from_key.namespace.is_empty()
            && !to_key.namespace.is_empty()
            && from_key.namespace.as_ref() != to_key.namespace.as_ref()
        {
            return false;
        }

        Self::type_hierarchy_answers(from_key, to_key) == Some(true)
            && Self::type_hierarchy_answers(to_key, from_key) == Some(true)
    }

    /// C# `IsNullableEnum` (lines 1130–1142).
    fn is_nullable_enum(constraint: &TypeConstraint) -> bool {
        let key = match constraint {
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference.clone()),
            _ => None,
        };
        match key {
            Some(nullable) => {
                CSharpTypeRenderer::is_nullable(&nullable)
                    && nullable.arguments().len() == 1
                    && Self::is_enum_type(&nullable.arguments()[0])
            }
            None => false,
        }
    }

    /// C# `CanReceiveIntegerDirectly` (lines 1144–1162).
    fn can_receive_integer_directly(target: &TypeConstraint) -> bool {
        let key = match target {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => key,
            _ => return true,
        };

        if key.namespace.as_ref() == "System" {
            let name = key.name.as_ref();
            let stem = match name.find('`') {
                Some(tick) => &name[..tick],
                None => name,
            };
            if matches!(
                stem,
                "Object"
                    | "ValueType"
                    | "IComparable"
                    | "IFormattable"
                    | "IConvertible"
                    | "IEquatable"
                    | "ISpanFormattable"
            ) {
                return true;
            }
        }

        Self::has_user_numeric_conversion(key) == Some(true)
    }

    /// 渲染名已经是 `MenuBuyPopup.BuyCallBack` 对 `BuyCallBack` 时，
    /// TypeKey 的 Namespace/Name 怎么切都算同一嵌套类型。不合并
    /// `Object` / `UnityEngine.Object` 这类框架短名。
    /// (C# lines 1164–1183.)
    pub fn same_nested_rendered_name(left: &str, right: &str) -> bool {
        if left.is_empty()
            || right.is_empty()
            || Self::is_framework_rendered_name(left)
            || Self::is_framework_rendered_name(right)
        {
            return false;
        }

        left.ends_with(&format!(".{right}"))
            || right.ends_with(&format!(".{left}"))
            || left.ends_with(&format!("+{right}"))
            || right.ends_with(&format!("+{left}"))
    }

    /// C# `IsFrameworkRenderedName` (lines 1185–1190).
    fn is_framework_rendered_name(name: &str) -> bool {
        matches!(
            name,
            "object"
                | "Object"
                | "Exception"
                | "Delegate"
                | "MulticastDelegate"
                | "Type"
                | "Enum"
                | "ValueType"
                | "Array"
                | "String"
                | "string"
        ) || name.starts_with("System.")
            || name.starts_with("UnityEngine.")
            || name.starts_with("UnityEditor.")
    }

    /// C# `SameNestedType` (lines 1192–1210).
    pub fn same_nested_type(left: &TypeKey, right: &TypeKey) -> bool {
        if Self::is_framework_type(left)
            || Self::is_framework_type(right)
            || !Self::assemblies_compatible(left, right)
        {
            return false;
        }

        if TypeKey::same_definition(left, right) {
            if left.is_constructed() && right.is_constructed() {
                return left.generic_arguments.len() == right.generic_arguments.len()
                    && left.generic_arguments[..] == right.generic_arguments[..];
            }
            return left.generic_arguments.len() == right.generic_arguments.len();
        }

        Self::type_hierarchy_answers(left, right) == Some(true)
            && Self::type_hierarchy_answers(right, left) == Some(true)
    }

    /// C# `AssembliesCompatible` (lines 1212–1215).
    fn assemblies_compatible(left: &TypeKey, right: &TypeKey) -> bool {
        left.assembly.is_empty()
            || right.assembly.is_empty()
            || left.assembly.as_ref() == right.assembly.as_ref()
    }

    /// C# `IsFrameworkType` (lines 1217–1219).
    fn is_framework_type(ty: &TypeKey) -> bool {
        Self::is_framework_namespace(Some(ty.namespace.as_ref()))
            || Self::is_framework_namespace(Some(&Self::parent_name(ty)))
    }

    /// C# `IsFrameworkNamespace` (lines 1221–1226).
    fn is_framework_namespace(ns: Option<&str>) -> bool {
        match ns {
            Some("System") | Some("UnityEngine") | Some("UnityEditor") => true,
            Some(ns) if !ns.is_empty() => {
                ns.starts_with("System.")
                    || ns.starts_with("UnityEngine.")
                    || ns.starts_with("UnityEditor.")
            }
            _ => false,
        }
    }

    /// C# `LeafName` (lines 1228–1239).
    fn leaf_name(ty: &TypeKey) -> String {
        let name = ty.name.as_ref();
        let after_plus = match name.rfind('+') {
            Some(plus) => &name[plus + 1..],
            None => name,
        };
        match after_plus.rfind('.') {
            Some(dot) => after_plus[dot + 1..].to_string(),
            None => after_plus.to_string(),
        }
    }

    /// C# `ParentName` (lines 1241–1248).
    fn parent_name(ty: &TypeKey) -> String {
        let name = ty.name.as_ref();
        let plus = name.rfind('+').map(|i| i as i64).unwrap_or(-1);
        let dot = name.rfind('.').map(|i| i as i64).unwrap_or(-1);
        let cut = plus.max(dot);
        if cut > 0 {
            name[..cut as usize].to_string()
        } else {
            ty.namespace.to_string()
        }
    }

    /// C# `IsBareLeaf` (lines 1250–1253).
    fn is_bare_leaf(ty: &TypeKey) -> bool {
        ty.namespace.is_empty() && !ty.name.contains('.') && !ty.name.contains('+')
    }

    /// 转换的操作数要不要括号。名字、成员访问、调用、字面量这些本来就比强制转换结合得紧，
    /// 套上括号只是噪声——`(Object)((object)(x.y))` 里三层括号一层都不需要。
    /// (C# lines 1255–1272.) Token-predicate equivalent: the stream is already
    /// a single primary-shaped unit (identifier/`this`/literal/single token,
    /// member access with a depth-0 `.`, invocation, element access,
    /// cast, parenthesized, predefined-type, or `typeof`).
    pub(crate) fn wrap(expression: TokenStream) -> TokenStream {
        if Self::is_primary_shaped(&expression) {
            expression
        } else {
            paren(expression)
        }
    }

    fn is_primary_shaped(stream: &TokenStream) -> bool {
        if stream.tokens.is_empty() {
            return true;
        }
        if stream.tokens.len() == 1 {
            // IdentifierName / ThisExpression / Literal / PredefinedType.
            return true;
        }
        if is_parenthesized(stream) {
            return true;
        }
        // `typeof(...)`.
        if stream.tokens.first().map(|t| t.text.as_str()) == Some("typeof") {
            return true;
        }
        // Cast `(Type)operand` / `(Type)(operand)`: the whole stream is one
        // cast whose operand is itself a primary shape (the C# cast binds
        // tighter than any binary operator, so the stream IS a cast whenever
        // it starts with `(Type)` and the rest is one operand).
        if stream.tokens.first().map(|t| t.text.as_str()) == Some("(") {
            let close = matching_close(stream, 0);
            if close < stream.tokens.len() - 1 && close >= 2 {
                let type_part = slice_stream(stream, 1, close);
                if !type_part.tokens.is_empty() && split_cast(stream).is_some() {
                    return true;
                }
            }
        }
        // Object creation.
        if stream.tokens.first().map(|t| t.text.as_str()) == Some("new") {
            return true;
        }
        // Member / element access: a depth-0 `.` or `[` before any top-level
        // operator. (Invocation is member-access-shaped when it has a `.`.)
        if crate::csharp_statement_emitter::is_member_access_chain(stream) {
            return true;
        }
        if stream.tokens.last().map(|t| t.text.as_str()) == Some("]") {
            // Element access (or an array creation `new T[] { … }`).
            let mut bracket = 0i32;
            let mut paren_depth = 0i32;
            for token in &stream.tokens {
                match token.text.as_str() {
                    "[" => bracket += 1,
                    "]" => bracket -= 1,
                    "(" => paren_depth += 1,
                    ")" => paren_depth -= 1,
                    _ => {}
                }
            }
            if bracket == 0 && paren_depth == 0 {
                return true;
            }
        }
        // Invocation: ends with the `)` closing a top-level argument list.
        stream.tokens.last().map(|t| t.text.as_str()) == Some(")") && is_invocation_tail(stream)
    }

    /// C# `TryTypeof` (lines 1274–1283): unwrap parentheses/casts, then a
    /// `typeof(…)` stream.
    fn try_typeof(expression: &TokenStream) -> Option<TokenStream> {
        let mut inner = unwrap(expression);
        loop {
            match split_cast(&inner) {
                Some((_, operand)) => {
                    inner = unwrap(&operand);
                }
                None => break,
            }
        }
        if is_typeof(&inner) { Some(inner) } else { None }
    }

    /// C# `IsSystemTypeName` (lines 1285–1286).
    fn is_system_type_name(name: &str) -> bool {
        matches!(name, "Type" | "System.Type")
    }

    /// C# `IsRuntimeTypeHandleName` (lines 1288–1289).
    fn is_runtime_type_handle_name(name: &str) -> bool {
        matches!(name, "RuntimeTypeHandle" | "System.RuntimeTypeHandle")
    }

    /// C# `IsSystemEnum` (lines 1291–1294).
    fn is_system_enum(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if key.namespace.as_ref() == "System" && key.name.as_ref() == "Enum")
    }

    /// Unity 的 Vector2 接到 Vector3 是 `new Vector3(v.x, v.y, 0f)`，不是强制转换。
    /// (C# lines 1296–1344.)
    fn try_unity_vector_widen(
        expression: &TokenStream,
        source: &TypeConstraint,
        target: &TypeConstraint,
    ) -> Option<TokenStream> {
        let (
            TypeConstraint::ManagedValue { ty: source_key, .. },
            TypeConstraint::ManagedValue { ty: target_key, .. },
        ) = (source, target)
        else {
            return None;
        };
        if source_key.namespace.as_ref() != "UnityEngine"
            || target_key.namespace.as_ref() != "UnityEngine"
        {
            return None;
        }
        let source_name = source_key.name.as_ref();
        let target_name = target_key.name.as_ref();
        if source_name == "Vector2" && target_name == "Vector3" {
            if !Self::is_safe_to_duplicate_for_vector_widen(expression) {
                return Some(cast_to_stream(
                    &CSharpTypeRenderer::render_storage(target),
                    Self::wrap(expression.clone()),
                ));
            }
            return Some(Self::build_vector_construction(
                target,
                Self::wrap(expression.clone()),
                &["x", "y"],
                Some(CSharpExpressionPrimitives::numeric("0f")),
            ));
        }
        if source_name == "Vector2Int"
            && target_name == "Vector3Int"
            && Self::is_safe_to_duplicate_for_vector_widen(expression)
        {
            return Some(Self::build_vector_construction(
                target,
                Self::wrap(expression.clone()),
                &["x", "y"],
                Some(CSharpExpressionPrimitives::numeric("0")),
            ));
        }
        if ((source_name == "Vector4" && target_name == "Quaternion")
            || (source_name == "Quaternion" && target_name == "Vector4"))
            && Self::is_safe_to_duplicate_for_vector_widen(expression)
        {
            return Some(Self::build_vector_construction(
                target,
                Self::wrap(expression.clone()),
                &["x", "y", "z", "w"],
                None,
            ));
        }
        None
    }

    fn build_vector_construction(
        target: &TypeConstraint,
        receiver: TokenStream,
        fields: &[&str],
        trailing: Option<TokenStream>,
    ) -> TokenStream {
        let mut out = ts(&["new"]);
        extend_stream(&mut out, CSharpTypeRenderer::render_storage(target));
        out.token("(");
        let mut first = true;
        for member in fields {
            if !first {
                out.token(",");
            }
            first = false;
            let mut access = receiver.clone();
            access.token(".");
            access.token(*member);
            extend_stream(&mut out, access);
        }
        if let Some(trailing) = trailing {
            if !first {
                out.token(",");
            }
            extend_stream(&mut out, trailing);
        }
        out.token(")");
        out
    }

    /// C# `IsSafeToDuplicateForVectorWiden` (lines 1346–1359).
    fn is_safe_to_duplicate_for_vector_widen(expression: &TokenStream) -> bool {
        if expression.tokens.len() == 1 {
            // IdentifierName / ThisExpression.
            return true;
        }
        if is_parenthesized(expression) {
            return Self::is_safe_to_duplicate_for_vector_widen(&slice_stream(
                expression,
                1,
                expression.tokens.len() - 1,
            ));
        }
        // `Il2CppIntrinsics.Unknown<T>(…)` placeholder invocation.
        if is_unknown_intrinsic_call(expression) {
            return true;
        }
        if expression
            .tokens
            .last()
            .is_some_and(|token| matches!(token.text.as_str(), ")" | "]" | "}"))
        {
            return false;
        }
        let mut depth = 0i32;
        let mut last_dot: Option<usize> = None;
        for (index, token) in expression.tokens.iter().enumerate() {
            match token.text.as_str() {
                "(" | "[" | "{" => depth += 1,
                ")" | "]" | "}" => depth -= 1,
                "." if depth == 0 => last_dot = Some(index),
                _ => {}
            }
        }
        if let Some(dot) = last_dot {
            if dot > 0 {
                return Self::is_safe_to_duplicate_for_vector_widen(&slice_stream(
                    expression,
                    0,
                    dot,
                ));
            }
        }
        false
    }

    /// 把一个引用按 64 位指针取出来。(C# lines 1361–1369.)
    fn to_pointer(value: TokenStream) -> TokenStream {
        il2cpp_to_pointer(value)
    }

    /// 一侧是 C# 指针（`T*`）的转换（ECMA-334 §23.5）：指针与整数之间、两种指针之间只有显式转换；0 / default 接到指针上是 null；
    /// 托管引用接到指针上先取它的地址（`ToPointer` 给出 long），指针接到引用上按地址重解释。别的都走不通，原样交出去让编译器指出来。
    /// (C# lines 1371–1409.)
    fn pointer(
        expression: TokenStream,
        source: &TypeConstraint,
        target: &TypeConstraint,
        to_name: &str,
        from_name: &str,
    ) -> TokenStream {
        let target_pointer = CSharpTypeRenderer::is_pointer(target);
        if target_pointer
            && (is_zero_literal(&expression)
                || is_default_expression(&expression)
                || is_null_literal(&expression))
        {
            return ts(&["null"]);
        }

        if matches!(to_name, "nint" | "nuint")
            && (is_zero_literal(&expression)
                || is_default_expression(&expression)
                || is_null_literal(&expression))
        {
            return ts(&["0"]);
        }

        let wrapped = Self::wrap(expression.clone());
        if target_pointer {
            if CSharpTypeRenderer::is_pointer(source)
                || matches!(source, TypeConstraint::NativePointer { .. })
            {
                return cast_to_stream(&CSharpTypeRenderer::render(target), wrapped);
            }
            if Self::is_enum_constraint(source) {
                let as_nint = cast_to_stream(
                    &token_stream_from_text("nint"),
                    cast_to_stream(&token_stream_from_text("long"), wrapped),
                );
                return cast_to_stream(&CSharpTypeRenderer::render(target), as_nint);
            }
            if matches!(source, TypeConstraint::Integer { width: 1, .. }) {
                let mut cond = wrapped.clone();
                cond.token("?");
                cond.token("1");
                cond.token(":");
                cond.token("0");
                return cast_to_stream(&CSharpTypeRenderer::render(target), paren(cond));
            }
            let int_pointer = matches!(source, TypeConstraint::Integer { .. })
                || matches!(
                    source,
                    TypeConstraint::ManagedValue { ty: key, .. }
                        if matches!(key.full_name().as_str(), "System.IntPtr" | "System.UIntPtr")
                )
                || matches!(
                    from_name,
                    "nint"
                        | "nuint"
                        | "IntPtr"
                        | "UIntPtr"
                        | "System.IntPtr"
                        | "System.UIntPtr"
                );
            if int_pointer {
                return cast_to_stream(&CSharpTypeRenderer::render(target), wrapped);
            }
            return cast_to_stream(
                &CSharpTypeRenderer::render(target),
                Self::to_pointer(wrapped),
            );
        }

        if to_name == "bool" {
            let mut out = wrapped;
            out.token("!=");
            extend_stream(&mut out, ts(&["null"]));
            return out;
        }

        if matches!(to_name, "float" | "double" | "decimal") {
            let as_nint = cast_to_stream(&token_stream_from_text("nint"), wrapped);
            return cast_to_stream(
                &CSharpTypeRenderer::render_storage(target),
                as_nint,
            );
        }

        if Self::is_numeric_name(to_name) || matches!(to_name, "nint" | "nuint") {
            return cast_to_stream(&CSharpTypeRenderer::render_storage(target), wrapped);
        }

        if matches!(
            target,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedValue { .. }
        ) {
            Self::from_pointer(target, wrapped)
        } else {
            expression
        }
    }

    /// 把一个 64 位指针重解释成目标类型。
    ///
    /// 形参是 `long`，而走到这里的源虽然都是数值，却不一定是整数：SIMD lane 取出来的
    /// 值常被定型成 `float`，那种隐式转不过去。统一补一次显式转换——源已经是整数时它
    /// 只是冗余，是浮点时才救得回编译。
    /// (C# lines 1411–1433.)
    fn from_pointer(target: &TypeConstraint, value: TokenStream) -> TokenStream {
        from_pointer_stream(target, value)
    }

    /// `(cond ? 1 : 0)` 接到 bool 上就是 `cond`。发射器在定型还是整数时
    /// 会先写出三元，赋值/返回再转 bool，不收回去就会留下
    /// `((x == 15) ? 1 : 0) != 0`。
    /// (C# lines 1435–1462.)
    fn is_boolean_syntax(expression: &TokenStream) -> bool {
        let inner = if is_parenthesized(expression) {
            slice_stream(expression, 1, expression.tokens.len() - 1)
        } else {
            expression.clone()
        };
        if inner.tokens.is_empty() {
            return false;
        }
        if inner.tokens.len() == 1 {
            return matches!(inner.tokens[0].text.as_str(), "true" | "false");
        }
        if inner.tokens.first().map(|t| t.text.as_str()) == Some("!") {
            return true;
        }
        if top_level_index(
            &inner,
            &["==", "!=", "<", ">", "<=", ">=", "&&", "||", "is"],
        )
        .is_some()
        {
            return true;
        }
        false
    }

    /// C# `TryConditionFromBits` (lines 1464–1474).
    fn try_condition_from_bits(expression: &TokenStream) -> Option<TokenStream> {
        let inner = if is_parenthesized(expression) {
            slice_stream(expression, 1, expression.tokens.len() - 1)
        } else {
            expression.clone()
        };
        let question = top_level_index(&inner, &["?"])?;
        let colon = top_level_index(
            &slice_stream(&inner, question + 1, inner.tokens.len()),
            &[":"],
        )?;
        let when_true = slice_stream(&inner, question + 1, question + 1 + colon);
        let when_false = slice_stream(&inner, question + 1 + colon + 1, inner.tokens.len());
        if is_integer_literal(&when_true, 1) && is_integer_literal(&when_false, 0) {
            Some(unwrap(&slice_stream(&inner, 0, question)))
        } else {
            None
        }
    }

    // C# `IsIntegerLiteral(expression, expected)` (lines 1481–1499) is the free
    // `is_integer_literal` below (token form of the `Token.Value` switch).

    /// C# `IsNumericName` (lines 1501–1503). Stub signature preserved.
    pub fn is_numeric_name(name: &str) -> bool {
        matches!(
            name,
            "byte"
                | "sbyte"
                | "ushort"
                | "short"
                | "uint"
                | "int"
                | "ulong"
                | "long"
                | "nint"
                | "nuint"
                | "IntPtr"
                | "UIntPtr"
                | "float"
                | "double"
                | "decimal"
                | "char"
        )
    }

    /// C# 的隐式数值转换。il2cpp（2020–6000）算完常再 `scvtf` /
    /// 按目标槽定型，源码只写一次赋值。
    /// (C# lines 1505–1532.) Stub signature preserved.
    pub fn is_implicit_numeric(from: &str, to: &str) -> bool {
        if from == to {
            return true;
        }

        matches!(
            (from, to),
            (
                "sbyte",
                "short" | "int" | "long" | "float" | "double" | "decimal"
            ) | (
                "byte",
                "short"
                    | "ushort"
                    | "int"
                    | "uint"
                    | "long"
                    | "ulong"
                    | "float"
                    | "double"
                    | "decimal"
            ) | ("short", "int" | "long" | "float" | "double" | "decimal")
                | (
                    "ushort",
                    "int" | "uint" | "long" | "ulong" | "float" | "double" | "decimal"
                )
                | ("int", "long" | "float" | "double" | "decimal")
                | ("uint", "long" | "ulong" | "float" | "double" | "decimal")
                | ("long", "float" | "double" | "decimal")
                | ("ulong", "float" | "double" | "decimal")
                | (
                    "char",
                    "ushort" | "int" | "uint" | "long" | "ulong" | "float" | "double" | "decimal"
                )
                | ("float", "double")
        )
    }

    /// 已经恢复的计数 / bool，不是某个值类型的地址。SSA 把它们并进
    /// struct 局部之后，FromPointer 会把 `array.Length` /
    /// `flag ? 1 : 0` 收成指针重解释。
    /// 64 位整数寄存器仍可能是地址，不算进去。
    /// (C# lines 1534–1545.)
    fn is_enum_constraint(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Enum { ty: _, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
                if CurrentHooksEnum::is_enum_type(key))
            || matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if CurrentHooksEnum::is_enum_type(key))
    }

    /// IEEE-754 浮点值（System.Single / System.Double）在 C# 中隐式装箱到 object / ValueType 及其实作的 System 接口
    /// （IComparable / IFormattable / IConvertible / IEquatable / ISpanFormattable），绝非原生内存指针。
    /// (C# lines 1547–1562.)
    fn is_boxable_float_to_reference(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        let name = match (source, target) {
            (
                TypeConstraint::Float { .. },
                TypeConstraint::ManagedReference { ty: Some(key), .. },
            ) if key.namespace.as_ref() == "System" => key.name.as_ref(),
            _ => return false,
        };
        let stem = match name.find('`') {
            Some(tick) => &name[..tick],
            None => name,
        };
        matches!(
            stem,
            "Object"
                | "ValueType"
                | "IComparable"
                | "IFormattable"
                | "IConvertible"
                | "IEquatable"
                | "ISpanFormattable"
        )
    }

    /// C# `IsKnownIntegerValue` (lines 1564–1592).
    fn is_known_integer_value(expression: &TokenStream, source: &TypeConstraint) -> bool {
        let expression = peel_casts(expression);
        if Self::is_known_integer_member(&expression) {
            return true;
        }

        if matches!(source, TypeConstraint::Integer { width, .. } if *width <= 32) {
            return true;
        }

        if top_level_index(&expression, &["?"]).is_some() {
            return true;
        }

        if top_level_index(&expression, &["==", "!=", "<", ">", "<=", ">="]).is_some() {
            return true;
        }

        is_invocation_like_coercion(&expression) && Self::is_integer_conversion_call(&expression)
    }

    /// C# `IsKnownIntegerMember` (lines 1594–1599).
    fn is_known_integer_member(expression: &TokenStream) -> bool {
        let expression = peel_casts(expression);
        // `<receiver> . Length` / `<receiver> . _stringLength` at depth 0.
        let texts: Vec<&str> = expression.tokens.iter().map(|t| t.text.as_str()).collect();
        texts.len() >= 3
            && texts[texts.len() - 2] == "."
            && matches!(texts[texts.len() - 1], "Length" | "_stringLength")
    }

    /// C# `IsIntegerConversionName` (lines 1612–1621).
    fn is_integer_conversion_call(expression: &TokenStream) -> bool {
        let Some(name) = invocation_name(expression) else {
            return false;
        };
        matches!(
            name.as_str(),
            "op_Implicit" | "op_Explicit" | "get_Length" | "get_Count"
        )
    }

    /// 目标是数值时，把字面量 0 写成对应宽度的 0 / 0f / 0d。(C# lines 1623–1635.)
    fn try_numeric_zero(target: &TypeConstraint) -> Option<TokenStream> {
        Some(match target {
            TypeConstraint::Float { width: 32, .. } => ts(&["0f"]),
            TypeConstraint::Float { .. } => ts(&["0d"]),
            TypeConstraint::Integer { width: 1, .. } => ts(&["false"]),
            TypeConstraint::Integer { .. }
                if Self::is_numeric_name(&CSharpTypeRenderer::render_name(target)) =>
            {
                ts(&["0"])
            }
            _ => return None,
        })
    }

    // C# `IsZeroLiteral` (lines 1637–1679) is the free `is_zero_literal` below.

    /// NOTE(port): the C# `EnumValueAnnotation` arm —
    /// `expression.GetAnnotations(EnumValueAnnotation).FirstOrDefault()?.Data == to
    /// && expression is CastExpressionSyntax { Expression: var enumValue }`.
    /// Token streams carry no Roslyn annotations (dropped per convention), so
    /// no stream can satisfy the annotation test; the arm is unreachable in
    /// Rust. Kept as the faithful mirror: `split_cast` recovers the inner
    /// operand exactly as the C# pattern; the annotation comparison is the
    /// only piece with no carrier, so it never fires.
    #[allow(dead_code)]
    fn try_enum_value_read(expression: &TokenStream, _to_name: &str) -> Option<TokenStream> {
        let _annotation_matches = false; // GetAnnotations(EnumValueAnnotation) — no carrier
        if _annotation_matches {
            split_cast(expression).map(|(_, operand)| operand)
        } else {
            None
        }
    }
}

/// The `IsEnumType?.Invoke(key) == true` arm of `is_enum_constraint`, read
/// through the installed hooks (or the push/pop enum stack).
struct CurrentHooksEnum;

impl CurrentHooksEnum {
    fn is_enum_type(key: &TypeKey) -> bool {
        CSharpCoercion::is_enum_type(key) || CSharpCoercion::is_enum_type_global(key)
    }
}

// ---------------------------------------------------------------------------
// File-local mirrors (C# `private static` helpers whose only callers are in
// this file; kept as free functions to mirror the C# layout).
// ---------------------------------------------------------------------------

/// C# `SyntaxFactory.ParenthesizedExpression(expression)` / `Unwrap` /
/// `PeelCasts` helpers over tokens.
fn paren(stream: TokenStream) -> TokenStream {
    let mut out = ts(&["("]);
    extend_stream(&mut out, stream);
    out.token(")");
    out
}

fn concat_text(stream: &TokenStream) -> String {
    let mut out = String::new();
    for token in &stream.tokens {
        out.push_str(&token.text);
    }
    out
}

fn unwrap(expression: &TokenStream) -> TokenStream {
    if is_parenthesized(expression) && expression.tokens.len() >= 2 {
        slice_stream(expression, 1, expression.tokens.len() - 1)
    } else {
        expression.clone()
    }
}

fn peel_casts(expression: &TokenStream) -> TokenStream {
    let mut current = unwrap(expression);
    loop {
        match split_cast(&current) {
            Some((_, operand)) => {
                current = unwrap(&operand);
            }
            None => break,
        }
    }
    current
}

/// Split a leading cast `(Type)` off a stream; returns the type tokens and the
/// operand stream. Token equivalent of `CastExpressionSyntax`.
fn split_cast(stream: &TokenStream) -> Option<(TokenStream, TokenStream)> {
    if stream.tokens.first().map(|t| t.text.as_str()) != Some("(") {
        return None;
    }
    let close = matching_close(stream, 0);
    if close >= stream.tokens.len() - 1 || stream.tokens.len() < 2 {
        return None;
    }
    // The token after the cast type must not be a binary operator (that would
    // be a parenthesized operand, not a cast). Coercion only ever builds
    // casts as `(T)operand` immediately followed by the operand, so a
    // following token starting the operand is required.
    let type_tokens = slice_stream(stream, 1, close);
    if type_tokens.tokens.is_empty() {
        return None;
    }
    let operand = slice_stream(stream, close + 1, stream.tokens.len());
    Some((type_tokens, operand))
}

fn cast_to_stream(type_tokens: &TokenStream, operand: TokenStream) -> TokenStream {
    // `SyntaxFactory.CastExpression(type, operand)`: `(T)operand`. The caller
    // passes the already-parenthesized/wrapped operand where C# writes
    // `Parenthesized(...)`.
    let operand = if needs_parens_as_cast_operand(&operand) {
        paren(operand)
    } else {
        operand
    };
    let mut result = ts(&["("]);
    extend_stream(&mut result, type_tokens.clone());
    result.token(")");
    extend_stream(&mut result, operand);
    result
}

/// Cast operand must be a unary/primary expression in C#: wrap depth-0
/// binary/conditional/assignment/type-test streams in parentheses.
/// (`(AudioManager.Effects)(inFemale ? a : b)`, not `(AudioManager.Effects)(inFemale) ? a : b`.)
fn needs_parens_as_cast_operand(stream: &TokenStream) -> bool {
    let toks = &stream.tokens;
    if toks.is_empty() {
        return false;
    }
    if toks[0].text == "(" {
        let mut depth = 0i32;
        for (index, token) in toks.iter().enumerate() {
            match token.text.as_str() {
                "(" => depth += 1,
                ")" => {
                    depth -= 1;
                    if depth == 0 {
                        if index == toks.len() - 1 {
                            return false;
                        }
                        break;
                    }
                }
                _ => {}
            }
        }
    }
    let mut depth = 0i32;
    for token in toks {
        let text = token.text.as_str();
        match text {
            "(" | "[" | "{" => depth += 1,
            ")" | "]" | "}" => depth -= 1,
            _ if depth == 0
                && matches!(
                    text,
                    "?"
                        | "??"
                        | "||"
                        | "&&"
                        | "|"
                        | "^"
                        | "&"
                        | "=="
                        | "!="
                        | "as"
                        | "is"
                        | "+"
                        | "-"
                        | "*"
                        | "/"
                        | "%"
                        | "<<"
                        | ">>"
                        | "="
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
                        | "=>"
                ) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn conditional(condition: TokenStream, when_true: &str, when_false: &str) -> TokenStream {
    let mut out = condition;
    out.token("?");
    out.token(when_true.to_string());
    out.token(":");
    out.token(when_false.to_string());
    out
}

fn default_of(target: &TypeConstraint) -> TokenStream {
    let mut out = ts(&["default"]);
    out.token("(");
    extend_stream(&mut out, CSharpTypeRenderer::render_storage(target));
    out.token(")");
    out
}

fn char_null_literal() -> TokenStream {
    ts(&["'\\0'"])
}

fn unchecked_cast(target_name: &str, expression: &TokenStream) -> TokenStream {
    // C# `SyntaxFactory.CheckedExpression(UncheckedExpression, CastExpression(ParseTypeName(target), Wrap(expression)))`.
    let mut out = ts(&["unchecked"]);
    out.token("(");
    let mut cast = ts(&["("]);
    extend_stream(&mut cast, token_stream_from_text(target_name));
    cast.token(")");
    extend_stream(&mut cast, CSharpCoercion::wrap(expression.clone()));
    extend_stream(&mut out, cast);
    out.token(")");
    out
}

// NOTE(port): C# has a single `ConstantOverflowsIntegralTarget(decimal, …)`;
// the Rust call sites feed it i128 constants, so only the i128 form below is
// kept (an earlier f64 duplicate was dead and buggy — deleted).

fn constant_overflows_integral_target_i128(value: i128, target_name: &str) -> bool {
    match target_name {
        "sbyte" => value < i8::MIN as i128 || value > i8::MAX as i128,
        "byte" => value < u8::MIN as i128 || value > u8::MAX as i128,
        "short" => value < i16::MIN as i128 || value > i16::MAX as i128,
        "ushort" => value < u16::MIN as i128 || value > u16::MAX as i128,
        "char" => value < u16::MIN as i128 || value > u16::MAX as i128,
        "int" => value < i32::MIN as i128 || value > i32::MAX as i128,
        "uint" => value < u32::MIN as i128 || value > u32::MAX as i128,
        "long" => value < i64::MIN as i128 || value > i64::MAX as i128,
        "ulong" => value < 0 || value > u64::MAX as i128,
        "nint" => value < i64::MIN as i128 || value > i64::MAX as i128,
        "nuint" => value < 0 || value > u64::MAX as i128,
        _ => false,
    }
}

/// `uint.MaxValue`-shaped member access: `(keyword, "MaxValue"|"MinValue")`
/// where the receiver is a predefined-type keyword token.
fn member_access_bound(stream: &TokenStream) -> Option<(String, String)> {
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    if texts.len() != 3 || texts[1] != "." {
        return None;
    }
    if !matches!(
        texts[0],
        "sbyte" | "byte" | "short" | "ushort" | "char" | "int" | "uint" | "long" | "ulong"
    ) {
        return None;
    }
    if !matches!(texts[2], "MaxValue" | "MinValue") {
        return None;
    }
    Some((texts[0].to_string(), texts[2].to_string()))
}

fn is_invocation_tail(stream: &TokenStream) -> bool {
    if stream.tokens.len() < 3 || stream.tokens.last().map(|t| t.text.as_str()) != Some(")") {
        return false;
    }
    let mut depth = 0i32;
    let mut open_at = None;
    for i in (0..stream.tokens.len()).rev() {
        match stream.tokens[i].text.as_str() {
            ")" => depth += 1,
            "(" => {
                depth -= 1;
                if depth == 0 {
                    open_at = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(open_at) = open_at else {
        return false;
    };
    open_at > 0
}

fn is_invocation_like_coercion(stream: &TokenStream) -> bool {
    is_invocation_tail(stream)
}

/// The invocation name (`IdentifierName` or the `Name` of a member access),
/// for `IsIntegerConversionName`.
fn invocation_name(stream: &TokenStream) -> Option<String> {
    if stream.tokens.len() < 3 || stream.tokens.last().map(|t| t.text.as_str()) != Some(")") {
        return None;
    }
    // Find the argument-list open.
    let mut depth = 0i32;
    let mut open_at = None;
    for i in (0..stream.tokens.len()).rev() {
        match stream.tokens[i].text.as_str() {
            ")" => depth += 1,
            "(" => {
                depth -= 1;
                if depth == 0 {
                    open_at = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    let open_at = open_at?;
    if open_at == 0 {
        return None;
    }
    // IdentifierName: single token before `(`.
    if open_at == 1 {
        return Some(stream.tokens[0].text.clone());
    }
    // Member access: `<receiver> . Name (`.
    if stream.tokens[open_at - 2].text == "." {
        return Some(stream.tokens[open_at - 1].text.clone());
    }
    None
}

fn is_unknown_intrinsic_call(stream: &TokenStream) -> bool {
    // `Il2CppIntrinsics.Unknown<…>(…)`.
    let texts: Vec<&str> = stream.tokens.iter().map(|t| t.text.as_str()).collect();
    texts.len() >= 4 && texts[0] == "Il2CppIntrinsics" && texts[1] == "." && texts[2] == "Unknown"
}

/// `Il2CppIntrinsics.ToPointer(value)` (C# lines 1362–1369).
fn il2cpp_to_pointer(value: TokenStream) -> TokenStream {
    let mut out = ts(&["Il2CppIntrinsics", ".", "ToPointer", "("]);
    extend_stream(&mut out, value);
    out.token(")");
    out
}

/// `Il2CppIntrinsics.FromPointer<T>((long)value)` (C# lines 1418–1433).
fn from_pointer_stream(target: &TypeConstraint, value: TokenStream) -> TokenStream {
    let mut out = ts(&["Il2CppIntrinsics", ".", "FromPointer"]);
    out.token("<");
    extend_stream(&mut out, CSharpTypeRenderer::render_storage(target));
    out.token(">");
    out.token("(");
    let mut cast = ts(&["(", "long", ")"]);
    extend_stream(&mut cast, value);
    extend_stream(&mut out, cast);
    out.token(")");
    out
}

/// `new <type> { field = value }` (C# lines 565–571 / 588–594).
fn object_creation_with_initializer(
    target: &TypeConstraint,
    field_name: &str,
    value: TokenStream,
) -> TokenStream {
    let mut out = ts(&["new"]);
    extend_stream(&mut out, CSharpTypeRenderer::render_storage(target));
    out.token("{");
    out.token(field_name.to_string());
    out.token("=");
    extend_stream(&mut out, value);
    out.token("}");
    out
}

// ---------------------------------------------------------------------------
// Token-kind predicates (C# `is XxxExpressionSyntax` / `.IsKind(...)`).
// ---------------------------------------------------------------------------

fn is_identifier_name(stream: &TokenStream) -> bool {
    stream.tokens.len() == 1 && !is_operator_token(&stream.tokens[0].text)
}

fn is_identifier_or_member_access(stream: &TokenStream) -> bool {
    if is_identifier_name(stream) {
        return true;
    }
    if stream.tokens.len() == 1 {
        return false;
    }
    // Member access: a depth-0 `.` and no other top-level operator before it.
    top_level_index(stream, &["."]).is_some()
        && top_level_index(
            stream,
            &[
                "?", ":", "==", "!=", "<", ">", "<=", ">=", "&&", "||", "+", "-", "*", "/", "%",
                "=", "+=", "-=", "*=", "/=",
            ],
        )
        .is_none()
}

fn is_literal(stream: &TokenStream) -> bool {
    stream.tokens.len() == 1 && numeric_or_keyword_literal(&stream.tokens[0].text)
}

fn numeric_or_keyword_literal(text: &str) -> bool {
    !text.is_empty()
        && (text.chars().next().is_some_and(|c| c.is_ascii_digit())
            || text.starts_with('"')
            || text.starts_with('\'')
            || matches!(text, "true" | "false" | "default" | "null"))
}

fn is_operator_token(text: &str) -> bool {
    matches!(
        text,
        "(" | ")"
            | "["
            | "]"
            | "{"
            | "}"
            | ","
            | "."
            | "?"
            | ":"
            | ";"
            | "="
            | "+"
            | "-"
            | "*"
            | "/"
            | "%"
            | "<"
            | ">"
            | "!"
            | "&"
            | "|"
            | "^"
            | "~"
            | "=="
            | "!="
            | "<="
            | ">="
            | "&&"
            | "||"
            | "=>"
    )
}

fn is_this_expression(stream: &TokenStream) -> bool {
    stream.tokens.len() == 1 && stream.tokens[0].text == "this"
}

fn is_null_literal(stream: &TokenStream) -> bool {
    let inner = unwrap(stream);
    inner.tokens.len() == 1 && inner.tokens[0].text == "null"
}

fn is_default_expression(stream: &TokenStream) -> bool {
    let inner = unwrap(stream);
    // `default(T)` (with a type) or the bare `default` literal.
    if inner.tokens.len() == 1 && inner.tokens[0].text == "default" {
        return true;
    }
    inner.tokens.first().map(|t| t.text.as_str()) == Some("default")
        && inner.tokens.get(1).map(|t| t.text.as_str()) == Some("(")
}

fn is_object_creation(stream: &TokenStream) -> bool {
    stream.tokens.first().map(|t| t.text.as_str()) == Some("new")
}

fn object_creation_arguments(stream: &TokenStream) -> TokenStream {
    // Everything from the first `(` (type-argument-list aware enough for the
    // shapes this arm sees: `new T[<…>](…)` / `new T(…)`), else empty.
    let mut paren_depth = 0i32;
    let mut bracket_depth = 0i32;
    let mut angle_depth = 0i32;
    for (i, token) in stream.tokens.iter().enumerate() {
        match token.text.as_str() {
            "<" => angle_depth += 1,
            ">" => angle_depth -= 1,
            "[" => bracket_depth += 1,
            "]" => bracket_depth -= 1,
            "(" if paren_depth == 0 && bracket_depth == 0 && angle_depth == 0 => {
                return slice_stream(stream, i, stream.tokens.len());
            }
            "(" => paren_depth += 1,
            ")" => paren_depth -= 1,
            _ => {}
        }
    }
    TokenStream::new()
}

fn is_object_cast(stream: &TokenStream) -> bool {
    // `(object)operand` — C# `CastExpressionSyntax { Type: PredefinedTypeSyntax { Keyword: ObjectKeyword } }`.
    if stream.tokens.len() < 4
        || stream.tokens[0].text != "("
        || stream.tokens[1].text != "object"
        || stream.tokens[2].text != ")"
    {
        return false;
    }
    true
}

fn is_typeof(stream: &TokenStream) -> bool {
    stream.tokens.first().map(|t| t.text.as_str()) == Some("typeof")
        && stream.tokens.get(1).map(|t| t.text.as_str()) == Some("(")
}

/// C# `IsZeroLiteral` (lines 1638–1679): parentheses, the `default`/`null`
/// literals, numeric zero tokens, `default(numeric)`, and casts thereof.
/// Float zero is bit-exact `+0.0` (`-0.0` does not count) — the token text is
/// parsed back, so `0f`/`0.0`/`0e0` all read as `+0.0` and `-0.0` (a `-`
/// prefix token) does not.
fn is_zero_literal(expression: &TokenStream) -> bool {
    let mut current = expression.clone();
    loop {
        if is_parenthesized(&current) && current.tokens.len() >= 2 {
            current = slice_stream(&current, 1, current.tokens.len() - 1);
            continue;
        }
        break;
    }
    if current.tokens.len() == 1 {
        let text = current.tokens[0].text.as_str();
        if matches!(text, "default" | "null") {
            return true;
        }
        return is_zero_numeric_token(text);
    }
    if is_default_expression(&current) {
        // `default(T)` with a numeric type name.
        let type_text = concat_text(&slice_stream(
            &current,
            2,
            current.tokens.len().saturating_sub(1),
        ));
        return CSharpCoercion::is_numeric_name(type_text.trim());
    }
    if let Some((_, operand)) = split_cast(&current) {
        return is_zero_literal(&operand);
    }
    false
}

fn is_zero_numeric_token(text: &str) -> bool {
    // Strip a trailing integer/float suffix, then test zero (bit-exact for
    // floats: the parsed value must be +0.0, never -0.0).
    let parsed = parse_numeric_token(text);
    match parsed {
        Some(NumericValue::Int(value)) => value == 0,
        Some(NumericValue::Float(value)) => value.is_sign_positive() && value == 0.0,
        None => false,
    }
}

enum NumericValue {
    Int(i128),
    Float(f64),
}

fn parse_numeric_token(text: &str) -> Option<NumericValue> {
    let trimmed = text.trim().replace('_', "");
    let lower = trimmed.to_ascii_lowercase();
    // Hex / binary.
    if let Some(hex) = lower.strip_prefix("0x") {
        let digits = strip_int_suffix(hex);
        return i128::from_str_radix(digits, 16).ok().map(NumericValue::Int);
    }
    if let Some(bin) = lower.strip_prefix("0b") {
        let digits = strip_int_suffix(bin);
        return i128::from_str_radix(digits, 2).ok().map(NumericValue::Int);
    }
    if let Some(oct) = lower.strip_prefix("0o") {
        let digits = strip_int_suffix(oct);
        return i128::from_str_radix(digits, 8).ok().map(NumericValue::Int);
    }
    // Float if it carries a fraction/exponent or an f/d suffix on a
    // digits-only body (`0f` reads as float zero in C# literal typing here:
    // `Token.Value` is `float`, and the C# arm tests its bits — 0f is +0.0).
    if lower.contains('.') || lower.contains('e') {
        let body = lower.trim_end_matches(['f', 'd', 'm']);
        return body.parse::<f64>().ok().map(NumericValue::Float);
    }
    let digits = strip_int_suffix(&lower);
    if let Ok(value) = digits.parse::<i128>() {
        // `…f` on an integer body is a float literal in C# (`0f`).
        if lower.ends_with('f') || lower.ends_with('d') {
            return Some(NumericValue::Float(value as f64));
        }
        return Some(NumericValue::Int(value));
    }
    None
}

fn strip_int_suffix(text: &str) -> &str {
    let mut end = text.len();
    let bytes = text.as_bytes();
    while end > 0 && matches!(bytes[end - 1], b'u' | b'U' | b'l' | b'L') {
        end -= 1;
    }
    &text[..end]
}

/// C# `IsIntegerLiteral(expression, expected)` over tokens: parentheses
/// unwrapped, a single numeric token whose integer value equals `expected`.
fn is_integer_literal(expression: &TokenStream, expected: i64) -> bool {
    let inner = unwrap(expression);
    if inner.tokens.len() != 1 {
        return false;
    }
    match parse_numeric_token(&inner.tokens[0].text) {
        Some(NumericValue::Int(value)) => value == expected as i128,
        Some(NumericValue::Float(value)) => value == expected as f64 && value.fract() == 0.0,
        None => false,
    }
}
