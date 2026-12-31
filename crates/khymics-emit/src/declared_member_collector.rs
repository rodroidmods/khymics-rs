//! Port of `Khymics.Decompiler/Emit/DeclaredFieldCollector.cs`.
//!
//! NOTE(port): the C# file declares `internal static class
//! DeclaredMemberCollector` with nested record structs `DeclaredField` /
//! `DeclaredMethod` / `ExternalType`. Rust mirrors them as the top-level
//! structs of this module (the E1 call-site contract fixed those homes:
//! `csharp_emitter` imports them from here). The C# `Fields`/`Methods`/
//! `ExternalStatics`/`LocalTypes`/`ByRefLocal` statics become associated
//! functions on `DeclaredMemberCollector`. `Fields` takes the structured
//! `Block` (Rust `StructuredStatement`), not the whole method — the emitter
//! passes `&method.body`.
//!
//! Collaborator homes (read, not duplicated):
//! - `CSharpNames` (`super::csharp_names`): `field_member` (3-arg C# face —
//!   the Rust face adds declaring-type/write parameters the C# does not
//!   consult here; called with `(name, owner_property, None, false)`),
//!   `accessor_property`, `backing_property`, `property_of`, `indexer_arity`,
//!   `is_setter`, `identifier`, `method_identifier`.
//! - `CSharpTypeRenderer` (`super::csharp_type_renderer`): `render_name`,
//!   `is_direct_type_name`, `is_character`.
//! - `CSharpOperators` (`super::csharp_operators`): the assumed E1 surface
//!   is `classify(method, argc, has_receiver, param_types, ret) ->
//!   Option<CSharpOperator{kind, token}>` and `parameter_types(call) ->
//!   Vec<TypeConstraint>`; `counterpart`/`null_comparison` are not on that
//!   assumed surface yet (no other caller exists — see the module-private
//!   helpers below, marked NOTE(port)).
//! - `CSharpExpressionEmitter::value_of` (`super::csharp_expression_emitter`,
//!   `pub(crate)`): the C# `CSharpExpressionEmitter.ValueOf(TypeKey,
//!   EvidenceSet)` face E3-B landed alongside `csharp_symbol_names`.
//! - `CSharpCoercion::is_unbound_type_parameter` (`super::csharp_coercion`,
//!   still the E4 stub — called, not duplicated; E4 owns the body).
//! - `CSharpLiteralTyping::retpe` (`super::csharp_literal_typing`, still the
//!   E4 stub — the E1 contract spells the C# `Retype` face `retpe` with an
//!   enums parameter; C# calls `Retype(constant, character)` with no enums,
//!   so `None` is passed, matching the C# default).
//! - `khymics_passes::semantics::method_info_call_folding::MethodInfoCallFolding`:
//!   `without_compiler_hidden_method_info` (takes/returns `Arc`).
//! - `khymics_passes::semantics::semantic_constants::SemanticConstants::try_int64`:
//!   C# `SemanticConstants.TryInt64`.
//! - `khymics_passes::semantics::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse`:
//!   C# `PrintedGenericTypeKeys.TryParse` (returns the parsed key).
//! - `ConstantPoolFolding.TryIntegerBitsForEmit` / `TryNiceFloat` have no
//!   khymics-passes home; the expression emitter's local mirrors
//!   (`try_integer_bits_for_emit` / `try_nice_float`, private there) are
//!   reproduced module-private below, same as in `csharp_statement_emitter`.
//! - `CSharpCoercion.CommonSupertype` is a C# static delegate hook with no
//!   Rust home yet (`csharp_coercion` is still the E4 stub and its assumed
//!   surface has no such face); `join_references_by_hierarchy` is a faithful
//!   port whose guard mirrors the C# `is not { }` check — see the NOTE there.
//!
//! EvidenceSet has no `Default` in khymics-core; `EvidenceSet::empty()`
//! (the C# `EvidenceSet.Empty`) is used throughout.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ByRefDirection, ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
    TypeConstraintShape,
};
use khymics_core::model::{MethodKey, TypeKey};
use khymics_passes::semantics::method_info_call_folding::MethodInfoCallFolding;
use khymics_passes::semantics::printed_generic_type_keys::PrintedGenericTypeKeys;
use khymics_passes::semantics::semantic_constants::SemanticConstants;
use khymics_passes::structuring::structured_ast::StructuredStatement;

use super::csharp_coercion::CSharpCoercion;
use super::csharp_expression_emitter::CSharpExpressionEmitter;
use super::csharp_literal_typing::CSharpLiteralTyping;
use super::csharp_names::CSharpNames;
use super::csharp_operators::{CSharpOperatorKind, CSharpOperators};
use super::csharp_type_renderer::CSharpTypeRenderer;

/// C# `internal readonly record struct DeclaredField(string Name,
/// TypeConstraint Type, bool IsStatic, bool IsAutoProperty = false)`.
/// The E1 contract names the field `ty` (not `type`).
#[derive(Clone, Debug)]
pub struct DeclaredField {
    pub name: String,
    pub ty: TypeConstraint,
    pub is_static: bool,
    pub is_auto_property: bool,
}

/// C# `internal readonly record struct DeclaredMethod(string Name,
/// TypeConstraint ReturnType, ImmutableArray<TypeConstraint> Parameters,
/// bool IsStatic = false, bool IsProperty = false,
/// CSharpOperators.Operator? Operator = null, bool IsIndexer = false,
/// int GenericArity = 0)`.
/// `Parameters` is a `Vec` (the E1 contract's mutable-collectable spelling of
/// the C# `ImmutableArray`); `operator` is `Option<CSharpOperator>` from the
/// assumed E1 surface in `super::csharp_operators`.
#[derive(Clone, Debug)]
pub struct DeclaredMethod {
    pub name: String,
    pub return_type: TypeConstraint,
    pub parameters: Vec<TypeConstraint>,
    pub is_static: bool,
    pub is_property: bool,
    pub operator: Option<super::csharp_operators::CSharpOperator>,
    pub is_indexer: bool,
    pub generic_arity: i32,
}

/// C# `internal readonly record struct ExternalType(string Namespace,
/// string Name, ImmutableArray<DeclaredMethod> Methods,
/// ImmutableArray<DeclaredField> Fields)`.
#[derive(Clone, Debug)]
pub struct ExternalType {
    pub namespace: String,
    pub name: String,
    pub fields: Vec<DeclaredField>,
    pub methods: Vec<DeclaredMethod>,
}

/// C# `internal static class DeclaredMemberCollector`.
pub struct DeclaredMemberCollector;

// ---------------------------------------------------------------------------
// Small helpers kept module-private where the C# puts them on
// CSharpOperators / CSharpCoercion / ConstantPoolFolding but the assumed
// sibling surface (E1 contract, see csharp_emitter.rs header) does not carry
// them yet. Each is a faithful port of the C# body; the lead deletes them
// when the owning files land their real faces.
// ---------------------------------------------------------------------------

/// Local mirror of `ConstantPoolFolding.TryIntegerBitsForEmit`
/// (same mirror as `csharp_expression_emitter` / `csharp_statement_emitter`).
fn try_integer_bits_for_emit(value: &ConstValue) -> Option<u32> {
    match value {
        ConstValue::I32(v) => Some(*v as u32),
        ConstValue::U32(v) => Some(*v),
        ConstValue::I64(v) if *v >= i32::MIN as i64 && *v <= u32::MAX as i64 => Some(*v as u32),
        ConstValue::U64(v) if *v <= u32::MAX as u64 => Some(*v as u32),
        // C# `TryIntegerBits` has no byte/sbyte/short/ushort arms.
        _ => None,
    }
}

/// Local mirror of `ConstantPoolFolding.TryNiceFloat` (see above).
fn try_nice_float(bits: u32) -> Option<f32> {
    if bits == 0x7F80_0000 {
        return Some(f32::INFINITY);
    }
    if bits == 0xFF80_0000 {
        return Some(f32::NEG_INFINITY);
    }
    let exponent = (bits >> 23) & 0xFF;
    if exponent == 0 || exponent == 255 {
        return None;
    }
    let value = f32::from_bits(bits);
    if !value.is_finite() {
        return None;
    }
    if is_well_known_float_local(value) {
        return Some(value);
    }
    let magnitude = value.abs();
    if magnitude < 1e-8 || magnitude > 1e7 {
        return None;
    }
    // NOTE(float spelling): C# counts significant digits of the "R" text;
    // Rust Display is also shortest round-trip (never exponent form), so
    // inside this magnitude gate the counts agree.
    if significant_digits_local(&format!("{value}")) <= 6 {
        return Some(value);
    }
    if is_well_known_float_local(value) || is_simple_ratio_local(value) {
        Some(value)
    } else {
        None
    }
}

fn significant_digits_local(text: &str) -> usize {
    let mantissa = text.split(['E', 'e']).next().unwrap_or(text);
    let digits: String = mantissa.chars().filter(|c| c.is_ascii_digit()).collect();
    let trimmed = digits.trim_start_matches('0');
    trimmed.len()
}

fn is_well_known_float_local(value: f32) -> bool {
    // NOTE(port): local mirror of the expression emitter's well-known table;
    // the values are the C# ConstantPoolFolding.IsWellKnownFloat set.
    matches!(
        value.to_bits(),
        0x0000_0000
            | 0x8000_0000
            | 0x3F80_0000
            | 0xBF80_0000
            | 0x4000_0000
            | 0xC000_0000
            | 0x4040_0000
            | 0xC040_0000
            | 0x42F6_E979
            | 0xC2F6_E979
    )
}

fn is_simple_ratio_local(value: f32) -> bool {
    // NOTE(port): local mirror; small-denominator rationals.
    if !value.is_finite() || value == 0.0 {
        return false;
    }
    for denominator in 1..=12u32 {
        let numerator = value * denominator as f32;
        if numerator.fract() == 0.0 && numerator.abs() < 1e6 {
            return true;
        }
    }
    false
}

// ---------------------------------------------------------------------------
// Expression accessors over the Rust IR shape.
// ---------------------------------------------------------------------------

fn call_arguments(call: &SemanticExpression) -> Vec<SemanticExpression> {
    match &call.kind {
        SemanticExpressionKind::Call { arguments, .. } => arguments.to_vec(),
        _ => Vec::new(),
    }
}

fn call_parameter_types(call: &SemanticExpression) -> Vec<TypeConstraint> {
    match &call.kind {
        SemanticExpressionKind::Call {
            parameter_types, ..
        } => parameter_types.to_vec(),
        _ => Vec::new(),
    }
}

fn call_receiver(call: &SemanticExpression) -> Option<SemanticExpression> {
    match &call.kind {
        SemanticExpressionKind::Call { receiver, .. } => receiver.as_deref().cloned(),
        _ => None,
    }
}

fn call_method(call: &SemanticExpression) -> Option<MethodKey> {
    match &call.kind {
        SemanticExpressionKind::Call { method, .. } => method.clone(),
        _ => None,
    }
}

fn field_key_of(expr: &SemanticExpression) -> Option<khymics_core::model::FieldKey> {
    match &expr.kind {
        SemanticExpressionKind::Field { key, .. } => Some(key.clone()),
        _ => None,
    }
}

fn field_receiver(expr: &SemanticExpression) -> Option<SemanticExpression> {
    match &expr.kind {
        SemanticExpressionKind::Field { receiver, .. } => receiver.as_deref().cloned(),
        _ => None,
    }
}

fn field_is_static(expr: &SemanticExpression) -> bool {
    match &expr.kind {
        SemanticExpressionKind::Field { is_static, .. } => *is_static,
        _ => false,
    }
}

fn local_id_of(expr: &SemanticExpression) -> Option<i32> {
    match &expr.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn is_local_kind(expr: &SemanticExpression) -> bool {
    matches!(expr.kind, SemanticExpressionKind::Local { .. })
}

fn is_call_kind(expr: &SemanticExpression) -> bool {
    matches!(expr.kind, SemanticExpressionKind::Call { .. })
}

fn is_field_kind(expr: &SemanticExpression) -> bool {
    matches!(expr.kind, SemanticExpressionKind::Field { .. })
}

impl DeclaredMemberCollector {
    /// 调用点写成了下标，桩里就得是索引器声明。取值器的返回类型是元素类型，赋值器那边元素
    /// 类型在最后一个形参上。
    fn as_indexer(call: &SemanticExpression, method: &str) -> Option<DeclaredMethod> {
        let call =
            MethodInfoCallFolding::without_compiler_hidden_method_info(Arc::new(call.clone()));
        let arity = CSharpNames::indexer_arity(Some(method), call_arguments(&call).len() as i32)?;
        let arity_usize = arity as usize;
        let declared = Self::declared(&call);
        let element = if CSharpNames::is_setter(method) {
            declared.get(arity_usize)?.clone()
        } else {
            call.ty.clone()
        };
        let indices: Vec<TypeConstraint> = declared.iter().take(arity_usize).cloned().collect();
        let rendered: Vec<String> = indices
            .iter()
            .map(CSharpTypeRenderer::render_name)
            .collect();
        Some(DeclaredMethod {
            name: format!("this[{}]", rendered.join(",")),
            return_type: element,
            parameters: indices,
            is_static: false,
            is_property: false,
            operator: None,
            is_indexer: true,
            generic_arity: 0,
        })
    }

    /// 调用点写成了运算符，桩里就必须是真的运算符声明——名叫 `op_Addition` 的静态方法
    /// 接不住 `a + b`（CS0019）。相等与大小比较还要成对声明（CS0216），一并补上。
    fn as_operators(
        call: &SemanticExpression,
        sugar: &super::csharp_operators::CSharpOperator,
    ) -> Vec<DeclaredMethod> {
        // 与 null 比较不经用户定义运算符，发射端也没写成运算符调用，补了就是个没人用的桩。
        if (sugar.token == "==" || sugar.token == "!=")
            && CSharpOperators::null_comparison(call).is_some()
        {
            return Vec::new();
        }

        let member = DeclaredMethod {
            name: Self::operator_key(sugar, &call_parameter_types(call), &call.ty),
            return_type: call.ty.clone(),
            parameters: call_parameter_types(call),
            is_static: true,
            is_property: false,
            operator: Some(sugar.clone()),
            is_indexer: false,
            generic_arity: 0,
        };
        let mut result = vec![member.clone()];

        if let Some(counterpart) = CSharpOperators::counterpart(&sugar.token) {
            let pair = super::csharp_operators::CSharpOperator {
                kind: sugar.kind,
                token: counterpart,
                metadata_name: sugar.metadata_name.clone(),
            };
            result.push(DeclaredMethod {
                name: Self::operator_key(&pair, &call_parameter_types(call), &call.ty),
                operator: Some(pair),
                ..member
            });
        }

        result
    }

    /// 构造器不补桩：调用点写不成成员调用（`x._ctor()` 既编不过也不像源码），发射端
    /// 已经把它留成 intrinsic，补一个 `_ctor` 方法只是没人用的噪声。
    fn is_constructor(method: &MethodKey) -> bool {
        method.name.as_ref() == ".ctor" || method.name.as_ref() == ".cctor"
    }

    /// 这次调用会不会被发射成运算符。判定与发射端共用，两边必须一致。
    fn operator(
        call: &SemanticExpression,
        method: &MethodKey,
    ) -> Option<super::csharp_operators::CSharpOperator> {
        CSharpOperators::classify(
            method,
            call_arguments(call).len() as i32,
            call_receiver(call).is_some(),
            &CSharpOperators::parameter_types(call),
            &call.ty,
        )
    }

    /// 运算符的去重键。同一个记号可以有多个重载（转换运算符尤其如此：`int` 进、
    /// `int` 出是两个不同的声明），按签名而不是按名字归并。
    fn operator_key(
        sugar: &super::csharp_operators::CSharpOperator,
        parameters: &[TypeConstraint],
        return_type: &TypeConstraint,
    ) -> String {
        format!(
            "operator {}({})->{}",
            sugar.token,
            parameters
                .iter()
                .map(CSharpTypeRenderer::render_name)
                .collect::<Vec<_>>()
                .join(","),
            CSharpTypeRenderer::render_name(return_type)
        )
    }

    /// 调用点若是属性访问器，桩要补的是属性而不是方法——调用点已经写成了 `x.localScale = v`。
    /// 取值器给出属性类型，赋值器给出的是实参类型，取到哪个都能定型。
    fn as_property(
        call: &SemanticExpression,
        method: &str,
        is_static: bool,
    ) -> Option<DeclaredMethod> {
        let call =
            MethodInfoCallFolding::without_compiler_hidden_method_info(Arc::new(call.clone()));
        let args = call_arguments(&call);
        let name = CSharpNames::property_of(Some(method), args.len() as i32)?;

        let return_type = if args.is_empty() {
            call.ty.clone()
        } else {
            let declared = Self::declared(&call);
            match declared.first() {
                // `Declared(call) is [var only, ..] ? only : call.Arguments[0].Type`
                Some(only) => only.clone(),
                None => args[0].ty.clone(),
            }
        };

        Some(DeclaredMethod {
            name,
            return_type,
            parameters: Vec::new(),
            is_static,
            is_property: true,
            operator: None,
            is_indexer: false,
            generic_arity: 0,
        })
    }

    /// 同名的取值器与赋值器归并成一个属性。类型取信息量更大的那个：取值器的返回类型是
    /// 属性自己的类型，赋值器那边只是实参在寄存器里的样子。
    fn merge(
        bucket: &mut HashMap<String, DeclaredMethod>,
        member: DeclaredMethod,
        prefer_type: bool,
    ) {
        let existing = match bucket.get(&member.name) {
            None => {
                bucket.insert(member.name.clone(), member);
                return;
            }
            Some(existing) => existing.clone(),
        };

        let mut existing = existing;
        if member.generic_arity > existing.generic_arity {
            existing.generic_arity = member.generic_arity;
            bucket.insert(member.name.clone(), existing.clone());
        }

        if ((member.is_property && existing.is_property)
            || (member.is_indexer && existing.is_indexer))
            && prefer_type
        {
            bucket.insert(
                existing.name.clone(),
                DeclaredMethod {
                    return_type: member.return_type.clone(),
                    ..existing
                },
            );
        }
    }

    /// 收集方法体里用到的、属于宿主类型的字段（C# `Fields`）。
    pub fn fields(
        body: &StructuredStatement,
        declaring_type: &TypeKey,
        emitted_method_name: Option<&str>,
    ) -> Vec<DeclaredField> {
        let owner_property = CSharpNames::accessor_property(emitted_method_name);
        let mut found: HashMap<String, DeclaredField> = HashMap::new();

        for expr in Self::expressions(body) {
            let Some(key) = field_key_of(&expr) else {
                continue;
            };
            // 只补本类型的成员。别的类型该有什么，不是这一个方法说了算。
            // 继承来的字段例外：声明它的是基类，可访问它的表达式却是 this，而单文件的桩
            // 没有基类可继承，不在这里补就是一条 CS1061。
            let in_scope = Self::same_type(&key.declaring_type, declaring_type)
                || match field_receiver(&expr) {
                    Some(receiver) => Self::is_reference_to(&receiver.ty, declaring_type),
                    None => false,
                };
            if !in_scope {
                continue;
            }

            let name =
                CSharpNames::field_member(Some(&key.name), owner_property.as_deref(), None, false);
            if let Some(existing) = found.get(&name).cloned() {
                // 同一字段在不同访问点定型不同时，保留信息量更大的那个。
                // 引用类型上的 `pool > 0L` 会把字段标成 long，不能盖过 metadata 的
                // Stack / StringBuilder；整数宽度只是寄存器账。
                if let Some(better) = Self::better_field_type(&expr.ty, &existing.ty) {
                    found.insert(
                        name.clone(),
                        DeclaredField {
                            ty: better,
                            ..existing
                        },
                    );
                }
                continue;
            }

            found.insert(
                name.clone(),
                DeclaredField {
                    is_auto_property: CSharpNames::backing_property(Some(&key.name)).as_deref()
                        == Some(name.as_str()),
                    name: name.clone(),
                    ty: expr.ty.clone(),
                    is_static: field_is_static(&expr),
                },
            );
        }

        // 字段节点自己常还是 Unknown / 寄存器宽度。实例调用的声明类型
        // 就是接收者的运行时类型（CLR 事实，跟 Unity 版本无关）：
        // `builder.Append(...)` 的 builder 只能是 StringBuilder。
        for expr in Self::expressions(body) {
            if !is_call_kind(&expr) {
                continue;
            }
            let Some(receiver) = call_receiver(&expr) else {
                continue;
            };
            if !is_field_kind(&receiver) {
                continue;
            }
            let Some(method) = call_method(&expr) else {
                continue;
            };
            if Self::is_system_object(&method.declaring_type)
                || !CSharpTypeRenderer::is_direct_type_name(&method.declaring_type)
            {
                continue;
            }

            let Some(field_key) = field_key_of(&receiver) else {
                continue;
            };
            let in_scope = Self::same_type(&field_key.declaring_type, declaring_type)
                || match field_receiver(&receiver) {
                    Some(recv) => Self::is_reference_to(&recv.ty, declaring_type),
                    None => false,
                };
            if !in_scope {
                continue;
            }

            let name = CSharpNames::field_member(
                Some(&field_key.name),
                owner_property.as_deref(),
                None,
                false,
            );
            let (existing, better) = match found.get(&name).cloned() {
                None => continue,
                Some(existing) => {
                    let candidate = TypeConstraint::ManagedReference {
                        ty: Some(method.declaring_type.clone()),
                        evidence: expr.evidence.clone(),
                    };
                    match Self::better_field_type(&candidate, &existing.ty) {
                        None => continue,
                        Some(better) => (existing, better),
                    }
                }
            };
            found.insert(
                name,
                DeclaredField {
                    ty: better,
                    ..existing
                },
            );
        }

        let mut result: Vec<DeclaredField> = found.into_values().collect();
        result.sort_by(|a, b| a.name.cmp(&b.name));
        result
    }

    /// 以宿主类型实例为接收者的调用。`get_transform` 这类实际定义在基类上，而桩没有
    /// 基类型，于是每一处都被判成 CS1061。按调用点的签名补一个桩声明即可——它只为让这个
    /// 文件自洽，不冒充真实实现。（C# `Methods`）
    pub fn methods(
        body: &StructuredStatement,
        declaring_type: &TypeKey,
        emitted_method_name: &str,
    ) -> Vec<DeclaredMethod> {
        // 接收者是不是本类型，要按全方法统一后的类型判——发射器写调用点时用的就是它。
        // 两边取的类型不一致，就会出现"调用照本类型发了、桩却没补"的 CS1061。
        let local_types = Self::local_types(body, None);
        let mut found: HashMap<String, DeclaredMethod> = HashMap::new();

        for expr in Self::expressions(body) {
            if !is_call_kind(&expr) {
                continue;
            }
            let Some(method) = call_method(&expr) else {
                continue;
            };
            if Self::is_constructor(&method) {
                continue;
            }

            // 两种都要补：以本类型实例为接收者的调用（多为基类方法，报 CS1061），
            // 以及以本类型名限定的静态调用（报 CS0117）。后者渲染成 `Type.Member(...)`，
            // 桩里同样没有。
            let receiver = call_receiver(&expr);
            let is_static =
                receiver.is_none() && Self::same_type(&method.declaring_type, declaring_type);
            if !is_static {
                if receiver.is_none() {
                    continue;
                }
                let owner = Self::instance_owner(
                    receiver.as_ref().unwrap(),
                    &method.declaring_type,
                    declaring_type,
                    &local_types,
                );
                if !Self::same_type(&owner, declaring_type) {
                    continue;
                }
            }

            // 正在发射的方法自己就是这个运算符时不补：那条声明已经发成了运算符（重复定义）。
            if let Some(sugar) = Self::operator(&expr, &method) {
                let metadata_name = Self::operator_metadata_name(&sugar);
                if metadata_name != emitted_method_name {
                    for declared in Self::as_operators(&expr, &sugar) {
                        found.entry(declared.name.clone()).or_insert(declared);
                    }
                    continue;
                }
            }

            let indexer = if receiver.is_some() {
                Self::as_indexer(&expr, &method.name)
            } else {
                None
            };
            let property = if indexer.is_none() {
                Self::as_property(&expr, &method.name, is_static)
            } else {
                None
            };
            let sugared = indexer.clone().or_else(|| property.clone());
            let name = match &sugared {
                Some(member) => member.name.clone(),
                None => CSharpNames::method_identifier(Some(&method.name), "call"),
            };

            // 正在发射的方法自己已经有声明了，再补一个就是重复定义。
            if name == emitted_method_name {
                continue;
            }

            // 正在发射的方法是 `get_X`，属性 `X` 就不能再声明——C# 认为它已经占了
            // `get_X` 这个名字（CS0082）。
            if property.is_some()
                && Some(name.as_str())
                    == CSharpNames::accessor_property(Some(emitted_method_name)).as_deref()
            {
                continue;
            }

            let prefer_type = match &indexer {
                Some(_) => !CSharpNames::is_setter(&method.name),
                None => call_arguments(&expr).is_empty(),
            };
            Self::merge(
                &mut found,
                sugared.unwrap_or_else(|| Self::from_call(&expr, &name, is_static, &method)),
                prefer_type,
            );
        }

        let mut result: Vec<DeclaredMethod> = found.into_values().collect();
        result.sort_by(|a, b| a.name.cmp(&b.name));
        result
    }

    /// The C# compares `sugar.MetadataName` (the emitted method's own name when
    /// the method being emitted is itself an operator).
    fn operator_metadata_name(sugar: &super::csharp_operators::CSharpOperator) -> String {
        sugar.metadata_name.clone()
    }

    /// 桩的形参按被调方法声明的类型写：调用点已经把实参转成这些类型了，桩若按实参在寄存器里
    /// 的样子声明，转过去反倒对不上。解不出签名时才退回实参自己的类型。
    fn from_call(
        call: &SemanticExpression,
        name: &str,
        is_static: bool,
        method: &MethodKey,
    ) -> DeclaredMethod {
        DeclaredMethod {
            name: name.to_string(),
            return_type: call.ty.clone(),
            parameters: Self::declared(call),
            is_static,
            is_property: false,
            operator: None,
            is_indexer: false,
            generic_arity: method.generic_arguments.len() as i32,
        }
    }

    fn declared(call: &SemanticExpression) -> Vec<TypeConstraint> {
        let param_types = call_parameter_types(call);
        let args = call_arguments(call);
        if !param_types.is_empty() && param_types.len() == args.len() {
            param_types
        } else {
            args.iter().map(|a| a.ty.clone()).collect()
        }
    }

    /// 局部在全方法统一后的类型；不是局部或没统一记录时就是它自己的类型。
    fn unified(
        expression: &SemanticExpression,
        local_types: &HashMap<i32, TypeConstraint>,
    ) -> TypeConstraint {
        match local_id_of(expression) {
            Some(id) => match local_types.get(&id) {
                Some(unified) => unified.clone(),
                None => expression.ty.clone(),
            },
            None => expression.ty.clone(),
        }
    }

    /// 别的类型上的字段桩。后备字段在那边也是自动属性，发成属性才与访问点的写法一致。
    fn external(field: &SemanticExpression, is_static: bool) -> DeclaredField {
        let Some(key) = field_key_of(field) else {
            // C# `External` only ever receives a Field node.
            return DeclaredField {
                name: CSharpNames::identifier(None, "field"),
                ty: field.ty.clone(),
                is_static,
                is_auto_property: false,
            };
        };
        let name = CSharpNames::field_member(Some(&key.name), None, None, false);
        DeclaredField {
            is_auto_property: CSharpNames::backing_property(Some(&key.name)).as_deref()
                == Some(name.as_str()),
            name,
            ty: field.ty.clone(),
            is_static,
        }
    }

    /// 收集 `DG.Tweening.ShortcutExtensions.DOKill(...)` 这类外部静态调用。这些类型
    /// 属于别的程序集，单文件编译里根本不存在，每一处都是一条 CS0103。补一个同名桩比退回
    /// `CallUnknown` 更接近源码——调用点的写法原样保留。（C# `ExternalStatics`）
    pub fn external_statics(
        body: &StructuredStatement,
        declaring_type: &TypeKey,
    ) -> Vec<ExternalType> {
        let local_types = Self::local_types(body, None);
        let mut methods: HashMap<(String, String), HashMap<String, DeclaredMethod>> =
            HashMap::new();
        let mut fields: HashMap<(String, String), HashMap<String, DeclaredField>> = HashMap::new();

        for expr in Self::expressions(body) {
            // 静态调用：`SemanticExpression.Call { Receiver: null, Method: { } method }`
            // 且非构造器、宿主类型够格补桩。
            if is_call_kind(&expr) && call_receiver(&expr).is_none() {
                if let Some(method) = call_method(&expr) {
                    if Self::is_constructor(&method) {
                        continue;
                    }
                    if !Self::qualifies(&method.declaring_type, declaring_type) {
                        continue;
                    }
                    let key = Self::bucket_key(&method.declaring_type);
                    let bucket = methods.entry(key).or_default();
                    if let Some(sugar) = Self::operator(&expr, &method) {
                        for declared in Self::as_operators(&expr, &sugar) {
                            bucket.entry(declared.name.clone()).or_insert(declared);
                        }
                        continue;
                    }
                    let property = Self::as_property(&expr, &method.name, true);
                    let name = match &property {
                        Some(member) => member.name.clone(),
                        None => CSharpNames::identifier(Some(&method.name), "call"),
                    };
                    // 同名不同参的重载在桩里会撞车，保留首个即可：桩只为让引用处编得过。
                    Self::merge(
                        bucket,
                        property.unwrap_or_else(|| Self::from_call(&expr, &name, true, &method)),
                        call_arguments(&expr).is_empty(),
                    );
                    continue;
                }
            }

            // 以别的类型的实例为接收者的调用：那个类型在单文件编译里也只是个桩，成员不补
            // 就是一条 CS1061。桩要补在发射器做成员查找时用的类型上——接收者的统一类型能
            // 直接书写就是它，否则调用点会把接收者转成被调方法的宿主类型。
            if is_call_kind(&expr) {
                if let (Some(receiver), Some(instance)) = (call_receiver(&expr), call_method(&expr))
                {
                    if !Self::is_constructor(&instance) {
                        let owner = Self::instance_owner(
                            &receiver,
                            &instance.declaring_type,
                            declaring_type,
                            &local_types,
                        );
                        if Self::qualifies(&owner, declaring_type) {
                            let bucket = methods.entry(Self::bucket_key(&owner)).or_default();
                            let indexed = Self::as_indexer(&expr, &instance.name);
                            let member = indexed
                                .clone()
                                .or_else(|| Self::as_property(&expr, &instance.name, false));
                            let name = match &member {
                                Some(m) => m.name.clone(),
                                None => CSharpNames::identifier(Some(&instance.name), "call"),
                            };
                            let prefer_type = match &indexed {
                                Some(_) => !CSharpNames::is_setter(&instance.name),
                                None => call_arguments(&expr).is_empty(),
                            };
                            Self::merge(
                                bucket,
                                member.unwrap_or_else(|| {
                                    Self::from_call(&expr, &name, false, &instance)
                                }),
                                prefer_type,
                            );
                            continue;
                        }
                    }
                }
            }

            // 别的类型的静态字段。
            if is_field_kind(&expr) && field_is_static(&expr) {
                if let Some(key) = field_key_of(&expr) {
                    if Self::qualifies(&key.declaring_type, declaring_type) {
                        let bucket = fields
                            .entry(Self::bucket_key(&key.declaring_type))
                            .or_default();
                        let member_name =
                            CSharpNames::field_member(Some(&key.name), None, None, false);
                        bucket
                            .entry(member_name)
                            .or_insert_with(|| Self::external(&expr, true));
                        continue;
                    }
                }
            }

            // 别的类型的实例字段：`other.someField` 一样要有个能查到的成员。
            if is_field_kind(&expr) && !field_is_static(&expr) {
                if let (Some(target), Some(key)) = (field_receiver(&expr), field_key_of(&expr)) {
                    let owner = Self::instance_owner(
                        &target,
                        &key.declaring_type,
                        declaring_type,
                        &local_types,
                    );
                    if Self::qualifies(&owner, declaring_type) {
                        let bucket = fields.entry(Self::bucket_key(&owner)).or_default();
                        let member_name =
                            CSharpNames::field_member(Some(&key.name), None, None, false);
                        bucket
                            .entry(member_name)
                            .or_insert_with(|| Self::external(&expr, false));
                        continue;
                    }
                }
            }

            // 值类型跟数字比会发成 `(float)energy < 5f`，转换运算符必须声明在
            // 值类型上。ObscuredFloat 一类在外部程序集，不补桩就是 CS0030。
            if let SemanticExpressionKind::Binary { .. } = &expr.kind {
                if let Some((owner, method)) =
                    Self::comparison_conversion(&expr, declaring_type, &local_types)
                {
                    let bucket = methods.entry(Self::bucket_key(&owner)).or_default();
                    bucket.entry(method.name.clone()).or_insert(method);
                    continue;
                }
            }
        }

        let mut keys: Vec<(String, String)> = Vec::new();
        for key in methods.keys().chain(fields.keys()) {
            if !keys.contains(key) {
                keys.push(key.clone());
            }
        }
        let mut result: Vec<ExternalType> = keys
            .into_iter()
            .map(|(ns, name)| {
                let key = (ns.clone(), name.clone());
                ExternalType {
                    namespace: ns,
                    name,
                    methods: Self::sorted_methods(&methods, &key),
                    fields: Self::sorted_fields(&fields, &key),
                }
            })
            // 一个成员都没用到的类型不必发桩：与 null 比较这类形状会先占下位置再放弃。
            .filter(|item| !item.methods.is_empty() || !item.fields.is_empty())
            .collect();
        result.sort_by(|a, b| {
            a.namespace
                .cmp(&b.namespace)
                .then_with(|| a.name.cmp(&b.name))
        });
        result
    }

    fn bucket_key(owner: &TypeKey) -> (String, String) {
        (owner.namespace.to_string(), owner.name.to_string())
    }

    fn sorted_methods(
        buckets: &HashMap<(String, String), HashMap<String, DeclaredMethod>>,
        key: &(String, String),
    ) -> Vec<DeclaredMethod> {
        match buckets.get(key) {
            Some(bucket) => {
                let mut values: Vec<DeclaredMethod> = bucket.values().cloned().collect();
                values.sort_by(|a, b| a.name.cmp(&b.name));
                values
            }
            None => Vec::new(),
        }
    }

    fn sorted_fields(
        buckets: &HashMap<(String, String), HashMap<String, DeclaredField>>,
        key: &(String, String),
    ) -> Vec<DeclaredField> {
        match buckets.get(key) {
            Some(bucket) => {
                let mut values: Vec<DeclaredField> = bucket.values().cloned().collect();
                values.sort_by(|a, b| a.name.cmp(&b.name));
                values
            }
            None => Vec::new(),
        }
    }

    /// 发射器给实例调用做成员查找时用的那个类型：接收者的统一类型能直接书写就用它，否则
    /// 调用点会把接收者转成被调方法的宿主类型。
    fn instance_owner(
        receiver: &SemanticExpression,
        declared_owner: &TypeKey,
        current_type: &TypeKey,
        local_types: &HashMap<i32, TypeConstraint>,
    ) -> TypeKey {
        // 接收者写出来就是 `this`，成员查找一定落在正在发射的这个类型上。
        if let SemanticExpressionKind::Parameter { index, .. } = &receiver.kind {
            if *index == -1 {
                return current_type.clone();
            }
        }
        match Self::unified(receiver, local_types) {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } if CSharpTypeRenderer::is_direct_type_name(&reference) => reference,
            TypeConstraint::ManagedValue { ty: value, .. }
                if CSharpTypeRenderer::is_direct_type_name(&value) =>
            {
                value
            }
            _ => declared_owner.clone(),
        }
    }

    fn comparison_conversion(
        binary: &SemanticExpression,
        declaring_type: &TypeKey,
        local_types: &HashMap<i32, TypeConstraint>,
    ) -> Option<(TypeKey, DeclaredMethod)> {
        let (op, left_expr, right_expr) = match &binary.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => (operator.as_ref(), left, right),
            _ => return None,
        };
        if !matches!(op, "<" | "<=" | ">" | ">=") {
            return None;
        }

        let left = Self::unified(left_expr, local_types);
        let right = Self::unified(right_expr, local_types);
        if let Some(from) = Self::value_type_owner(&left) {
            if Self::is_numeric_constraint(&right) {
                return if Self::qualifies(&from, declaring_type) {
                    Some((from.clone(), Self::conversion_stub(&left, &right)))
                } else {
                    None
                };
            }
        }

        if let Some(other) = Self::value_type_owner(&right) {
            if Self::is_numeric_constraint(&left) {
                return if Self::qualifies(&other, declaring_type) {
                    Some((other.clone(), Self::conversion_stub(&right, &left)))
                } else {
                    None
                };
            }
        }

        None
    }

    fn value_type_owner(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. }
                if key.namespace.as_ref() != "System"
                    && key.namespace.as_ref() != "UnityEngine" =>
            {
                Some(key.clone())
            }
            _ => None,
        }
    }

    fn is_numeric_constraint(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Integer { width, .. } => *width > 1,
            TypeConstraint::Float { .. } => true,
            TypeConstraint::Enum { .. } => true,
            _ => false,
        }
    }

    fn conversion_stub(from: &TypeConstraint, to: &TypeConstraint) -> DeclaredMethod {
        let sugar = super::csharp_operators::CSharpOperator {
            kind: CSharpOperatorKind::Conversion,
            token: "explicit".to_string(),
            metadata_name: "op_Explicit".to_string(),
        };
        DeclaredMethod {
            name: Self::operator_key(&sugar, &[from.clone()], to),
            return_type: to.clone(),
            parameters: vec![from.clone()],
            is_static: true,
            is_property: false,
            operator: Some(sugar),
            is_indexer: false,
            generic_arity: 0,
        }
    }

    fn qualifies(owner: &TypeKey, declaring_type: &TypeKey) -> bool {
        !Self::same_type(owner, declaring_type)
            && CSharpTypeRenderer::is_direct_type_name(owner)
            && !owner.name.trim().is_empty()
            && !Self::shadows_framework(owner)
            && !Self::collides_with_enclosing_namespace(owner, declaring_type)
    }

    /// 框架类型不补桩：它们是真实存在的（编译时就有引用），补一个同名的反而把真类型盖住。
    /// `System.*` 盖住会让 `typeof`、字符串插值编不过（CS0656）。
    /// `UnityEngine.*` 同样不该出现在游戏脚本里——那是引擎程序集，源码只有
    /// `using UnityEngine;`，不会在每个 `.cs` 末尾再造一份 `namespace UnityEngine`。
    fn shadows_framework(owner: &TypeKey) -> bool {
        Self::is_framework_namespace(Some(&owner.namespace), "System")
            || Self::is_framework_namespace(Some(&owner.namespace), "UnityEngine")
            || Self::is_framework_namespace(Some(&owner.namespace), "UnityEditor")
    }

    fn is_framework_namespace(ns: Option<&str>, root: &str) -> bool {
        match ns {
            Some(ns) => {
                let prefix = format!("{root}.");
                ns == root || ns.starts_with(&prefix)
            }
            None => false,
        }
    }

    /// 编译器生成的嵌套类型在 script.json 里把外层类型放在命名空间位（`CardsObject` 下的
    /// `<ChooseCard>d__23`），发射出来就是一个同名命名空间。再补一个同名的类，
    /// 命名空间与类型撞车（CS0101/CS0118）。
    ///
    /// 嵌套两层时（`A.B` 下的 `C`）本文件的命名空间是 `A.B`，而要补的桩是
    /// `A`：撞的仍是同一件事，按前缀判。
    fn collides_with_enclosing_namespace(owner: &TypeKey, declaring_type: &TypeKey) -> bool {
        let full = owner.full_name();
        let prefix = format!("{full}.");
        !declaring_type.namespace.is_empty()
            && (declaring_type.namespace.as_ref() == full
                || declaring_type.namespace.starts_with(&prefix))
    }

    /// 统一每个局部的类型。语义层是逐点定型的：同一个 SSA 值先在赋值点建成 `Unknown`，
    /// 之后才从使用点细化到具体类型，而已经发出的那条赋值持有的是旧记录（不可变）。
    /// 结果就是声明写 `object`、使用处却是 `IEnumerator`，白白多出一堆转换错误。
    ///
    /// 各处类型不一致时保守退回，不挑一个去压另一个。
    pub fn local_types(
        body: &StructuredStatement,
        seed_locals: Option<&khymics_core::ir::SemanticLocalTable>,
    ) -> HashMap<i32, TypeConstraint> {
        let mut joined: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut conflicting: HashSet<i32> = HashSet::new();
        let mut observed: HashMap<i32, Vec<TypeConstraint>> = HashMap::new();

        for expr in Self::expressions(body) {
            let Some(id) = local_id_of(&expr) else {
                continue;
            };
            // Conflict 是 SSA 把无关类型硬并到一起的残骸，不能盖过赋值右值上已经
            // 收成的具体类型（`new List<T>` 的 T 就在右值上）。
            if !matches!(expr.ty, TypeConstraint::Conflict { .. }) {
                Self::observe(&mut joined, &mut conflicting, &mut observed, id, &expr.ty);
            } else if let Some(seeded) = seed_locals.and_then(|table| table.try_get(id)) {
                if !matches!(
                    seeded.declared_type,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                ) {
                    Self::observe(
                        &mut joined,
                        &mut conflicting,
                        &mut observed,
                        id,
                        &seeded.declared_type,
                    );
                }
            }
        }

        if let Some(seed_locals) = seed_locals {
            for (id, symbol) in seed_locals.symbols() {
                if conflicting.contains(id) {
                    continue;
                }
                if matches!(
                    symbol.declared_type,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                ) {
                    continue;
                }
                if let Some(existing) = joined.get(id) {
                    if matches!(existing, TypeConstraint::Unknown { .. }) {
                        joined.insert(*id, symbol.declared_type.clone());
                    }
                }
            }
        }

        for assign in Self::assignments(body) {
            // 右值上的类型（`new List<T>`）只在目标自己还没定型时吸收。
            // 赋值两端本来就类型不同——那是要靠转换接住的，不能并成同一个声明。
            if let Some(local) = local_of_target(&assign) {
                let inferred = Self::infer_assigned_type(&assign.value, &joined);
                let local_type = local.ty.clone();
                if Self::is_open(&local_type)
                    || Self::is_register_width_holding(&local_type, &inferred)
                    || (matches!(local_type, TypeConstraint::Integer { .. })
                        && matches!(inferred, TypeConstraint::Float { .. }))
                {
                    Self::observe(
                        &mut joined,
                        &mut conflicting,
                        &mut observed,
                        local_id_of(&local).unwrap_or(-1),
                        &inferred,
                    );
                }
            }
        }

        // 若局部同时被赋过明确的浮点右值与明确的整数右值（如复用了栈槽的 int=16777217 与 float=1.5f，或 int 字段与 float 字段），
        // 绝不可把该局部合并声明成 float/double（会悄悄舍入低位精度）；退回冲突（object）。
        // 仅有浮点赋值 + 0/可精确表示的常量（或仅在读取处带整数视图）仍保留 float/double。
        let float_groups = group_local_assignments(&Self::assignments(body));
        for (key, group) in &float_groups {
            let Some(TypeConstraint::Float {
                width: float_width,
                evidence: float_evidence,
            }) = joined.get(key).cloned()
            else {
                continue;
            };
            let mut has_real_int_assign = false;
            let mut has_float_assign = false;
            for assign in group {
                let inferred = Self::infer_assigned_type(&assign.value, &joined);
                if matches!(inferred, TypeConstraint::Float { .. }) {
                    has_float_assign = true;
                } else if let SemanticExpressionKind::Constant { value, .. } = &assign.value.kind {
                    if let Some(num) = SemanticConstants::try_int64_value(value) {
                        if num != 0 {
                            let exact_limit: i64 =
                                if float_width == 32 { 1 << 24 } else { 1 << 53 };
                            let is_nice_float_bits = float_width == 32
                                && try_integer_bits_for_emit(value)
                                    .is_some_and(|bits| try_nice_float(bits).is_some());
                            if num.abs() > exact_limit && !is_nice_float_bits {
                                has_real_int_assign = true;
                            }
                        }
                    }
                } else if matches!(
                    inferred,
                    TypeConstraint::Integer {
                        signedness: Signedness::Unknown,
                        ..
                    }
                ) == false
                    && matches!(inferred, TypeConstraint::Integer { .. })
                {
                    has_real_int_assign = true;
                }
            }

            if has_real_int_assign && has_float_assign {
                joined.insert(
                    *key,
                    TypeConstraint::Unknown {
                        evidence: float_evidence,
                    },
                );
                conflicting.insert(*key);
            }
        }

        // 整数宽度的局部（寄存器里零扩展着的一颗 char）按 char 声明，前提是它每一次赋的都是 char（字面量在 char 里原样放得下）。
        // 以前只要有一处赋的是 char 就定成 char：各路汇到同一颗局部、别的路上是 sbyte / int / long 时，那些值全被写成 `(char)(long)x`
        // 截成 16 位（Newtonsoft EnumUtils.ToUInt64 各 case 的返回值，静默错码）。
        // 求到不动点：一颗局部定成 char 之后，拿它算出来的值（`65535 & c`）才是 char，赋它的那颗局部跟着定。
        let mut integer_targets: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for (id, group) in group_local_assignments(&Self::assignments(body)) {
            // Target is `SemanticExpression.Local { Type: Integer { IsCharacter: false } }`.
            // C# groups by every assign whose Target node is that shape; a
            // group whose later assigns carry a character target still
            // qualifies the local (the group key is the id).
            let qualifies = group.iter().any(|assign| {
                matches!(
                    assign.target.ty,
                    TypeConstraint::Integer {
                        is_character: false,
                        ..
                    }
                )
            });
            if qualifies {
                integer_targets.insert(id, group.iter().map(|a| a.value.clone()).collect());
            }
        }
        let mut settled = false;
        while !settled {
            settled = true;
            // Iterate an id snapshot: `Observe` mutates `joined` while the
            // loop holds a borrow of `integer_targets` for `values`.
            let char_ids: Vec<i32> = integer_targets.keys().copied().collect();
            for id in &char_ids {
                let values = &integer_targets[id];
                if matches!(
                    joined.get(id),
                    Some(TypeConstraint::Integer {
                        is_character: true,
                        ..
                    })
                ) {
                    continue;
                }

                let mut character: Option<TypeConstraint> = None;
                let mut every = true;
                for value in values {
                    if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
                        continue;
                    }
                    let ty = match local_id_of(value) {
                        Some(source_id) => match joined.get(&source_id) {
                            Some(unified) => unified.clone(),
                            None => Self::infer_assigned_type(value, &joined),
                        },
                        None => Self::infer_assigned_type(value, &joined),
                    };
                    if let TypeConstraint::Integer {
                        is_character: true, ..
                    } = ty
                    {
                        if character.is_none() {
                            character = Some(ty);
                        }
                    } else {
                        every = false;
                        break;
                    }
                }

                if every {
                    if let Some(character_ty) = &character {
                        let literals_ok = values
                            .iter()
                            .filter(|v| matches!(v.kind, SemanticExpressionKind::Constant { .. }))
                            .all(|constant| {
                                CSharpLiteralTyping::retpe(constant, character_ty, None).is_some()
                            });
                        if literals_ok {
                            Self::observe(
                                &mut joined,
                                &mut conflicting,
                                &mut observed,
                                *id,
                                character_ty,
                            );
                            settled &= !matches!(
                                joined.get(id),
                                Some(TypeConstraint::Integer {
                                    is_character: true,
                                    ..
                                })
                            );
                        }
                    }
                }
            }
        }

        Self::join_references_by_hierarchy(&mut joined, &mut conflicting, &observed);

        // 局部被赋了类型用法，通常就是源码里的 `Type t = typeof(X)`。但要是它还被当成实例
        // 接收者去调别的类型的成员，它就不是 `System.Type`——typeof 的结果只能调 Type 自己
        // 的成员。那种情况跟着推断出来的类型走，硬改成 Type 只会让调用点编不过。
        let foreign = Self::foreign_instance_receivers(body);
        for assign in Self::assignments(body) {
            if let Some(local) = local_of_target(&assign) {
                if Self::is_type_usage(&assign.value)
                    && !foreign.contains(&local_id_of(&local).unwrap_or(-1))
                {
                    joined.insert(
                        local_id_of(&local).unwrap_or(-1),
                        TypeConstraint::ManagedReference {
                            ty: Some(TypeKey::new("mscorlib.dll", "System", "Type")),
                            evidence: assign.evidence.clone(),
                        },
                    );
                    conflicting.remove(&local_id_of(&local).unwrap_or(-1));
                }
            }
        }

        // 定型没落到具体类型、或者停在寄存器宽度上的局部，跟着调用点写明的接收者类型走。
        // 声明成 long 再在调用点写 `.Replace(...)` 是编不过的，而这类局部恰恰是引用被塞进
        // 通用寄存器后定型链断掉的产物。
        for (id, receiver) in Self::receiver_types(body) {
            let take = match joined.get(&id) {
                None => true,
                Some(current) => {
                    Self::is_open(current)
                        || matches!(current, TypeConstraint::Integer { width: 64, .. })
                }
            };
            if take {
                joined.insert(id, receiver);
                conflicting.remove(&id);
            }
        }

        let all_local_assignments_list = group_local_assignments(&Self::assignments(body));
        let all_local_assignments: HashMap<i32, Vec<LocalAssign>> =
            all_local_assignments_list.into_iter().collect();

        let mut boolean_assigned: HashSet<i32> = HashSet::new();
        // NOTE(port): C# local function `IsBooleanCompatibleValue` closes over
        // `joined` and takes the growing `booleanAssigned` set; ported as a
        // free function taking both.
        let mut ids: Vec<i32> = all_local_assignments.keys().copied().collect();
        ids.sort_unstable();
        for id in &ids {
            let local_assigns = &all_local_assignments[id];
            // IL2CPP 把 `a && b` 写进 32/64 位寄存器。Join 两个 Integer 会取更宽的，
            // 声明就停在 int/long，使用点再 `!= 0`。只有当该局部的**全部**赋值都与布尔兼容
            // （布尔运算 / 0 / 1 / bool 局部）且至少有一处明确是布尔运算时才按 bool 声明，
            // 绝不把另一分支赋了 42 的整数局部改写成 bool！
            let has_boolean_assign = local_assigns.iter().any(|assign| {
                Self::looks_boolean(&assign.value)
                    && match local_of_target(assign) {
                        Some(local) => {
                            Self::is_open(&local.ty)
                                || matches!(
                                    local.ty,
                                    TypeConstraint::Integer { width, .. }
                                        if width != 1
                                )
                        }
                        None => false,
                    }
            });
            if !has_boolean_assign {
                continue;
            }
            let all_compatible = local_assigns.iter().all(|assign| {
                Self::is_boolean_compatible_value(&assign.value, &boolean_assigned, &joined)
            });
            if !all_compatible {
                continue;
            }

            joined.insert(
                *id,
                TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: local_assigns[0].value.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
            );
            conflicting.remove(id);
            boolean_assigned.insert(*id);
        }

        let mut propagated_bool = true;
        while propagated_bool {
            propagated_bool = false;
            for id in &ids {
                let local_assigns = &all_local_assignments[id];
                // `x = a && b; y = x;` 的 y 仍带着寄存器宽度。只跟这次逻辑运算走，
                // 且仅当 y 的全部赋值均与布尔兼容时才收成 bool（不破坏赋过非 0/1 整数的局部）。
                if boolean_assigned.contains(id) {
                    continue;
                }
                let from_bool_local =
                    local_assigns
                        .iter()
                        .any(|assign| match Self::peel_local(&assign.value) {
                            Some(source) => {
                                boolean_assigned.contains(&local_id_of(&source).unwrap_or(-1))
                            }
                            None => false,
                        });
                if !from_bool_local {
                    continue;
                }
                let all_compatible = local_assigns.iter().all(|assign| {
                    Self::is_boolean_compatible_value(&assign.value, &boolean_assigned, &joined)
                });
                if !all_compatible {
                    continue;
                }

                joined.insert(
                    *id,
                    TypeConstraint::Integer {
                        width: 1,
                        signedness: Signedness::Unsigned,
                        evidence: local_assigns[0].value.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                );
                conflicting.remove(id);
                boolean_assigned.insert(*id);
                propagated_bool = true;
            }
        }

        Self::narrow_register_width_integers(body, &mut joined);

        // 赋过装箱值（同一栈格分路装过 double / int 的 object 载体，及抄走它的局部）的局部就是 object：
        // 这里的 object 不是「还没定型」，不能再按其余赋值（Dictionary / List / string）并成 IEnumerable，
        // 否则装进去的数要写成 `(IEnumerable)(object)num`。
        for (id, boxed) in Self::boxed_locals(body) {
            joined.insert(id, boxed);
            conflicting.remove(&id);
        }

        // 拆箱（转成值类型）的操作数是一颗盒子：声明成某个类就拆不出来（`(Vector2)transform` 是 CS0030）。同一颗 object 在一个分支里
        // castclass 成类（castclass 交回同一个指针，判空那次出现带着类的定型）、在另几个分支里拆箱（actor-controller BodyShape.Serialize 的
        // `lValue`）：按 object 声明，castclass 那一支照写 `(Transform)value`。
        for id in Self::unboxed_operands(body) {
            if let Some(current) = joined.get(&id).cloned() {
                if let TypeConstraint::ManagedReference {
                    ty: Some(reference),
                    ..
                } = &current
                {
                    if !matches!(
                        reference.full_name().as_str(),
                        "System.Object" | "System.ValueType" | "System.Enum"
                    ) {
                        joined.insert(
                            id,
                            TypeConstraint::ManagedReference {
                                ty: Some(Self::boxed_object_type()),
                                evidence: current.evidence().clone(),
                            },
                        );
                        conflicting.remove(&id);
                    }
                }
            }
        }

        // 赋自 object 且在方法内用 `is T` / `as T` 测试过运行时类型的局部（例如 `object v = item.Value; if (!(v is string)) ... v as Dictionary<,>`）：
        // 若被窄化成了某个被测类型（或测试了多个不同类型），改回 object，避免另一分支触发 CS0039 与运行期强转异常。
        for id in Self::type_tested_object_locals(body, &joined) {
            if let Some(current) = joined.get(&id).cloned() {
                joined.insert(
                    id,
                    TypeConstraint::ManagedReference {
                        ty: Some(Self::boxed_object_type()),
                        evidence: current.evidence().clone(),
                    },
                );
                conflicting.remove(&id);
            }
        }

        Self::concrete_instances(body, &mut joined, &mut conflicting);

        // 按引用交出的局部（ref / out 实参）：实参变量的类型必须与形参的被引用类型完全相同（ECMA-334 §12.6.2.3 / §9.2.6），
        // 套了转换的 `ref (int)x` 不是变量（CS1510）。形参类型出自 metadata 签名，声明跟它走，别处的读写由转换接住
        // （Cinemachine `int heading = (int)m_Heading.m_Definition; LegacyUpgrade(ref heading, …)` 曾写成 `ref (int)definition`）。
        for (id, referent) in Self::by_ref_argument_types(body, &joined) {
            joined.insert(id, referent);
            conflicting.remove(&id);
        }

        // `foreach (var x in coll)`（TypedItem == false）的循环变量在 C# 中由集合元素类型定型，
        // 不能被循环体里 `if (x is Derived)` 分支收窄后的局部出现盖成 Derived（否则发射层省略强制转换触发 CS1061）。
        for (id, element_type) in Self::for_each_var_item_types(body, &joined) {
            joined.insert(id, element_type);
            conflicting.remove(&id);
        }

        // 诊断（默认关）：每个局部各处出现时带的类型、赋值右值推出的类型、最后定下的声明类型。
        if khymics_passes::cached_env!("IL2CPP_TRACE_LOCALTYPES") == Some("1") {
            let mut observed_ids: Vec<i32> = observed.keys().copied().collect();
            observed_ids.sort_unstable();
            for id in observed_ids {
                let seen = observed.get(&id).cloned().unwrap_or_default();
                let mut seen_names: Vec<String> = Vec::new();
                for ty in &seen {
                    let name = CSharpTypeRenderer::render_name(ty);
                    if !seen_names.contains(&name) {
                        seen_names.push(name);
                    }
                }
                let mut assigned_names: Vec<String> = Vec::new();
                for assign in Self::assignments(body) {
                    if let Some(target) = local_of_target(&assign) {
                        if local_id_of(&target).unwrap_or(-1) == id {
                            let name = CSharpTypeRenderer::render_name(&Self::infer_assigned_type(
                                &assign.value,
                                &joined,
                            ));
                            if !assigned_names.contains(&name) {
                                assigned_names.push(name);
                            }
                        }
                    }
                }
                let final_name = match joined.get(&id) {
                    Some(ty) => CSharpTypeRenderer::render_name(ty),
                    None => "-".to_string(),
                };
                let conflict_suffix = if conflicting.contains(&id) {
                    " conflict"
                } else {
                    ""
                };
                eprintln!(
                    "[localtype] {id} seen=[{}] assigned=[{}] final={}{}",
                    seen_names.join(", "),
                    assigned_names.join(", "),
                    final_name,
                    conflict_suffix
                );
            }
        }

        // 值是 Unknown 的两种来源要分开：没人说过话的局部照旧留给赋值点自己定型；
        // 定型互相冲突而降到 Unknown 的，必须记下来，声明与使用才会一致地发成 object。
        joined
            .into_iter()
            .filter(|(id, ty)| {
                !matches!(ty, TypeConstraint::Unknown { .. }) || conflicting.contains(id)
            })
            .collect()
    }

    fn type_tested_object_locals(
        body: &StructuredStatement,
        joined: &HashMap<i32, TypeConstraint>,
    ) -> Vec<i32> {
        let mut tested_by_local: HashMap<i32, HashSet<String>> = HashMap::new();
        for expr in Self::expressions(body) {
            if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind {
                if operator.as_ref() != "as" && operator.as_ref() != "is" {
                    continue;
                }
                let TypeConstraint::ManagedReference {
                    ty: Some(tested), ..
                } = &expr.ty
                else {
                    continue;
                };
                if tested.full_name() == "System.Object" {
                    continue;
                }

                let mut inner: SemanticExpression = (**operand).clone();
                while let SemanticExpressionKind::Unary {
                    operator: inner_op,
                    operand: next,
                } = &inner.kind
                {
                    if inner_op.as_ref() == "copy" || inner_op.as_ref() == "cast" {
                        inner = (**next).clone();
                    } else {
                        break;
                    }
                }

                if let Some(local_id) = local_id_of(&inner) {
                    let set = tested_by_local.entry(local_id).or_default();
                    set.insert(CSharpTypeRenderer::render_name(
                        &TypeConstraint::ManagedReference {
                            ty: Some(tested.clone()),
                            evidence: expr.evidence.clone(),
                        },
                    ));
                }
            }
        }

        if tested_by_local.is_empty() {
            return Vec::new();
        }

        let mut assigned_object: HashSet<i32> = HashSet::new();
        for assign in Self::assignments(body) {
            if let Some(target) = local_of_target(&assign) {
                if tested_by_local.contains_key(&local_id_of(&target).unwrap_or(-1))
                    && matches!(
                        Self::infer_assigned_type(&assign.value, joined),
                        TypeConstraint::ManagedReference {
                            ty: Some(ref key),
                            ..
                        } if key.full_name() == "System.Object"
                    )
                {
                    assigned_object.insert(local_id_of(&target).unwrap_or(-1));
                }
            }
        }

        let mut result = Vec::new();
        for (id, tested_names) in &tested_by_local {
            if !assigned_object.contains(id) {
                continue;
            }
            let Some(current) = joined.get(id) else {
                continue;
            };
            let TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } = current
            else {
                continue;
            };
            if matches!(
                reference.full_name().as_str(),
                "System.Object" | "System.ValueType" | "System.Enum"
            ) {
                continue;
            }
            let current_name = CSharpTypeRenderer::render_name(current);
            if tested_names.contains(&current_name) || tested_names.len() >= 2 {
                result.push(*id);
            }
        }
        result
    }

    fn for_each_var_item_types(
        statement: &StructuredStatement,
        joined: &HashMap<i32, TypeConstraint>,
    ) -> Vec<(i32, TypeConstraint)> {
        let mut result = Vec::new();
        for loop_stmt in Self::collect_for_each(statement) {
            if let StructuredStatement::ForEach {
                item,
                collection,
                typed_item,
                ..
            } = &loop_stmt
            {
                if *typed_item {
                    continue;
                }
                let Some(item) = item.as_deref() else {
                    continue;
                };
                let Some(item_id) = local_id_of(item) else {
                    continue;
                };
                let collection_type = match local_id_of(collection) {
                    Some(coll_id) => match joined.get(&coll_id) {
                        Some(unified) => unified.clone(),
                        None => collection.ty.clone(),
                    },
                    None => collection.ty.clone(),
                };
                let element_type =
                    Self::try_collection_element_type(&collection_type, item.evidence.clone())
                        .or_else(|| {
                            if matches!(
                                item.ty,
                                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                            ) {
                                None
                            } else {
                                Some(item.ty.clone())
                            }
                        });
                if let Some(element_type) = element_type {
                    result.push((item_id, element_type));
                }
            }
        }
        result
    }

    fn collect_for_each(statement: &StructuredStatement) -> Vec<StructuredStatement> {
        let mut result = Vec::new();
        match statement {
            StructuredStatement::ForEach { body, .. } => {
                result.push(statement.clone());
                result.extend(Self::collect_for_each(body));
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    result.extend(Self::collect_for_each(child));
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                result.extend(Self::collect_for_each(then));
                if let Some(otherwise) = otherwise {
                    result.extend(Self::collect_for_each(otherwise));
                }
            }
            StructuredStatement::While { body, .. } => {
                result.extend(Self::collect_for_each(body));
            }
            StructuredStatement::DoWhile { body, .. } => {
                result.extend(Self::collect_for_each(body));
            }
            StructuredStatement::For { body, .. } => {
                result.extend(Self::collect_for_each(body));
            }
            StructuredStatement::Using { body, .. } => {
                result.extend(Self::collect_for_each(body));
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for case in cases.iter() {
                    // C# descends into `entry.Body`; the Rust case is itself a
                    // `SwitchCase` node wrapping that body.
                    if let StructuredStatement::SwitchCase { body, .. } = case {
                        result.extend(Self::collect_for_each(body));
                    } else {
                        result.extend(Self::collect_for_each(case));
                    }
                }
                result.extend(Self::collect_for_each(default));
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                result.extend(Self::collect_for_each(body));
                result.extend(Self::collect_for_each(handler));
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        result.extend(Self::collect_for_each(&clause.body));
                    }
                }
                if let Some(fin) = finally {
                    result.extend(Self::collect_for_each(fin));
                }
            }
            StructuredStatement::Semantic { statement, .. } => {
                // C# `NestedLambdaBodies.Of(semantic.Statement).SelectMany(CollectForEach)`.
                for nested in nested_lambda_bodies_of_statement(statement) {
                    result.extend(Self::collect_for_each(&nested));
                }
            }
            _ => {}
        }
        result
    }

    fn try_collection_element_type(
        collection_type: &TypeConstraint,
        evidence: EvidenceSet,
    ) -> Option<TypeConstraint> {
        if let Some(array_elem) = ManagedArrayType::try_element(collection_type) {
            return Some(array_elem);
        }

        if let TypeConstraint::ManagedReference {
            ty:
                Some(TypeKey {
                    name,
                    generic_arguments,
                    ..
                }),
            ..
        } = collection_type
        {
            if generic_arguments.len() == 1 {
                let elem_key = &generic_arguments[0];
                if matches!(
                    name.as_ref(),
                    "List`1"
                        | "IList`1"
                        | "IEnumerable`1"
                        | "ICollection`1"
                        | "IReadOnlyList`1"
                        | "IReadOnlyCollection`1"
                        | "HashSet`1"
                        | "Queue`1"
                        | "Stack`1"
                        | "LinkedList`1"
                ) {
                    // 使用 ManagedArrayType.ConstraintOf 按元素真实类别返回基元/值类型/引用类型，
                    // 避免把 List<int> / List<Vector3> 的迭代元素错标为 ManagedReference！
                    return Some(ManagedArrayType::constraint_of(elem_key, &evidence));
                }
            }
        }

        None
    }

    /// 按引用交出的那个局部：实参就是局部，或者是枚举局部的 `value__` 交给整数形参——`value__` 是枚举值的整数存储，
    /// 交出它就是交出这个变量本身，源码里那是一个整数局部（`int heading = (int)m_Definition; LegacyUpgrade(ref heading)`）。
    ///
    /// NOTE(port): the expression emitter keeps a local mirror
    /// (`by_ref_local` in `csharp_expression_emitter.rs`); the lead deletes
    /// that mirror and calls this face instead. The mirror's evidence
    /// argument differs slightly (it passes the field's evidence where C#
    /// passes the local's) — this port is faithful to the C#.
    pub fn by_ref_local(
        argument: &SemanticExpression,
        referent: &TypeKey,
    ) -> Option<SemanticExpression> {
        match &argument.kind {
            SemanticExpressionKind::Local { .. } => Some(argument.clone()),
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } if key.name.as_ref() == "value__" && is_local_kind(receiver) => {
                if matches!(
                    CSharpExpressionEmitter::value_of(referent, &receiver.evidence),
                    TypeConstraint::Integer { .. }
                ) {
                    Some((**receiver).clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 作为 ref / out 实参交出去的局部 → 形参的被引用类型。几处交给不同的类型（要拆临时量才说得通）、被引用类型还带着类型形参
    /// 或是共享占位 object、或局部此刻的类型说不清是值还是引用（Unknown）时不给。
    /// 被引用类型是基元时按宽度（int / ulong / float），否则跟局部此刻的种类（值类型 / 引用）走。
    fn by_ref_argument_types(
        body: &StructuredStatement,
        joined: &HashMap<i32, TypeConstraint>,
    ) -> HashMap<i32, TypeConstraint> {
        let mut found: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
        for expr in Self::expressions(body) {
            if !is_call_kind(&expr) {
                continue;
            }
            let param_types = call_parameter_types(&expr);
            if param_types.is_empty() {
                continue;
            }
            let args = call_arguments(&expr);
            // 实参与形参按下标一一对应（接收者另放，见 EmitArgument）。
            for index in 0..param_types.len().min(args.len()) {
                let TypeConstraint::ManagedByRef {
                    ty: Some(key),
                    direction,
                    evidence: by_ref_evidence,
                    ..
                } = &param_types[index]
                else {
                    continue;
                };
                if !matches!(direction, ByRefDirection::Ref | ByRefDirection::Out) {
                    continue;
                }
                let Some(local) = Self::by_ref_local(&args[index], key) else {
                    continue;
                };
                let Some(local_id) = local_id_of(&local) else {
                    continue;
                };

                // 局部已经按开放形声明（泛型定义体里的 `List<KeyValuePair<TKey, TValue>>`）而形参还是共享实例的闭合形时，
                // 该换的是形参那一边（共享形擦除），不拿共享实例去压开放形的声明。
                let declared_now = match joined.get(&local_id) {
                    Some(now) => now.clone(),
                    None => local.ty.clone(),
                };
                let referent: Option<TypeConstraint> = if Self::mentions_type_parameter(key)
                    || Self::is_system_object(key)
                    || Self::key_of_declared(&declared_now)
                        .is_some_and(|open_now| Self::mentions_type_parameter(&open_now))
                {
                    None
                } else {
                    let primitive = CSharpExpressionEmitter::value_of(key, by_ref_evidence);
                    if matches!(
                        primitive,
                        TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                    ) {
                        Some(primitive)
                    } else {
                        match &declared_now {
                            TypeConstraint::ManagedReference { .. } => {
                                Some(TypeConstraint::ManagedReference {
                                    ty: Some(key.clone()),
                                    evidence: by_ref_evidence.clone(),
                                })
                            }
                            TypeConstraint::ManagedValue { .. }
                            | TypeConstraint::Enum { .. }
                            | TypeConstraint::Integer { .. }
                            | TypeConstraint::Float { .. } => Some(TypeConstraint::ManagedValue {
                                ty: key.clone(),
                                evidence: by_ref_evidence.clone(),
                            }),
                            _ => None,
                        }
                    }
                };
                let store = match found.get(&local_id) {
                    Some(Some(earlier)) => {
                        if referent.is_none()
                            || !TypeConstraintShape::same(Some(earlier), referent.as_ref())
                        {
                            None
                        } else {
                            referent.clone()
                        }
                    }
                    Some(None) => None,
                    None => referent.clone(),
                };
                found.insert(local_id, store);
            }
        }

        found
            .into_iter()
            .filter_map(|(id, ty)| ty.map(|ty| (id, ty)))
            .collect()
    }

    /// 局部的定型里还留着类型形参（降层时按泛型定义里的字段 / 返回类型定的：`T[] items2`），赋进来的值却都是它的同一个具体实例
    /// （`positions.Resize(n).Items` 已按接收者 ExposedList&lt;float&gt; 闭合成 float[]）：声明跟着具体的走。T 不在作用域里时写成 T[] 编不过
    /// （CS0246，spine PathConstraint.ComputeWorldPositions 等），在作用域里 T[] 也装不下 float[]。有一处赋值还带着类型形参、或几处实例不同，不动。
    fn concrete_instances(
        body: &StructuredStatement,
        joined: &mut HashMap<i32, TypeConstraint>,
        conflicting: &mut HashSet<i32>,
    ) {
        // 读回一个换了声明的数组的元素的局部（`T item = items3[i]`）下一轮才看得见具体的元素类型。
        for _round in 0..4 {
            if !Self::concrete_instances_once(body, joined, conflicting) {
                break;
            }
        }
    }

    fn concrete_instances_once(
        body: &StructuredStatement,
        joined: &mut HashMap<i32, TypeConstraint>,
        conflicting: &mut HashSet<i32>,
    ) -> bool {
        let mut chosen: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
        for assign in Self::assignments(body) {
            let Some(local) = local_of_target(&assign) else {
                continue;
            };
            let Some(current) = joined.get(&local_id_of(&local).unwrap_or(-1)).cloned() else {
                continue;
            };
            let Some(open) = Self::key_of_declared(&current) else {
                continue;
            };
            if !Self::mentions_type_parameter(&open) {
                continue;
            }
            // 声明点的占位（`x = Uninitialized()`、`default`）不说类型。
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &assign.value.kind
            {
                if (name.as_ref() == "Uninitialized" || name.as_ref() == "Default")
                    && arguments.is_empty()
                {
                    continue;
                }
            }

            // 元素读的类型按数组局部此刻的声明取（节点上记的还是换声明之前的 T）。
            let inferred = Self::array_element_local_type(&assign.value, joined)
                .unwrap_or_else(|| Self::infer_assigned_type(&assign.value, joined));
            let value = match ManagedArrayType::key_of(&inferred) {
                Some(concrete)
                    if Self::is_instance_of(&open, &concrete)
                        && match chosen.get(&local_id_of(&local).unwrap_or(-1)) {
                            None => true,
                            Some(Some(earlier)) => {
                                TypeConstraintShape::same(Some(earlier), Some(&inferred))
                            }
                            Some(None) => false,
                        } =>
                {
                    Some(inferred)
                }
                _ => None,
            };
            chosen.insert(local_id_of(&local).unwrap_or(-1), value);
        }

        let mut changed = false;
        for (id, ty) in chosen {
            if let Some(ty) = ty {
                let same = joined
                    .get(&id)
                    .is_some_and(|current| TypeConstraintShape::same(Some(current), Some(&ty)));
                if !same {
                    joined.insert(id, ty);
                    conflicting.remove(&id);
                    changed = true;
                }
            }
        }

        changed
    }

    /// `assign.Value is ArrayElement { Array: Local array, Second: null }` with the
    /// array-local's unified type consulted for the element type.
    fn array_element_local_type(
        value: &SemanticExpression,
        joined: &HashMap<i32, TypeConstraint>,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::ArrayElement { array, second, .. } = &value.kind else {
            return None;
        };
        if second.is_some() {
            return None;
        }
        let array_id = local_id_of(array)?;
        let array_type = joined.get(&array_id)?;
        ManagedArrayType::try_element(array_type)
    }

    fn key_of_declared(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => Some(reference.clone()),
            TypeConstraint::ManagedValue { ty: value, .. } => Some(value.clone()),
            _ => None,
        }
    }

    /// 类型里有没有类型形参（本身、数组元素、构造实参里）。
    fn mentions_type_parameter(key: &TypeKey) -> bool {
        let rank = ManagedArrayType::rank_of_name(&key.name);
        if rank >= 1 {
            let suffix = ManagedArrayType::rank_suffix(rank);
            let element_name = &key.name[..key.name.len() - suffix.len()];
            let mut element = key.clone();
            element.name = Arc::from(element_name);
            return Self::mentions_type_parameter(&element);
        }

        (key.name.len() > 0 && CSharpCoercion::is_unbound_type_parameter(key))
            || (key.is_constructed() && key.arguments().iter().any(Self::mentions_type_parameter))
    }

    /// `concrete` 是把 `open` 里的类型形参换成具体类型得到的实例（T → float、T[] → float[]、List&lt;T&gt; → List&lt;float&gt;）。
    fn is_instance_of(open: &TypeKey, concrete: &TypeKey) -> bool {
        if Self::mentions_type_parameter(concrete) {
            return false;
        }

        let open_rank = ManagedArrayType::rank_of_name(&open.name);
        let concrete_rank = ManagedArrayType::rank_of_name(&concrete.name);
        if open_rank >= 1 || concrete_rank >= 1 {
            if open_rank == concrete_rank {
                let open_suffix = ManagedArrayType::rank_suffix(open_rank);
                let concrete_suffix = ManagedArrayType::rank_suffix(concrete_rank);
                let mut open_element = open.clone();
                open_element.name = Arc::from(&open.name[..open.name.len() - open_suffix.len()]);
                let mut concrete_element = concrete.clone();
                concrete_element.name =
                    Arc::from(&concrete.name[..concrete.name.len() - concrete_suffix.len()]);
                return Self::is_instance_of(&open_element, &concrete_element);
            }

            return open_rank == 0
                && !open.is_constructed()
                && CSharpCoercion::is_unbound_type_parameter(open);
        }

        if !open.is_constructed() && CSharpCoercion::is_unbound_type_parameter(open) {
            return true;
        }

        open.is_constructed()
            && concrete.is_constructed()
            && TypeKey::same_definition(open, concrete)
            && open.arguments().len() == concrete.arguments().len()
            && open
                .arguments()
                .iter()
                .zip(concrete.arguments().iter())
                .all(|(first, second)| first == second || Self::is_instance_of(first, second))
    }

    /// 当过拆箱操作数的局部：`(T)x`，T 是值类型（结构体 / 枚举）。
    fn unboxed_operands(body: &StructuredStatement) -> HashSet<i32> {
        let mut result = HashSet::new();
        for expr in Self::expressions(body) {
            if let SemanticExpressionKind::Unary { operator, operand } = &expr.kind {
                if operator.as_ref() == "cast"
                    && matches!(
                        expr.ty,
                        TypeConstraint::ManagedValue { .. } | TypeConstraint::Enum { .. }
                    )
                {
                    if let Some(id) = local_id_of(operand) {
                        result.insert(id);
                    }
                }
            }
        }
        result
    }

    fn boxed_locals(body: &StructuredStatement) -> HashMap<i32, TypeConstraint> {
        let mut boxed: HashMap<i32, TypeConstraint> = HashMap::new();
        let assignments: Vec<LocalAssign> = Self::assignments(body)
            .into_iter()
            .filter(|assign| local_of_target(assign).is_some())
            .collect();
        let mut grew = true;
        while grew {
            grew = false;
            for assign in &assignments {
                let Some(target) = local_of_target(assign) else {
                    continue;
                };
                let ty = match &assign.value.kind {
                    SemanticExpressionKind::Unary { operator, .. }
                        if operator.as_ref() == "box" =>
                    {
                        Some(assign.value.ty.clone())
                    }
                    SemanticExpressionKind::Local { .. } => match local_id_of(&assign.value) {
                        Some(source_id) => boxed.get(&source_id).cloned(),
                        None => None,
                    },
                    _ => None,
                };
                if let Some(ty) = ty {
                    if !boxed.contains_key(&local_id_of(&target).unwrap_or(-1)) {
                        boxed.insert(local_id_of(&target).unwrap_or(-1), ty);
                        grew = true;
                    }
                }
            }
        }

        boxed
    }

    fn boxed_object_type() -> TypeKey {
        TypeKey::new("mscorlib.dll", "System", "Object")
    }

    /// 停在寄存器宽度（64 位整数）上、却只被赋过 32 位及更窄整数（int / uint / short / bool / 枚举，
    /// 来自调用的声明返回类型、字段、数组长度）和放得下的字面量的局部，按那个窄类型声明。
    /// AAPCS64 里 32 位返回值只占 w0、高 32 位未定义，`bl` 之后整颗 x0 只是寄存器宽度，不是 C# 的 long：
    /// `long count = list.Count;` 源码是 `int count`。赋的都是同一个窄值，C# 里窄局部在任何用到 long 的地方
    /// 都会照样（有符号地）扩宽，和原来的 long 声明一样，读法不变。
    /// 有一处赋的是真 64 位值（long 字段、64 位运算的结果）、被按 ref / out 传出去、窄类型彼此不一致，都不动。
    /// 赋值来自别的局部时跟着那个局部的结果走（不动点）。
    fn narrow_register_width_integers(
        body: &StructuredStatement,
        joined: &mut HashMap<i32, TypeConstraint>,
    ) {
        let mut blocked_by_use: HashSet<i32> = HashSet::new();
        for expr in Self::expressions(body) {
            match &expr.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for index in 0..arguments.len() {
                        if let Some(local_id) = local_id_of(&arguments[index]) {
                            if !parameter_types.is_empty() && index < parameter_types.len() {
                                let param_type = &parameter_types[index];
                                // 按 ref/out/in 传出、或实参位元数据明确要求 64 位整数（窄化为 int 会改变重载决议或装箱类型）时禁止窄化。
                                if matches!(param_type, TypeConstraint::ManagedByRef { .. })
                                    || matches!(
                                        param_type,
                                        TypeConstraint::Integer {
                                            width: 64,
                                            signedness: Signedness::Signed | Signedness::Unsigned,
                                            ..
                                        }
                                    )
                                {
                                    blocked_by_use.insert(local_id);
                                }
                            }
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for index in 0..arguments.len() {
                        // C# 新对象分支的 `||` 绑在第二条条件上（`index < Length && param is
                        // ManagedByRef or Integer{64}`）——先看本地实参，再独立查形参。
                        if let Some(local_id) = local_id_of(&arguments[index]) {
                            if !parameter_types.is_empty() && index < parameter_types.len() {
                                let param_type = &parameter_types[index];
                                if matches!(param_type, TypeConstraint::ManagedByRef { .. })
                                    || matches!(
                                        param_type,
                                        TypeConstraint::Integer {
                                            width: 64,
                                            signedness: Signedness::Signed | Signedness::Unsigned,
                                            ..
                                        }
                                    )
                                {
                                    blocked_by_use.insert(local_id);
                                }
                            }
                        }
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(expr.ty, TypeConstraint::Integer { width: 64, .. }) => {
                    // 64 位移位（x << 32 在 int 上变成 x << 0）以及 64 位算术/位运算：
                    // 若局部窄化成 int 会导致 32 位移位掩码或 32 位截断溢出，禁止窄化。
                    if matches!(operator.as_ref(), "<<" | ">>" | ">>>") {
                        if let Some(id) = local_id_of(left) {
                            blocked_by_use.insert(id);
                        }
                    } else if matches!(
                        operator.as_ref(),
                        "+" | "-" | "*" | "/" | "%" | "&" | "|" | "^"
                    ) {
                        let left_is_64 = !is_local_kind(left)
                            && matches!(left.ty, TypeConstraint::Integer { width: 64, .. });
                        let right_is_64 = !is_local_kind(right)
                            && matches!(right.ty, TypeConstraint::Integer { width: 64, .. });
                        if !right_is_64 {
                            if let Some(id) = local_id_of(left) {
                                blocked_by_use.insert(id);
                            }
                        }
                        if !left_is_64 {
                            if let Some(id) = local_id_of(right) {
                                blocked_by_use.insert(id);
                            }
                        }
                    }
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if (operator.as_ref() == "-" || operator.as_ref() == "~")
                        && matches!(expr.ty, TypeConstraint::Integer { width: 64, .. }) =>
                {
                    if let Some(id) = local_id_of(operand) {
                        blocked_by_use.insert(id);
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "value_box" || name.as_ref() == "il2cpp_value_box" => {
                    for arg in arguments.iter() {
                        if let Some(id) = local_id_of(arg) {
                            blocked_by_use.insert(id);
                        }
                    }
                }
                _ => {}
            }
        }

        let mut assigned: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for (id, group) in group_local_assignments(&Self::assignments(body)) {
            if blocked_by_use.contains(&id) {
                continue;
            }
            if !matches!(
                joined.get(&id),
                Some(TypeConstraint::Integer {
                    width: 64,
                    is_character: false,
                    ..
                })
            ) {
                continue;
            }
            assigned.insert(id, group.iter().map(|a| a.value.clone()).collect());
        }
        let mut changed = true;
        while changed {
            changed = false;
            for (id, values) in assigned.iter() {
                if !matches!(
                    joined.get(id),
                    Some(TypeConstraint::Integer { width: 64, .. })
                ) {
                    continue;
                }

                let mut narrow: Option<TypeConstraint> = None;
                let mut blocked = false;
                for value in values
                    .iter()
                    .filter(|v| !matches!(v.kind, SemanticExpressionKind::Constant { .. }))
                {
                    let ty = match local_id_of(value) {
                        Some(source_id) => match joined.get(&source_id) {
                            Some(unified) => unified.clone(),
                            None => Self::infer_assigned_type(value, joined),
                        },
                        None => Self::infer_assigned_type(value, joined),
                    };
                    let type_ok = matches!(
                        ty,
                        TypeConstraint::Integer {
                            width,
                            is_character: _,
                            ..
                        } if (1..=32).contains(&width)
                    ) || matches!(ty, TypeConstraint::Enum { .. });
                    let clash = match &narrow {
                        Some(existing) => {
                            CSharpTypeRenderer::render_name(existing)
                                != CSharpTypeRenderer::render_name(&ty)
                        }
                        None => false,
                    };
                    if !type_ok || clash {
                        blocked = true;
                        break;
                    }
                    if narrow.is_none() {
                        narrow = Some(ty);
                    }
                }

                // 字面量（`mov x8, xzr` 的 0）不定宽，只要在窄类型里原样放得下。
                if !blocked {
                    if let Some(narrow_ty) = &narrow {
                        let same = joined.get(id).is_some_and(|current| {
                            TypeConstraintShape::same(Some(current), Some(narrow_ty))
                        });
                        let literals_ok = values
                            .iter()
                            .filter(|v| matches!(v.kind, SemanticExpressionKind::Constant { .. }))
                            .all(|constant| {
                                CSharpTypeRenderer::render_name(&constant.ty)
                                    == CSharpTypeRenderer::render_name(narrow_ty)
                                    || CSharpLiteralTyping::retpe(constant, narrow_ty, None)
                                        .is_some()
                            });
                        if !same && literals_ok {
                            joined.insert(*id, narrow_ty.clone());
                            changed = true;
                        }
                    }
                }
            }
        }
    }

    fn observe(
        joined: &mut HashMap<i32, TypeConstraint>,
        conflicting: &mut HashSet<i32>,
        observed: &mut HashMap<i32, Vec<TypeConstraint>>,
        id: i32,
        ty: &TypeConstraint,
    ) {
        observed.entry(id).or_default().push(ty.clone());
        // 一旦发生过真冲突（joined 已退为 Unknown），后续再观察到新类型不能借 Join(Unknown, next) 把冲突盖掉，
        // 否则声明类型取决于语句顺序（例如两个不同枚举分支装箱到同一 object 局部会被后一个枚举盖掉）。
        // 全部观察到的类型仍记在 observed 里，供后面的 JoinReferencesByHierarchy 求最小公共引用超类型。
        if conflicting.contains(&id) {
            return;
        }

        let Some(existing) = joined.get(&id).cloned() else {
            joined.insert(id, ty.clone());
            return;
        };

        let result = Self::join(&existing, ty);
        if matches!(result, TypeConstraint::Unknown { .. })
            && !matches!(existing, TypeConstraint::Unknown { .. })
            && !matches!(ty, TypeConstraint::Unknown { .. })
        {
            conflicting.insert(id);
        }

        joined.insert(id, result);
    }

    /// 两两合并遇到互不相关的引用类型就退成 Unknown（声明成 object、每个使用点都要强转），而且退了之后
    /// 下一处出现会把它盖掉（结果跟出现顺序有关）。冲突局部的全部出现若都是引用（或只说明"是个寄存器值"），
    /// 按类型层级取这些引用类型的最小公共超类型：`Dog`、`Cat` 并成 `Animal`。层级说不清就照旧。
    fn join_references_by_hierarchy(
        joined: &mut HashMap<i32, TypeConstraint>,
        conflicting: &mut HashSet<i32>,
        observed: &HashMap<i32, Vec<TypeConstraint>>,
    ) {
        // C# reads the `CSharpCoercion.CommonSupertype` session hook here;
        // absent hook → return (conflicting locals stay Unknown).
        let Some(common) = CSharpCoercion::common_supertype() else {
            return;
        };

        let mut ids: Vec<i32> = conflicting.iter().copied().collect();
        ids.sort_unstable();
        for id in ids {
            let mut references: Vec<TypeKey> = Vec::new();
            let mut evidence = EvidenceSet::empty();
            let mut mixed = false;
            if let Some(seen) = observed.get(&id) {
                for ty in seen {
                    match ty {
                        TypeConstraint::ManagedReference { ty: Some(key), .. }
                            if !Self::is_system_object(key) =>
                        {
                            if !references.contains(key) {
                                references.push(key.clone());
                            }
                            evidence = evidence.union(ty.evidence());
                        }
                        TypeConstraint::Unknown { .. }
                        | TypeConstraint::ManagedReference { .. }
                        | TypeConstraint::Integer { width: 64, .. } => {}
                        _ => mixed = true,
                    }
                }
            }

            if !mixed && references.len() >= 2 {
                if let Some(supertype) = common(&references) {
                    joined.insert(
                        id,
                        TypeConstraint::ManagedReference {
                            ty: Some(supertype),
                            evidence,
                        },
                    );
                    conflicting.remove(&id);
                }
            }
        }
    }

    /// 取两个定型的公共上界。
    ///
    /// φ 拷贝会把同一个寄存器在不同路径上的值搬到一处，这些值的类型可以毫无关系——一条路
    /// 上是字符串、另一条是整数。这种情况没有公共上界，落到 `Unknown`（发成 object）：
    /// 那是唯一能同时接住引用与装箱值的声明类型。之前的做法是"冲突就不记"，结果声明按其中
    /// 一条写、使用点按另一条读，转换补不上也编不过。
    fn join(left: &TypeConstraint, right: &TypeConstraint) -> TypeConstraint {
        if TypeConstraintShape::same(Some(left), Some(right)) {
            return left.clone();
        }

        // 同一个枚举的两种写法（字段类型给的值类型键、比较 / 返回给的枚举约束）是同一个类型：取带底层整数的枚举约束，
        // 不当冲突退成 object（ChainOffer 的 `object myState = this.myState; switch (myState)`）。
        if let TypeConstraint::Enum {
            ty: enum_on_left, ..
        } = left
        {
            if let TypeConstraint::ManagedValue {
                ty: value_on_right, ..
            } = right
            {
                if TypeKey::same_definition(enum_on_left, value_on_right) {
                    return left.clone();
                }
            }
        }
        if let TypeConstraint::Enum {
            ty: enum_on_right, ..
        } = right
        {
            if let TypeConstraint::ManagedValue {
                ty: value_on_left, ..
            } = left
            {
                if TypeKey::same_definition(enum_on_right, value_on_left) {
                    return right.clone();
                }
            }
        }

        // Unknown 是"没有信息"，不是"信息为空集"：另一侧只要说了什么就照它。
        if matches!(left, TypeConstraint::Unknown { .. }) {
            return right.clone();
        }
        if matches!(right, TypeConstraint::Unknown { .. }) {
            return left.clone();
        }

        if matches!(left, TypeConstraint::Conflict { .. })
            || matches!(right, TypeConstraint::Conflict { .. })
        {
            return TypeConstraint::Unknown {
                evidence: left.evidence().union(right.evidence()),
            };
        }

        // 不带 TypeKey 的托管引用只说明"是个引用"，遇到具体引用类型时取具体那个。
        if matches!(left, TypeConstraint::ManagedReference { ty: None, .. })
            && Self::is_managed(right)
        {
            return right.clone();
        }
        if matches!(right, TypeConstraint::ManagedReference { ty: None, .. })
            && Self::is_managed(left)
        {
            return left.clone();
        }

        // 寄存器宽度推出来的 64 位整数遇上具体的托管引用：引用才是真类型。
        if matches!(left, TypeConstraint::Integer { width: 64, .. })
            && matches!(
                right,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
            )
        {
            return right.clone();
        }
        if matches!(right, TypeConstraint::Integer { width: 64, .. })
            && matches!(
                left,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
            )
        {
            return left.clone();
        }

        if let TypeConstraint::ManagedReference {
            ty: Some(left_key), ..
        } = left
        {
            if let TypeConstraint::ManagedReference {
                ty: Some(right_key),
                ..
            } = right
            {
                if Self::is_system_object(left_key) && !Self::is_system_object(right_key) {
                    return right.clone();
                }
                if Self::is_system_object(right_key) && !Self::is_system_object(left_key) {
                    return left.clone();
                }
                if TypeKey::same_definition(left_key, right_key) {
                    if !left_key.is_constructed() && right_key.is_constructed() {
                        return right.clone();
                    }
                    if left_key.is_constructed() && !right_key.is_constructed() {
                        return left.clone();
                    }
                }
            }
        }

        if let TypeConstraint::ManagedValue { ty: left_value, .. } = left {
            if let TypeConstraint::ManagedValue {
                ty: right_value, ..
            } = right
            {
                if TypeKey::same_definition(left_value, right_value) {
                    if !left_value.is_constructed() && right_value.is_constructed() {
                        return right.clone();
                    }
                    if left_value.is_constructed() && !right_value.is_constructed() {
                        return left.clone();
                    }
                }
            }
        }

        // 同一个值类型，一处标成值、一处标成引用。IR 里这两种标注都会落在同一个局部上：
        // `val T` 是值本身，`ref T` 是它在栈上的地址，或者装箱之后的那个引用。类型名是同一
        // 个，不是 φ 并进来的无关类型，所以不该退回 object——那样连 `d.field` 都写不出来。
        // 按值声明：C# 里值类型该装箱的地方会自己装箱，反过来却补不回来。
        if let Some(unboxed) = Self::boxed_pair(left, right) {
            return unboxed;
        }

        if let TypeConstraint::Integer {
            width: left_width,
            signedness: left_signedness,
            evidence: left_evidence,
            is_character: left_char,
            ..
        } = left
        {
            if let TypeConstraint::Integer {
                width: right_width,
                signedness: right_signedness,
                evidence: right_evidence,
                is_character: right_char,
                ..
            } = right
            {
                let merged_evidence = left_evidence.union(right_evidence);
                // char (16 位) 在 ARM64 寄存器视图里常表现为 32 位 w 寄存器：与 <=32 位整数合并保持 16 位 char，
                // 但绝不把 64 位整数污染成 char，也不产出 Width == 32 && IsCharacter == true 的畸形约束。
                if (*left_char && *right_width <= 32) || (*right_char && *left_width <= 32) {
                    return TypeConstraint::Integer {
                        width: 16,
                        signedness: Signedness::Unsigned,
                        evidence: merged_evidence,
                        is_character: true,
                        is_zero_literal: false,
                    };
                }

                let width = (*left_width).max(*right_width);
                let signedness = if *left_width > *right_width {
                    *left_signedness
                } else if *right_width > *left_width {
                    *right_signedness
                } else if left_signedness == right_signedness {
                    *left_signedness
                } else if *left_signedness == Signedness::Unknown {
                    *right_signedness
                } else if *right_signedness == Signedness::Unknown {
                    *left_signedness
                } else {
                    Signedness::Signed
                };
                return TypeConstraint::Integer {
                    width,
                    signedness,
                    evidence: merged_evidence,
                    is_character: false,
                    is_zero_literal: false,
                };
            }
        }

        if let TypeConstraint::Float {
            width: left_width, ..
        } = left
        {
            if let TypeConstraint::Float {
                width: right_width, ..
            } = right
            {
                return if *left_width >= *right_width {
                    left.clone()
                } else {
                    right.clone()
                };
            }
        }

        // csel 写进 GPR 时局部还是未定符号的寄存器宽度整数，或单次无符号比较读取视图为同宽整数：
        // 允许同宽整数与浮点合并（混合真整数赋值与浮点赋值由上文冲突检查退回 object，不丢失精度）；绝不把 64 位 long 与 32 位 float 盲目并成 float！
        if let TypeConstraint::Integer {
            width: left_width,
            signedness: left_signedness,
            ..
        } = left
        {
            if let TypeConstraint::Float {
                width: right_width, ..
            } = right
            {
                if *left_width == *right_width || *left_signedness == Signedness::Unknown {
                    return right.clone();
                }
            }
        }
        if let TypeConstraint::Integer {
            width: right_width,
            signedness: right_signedness,
            ..
        } = right
        {
            if let TypeConstraint::Float {
                width: left_width, ..
            } = left
            {
                if *right_width == *left_width || *right_signedness == Signedness::Unknown {
                    return left.clone();
                }
            }
        }

        // 互不相关的引用类型之间没有继承信息可依，值类型之间也不能互转，一律退回。
        TypeConstraint::Unknown {
            evidence: left.evidence().union(right.evidence()),
        }
    }

    /// 赋值右值节点自己常还是寄存器宽度；`csel` 一侧已经是 float / 0f 时，
    /// 声明应当跟浮点走，不能停在 `object`。
    fn infer_assigned_type(
        value: &SemanticExpression,
        joined: &HashMap<i32, TypeConstraint>,
    ) -> TypeConstraint {
        if let SemanticExpressionKind::Binary { operator, .. } = &value.kind {
            if operator.as_ref() == "&&" || operator.as_ref() == "||" {
                return TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: value.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        {
            if (name.as_ref() == "ssa.select" || name.as_ref() == "cselect") && arguments.len() == 3
            {
                let when_true = &arguments[1];
                let when_false = &arguments[2];
                if let Some(selected) =
                    Self::float_type_of(when_true).or_else(|| Self::float_type_of(when_false))
                {
                    return selected;
                }
                if matches!(
                    value.ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                ) {
                    let combined = Self::join(
                        &Self::infer_assigned_type(when_true, joined),
                        &Self::infer_assigned_type(when_false, joined),
                    );
                    if !matches!(combined, TypeConstraint::Unknown { .. }) {
                        return combined;
                    }
                }
            }
        }

        if let SemanticExpressionKind::Binary { operator, .. } = &value.kind {
            if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") {
                return match &value.ty {
                    TypeConstraint::Float { .. } => value.ty.clone(),
                    _ => TypeConstraint::Float {
                        width: 32,
                        evidence: value.evidence.clone(),
                    },
                };
            }
        }

        if let Some(character) = Self::peel_character_widening(value, Some(joined)) {
            return Self::unified_character(&character, joined);
        }

        if Self::is_string_char_access(value) {
            return TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Unsigned,
                evidence: value.evidence.clone(),
                is_character: true,
                is_zero_literal: false,
            };
        }

        value.ty.clone()
    }

    /// `string.get_Chars` / 字符串索引器在 CLR 里返回 `char`
    /// （ECMA `ELEMENT_TYPE_CHAR`），il2cpp 却经常按 `uint16` 定型。
    fn is_string_char_access(value: &SemanticExpression) -> bool {
        let Some(method) = call_method(value) else {
            return false;
        };
        method.name.as_ref() == "get_Chars"
            || (method.name.as_ref() == "get_Item"
                && Self::is_system_string(&method.declaring_type))
    }

    fn is_system_string(ty: &TypeKey) -> bool {
        ty.name.as_ref() == "String"
            && (ty.namespace.is_empty() || ty.namespace.as_ref() == "System")
    }

    /// 同一字段两处定型：metadata 给出的托管类型压过比较点推出来的整数宽度。
    fn better_field_type(
        candidate: &TypeConstraint,
        existing: &TypeConstraint,
    ) -> Option<TypeConstraint> {
        if TypeConstraintShape::same(Some(candidate), Some(existing)) {
            return None;
        }

        if matches!(existing, TypeConstraint::Unknown { .. })
            && !matches!(candidate, TypeConstraint::Unknown { .. })
        {
            return Some(candidate.clone());
        }

        if matches!(candidate, TypeConstraint::Unknown { .. }) {
            return None;
        }

        if matches!(existing, TypeConstraint::Integer { .. }) {
            let managed_with_name = match candidate {
                TypeConstraint::ManagedReference { ty: Some(key), .. } => !key.name.is_empty(),
                TypeConstraint::ManagedValue { ty: key, .. } => !key.name.is_empty(),
                TypeConstraint::ManagedByRef { ty: Some(key), .. } => !key.name.is_empty(),
                _ => false,
            };
            if managed_with_name {
                return Some(candidate.clone());
            }
        }

        if matches!(
            existing,
            TypeConstraint::Integer {
                is_character: false,
                ..
            }
        ) && matches!(
            candidate,
            TypeConstraint::Integer {
                is_character: true,
                ..
            }
        ) {
            return Some(candidate.clone());
        }

        if let TypeConstraint::ManagedReference {
            ty: Some(existing_key),
            ..
        } = existing
        {
            if Self::is_system_object(existing_key) {
                if let TypeConstraint::ManagedReference {
                    ty: Some(candidate_key),
                    ..
                } = candidate
                {
                    if !candidate_key.name.is_empty() && !Self::is_system_object(candidate_key) {
                        return Some(candidate.clone());
                    }
                }
            }
        }

        None
    }

    fn peel_character_widening(
        expression: &SemanticExpression,
        joined: Option<&HashMap<i32, TypeConstraint>>,
    ) -> Option<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind {
            if Self::is_integer_widening(operator) {
                let inner = Self::peel_character_widening(operand, joined)
                    .unwrap_or_else(|| (**operand).clone());
                if Self::is_character_value(&inner, joined) {
                    return Some(inner);
                }
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        {
            if Self::is_integer_widening(name)
                && arguments.len() == 1
                && Self::is_character_value(&arguments[0], joined)
            {
                return Some(arguments[0].clone());
            }
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        {
            if operator.as_ref() == "&" {
                if Self::is_character_value(left, joined) && Self::is_char_width_mask(right) {
                    return Some((**left).clone());
                }

                // ARM64 常写成 `and w8, wzr, w0` 形状的立即数在左：`65535 & c`。
                if Self::is_character_value(right, joined) && Self::is_char_width_mask(left) {
                    return Some((**right).clone());
                }
            }
        }

        None
    }

    fn is_char_width_mask(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::Char(c) => *c == '\u{ffff}',
            ConstValue::U16(v) => *v == u16::MAX,
            ConstValue::I32(v) => *v == u16::MAX as i32,
            ConstValue::U32(v) => *v == u16::MAX as u32,
            ConstValue::I64(v) => *v == u16::MAX as i64,
            ConstValue::U64(v) => *v == u16::MAX as u64,
            _ => false,
        }
    }

    fn is_character_value(
        expression: &SemanticExpression,
        joined: Option<&HashMap<i32, TypeConstraint>>,
    ) -> bool {
        CSharpTypeRenderer::is_character(&expression.ty)
            || (match local_id_of(expression) {
                Some(id) => match joined {
                    Some(map) => match map.get(&id) {
                        Some(unified) => CSharpTypeRenderer::is_character(unified),
                        None => false,
                    },
                    None => false,
                },
                None => false,
            })
            || Self::is_string_char_access(expression)
    }

    fn unified_character(
        expression: &SemanticExpression,
        joined: &HashMap<i32, TypeConstraint>,
    ) -> TypeConstraint {
        if let Some(id) = local_id_of(expression) {
            if let Some(unified) = joined.get(&id) {
                if CSharpTypeRenderer::is_character(unified) {
                    return unified.clone();
                }
            }
        }
        if CSharpTypeRenderer::is_character(&expression.ty) {
            return expression.ty.clone();
        }
        TypeConstraint::Integer {
            width: 16,
            signedness: Signedness::Unsigned,
            evidence: expression.evidence.clone(),
            is_character: true,
            is_zero_literal: false,
        }
    }

    fn is_integer_widening(name: &str) -> bool {
        matches!(
            name,
            "int_convert"
                | "uint_convert"
                | "cast"
                | "zero_extend"
                | "sign_extend"
                | "truncate"
                | "op_Implicit"
                | "op_Explicit"
        )
    }

    fn float_type_of(expression: &SemanticExpression) -> Option<TypeConstraint> {
        if let TypeConstraint::Float { .. } = expression.ty {
            return Some(expression.ty.clone());
        }
        match &expression.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(_),
                ..
            } => Some(TypeConstraint::Float {
                width: 64,
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(_),
                ..
            } => Some(TypeConstraint::Float {
                width: 32,
                evidence: expression.evidence.clone(),
            }),
            _ => None,
        }
    }

    /// 一侧是某个值类型的值、另一侧是同一个类型的引用时，给出值那一侧。两者指的是同一个
    /// 类型，差别只在 IR 怎么标注它；不是这种组合就返回 `null`。
    fn boxed_pair(left: &TypeConstraint, right: &TypeConstraint) -> Option<TypeConstraint> {
        let (value, reference) = if matches!(left, TypeConstraint::ManagedValue { .. })
            && matches!(right, TypeConstraint::ManagedReference { .. })
        {
            (left, right)
        } else if matches!(right, TypeConstraint::ManagedValue { .. })
            && matches!(left, TypeConstraint::ManagedReference { .. })
        {
            (right, left)
        } else {
            return None;
        };
        if let TypeConstraint::ManagedValue { ty: value_key, .. } = value {
            if let TypeConstraint::ManagedReference {
                ty: Some(reference_key),
                ..
            } = reference
            {
                if TypeKey::same_definition(value_key, reference_key) {
                    return Some(value.clone());
                }
            }
        }
        None
    }

    fn is_open(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. } => true,
            TypeConstraint::ManagedReference { ty: None, .. } => true,
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_system_object(key) || (!key.is_constructed() && key.name.contains('`'))
            }
            TypeConstraint::ManagedValue { ty: value, .. } => {
                !value.is_constructed() && value.name.contains('`')
            }
            _ => false,
        }
    }

    /// 从实例调用反推接收者类型。`x.Replace(a, b)` 里的 x 只能是 `String`——实例
    /// 方法的接收者就是它的声明类型，这是 CLR 层面的事实，跟 Unity 版本无关。
    ///
    /// il2cpp 把引用存在通用寄存器里，而"先零初始化再赋引用"是它的常规形状（`null` 就是
    /// 0）；整数零和引用类型并不到一起，定型就停在 `long`，调用点随后编不过。这时候调用
    /// 点自己已经写明了答案。
    ///
    /// 同一个局部被当成两个不相干类型的接收者，说明定型已经乱了——挑一个只会把错误固定下来，
    /// 那种情况一并放掉。
    fn receiver_types(body: &StructuredStatement) -> HashMap<i32, TypeConstraint> {
        let mut found: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut conflicting: HashSet<i32> = HashSet::new();
        for expr in Self::expressions(body) {
            if !is_call_kind(&expr) {
                continue;
            }
            let Some(receiver) = call_receiver(&expr) else {
                continue;
            };
            let Some(local_id) = local_id_of(&receiver) else {
                continue;
            };
            let Some(method) = call_method(&expr) else {
                continue;
            };
            let declaring = &method.declaring_type;
            if Self::is_system_object(declaring)
                || !CSharpTypeRenderer::is_direct_type_name(declaring)
            {
                continue;
            }

            // 基元的实例方法以值本身为接收者（`ulong index; index.ToString(…)`）：局部就是那颗标量，不是「指向 UInt64 的引用」。
            // 按引用记，清零写成 `ulong index = null`（CS0037）；按标量记还顺带定下了符号（ulong / long）。
            let receiver_ty = ManagedArrayType::constraint_of(declaring, &expr.evidence);
            match found.get(&local_id).cloned() {
                None => {
                    found.insert(local_id, receiver_ty);
                }
                Some(existing) => {
                    let conflict = if matches!(receiver_ty, TypeConstraint::ManagedReference { .. })
                    {
                        !Self::is_reference_to(&existing, declaring)
                    } else {
                        !TypeConstraintShape::same(Some(&existing), Some(&receiver_ty))
                    };
                    if conflict {
                        conflicting.insert(local_id);
                    }
                }
            }
        }

        for id in conflicting {
            found.remove(&id);
        }

        found
    }

    /// 被当成实例接收者去调「非 `System.Type` 成员」的那些局部。`typeof` 的结果只
    /// 能调 `Type` 自己的成员，所以这些局部不可能是 `Type`。
    fn foreign_instance_receivers(body: &StructuredStatement) -> HashSet<i32> {
        let mut found = HashSet::new();
        for expr in Self::expressions(body) {
            if !is_call_kind(&expr) {
                continue;
            }
            if let Some(receiver) = call_receiver(&expr) {
                if let Some(local_id) = local_id_of(&receiver) {
                    if let Some(method) = call_method(&expr) {
                        if !Self::is_system_type(&method.declaring_type) {
                            found.insert(local_id);
                        }
                    }
                }
            }
        }
        found
    }

    fn is_system_type(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Type"
    }

    fn is_type_usage(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("metadata.type:")
            }
            _ => false,
        }
    }

    fn looks_boolean(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Binary { operator, .. } => {
                operator.as_ref() == "&&" || operator.as_ref() == "||"
            }
            _ => false,
        }
    }

    fn peel_local(expression: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current: &SemanticExpression = expression;
        for _depth in 0..4 {
            if is_local_kind(current) {
                return Some(current.clone());
            }
            let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
                return None;
            };
            if operator.as_ref() == "!" || operator.as_ref() == "~" {
                return None;
            }
            current = operand;
        }
        None
    }

    /// C# local function `IsBooleanCompatibleValue` (closes over `joined`,
    /// takes the growing bool-local set). Ported as a free helper on the
    /// impl: `expr` value, `bool_locals`, and the unified table.
    fn is_boolean_compatible_value(
        expr: &SemanticExpression,
        bool_locals: &HashSet<i32>,
        joined: &HashMap<i32, TypeConstraint>,
    ) -> bool {
        if Self::looks_boolean(expr) {
            return true;
        }
        if let SemanticExpressionKind::Constant { value, .. } = &expr.kind {
            if matches!(value, ConstValue::Bool(_)) {
                return true;
            }
            if let Some(number) = SemanticConstants::try_int64_value(value) {
                if number == 0 || number == 1 {
                    return true;
                }
            }
        }
        if let Some(local_ref) = Self::peel_local(expr) {
            if let Some(id) = local_id_of(&local_ref) {
                if bool_locals.contains(&id) {
                    return true;
                }
                if matches!(
                    joined.get(&id),
                    Some(TypeConstraint::Integer { width: 1, .. })
                ) {
                    return true;
                }
            }
            // C# checks `boolLocals.Contains(localRef.Id) || joined[...] is
            // Integer{Width:1}` on the peeled local; the peeled node itself
            // is the local, so a non-match falls through to false unless the
            // expression is a select (handled below).
            return false;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expr.kind
        {
            if (name.as_ref() == "ssa.select" || name.as_ref() == "cselect") && arguments.len() == 3
            {
                return Self::is_boolean_compatible_value(&arguments[1], bool_locals, joined)
                    && Self::is_boolean_compatible_value(&arguments[2], bool_locals, joined);
            }
        }
        false
    }

    /// 赋值目标只带着寄存器宽度（64 位整数）时，那不是"这个局部是 long"，只是 SSA
    /// 还没定型。右值已经是具体引用（`GetComponent<T>`）就跟右值走，
    /// 和 `Join` 里 64 位对托管引用的规则同一条。
    /// 整数 0 和 float 常量的 `csel` 同样落在 64 位整数上，右值若已是 float 就跟它走。
    fn is_register_width_holding(target: &TypeConstraint, value: &TypeConstraint) -> bool {
        if !matches!(target, TypeConstraint::Integer { width: 64, .. }) {
            return false;
        }
        match value {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => !Self::is_system_object(key),
            TypeConstraint::Float { .. } => true,
            TypeConstraint::ManagedValue { ty: key, .. } => key.namespace.as_ref() != "System",
            _ => false,
        }
    }

    fn is_system_object(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object"
    }

    fn is_managed(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Enum { .. }
        )
    }

    fn is_reference_to(ty: &TypeConstraint, declaring_type: &TypeKey) -> bool {
        match ty {
            TypeConstraint::ManagedReference {
                ty: Some(owner), ..
            } => Self::same_type(owner, declaring_type),
            _ => false,
        }
    }

    /// 程序集名可能因 metadata 与 script 的写法不同而对不上，只比命名空间与类型名。
    fn same_type(left: &TypeKey, right: &TypeKey) -> bool {
        left.namespace == right.namespace
            && (left.name == right.name
                || match (Self::written(left), Self::written(right)) {
                    (Some((left_head, left_count)), Some((right_head, right_count))) => {
                        left_count == right_count && left_head == right_head
                    }
                    _ => false,
                })
    }

    /// 泛型类型键的名字（不带打印在名字里的实参）和它写出来的实参个数；不是泛型实例为 null。
    fn written(key: &TypeKey) -> Option<(String, i32)> {
        if key.is_constructed() {
            Some((key.name.to_string(), key.arguments().len() as i32))
        } else {
            PrintedGenericTypeKeys::try_parse(key)
                .map(|printed| (printed.name.to_string(), printed.arguments().len() as i32))
        }
    }

    /// C# `Assignments(StructuredStatement)`: every `SemanticStatement.Assign`
    /// in the structured tree, including `For` initializer/iterator heads and
    /// lambda bodies (`NestedLambdaBodies.Of` over the core carrier).
    /// Returns `(target, value, evidence)` triples cloned out of the tree.
    fn assignments(statement: &StructuredStatement) -> Vec<LocalAssign> {
        let mut result = Vec::new();
        Self::collect_assignments_statement(statement, &mut result);
        result
    }

    /// C# `NestedLambdaBodies.Of(expression).SelectMany(Assignments)`.
    fn collect_nested_lambda_assignments_expression(
        expression: &SemanticExpression,
        result: &mut Vec<LocalAssign>,
    ) {
        for nested in nested_lambda_bodies_of_expression(expression) {
            Self::collect_assignments_statement(&nested, result);
        }
    }

    /// C# `NestedLambdaBodies.Of(statement).SelectMany(Assignments)`.
    fn collect_nested_lambda_assignments_statement(
        statement: &SemanticStatement,
        result: &mut Vec<LocalAssign>,
    ) {
        for nested in nested_lambda_bodies_of_statement(statement) {
            Self::collect_assignments_statement(&nested, result);
        }
    }

    fn collect_assignments_statement(
        statement: &StructuredStatement,
        result: &mut Vec<LocalAssign>,
    ) {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                if let SemanticStatementKind::Assign { target, value } = &sem.kind {
                    result.push(LocalAssign {
                        target: (**target).clone(),
                        value: (**value).clone(),
                        evidence: sem.evidence.clone(),
                    });
                }
                Self::collect_nested_lambda_assignments_statement(sem, result);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_assignments_statement(child, result);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::collect_nested_lambda_assignments_expression(condition, result);
                Self::collect_assignments_statement(then, result);
                if let Some(otherwise) = otherwise {
                    Self::collect_assignments_statement(otherwise, result);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::collect_nested_lambda_assignments_expression(condition, result);
                Self::collect_assignments_statement(body, result);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect_assignments_statement(body, result);
                Self::collect_nested_lambda_assignments_expression(condition, result);
            }
            StructuredStatement::ForEach {
                collection, body, ..
            } => {
                Self::collect_nested_lambda_assignments_expression(collection, result);
                Self::collect_assignments_statement(body, result);
            }
            StructuredStatement::Using {
                initializer, body, ..
            } => {
                Self::collect_nested_lambda_assignments_expression(initializer, result);
                Self::collect_assignments_statement(body, result);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                push_for_assign(initializer, result);
                Self::collect_nested_lambda_assignments_statement(initializer, result);
                for extra in extra_initializers.iter() {
                    push_for_assign(extra, result);
                    Self::collect_nested_lambda_assignments_statement(extra, result);
                }
                Self::collect_nested_lambda_assignments_expression(condition, result);
                Self::collect_assignments_statement(body, result);
                push_for_assign(iterator, result);
                Self::collect_nested_lambda_assignments_statement(iterator, result);
                for extra in extra_iterators.iter() {
                    push_for_assign(extra, result);
                    Self::collect_nested_lambda_assignments_statement(extra, result);
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::collect_nested_lambda_assignments_expression(selector, result);
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase {
                        matches: case_matches,
                        body,
                        ..
                    } = case
                    {
                        for matched in case_matches.iter() {
                            Self::collect_nested_lambda_assignments_expression(matched, result);
                        }
                        Self::collect_assignments_statement(body, result);
                    } else {
                        Self::collect_assignments_statement(case, result);
                    }
                }
                Self::collect_assignments_statement(default, result);
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::collect_assignments_statement(body, result);
                Self::collect_assignments_statement(handler, result);
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(filter) = &clause.filter {
                            Self::collect_nested_lambda_assignments_expression(filter, result);
                        }
                        Self::collect_assignments_statement(&clause.body, result);
                    }
                }
                if let Some(fin) = finally {
                    Self::collect_assignments_statement(fin, result);
                }
            }
            _ => {}
        }
    }

    /// C# `Expressions(StructuredStatement)`: every expression node reachable
    /// from the structured tree (statement-level roots expanded recursively).
    fn expressions(statement: &StructuredStatement) -> Vec<SemanticExpression> {
        let mut result = Vec::new();
        Self::collect_expressions_statement(statement, &mut result);
        result
    }

    fn collect_expressions_statement(
        statement: &StructuredStatement,
        result: &mut Vec<SemanticExpression>,
    ) {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => {
                Self::collect_expressions_semantic(sem, result);
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_expressions_statement(child, result);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::collect_expressions_evidence(condition, result);
                Self::collect_expressions_statement(then, result);
                if let Some(otherwise) = otherwise {
                    Self::collect_expressions_statement(otherwise, result);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::collect_expressions_evidence(condition, result);
                Self::collect_expressions_statement(body, result);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::collect_expressions_statement(body, result);
                Self::collect_expressions_evidence(condition, result);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                if let Some(item) = item {
                    Self::collect_expressions_evidence(item, result);
                }
                Self::collect_expressions_evidence(collection, result);
                Self::collect_expressions_statement(body, result);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                Self::collect_expressions_evidence(resource, result);
                Self::collect_expressions_evidence(initializer, result);
                Self::collect_expressions_statement(body, result);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::collect_expressions_semantic(initializer, result);
                for extra in extra_initializers.iter() {
                    Self::collect_expressions_semantic(extra, result);
                }
                Self::collect_expressions_evidence(condition, result);
                Self::collect_expressions_semantic(iterator, result);
                for extra in extra_iterators.iter() {
                    Self::collect_expressions_semantic(extra, result);
                }
                Self::collect_expressions_statement(body, result);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::collect_expressions_evidence(selector, result);
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase {
                        matches: case_matches,
                        body,
                        ..
                    } = case
                    {
                        for m in case_matches.iter() {
                            Self::collect_expressions_node(m, result);
                        }
                        Self::collect_expressions_statement(body, result);
                    } else {
                        Self::collect_expressions_statement(case, result);
                    }
                }
                Self::collect_expressions_statement(default, result);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                if let Some(caught) = exception {
                    Self::collect_expressions_evidence(caught, result);
                }
                Self::collect_expressions_statement(body, result);
                Self::collect_expressions_statement(handler, result);
                if !catches.is_empty() {
                    for clause in catches.iter() {
                        if let Some(clause_ex) = &clause.exception {
                            Self::collect_expressions_evidence(clause_ex, result);
                        }
                        if let Some(filter) = &clause.filter {
                            Self::collect_expressions_evidence(filter, result);
                        }
                        Self::collect_expressions_statement(&clause.body, result);
                    }
                }
                if let Some(fin) = finally {
                    Self::collect_expressions_statement(fin, result);
                }
            }
            _ => {}
        }
    }

    fn collect_expressions_semantic(
        statement: &khymics_core::ir::SemanticStatement,
        result: &mut Vec<SemanticExpression>,
    ) {
        for root in statement_roots(statement) {
            Self::collect_expressions_evidence(&root, result);
        }
    }

    fn collect_expressions_evidence(
        expression: &std::sync::Arc<SemanticExpression>,
        result: &mut Vec<SemanticExpression>,
    ) {
        Self::collect_expressions_node(expression.as_ref(), result);
    }

    /// C# `Expressions(SemanticExpression?)`: the node itself plus children —
    /// with the structured-lambda shortcut (no Rust face; lambda bodies are
    /// walked through their `body_statements` by the walk children instead).
    fn collect_expressions_node(
        expression: &SemanticExpression,
        result: &mut Vec<SemanticExpression>,
    ) {
        result.push(expression.clone());
        for child in expression_children(expression) {
            Self::collect_expressions_node(&child, result);
        }
    }
}

/// One `SemanticStatement.Assign` flattened out of the structured tree
/// (C# yields the record; callers read Target/Value/Evidence).
#[derive(Clone, Debug)]
struct LocalAssign {
    target: SemanticExpression,
    value: SemanticExpression,
    evidence: EvidenceSet,
}

/// C# `NestedLambdaBodies.Of(SemanticExpression)`: the structured body of
/// every lambda in the expression (the walk descends into structured
/// bodies, so nested lambdas are included), in walk order.
fn nested_lambda_bodies_of_expression(expression: &SemanticExpression) -> Vec<StructuredStatement> {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .filter_map(|item| lambda_structured_body(item))
        .collect()
}

/// C# `NestedLambdaBodies.Of(SemanticStatement)`: one walk over the
/// statement's expressions, each lambda's structured body once.
fn nested_lambda_bodies_of_statement(statement: &SemanticStatement) -> Vec<StructuredStatement> {
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .filter_map(|item| lambda_structured_body(item))
        .collect()
}

/// The `structured_body` of one expression when it is a lambda carrying
/// one (C# `.OfType<Lambda>().Select(StructuredBody).Where(not null)`).
fn lambda_structured_body(expression: &SemanticExpression) -> Option<StructuredStatement> {
    match &expression.kind {
        SemanticExpressionKind::Lambda {
            structured_body: Some(body),
            ..
        } => Some((**body).clone()),
        _ => None,
    }
}

fn push_for_assign(statement: &khymics_core::ir::SemanticStatement, result: &mut Vec<LocalAssign>) {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
        result.push(LocalAssign {
            target: (**target).clone(),
            value: (**value).clone(),
            evidence: statement.evidence.clone(),
        });
    }
}

/// The target expression of an assign, as a Local when it is one.
fn local_of_target(assign: &LocalAssign) -> Option<SemanticExpression> {
    if is_local_kind(&assign.target) {
        Some(assign.target.clone())
    } else {
        None
    }
}

/// `Assignments(body).Where(Target is Local).GroupBy(Id)` flattened to
/// `(id, assigns)` in first-seen order (C# `GroupBy` preserves key order;
/// the joins iterate dictionaries whose order is unspecified — the port
/// collects in encounter order, matching the observable join order of the
/// C# `Dictionary` for the sequential `Observe` calls).
fn group_local_assignments(assigns: &[LocalAssign]) -> Vec<(i32, Vec<LocalAssign>)> {
    let mut order: Vec<i32> = Vec::new();
    let mut groups: HashMap<i32, Vec<LocalAssign>> = HashMap::new();
    for assign in assigns {
        if let Some(local) = local_of_target(assign) {
            let Some(id) = local_id_of(&local) else {
                continue;
            };
            if !groups.contains_key(&id) {
                order.push(id);
            }
            groups.entry(id).or_default().push(assign.clone());
        }
    }
    order
        .into_iter()
        .map(|id| {
            let group = groups.remove(&id).unwrap_or_default();
            (id, group)
        })
        .collect()
}

/// Direct roots of a semantic statement (C# `Expressions(SemanticStatement)` head).
fn statement_roots(
    statement: &khymics_core::ir::SemanticStatement,
) -> Vec<Arc<SemanticExpression>> {
    use khymics_core::ir::SemanticExpressionWalk;
    // C#: Assign → Target+Value, Expression → Value, Return/Throw → Value,
    // StoreIntrinsic → Arguments, ConditionalBranch → Condition,
    // IndirectBranch → Target. SemanticExpressionWalk::roots is the same set.
    SemanticExpressionWalk::roots(statement)
}

/// Children of an expression node (C# `Expressions(SemanticExpression)` switch).
fn expression_children(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    use khymics_core::ir::SemanticExpressionWalk;
    SemanticExpressionWalk::children(expression)
}
