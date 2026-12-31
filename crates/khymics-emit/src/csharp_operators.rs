//! Port of `Khymics.Decompiler/Emit/CSharpOperators.cs`.
//!
//! 运算符方法的还原。C# 的 `a + b`、`x != null`、`(int)obscured` 在 IL 里都是
//! 普通静态调用（`op_Addition`、`op_Inequality`、`op_Implicit`），Unity 代码
//! 里到处都是这三种。照调用写出来是 `Vector3.op_Addition(a, b)`——编得过，但没人这么写源码。
//!
//! 发射端与桩声明端必须用同一套判定：调用点写成 `a + b` 而桩里只有个名叫
//! `op_Addition` 的静态方法，就是一条 CS0019。所以判定集中在这里，两边都问它。
//!
//! Naming: the C# class is `CSharpOperators` with PascalCase members
//! (`Classify`, `IsChecked`, …). The established Rust surface in this crate
//! is snake_case on the same struct (`classify`, `parameter_types`, …);
//! the C#-faithful surfaces are exposed under those snake_case names
//! (`is_checked`, `null_comparison`, `invert_equality`,
//! `is_native_integer_comparison`, `shape`, `counterpart`,
//! `must_produce_owner`). The E1 stub's `CSharpOperator { kind, token }`
//! gains the C# `Operator(Kind, Token, MetadataName)` third field as
//! `metadata_name`; every existing consumer reads only `kind`/`token`.

use std::sync::Arc;

use smallvec::SmallVec;

use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::{MethodKey, TypeKey};

use super::csharp_type_renderer::CSharpTypeRenderer;

/// <summary>运算符类别：决定发射形状，也决定桩该声明成什么。</summary>
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CSharpOperatorKind {
    Binary,
    Unary,
    Conversion,
}

/// C# `readonly record struct Operator(Kind Kind, string Token, string MetadataName)`.
#[derive(Clone, Debug)]
pub struct CSharpOperator {
    pub kind: CSharpOperatorKind,
    pub token: String,
    pub metadata_name: String,
}

/// C# `Shape(...)` result: `(Kind Kind, string Token, int Arity)?`.
#[derive(Clone, Debug)]
pub struct CSharpOperatorShape {
    pub kind: CSharpOperatorKind,
    pub token: &'static str,
    pub arity: i32,
}

// C# `Binaries` (StringComparer.Ordinal).
fn binary_token(metadata_name: &str) -> Option<&'static str> {
    Some(match metadata_name {
        "op_Addition" | "op_CheckedAddition" => "+",
        "op_Subtraction" | "op_CheckedSubtraction" => "-",
        "op_Multiply" | "op_CheckedMultiply" => "*",
        "op_Division" | "op_CheckedDivision" => "/",
        "op_Modulus" => "%",
        "op_BitwiseAnd" => "&",
        "op_BitwiseOr" => "|",
        "op_ExclusiveOr" => "^",
        "op_LeftShift" => "<<",
        "op_RightShift" => ">>",
        "op_UnsignedRightShift" => ">>>",
        "op_Equality" => "==",
        "op_Inequality" => "!=",
        "op_LessThan" => "<",
        "op_GreaterThan" => ">",
        "op_LessThanOrEqual" => "<=",
        "op_GreaterThanOrEqual" => ">=",
        _ => return None,
    })
}

// C# `Unaries` (StringComparer.Ordinal).
fn unary_token(metadata_name: &str) -> Option<&'static str> {
    Some(match metadata_name {
        "op_UnaryNegation" | "op_CheckedUnaryNegation" => "-",
        "op_UnaryPlus" => "+",
        "op_LogicalNot" => "!",
        "op_OnesComplement" => "~",
        "op_Increment" | "op_CheckedIncrement" => "++",
        "op_Decrement" | "op_CheckedDecrement" => "--",
        "op_True" => "true",
        "op_False" => "false",
        _ => return None,
    })
}

pub struct CSharpOperators;

impl CSharpOperators {
    /// <summary>C# 11 checked 运算符标记（仅外壳声明时需要输出 <c>checked</c> 关键字）。</summary>
    pub fn is_checked(metadata_name: &str) -> bool {
        matches!(
            metadata_name,
            "op_CheckedAddition"
                | "op_CheckedSubtraction"
                | "op_CheckedMultiply"
                | "op_CheckedDivision"
                | "op_CheckedUnaryNegation"
                | "op_CheckedIncrement"
                | "op_CheckedDecrement"
                | "op_CheckedExplicit"
        )
    }

    /// <summary>
    /// C# 对这两个的约束比别的一元运算符严：形参和返回类型都必须是宿主类型（CS0559）。
    /// 别的一元运算符只约束形参，返回什么都合法（<c>operator !</c> 返回 bool 很常见）。
    /// </summary>
    fn produces_owner(token: &str) -> bool {
        matches!(token, "++" | "--")
    }

    /// <summary><c>++</c> / <c>--</c> 的返回类型必须是宿主类型（CS0559）。</summary>
    pub fn must_produce_owner(token: &str) -> bool {
        Self::produces_owner(token)
    }

    /// C# `Pairs`: C# 要求这几组运算符成对声明（CS0216）。桩按对补，缺一半就编不过。
    fn counterpart_token(token: &str) -> Option<&'static str> {
        Some(match token {
            "==" => "!=",
            "!=" => "==",
            "<" => ">",
            ">" => "<",
            "<=" => ">=",
            ">=" => "<=",
            "true" => "false",
            "false" => "true",
            _ => return None,
        })
    }

    pub fn counterpart(token: &str) -> Option<String> {
        Self::counterpart_token(token).map(str::to_string)
    }

    /// <summary>
    /// metadata 方法名对应的运算符形状与形参个数（不是运算符名返回 null）。类型外壳按 metadata 声明运算符时问它，
    /// 跟调用点的 <see cref="Classify"/> 用同一张表。
    /// </summary>
    pub fn shape(metadata_name: &str) -> Option<CSharpOperatorShape> {
        if matches!(
            metadata_name,
            "op_Implicit" | "op_Explicit" | "op_CheckedExplicit"
        ) {
            return Some(CSharpOperatorShape {
                kind: CSharpOperatorKind::Conversion,
                token: if metadata_name == "op_Implicit" {
                    "implicit"
                } else {
                    "explicit"
                },
                arity: 1,
            });
        }

        if let Some(token) = binary_token(metadata_name) {
            return Some(CSharpOperatorShape {
                kind: CSharpOperatorKind::Binary,
                token,
                arity: 2,
            });
        }

        if let Some(token) = unary_token(metadata_name) {
            return Some(CSharpOperatorShape {
                kind: CSharpOperatorKind::Unary,
                token,
                arity: 1,
            });
        }

        None
    }

    /// <summary>
    /// 相等运算符里另一侧是 <c>null</c> 时，返回非 null 的那一侧。这一形状不需要用户定义
    /// 运算符——任何引用都能跟 null 比——所以发射端写成 <c>x != null</c>，桩也不必补。
    /// 两端都得问同一个判定，否则会补出用不上的桩、或者写出没有声明的运算符。
    /// </summary>
    pub fn null_comparison(call: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return None;
        };
        if arguments.len() != 2 {
            return None;
        }

        match (Self::is_null(&arguments[0]), Self::is_null(&arguments[1])) {
            (true, false) => Some(arguments[1].clone()),
            (false, true) => Some(arguments[0].clone()),
            _ => None,
        }
    }

    /// <summary>
    /// <c>!(x != null)</c> 是源码里的 <c>x == null</c>。il2cpp 把引用比较降成
    /// <c>op_Inequality</c>，结构化取反时只套了一层 <c>!</c>，发射就会写成
    /// <c>!(clip != null)</c>。
    /// </summary>
    pub fn invert_equality(call: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return None;
        };
        let name: &str = match method.as_ref() {
            Some(key) => &key.name,
            None => display_name.as_ref(),
        };
        if !matches!(name, "op_Equality" | "op_Inequality") {
            return None;
        }

        // 返回值不是布尔（例如 SqlInt32 / Unity.Mathematics.bool3 等三值/向量相等运算符）时不可互换 == 与 !=。
        if !matches!(
            call.ty,
            TypeConstraint::Integer { width: 1, .. } | TypeConstraint::Unknown { .. }
        ) {
            return None;
        }

        let flipped = if name == "op_Equality" {
            "op_Inequality"
        } else {
            "op_Equality"
        };
        let mut cloned = call.clone();
        if let SemanticExpressionKind::Call {
            method: m,
            display_name: d,
            ..
        } = &mut cloned.kind
        {
            if let Some(key) = m.as_mut() {
                key.name = Arc::from(flipped);
            }
            *d = Arc::from(flipped);
        }
        Some(cloned)
    }

    fn is_null(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        // `Constant { Value: null }` — a null constant of any type shape.
        if matches!(value, ConstValue::Null) {
            return true;
        }
        // `Constant { Value: { } value } && value is 0L or 0UL or 0
        //  && expression.Type is TypeConstraint.ManagedReference`
        matches!(
            value,
            ConstValue::I64(0) | ConstValue::U64(0) | ConstValue::I32(0)
        ) && matches!(expression.ty, TypeConstraint::ManagedReference { .. })
    }

    /// <summary>
    /// 调用点上的形参类型。il2cpp 的元数据不总给得出形参表，缺的时候按实参定型算。
    /// 发射端和桩声明端必须用同一份：一边按实参算出运算符、另一边因为形参表是空的而补了个
    /// 静态方法，写出来的 <c>a + b</c> 就没有声明接得住（CS0019、CS0023）。
    /// </summary>
    pub fn parameter_types(call: &SemanticExpression) -> SmallVec<[TypeConstraint; 4]> {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return SmallVec::new();
        };
        if parameter_types.is_empty() && !arguments.is_empty() {
            arguments
                .iter()
                .map(|argument| argument.ty.clone())
                .collect()
        } else {
            parameter_types.iter().cloned().collect()
        }
    }

    /// <summary><c>System.IntPtr</c> / <c>System.UIntPtr</c> 的 <c>==</c> / <c>!=</c>：C# 9 起就是 nint / nuint 上的内建比较。</summary>
    pub fn is_native_integer_comparison(method: &MethodKey) -> bool {
        matches!(method.name.as_ref(), "op_Equality" | "op_Inequality")
            && method.generic_arity == 0
            && Self::is_native_integer_declaring_type(&method.declaring_type)
    }

    pub fn is_native_integer_declaring_type(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && matches!(ty.name.as_ref(), "IntPtr" | "UIntPtr")
    }

    /// <summary>
    /// 这次调用能不能写成运算符。只看名字不够：形参个数要对得上，而且 C# 规定运算符必须声明在
    /// 某个操作数的类型上——形参全是 <c>object</c>（定型没收敛）时补不出合法的桩，那种照旧写成
    /// 静态调用，编得过而且不骗人。
    /// </summary>
    pub fn classify(
        method: &MethodKey,
        argument_count: i32,
        has_receiver: bool,
        parameter_types: &[TypeConstraint],
        return_type: &TypeConstraint,
    ) -> Option<CSharpOperator> {
        if has_receiver || method.generic_arity != 0 {
            return None;
        }

        let owner = CSharpTypeRenderer::render_name_key(&method.declaring_type);
        if matches!(
            method.name.as_ref(),
            "op_Implicit" | "op_Explicit" | "op_CheckedExplicit"
        ) {
            if argument_count == 1
                && Self::is_native_integer_declaring_type(&method.declaring_type)
                && Self::convertible_name_opt(return_type).is_some()
            {
                return Some(CSharpOperator {
                    kind: CSharpOperatorKind::Conversion,
                    token: "explicit".to_string(),
                    metadata_name: method.name.to_string(),
                });
            }
            let to = Self::convertible_name_opt(return_type)?;
            let operand = Self::operand(parameter_types);
            // C#: argumentCount == 1 && Convertible(returnType, out var to)
            //      && Operand(parameterTypes, out var from) && to.TrimEnd('?') != from.TrimEnd('?')
            //      && (to == owner || from == owner || IsOwner(returnType, ...) || IsOwner(parameterTypes[0], ...))
            let from = operand?;
            return (argument_count == 1
                && to.trim_end_matches('?') != from.trim_end_matches('?')
                && (to == owner
                    || from == owner
                    || Self::is_owner(return_type, &method.declaring_type)
                    || Self::is_owner(&parameter_types[0], &method.declaring_type)))
            .then(|| CSharpOperator {
                kind: CSharpOperatorKind::Conversion,
                token: "explicit".to_string(),
                metadata_name: method.name.to_string(),
            });
        }

        // System.IntPtr / UIntPtr 的判等：IR 里它们就是 64 位整数（C# 的 nint / nuint），`IntPtr.op_Equality(a, b)` 是内建的 `a == b`。
        // 按「至少一侧是宿主类型」看，两侧都写成了整数、对不上宿主，以前留成显式调运算符方法（CS0571）。
        if argument_count == 2
            && Self::is_native_integer_declaring_type(&method.declaring_type)
        {
            if let Some(native_binary) = binary_token(method.name.as_ref()) {
                return Some(CSharpOperator {
                    kind: CSharpOperatorKind::Binary,
                    token: native_binary.to_string(),
                    metadata_name: method.name.to_string(),
                });
            }
        }

        if let Some(binary) = binary_token(method.name.as_ref()) {
            return (argument_count == 2
                && Self::declares(parameter_types, 2, &owner, &method.declaring_type).is_some())
            .then(|| CSharpOperator {
                kind: CSharpOperatorKind::Binary,
                token: binary.to_string(),
                metadata_name: method.name.to_string(),
            });
        }

        if let Some(unary) = unary_token(method.name.as_ref()) {
            if argument_count != 1
                || Self::declares(parameter_types, 1, &owner, &method.declaring_type).is_none()
            {
                return None;
            }

            return (!Self::produces_owner(unary)
                || (Self::nameable(return_type).is_some_and(|produced| {
                    produced == owner || Self::is_owner(return_type, &method.declaring_type)
                })))
            .then(|| CSharpOperator {
                kind: CSharpOperatorKind::Unary,
                token: unary.to_string(),
                metadata_name: method.name.to_string(),
            });
        }

        None
    }

    /// <summary>
    /// 这一端就是宿主类型（按定义比）：泛型宿主的运算符声明在定义上（<c>StyleEnum&lt;T&gt;.implicit operator StyleEnum&lt;T&gt;(StyleKeyword)</c>），
    /// 调用点上两端写的是实例（<c>StyleEnum&lt;DisplayStyle&gt;</c>），按写出来的名字比对不上定义的名字。
    /// </summary>
    fn is_owner(ty: &TypeConstraint, owner: &TypeKey) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: held, .. } => TypeKey::same_definition(held, owner),
            TypeConstraint::ManagedReference { ty: Some(held), .. } => {
                TypeKey::same_definition(held, owner)
            }
            TypeConstraint::ManagedByRef {
                direction: khymics_core::ir::ByRefDirection::In,
                ty: Some(held),
                ..
            } => TypeKey::same_definition(held, owner),
            _ => false,
        }
    }

    /// <summary>
    /// 转换运算符的操作数类型名。这里不查宿主：C# 只要求转换的两端之一是宿主类型
    /// （<c>implicit operator ObscuredInt(int)</c> 是合法声明），查形参会把"转成宿主"
    /// 那个方向全判死，而 Unity 代码里恰恰到处都是这个方向。方向由调用方按两端一起判。
    /// </summary>
    fn operand(parameter_types: &[TypeConstraint]) -> Option<String> {
        if parameter_types.is_empty() || parameter_types.len() != 1 {
            return None;
        }
        Self::convertible_name_opt(&parameter_types[0])
    }

    /// <summary>
    /// 转换运算符的一端：能写出名字，或者是可空值类型（<c>int?</c>）。C# 对用户定义转换的约束是去掉可空之后两端不同、
    /// 其中一端是宿主（ECMA-334 §15.10.4）——<c>implicit operator int?(JSONNode aNode)</c> 是合法声明，SimpleJSON 就有一整组；
    /// 只按返回类型区分的这组写成普通方法，彼此就是重复成员（CS0111）。
    /// </summary>
    fn convertible_name_opt(ty: &TypeConstraint) -> Option<String> {
        if let Some(name) = Self::nameable(ty) {
            return Some(name);
        }
        let name = CSharpTypeRenderer::render_name(ty);
        // `name.EndsWith('?') && name.IndexOf('?') == name.Length - 1 && name.Length > 1 && name[..^1] is not ("object" or "void")`
        if name.ends_with('?')
            && name.find('?') == Some(name.len() - 1)
            && name.len() > 1
            && !matches!(&name[..name.len() - 1], "object" | "void")
        {
            Some(name)
        } else {
            None
        }
    }

    /// <summary>
    /// 形参解析齐了、都能写出名字，而且至少有一个就是宿主类型——这正是 C# 对二元和一元运算符
    /// 声明的要求（CS0563、CS0562）。<paramref name="first"/> 带回第一个形参的类型名。
    /// 宿主之外的那个操作数可以是 <c>object</c>：<c>operator ==(JSONNode a, object b)</c> 是合法声明，
    /// 宿主占着一侧也就不存在"定型没收敛、补不出合法桩"的问题；只有转换运算符不许经过 object（CS0553）。
    /// </summary>
    fn declares(
        parameter_types: &[TypeConstraint],
        count: usize,
        owner: &str,
        declaring: &TypeKey,
    ) -> Option<String> {
        if parameter_types.is_empty() || parameter_types.len() != count {
            return None;
        }

        let mut names: Vec<String> = Vec::with_capacity(count);
        for index in 0..count {
            let name = CSharpTypeRenderer::render_name(&parameter_types[index]);
            // C#: `!Nameable(parameterTypes[index], out var name) && name != "object"` → false.
            // Nameable renders the same name, so this is `name is "object"` allowed
            // alongside nameable names; `void`/empty/`?`-bearing names fail.
            let nameable = !matches!(name.as_str(), "object" | "void" | "") && !name.contains('?');
            if !nameable && name != "object" {
                return None;
            }
            names.push(name);
        }

        let first = names.first().cloned()?;
        if names.iter().any(|name| name == owner)
            || parameter_types
                .iter()
                .any(|ty| Self::is_owner(ty, declaring))
        {
            Some(first)
        } else {
            None
        }
    }

    /// <summary>
    /// 能不能作为运算符的操作数类型写出来。<c>object</c> 说明定型没收敛到具体类型，
    /// 拿它声明运算符一定非法；<c>void</c>、空名同理。
    /// </summary>
    fn nameable(ty: &TypeConstraint) -> Option<String> {
        if let TypeConstraint::ManagedByRef { direction, .. } = ty {
            if !matches!(direction, khymics_core::ir::ByRefDirection::In) {
                return None;
            }
            let name = CSharpTypeRenderer::render_by_ref_element_name(ty)?;
            return (!matches!(name.as_str(), "object" | "void" | "") && !name.contains('?'))
                .then_some(name);
        }
        let name = CSharpTypeRenderer::render_name(ty);
        (!matches!(name.as_str(), "object" | "void" | "") && !name.contains('?')).then_some(name)
    }
}
