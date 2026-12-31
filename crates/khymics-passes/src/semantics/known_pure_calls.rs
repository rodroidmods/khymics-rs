//! Port of `Khymics.Decompiler/Semantics/KnownPureCalls.cs`.
//!
//! 已知纯 API 的分类表（BCL / UnityEngine 数学与值类型查询，2020–6000）。

use khymics_core::ir::{
    ByRefDirection, CallDispatch, SemanticExpression, SemanticExpressionKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

pub struct KnownPureCalls;

impl KnownPureCalls {
    pub fn is_pure(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            receiver, method, ..
        } = &call.kind
        else {
            return false;
        };
        if receiver.is_some() {
            return false;
        }
        let Some(method) = method else {
            return false;
        };
        let owner = &method.declaring_type;
        (Self::is_pure_owner(&owner.namespace, &owner.name)
            || Self::is_pure_float_predicate(&owner.namespace, &owner.name, &method.name)
            || Self::is_known_pure_operator(&owner.namespace, &owner.name, &method.name))
            && !Self::passes_by_reference(call)
    }

    /// BCL / Unity 已知纯运算符（`UnityEngine.Object.op_Implicit/op_Equality`、`string.op_Equality` 等）。
    fn is_known_pure_operator(ns: &str, type_name: &str, method_name: &str) -> bool {
        method_name.starts_with("op_")
            && ((ns == "UnityEngine"
                && type_name == "Object"
                && matches!(method_name, "op_Implicit" | "op_Equality" | "op_Inequality"))
                || (ns == "System"
                    && matches!(
                        type_name,
                        "String"
                            | "Type"
                            | "Guid"
                            | "DateTime"
                            | "DateTimeOffset"
                            | "TimeSpan"
                            | "Decimal"
                            | "IntPtr"
                            | "UIntPtr"
                    )
                    && matches!(
                        method_name,
                        "op_Equality"
                            | "op_Inequality"
                            | "op_LessThan"
                            | "op_LessThanOrEqual"
                            | "op_GreaterThan"
                            | "op_GreaterThanOrEqual"
                            | "op_Implicit"
                            | "op_Explicit"
                    )))
    }

    /// 值类型上的纯查询（`v.magnitude`、`Nullable<T>.HasValue` / `GetValueOrDefault()`）。
    pub fn is_pure_value_getter(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: Some(method),
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        if !arguments.is_empty() {
            return false;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return false;
        };
        let name = method.name.as_ref();
        (name.starts_with("get_")
            && owner.namespace.as_ref() == "UnityEngine"
            && matches!(
                owner.name.as_ref(),
                "Vector2"
                    | "Vector3"
                    | "Vector4"
                    | "Quaternion"
                    | "Color"
                    | "Color32"
                    | "Vector2Int"
                    | "Vector3Int"
                    | "Rect"
                    | "RectInt"
                    | "Bounds"
                    | "BoundsInt"
            ))
            || (owner.namespace.as_ref() == "System"
                && owner.name.as_ref() == "Nullable`1"
                && matches!(name, "get_HasValue" | "GetValueOrDefault"))
    }

    /// `Nullable<T>.GetValueOrDefault(defaultValue)` 这类带一个默认值的纯查询。
    pub fn is_pure_value_query(call: &SemanticExpression) -> bool {
        if Self::is_pure_value_getter(call) {
            return true;
        }
        let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            method: Some(method),
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        arguments.len() == 1
            && method.name.as_ref() == "GetValueOrDefault"
            && matches!(
                &receiver.ty,
                TypeConstraint::ManagedValue { ty: owner, .. }
                    if owner.namespace.as_ref() == "System" && owner.name.as_ref() == "Nullable`1"
            )
    }

    /// 只读查询：Unity getter（`Time.deltaTime`、`transform.position`）与 `List<T>` 访问器。
    pub fn is_read_only(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method: Some(method),
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        let owner = &method.declaring_type;
        let name = method.name.as_ref();
        if Self::is_list_accessor(call, owner, name) {
            return true;
        }
        let in_unity_assembly = owner.assembly.as_ref() == "UnityEngine.dll"
            || (owner.assembly.as_ref().starts_with("UnityEngine.")
                && owner.assembly.as_ref().ends_with("Module.dll")
                && !matches!(
                    owner.assembly.as_ref(),
                    "UnityEngine.UIElementsModule.dll" | "UnityEngine.IMGUIModule.dll"
                ));
        in_unity_assembly
            && owner.namespace.as_ref().starts_with("UnityEngine")
            && ((name.starts_with("get_")
                && !matches!(
                    name,
                    "get_material"
                        | "get_materials"
                        | "get_materialTemplate"
                        | "get_mesh"
                        | "get_mainAsset"
                        | "get_realtimeSinceStartup"
                        | "get_realtimeSinceStartupAsDouble"
                        | "get_unscaledTime"
                        | "get_unscaledTimeAsDouble"
                        | "get_frameCount"
                        | "get_renderedFrameCount"
                        | "get_asset"
                        | "get_allAssets"
                        | "get_data"
                        | "get_text"
                )
                && !matches!(
                    owner.name.as_ref(),
                    "Random"
                        | "Input"
                        | "AssetBundleRequest"
                        | "ResourceRequest"
                        | "UnityWebRequest"
                        | "DownloadHandler"
                        | "WWW"
                        | "AsyncOperation"
                ))
                || (owner.name.as_ref() == "Transform"
                    && matches!(
                        name,
                        "TransformPoint"
                            | "InverseTransformPoint"
                            | "TransformDirection"
                            | "InverseTransformDirection"
                            | "TransformVector"
                            | "InverseTransformVector"
                    ))
                || (name == "GetComponent" && arguments.len() <= 1))
    }

    /// BCL `List<T>` 的 `Count` / `Item` 访问器（非接口派发）。
    fn is_list_accessor(call: &SemanticExpression, owner: &TypeKey, name: &str) -> bool {
        let SemanticExpressionKind::Call {
            dispatch,
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        Self::is_list_type(owner)
            && *dispatch != CallDispatch::Interface
            && ((name == "get_Item" && arguments.len() == 1)
                || (name == "get_Count" && arguments.is_empty()))
    }

    pub fn reads_managed_memory(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
        else {
            return false;
        };
        Self::is_list_accessor(call, &method.declaring_type, &method.name)
    }

    fn is_list_type(owner: &TypeKey) -> bool {
        owner.namespace.as_ref() == "System.Collections.Generic"
            && owner.name.as_ref() == "List`1"
            && TypeKey::is_core_lib_assembly(&owner.assembly)
    }

    /// 已知纯调用是否可能抛异常。
    pub fn cannot_throw(call: &SemanticExpression) -> bool {
        if !Self::is_pure(call) {
            return false;
        }
        let SemanticExpressionKind::Call {
            method: Some(method),
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        let owner = &method.declaring_type;
        let name = method.name.as_ref();
        Self::is_pure_float_predicate(&owner.namespace, &owner.name, name)
            || (Self::is_known_pure_operator(&owner.namespace, &owner.name, name)
                && name != "op_Explicit")
            || if owner.namespace.as_ref() == "UnityEngine" {
                arguments.iter().all(|argument| {
                    matches!(
                        argument.ty,
                        TypeConstraint::Float { .. }
                            | TypeConstraint::Integer { .. }
                            | TypeConstraint::ManagedValue { .. }
                    )
                }) && !(name == "Abs"
                    && arguments
                        .iter()
                        .any(|argument| matches!(argument.ty, TypeConstraint::Integer { .. })))
            } else {
                !matches!(name, "Sign" | "Clamp")
                    && (arguments
                        .iter()
                        .all(|argument| matches!(argument.ty, TypeConstraint::Float { .. }))
                        || matches!(name, "Max" | "Min"))
            }
    }

    /// IEEE 754 谓词（`float.IsNaN` / `double.IsInfinity` 等）。
    fn is_pure_float_predicate(ns: &str, type_name: &str, method_name: &str) -> bool {
        ns == "System"
            && matches!(type_name, "Single" | "Double")
            && matches!(
                method_name,
                "IsNaN"
                    | "IsInfinity"
                    | "IsFinite"
                    | "IsPositiveInfinity"
                    | "IsNegativeInfinity"
                    | "IsNormal"
                    | "IsSubnormal"
                    | "IsNegative"
            )
    }

    /// 静态字段是不是编译期常量类来源（`Vector3.zeroVector`、`Mathf.Epsilon`）。
    pub fn is_constant_field(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field { key, is_static, .. } = &field.kind else {
            return false;
        };
        *is_static && Self::is_pure_owner(&key.declaring_type.namespace, &key.declaring_type.name)
    }

    /// 纯构造（`new Vector3(x, y, z)`、`new Color(r, g, b, a)`、ValueTuple 等）。
    pub fn is_pure_new_object(created: &SemanticExpression) -> bool {
        let SemanticExpressionKind::NewObject {
            object_type,
            members,
            collection_items,
            ..
        } = &created.kind
        else {
            return false;
        };
        (object_type.namespace.as_ref() == "UnityEngine"
            && matches!(
                object_type.name.as_ref(),
                "Vector2" | "Vector3" | "Vector4" | "Quaternion" | "Color"
            ))
            || (object_type.namespace.as_ref() == "System"
                && matches!(
                    object_type.name.as_ref(),
                    "ValueTuple`1"
                        | "ValueTuple`2"
                        | "ValueTuple`3"
                        | "ValueTuple`4"
                        | "ValueTuple`5"
                        | "ValueTuple`6"
                        | "ValueTuple`7"
                        | "ValueTuple`8"
                ))
            || (object_type.namespace.as_ref() == "System.Collections.Generic"
                && object_type.name.as_ref() == "KeyValuePair`2")
            || (matches!(created.ty, TypeConstraint::ManagedValue { .. })
                && !members.is_empty()
                && collection_items.is_empty())
    }

    fn is_pure_owner(ns: &str, name: &str) -> bool {
        (ns == "System" && matches!(name, "Math" | "MathF"))
            || (ns == "UnityEngine"
                && matches!(
                    name,
                    "Mathf" | "Vector2" | "Vector3" | "Vector4" | "Quaternion" | "Color"
                ))
    }

    /// 有没有 ref / out 实参（`in` 只读引用不算）。
    fn passes_by_reference(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        if parameter_types.is_empty() {
            !arguments.is_empty()
                && method.as_ref().is_some_and(|method| {
                    matches!(
                        method.name.as_ref(),
                        "DivRem"
                            | "BigMul"
                            | "SmoothDamp"
                            | "SmoothDampAngle"
                            | "OrthoNormalize"
                            | "RGBToHSV"
                    )
                })
        } else {
            parameter_types.iter().any(|ty| {
                matches!(
                    ty,
                    TypeConstraint::ManagedByRef { direction, .. }
                        if *direction != ByRefDirection::In
                )
            })
        }
    }
}
