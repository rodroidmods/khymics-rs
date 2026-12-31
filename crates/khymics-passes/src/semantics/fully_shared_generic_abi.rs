//! Port of `Khymics.Decompiler/Semantics/FullySharedGenericAbi.cs`.
//!
//! Unity 2021.2 起完整泛型共享（full generic sharing）的本机调用约定。

use khymics_core::ir::{ManagedArrayType, SsaMethod, TypeConstraint};
use khymics_core::model::{MethodKey, TypeKey};

use super::semantic_resolvers::{IInstanceFieldLookup, SemanticMethodModel};

pub const ANY_TYPE_NAME: &str = "__Il2CppFullySharedGenericType";
pub const STRUCT_TYPE_NAME: &str = "__Il2CppFullySharedGenericStructType";
pub const SHARED_OBJECT_TYPE_NAME: &str = "__Il2CppSharedObjectType";
pub const ANY_TYPEDEF_NAME: &str = "Il2CppFullySharedGenericAny";
pub const STRUCT_TYPEDEF_NAME: &str = "Il2CppFullySharedGenericStruct";

pub struct FullySharedGenericAbi;

impl FullySharedGenericAbi {
    pub fn returns_by_hidden_buffer(method: &MethodKey, return_type: &TypeConstraint) -> bool {
        Self::is_open_shared_return(return_type) && Self::is_fully_shared_generic_method(method)
    }

    pub fn is_fully_shared_generic_method(method: &MethodKey) -> bool {
        if Self::contains_marker(Some(&method.name))
            || Self::is_fully_shared_generic_type(&method.declaring_type)
        {
            return true;
        }

        method
            .generic_arguments
            .iter()
            .any(Self::is_fully_shared_generic_type)
    }

    pub fn is_fully_shared_generic_type(ty: &TypeKey) -> bool {
        if Self::contains_marker(Some(&ty.name)) || Self::contains_marker(Some(&ty.namespace)) {
            return true;
        }

        ty.generic_arguments
            .iter()
            .any(Self::is_fully_shared_generic_type)
    }

    pub fn contains_marker(text: Option<&str>) -> bool {
        let Some(text) = text.filter(|text| !text.is_empty()) else {
            return false;
        };

        text.contains(ANY_TYPE_NAME)
            || text.contains(STRUCT_TYPE_NAME)
            || text.contains(ANY_TYPEDEF_NAME)
            || text.contains(STRUCT_TYPEDEF_NAME)
    }

    /// 返回类型的体积随共享的 T 变：完全共享的方法体里这样的返回值走隐藏缓冲。
    pub(crate) fn is_open_shared_return(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_type_parameter(key)
                    || (!ManagedArrayType::is_array_key(key)
                        && (Self::contains_marker(Some(&key.name))
                            || Self::contains_marker(Some(&key.namespace))))
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                Self::is_type_parameter(key) || Self::layout_varies_with_shared(key)
            }
            _ => false,
        }
    }

    /// 值类型的布局随共享的 T 变。
    pub fn layout_varies_with_shared(key: &TypeKey) -> bool {
        !ManagedArrayType::is_array_key(key)
            && !Self::is_fixed_layout_generic_struct(key)
            && (Self::is_type_parameter(key)
                || Self::contains_marker(Some(&key.name))
                || Self::contains_marker(Some(&key.namespace))
                || key
                    .generic_arguments
                    .iter()
                    .any(Self::layout_varies_with_shared))
    }

    /// 优先按 metadata 实例字段图判定，无 metadata 视图时回退静态启发式。
    pub fn layout_varies_with_shared_lookup(
        key: &TypeKey,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> bool {
        lookup
            .and_then(|lookup| lookup.layout_varies_with_generic_parameter(key, context))
            .unwrap_or_else(|| Self::layout_varies_with_shared(key))
    }

    pub(crate) fn is_fixed_layout_generic_struct(key: &TypeKey) -> bool {
        (key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Span`1" | "ReadOnlySpan`1" | "Memory`1" | "ReadOnlyMemory`1" | "ArraySegment`1"
            ))
            || (key.namespace.as_ref() == "System.Runtime.CompilerServices"
                && key.name.as_ref() == "ByReference`1")
            || (key.namespace.as_ref() == "Unity.Collections"
                && matches!(
                    key.name.as_ref(),
                    "NativeArray`1" | "NativeSlice`1" | "NativeList`1"
                ))
    }

    fn is_type_parameter(ty: &TypeKey) -> bool {
        is_type_parameter(ty)
    }

    /// 方法体按运行期事实特化时，隐藏的返回缓冲换成了私有帧槽：这份方法体对后面各层就是一个按标准约定返回的方法。
    pub fn with_private_return_buffer(
        method: &SsaMethod,
        model: SemanticMethodModel,
    ) -> SemanticMethodModel {
        let has_return_buffer = method.blocks.get(&method.entry_block).is_some_and(|entry| {
            entry.operations.iter().any(|operation| {
                operation
                    .attributes
                    .as_ref()
                    .is_some_and(|attributes| attributes.contains_key("return-buffer"))
            })
        });
        if model.returns_through_shared_buffer() && has_return_buffer {
            SemanticMethodModel {
                shared_generic_return_value: None,
                shared_generic_return_stack_offset: None,
                ..model
            }
        } else {
            model
        }
    }
}

/// `SharedGenericUseFolding.IsTypeParameter`.
pub fn is_type_parameter(ty: &TypeKey) -> bool {
    ty.namespace.is_empty()
        && (ty.name.as_ref() == "T"
            || (ty.name.len() > 1
                && ty.name.as_bytes()[0] == b'T'
                && ty.name[1..].bytes().all(|byte| byte.is_ascii_digit())))
}
