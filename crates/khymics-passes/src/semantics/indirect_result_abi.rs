//! Port of `Khymics.Decompiler/Semantics/IndirectResultAbi.cs`.

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_frontend::disasm::aapcs64_models::Aapcs64Type;

use super::semantic_resolvers::{AbiLayoutClassifier, IInstanceFieldLookup};

/// AAPCS64 §6.9 的间接结果位置寄存器 x8：只有大于 16 字节的非 HFA/HVA 复合类型经它返回，别的返回类型下 x8 只是
/// 普通的临时寄存器——clang 常拿它暂存地址（栈传实参 `str x8, [sp]` 里的 out 槽地址就在 x8 里）。
pub struct IndirectResultAbi;

impl IndirectResultAbi {
    pub fn may_return_indirectly(ty: Option<&TypeConstraint>) -> bool {
        match ty {
            None => true,
            Some(TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }) => true,
            Some(TypeConstraint::ManagedReference { ty: None, .. }) => true,
            Some(TypeConstraint::ManagedReference { ty: Some(key), .. }) => {
                (key.namespace.as_ref() == "System" && key.name.as_ref() == "Object")
                    // `List<T>.get_Item` 的 T：实参可能是大值类型（只有方法表的转储里调用只认得出定义，实例要到接收者定型才知道）。
                    || is_type_parameter(key)
            }
            Some(TypeConstraint::ManagedValue { ty, .. }) => !is_primitive_key(ty),
            _ => false,
        }
    }

    /// 解出的返回类型下还可能是间接返回时保留 `structure_return`，否则丢掉。
    pub fn admit(
        return_type: Option<&TypeConstraint>,
        structure_return: Option<Arc<SemanticExpression>>,
        abi: Option<&dyn AbiLayoutClassifier>,
    ) -> Option<Arc<SemanticExpression>> {
        let structure_return = structure_return?;
        if !Self::may_return_indirectly(return_type) {
            return None;
        }
        // 值类型量得出布局时不用猜：只有大于 16 字节的非 HFA 才走 x8。
        if let Some(TypeConstraint::ManagedValue { .. }) = return_type
            && let Some(layout) =
                abi.and_then(|abi| abi.try_classify_value_type_return(return_type.unwrap()))
            && !is_indirect_structure_return(Some(&layout))
        {
            return None;
        }
        Some(structure_return)
    }

    /// 放不进寄存器的值类型形参（大于 16 字节的非 HFA）在寄存器里是指向调用方副本的指针（AAPCS64 B.4）。
    pub fn is_pointer_to_caller_copy(
        value: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let SemanticExpressionKind::Parameter { .. } = &value.kind else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: key, .. } = &value.ty else {
            return false;
        };
        let Some(lookup) = lookup else { return false };
        let arm32 = khymics_frontend::disasm::call_abi::is_arm32();
        lookup.unboxed_instance_size(key, None).is_some_and(|s| {
            if arm32 {
                s > 16
            } else {
                s > 16 && !lookup.classify(&value.ty).is_homogeneous_aggregate()
            }
        })
    }

    pub fn is_primitive(managed: &TypeConstraint) -> bool {
        let TypeConstraint::ManagedValue { ty, .. } = managed else {
            return false;
        };
        is_primitive_key(ty)
    }
}

fn is_primitive_key(ty: &khymics_core::model::TypeKey) -> bool {
    ty.namespace.as_ref() == "System"
        && ty.generic_arguments.is_empty()
        && matches!(
            ty.name.as_ref(),
            "Void"
                | "Boolean"
                | "Char"
                | "SByte"
                | "Byte"
                | "Int16"
                | "UInt16"
                | "Int32"
                | "UInt32"
                | "Int64"
                | "UInt64"
                | "IntPtr"
                | "UIntPtr"
                | "Single"
                | "Double"
        )
}

fn is_type_parameter(key: &khymics_core::model::TypeKey) -> bool {
    // NOTE(port): C# `SharedGenericUseFolding.IsTypeParameter` (F3/F5 family,
    // not yet ported). Heuristic-equivalent for bare names without assembly:
    // a parameter key carries no assembly. Full check deferred to that family.
    key.assembly.is_empty()
}

/// 非 HFA/HVA、大于 16 字节：AAPCS64 间接结果。(`Metadata.ValueTypeAbiLayout.IsIndirectStructureReturn`)
pub(crate) fn is_indirect_structure_return(ty: Option<&Aapcs64Type>) -> bool {
    // Delegates to the canonical frontend port (see khymics-frontend).
    khymics_frontend::metadata::value_type_abi_layout::is_indirect_structure_return(ty)
}
