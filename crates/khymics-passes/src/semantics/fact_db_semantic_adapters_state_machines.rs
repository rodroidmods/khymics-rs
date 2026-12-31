//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.StateMachines.cs`.
//!
//! `FactDbSemanticAdapters` 是 partial 类：中央类型与事实库字段在 F8 的
//! `fact_db_semantic_adapters.rs` 基文件里，本文件是其又一个 `impl` 块。

use khymics_core::ir::TypeConstraint;
use khymics_core::model::{MethodKey, TypeKey};
use khymics_core::evidence::EvidenceSet;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::i_state_machine_attribute_lookup::{
    IStateMachineAttributeLookup, StateMachineAttributeKind,
};

impl FactDbSemanticAdapters {
    /// 读取 `[AsyncStateMachine]` / `[IteratorStateMachine]` /
    /// `[AsyncIteratorStateMachine]` 特性里的 `typeof(StateMachine)`。
    /// C# 的 `out` 参数在 Rust 里是 `Option<(kind, type)>` 返回值。
    // NOTE(port): 已按 F8 基文件实际表面接线（`find_method` / `type_from_index`），
    // 仍缺两样东西（精确缺失成员，见下）：
    // 1. 前端 `CustomAttributeCatalog::try_get_state_machine_type(declaring_type_index, method_token)
    //    -> Option<(attr_name, type_index)>`：frontend 的 catalog 切片只解码了
    //    `[InlineArrayAttribute]`，没有状态机特性查询；基文件 `custom_attributes`
    //    槽已换型为 `Arc<CustomAttributeCatalog<'static>>` 并有
    //    `custom_attributes()` 访问器，缺的是 catalog 上的状态机查询本身。
    // 2. C# 的 `MethodDefinitionsFor(host)`（一个键的全部定义，含泛型实例化）：
    //    基文件只有 `find_method`（唯一定义）。多定义时的逐个尝试待其补齐。
    // `ResolveType(typeIndex)` 的等价物是基文件的 `type_from_index`（已存在）。
    pub fn try_get_state_machine_impl(
        &self,
        host_method: &MethodKey,
    ) -> Option<(StateMachineAttributeKind, TypeKey)> {
        let catalog = self.custom_attributes()?;
        let definition = self.find_method(host_method)?;
        let token = definition.value.token?;
        let (attr_name, type_index) = catalog
            .try_get_state_machine_type(definition.value.declaring_type_index, token)?;
        let resolved = self.type_from_index(type_index, EvidenceSet::empty());
        let machine_key = match resolved {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key),
            _ => None,
        }?;
        if machine_key.name.is_empty() {
            return None;
        }
        let kind = state_machine_kind_of(&attr_name);
        if kind == StateMachineAttributeKind::Unknown {
            return None;
        }
        Some((kind, machine_key))
    }
}

impl IStateMachineAttributeLookup for FactDbSemanticAdapters {
    fn try_get_state_machine(
        &self,
        host_method: &MethodKey,
    ) -> Option<(StateMachineAttributeKind, TypeKey)> {
        self.try_get_state_machine_impl(host_method)
    }
}

/// C# switch 的纯映射部分（attrName → kind），与基文件接线无关，先行给出。
#[allow(dead_code)]
pub(crate) fn state_machine_kind_of(attr_name: &str) -> StateMachineAttributeKind {
    match attr_name {
        "AsyncStateMachineAttribute" => StateMachineAttributeKind::Async,
        "IteratorStateMachineAttribute" => StateMachineAttributeKind::Iterator,
        "AsyncIteratorStateMachineAttribute" => StateMachineAttributeKind::AsyncIterator,
        _ => StateMachineAttributeKind::Unknown,
    }
}

/// C# 的 ManagedValue/ManagedReference/ManagedByRef 取键 switch。
#[allow(dead_code)]
pub(crate) fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
    match ty {
        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
        TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
        TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
        _ => None,
    }
}
