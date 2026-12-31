//! Port of `Khymics.Decompiler/Semantics/IRuntimeStructureFacts.cs`.

use std::sync::Arc;

use khymics_core::model::{MethodKey, TypeKey};
use khymics_frontend::profiles::Il2CppRuntimeLayout;

use super::semantic_resolvers::{DispatchMethodInfo, InstanceFieldBinding, MetadataUsageBinding};

/// 运行时一格里装的是哪种运行时对象。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RuntimeObjectKind {
    /// `Il2CppClass*`：TypeInfo 槽、RGCTX CLASS 项、il2cpp_defaults 的 *_class。
    Klass,
    /// `Il2CppType*`：Type 槽、RGCTX TYPE 项。`typeof(T)` / `ldtoken` 的句柄。
    TypeHandle,
    /// `MethodInfo*`：MethodDef / MethodRef / GenericMethod 槽、RGCTX METHOD 项。
    Method,
    /// `FieldInfo*`。
    Field,
    /// 字符串字面量对象。
    String,
}

/// 一格运行时对象：种类与它说的是哪个类型 / 方法 / 字段（沿用 metadata usage 的绑定）。
#[derive(Clone, Debug)]
pub struct RuntimeObject {
    pub kind: RuntimeObjectKind,
    pub binding: MetadataUsageBinding,
}

/// 推断「这颗值是哪个运行时结构」要用的全部事实。
pub trait IRuntimeStructureFacts {
    fn runtime_layout(&self) -> Option<Arc<Il2CppRuntimeLayout>>;

    /// `il2cpp_defaults` 表的地址。
    fn defaults_address(&self) -> Option<u64>;

    /// 重定位槽（GOT 等）里装填的目标地址。
    fn try_relocation_target(&self, slot: u64) -> Option<u64>;

    /// metadata usage 槽本身（不经 GOT）在运行时装着的对象。
    fn usage_slot(&self, slot: u64) -> Option<RuntimeObject>;

    /// 类的 `rgctx_data[index]`。`owner` 是泛型定义（或其实例）。
    fn class_rgctx_entry(&self, owner: &TypeKey, index: i32) -> Option<RuntimeObject>;

    /// 正在分析的方法所在的类按定义视图写出来的键；不是这种情形为 null。
    fn own_class_view(&self, _declaring: &TypeKey) -> Option<TypeKey> {
        None
    }

    /// 泛型方法的 `MethodInfo.rgctx_data[index]`。
    fn method_rgctx_entry(&self, owner: &MethodKey, index: i32) -> Option<RuntimeObject>;

    /// `static_fields(owner) + offset` 上的静态字段。
    fn static_field_at(
        &self,
        owner: &TypeKey,
        offset: i64,
        context: &TypeKey,
    ) -> Option<InstanceFieldBinding>;

    /// `callSite` 处的 `bl` 调用的函数把入口 `x0` 原样返回（由被调方机器码证明）。
    fn call_returns_first_argument(&self, call_site: u64) -> bool;

    /// 镜像里 `address` 处的只读 C 字符串是某个方法的 icall 名字时，那个方法。
    fn internal_call_named_at(&self, _address: u64) -> Option<DispatchMethodInfo> {
        None
    }

    /// C# `_facts as IInstanceFieldLookup` 的借用面（同一适配器同时实现两者）。
    fn instance_fields_lookup(&self) -> Option<&(dyn super::semantic_resolvers::IInstanceFieldLookup + Send + Sync)> {
        None
    }

    /// C# `_facts as IAbiLayoutClassifier` 的借用面。
    fn abi_layout_classifier(
        &self,
    ) -> Option<&(dyn super::semantic_resolvers::AbiLayoutClassifier + Send + Sync)> {
        None
    }
}
