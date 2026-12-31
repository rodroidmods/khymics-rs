//! Port of `Khymics.Decompiler/Semantics/CalleeOutliningFacts.cs`.

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticMethod, StructuredStatement, TypeConstraint};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

/// 触发成员的元数据身份：声明类型索引 + 成员索引（不是可读名字，抗混淆/抗裁剪）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutliningMember {
    /// 声明类型的 typeDefinition 索引。
    pub declaring_type: i32,
    /// 成员在声明类型表里的索引。
    pub index: i32,
    pub is_method: bool,
    /// `FieldAttributes` / `MethodAttributes` 访问掩码（ECMA-335 II.23.1.5 / II.23.1.10）。
    pub access_mask: i32,
    pub name: Arc<str>,
    /// vtable 槽（metadata `slot`）；null 表示没有。
    pub slot: Option<i32>,
    pub is_init_only: bool,
}

impl OutliningMember {
    pub fn new(
        declaring_type: i32,
        index: i32,
        is_method: bool,
        access_mask: i32,
        name: impl Into<Arc<str>>,
        slot: Option<i32>,
        is_init_only: bool,
    ) -> Self {
        Self {
            declaring_type,
            index,
            is_method,
            access_mask,
            name: name.into(),
            slot,
            is_init_only,
        }
    }

    pub fn identity(&self) -> String {
        format!("{}:{}", if self.is_method { "m" } else { "f" }, self.index)
    }

    /// 虚成员身份：`Base.M` 与 `Derived.M` 同槽同名，合为一个。
    pub fn virtual_identity(&self) -> Option<String> {
        self.slot.map(|slot| format!("v:{}:{}", slot, self.name))
    }
}

/// 反内联候选：触发成员在可达范围内的实现。
#[derive(Clone, Debug)]
pub struct OutliningCandidate {
    pub method: MethodKey,
    pub member: OutliningMember,
    /// 原生入口地址（可以为 0）。
    pub address: u64,
    pub is_static: bool,
    /// virtual 且非 final（sealed 重写排除）。
    pub is_overridable: bool,
    /// `MethodImplAttributes.AggressiveInlining`（iflags 0x0100）。
    pub aggressive_inlining: bool,
    pub code_bytes: i32,
    pub parameter_types: Arc<[TypeConstraint]>,
    pub has_same_arity_overload: bool,
}

impl OutliningCandidate {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        method: MethodKey,
        member: OutliningMember,
        address: u64,
        is_static: bool,
        is_overridable: bool,
        aggressive_inlining: bool,
        code_bytes: i32,
        parameter_types: Arc<[TypeConstraint]>,
        has_same_arity_overload: bool,
    ) -> Self {
        Self {
            method,
            member,
            address,
            is_static,
            is_overridable,
            aggressive_inlining,
            code_bytes,
            parameter_types,
            has_same_arity_overload,
        }
    }
}

/// 反内联所依赖的元数据事实。
pub trait ICalleeOutliningFacts: Send + Sync {
    /// IR 已解析字段的元数据成员；查不到为 null。
    fn resolve_field(&self, field: &FieldKey) -> Option<OutliningMember>;

    /// IR 已解析方法的元数据成员；查不到为 null。
    fn resolve_method(&self, method: &MethodKey) -> Option<OutliningMember>;

    /// ECMA-335 II.8.5.3.2 可访问性；判不出为 null。
    fn is_accessible(&self, caller: &MethodKey, member: &OutliningMember) -> Option<bool>;

    /// 类型本身是否可从 `caller` 访问；判不出为 null。
    fn is_type_accessible(&self, _caller: &MethodKey, _ty: &TypeKey) -> Option<bool> {
        None
    }

    /// 成员是否可写；默认同 `is_accessible`。
    fn is_writable(&self, caller: &MethodKey, member: &OutliningMember) -> Option<bool> {
        self.is_accessible(caller, member)
    }

    /// 声明类型索引 `type_index` 是否为 `caller` 的严格子类（`base.M()` 用）。
    fn is_strict_subclass(&self, caller: &MethodKey, type_index: i32) -> bool;

    /// 按 `base.M()` 语义，`candidate` 是不是调用方肩上最近的基类实现。
    fn is_nearest_base_implementation(
        &self,
        caller: &MethodKey,
        candidate: &OutliningCandidate,
    ) -> bool;

    /// 触发成员的候选：成员声明类型（以及接收者静态类型到它的继承链）上从调用方可访问、
    /// 有代码指针的小方法，按 AggressiveInlining 优先、代码体积升序。
    fn candidates(
        &self,
        caller: &MethodKey,
        trigger: &OutliningMember,
        receiver: Option<&SemanticExpression>,
    ) -> Vec<OutliningCandidate>;

    /// 有返回值的候选（范围同 `candidates`，只要不可覆写）。
    fn returning_methods(
        &self,
        _caller: &MethodKey,
        _trigger: &OutliningMember,
        _receiver: Option<&SemanticExpression>,
    ) -> Vec<OutliningCandidate> {
        Vec::new()
    }

    /// 静态触发方法的转发包装候选。
    fn forwarders(
        &self,
        _caller: &MethodKey,
        _trigger: &OutliningMember,
    ) -> Vec<OutliningCandidate> {
        Vec::new()
    }

    /// 触发方法可能的公开包装。
    fn public_wrappers(
        &self,
        _caller: &MethodKey,
        _trigger: &OutliningMember,
    ) -> Vec<OutliningCandidate> {
        Vec::new()
    }

    /// 类型 `type` 上从调用方可访问的实例构造函数候选。
    fn constructors(&self, _caller: &MethodKey, _ty: &TypeKey) -> Vec<OutliningCandidate> {
        Vec::new()
    }

    /// 字段声明类型上名字对得上的公开取值器；没有时为 null。
    fn named_getter(
        &self,
        _caller: &MethodKey,
        _field: &OutliningMember,
        _owner: &TypeKey,
    ) -> Option<MethodKey> {
        None
    }

    /// 类型是不是抽象类或接口（`new` 不出来）。
    fn is_abstract_type(&self, _ty: &TypeKey) -> bool {
        false
    }

    /// 类型上从调用方可访问的实例构造函数的形参名表。
    fn declared_constructor_parameters(
        &self,
        _caller: &MethodKey,
        _ty: &TypeKey,
    ) -> Vec<Arc<[Arc<str>]>> {
        Vec::new()
    }

    /// 类型的直接基类（metadata 的 parent）；没有或查不到返回 null。
    fn base_type(&self, _ty: &TypeKey) -> Option<TypeKey> {
        None
    }

    /// 类型上的小静态值函数候选。
    fn static_functions(&self, _caller: &MethodKey, _ty: &TypeKey) -> Vec<OutliningCandidate> {
        Vec::new()
    }

    /// 值类型上的小实例方法候选。
    fn value_methods(&self, _caller: &MethodKey, _ty: &TypeKey) -> Vec<OutliningCandidate> {
        Vec::new()
    }

    /// O(1) 预过滤纯值函数模板候选；保守默认放行。
    fn may_be_value_function_template(&self, _candidate: &OutliningCandidate) -> bool {
        true
    }

    /// O(1) 元数据返回类型预检；保守默认放行。
    fn matches_metadata_return_type(
        &self,
        _candidate: &OutliningCandidate,
        _expected_value_type: &TypeKey,
    ) -> bool {
        true
    }

    /// O(1) 通用返回类型兼容性预检；保守默认放行。
    fn is_metadata_return_compatible(
        &self,
        _candidate: &OutliningCandidate,
        _expected_type: &TypeConstraint,
    ) -> bool {
        true
    }

    /// 类型上无形参、返回 `result`、机器码只有一条 `ret` 的唯一实例方法；不唯一或没有时为 null。
    fn identity_getter(
        &self,
        _caller: &MethodKey,
        _owner: &TypeKey,
        _result: &TypeKey,
    ) -> Option<OutliningCandidate> {
        None
    }

    /// 元数据里这个构造候选有没有实参形参（O(1)，不需要提升体）。
    fn constructor_has_parameters(&self, _candidate: &OutliningCandidate) -> bool {
        false
    }

    /// 候选自己的函数体（同一会话惰性提升，按地址缓存；失败返回 null）。
    fn body(&self, candidate: &OutliningCandidate) -> Option<SemanticMethod>;

    /// 方法成员自己的提升体（不要求从调用方可访问）。
    fn member_body(&self, _member: &OutliningMember) -> Option<SemanticMethod> {
        None
    }

    /// 候选自己的结构化体（`StructuredStatement.Block`）；失败返回 null。
    fn structured_body(&self, _candidate: &OutliningCandidate) -> Option<Arc<StructuredStatement>> {
        None
    }

    /// 提升缓存里这个地址已经有的语义体：顶层分析可以复用它，省掉整套语义阶段。
    fn lifted_body(&self, _address: u64) -> Option<SemanticMethod> {
        None
    }

    /// 调用目标若是纯读取器，返回它读到的字段；否则 null。
    fn pure_reads(&self, invocation: &SemanticExpression) -> Option<Vec<OutliningMember>>;
}
