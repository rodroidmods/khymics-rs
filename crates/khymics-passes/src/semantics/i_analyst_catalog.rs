//! Port of `Khymics.Decompiler/Semantics/Analyst/IAnalystCatalog.cs`.

use std::sync::Arc;

use khymics_core::ir::TypeConstraint;
use khymics_core::model::{FieldKey, TypeKey};

use super::semantic_resolvers::DispatchMethodInfo;

/// 字段目录里的一条实例/静态字段事实：键、偏移、宽度、类型、是否静态。
#[derive(Clone, Debug)]
pub struct AnalystField {
    pub key: FieldKey,
    pub offset: i64,
    pub width: i32,
    pub ty: TypeConstraint,
    pub is_static: bool,
}

impl AnalystField {
    pub fn new(
        key: FieldKey,
        offset: i64,
        width: i32,
        ty: TypeConstraint,
        is_static: bool,
    ) -> Self {
        Self {
            key,
            offset,
            width,
            ty,
            is_static,
        }
    }
}

/// 分析侧的目录视图：把语义 IR 用到的类型/字段/方法事实暴露给提案校验，
/// 数据来自 global-metadata 与画像事实。
pub trait IAnalystCatalog {
    /// 按名找类型（短名或全名），`context` 是调用方所在声明类型。
    fn find_types(&self, name: &str, context: &TypeKey) -> Vec<TypeKey>;

    /// 宿主类型的全部实例字段。
    fn instance_fields(&self, owner: &TypeKey, context: &TypeKey) -> Vec<AnalystField>;

    /// 宿主类型的全部静态字段。
    fn static_fields(&self, owner: &TypeKey, context: &TypeKey) -> Vec<AnalystField>;

    /// 直接基类；找不到时为空。
    fn base_type(&self, owner: &TypeKey, context: &TypeKey) -> Option<TypeKey>;

    /// 是否值类型；说不清时为空。
    fn is_value_type(&self, owner: &TypeKey, context: &TypeKey) -> Option<bool>;

    /// 实例字节体积（已扣对象头）；说不清时为空。
    fn instance_size(&self, owner: &TypeKey, context: &TypeKey) -> Option<i32>;

    /// 宿主上名为 `name` 的方法。
    fn methods(&self, owner: &TypeKey, name: &str, context: &TypeKey) -> Vec<DispatchMethodInfo>;

    /// 宿主上全部方法名（只读视图用，便宜的那条路）。
    fn method_names(&self, owner: &TypeKey, context: &TypeKey) -> Vec<Arc<str>>;
}
