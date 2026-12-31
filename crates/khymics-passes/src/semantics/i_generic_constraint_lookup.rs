//! Port of `Khymics.Decompiler/Semantics/IGenericConstraintLookup.cs`.

use std::sync::Arc;

use khymics_core::model::{MethodKey, ScopedGenericParameter, TypeKey};

/// 泛型约束查询（ECMA-334/335 型参表）：把型参解析回它声明处的
/// `ScopedGenericParameter`，并回答某个候选实参满不满足约束
/// （`where T : struct/class/new()/IBase`）。
pub trait IGenericConstraintLookup {
    /// 把类型形参（或方法所在的型参）解析回声明处的形参事实；找不到为空。
    fn resolve_scoped_parameter(
        &self,
        parameter: &TypeKey,
        scope: Option<&MethodKey>,
    ) -> Option<ScopedGenericParameter>;

    /// 泛型类型的型参表。
    fn type_parameters_of(&self, generic_type: &TypeKey) -> Arc<[ScopedGenericParameter]>;

    /// 方法的型参表。
    fn method_parameters_of(&self, method: &MethodKey) -> Arc<[ScopedGenericParameter]>;

    /// 候选实参满不满足该型参的全部约束（struct / class / new() / 基类 / 接口）。
    fn satisfies_constraint(
        &self,
        parameter: &ScopedGenericParameter,
        candidate_argument: &TypeKey,
        context: Option<&TypeKey>,
    ) -> bool;

    /// 一组类型实参满不满足泛型定义的约束。
    fn satisfies_type_arguments(
        &self,
        generic_type: &TypeKey,
        arguments: &[TypeKey],
        context: Option<&TypeKey>,
    ) -> bool;

    /// 一组方法类型实参满不满足方法定义的约束。
    fn satisfies_method_type_arguments(
        &self,
        method: &MethodKey,
        arguments: &[TypeKey],
        context: Option<&TypeKey>,
    ) -> bool;
}
