//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.BodyInstance.cs`
//! (additional `impl FactDbSemanticAdapters` block).
//! NOTE(port): C# 的 `AsyncLocal` 换 thread_local（与 semantic_reachability 的
//! JumpTablesRestore 同一约定）；`InstanceViewLayout`（F5 GenericLayout 布局合并）
//! 与 `CanTreatUnconstrainedTypeParameterAsReferenceInLayout` 家族未移植，见尾注。

use std::cell::RefCell;
use std::sync::Arc;

use khymics_core::ir::TypeConstraint;
use khymics_core::model::TypeKey;

use super::fact_db_semantic_adapters::{FactDbSemanticAdapters, managed_type_of};

thread_local! {
    /// C# `AsyncLocal<(ImmutableArray<TypeKey> Class, ImmutableArray<TypeKey> Method)?>`。
    static BODY_INSTANCE: RefCell<Option<(Arc<[TypeKey]>, Arc<[TypeKey]>)>> =
        const { RefCell::new(None) };
}

/// 离开作用域恢复先前实例体（C# `NativeReturnScope` 的对应物）。
pub struct BodyInstanceScope {
    previous: Option<(Arc<[TypeKey]>, Arc<[TypeKey]>)>,
}

impl Drop for BodyInstanceScope {
    fn drop(&mut self) {
        BODY_INSTANCE.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
    }
}

/// `AnalyzingInstance` 的完整守卫：实例体 + 打印形实参表（C# 同时切换两处）。
/// 两字段只靠 Drop 恢复外层状态（RAII 守卫），不被读取。
#[allow(dead_code)]
pub struct AnalyzingInstanceScope {
    instance: BodyInstanceScope,
    printed: super::fact_db_semantic_adapters_printed_arguments::BodyPrintedScope,
}

pub(crate) fn current_body_instance() -> Option<(Arc<[TypeKey]>, Arc<[TypeKey]>)> {
    BODY_INSTANCE.with(|slot| slot.borrow().clone())
}

impl FactDbSemanticAdapters {
    /// 分析这份实例的方法体期间生效（C# `AnalyzingInstance`）：
    /// 先算值特化实参、算不出就不切换；同时切换 `_bodyPrintedArguments` 与
    /// `_canonicalInBody`（PrintedArguments partial）；守卫 Drop 时恢复外层。
    /// 返回值同时持有实例体守卫与打印形表守卫（Drop 顺序：先表后体，与 C# 栈序一致）。
    pub fn analyzing_instance(
        &self,
        class_arguments: &[i32],
        method_arguments: &[i32],
    ) -> AnalyzingInstanceScope {
        let previous = current_body_instance();
        let next = self.value_specialized_arguments(class_arguments, method_arguments);
        BODY_INSTANCE.with(|slot| {
            *slot.borrow_mut() = next;
        });
        let printed = self.body_printed_arguments(class_arguments, method_arguments);
        let printed_scope =
            super::fact_db_semantic_adapters_printed_arguments::set_body_printed_arguments(printed);
        AnalyzingInstanceScope {
            instance: BodyInstanceScope { previous },
            printed: printed_scope,
        }
    }

    fn value_specialized_arguments(
        &self,
        class_arguments: &[i32],
        method_arguments: &[i32],
    ) -> Option<(Arc<[TypeKey]>, Arc<[TypeKey]>)> {
        if class_arguments.is_empty() && method_arguments.is_empty() {
            return None;
        }
        let mut any_value = false;
        let class_keys = self.try_resolve_argument_list(class_arguments, &mut any_value)?;
        let method_keys = self.try_resolve_argument_list(method_arguments, &mut any_value)?;
        any_value.then_some((Arc::from(class_keys), Arc::from(method_keys)))
    }

    fn try_resolve_argument_list(
        &self,
        indices: &[i32],
        any_value: &mut bool,
    ) -> Option<Vec<TypeKey>> {
        let mut keys: Vec<TypeKey> = Vec::new();
        for index in indices {
            let direct = self.type_key_for_type_index(*index);
            let primitive = if direct.is_none() {
                Some(self.resolve_type(*index, &khymics_core::evidence::EvidenceSet::empty(), 0))
            } else {
                None
            };
            let key = match (&direct, &primitive) {
                (Some(k), _) => Some(k.clone()),
                (None, Some(resolved)) => managed_type_of(resolved)
                    .or_else(|| khymics_core::ir::ManagedArrayType::key_of(resolved)),
                _ => None,
            }?;
            if is_fully_shared_generic_type(&key)
                || Self::positional_type_parameter(&key).is_some()
                || Self::positional_method_type_parameter(&key).is_some()
            {
                return None;
            }
            if let Some(resolved) = &primitive {
                if matches!(
                    resolved,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Float { .. }
                        | TypeConstraint::Enum { .. }
                        | TypeConstraint::ManagedValue { .. }
                ) {
                    *any_value = true;
                }
            }
            let definition = self
                .match_unique_type(&key)
                .map(|d| self.is_value_type_definition(&d.value))
                .unwrap_or(false);
            if definition {
                *any_value = true;
            }
            keys.push(key);
        }
        Some(keys)
    }

    /// 当前正在分析的实例体的类/方法实参对某类型键的代换（C# `BodyInstanceOf`）。
    pub fn body_instance_of(&self, key: &TypeKey) -> Option<TypeKey> {
        let (class_arguments, method_arguments) = current_body_instance()?;
        let substituted = substitute(key, &class_arguments, &method_arguments, 0);
        (substituted != *key).then_some(substituted)
    }

    /// 位置在前的类型形参序号（`PositionalTypeParameter`）：`T`→0、`T1`→1…
    pub fn positional_type_parameter(key: &TypeKey) -> Option<i32> {
        positional_parameter(key, "T")
    }

    /// 方法级形参序号（`PositionalMethodTypeParameter`）：`TM`→0、`TM1`→1…
    pub fn positional_method_type_parameter(key: &TypeKey) -> Option<i32> {
        positional_parameter(key, "TM")
    }

    pub fn is_fully_shared_any_marker(key: &TypeKey) -> bool {
        !key.is_constructed()
            && (key.name.as_ref() == "__Il2CppFullySharedGenericType"
                || key.name.as_ref() == "__Il2CppFullySharedGenericAnyType"
                || key.name.as_ref() == "__Il2CppFullySharedGenericAnyTypedef"
                || key.name.as_ref().starts_with("__Il2CppFullyShared"))
    }

    /// C# `CanTreatUnconstrainedTypeParameterAsReferenceInLayout`（BodyInstance.cs 228–232）：
    /// 非值特化体里，泛型方法上下文或类型形参在作用域的共享体可把无约束裸形参按指针宽算。
    pub fn can_treat_unconstrained_type_parameter_as_reference_in_layout(&self) -> bool {
        if current_body_instance().is_some() {
            return false;
        }
        if let Some(current) =
            super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::current()
            && !super::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_method(&current)
            && (super::printed_generic_type_keys::PrintedGenericTypeKeys::type_parameters_in_scope(&current)
                || self.is_generic_method_context(&current))
        {
            return true;
        }
        false
    }

    /// C# `IsGenericMethodContext`（BodyInstance.cs 327–352）。
    pub fn is_generic_method_context(&self, current: &khymics_core::model::MethodKey) -> bool {
        if !current.declaring_type.generic_arguments.is_empty()
            || Self::generic_arity(&current.declaring_type.name) > 0
            || super::printed_generic_type_keys::PrintedGenericTypeKeys::looks_generic(
                &current.declaring_type,
            )
        {
            return true;
        }
        let mut bare = current.declaring_type.clone();
        bare.generic_arguments = Arc::from(Vec::new());
        let owner = self
            .match_unique_type(&bare)
            .or_else(|| self.match_unique_type(&current.declaring_type));
        if let Some(owner) = owner
            && self.generic_parameter_count(owner.value.index) > 0
        {
            return true;
        }
        if let Some(definition) = self.find_method(current)
            && definition.value.generic_arity > 0
        {
            return true;
        }
        false
    }

    /// C# `CanUseReferenceSharedOpenValueLayout`（BodyInstance.cs 292–325）。
    pub fn can_use_reference_shared_open_value_layout(
        &self,
        owner: &TypeKey,
        generic_value_def: Option<&khymics_frontend::metadata::fact_models::TypeDefinition>,
    ) -> bool {
        if !self.can_treat_unconstrained_type_parameter_as_reference_in_layout() {
            return false;
        }
        let normalized =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(owner.clone());
        if normalized.arguments().is_empty() {
            return false;
        }
        for arg in normalized.arguments() {
            if Self::is_fully_shared_any_marker(arg) {
                continue;
            }
            if !Self::is_bare_type_parameter(arg)
                || super::fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(arg)
                || self.has_value_type_constraint(arg)
                || !self.types_matching(arg, None).is_empty()
            {
                return false;
            }
        }
        let def = generic_value_def.cloned().or_else(|| {
            if normalized.is_constructed() {
                self.match_unique_type(&normalized.definition())
                    .map(|fact| fact.value)
            } else {
                None
            }
        });
        let def = def.or_else(|| {
            self.try_parse_printed_generic_definition(&normalized)
                .map(|fact| fact.value)
        });
        def.is_some_and(|definition| !self.has_value_type_constraint_on_definition(&definition))
    }

    /// C# `ShouldRejectOpenGenericValueFallback`（BodyInstance.cs 284–290）。
    pub fn should_reject_open_generic_value_fallback(&self, owner: &TypeKey) -> bool {
        let generic_value_def = self
            .try_parse_printed_generic_definition(owner)
            .map(|fact| fact.value);
        let is_generic_value_type = (owner.is_constructed()
            && self
                .match_unique_type(&owner.definition())
                .is_some_and(|fact| self.is_value_type_definition(&fact.value)))
            || generic_value_def
                .as_ref()
                .is_some_and(|definition| self.is_value_type_definition(definition));
        is_generic_value_type
            && !self.can_use_reference_shared_open_value_layout(owner, generic_value_def.as_ref())
    }
}

fn positional_parameter(key: &TypeKey, prefix: &str) -> Option<i32> {
    if !key.assembly.is_empty() || !key.namespace.is_empty() || key.is_constructed() {
        return None;
    }
    let digits = key.name.strip_prefix(prefix)?;
    if digits.is_empty() {
        return Some(0);
    }
    if !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    match digits.parse::<i32>() {
        Ok(position) if position > 0 => Some(position),
        _ => None,
    }
}

fn substitute(
    key: &TypeKey,
    class_arguments: &[TypeKey],
    method_arguments: &[TypeKey],
    depth: usize,
) -> TypeKey {
    if depth > 16 {
        return key.clone();
    }
    if let Some(position) = FactDbSemanticAdapters::positional_method_type_parameter(key) {
        return method_arguments
            .get(position as usize)
            .cloned()
            .unwrap_or_else(|| key.clone());
    }
    if let Some(position) = FactDbSemanticAdapters::positional_type_parameter(key) {
        if !class_arguments.is_empty() {
            return class_arguments
                .get(position as usize)
                .cloned()
                .unwrap_or_else(|| key.clone());
        }
        return method_arguments
            .get(position as usize)
            .cloned()
            .unwrap_or_else(|| key.clone());
    }
    if !key.is_constructed() {
        return key.clone();
    }
    let mut changed = false;
    let mut arguments: Vec<TypeKey> = Vec::new();
    for argument in key.arguments().iter() {
        let next = substitute(argument, class_arguments, method_arguments, depth + 1);
        changed |= next != *argument;
        arguments.push(next);
    }
    if changed {
        let mut closed = key.clone();
        closed.generic_arguments = Arc::from(arguments);
        closed
    } else {
        key.clone()
    }
}

fn is_fully_shared_generic_type(key: &TypeKey) -> bool {
    key.name.as_ref().starts_with("__Il2CppFullyShared")
}
