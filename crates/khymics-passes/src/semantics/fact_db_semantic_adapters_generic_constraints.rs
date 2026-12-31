//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.GenericConstraints.cs`
//! （`FactDbSemanticAdapters` partial 的约束部分 + `SemanticMethodContext`）。
//!
//! 中央类型 `FactDbSemanticAdapters` 由 F8 在
//! `super::fact_db_semantic_adapters::FactDbSemanticAdapters` 定义；本文件为其 impl 块，
//! 只通过中央的公开面（`facts()`、`type_definition`、`type_key_for`、`match_unique_type`、
//! `type_from_index`）与 trait 方法工作。
//! NOTE(port): C# 的 `_constraintClasses` / `_constraintTypes` 两个实例缓存字段在 F8 中央
//! 结构体上未保留，本文件直算（结果等价，仅少一层 memo）；`DeclaringTypeKey` /
//! `TypeParameterSlot` 为中央私有助手，在此以同名本地镜像承担（见报告）。

use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::TypeConstraint;
use khymics_core::model::{
    GenericParameterConstraintFlags, GenericParameterOwnerKind, MethodKey, ScopedGenericParameter,
    TypeKey,
};
use khymics_frontend::metadata::fact_models::TypeDefinition;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::semantic_resolvers::IInstanceFieldLookup;

thread_local! {
    static CURRENT_CONTEXT: RefCell<Option<MethodKey>> = const { RefCell::new(None) };
}

/// 正在分析的方法（`Pipeline.DecompilerPipeline` 对每个方法设一次，嵌套分析被调方模板时进出各自恢复）。
/// 类型形参 `T` 的键里只有名字，要靠它找到 `T` 是哪个方法 / 类型声明的、带什么约束。
pub struct SemanticMethodContext;

impl SemanticMethodContext {
    pub fn current() -> Option<MethodKey> {
        CURRENT_CONTEXT.with(|cell| cell.borrow().clone())
    }

    pub fn enter(method: MethodKey) -> Option<MethodKey> {
        CURRENT_CONTEXT.with(|cell| {
            let mut slot = cell.borrow_mut();
            let previous = slot.clone();
            *slot = Some(method);
            previous
        })
    }

    pub fn leave(previous: Option<MethodKey>) {
        CURRENT_CONTEXT.with(|cell| {
            *cell.borrow_mut() = previous;
        });
    }

    /// 键里只有名字的类型形参（`T`、`TValue`）：没有程序集、命名空间与类型实参。
    /// （C# 定义在 `FactDbSemanticAdapters` 上；此处同名落地供本族调用，F8 中央接线后对齐。）
    pub fn is_bare_type_parameter(key: &TypeKey) -> bool {
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && key.arguments().is_empty()
            && !key.name.is_empty()
            && !key.name.contains('.')
            && !key.name.contains('`')
    }
}

impl FactDbSemanticAdapters {
    /// 键里只有名字的类型形参（`T`、`TValue`）：没有程序集、命名空间与类型实参。
    pub fn is_bare_type_parameter(key: &TypeKey) -> bool {
        SemanticMethodContext::is_bare_type_parameter(key)
    }

    /// 当前方法（先方法自己的泛型容器，再沿声明类型与外层类型）上类型形参 `parameter` 的类约束：
    /// 唯一的非接口约束类型（`where T : GdprConsentWrapper`）。没有当前方法、没有类约束、
    /// 或有两个以上类约束（说不清）时给 null。
    pub fn constraint_class_of(&self, parameter: &TypeKey) -> Option<TypeKey> {
        if !Self::is_bare_type_parameter(parameter) {
            return None;
        }
        let method = SemanticMethodContext::current()?;
        self.constraint_class_uncached(&method, &parameter.name)
    }

    /// 类型形参的实参是不是只能是值类型（`where T : struct`）。
    pub fn has_value_type_constraint(&self, parameter: &TypeKey) -> bool {
        if !Self::is_bare_type_parameter(parameter) {
            return false;
        }
        let Some(method) = SemanticMethodContext::current() else {
            return false;
        };
        if self
            .resolve_scoped_parameter(parameter, Some(&method))
            .is_some_and(|param| param.has_value_type_constraint())
        {
            return true;
        }
        self.has_value_type_constraint_transitive(&method, &parameter.name, &mut HashSet::new())
    }

    fn has_value_type_constraint_transitive(
        &self,
        method: &MethodKey,
        parameter_name: &str,
        visited: &mut HashSet<String>,
    ) -> bool {
        if !visited.insert(parameter_name.to_string()) {
            return false;
        }
        for type_index in self
            .constraint_indices(method, parameter_name)
            .into_iter()
            .flatten()
        {
            if let TypeConstraint::ManagedReference { ty: Some(key), .. } =
                self.resolve_type(type_index, &EvidenceSet::empty(), 0)
            {
                if key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "ValueType" | "Enum")
                    && key.arguments().is_empty()
                {
                    return true;
                }
                if Self::is_bare_type_parameter(&key)
                    && self.has_value_type_constraint_transitive(method, &key.name, visited)
                {
                    return true;
                }
            }
        }
        false
    }

    /// 这个方法看得见的所有类型形参的类约束（方法自己的和声明类型链上的）。共享实现里 `T` 擦成了 object，
    /// 擦掉的基址上读到的字段只能在这些类上（object 自己没有字段）。
    pub fn class_constraints_in_scope(&self, method: &MethodKey) -> Vec<TypeKey> {
        let mut found: Vec<TypeKey> = Vec::new();
        for definition in self.method_definitions_for(method) {
            self.add_unique_class_constraints(
                self.facts().generic_constraints(true, definition.index),
                &mut found,
            );
        }

        let mut owner = self.match_unique_type_definition(&method.declaring_type, true);
        for _depth in 0..8 {
            let Some(current) = owner else {
                break;
            };
            self.add_unique_class_constraints(
                self.facts().generic_constraints(false, current.index),
                &mut found,
            );
            owner = current
                .declaring_type_index
                .and_then(|outer| self.facts().types().get(&outer))
                .map(|fact| fact.value.clone());
        }

        found
    }

    fn add_unique_class_constraints(
        &self,
        parameters: Option<&khymics_core::FxIndexMap<String, Vec<i32>>>,
        found: &mut Vec<TypeKey>,
    ) {
        let Some(parameters) = parameters else {
            return;
        };
        for constraints in parameters.values() {
            if let Some(unique) = self.unique_class(constraints)
                && !found.contains(&unique)
            {
                found.push(unique);
            }
        }
    }

    pub(crate) fn constraint_class_uncached(&self, method: &MethodKey, parameter: &str) -> Option<TypeKey> {
        let mut found: Option<TypeKey> = None;
        let mut visited: HashSet<String> = HashSet::new();
        self.collect_class(method, parameter, &mut visited, &mut found);
        found
    }

    fn collect_class(
        &self,
        method: &MethodKey,
        name: &str,
        visited: &mut HashSet<String>,
        found: &mut Option<TypeKey>,
    ) {
        if !visited.insert(name.to_string()) {
            return;
        }
        let Some(constraints) = self.constraint_indices(method, name) else {
            return;
        };

        if let Some(direct) = self.unique_class(&constraints) {
            if Self::is_bare_type_parameter(&direct) {
                self.collect_class(method, &direct.name.clone(), visited, found);
                return;
            }
            match found {
                None => *found = Some(direct),
                Some(existing) => {
                    if !TypeKey::same_definition(existing, &direct) {
                        *found = None;
                    }
                }
            }
            return;
        }

        for type_index in &constraints {
            if let TypeConstraint::ManagedReference { ty: Some(key), .. } =
                self.resolve_type(*type_index, &EvidenceSet::empty(), 0)
                && Self::is_bare_type_parameter(&key)
            {
                let key_name = key.name.clone();
                self.collect_class(method, &key_name, visited, found);
            }
        }
    }

    /// 当前方法作用域里类型形参 `parameter` 的全部约束类型（含传递约束 `where T : U where U : C, I`，带防环保护）：
    /// 类约束与接口约束（`System.Object` / `System.ValueType` 不算）。
    pub fn constraint_types_of(&self, parameter: &TypeKey) -> Vec<TypeKey> {
        if !Self::is_bare_type_parameter(parameter) {
            return Vec::new();
        }
        let Some(method) = SemanticMethodContext::current() else {
            return Vec::new();
        };

        let mut found: Vec<TypeKey> = Vec::new();
        let mut visited: HashSet<String> = HashSet::new();
        self.collect_constraint_types(&method, &parameter.name, &mut visited, &mut found);
        found
    }

    fn collect_constraint_types(
        &self,
        method: &MethodKey,
        name: &str,
        visited: &mut HashSet<String>,
        found: &mut Vec<TypeKey>,
    ) {
        if !visited.insert(name.to_string()) {
            return;
        }
        for type_index in self.constraint_indices(method, name).into_iter().flatten() {
            if let TypeConstraint::ManagedReference { ty: Some(key), .. } =
                self.resolve_type(type_index, &EvidenceSet::empty(), 0)
            {
                let is_trivial = key.namespace.as_ref() == "System"
                    && matches!(key.name.as_ref(), "Object" | "ValueType")
                    && key.arguments().is_empty();
                if !is_trivial {
                    if !found.contains(&key) {
                        found.push(key.clone());
                    }
                    if Self::is_bare_type_parameter(&key) {
                        let key_name = key.name.clone();
                        self.collect_constraint_types(method, &key_name, visited, found);
                    }
                }
            }
        }
    }

    /// 当前方法作用域里类型形参 `parameter` 的接口约束集合（含传递约束）。
    pub fn interface_constraints_of(&self, parameter: &TypeKey) -> Vec<TypeKey> {
        let all = self.constraint_types_of(parameter);
        if all.is_empty() {
            return Vec::new();
        }
        let mut result: Vec<TypeKey> = Vec::new();
        for constraint in &all {
            if !Self::is_bare_type_parameter(constraint)
                && <Self as IInstanceFieldLookup>::is_interface(self, constraint, None)
                    == Some(true)
                && !result.contains(constraint)
            {
                result.push(constraint.clone());
            }
        }
        result
    }

    /// 类型形参的约束表（Il2CppType 下标）：
    /// - 双泛型方法形参（`TM`/`TM1`…）严格只查方法容器；
    /// - 位置型形参（`T`/`T1`…）若宿主类型自身带泛型参数（双泛型 `C<T>.M<U>`），先查类型容器再回退方法容器；
    /// - 真实元数据名（如 `U`、`TKey`）按 C# 词法作用域先查方法容器再沿类型链向上找。
    fn constraint_indices(&self, method: &MethodKey, parameter: &str) -> Option<Vec<i32>> {
        let facts = self.facts();
        if let Some(m_slot) = Self::positional_method_type_parameter_name(parameter) {
            let method_positional =
                khymics_frontend::metadata::fact_db::FactDb::positional_parameter_key(m_slot);
            for definition in self.method_definitions_for(method) {
                if let Some(constraints) = Self::lookup_constraints(
                    facts.generic_constraints(true, definition.index),
                    Some(&method_positional),
                    parameter,
                ) {
                    return Some(constraints);
                }
            }
            return None;
        }

        let bare_key = TypeKey::new("", "", parameter);
        let positional = self
            .type_parameter_slot(&bare_key)
            .map(khymics_frontend::metadata::fact_db::FactDb::positional_parameter_key);
        let owner = self.match_unique_type_definition(&method.declaring_type, true);
        let is_positional_in_generic_type = positional.is_some()
            && (method.declaring_type.arity() > 0
                || method.declaring_type.is_constructed()
                || owner
                    .as_ref()
                    .is_some_and(|owner| facts.has_type_generic_parameters(owner.index)));

        if is_positional_in_generic_type {
            // 双泛型 C<T>.M<U> 的 T/T1… 明确属于类型级 VAR，先沿声明类型与外层类型链查，避免被 M<U> 的 #0 遮蔽。
            if let Some(type_constraints) =
                self.lookup_type_chain(owner.as_ref(), positional.as_deref(), parameter)
            {
                return Some(type_constraints);
            }
            // 声明类型该位置无约束时，不要串到方法级 MVAR（若类是泛型，T 就是类形参，无约束即返回 null）。
            return None;
        }

        // 单层泛型方法或按真实元数据名查：方法自己的类型形参遮住同名的类型级形参（内层作用域）。
        for definition in self.method_definitions_for(method) {
            if let Some(constraints) = Self::lookup_constraints(
                facts.generic_constraints(true, definition.index),
                positional.as_deref(),
                parameter,
            ) {
                return Some(constraints);
            }
        }

        self.lookup_type_chain(owner.as_ref(), positional.as_deref(), parameter)
    }

    fn lookup_constraints(
        parameters: Option<&khymics_core::FxIndexMap<String, Vec<i32>>>,
        positional_key: Option<&str>,
        parameter: &str,
    ) -> Option<Vec<i32>> {
        let parameters = parameters?;
        if let Some(pos_key) = positional_key
            && let Some(by_position) = parameters.get(pos_key)
        {
            return Some(by_position.clone());
        }
        parameters.get(parameter).cloned()
    }

    fn lookup_type_chain(
        &self,
        start: Option<&TypeDefinition>,
        positional_key: Option<&str>,
        parameter: &str,
    ) -> Option<Vec<i32>> {
        let mut current = start.cloned();
        for _depth in 0..8 {
            let Some(owner) = current else {
                break;
            };
            if let Some(constraints) = Self::lookup_constraints(
                self.facts().generic_constraints(false, owner.index),
                positional_key,
                parameter,
            ) {
                return Some(constraints);
            }
            current = owner
                .declaring_type_index
                .and_then(|outer| self.facts().types().get(&outer))
                .map(|fact| fact.value.clone());
        }
        None
    }

    fn method_definitions_for(
        &self,
        method: &MethodKey,
    ) -> Vec<khymics_frontend::metadata::fact_models::MethodDefinition> {
        let Some(owner) = self.match_unique_type_definition(&method.declaring_type, true) else {
            return Vec::new();
        };
        let mut result = Vec::new();
        for index in owner.methods.start..owner.methods.start + owner.methods.count {
            if let Some(candidate) = self.facts().methods().get(&index) {
                let candidate = &candidate.value;
                let matches = match method.token {
                    Some(token) => candidate.token == Some(token),
                    None => candidate.name == method.name.as_ref(),
                };
                if matches {
                    result.push(candidate.clone());
                }
            }
        }
        result
    }

    /// 约束里唯一的类（接口、`System.Object`、`System.ValueType` 不算）。
    fn unique_class(&self, constraints: &[i32]) -> Option<TypeKey> {
        let mut found: Option<TypeKey> = None;
        for type_index in constraints {
            let TypeConstraint::ManagedReference { ty: Some(key), .. } =
                self.resolve_type(*type_index, &EvidenceSet::empty(), 0)
            else {
                continue;
            };
            if key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(), "Object" | "ValueType")
                && key.arguments().is_empty()
            {
                continue;
            }
            if self.is_interface_key(&key) {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(key);
        }
        found
    }

    fn is_interface_key(&self, key: &TypeKey) -> bool {
        self.match_unique_type_definition(key, true)
            .and_then(|definition| definition.is_interface_flag)
            == Some(true)
    }

    /// 把类型形参解析回声明处的 `ScopedGenericParameter`。
    pub fn resolve_scoped_parameter(
        &self,
        parameter: &TypeKey,
        scope: Option<&MethodKey>,
    ) -> Option<ScopedGenericParameter> {
        if !Self::is_bare_type_parameter(parameter) {
            return None;
        }
        let method = match scope {
            Some(scope_method) => scope_method.clone(),
            None => SemanticMethodContext::current()?,
        };

        if let Some(m_slot) = Self::positional_method_type_parameter_name(&parameter.name) {
            return self
                .method_parameters_of(&method)
                .iter()
                .find(|candidate| candidate.position == m_slot)
                .cloned();
        }

        let positional_slot = self.type_parameter_slot(parameter);
        let owner = self.match_unique_type_definition(&method.declaring_type, true);
        let is_positional_in_generic_type = positional_slot.is_some()
            && (method.declaring_type.arity() > 0
                || method.declaring_type.is_constructed()
                || owner
                    .as_ref()
                    .is_some_and(|owner| self.facts().has_type_generic_parameters(owner.index)));

        if is_positional_in_generic_type {
            let slot = positional_slot.unwrap();
            return self
                .type_parameters_of(&method.declaring_type)
                .iter()
                .find(|candidate| candidate.position == slot)
                .cloned();
        }

        // 先按方法作用域查找（内层遮蔽外层），再沿类型嵌套链查找。
        for candidate in self.method_parameters_of(&method).iter().cloned() {
            if candidate.name == parameter.name
                || positional_slot.is_some_and(|ps| candidate.position == ps)
            {
                return Some(candidate);
            }
        }
        for candidate in self
            .type_parameters_of(&method.declaring_type)
            .iter()
            .cloned()
        {
            if candidate.name == parameter.name
                || positional_slot.is_some_and(|ps| candidate.position == ps)
            {
                return Some(candidate);
            }
        }
        None
    }

    /// 泛型类型的型参表。
    pub fn type_parameters_of(&self, generic_type: &TypeKey) -> Arc<[ScopedGenericParameter]> {
        let Some(owner) = self.match_unique_type_definition(generic_type, true) else {
            return Arc::from(Vec::new());
        };
        let owner_key = self.declaring_type_key(&owner);
        let mut matches: Vec<ScopedGenericParameter> = Vec::new();
        let mut seen_positions: HashSet<i32> = HashSet::new();
        let mut current: Option<TypeDefinition> = Some(owner.clone());
        for _depth in 0..8 {
            let Some(current_owner) = current else {
                break;
            };
            let current_key = self.declaring_type_key(&current_owner);
            for (global_index, info) in self.facts().generic_parameters() {
                if info.is_method
                    || info.owner_index != current_owner.index
                    || !seen_positions.insert(info.position)
                {
                    continue;
                }
                let flags = self
                    .facts()
                    .try_get_generic_parameter_flags(false, current_owner.index, info.position)
                    .map(|raw| GenericParameterConstraintFlags(raw as u16))
                    .unwrap_or(GenericParameterConstraintFlags::NONE);
                let constraints = self.resolve_constraint_keys(
                    false,
                    current_owner.index,
                    info.position,
                    &info.name,
                );
                matches.push(ScopedGenericParameter {
                    owner_kind: GenericParameterOwnerKind::EnclosingType,
                    position: info.position,
                    name: Arc::from(info.name.as_str()),
                    global_parameter_index: Some(*global_index),
                    owner_type: Some(current_key.clone()),
                    owner_method: None,
                    flags,
                    type_constraints: constraints,
                });
            }
            current = current_owner
                .declaring_type_index
                .and_then(|outer| self.facts().types().get(&outer))
                .map(|fact| fact.value.clone());
        }

        if matches.is_empty()
            && let Some(fallback) = self.facts().generic_constraints(false, owner.index)
            && !fallback.is_empty()
        {
            let fallback = fallback.clone();
            for (key, indices) in &fallback {
                let Some(pos) = key
                    .strip_prefix('#')
                    .and_then(|rest| rest.parse::<i32>().ok())
                else {
                    continue;
                };
                if !seen_positions.insert(pos) {
                    continue;
                }
                let flags = self
                    .facts()
                    .try_get_generic_parameter_flags(false, owner.index, pos)
                    .map(|raw| GenericParameterConstraintFlags(raw as u16))
                    .unwrap_or(GenericParameterConstraintFlags::NONE);
                matches.push(ScopedGenericParameter {
                    owner_kind: GenericParameterOwnerKind::EnclosingType,
                    position: pos,
                    name: Arc::from(if pos == 0 {
                        "T".to_string()
                    } else {
                        format!("T{}", pos)
                    }),
                    global_parameter_index: None,
                    owner_type: Some(owner_key.clone()),
                    owner_method: None,
                    flags,
                    type_constraints: self.resolve_constraint_type_keys(indices),
                });
            }
        }

        matches.sort_by_key(|param| param.position);
        Arc::from(matches)
    }

    /// 方法的型参表。
    pub fn method_parameters_of(&self, method: &MethodKey) -> Arc<[ScopedGenericParameter]> {
        let mut matches: Vec<ScopedGenericParameter> = Vec::new();
        let mut seen_positions: HashSet<i32> = HashSet::new();
        for definition in self.method_definitions_for(method) {
            for (global_index, info) in self.facts().generic_parameters() {
                if !info.is_method
                    || info.owner_index != definition.index
                    || !seen_positions.insert(info.position)
                {
                    continue;
                }
                let flags = self
                    .facts()
                    .try_get_generic_parameter_flags(true, definition.index, info.position)
                    .map(|raw| GenericParameterConstraintFlags(raw as u16))
                    .unwrap_or(GenericParameterConstraintFlags::NONE);
                let constraints =
                    self.resolve_constraint_keys(true, definition.index, info.position, &info.name);
                matches.push(ScopedGenericParameter {
                    owner_kind: GenericParameterOwnerKind::EnclosingMethod,
                    position: info.position,
                    name: Arc::from(info.name.as_str()),
                    global_parameter_index: Some(*global_index),
                    owner_type: Some(method.declaring_type.clone()),
                    owner_method: Some(method.clone()),
                    flags,
                    type_constraints: constraints,
                });
            }

            if matches.is_empty()
                && let Some(fallback) = self.facts().generic_constraints(true, definition.index)
                && !fallback.is_empty()
            {
                let fallback = fallback.clone();
                for (key, indices) in &fallback {
                    let Some(pos) = key
                        .strip_prefix('#')
                        .and_then(|rest| rest.parse::<i32>().ok())
                    else {
                        continue;
                    };
                    if !seen_positions.insert(pos) {
                        continue;
                    }
                    let flags = self
                        .facts()
                        .try_get_generic_parameter_flags(true, definition.index, pos)
                        .map(|raw| GenericParameterConstraintFlags(raw as u16))
                        .unwrap_or(GenericParameterConstraintFlags::NONE);
                    matches.push(ScopedGenericParameter {
                        owner_kind: GenericParameterOwnerKind::EnclosingMethod,
                        position: pos,
                        name: Arc::from(if pos == 0 {
                            "T".to_string()
                        } else {
                            format!("T{}", pos)
                        }),
                        global_parameter_index: None,
                        owner_type: Some(method.declaring_type.clone()),
                        owner_method: Some(method.clone()),
                        flags,
                        type_constraints: self.resolve_constraint_type_keys(indices),
                    });
                }
            }
        }

        matches.sort_by_key(|param| param.position);
        Arc::from(matches)
    }

    /// 候选实参满不满足该型参的全部约束（struct / class / new() / 基类 / 接口）。
    pub fn satisfies_constraint(
        &self,
        parameter: &ScopedGenericParameter,
        candidate_argument: &TypeKey,
        context: Option<&TypeKey>,
    ) -> bool {
        // 裸类型形参实参：若当前作用域能解析，按传递约束核验；无法解析时放行以避免误杀开放泛型转发。
        if Self::is_bare_type_parameter(candidate_argument) {
            let Some(arg_param) = self.resolve_scoped_parameter(candidate_argument, None) else {
                return true;
            };
            if parameter.has_value_type_constraint() && !arg_param.has_value_type_constraint() {
                return false;
            }
            if parameter.has_reference_type_constraint() && arg_param.has_value_type_constraint() {
                return false;
            }
            if parameter.has_default_constructor_constraint()
                && !arg_param.has_default_constructor_constraint()
                && !arg_param.has_value_type_constraint()
            {
                return false;
            }
            return true;
        }

        let is_value_type =
            <Self as IInstanceFieldLookup>::is_value_type(self, candidate_argument, context);
        let is_nullable_value = candidate_argument.namespace.as_ref() == "System"
            && matches!(candidate_argument.name.as_ref(), "Nullable`1" | "Nullable");

        // ECMA-334 §15.2.5: where T : struct 要求非可空值类型（排除引用类型与 Nullable<T>）。
        if parameter.has_value_type_constraint()
            && (is_nullable_value || is_value_type == Some(false))
        {
            return false;
        }

        // ECMA-334 §15.2.5: where T : class 要求引用类型（排除值类型）。
        if parameter.has_reference_type_constraint() && is_value_type == Some(true) {
            return false;
        }

        // ECMA-334 §15.2.5: where T : new() 要求非抽象、非接口且有公有无参构造器（值类型天然满足）。
        if parameter.has_default_constructor_constraint() && is_value_type == Some(false) {
            if <Self as IInstanceFieldLookup>::is_interface(self, candidate_argument, context)
                == Some(true)
            {
                return false;
            }

            if let Some(def) = self.match_unique_type_definition(candidate_argument, true) {
                if def.is_abstract {
                    return false;
                }

                let mut has_default_ctor = false;
                for m in def.methods.start..def.methods.start + def.methods.count {
                    if let Some(m_fact) = self.facts().methods().get(&m)
                        && m_fact.value.name == ".ctor"
                        && m_fact.value.is_static != Some(true)
                        && m_fact.value.parameters.count == 0
                    {
                        has_default_ctor = true;
                        break;
                    }
                }

                if def.methods.count > 0 && !has_default_ctor {
                    return false;
                }
            }
        }

        // 检查显式基类与接口约束（跳过 System.ValueType — 已由 struct 标志覆盖；跳过未定型的裸形参约束）。
        for constraint in parameter.constraints() {
            if Self::is_bare_type_parameter(constraint) {
                continue;
            }

            if constraint.namespace.as_ref() == "System"
                && constraint.name.as_ref() == "ValueType"
                && constraint.arguments().is_empty()
            {
                if is_value_type == Some(false) {
                    return false;
                }
                continue;
            }

            if constraint.namespace.as_ref() == "System"
                && constraint.name.as_ref() == "Object"
                && constraint.arguments().is_empty()
            {
                continue;
            }

            if <Self as IInstanceFieldLookup>::is_assignable_to(
                self,
                candidate_argument,
                constraint,
                context,
            ) == Some(false)
            {
                return false;
            }
        }

        true
    }

    /// 一组类型实参满不满足泛型定义的约束。
    pub fn satisfies_type_arguments(
        &self,
        generic_type: &TypeKey,
        arguments: &[TypeKey],
        context: Option<&TypeKey>,
    ) -> bool {
        if arguments.is_empty() {
            return true;
        }

        let parameters = self.type_parameters_of(generic_type);
        if parameters.is_empty() {
            // 特殊兜底：System.Nullable<T> 的 where T : struct（即使 FactDb 缺泛型标志也能拦截 Nullable<object>）。
            if generic_type.namespace.as_ref() == "System"
                && matches!(generic_type.name.as_ref(), "Nullable`1" | "Nullable")
                && arguments.len() == 1
            {
                let synthetic = ScopedGenericParameter {
                    owner_kind: GenericParameterOwnerKind::EnclosingType,
                    position: 0,
                    name: Arc::from("T"),
                    global_parameter_index: None,
                    owner_type: None,
                    owner_method: None,
                    flags: GenericParameterConstraintFlags::NOT_NULLABLE_VALUE_TYPE_CONSTRAINT,
                    type_constraints: Arc::from(Vec::new()),
                };
                return self.satisfies_constraint(&synthetic, &arguments[0], context);
            }
            return true;
        }

        for i in 0..parameters.len().min(arguments.len()) {
            if !self.satisfies_constraint(&parameters[i], &arguments[i], context) {
                return false;
            }
        }
        true
    }

    /// 一组方法类型实参满不满足方法定义的约束。
    pub fn satisfies_method_type_arguments(
        &self,
        method: &MethodKey,
        arguments: &[TypeKey],
        context: Option<&TypeKey>,
    ) -> bool {
        if arguments.is_empty() {
            return true;
        }

        let parameters = self.method_parameters_of(method);
        for i in 0..parameters.len().min(arguments.len()) {
            if !self.satisfies_constraint(&parameters[i], &arguments[i], context) {
                return false;
            }
        }
        true
    }

    fn resolve_constraint_keys(
        &self,
        is_method: bool,
        owner_index: i32,
        position: i32,
        name: &str,
    ) -> Arc<[TypeKey]> {
        let Some(map) = self.facts().generic_constraints(is_method, owner_index) else {
            return Arc::from(Vec::new());
        };
        let positional_key =
            khymics_frontend::metadata::fact_db::FactDb::positional_parameter_key(position);
        if let Some(by_position) = map.get(&positional_key) {
            return self.resolve_constraint_type_keys(by_position);
        }
        match map.get(name) {
            Some(by_name) => self.resolve_constraint_type_keys(by_name),
            None => Arc::from(Vec::new()),
        }
    }

    fn resolve_constraint_type_keys(&self, type_indices: &[i32]) -> Arc<[TypeKey]> {
        if type_indices.is_empty() {
            return Arc::from(Vec::new());
        }
        let mut builder: Vec<TypeKey> = Vec::new();
        for index in type_indices {
            if let TypeConstraint::ManagedReference { ty: Some(key), .. } =
                self.resolve_type(*index, &EvidenceSet::empty(), 0)
                && !builder.contains(&key)
            {
                builder.push(key);
            }
        }
        Arc::from(builder)
    }

    // --- 中央私有助手镜像（F8 中央未导出） ---

    fn match_unique_type_definition(
        &self,
        key: &TypeKey,
        strip_arguments_first: bool,
    ) -> Option<TypeDefinition> {
        let stripped = TypeKey::with_generic_arguments(
            key.assembly.clone(),
            key.namespace.clone(),
            key.name.clone(),
            Arc::from(Vec::new()),
        );
        if strip_arguments_first {
            if let Some(definition) = self.match_unique_type(&stripped) {
                return Some(definition.value.clone());
            }
        }
        self.match_unique_type(key)
            .map(|definition| definition.value.clone())
    }

    /// 字段的声明类型键：嵌套类型带外层全名作命名空间（`List`1.Enumerator`）。
    fn declaring_type_key(&self, declaring: &TypeDefinition) -> TypeKey {
        self.type_key_for(declaring.index).unwrap_or_else(|| {
            TypeKey::new(
                declaring.assembly_name.clone(),
                declaring.namespace.clone(),
                declaring.name.clone(),
            )
        })
    }

    /// `TypeParameterKey` 把类级 VAR 写成 `T` / `T1` / `T2`，把双泛型的方法级 MVAR 写成 `TM` / `TM1` / `TM2`。
    pub(crate) fn type_parameter_slot(&self, key: &TypeKey) -> Option<i32> {
        if !key.assembly.is_empty() || !key.namespace.is_empty() || key.is_constructed() {
            return None;
        }
        if let Some(method_slot) = Self::positional_method_type_parameter(key) {
            return Some(method_slot);
        }
        if key.name.as_ref() == "T" {
            return Some(0);
        }
        if !key.name.starts_with('T') {
            return None;
        }
        let Ok(index) = key.name[1..].parse::<i32>() else {
            return None;
        };
        // 小数字就是容器内位置；只有查不到位置的大下标才是全局下标。
        if index < 16 {
            return Some(index);
        }
        self.facts()
            .generic_parameter_positions()
            .get(&index)
            .copied()
    }

    fn positional_method_type_parameter_name(name: &str) -> Option<i32> {
        if name == "TM" {
            return Some(0);
        }
        if name.starts_with("TM")
            && name.len() > 2
            && let Ok(position) = name[2..].parse::<i32>()
            && position > 0
        {
            Some(position)
        } else {
            None
        }
    }
}
