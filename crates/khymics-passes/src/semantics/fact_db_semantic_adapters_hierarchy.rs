//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.Hierarchy.cs`
//! (additional `impl FactDbSemanticAdapters` block; see `fact_db_semantic_adapters.rs`).
//!
//! 超类型闭包：父类链（`parent_type_spec_index` 的 GENERICINST 优先）+ 每环自己声明的
//! 接口（晚绑 `DeclaredInterfaces` 回调）+ 泛型实参代换；数组按 ECMA-335 的协变规则。
//! NOTE(port): `DeclaredInterfaces` 回调槽已在中央结构预留（`set_declared_interfaces`），
//! 但装配点在会话构建处（本批不编辑的文件）：未装上时只走类链，接口扩展为空。
//! 精确缺口签名：宿主须调用 `set_declared_interfaces(Arc<dyn Fn(i32) -> Arc<[i32]> + Send + Sync>)`
//! （typedef 下标 → `MetadataTypeMembers.interfaces` 段的 Il2CppType 下标）。

use std::sync::Arc;

use khymics_core::ir::ManagedArrayType;
use khymics_core::model::TypeKey;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::semantic_resolvers::{IInstanceFieldLookup, is_primitive_value_type};

thread_local! {
    /// 超类型闭包求值中的防环集（原来把占位 `None` 先塞进共享缓存：并行 worker 在
    /// 这段窗口里读到占位 `None`，就把别的线程「正在算」当成「算不出」）。按线程记。
    static ACTIVE_SUPERTYPES: std::cell::RefCell<indexmap::IndexSet<TypeKey>> =
        std::cell::RefCell::new(indexmap::IndexSet::new());
}

const ARRAY_INTERFACES: [&str; 6] = [
    "IList",
    "ICollection",
    "IEnumerable",
    "ICloneable",
    "IStructuralComparable",
    "IStructuralEquatable",
];

const GENERIC_ARRAY_INTERFACES: [&str; 5] = [
    "IList`1",
    "ICollection`1",
    "IEnumerable`1",
    "IReadOnlyList`1",
    "IReadOnlyCollection`1",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GenericParameterVariance {
    Invariant,
    Covariant,
    Contravariant,
}

impl FactDbSemanticAdapters {
    /// 类型是不是 C# 12 `[InlineArray(N)]` 值类型。适配器按 metadata 事实回答；
    /// 找不到定义时：不是值类型即 `Some(false)`，否则说不清（C# `HasInlineArray`）。
    pub fn has_inline_array(&self, ty: &TypeKey) -> Option<bool> {
        if let Some(definition) = self.match_unique_type(ty) {
            return Some(
                definition
                    .value
                    .inline_array_length
                    .is_some_and(|len| len > 0),
            );
        }
        <Self as IInstanceFieldLookup>::is_value_type(self, ty, None)
            .is_some_and(|value| !value)
            .then_some(false)
    }

    /// `type` 的实例能不能当 `target` 用（`AssignableByHierarchy`）：数组走元素规则；
    /// 接口可赋给 `object`；其余按超类型闭包 + 同实例/合法型变判定。求不出时 `None`。
    pub fn assignable_by_hierarchy(&self, ty: &TypeKey, target: &TypeKey) -> Option<bool> {
        if ManagedArrayType::is_array_key(ty) {
            return self.array_assignable(ty, target);
        }
        if is_system_object(target)
            && <Self as IInstanceFieldLookup>::is_interface(self, ty, None) == Some(true)
        {
            return Some(true);
        }
        let supers = self.supertypes_of_key(ty)?;
        supers
            .iter()
            .any(|candidate| self.same_or_variant_instantiation(candidate, target))
            .then_some(true)
    }

    /// 几个引用类型的最小公共超类型（C# `CommonSupertype`）：先看某个候选本身就是其余
    /// 各个的超类型；否则在各自闭包交集（去掉 `object`）里取极小元，不止一个时取唯一的类。
    pub fn common_supertype_of(
        &self,
        types: &[TypeKey],
        _context_declaring_type: Option<&TypeKey>,
    ) -> Option<TypeKey> {
        if types.is_empty() {
            return None;
        }
        for candidate in types {
            if types.iter().all(|other| {
                other == candidate || self.assignable_by_hierarchy(other, candidate) == Some(true)
            }) {
                return (!is_system_object(candidate)).then(|| candidate.clone());
            }
        }
        let mut shared: Option<Vec<TypeKey>> = None;
        for ty in types {
            let closure = self.supertypes_of_key(ty)?;
            shared = Some(match shared {
                None => closure
                    .into_iter()
                    .filter(|item| !is_system_object(item))
                    .collect(),
                Some(existing) => existing
                    .into_iter()
                    .filter(|item| closure.iter().any(|other| same_type(other, item)))
                    .collect(),
            });
        }
        let shared = shared?;
        let minimal: Vec<TypeKey> = shared
            .iter()
            .filter(|item| {
                !shared.iter().any(|other| {
                    !same_type(other, item)
                        && self
                            .supertypes_of_key(other)
                            .is_some_and(|above| above.iter().any(|s| same_type(s, item)))
                })
            })
            .cloned()
            .collect();
        if minimal.len() == 1 {
            return minimal.into_iter().next();
        }
        let classes: Vec<TypeKey> = minimal
            .into_iter()
            .filter(|item| {
                <Self as IInstanceFieldLookup>::is_interface(self, item, None) == Some(false)
            })
            .collect();
        (classes.len() == 1).then(|| classes.into_iter().next().expect("len == 1"))
    }

    /// 全部超类型（含自身；C# `Supertypes`，memo 化 + 递归占位防环）。
    /// 裸类型形参不进全局缓存（约束随当前方法上下文变）。
    pub fn supertypes_of_key(&self, ty: &TypeKey) -> Option<Vec<TypeKey>> {
        if Self::is_bare_type_parameter(ty) && self.match_unique_type(ty).is_none() {
            return self.compute_generic_parameter_constraint_supertypes(ty);
        }
        if let Some(cached) = self
            .supertypes_cache_slot()
            .lock()
            .expect("supertypes_cache poisoned")
            .get(ty)
            .cloned()
        {
            return cached.map(|items| items.to_vec());
        }
        // 递归中的防环：继承关系成环（坏 metadata）时不至于死循环。
        if !ACTIVE_SUPERTYPES.with(|active| active.borrow_mut().insert(ty.clone())) {
            return None;
        }
        let computed = self.compute_supertypes(ty);
        ACTIVE_SUPERTYPES.with(|active| {
            active.borrow_mut().shift_remove(ty);
        });
        self.supertypes_cache_slot()
            .lock()
            .expect("supertypes_cache poisoned")
            .insert(
                ty.clone(),
                computed.as_ref().map(|items| Arc::from(items.clone())),
            );
        computed
    }

    /// C# `ComputeGenericParameterConstraintSupertypes`：形参 + 其约束类型及闭包。
    fn compute_generic_parameter_constraint_supertypes(
        &self,
        ty: &TypeKey,
    ) -> Option<Vec<TypeKey>> {
        let constraints = self.constraint_types_of(ty);
        if constraints.is_empty() {
            return None;
        }
        let mut collected: Vec<TypeKey> = vec![ty.clone()];
        for constraint_key in &constraints {
            if !collected
                .iter()
                .any(|existing| same_type(existing, constraint_key))
            {
                collected.push(constraint_key.clone());
            }
            if let Some(supers) = self.supertypes_of_key(constraint_key) {
                for candidate in supers {
                    if !collected
                        .iter()
                        .any(|existing| same_type(existing, &candidate))
                    {
                        collected.push(candidate);
                    }
                }
            }
        }
        (collected.len() > 1).then_some(collected)
    }

    /// C# `ComputeSupertypes`：自身 + 父类（代换后闭包）+ 本环声明的接口（代换后闭包）。
    fn compute_supertypes(&self, ty: &TypeKey) -> Option<Vec<TypeKey>> {
        if Self::is_bare_type_parameter(ty) && self.match_unique_type(ty).is_none() {
            return self.compute_generic_parameter_constraint_supertypes(ty);
        }
        // 构造键先按带实参的键查定义，避免 Definition 丢掉元数后撞同名非泛型类。
        let definition = (ty.is_constructed())
            .then(|| self.match_unique_type(ty))
            .flatten()
            .or_else(|| self.match_unique_type(&ty.definition()))
            .or_else(|| {
                ty.name
                    .contains('<')
                    .then(|| self.try_parse_printed_generic_definition(ty))
                    .flatten()
            })?;
        let arguments = ty.arguments();
        let mut builder: Vec<TypeKey> = vec![ty.clone()];
        if let Some(parent) = self.parent_of(&definition.value) {
            let substituted = substitute(&parent, arguments, 0);
            self.add_closure(&mut builder, substituted);
        }
        if let Some(callback) = self.declared_interfaces_callback() {
            for index in callback(definition.value.index).iter() {
                if let Some(declared) = self.type_key_for_type_index(*index) {
                    let substituted = substitute(&declared, arguments, 0);
                    self.add_closure(&mut builder, substituted);
                }
            }
        }
        Some(builder)
    }

    fn add_closure(&self, builder: &mut Vec<TypeKey>, candidate: TypeKey) {
        if let Some(closure) = self.supertypes_of_key(&candidate) {
            for item in closure {
                if !builder.iter().any(|seen| same_instantiation(seen, &item)) {
                    builder.push(item);
                }
            }
        } else if !builder
            .iter()
            .any(|seen| same_instantiation(seen, &candidate))
        {
            // 找不到定义的超类型至少它自己算。
            builder.push(candidate);
        }
    }

    /// 父类：Il2CppType 形式的父类（GENERICINST 带实参）优先，没有再用 typedef 下标。
    fn parent_of(
        &self,
        definition: &khymics_frontend::metadata::fact_models::TypeDefinition,
    ) -> Option<TypeKey> {
        definition
            .parent_type_spec_index
            .and_then(|spec| self.type_key_for_type_index(spec))
            .or_else(|| {
                definition
                    .parent_type_index
                    .and_then(|index| self.type_key_for(index))
            })
    }

    /// C# `SameOrVariantInstantiation`：完全相同实参或合法泛型型变（值类型实参绝不参与型变）。
    pub(crate) fn same_or_variant_instantiation(&self, candidate: &TypeKey, target: &TypeKey) -> bool {
        if !TypeKey::same_definition(candidate, target) && !same_array_name(candidate, target) {
            return false;
        }
        if target.arguments().is_empty() {
            return true;
        }
        if candidate.arguments().len() != target.arguments().len() {
            return false;
        }
        for index in 0..target.arguments().len() {
            let src_arg = &candidate.arguments()[index];
            let dst_arg = &target.arguments()[index];
            if same_instantiation(src_arg, dst_arg) {
                continue;
            }
            let variance = self.variance_of(target, index as i32);
            if variance == GenericParameterVariance::Invariant {
                return false;
            }
            // 型变只适用于已证引用类型实参（`is not false`：未知也不行）。
            if <Self as IInstanceFieldLookup>::is_value_type(self, src_arg, None) != Some(false)
                || <Self as IInstanceFieldLookup>::is_value_type(self, dst_arg, None) != Some(false)
            {
                return false;
            }
            match variance {
                GenericParameterVariance::Covariant => {
                    if self.assignable_by_hierarchy(src_arg, dst_arg) != Some(true) {
                        return false;
                    }
                }
                GenericParameterVariance::Contravariant => {
                    if self.assignable_by_hierarchy(dst_arg, src_arg) != Some(true) {
                        return false;
                    }
                }
                GenericParameterVariance::Invariant => return false,
            }
        }
        true
    }

    /// C# `VarianceOf`：优先 metadata 的 GenericParameter.Flags（VarianceMask 0x3），
    /// 否则退回 BCL 白名单。`IsAssignableTo` 在型变判定里以本文件层级判定近似
    /// （C# 的宽口径入口在中央文件，见主文件 `assignable_by_hierarchy` 的调用面）。
    fn variance_of(&self, generic_type: &TypeKey, index: i32) -> GenericParameterVariance {
        let arity = generic_type.arguments().len() as i32;
        if arity == 0 || index < 0 || index >= arity {
            return GenericParameterVariance::Invariant;
        }
        let definition = (generic_type.is_constructed())
            .then(|| self.match_unique_type(generic_type))
            .flatten()
            .or_else(|| self.match_unique_type(&generic_type.definition()))
            .or_else(|| {
                generic_type
                    .name
                    .contains('<')
                    .then(|| self.try_parse_printed_generic_definition(generic_type))
                    .flatten()
            });
        if let Some(definition) = &definition
            && let Some(flags) = self
                .facts()
                .try_get_type_generic_parameter_flags(definition.value.index, index)
        {
            return match flags & 0x3 {
                1 => GenericParameterVariance::Covariant,
                2 => GenericParameterVariance::Contravariant,
                _ => GenericParameterVariance::Invariant,
            };
        }
        let name = &generic_type.name;
        let stem = match name.find('`') {
            Some(tick) => &name[..tick],
            None => name.as_ref(),
        };
        match generic_type.namespace.as_ref() {
            "System.Collections.Generic" => match (stem, arity, index) {
                (
                    "IEnumerable"
                    | "IEnumerator"
                    | "IReadOnlyCollection"
                    | "IReadOnlyList"
                    | "IAsyncEnumerable"
                    | "IAsyncEnumerator",
                    1,
                    0,
                ) => GenericParameterVariance::Covariant,
                ("IComparer" | "IEqualityComparer", 1, 0) => {
                    GenericParameterVariance::Contravariant
                }
                _ => GenericParameterVariance::Invariant,
            },
            "System.Linq" => match (stem, arity, index) {
                ("IOrderedQueryable" | "IQueryable", 1, 0) => GenericParameterVariance::Covariant,
                ("IGrouping", 2, 0 | 1) => GenericParameterVariance::Covariant,
                _ => GenericParameterVariance::Invariant,
            },
            "System" => match stem {
                "Action" | "Predicate" | "Comparison" | "IComparable" | "IObserver"
                | "IProgress" => GenericParameterVariance::Contravariant,
                "IObservable" => GenericParameterVariance::Covariant,
                "Func" => {
                    if index == arity - 1 {
                        GenericParameterVariance::Covariant
                    } else {
                        GenericParameterVariance::Contravariant
                    }
                }
                "Converter" if arity == 2 => {
                    if index == 0 {
                        GenericParameterVariance::Contravariant
                    } else {
                        GenericParameterVariance::Covariant
                    }
                }
                _ => GenericParameterVariance::Invariant,
            },
            _ => GenericParameterVariance::Invariant,
        }
    }

    /// C# `ArrayAssignable`：`System.Array`/`object`/非泛型数组接口、同维数组元素、泛型数组接口一族。
    fn array_assignable(&self, array: &TypeKey, target: &TypeKey) -> Option<bool> {
        let rank = ManagedArrayType::rank_of_name(&array.name);
        let element = strip_rank_suffix(array, rank);
        if (target.namespace.as_ref() == "System"
            && matches!(target.name.as_ref(), "Object" | "Array" | "ICloneable"))
            || (target.namespace.as_ref() == "System.Collections"
                && ARRAY_INTERFACES.contains(&target.name.as_ref())
                && target.arguments().is_empty())
        {
            return Some(true);
        }
        if ManagedArrayType::is_array_key(target) {
            if ManagedArrayType::rank_of_name(&target.name) != rank {
                return None;
            }
            let target_element = strip_rank_suffix(target, rank);
            return self.element_assignable(&element, &target_element);
        }
        if rank == 1
            && target.namespace.as_ref() == "System.Collections.Generic"
            && GENERIC_ARRAY_INTERFACES.contains(&target.name.as_ref())
            && target.arguments().len() == 1
        {
            return self.element_assignable(&element, &target.arguments()[0]);
        }
        None
    }

    /// C# `ElementAssignable`：相同即可；引用元素可以协变，值类型元素不行。
    fn element_assignable(&self, element: &TypeKey, target: &TypeKey) -> Option<bool> {
        if same_instantiation(element, target) {
            return Some(true);
        }
        if <Self as IInstanceFieldLookup>::is_value_type(self, element, None) != Some(false) {
            return None;
        }
        if target.namespace.as_ref() == "System" && target.name.as_ref() == "Object" {
            Some(true)
        } else {
            self.assignable_by_hierarchy(element, target)
        }
    }

    pub fn is_primitive_value_type_key(ty: &TypeKey) -> bool {
        is_primitive_value_type(ty)
    }
}

fn strip_rank_suffix(key: &TypeKey, rank: i32) -> TypeKey {
    let suffix = ManagedArrayType::rank_suffix(rank);
    let mut element = key.clone();
    if let Some(stripped) = key.name.strip_suffix(&suffix) {
        element.name = Arc::from(stripped);
    }
    element
}

/// C# `Substitute`：把定义里的类型形参（`T`、`T1`…，按容器内位置）换成实参；
/// 数组元素里的形参也要代换；实参不够就原样留着。
fn substitute(key: &TypeKey, arguments: &[TypeKey], depth: usize) -> TypeKey {
    if depth >= 32 || arguments.is_empty() {
        return key.clone();
    }
    let rank = ManagedArrayType::rank_of_name(&key.name);
    if rank >= 1 {
        let suffix = ManagedArrayType::rank_suffix(rank);
        let Some(stripped) = key.name.strip_suffix(&suffix) else {
            return key.clone();
        };
        let mut element = key.clone();
        element.name = Arc::from(stripped);
        let substituted_element = substitute(&element, arguments, depth + 1);
        if substituted_element == element {
            return key.clone();
        }
        let mut out = substituted_element;
        out.name = Arc::from(format!("{}{suffix}", out.name));
        return out;
    }
    if key.assembly.is_empty()
        && key.namespace.is_empty()
        && let Some(position) = type_parameter_position(&key.name)
    {
        return arguments
            .get(position)
            .cloned()
            .unwrap_or_else(|| key.clone());
    }
    if !key.is_constructed() {
        return key.clone();
    }
    let substituted: Vec<TypeKey> = key
        .arguments()
        .iter()
        .map(|argument| substitute(argument, arguments, depth + 1))
        .collect();
    let mut out = key.clone();
    out.generic_arguments = Arc::from(substituted);
    out
}

fn type_parameter_position(name: &str) -> Option<usize> {
    if name == "T" {
        return Some(0);
    }
    let digits = name.strip_prefix('T')?;
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    match digits.parse::<usize>() {
        Ok(position) if position > 0 => Some(position),
        _ => None,
    }
}

/// C# `SameType`：两边按 `SameInstantiation` 互比（目标没写实参时只比定义）。
fn same_type(left: &TypeKey, right: &TypeKey) -> bool {
    same_instantiation(left, right) && same_instantiation(right, left)
}

/// C# `SameInstantiation`（470–496 行）。
fn same_instantiation(candidate: &TypeKey, target: &TypeKey) -> bool {
    if !TypeKey::same_definition(candidate, target) && !same_array_name(candidate, target) {
        return false;
    }
    if target.arguments().is_empty() {
        return true;
    }
    if candidate.arguments().len() != target.arguments().len() {
        return false;
    }
    candidate
        .arguments()
        .iter()
        .zip(target.arguments().iter())
        .all(|(left, right)| same_instantiation(left, right))
}

/// C# `SameArrayName`（498–501 行）。
fn same_array_name(left: &TypeKey, right: &TypeKey) -> bool {
    ManagedArrayType::is_array_key(left)
        && ManagedArrayType::is_array_key(right)
        && left.full_name() == right.full_name()
}

fn is_system_object(ty: &TypeKey) -> bool {
    ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Object" && ty.arguments().is_empty()
}
