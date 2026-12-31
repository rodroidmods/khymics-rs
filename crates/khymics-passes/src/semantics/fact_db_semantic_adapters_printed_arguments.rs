//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.PrintedArguments.cs`
//! (additional `impl FactDbSemanticAdapters` block).
//!
//! 打印形的类型实参认回 metadata 里的类型：先在正在分析的实例体自己的实参里找，
//! 再在全程序的泛型实例实参表里找；对上的不止一个就不认，键原样留着。
//! 与 C# `_bodyPrintedArguments` 对齐，实例作用域随 `AnalyzingInstance` 进出
//! （见 `fact_db_semantic_adapters_body_instance` 的 thread-local 实例）。

use std::cell::RefCell;
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::ir::ManagedArrayType;
use khymics_core::model::TypeKey;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::fully_shared_generic_abi;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::semantic_resolvers::is_primitive_value_type;

thread_local! {
    /// C# `_bodyPrintedArguments`（随实例作用域进出，`analyzing_instance` 切换并恢复）。
    static BODY_PRINTED_ARGUMENTS: RefCell<Option<Arc<IndexMap<String, Vec<TypeKey>>>>> =
        const { RefCell::new(None) };
}

thread_local! {
    /// C# `_canonicalInBody`（体内的 `Canonical` 结果，随实例体切换）。
    static CANONICAL_IN_BODY: RefCell<IndexMap<TypeKey, TypeKey>> =
        RefCell::new(IndexMap::new());
}

/// 进入实例作用域时要恢复的旧表（`analyzing_instance` 用）。
pub struct BodyPrintedScope {
    previous: Option<Arc<IndexMap<String, Vec<TypeKey>>>>,
    previous_canonical: IndexMap<TypeKey, TypeKey>,
}

impl Drop for BodyPrintedScope {
    fn drop(&mut self) {
        BODY_PRINTED_ARGUMENTS.with(|slot| {
            *slot.borrow_mut() = self.previous.take();
        });
        CANONICAL_IN_BODY.with(|slot| {
            *slot.borrow_mut() = std::mem::take(&mut self.previous_canonical);
        });
    }
}

/// 设置当前实例体的实参表并返回恢复守卫（`AnalyzingInstance` 的打印形支）。
pub fn set_body_printed_arguments(
    table: Option<Arc<IndexMap<String, Vec<TypeKey>>>>,
) -> BodyPrintedScope {
    let previous =
        BODY_PRINTED_ARGUMENTS.with(|slot| std::mem::replace(&mut *slot.borrow_mut(), table));
    let previous_canonical = CANONICAL_IN_BODY.with(|slot| std::mem::take(&mut *slot.borrow_mut()));
    BodyPrintedScope {
        previous,
        previous_canonical,
    }
}

fn current_body_printed_arguments() -> Option<Arc<IndexMap<String, Vec<TypeKey>>>> {
    BODY_PRINTED_ARGUMENTS.with(|slot| slot.borrow().clone())
}

impl FactDbSemanticAdapters {
    /// 全程序泛型实例的实参表（短名 -> 类型列表），第一次用到时建（`PrintedArguments`）。
    pub fn printed_arguments(&self) -> Arc<IndexMap<String, Vec<TypeKey>>> {
        if let Some(cached) = self
            .printed_arguments_slot()
            .lock()
            .expect("printed_arguments poisoned")
            .clone()
        {
            return cached;
        }
        let mut built: IndexMap<String, Vec<TypeKey>> = IndexMap::new();
        for inst in self.facts().generic_insts().values() {
            for type_index in &inst.value.type_indices {
                self.add_printed_argument_index(&mut built, *type_index);
            }
        }
        let built = Arc::new(built);
        *self
            .printed_arguments_slot()
            .lock()
            .expect("printed_arguments poisoned") = Some(built.clone());
        built
    }

    /// 正在分析的实例体自己的实参表（`BodyPrintedArguments`）。
    pub(crate) fn body_printed_arguments(
        &self,
        class_arguments: &[i32],
        method_arguments: &[i32],
    ) -> Option<Arc<IndexMap<String, Vec<TypeKey>>>> {
        let mut found: Option<IndexMap<String, Vec<TypeKey>>> = None;
        for index in class_arguments.iter().chain(method_arguments.iter()) {
            let table = found.get_or_insert_with(IndexMap::new);
            self.add_printed_argument_index(table, *index);
        }
        found.filter(|table| !table.is_empty()).map(Arc::new)
    }

    /// 实参表的一项和它里面的实参（泛型实例逐层展开；`AddPrintedArgument`）。
    fn add_printed_argument_index(
        &self,
        index: &mut IndexMap<String, Vec<TypeKey>>,
        type_index: i32,
    ) {
        if let Some(key) = self.type_key_for_type_index(type_index) {
            Self::add_printed_argument_key(index, &key, 0);
        }
    }

    fn add_printed_argument_key(
        index: &mut IndexMap<String, Vec<TypeKey>>,
        key: &TypeKey,
        depth: usize,
    ) {
        if depth > 8
            || key.name.is_empty()
            || ManagedArrayType::is_array_key(key)
            || is_primitive_value_type(key)
            || (key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(), "Object" | "String"))
            || fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(
                &key.definition(),
            )
            || FactDbSemanticAdapters::positional_type_parameter(key).is_some()
        {
            return;
        }
        let name = PrintedGenericTypeKeys::strip_arity(&key.name);
        let keys = index.entry(name).or_default();
        if !keys.contains(key) {
            keys.push(key.clone());
        }
        for argument in key.arguments() {
            Self::add_printed_argument_key(index, argument, depth + 1);
        }
    }

    /// 打印形键的规范化（`Canonical`）：实参逐层换成认回来的类型。
    pub fn canonical_printed(&self, key: &TypeKey, body_only: bool) -> TypeKey {
        if !key.is_constructed() && !key.assembly.is_empty() {
            return key.clone();
        }
        if body_only && current_body_printed_arguments().is_none() {
            return key.clone();
        }
        let in_body_cache = body_only || current_body_printed_arguments().is_some();
        if in_body_cache {
            let cache_key = if body_only {
                let mut marked = key.clone();
                marked.assembly = Arc::from(format!("?{}", key.assembly));
                marked
            } else {
                key.clone()
            };
            if let Some(found) =
                CANONICAL_IN_BODY.with(|slot| slot.borrow().get(&cache_key).cloned())
            {
                return found;
            }
            let found = self.canonical_printed_depth(key, body_only, 0);
            CANONICAL_IN_BODY.with(|slot| {
                slot.borrow_mut().insert(cache_key, found.clone());
            });
            return found;
        }
        if let Some(found) = self
            .canonical_cache_slot()
            .lock()
            .expect("canonical cache poisoned")
            .get(key)
            .cloned()
        {
            return found;
        }
        let found = self.canonical_printed_depth(key, body_only, 0);
        self.canonical_cache_slot()
            .lock()
            .expect("canonical cache poisoned")
            .insert(key.clone(), found.clone());
        found
    }

    fn canonical_printed_depth(&self, key: &TypeKey, body_only: bool, depth: usize) -> TypeKey {
        if depth > 8 || key.name.is_empty() {
            return key.clone();
        }
        if key.assembly.is_empty()
            && let Some(resolved) = self
                .resolve_printed_argument(key, body_only || (depth == 0 && !key.is_constructed()))
        {
            return resolved;
        }
        if !key.is_constructed() {
            return key.clone();
        }
        let mut changed = false;
        let mut arguments: Vec<TypeKey> = Vec::new();
        for argument in key.arguments() {
            let next = self.canonical_printed_depth(argument, body_only, depth + 1);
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

    /// 打印形拆出来的一枚实参键在 metadata 里的那个类型（`ResolvePrintedArgument`）。
    pub fn resolve_printed_argument(&self, printed: &TypeKey, body_only: bool) -> Option<TypeKey> {
        if !printed.assembly.is_empty()
            || printed.name.is_empty()
            || fully_shared_generic_abi::FullySharedGenericAbi::is_fully_shared_generic_type(
                printed,
            )
            || FactDbSemanticAdapters::positional_type_parameter(printed).is_some()
        {
            return None;
        }
        if let Some(unique) =
            unique_in_table(current_body_printed_arguments().as_deref(), printed, self)
        {
            return Some(unique);
        }
        if body_only {
            return None;
        }
        unique_in_table(Some(&*self.printed_arguments()), printed, self)
    }

    /// `SamePrinted` 需要查定义外层：经中央 `type_key_definition_index_for`。
    fn same_printed(&self, printed: &TypeKey, exact: &TypeKey, depth: usize) -> bool {
        if depth > 8 {
            return false;
        }
        // 基元：打印形把关键字收成了 System 的键（程序集不比）。
        if printed.namespace.as_ref() == "System"
            && printed.arguments().is_empty()
            && !printed.assembly.is_empty()
        {
            return exact.namespace.as_ref() == "System"
                && exact.arguments().is_empty()
                && printed.name == exact.name;
        }
        if PrintedGenericTypeKeys::strip_arity(&printed.name)
            != PrintedGenericTypeKeys::strip_arity(&exact.name)
            || printed.arguments().len() != exact.arguments().len()
        {
            return false;
        }
        for (printed_arg, exact_arg) in printed.arguments().iter().zip(exact.arguments().iter()) {
            if !self.same_printed(printed_arg, exact_arg, depth + 1) {
                return false;
            }
        }
        if printed.namespace.is_empty() {
            // 嵌套类型的键把外层全名放在命名空间位，定义上记着外层。
            let Some(definition_index) = self.type_key_definition_index_for(exact) else {
                return false;
            };
            let Some(fact) = self.type_definition(definition_index) else {
                return false;
            };
            return match fact.value.declaring_type_index {
                None => true,
                Some(outer) => outer == fact.value.index,
            };
        }
        let written = PrintedGenericTypeKeys::strip_arity(&printed.namespace);
        let actual = PrintedGenericTypeKeys::strip_arity(&exact.namespace);
        written == actual || actual.ends_with(&format!(".{written}"))
    }
}

fn unique_in_table(
    index: Option<&IndexMap<String, Vec<TypeKey>>>,
    printed: &TypeKey,
    adapters: &FactDbSemanticAdapters,
) -> Option<TypeKey> {
    let index = index?;
    let name = PrintedGenericTypeKeys::strip_arity(&printed.name);
    let candidates = index.get(&name)?;
    let mut found: Option<TypeKey> = None;
    for candidate in candidates {
        if !adapters.same_printed(printed, candidate, 0) {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(candidate.clone());
    }
    found
}
