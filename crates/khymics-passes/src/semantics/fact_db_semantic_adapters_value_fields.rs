//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.ValueFields.cs`
//! (additional `impl FactDbSemanticAdapters` block).
//!
//! 三块公开面：`TrivialConstructorFields`（平凡构造的字段序，防重入 + memo）、
//! `ValueTypeInstanceFields`（值类型实例字段相对未装箱原点的偏移）、
//! `OwnArityChain` / `OwnGenericArity`（元数据的反引号元数反查）。
//!
//! `ValueTypeInstanceFields` 的泛型支经 `generic_value_type_instance_fields`
//! （真实 `GenericValueLayout` 计算）先试泛型布局、拿不到再走非泛型布局。

use std::sync::Arc;

use khymics_core::ir::SemanticMethod;
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField};
use super::trivial_constructor_bodies::TrivialConstructorBodies;

thread_local! {
    /// C# `_verifyingConstructors`：提升构造器体时的防重入集。并行 worker 共用一个适配器，
    /// 共享一张集会把别的 worker 正在认的同一个类型当成重入（认不出平凡构造器），按线程记。
    static VERIFYING_CONSTRUCTORS: std::cell::RefCell<indexmap::IndexSet<(TypeKey, i32)>> =
        std::cell::RefCell::new(indexmap::IndexSet::new());
}

impl FactDbSemanticAdapters {
    /// 装上访问器体提升器（C# `AccessorBodyLifter` 属性的 setter）。
    pub fn set_accessor_body_lifter(
        &self,
        lifter: Option<Arc<dyn Fn(&MethodKey) -> Option<SemanticMethod> + Send + Sync>>,
    ) {
        *self
            .accessor_body_lifter_slot()
            .lock()
            .expect("accessor_body_lifter poisoned") = lifter;
    }

    /// 装上结构化访问器体提升器（C# `StructuredAccessorBodyLifter` 属性的 setter）。
    pub fn set_structured_accessor_body_lifter(
        &self,
        lifter: Option<
            Arc<
                dyn Fn(&MethodKey) -> Option<crate::structuring::structured_ast::StructuredMethod>
                    + Send
                    + Sync,
            >,
        >,
    ) {
        *self
            .structured_accessor_body_lifter_slot()
            .lock()
            .expect("structured_accessor_body_lifter poisoned") = lifter;
    }

    fn trace_trivial_ctor_enabled() -> bool {
        crate::cached_env!("IL2CPP_TRACE_TRIVIAL_CTOR") == Some("1")
    }

    /// 平凡构造器按形参位置写进的字段名（`TrivialConstructorFields`，逐行对应）。
    /// NOTE(port): C# 提升时抛 `KeyNotFound/InvalidData/NotSupported/InvalidOperation`
    /// 当作无体；Rust 的 `Fn` 签名不抛——提升器失败即 `None`，同一效果。
    pub fn trivial_constructor_fields(
        &self,
        owner: &TypeKey,
        arity: i32,
    ) -> Option<Arc<[FieldKey]>> {
        if arity <= 0 {
            return None;
        }
        let Some(lift) = self
            .accessor_body_lifter_slot()
            .lock()
            .expect("accessor_body_lifter poisoned")
            .clone()
        else {
            return None;
        };
        if self.is_value_type_key(owner) != Some(true) {
            return None;
        }
                let key = (owner.clone(), arity);
        if let Some(known) = self
            .trivial_constructors_slot()
            .lock()
            .expect("trivial_constructors poisoned")
            .get(&key)
            .cloned()
        {
            return known;
        }

        // 提升构造器体时又问到同一个：这次不认、不缓存。
        if !VERIFYING_CONSTRUCTORS.with(|set| set.borrow_mut().insert(key.clone())) {
            return None;
        }

        let result = (|| -> Option<Arc<[FieldKey]>> {
            let definition = self.match_unique_type(owner)?;
            let token = self.unique_constructor_token(&definition.value, arity)?;
            let body =
                lift(&MethodKey::new(definition_key(&definition.value), ".ctor").with_token(token));
            let body = body?;
            let names = TrivialConstructorBodies::fields(&body, arity)?;
            if Self::trace_trivial_ctor_enabled() {
                eprintln!(
                    "[trivial-ctor] {} /{} 体={} 块 字段={}",
                    owner.full_name(),
                    arity,
                    body.blocks.len(),
                    names
                        .iter()
                        .map(|n| n.as_ref())
                        .collect::<Vec<_>>()
                        .join(",")
                );
            }
            Some(Arc::from(
                names
                    .iter()
                    .map(|name| FieldKey::new(owner.clone(), name.clone()))
                    .collect::<Vec<_>>(),
            ))
        })();

        if result.is_none() && Self::trace_trivial_ctor_enabled() {
            eprintln!(
                "[trivial-ctor] {} /{} 没有唯一的 {} 元构造（类型 {}）",
                owner.full_name(),
                arity,
                arity,
                if self.match_unique_type(owner).is_some() {
                    "认得出"
                } else {
                    "认不出"
                }
            );
        }

        self.trivial_constructors_slot()
            .lock()
            .expect("trivial_constructors poisoned")
            .insert(key.clone(), result.clone());
        VERIFYING_CONSTRUCTORS.with(|set| {
            set.borrow_mut().shift_remove(&key);
        });
        result
    }

    /// 类型里唯一一个 `arity` 元实例构造器的 token；没有或有重载给 `None`。
    fn unique_constructor_token(
        &self,
        definition: &khymics_frontend::metadata::fact_models::TypeDefinition,
        arity: i32,
    ) -> Option<u32> {
        let mut found: Option<u32> = None;
        let mut index = definition.methods.start;
        let end = definition.methods.start + definition.methods.count;
        while index < end {
            if let Some(method) = self.method_definition(index)
                && method.value.name == ".ctor"
                && method.value.is_static != Some(true)
            {
                let count = if !method.value.parameter_type_indices.is_empty() {
                    method.value.parameter_type_indices.len() as i32
                } else {
                    method.value.parameters.count.max(0)
                };
                if count != arity {
                    index += 1;
                    continue;
                }
                let Some(token) = method.value.token else {
                    return None;
                };
                if found.is_some() {
                    return None;
                }
                found = Some(token);
            }
            index += 1;
        }
        found
    }

    /// 值类型实例字段（相对未装箱原点，`ValueTypeInstanceFields`）。
    /// 泛型支走 `generic_value_type_instance_fields`（真实泛型布局计算）；
    /// 非泛型支的 `LayoutInstanceFields` 在此以定义字段表直算（基类链含父类字段的
    /// 情形未覆盖，值类型无继承字段故无损）。
    pub fn value_type_instance_fields_port(
        &self,
        owner: &TypeKey,
        context_declaring_type: Option<&TypeKey>,
    ) -> Option<Arc<[ValueTypeField]>> {
        if self.is_value_type_key_ctx(owner, context_declaring_type) != Some(true) {
            return None;
        }

        // 泛型支：F5 布局图。拿不到布局时 C# 走非泛型表（`LayoutInstanceFields` 内
        // 还有 `ShouldRejectOpenGenericValueFallback` 门卫，此处无布局图的对应物）。
        if super::printed_generic_type_keys::PrintedGenericTypeKeys::looks_generic(owner)
            && let Some(generic) = self.generic_value_type_instance_fields(owner)
        {
            return Some(generic);
        }

        let definition = self.match_unique_type(owner)?;
        let mut fields: Vec<ValueTypeField> = Vec::new();
        let mut index = definition.value.fields.start;
        let end = definition.value.fields.start + definition.value.fields.count;
        while index < end {
            if let Some(field) = self.field_definition(index)
                && !super::fact_db_semantic_adapters::field_is_static_candidate(self, &field.value)
                && let Some(offset) = field.value.offset
            {
                let binding = self.bind_field(&field.value, &definition.value);
                fields.push(ValueTypeField {
                    key: binding.key,
                    offset,
                    ty: binding.ty,
                });
            }
            index += 1;
        }
        if fields.is_empty() {
            return None;
        }

        // 绝不能盲目减最小偏移：仅在表项按装箱口径（含对象头）存储时才扣头。
        let header = self.object_header_size_value()?;
        let origin = if fields.iter().all(|field| field.offset >= header) {
            header
        } else {
            0
        };
        Some(Arc::from(
            fields
                .into_iter()
                .map(|field| ValueTypeField {
                    key: field.key,
                    offset: field.offset - origin,
                    ty: field.ty,
                })
                .collect::<Vec<_>>(),
        ))
    }

    /// 点分全名（不带 arity）+ 实参个数 → 从最外层到它自己每一层各声明的形参个数。
    pub fn own_arity_chain(&self, ns: &str, name: &str, arguments: i32) -> Option<Arc<[i32]>> {
        if name.is_empty() || arguments <= 0 {
            return None;
        }
        let key = (ns.to_string(), name.to_string(), arguments);
        if let Some(known) = self
            .own_arity_chains_slot()
            .lock()
            .expect("own_arity_chains poisoned")
            .get(&key)
            .cloned()
        {
            return known;
        }

        let placeholder = TypeKey::new("", "System", "Object");
        let mut owner = TypeKey::new("", ns, name);
        owner.generic_arguments = Arc::from(vec![placeholder; arguments.max(0) as usize]);
        let mut chain: Option<Arc<[i32]>> = None;
        let matches = self.types_matching(&owner, None);
        if matches.len() == 1 {
            let mut levels: Vec<i32> = Vec::new();
            let mut level = Some(matches[0].value.clone());
            let mut guard = 0;
            while let Some(definition) = level.take() {
                guard += 1;
                if guard > 8 || levels.len() >= 8 {
                    break;
                }
                let own = match definition.name.rfind('`') {
                    Some(tick) => definition.name[tick + 1..].parse::<i32>().unwrap_or(0),
                    None => 0,
                };
                levels.insert(0, own);
                level = definition
                    .declaring_type_index
                    .and_then(|outer| self.type_definition(outer))
                    .map(|fact| fact.value);
            }
            if levels.iter().sum::<i32>() == arguments {
                chain = Some(Arc::from(levels));
            }
        }

        self.own_arity_chains_slot()
            .lock()
            .expect("own_arity_chains poisoned")
            .insert(key, chain.clone());
        chain
    }

    /// 点分全名对应的唯一类型定义自己声明的泛型形参个数（`OwnGenericArity`）。
    pub fn own_generic_arity(&self, full_name: &str) -> Option<i32> {
        if full_name.is_empty() {
            return None;
        }
        let (namespace, name) = match full_name.rfind('.') {
            Some(dot) => (&full_name[..dot], &full_name[dot + 1..]),
            None => ("", full_name),
        };
        let owner = TypeKey::new("", namespace, name);
        let types = self.types_matching(&owner, None);
        if types.len() == 1 {
            let definition_name = &types[0].value.name;
            return Some(match definition_name.rfind('`') {
                Some(tick) => definition_name[tick + 1..].parse::<i32>().ok()?,
                None => 0,
            });
        }
        if types.is_empty() {
            for arity in 1..=16 {
                let suffixed = TypeKey::new("", namespace, format!("{name}`{arity}"));
                if self.types_matching(&suffixed, None).len() == 1 {
                    return Some(arity);
                }
            }
        }
        None
    }

    fn is_value_type_key(&self, owner: &TypeKey) -> Option<bool> {
        self.is_value_type_key_ctx(owner, None)
    }

    fn is_value_type_key_ctx(&self, owner: &TypeKey, _context: Option<&TypeKey>) -> Option<bool> {
        // C# `IsValueType(owner, context)` 的可用支：数组恒为引用；其余按唯一定义判。
        // NOTE(port): 打印形实参替换（`ResolvePrintedArgument bodyOnly`）与泛型布局支
        // 未移植——Rust 侧 `resolve_printed_argument` 已有，但其锚点在打印形表上；
        // 走中央 `IInstanceFieldLookup::is_value_type` 的同口径近似。
        if khymics_core::ir::ManagedArrayType::is_array_key(owner) {
            return Some(false);
        }
        self.is_value_type(owner, None)
    }
}

/// `DefinitionKey`（InlinedAccessors.cs 1052 行）：定义的键（嵌套名按字段直写，
/// 与 `type_key_for` 的外层全名口径不同，原样保留 C# 本地写法）。
fn definition_key(definition: &khymics_frontend::metadata::fact_models::TypeDefinition) -> TypeKey {
    TypeKey::new(
        definition.assembly_name.clone(),
        definition.namespace.clone(),
        definition.name.clone(),
    )
}
