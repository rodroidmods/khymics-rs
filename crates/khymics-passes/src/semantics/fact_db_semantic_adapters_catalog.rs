//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.Catalog.cs`
//! (additional `impl FactDbSemanticAdapters` block). Implements the
//! `IAnalystCatalog` surface (`FindTypes` / `InstanceFields` / `StaticFields` /
//! `BaseType` / `InstanceSize` / `MethodNames`).

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::TypeConstraint;
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::compiler_generated_names::CompilerGeneratedNames;
use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::i_analyst_catalog::{AnalystField, IAnalystCatalog};
use super::semantic_resolvers::{DispatchMethodInfo, IFieldOffsetResolver, InstanceFieldBinding};

impl FactDbSemanticAdapters {
    /// C# `FindTypes`（Catalog.cs:17–104）：按源码写法找类型。别名表（短名 /
    /// 命名空间.短名 / 外层.短名）首次建后缓存；同名时优先认上下文所在程序集。
    pub fn find_types(&self, name: &str, context: &TypeKey) -> Vec<TypeKey> {
        if name.trim().is_empty() {
            return Vec::new();
        }
        let text = name
            .trim()
            .replace('+', ".")
            .replace("global::", "");
        let names = self.catalog_names();
        let generic = text.find('<');
        let stem = match generic {
            Some(index) if index > 0 => &text[..index],
            _ => text.as_str(),
        };
        let Some(indices) = names.get(stem) else {
            return Vec::new();
        };
        if indices.is_empty() {
            return Vec::new();
        }
        let mut found: Vec<TypeKey> = Vec::new();
        for index in indices {
            if let Some(key) = self.type_key_for(*index)
                && !found.contains(&key)
            {
                found.push(key);
            }
        }
        if found.len() > 1 && !context.assembly.is_empty() {
            let local: Vec<TypeKey> = found
                .iter()
                .filter(|ty| ty.assembly == context.assembly)
                .cloned()
                .collect();
            if local.len() == 1 {
                return local;
            }
        }
        found
    }

    /// C# `_catalogNames`（Catalog.cs:25–79）。
    fn catalog_names(&self) -> Arc<indexmap::IndexMap<String, Vec<i32>>> {
        if let Some(cached) = self
            .catalog_names_cache_slot()
            .lock()
            .expect("catalog_names_cache poisoned")
            .clone()
        {
            return cached;
        }
        let mut names: indexmap::IndexMap<String, Vec<i32>> = indexmap::IndexMap::new();
        for definition in self.facts().types().values() {
            if !definition.can_rewrite() {
                continue;
            }
            let Some(key) = self.type_key_for(definition.value.index) else {
                continue;
            };
            let mut bare = CompilerGeneratedNames::generic_definition_name(&definition.value.name);
            if let Some(tick) = bare.find('`')
                && tick > 0
            {
                bare.truncate(tick);
            }
            let qualified = if key.namespace.is_empty() {
                bare.clone()
            } else {
                format!("{}.{}", catalog_stem(&key.namespace), bare)
            };
            for alias in [bare.clone(), qualified] {
                let list = names.entry(alias).or_default();
                if !list.contains(&definition.value.index) {
                    list.push(definition.value.index);
                }
            }
            if let Some(outer) = definition.value.declaring_type_index
                && outer != definition.value.index
                && let Some(outer_definition) = self.facts().types().get(&outer)
            {
                let outer_name = catalog_stem(&CompilerGeneratedNames::generic_definition_name(
                    &outer_definition.value.name,
                ));
                let nested = format!("{outer_name}.{bare}");
                let list = names.entry(nested).or_default();
                if !list.contains(&definition.value.index) {
                    list.push(definition.value.index);
                }
            }
        }
        let cached = Arc::new(names);
        *self
            .catalog_names_cache_slot()
            .lock()
            .expect("catalog_names_cache poisoned") = Some(cached.clone());
        cached
    }

    /// C# `InstanceFields`（Catalog.cs:132–192）。
    pub fn analyst_instance_fields(&self, owner: &TypeKey, context: &TypeKey) -> Vec<AnalystField> {
        let value = self.is_value_type_in(owner, Some(context)) == Some(true);
        let header = self
            .runtime_layout_object_header_size()
            .unwrap_or(16) as i64;
        let mut fields: Vec<AnalystField> = Vec::new();
        if !owner.is_constructed()
            && let Some(index) = self.catalog_type_index(owner, context)
            && let Some(own) = self.facts().types().get(&index)
        {
            let shift = if value && self.value_type_offsets_are_boxed(&own.value, header) {
                header
            } else {
                0
            };
            let links: Vec<i32> = if value {
                vec![index]
            } else {
                self.type_chain_indices_layout(index)
            };
            for link in links {
                let Some(declaring) = self.facts().types().get(&link) else {
                    continue;
                };
                let start = declaring.value.fields.start;
                let end = start + declaring.value.fields.count;
                for field in start..end {
                    let Some(definition) = self.facts().fields().get(&field) else {
                        continue;
                    };
                    let Some(stored) = definition.value.offset else {
                        continue;
                    };
                    if self.is_static_field(&definition.value) || stored < 0 {
                        continue;
                    }
                    let offset = self.effective_instance_offset(&declaring.value, &definition.value);
                    let ty = match definition.value.type_index {
                        Some(type_index) => self.type_from_index(type_index, EvidenceSet::empty()),
                        None => TypeConstraint::unknown(EvidenceSet::empty()),
                    };
                    let mut key = FieldKey::new(
                        self.declaring_type_key_of(&declaring.value),
                        definition.value.name.clone(),
                    );
                    if let Some(token) = definition.value.token {
                        key = key.with_token(token);
                    }
                    let width = self.storage_width(&ty, Some(context));
                    fields.push(AnalystField::new(key, offset - shift, width, ty, false));
                }
            }
            fields.sort_by_key(|field| field.offset);
            return fields;
        }

        // 泛型实例的布局按实参重算过：逐位移问已有的查询（它会代换实参），只收起点对上的那一个。
        let size = self
            .unboxed_instance_size_in(owner, Some(context))
            .unwrap_or(0) as i64;
        let start = if value { 0 } else { header };
        let end = if value { size } else { size.max(header) };
        let mut at = start;
        while at < end && fields.len() < 64 {
            let Some(binding) =
                <Self as IFieldOffsetResolver>::find_instance_field(self, owner, at, Some(context))
            else {
                at += 1;
                continue;
            };
            let width = self.storage_width(&binding.ty, Some(context));
            fields.push(AnalystField::new(binding.key, at, width, binding.ty, false));
            at += (width.max(1) as i64) - 1;
            at += 1;
        }
        fields
    }

    /// C# `StaticFields`（Catalog.cs:194–237）。
    pub fn analyst_static_fields(&self, owner: &TypeKey, context: &TypeKey) -> Vec<AnalystField> {
        let Some(index) = self.catalog_type_index(owner, context) else {
            return Vec::new();
        };
        let Some(declaring) = self.facts().types().get(&index) else {
            return Vec::new();
        };
        let key = self.declaring_type_key_of(&declaring.value);
        if let Some(static_layout) = self.generic_static_layout(&declaring.value, owner, Some(context))
        {
            let mut fields: Vec<AnalystField> = static_layout
                .fields
                .iter()
                .map(|field| {
                    let mut field_key = FieldKey::new(
                        key.clone(),
                        Self::static_access_name(&field.field.name, &key),
                    );
                    if let Some(token) = field.field.token {
                        field_key = field_key.with_token(token);
                    }
                    AnalystField::new(field_key, field.offset, field.size as i32, field.ty.clone(), true)
                })
                .collect();
            fields.sort_by_key(|field| field.offset);
            return fields;
        }
        let mut fields = Vec::new();
        let start = declaring.value.fields.start;
        let end = start + declaring.value.fields.count;
        for field in start..end {
            let Some(definition) = self.facts().fields().get(&field) else {
                continue;
            };
            let Some(offset) = definition.value.offset else {
                continue;
            };
            if Self::is_thread_local_static_offset(offset)
                || !self.occupies_static_storage(&definition.value)
            {
                continue;
            }
            let ty = match definition.value.type_index {
                Some(type_index) => self.type_from_index(type_index, EvidenceSet::empty()),
                None => TypeConstraint::unknown(EvidenceSet::empty()),
            };
            let mut field_key = FieldKey::new(
                key.clone(),
                Self::static_access_name(&definition.value.name, &key),
            );
            if let Some(token) = definition.value.token {
                field_key = field_key.with_token(token);
            }
            let width = self.storage_width(&ty, Some(context));
            fields.push(AnalystField::new(
                field_key,
                offset as i64,
                width,
                ty,
                true,
            ));
        }
        fields.sort_by_key(|field| field.offset);
        fields
    }

    /// C# `BaseType`（Catalog.cs:239–243）：类型链第二项。
    pub fn catalog_base_type(&self, owner: &TypeKey, _context: &TypeKey) -> Option<TypeKey> {
        let chain = self.type_chain(owner);
        chain.get(1).cloned()
    }

    pub fn catalog_instance_size(&self, owner: &TypeKey, context: &TypeKey) -> Option<i32> {
        self.unboxed_instance_size_in(owner, Some(context))
    }

    /// C# `MethodNames`（Catalog.cs:251–268）。
    pub fn catalog_method_names(&self, owner: &TypeKey, context: &TypeKey) -> Vec<String> {
        let Some(index) = self.catalog_type_index(owner, context) else {
            return Vec::new();
        };
        let Some(declaring) = self.facts().types().get(&index) else {
            return Vec::new();
        };
        let mut names: Vec<String> = Vec::new();
        let start = declaring.value.methods.start;
        let end = start + declaring.value.methods.count;
        for method in start..end {
            if let Some(definition) = self.facts().methods().get(&method)
                && !names.contains(&definition.value.name)
            {
                names.push(definition.value.name.clone());
            }
        }
        names
    }

    /// 兼容入口：按目录规则取实例字段绑定（`CatalogTypeIndex` + 有效位移）。
    pub fn catalog_instance_fields(
        &self,
        owner: &TypeKey,
        context: &TypeKey,
    ) -> Vec<InstanceFieldBinding> {
        self.analyst_instance_fields(owner, context)
            .into_iter()
            .map(|field| InstanceFieldBinding {
                key: field.key,
                ty: field.ty,
            })
            .collect()
    }

    /// 兼容入口：静态字段绑定。
    pub fn catalog_static_fields(
        &self,
        owner: &TypeKey,
        context: &TypeKey,
    ) -> Vec<InstanceFieldBinding> {
        self.analyst_static_fields(owner, context)
            .into_iter()
            .map(|field| InstanceFieldBinding {
                key: field.key,
                ty: field.ty,
            })
            .collect()
    }
}

impl IAnalystCatalog for FactDbSemanticAdapters {
    fn find_types(&self, name: &str, context: &TypeKey) -> Vec<TypeKey> {
        FactDbSemanticAdapters::find_types(self, name, context)
    }

    fn instance_fields(&self, owner: &TypeKey, context: &TypeKey) -> Vec<AnalystField> {
        self.analyst_instance_fields(owner, context)
    }

    fn static_fields(&self, owner: &TypeKey, context: &TypeKey) -> Vec<AnalystField> {
        self.analyst_static_fields(owner, context)
    }

    fn base_type(&self, owner: &TypeKey, context: &TypeKey) -> Option<TypeKey> {
        self.catalog_base_type(owner, context)
    }

    fn is_value_type(&self, owner: &TypeKey, context: &TypeKey) -> Option<bool> {
        self.is_value_type_in(owner, Some(context))
    }

    fn instance_size(&self, owner: &TypeKey, context: &TypeKey) -> Option<i32> {
        self.catalog_instance_size(owner, context)
    }

    fn methods(&self, owner: &TypeKey, name: &str, _context: &TypeKey) -> Vec<DispatchMethodInfo> {
        let Some(definition) = self.match_unique_type(owner) else {
            return Vec::new();
        };
        let mut result = Vec::new();
        let mut index = definition.value.methods.start;
        let end = definition.value.methods.start + definition.value.methods.count;
        while index < end {
            if let Some(candidate) = self.method_definition(index)
                && candidate.value.name == name
            {
                let value = &candidate.value;
                let mut key = MethodKey::new(owner.clone(), value.name.clone());
                if let Some(token) = value.token {
                    key = key.with_token(token);
                }
                key = key.with_generic_arity(value.generic_arity);
                let parameter_types: Arc<[TypeConstraint]> = Arc::from(
                    value
                        .parameter_type_indices
                        .iter()
                        .map(|ti| self.type_from_index(*ti, EvidenceSet::empty()))
                        .collect::<Vec<_>>(),
                );
                let return_type = value
                    .return_type_index
                    .map(|ti| self.type_from_index(ti, EvidenceSet::empty()));
                let returns_void = matches!(&return_type, Some(TypeConstraint::ManagedValue { ty, .. }) if ty.name.as_ref() == "Void")
                    || parameter_types.is_empty() && return_type.is_none();
                result.push(DispatchMethodInfo {
                    method: key,
                    name: Arc::from(value.name.as_str()),
                    parameter_count: parameter_types.len() as i32,
                    returns_void,
                    parameter_types,
                    is_static: value.is_static,
                    return_type,
                });
            }
            index += 1;
        }
        result
    }

    fn method_names(&self, owner: &TypeKey, context: &TypeKey) -> Vec<Arc<str>> {
        self.catalog_method_names(owner, context)
            .into_iter()
            .map(Arc::from)
            .collect()
    }
}

fn catalog_stem(name: &str) -> String {
    match name.rfind('`') {
        Some(index) if index > 0 => name[..index].to_string(),
        _ => name.to_string(),
    }
}
