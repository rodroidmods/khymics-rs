//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.EmptyMethods.cs`
//! (additional `impl FactDbSemanticAdapters` block; `IEmptyMethodLookup` surface).
//!
//! 本文件实现 C# `IsEmptyInstanceMethod` 的逐行对应：候选类型三级回退
//! （`MatchUniqueType` → 泛型打印形定义 → 同名可读类型 → 嵌套扁平名），每个候选
//! 要么 `HasOnlyAnEmptyInstanceMethod`（唯一无参实例方法、每个入口首指令 `ret`），
//! 要么在本值类型上根本不存在（`LacksInstanceMethod`）。会话侧装上
//! `set_instantiation_addresses` 与指令读取器（专用槽位
//! `set_empty_method_instruction_reader`，或中央既有的 `read_code` 回调）。
//!
//! NOTE(port): C# 的诊断输出（`IL2CPP_TRACE_EMPTY` 环境变量 + `Console.Error`）
//! 在 Rust 侧以 `eprintln!` 同名保留，默认静默（与现有代码的 trace 约定一致）。

use std::sync::Arc;

use khymics_core::evidence::ProvenFact;
use khymics_core::model::TypeKey;
use khymics_frontend::metadata::fact_models::TypeDefinition;

use indexmap::IndexMap;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;

/// `ret x30` 的机器字：AArch64 里 `ret` 的唯一编码（另含太平洋认证的 `retaa`/`retab`）。
pub const RET_INSTRUCTION: u32 = 0xD65F_03C0;
const RETAA: u32 = 0xD65F_0BFF;
const RETAB: u32 = 0xD65F_0FFF;
const NOP: u32 = 0xD503_201F;

impl FactDbSemanticAdapters {
    /// 装上实例化地址表（C# `InstantiationAddresses` 属性的 setter）。
    pub fn set_instantiation_addresses(
        &self,
        table: Option<Arc<IndexMap<(String, u32), Arc<[u64]>>>>,
    ) {
        *self
            .instantiation_addresses_slot()
            .lock()
            .expect("instantiation_addresses poisoned") = table;
    }

    /// 读入口指令的回调（C# `InstructionReader`）：空方法专用槽位装了就用它，
    /// 否则退回中央的 `read_code` 回调（同一形状）。
    fn empty_method_read(&self, address: u64) -> Option<u32> {
        if let Some(reader) = self
            .empty_method_read_code_slot()
            .lock()
            .expect("empty_method_read_code poisoned")
            .clone()
        {
            return reader(address);
        }
        self.read_code_word(address)
    }

    fn trace_empty_enabled() -> bool {
        crate::cached_env!("IL2CPP_TRACE_EMPTY") == Some("1")
    }

    fn trace_empty(message: &str) {
        if Self::trace_empty_enabled() {
            eprintln!("[empty-method]   {message}");
        }
    }

    /// `IsEmptyInstanceMethod`：类型上名为 `name` 的无参实例方法恰好一个，
    /// 且每个已编译实例的入口首指令都是 `ret`（或类型上根本没有这个方法）。
    pub fn is_empty_instance_method(&self, owner: &TypeKey, name: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        // 没有指令读取器判不了空方法：C# 在 `InstructionReader is not { } read` 时直接 false。
        if !self.has_instruction_reader() {
            return false;
        }

        // 精确匹配 → 泛型打印形定义 → 同名可读类型 → 嵌套类型的去元数名。
        let candidates: Vec<ProvenFact<TypeDefinition>> =
            if let Some(unique) = self.match_unique_type(owner) {
                vec![unique]
            } else if PrintedGenericTypeKeys::looks_generic(owner)
                && let Some(definition) = self.try_parse_printed_generic_definition(owner)
            {
                vec![definition]
            } else {
                let readable = self.readable_types_named_like(owner);
                if readable.is_empty() {
                    self.nested_types_by_flattened_name(owner).to_vec()
                } else {
                    readable
                }
            };

        let empty = !candidates.is_empty()
            && candidates.iter().all(|candidate| {
                self.has_only_an_empty_instance_method(&candidate.value, name)
                    || self.lacks_instance_method_def(&candidate.value, name)
            });
        if Self::trace_empty_enabled() {
            eprintln!(
                "[empty-method] {} .{}: 候选 {} 个 → {}",
                owner.full_name(),
                name,
                candidates.len(),
                if empty {
                    "空方法"
                } else {
                    "未证明为空"
                }
            );
        }
        empty
    }

    /// 值类型上根本没有这个方法（`LacksInstanceMethod`，C# 61–78 行）。
    #[allow(dead_code)]
    pub(crate) fn lacks_instance_method_def(
        &self,
        definition: &TypeDefinition,
        name: &str,
    ) -> bool {
        if !self.is_value_type_definition(definition) {
            return false;
        }
        let mut index = definition.methods.start;
        let end = definition.methods.start + definition.methods.count;
        while index < end {
            if let Some(method) = self.method_definition(index)
                && (method.value.name == name || method.value.name.ends_with(&format!(".{name}")))
            {
                return false;
            }
            index += 1;
        }
        true
    }

    /// 旧骨架签名保留：按 `TypeKey` 查（委托到定义版）。
    pub fn lacks_instance_method(&self, owner: &TypeKey, name: &str) -> bool {
        match self.match_unique_type(owner) {
            Some(definition) => self.lacks_instance_method_def(&definition.value, name),
            None => true,
        }
    }

    /// 只读元数据用的同名类型（`ReadableTypesNamedLike`）：与 `TypesMatching` 同一套
    /// 名字规则，但不要求「可重写」。
    fn readable_types_named_like(&self, owner: &TypeKey) -> Vec<ProvenFact<TypeDefinition>> {
        let mut key = owner.clone();
        key.assembly = Arc::from("");
        if let Some(cached) = self
            .readable_types_cache()
            .lock()
            .expect("readable_types_cache poisoned")
            .get(&key)
            .cloned()
        {
            return cached.to_vec();
        }
        let computed: Vec<ProvenFact<TypeDefinition>> = self
            .facts()
            .types()
            .values()
            .filter(|fact| self.matches_owner(&fact.value, &key))
            .cloned()
            .collect();
        self.readable_types_cache()
            .lock()
            .expect("readable_types_cache poisoned")
            .insert(key, Arc::from(computed.clone()));
        computed
    }

    /// 嵌套类型的扁平名索引（`NestedTypesByFlattenedName` + `BuildNestedByFlattenedName`）。
    fn nested_types_by_flattened_name(&self, owner: &TypeKey) -> Arc<[ProvenFact<TypeDefinition>]> {
        let map = self.nested_by_flattened_name_cached();
        map.get(&(
            owner.namespace.to_string(),
            strip_arity_every_segment(&owner.name),
        ))
        .cloned()
        .unwrap_or_else(|| Arc::from(Vec::new()))
    }

    fn nested_by_flattened_name_cached(
        &self,
    ) -> Arc<IndexMap<(String, String), Arc<[ProvenFact<TypeDefinition>]>>> {
        if let Some(cached) = self
            .nested_by_flattened_name()
            .lock()
            .expect("nested_by_flattened_name poisoned")
            .clone()
        {
            return cached;
        }
        let built = build_nested_by_flattened_name(self);
        *self
            .nested_by_flattened_name()
            .lock()
            .expect("nested_by_flattened_name poisoned") = Some(built.clone());
        built
    }

    /// `HasOnlyAnEmptyInstanceMethod`（162–201 行）。
    fn has_only_an_empty_instance_method(&self, definition: &TypeDefinition, name: &str) -> bool {
        let mut addresses: Option<Vec<u64>> = None;
        let mut index = definition.methods.start;
        let end = definition.methods.start + definition.methods.count;
        while index < end {
            if let Some(method) = self.method_definition(index)
                && method.value.name == name
                && method.value.is_static != Some(true)
            {
                if method.value.parameters.count != 0 || addresses.is_some() {
                    Self::trace_empty(&format!("{}.{}: 重载不唯一或带参数", definition.name, name));
                    return false;
                }
                addresses = Some(match method.value.native_address {
                    Some(address) if address > 0 => vec![address],
                    _ => self
                        .instantiated_entries(definition, &method.value)
                        .to_vec(),
                });
            }
            index += 1;
        }

        let Some(addresses) = addresses.filter(|entries| !entries.is_empty()) else {
            Self::trace_empty(&format!("{}.{}: 没有可读的入口", definition.name, name));
            return false;
        };

        let empty = addresses
            .iter()
            .all(|entry| is_empty_ret_body(&|addr| self.empty_method_read(addr), *entry));
        Self::trace_empty(&format!(
            "{}.{}: {} 个入口 → {}",
            definition.name,
            name,
            addresses.len(),
            if empty { "全是 ret" } else { "不全是 ret" }
        ));
        empty
    }

    /// `InstantiatedEntries`：泛型类型上没有定义地址时看已编译实例化的地址表。
    fn instantiated_entries(
        &self,
        definition: &TypeDefinition,
        method: &khymics_frontend::metadata::fact_models::MethodDefinition,
    ) -> Arc<[u64]> {
        let Some(token) = method.token else {
            return Arc::from(Vec::new());
        };
        let Some(table) = self.instantiation_addresses_value() else {
            return Arc::from(Vec::new());
        };
        table
            .get(&(trim_dll(&definition.assembly_name), token))
            .cloned()
            .unwrap_or_else(|| Arc::from(Vec::new()))
    }
}

/// 方法体是不是只有 `ret`（`IsEmptyRetBody`）：首字（至多跳过 3 个 nop/bti）即 ret。
pub fn is_empty_ret_body(read: &dyn Fn(u64) -> Option<u32>, entry: u64) -> bool {
    let mut cursor = entry;
    for _ in 0..3 {
        let Some(word) = read(cursor) else {
            return false;
        };
        if word == RET_INSTRUCTION || word == RETAA || word == RETAB {
            return true;
        }
        if word == NOP || (word & 0xFFFF_FF3F) == 0xD503_241F {
            cursor = cursor.wrapping_add(4);
            continue;
        }
        return false;
    }
    false
}

/// 去掉每一段的泛型元数后缀（`StripArity`）：`Foo\`2.Bar\`1` -> `Foo.Bar`。
pub fn strip_arity_every_segment(name: &str) -> String {
    name.split('.')
        .map(|segment| match segment.find('`') {
            Some(tick) => &segment[..tick],
            None => segment,
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// 去掉每一段的泛型元数后缀（`StripArity` 的单段版，签名与旧骨架一致）。
pub fn strip_arity(name: &str) -> String {
    match name.rfind('`') {
        Some(index) => name[..index].to_string(),
        None => name.to_string(),
    }
}

/// 去掉 `.dll` 后缀（不区分大小写；`TrimDll`）。
pub fn trim_dll(name: &str) -> String {
    if name.len() >= 4 && name[name.len() - 4..].eq_ignore_ascii_case(".dll") {
        name[..name.len() - 4].to_string()
    } else {
        name.to_string()
    }
}

fn build_nested_by_flattened_name(
    adapters: &FactDbSemanticAdapters,
) -> Arc<IndexMap<(String, String), Arc<[ProvenFact<TypeDefinition>]>>> {
    let mut groups: IndexMap<(String, String), Vec<ProvenFact<TypeDefinition>>> = IndexMap::new();
    for fact in adapters.facts().types().values() {
        if fact.value.declaring_type_index.is_none() {
            continue;
        }
        let mut names: Vec<String> = vec![strip_arity_every_segment(&fact.value.name)];
        let mut outermost = fact.value.clone();
        let mut guard = 0;
        while let Some(outer) = outermost.declaring_type_index {
            guard += 1;
            if guard >= 16 {
                break;
            }
            let Some(outer_fact) = adapters.type_definition(outer) else {
                break;
            };
            names.insert(0, strip_arity_every_segment(&outer_fact.value.name));
            outermost = outer_fact.value;
        }
        let key = (outermost.namespace.clone(), names.join("."));
        groups.entry(key).or_default().push(fact.clone());
    }
    Arc::new(
        groups
            .into_iter()
            .map(|(key, value)| (key, Arc::from(value)))
            .collect(),
    )
}

// NOTE(port): `MatchesOwner` / `NamesMatch` 已落中央文件
// （`fact_db_semantic_adapters.rs` 的 `matches_owner`/`names_match`），本文件的
// `readable_types_named_like` 直接调用。
