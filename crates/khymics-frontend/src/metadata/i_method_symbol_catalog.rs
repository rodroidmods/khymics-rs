//! Port of `Khymics.Decompiler/Metadata/IMethodSymbolCatalog.cs`.
//!
//! 与来源无关的规范方法符号目录契约（统一独立 `global-metadata.dat` 模式与兼容 `script.json` 模式），
//! 消除核心管线对 `Benchmarking/Script*` 的耦合与 `GenericArity` 分叉。

use indexmap::IndexMap;
use khymics_core::model::MethodKey;

use super::fact_db::FactDb;

/// `MethodSymbolEntry`（C# `readonly record struct`，位置参数构造 + 缺省尾参数）。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MethodSymbolEntry {
    pub address: u64,
    pub method: MethodKey,
    pub image_name: String,
    pub generic_arity: i32,
    pub method_definition_index: Option<i32>,
    pub class_arguments: Vec<i32>,
    pub method_arguments: Vec<i32>,
}

impl MethodSymbolEntry {
    /// C# 位置参数的前四个必填项；其余尾参数取 C# 缺省值（`null` / 空数组）。
    pub fn new(
        address: u64,
        method: MethodKey,
        image_name: impl Into<String>,
        generic_arity: i32,
    ) -> Self {
        Self {
            address,
            method,
            image_name: image_name.into(),
            generic_arity,
            method_definition_index: None,
            class_arguments: Vec::new(),
            method_arguments: Vec::new(),
        }
    }

    /// C# 可选参数 `MethodDefinitionIndex`。
    pub fn with_method_definition_index(mut self, method_definition_index: Option<i32>) -> Self {
        self.method_definition_index = method_definition_index;
        self
    }

    /// C# 可选参数 `ClassArguments`。
    pub fn with_class_arguments(mut self, class_arguments: Vec<i32>) -> Self {
        self.class_arguments = class_arguments;
        self
    }

    /// C# 可选参数 `MethodArguments`。
    pub fn with_method_arguments(mut self, method_arguments: Vec<i32>) -> Self {
        self.method_arguments = method_arguments;
        self
    }
}

/// 与来源无关的规范方法符号目录契约（C# `IMethodSymbolCatalog`）。
pub trait IMethodSymbolCatalog {
    fn find_by_address(&self, address: u64) -> &[MethodSymbolEntry];

    fn find_by_image_and_token(&self, image_name: &str, token: u32) -> Option<&MethodSymbolEntry>;

    /// 从权威元数据查询方法的真实泛型元数（独立模式与 script.json 模式完全一致）。
    fn resolve_generic_arity(&self, method: &MethodKey) -> i32;
}

/// 基于 `FactDb` 与原生地址映射实现的权威方法符号目录
///（C# `FactDbMethodSymbolCatalog`）。
pub struct FactDbMethodSymbolCatalog {
    facts: FactDb,
    by_address: IndexMap<u64, Vec<MethodSymbolEntry>>,
    by_image_token: IndexMap<(String, u32), MethodSymbolEntry>,
}

impl FactDbMethodSymbolCatalog {
    /// C# 构造的 `entries = null` 情形。
    pub fn new(facts: FactDb) -> Self {
        Self::with_entries(facts, std::iter::empty())
    }

    /// C# `FactDbMethodSymbolCatalog(FactDb facts, IEnumerable<MethodSymbolEntry>? entries = null)`。
    pub fn with_entries(
        facts: FactDb,
        entries: impl IntoIterator<Item = MethodSymbolEntry>,
    ) -> Self {
        let mut by_address: IndexMap<u64, Vec<MethodSymbolEntry>> = IndexMap::new();
        let mut by_image_token: IndexMap<(String, u32), MethodSymbolEntry> = IndexMap::new();
        for entry in entries {
            let image_token_key = entry
                .method
                .token
                .map(|token| (normalize_image(&entry.image_name), token));
            if entry.address != 0 {
                by_address
                    .entry(entry.address)
                    .or_default()
                    .push(entry.clone());
            }
            if let Some(key) = image_token_key {
                // C# `TryAdd`：先到先得。
                by_image_token.entry(key).or_insert(entry);
            }
        }
        Self {
            facts,
            by_address,
            by_image_token,
        }
    }

    pub fn facts(&self) -> &FactDb {
        &self.facts
    }
}

impl IMethodSymbolCatalog for FactDbMethodSymbolCatalog {
    fn find_by_address(&self, address: u64) -> &[MethodSymbolEntry] {
        match self.by_address.get(&address) {
            Some(list) => list.as_slice(),
            None => &[],
        }
    }

    fn find_by_image_and_token(&self, image_name: &str, token: u32) -> Option<&MethodSymbolEntry> {
        self.by_image_token
            .get(&(normalize_image(image_name), token))
    }

    fn resolve_generic_arity(&self, method: &MethodKey) -> i32 {
        if method.generic_arity > 0 {
            return method.generic_arity;
        }

        for definition in self.facts.find_methods(method.token, &method.name) {
            if definition.value.generic_arity > 0 {
                return definition.value.generic_arity;
            }
        }

        0
    }
}

/// C# `NormalizeImage`：去掉大小写不敏感的 `.dll` 后缀。
fn normalize_image(image: &str) -> String {
    if image.len() >= 4 {
        if let Some(tail) = image.get(image.len() - 4..) {
            if tail.eq_ignore_ascii_case(".dll") {
                return image[..image.len() - 4].to_string();
            }
        }
    }
    image.to_string()
}
