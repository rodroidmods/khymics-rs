//! Port of `Khymics.Decompiler/Pipeline/PltImportedSymbolResolver.cs` (17 lines).
//!
//! 用 `.plt` 桩地址到导入符号名的映射回答调用名查询。
//! 表由 `Binary.ElfPltSymbols` 从 `.rela.plt` 建好，这里只做查表。

use std::collections::BTreeMap;
use std::sync::Arc;

use khymics_passes::semantics::semantic_resolvers::IImportedSymbolResolver;

/// C# `PltImportedSymbolResolver(IReadOnlyDictionary<ulong, string>)`。
pub struct PltImportedSymbolResolver {
    symbols: BTreeMap<u64, String>,
}

impl PltImportedSymbolResolver {
    /// 由桩地址 → 导入名映射构造（`ElfPltSymbols::from_image` 的 `IndexMap`
    /// 结果可直接传入，其迭代项即 `(u64, String)`）。
    pub fn new(symbols: impl IntoIterator<Item = (u64, String)>) -> Self {
        Self {
            symbols: symbols.into_iter().collect(),
        }
    }

    /// 由 `BTreeMap` 构造（与 `new` 等价的具名入口，接线点已收成 `BTreeMap` 时用）。
    pub fn from_map(symbols: BTreeMap<u64, String>) -> Self {
        Self { symbols }
    }

    pub fn symbols(&self) -> &BTreeMap<u64, String> {
        &self.symbols
    }
}

impl IImportedSymbolResolver for PltImportedSymbolResolver {
    /// C# `TryGetName(address, out name)`。
    fn try_get_name(&self, address: u64) -> Option<Arc<str>> {
        self.symbols
            .get(&address)
            .map(|name| Arc::<str>::from(name.as_str()))
    }
}
