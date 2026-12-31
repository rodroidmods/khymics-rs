//! Port of `Khymics.Decompiler/Semantics/PerMethodCache.cs`.
//!
//! 按方法（`SsaMethod`，引用身份）缓存：`ConditionalWeakTable` 换指针键表。
//! NOTE(port): 弱引用语义（键死值回收）没有对应物；`Remove` 仍在，
//! 键靠调用方在方法用完后显式移除（`FactDbSemanticAdapters` 的用法）。

use indexmap::IndexMap;
use khymics_core::ir::SsaMethod;

#[derive(Default)]
pub struct PerMethodCache<TValue> {
    entries: IndexMap<usize, TValue>,
}

fn key(method: &SsaMethod) -> usize {
    method as *const SsaMethod as usize
}

impl<TValue> PerMethodCache<TValue> {
    pub fn new() -> Self {
        Self {
            entries: IndexMap::new(),
        }
    }

    pub fn try_get(&self, method: &SsaMethod) -> Option<&TValue> {
        self.entries.get(&key(method))
    }

    pub fn insert(&mut self, method: &SsaMethod, value: TValue) {
        self.entries.insert(key(method), value);
    }

    pub fn remove(&mut self, method: &SsaMethod) -> bool {
        self.entries.shift_remove(&key(method)).is_some()
    }
}
