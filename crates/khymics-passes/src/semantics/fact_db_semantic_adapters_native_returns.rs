//! Port of `Khymics.Decompiler/Semantics/FactDbSemanticAdapters.NativeReturns.cs`
//! (additional `impl FactDbSemanticAdapters` block).

use std::sync::{Arc, Mutex};

use indexmap::IndexMap;

use khymics_core::ir::TypeConstraint;

use super::fact_db_semantic_adapters::FactDbSemanticAdapters;

thread_local! {
    /// C# `_nativeReturns` / `_nativeReturnFloatLanes`：`ReturningNative` 作用域登记。
    /// 单线程下是适配器实例字段；并行 worker 共用一个适配器，共享登记会让别的 worker 在
    /// 本 worker 的作用域里读到假定返回类型，按线程记。
    static NATIVE_RETURNS: std::cell::RefCell<IndexMap<u64, TypeConstraint>> =
        std::cell::RefCell::new(IndexMap::new());
    static NATIVE_RETURN_FLOAT_LANES: std::cell::RefCell<IndexMap<u64, i32>> =
        std::cell::RefCell::new(IndexMap::new());
}

/// 作用域守卫：离开作用域时恢复旧登记（或删除新登记）。对应 C# `NativeReturnScope`。
pub struct NativeReturnScope {
    leave: Option<Box<dyn FnOnce() + Send>>,
}

impl NativeReturnScope {
    pub fn empty() -> Self {
        Self { leave: None }
    }
}

impl Drop for NativeReturnScope {
    fn drop(&mut self) {
        if let Some(leave) = self.leave.take() {
            leave();
        }
    }
}

impl FactDbSemanticAdapters {
    /// 在返回的作用域里，入口 `address` 的返回类型按 `return_type` 算；为空时什么也不记。
    pub fn returning_native(
        &self,
        address: u64,
        return_type: Option<TypeConstraint>,
    ) -> NativeReturnScope {
        let Some(return_type) = return_type else {
            return NativeReturnScope::empty();
        };
        let previous = NATIVE_RETURNS.with(|cell| {
            let mut map = cell.borrow_mut();
            let previous = map.get(&address).cloned();
            map.insert(address, return_type);
            previous
        });
        NativeReturnScope {
            leave: Some(Box::new(move || {
                NATIVE_RETURNS.with(|cell| {
                    let mut map = cell.borrow_mut();
                    match previous {
                        Some(old) => {
                            map.insert(address, old);
                        }
                        None => {
                            map.shift_remove(&address);
                        }
                    }
                });
            })),
        }
    }

    /// 在返回的作用域里，入口 `address` 按 `lane_count` 条浮点返回值寄存器提升（2..=4）。
    pub fn returning_native_float_lanes(&self, address: u64, lane_count: i32) -> NativeReturnScope {
        if !(2..=4).contains(&lane_count) {
            return NativeReturnScope::empty();
        }
        let previous = NATIVE_RETURN_FLOAT_LANES.with(|cell| {
            let mut map = cell.borrow_mut();
            let previous = map.get(&address).copied();
            map.insert(address, lane_count);
            previous
        });
        NativeReturnScope {
            leave: Some(Box::new(move || {
                NATIVE_RETURN_FLOAT_LANES.with(|cell| {
                    let mut map = cell.borrow_mut();
                    match previous {
                        Some(old) => {
                            map.insert(address, old);
                        }
                        None => {
                            map.shift_remove(&address);
                        }
                    }
                });
            })),
        }
    }

    /// 某原生地址的声明返回类型覆盖（`NativeReturn`）。
    pub fn native_return(&self, address: Option<u64>) -> Option<TypeConstraint> {
        let address = address?;
        NATIVE_RETURNS.with(|cell| cell.borrow().get(&address).cloned())
    }

    pub fn native_return_float_lanes(&self, address: Option<u64>) -> Option<i32> {
        let address = address?;
        NATIVE_RETURN_FLOAT_LANES.with(|cell| cell.borrow().get(&address).copied())
    }
}

impl super::semantic_resolvers::FactDbAdaptersLookup for FactDbSemanticAdapters {
    fn native_return_float_lanes(&self, address: Option<u64>) -> Option<i32> {
        FactDbSemanticAdapters::native_return_float_lanes(self, address)
    }
}

#[allow(dead_code)]
fn _marker(_: &Arc<Mutex<IndexMap<u64, i32>>>) {}
