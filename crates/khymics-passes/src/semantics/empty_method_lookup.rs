//! Port of `IEmptyMethodLookup` from
//! `Khymics.Decompiler/Semantics/EmptyMethodLookup.cs`.

use khymics_core::model::TypeKey;

/// 「这个方法的函数体只有一条 `ret`」的 ISA 事实。
///
/// 结构体枚举器（`List<T>.Enumerator`、`Dictionary.Enumerator` …）的 `Dispose()`
/// 常常是空方法：clang 把对它的 `bl` 整条丢掉（降层时 `empty-ret`），于是 C#
/// 编译器为 `foreach` 生成的 `finally { en.Dispose(); }` 在机器码里没有任何痕迹，
/// `foreach` 的还原就缺了一块证据。缺失的这一块可以由元数据 + 机器码补上：
/// 枚举器类型上的无参实例方法 `Dispose`，入口第一条指令就是 `ret`。
pub trait IEmptyMethodLookup {
    /// `owner` 上名为 `name` 的无参实例方法是否是空方法。
    /// 找不到、有重载、入口地址未知、读不到指令，都返回 false——只有被证明为空才放行。
    fn is_empty_instance_method(&self, owner: &TypeKey, name: &str) -> bool;
}
