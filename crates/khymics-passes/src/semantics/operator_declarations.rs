//! Port of `IOperatorDeclarationLookup` / `IMethodDeclarationLookup` from
//! `Khymics.Decompiler/Semantics/OperatorDeclarations.cs`.
//!
//! NOTE(port): `vector3_magnitude_folding.rs` carries a local mirror of
//! `IMethodDeclarationLookup` (landed before this canonical trait); unify
//! when that file is next touched.

use khymics_core::ir::TypeConstraint;
use khymics_core::model::TypeKey;

/// metadata 里某个类型自己声明了哪些运算符方法（静态、返回宿主类型）。
pub trait IOperatorDeclarationLookup {
    /// `owner` 上声明了名为 `name` 的静态方法，返回宿主类型本身，形参依次是
    /// `operands`：`None` 表示宿主类型，否则是那个宽度的浮点。
    fn declares_operator(
        &self,
        owner: &TypeKey,
        name: &str,
        operands: &[Option<TypeConstraint>],
    ) -> bool;
}

/// metadata 里某个类型自己声明了某个方法（按名字、静态与否、各形参类型）。
/// 按机器码写回的 API（取整、Euler、Distance……）有几种等价写法，
/// 要写本游戏 metadata 里有的那一种。
pub trait IMethodDeclarationLookup {
    /// `owner` 上声明了名为 `name` 的方法，静态与否是 `is_static`，形参依次是
    /// `parameters`：浮点、整数按宽度比，值类型按命名空间和名字比，
    /// `None` 表示宿主类型本身。
    fn declares_method(
        &self,
        owner: &TypeKey,
        name: &str,
        is_static: bool,
        parameters: &[Option<TypeConstraint>],
    ) -> bool;
}
