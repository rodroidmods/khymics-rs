//! Port of `Khymics.Decompiler/Structuring/StructuredExpressionWalk.cs`
//! (202 lines): 结构化树里每个语义表达式的先序遍历（语句、条件、选择子、
//! for 的初值 / 步进、foreach / using / catch 声明的局部）。
//!
//! 实现已移入 khymics-core（核心 IR 的 `SemanticExpressionWalk.Children`
//! 需要 `DirectRoots`，且 core 不能反向依赖 passes）；本模块再导出以保持
//! 既有引用路径不变。

pub use khymics_core::ir::StructuredExpressionWalk;
