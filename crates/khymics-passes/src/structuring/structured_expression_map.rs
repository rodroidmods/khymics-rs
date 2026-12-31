//! Port of `Khymics.Decompiler/Structuring/StructuredExpressionMap.cs`
//! (202 lines): 对结构化树里出现的每个语义表达式做自底向上改写，
//! 树的形状不变。用于结构化收尾时给嵌套 lambda 的块图补上结构化体。
//!
//! 实现已移入 khymics-core（核心 IR 的 `SemanticExpressionMap` /
//! `SemanticExpressionRewrite` 需要穿过 `Lambda.StructuredBody` 改写，
//! 且 core 不能反向依赖 passes）；本模块再导出以保持既有引用路径不变。

pub use khymics_core::ir::StructuredExpressionMap;
