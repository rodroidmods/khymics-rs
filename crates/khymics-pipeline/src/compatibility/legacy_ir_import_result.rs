//! Port of `Khymics.Decompiler/Compatibility/LegacyIrImportResult.cs` (8 lines).
//!
//! C# `public sealed record LegacyIrImportResult(SemanticMethod Semantic,
//! StructuredMethod Structured)` — 旧 Python IR 导入的结果对：语义 CFG 方法与
//! 结构化方法。`SemanticMethod` 在 `khymics-core`，`StructuredMethod` 在
//! `khymics-passes` 的 structuring 层（与 C# `Khymics.Decompiler.Structuring`
//! 对应）；本文件只组装这对记录，不复制其字段。

use khymics_core::ir::SemanticMethod;
use khymics_passes::structuring::structured_ast::StructuredMethod;

/// C# `public sealed record LegacyIrImportResult(SemanticMethod Semantic, StructuredMethod Structured)`。
#[derive(Clone, Debug)]
pub struct LegacyIrImportResult {
    pub semantic: SemanticMethod,
    pub structured: StructuredMethod,
}

impl LegacyIrImportResult {
    /// C# 位置记录构造顺序：`(Semantic, Structured)`。
    pub fn new(semantic: SemanticMethod, structured: StructuredMethod) -> Self {
        Self {
            semantic,
            structured,
        }
    }
}
