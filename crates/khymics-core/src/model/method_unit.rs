//! Port of `Khymics.Decompiler/Model/MethodUnit.cs`（C# 记录逐字对应面）。
//!
//! NOTE(port): C# 的 `StructuredMethod` 定义在 Structuring 层
//! （Rust `khymics_passes::structuring::structured_ast::StructuredMethod`），
//! khymics-core 不能反向依赖 khymics-passes（循环依赖），故结构化产物槽以
//! 泛型参数 `TStructured` 承载，缺省 `()`：passes / pipeline 侧以
//! `MethodUnit<StructuredMethod>` 具现化即 C# 原记录面；core 内部或只走前三段
//! 的消费方使用缺省参数的 `MethodUnit`。除此分层缝外，本文件与 C# 记录逐字
//! 对应（构造参数 `method` / `entryAddress`、四段产物槽、诊断袋均同名同序）。

use super::diagnostics::DiagnosticBag;
use super::symbol_keys::MethodKey;
use crate::ir::{MachineMethod, SemanticMethod, SsaMethod};

/// 一个方法的全管线产物槽（C# `MethodUnit`）。
#[derive(Debug)]
pub struct MethodUnit<TStructured = ()> {
    pub method: MethodKey,
    pub entry_address: u64,
    pub machine: Option<MachineMethod>,
    pub ssa: Option<SsaMethod>,
    pub semantic: Option<SemanticMethod>,
    /// 结构化产物槽；C# 类型为 `StructuredMethod?`，Rust 侧泛型承载（见文件头 NOTE）。
    pub structured: Option<TStructured>,
    pub diagnostics: DiagnosticBag,
}

impl<TStructured> MethodUnit<TStructured> {
    /// C# 主构造函数 `(MethodKey method, ulong entryAddress)`；四段产物初始为空。
    pub fn new(method: MethodKey, entry_address: u64) -> Self {
        Self {
            method,
            entry_address,
            machine: None,
            ssa: None,
            semantic: None,
            structured: None,
            diagnostics: DiagnosticBag::new(),
        }
    }
}
