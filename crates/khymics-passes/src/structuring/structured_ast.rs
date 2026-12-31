//! Port of `Khymics.Decompiler/Structuring/StructuredAst.cs` (204 lines):
//! 结构化语句 AST（区域归约的产物形状）与结构化方法记录。
//!
//! `StructuredStatement` 类型族与 `StructuringFallback` 已移入 khymics-core
//! （`SemanticExpression.Lambda.StructuredBody` 需要它，core 不能反向依赖
//! passes）；本模块再导出它们以保持既有引用路径不变，并保留仍依赖 passes
//! 边覆盖报告的 `StructuredMethod` 记录。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticLocalTable, SemanticMethod, TypeConstraint};
use khymics_core::model::{DecompilerDiagnostic, MethodKey};

use super::control_flow_coverage_verifier::ControlFlowCoverageReport;

pub use khymics_core::ir::{CatchClause, StructuredStatement, StructuringFallback};

/// C# `StructuredMethod` 记录：结构化产物的方法壳。
#[derive(Clone, Debug)]
pub struct StructuredMethod {
    pub method: MethodKey,
    pub is_static: bool,
    pub return_type: TypeConstraint,
    /// 方法形参（C# `ImmutableArray<SemanticExpression.Parameter>`；
    /// Rust 侧形参即 `SemanticMethod.parameters` 的元素形状）。
    pub parameters: Arc<[SemanticExpression]>,
    /// 方法体（C# `StructuredStatement.Block`）。
    pub body: Box<StructuredStatement>,
    pub fallback: StructuringFallback,
    pub diagnostics: Arc<[DecompilerDiagnostic]>,
    /// init 面：边覆盖报告（Emit 不读，只供结构化阶段与审计验证语义闭合）。
    pub edge_coverage: Option<ControlFlowCoverageReport>,
    /// init 面：语义阶段汇总的权威局部符号表（供发射端补未定型局部声明类型）。
    pub locals: Option<SemanticLocalTable>,
}

impl StructuredMethod {
    /// 由语义方法与结构化体组装（C# 记录构造的常用路径）。
    pub fn new(
        method: &SemanticMethod,
        body: Box<StructuredStatement>,
        fallback: StructuringFallback,
        diagnostics: Arc<[DecompilerDiagnostic]>,
    ) -> Self {
        Self {
            method: method.method.clone(),
            is_static: method.is_static,
            return_type: method.return_type.clone(),
            parameters: method.parameters.clone(),
            body,
            fallback,
            diagnostics,
            edge_coverage: None,
            locals: Some(method.locals.clone()),
        }
    }
}
