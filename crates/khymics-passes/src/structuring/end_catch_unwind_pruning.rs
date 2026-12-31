//! Port of `Khymics.Decompiler/Structuring/EndCatchUnwindPruning.cs` (102 lines):
//! 结构化之前去掉 `__cxa_end_catch` 的异常边。
//!
//! NOTE(port): `StructuredCxxPersonality.IsEndCatch`（Structuring 波次）尚未落地，
//! 按其它族文件口径内联名字判据（`__cxa_end_catch` / `call.__cxa_end_catch` /
//! 以 `.` 结尾同后缀）。落地点落地后 lead 接线换兄弟调用。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatementKind,
};
use khymics_core::model::{DecompilerDiagnostic, DiagnosticSeverity};

use crate::semantics::semantic_reachability::SemanticReachability;

/// C# `EndCatchUnwindPruning`（internal static）。
pub struct EndCatchUnwindPruning;

impl EndCatchUnwindPruning {
    /// C# `Apply`。
    pub fn apply(method: &SemanticMethod) -> SemanticMethod {
        if method.blocks.iter().any(|block| {
            block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            })
        }) {
            return method.clone();
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in method.blocks.iter() {
            if !block.exception_successors.is_empty() && Self::only_end_catch_throws(block) {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        block.statements.clone(),
                        Arc::from(Vec::<i32>::new()),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            return method.clone();
        }

        let pruned = SemanticReachability::keep_reachable(method, &rewritten);
        let kept: HashSet<i32> = pruned.blocks.iter().map(|block| block.id).collect();
        for block in method.blocks.iter() {
            if !kept.contains(&block.id) {
                pruned.diagnostics.add(DecompilerDiagnostic::new(
                    "STR_CFG_DEAD_END_CATCH",
                    DiagnosticSeverity::Info,
                    format!(
                        "基本块 B{} 只经 __cxa_end_catch 的异常边可达；il2cpp 的异常包装析构平凡，end_catch 不会抛，结构化前已剪掉。",
                        block.id
                    ),
                ));
            }
        }

        pruned
    }

    /// C# `OnlyEndCatchThrows`。
    fn only_end_catch_throws(block: &SemanticBlock) -> bool {
        if block.statements.is_empty() {
            return false;
        }

        // 基本块里所有语句在 C# / Itanium ABI 语义下均不可能抛出托管异常，且块里确有可剪的编译器残迹：
        // - __cxa_end_catch（il2cpp 的 Il2CppExceptionWrapper 析构平凡，不会抛）
        // - 对局部 / 常量 / 形参做 `as T` 类型检查（由 catch 分派的 il2cpp_codegen_class_is_assignable_from 折成，ECMA-335 isinst 永不抛出）
        // - 纯无条件跳转 Branch（原块里的元数据初始化 / 簿记已被前趟折空，块内无任何其他语句）
        // 留着这类不可达异常边会把 catch 头部（as T）或已折空的初始化块切碎成内层 try/catch，破坏外层 try/catch/finally 归约；
        // 但含普通局部赋值且无上述标记的受保护块（包括仅用于 CFG 归约验证的合成 try 块）不在此列。
        fn is_simple(expression: &SemanticExpression) -> bool {
            matches!(
                expression.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Parameter { .. }
            )
        }

        let mut has_prunable_marker = false;
        let mut has_non_branch = false;
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Expression { value } if is_end_catch(value) => {
                    has_prunable_marker = true;
                    has_non_branch = true;
                }
                SemanticStatementKind::Branch { .. } => {}
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && is_simple(value) =>
                {
                    has_non_branch = true;
                }
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(&value.kind, SemanticExpressionKind::Unary { operator, operand }
                            if operator.as_ref() == "as" && is_simple(operand)) =>
                {
                    has_prunable_marker = true;
                    has_non_branch = true;
                }
                _ => return false,
            }
        }

        has_prunable_marker || !has_non_branch
    }
}

/// NOTE(port): `StructuredCxxPersonality.IsEndCatch` 内联版（名字判据）。
fn is_end_catch(expression: &SemanticExpression) -> bool {
    let name: &str = match &expression.kind {
        SemanticExpressionKind::Call { display_name, .. } => display_name.as_ref(),
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref(),
        _ => return false,
    };
    let suffix = "__cxa_end_catch";
    name == suffix || name == format!("call.{suffix}") || name.ends_with(&format!(".{suffix}"))
}
