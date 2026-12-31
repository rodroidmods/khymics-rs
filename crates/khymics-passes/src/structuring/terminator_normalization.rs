//! Port of `Khymics.Decompiler/Structuring/TerminatorNormalization.cs` (93 lines):
//! 结构化之前把块尾规范好，让一处解不开的跳转只影响它自己。
//!
//! NOTE(port): C# `Apply(SemanticMethod, ISwitchStructureProvider?)` 返回原对象
//! 或新对象（引用相等判改动）；此处 `apply` 按本仓既有口径取拥有权
//! `SemanticMethod`，未改动时原样返回，`normalize` 以 `None` 表示「返回原块」
//! 等价 `ReferenceEquals`。`CopyMetadataFrom(method)` 默认不拷诊断（C#
//! `copyDiagnostics = false`），随后手动拷诊断，与 C# 逐字同序。

use std::sync::Arc;

use khymics_core::ir::{SemanticBlock, SemanticMethod, SemanticStatementKind};
use khymics_core::model::{DecompilerDiagnostic, DiagnosticSeverity};

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::ISwitchStructureProvider;

/// C# `TerminatorNormalization`（internal static）。
pub struct TerminatorNormalization;

impl TerminatorNormalization {
    /// C# `Apply`。
    pub fn apply(
        method: SemanticMethod,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> SemanticMethod {
        let mut changed = false;
        let mut unresolved: Vec<i32> = Vec::new();
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in method.blocks.iter() {
            let normalized = Self::normalize(&method, block, switches);
            changed |= normalized.is_some();
            let effective = normalized.as_ref().unwrap_or(block);
            if matches!(
                effective.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::Throw { .. })
            ) && block.statements.iter().any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
            }) {
                unresolved.push(block.id);
            }
            blocks.push(normalized.unwrap_or_else(|| block.clone()));
        }

        if !changed {
            return method;
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(&method, false);
        for block in blocks {
            result.add_block(block);
        }

        result.diagnostics.extend_from(&method.diagnostics);

        for id in unresolved {
            result.diagnostics.add(DecompilerDiagnostic::new(
                "STR_CFG_INDIRECT_UNRESOLVED",
                DiagnosticSeverity::Warning,
                format!(
                    "B{id} 的间接分支没有已验证 jump table，那里写成显式失败，它的去向不在输出里。"
                ),
            ));
        }

        result
    }

    /// C# `Normalize`：返回新块；`None` 表示原块原样（终结符已在末尾且无需替换，
    /// 或根本没有终结符）。
    fn normalize(
        method: &SemanticMethod,
        block: &SemanticBlock,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> Option<SemanticBlock> {
        let statements = &block.statements;
        let terminator = statements
            .iter()
            .position(|statement| StructuredStatementFactory::is_terminator(statement));

        let Some(terminator) = terminator else {
            return None;
        };

        // truncated：终结符已是最后一条时即原块；否则截到终结符为止。
        let truncated: SemanticBlock = if terminator == statements.len() - 1 {
            block.clone()
        } else {
            SemanticBlock {
                id: block.id,
                statements: Arc::from(&statements[..terminator + 1]),
                exception_successors: block.exception_successors.clone(),
            }
        };
        let truncated_changed = terminator != statements.len() - 1;

        let indirect_target = match &statements[terminator].kind {
            SemanticStatementKind::IndirectBranch { target } => Some(target),
            _ => None,
        };
        if indirect_target.is_none()
            || switches.is_some_and(|provider| provider.get_switch(method, &truncated).is_some())
        {
            return if truncated_changed {
                Some(truncated)
            } else {
                None
            };
        }

        let target = indirect_target.expect("checked above");
        let evidence = statements[terminator].evidence.union(&target.evidence);
        let StructuredStatement::Semantic { statement, .. } = StructuredStatementFactory::failure(
            &format!("B{} 的间接分支目标未解析", block.id),
            &evidence,
        ) else {
            // `Failure` 恒产 Semantic 包装（见 StructuredStatementFactory::failure）。
            return if truncated_changed {
                Some(truncated)
            } else {
                None
            };
        };
        let mut next: Vec<khymics_core::ir::SemanticStatement> = statements[..terminator].to_vec();
        next.push(statement);
        Some(SemanticBlock {
            id: block.id,
            statements: Arc::from(next),
            exception_successors: block.exception_successors.clone(),
        })
    }
}
