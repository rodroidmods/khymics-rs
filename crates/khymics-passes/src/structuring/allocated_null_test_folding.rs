//! Port of `Khymics.Decompiler/Structuring/AllocatedNullTestFolding.cs` (45 lines):
//! 已经确定不为空的引用再判空：刚 <c>new</c> 出来的，或者这条路上已经调用过它、读过它的字段（是空那一步就抛了）。
//! <c>using (var c = new C()) …</c> 和 <c>foreach</c> 的 finally 模板带一句 <c>if (e != null)</c>，clang 看不穿分配函数和虚调用就留着，还把其中几条路穿线绕过去，
//! 结果 try 的正常出口一条进这句测试、一条直接进 <c>Dispose()</c>，各带一句自己的 return，和处理器里那份对不上，try/finally 收不回来（g4 AndroidTools.GetAdvertisingId、g3 IAPIntegrationCheck.IsGooglePlayTanglePopulated）。
//! 按前向分析（<see cref="NonNullFlow"/>，重新赋值、按引用交出都会丢事实；落地点只继承抛出之前的事实）确定了的测试换成直跳，只留必走的一臂。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpressionKind, SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use crate::semantics::lambda_cache_cell_folding::LambdaCacheCellFolding;
use crate::semantics::semantic_flow::NonNullFlow;
use crate::semantics::semantic_reachability::SemanticReachability;

/// C# `AllocatedNullTestFolding`（internal static）。
pub struct AllocatedNullTestFolding;

impl AllocatedNullTestFolding {
    /// C# `Apply(method)`。
    pub fn apply(method: &SemanticMethod) -> SemanticMethod {
        let candidates: Vec<&SemanticBlock> = method
            .blocks
            .iter()
            .filter(|block| {
                matches!(
                    block.statements.last().map(|statement| &statement.kind),
                    Some(SemanticStatementKind::ConditionalBranch { condition, .. })
                        if LambdaCacheCellFolding::try_null_test(condition)
                            .is_some_and(|(tested, _)| matches!(tested.kind, SemanticExpressionKind::Local { .. }))
                )
            })
            .collect();
        if candidates.is_empty() {
            return method.clone();
        }

        let flow = NonNullFlow::compute(method, &IndexSet::new(), true);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in candidates {
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            if let Some((tested, true_when_null)) = LambdaCacheCellFolding::try_null_test(condition)
                && flow.is_non_null_at_end(block, &tested)
            {
                let mut statements: Vec<SemanticStatement> =
                    block.statements.iter().cloned().collect();
                let branch = SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: if true_when_null {
                            *false_block
                        } else {
                            *true_block
                        },
                    },
                    evidence: last.evidence.clone(),
                };
                let last_index = statements.len() - 1;
                statements[last_index] = branch;
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }
}
