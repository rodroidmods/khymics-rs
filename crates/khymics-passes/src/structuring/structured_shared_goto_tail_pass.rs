//! Port of `Khymics.Decompiler/Structuring/StructuredSharedGotoTailPass.cs` (17 lines):
//! latch-for 之后把 `work; continue` 这类共享尾巴抄进每个 `goto`。
//! 不用完整 `GotoCleanupPass`：skip-goto 反转会拆掉刚收好的循环。

use super::goto_cleanup_pass::GotoCleanupPass;
use super::goto_cleanup_pass_duplication_budget::StructuredDuplicationBudget;
use super::structured_ast::StructuredStatement;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredSharedGotoTailPass : IControlFlowRewrite`。
pub struct StructuredSharedGotoTailPass;

impl Default for StructuredSharedGotoTailPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredSharedGotoTailPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredSharedGotoTailPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let budget = StructuredDuplicationBudget::for_context(context, &body);
        Box::new(GotoCleanupPass::rewrite_shared_tails_with_budget(
            &body,
            Some(&budget),
        ))
    }
}

impl IControlFlowRewrite for StructuredSharedGotoTailPass {}
