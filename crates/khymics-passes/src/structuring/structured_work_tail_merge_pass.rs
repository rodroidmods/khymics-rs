//! Port of `Khymics.Decompiler/Structuring/StructuredWorkTailMergePass.cs` (25 lines):
//! 守卫子句定形之后的尾巴合并：`if (c) { U; T; return; } F; T;` → `if (c) { U } else { F } T;`
//! （U 为空时即 `if (!c) { F } T;`），T 至少有一句正文（不全是 return / throw / break / continue）。
//!
//! 尾巴复制把共享的收尾抄进了各条返回路径，归约器摆两臂时极性随 clang 的布局，常把一份收尾放进 if 臂、
//! 另一份放进后面那个 if 的臂里（`if (!p) { T; return; } if (a) { D; T; return; } E; return;`）。
//! 前面的 `TailMergePass` 只比同一层里 if 后面的那段，认不出；`StructuredReduceNestingPass`
//! 把离开的轻臂定成守卫之后，主路径上的那份收尾到了块末，这时才对得上（Singleton.Awake 回到
//! `if (_persistent) { … } OnAwake();`）。
//! 只差出口的后缀不合——那正是守卫子句本身。块末落出就是 return（void 方法体）/ continue（循环体）时按那句出口比。
//! 换名与等价判据同 `TailMergePass`（不受控制流闸门检查，等价由构造保证）。
//!
//! NOTE(port): 实体在 `IfJoinResugarPass::merge_work_tails(body, returns_void)`
//! （`if_join_resugar_pass_holes.rs`，签名 `(body: &StructuredStatement, returns_void: bool)`，
//! 内部自建 Census（renames=true、work_tails_only=true）并按 void 补隐含 return 落出）。
//! 本趟按 C# 原式调用之；接线时若 holes 面签名变更，此为唯一假设面。

use super::if_join_resugar_pass::IfJoinResugarPass;
use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredWorkTailMergePass : IStructuredResugaringPass`。
pub struct StructuredWorkTailMergePass;

impl Default for StructuredWorkTailMergePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredWorkTailMergePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredWorkTailMergePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(IfJoinResugarPass::merge_work_tails(
            &body,
            StructuredStatementFactory::is_void(&context.semantic.return_type),
        ))
    }
}
