//! Port of `Khymics.Decompiler/Structuring/StructuredUnreachableTailPass.cs` (64 lines):
//! 一块里某句不能正常落到下一句（<see cref="StructuredContinuation.CanCompleteNormally"/>：return / throw / break / continue / goto，
//! 两臂都离开的 if，每一臂都离开且有 default 的 switch……）之后的语句执行不到，删掉，直到下一个标签（goto 可能从那里进来）。
//! 各臂折出了自己的 return、或汇合尾巴抄进各臂之后，原来那份尾巴还留在后面：actor-controller JSONNode.Deserialize 的 switch
//! 每个 case 都 return / throw，后面剩一句 <c>return x19</c>，局部的定义已经折进各臂的 <c>new JSONData(…)</c>，发射成「未定义局部值」。
//! 判据只用 C# 规范的「终点可达」（拿不准时 CanCompleteNormally 说能，这里就不删）；里面带标签的语句一律留着。

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{
    IControlFlowRewrite, IStructuredResugaringPass, StructuredResugaringContext,
};

/// C# `StructuredUnreachableTailPass : IControlFlowRewrite`。
pub struct StructuredUnreachableTailPass;

impl IStructuredResugaringPass for StructuredUnreachableTailPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::block(&body))
    }
}

impl IControlFlowRewrite for StructuredUnreachableTailPass {}

impl StructuredUnreachableTailPass {
    /// C# `Block`。
    fn block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut changed = false;
        let mut unreachable = false;
        for statement in statements.iter() {
            if unreachable {
                if !Self::has_label(statement) {
                    changed = true;
                    continue;
                }
            }

            let next =
                StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                    Self::block(child)
                });
            // NOTE(port): C# 以引用相等判改动；Rust 值语义下以结构相等判（同 sibling 口径）。
            changed |= next != *statement;
            unreachable = !StructuredContinuation::can_complete_normally(&next);
            output.push(next);
        }

        if changed {
            StructuredStatementFactory::block(output)
        } else {
            block.clone()
        }
    }

    /// <summary>这一句里（含嵌套的块）有没有标签。</summary>
    fn has_label(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Label { .. } => true,
            StructuredStatement::Block { statements, .. } => statements.iter().any(Self::has_label),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::has_label(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::has_label(otherwise))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => Self::has_label(body),
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return false;
                    };
                    Self::has_label(body)
                }) || Self::has_label(default)
            }
            StructuredStatement::Try {
                body,
                handler,
                catches,
                finally,
                ..
            } => {
                Self::has_label(body)
                    || Self::has_label(handler)
                    || catches.iter().any(|clause| Self::has_label(&clause.body))
                    || finally
                        .as_ref()
                        .is_some_and(|finally| Self::has_label(finally))
            }
            _ => false,
        }
    }
}
