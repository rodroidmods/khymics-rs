//! Port of `Khymics.Decompiler/Semantics/ThrowFreeBlockEdges.cs`.
//!
//! 抛不出异常的块不挂异常边。
//!
//! 降层按 LSDA 的调用点给块挂异常后继，挂的是装着调用的块；同一个 try 范围里只有跳转、拷贝的块本来就不挂。
//! 折叠把调用折掉之后（接口派发的慢路径 helper 折进随后那次 `Dispose()`），原来装它的块空了，那条边却还在：
//! finally 识别拿正常路与异常路上的 F 对比，正常路上多出一个带异常边的空块，`using` 就认不出来
//! （game_4 KNC.AndroidTools.GetAdvertisingId）。
//! 「抛不出」只认最保守的一类：语句全是给局部赋局部 / 常量 / 局部上的算术与比较，或跳转。读字段、读元素、读内存都算可能抛
//! （隐式空检查折掉之后，空引用就落在读上）。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind,
};

pub struct ThrowFreeBlockEdges;

impl ThrowFreeBlockEdges {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        if !method.blocks.iter().any(|block| {
            !block.exception_successors.is_empty()
                && block.statements.iter().all(Self::cannot_throw)
        }) {
            return method;
        }

        // NOTE(port): C# goes through `AccessPathFolding.WithBlocks` (F1);
        // inlined here over the public `blocks` field.
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                if !block.exception_successors.is_empty()
                    && block.statements.iter().all(Self::cannot_throw)
                {
                    SemanticBlock {
                        id: block.id,
                        statements: block.statements.clone(),
                        exception_successors: Arc::from(Vec::<i32>::new()),
                    }
                } else {
                    block.clone()
                }
            })
            .collect();
        let mut result = method;
        result.blocks = blocks;
        result
    }

    fn cannot_throw(statement: &khymics_core::ir::SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Branch { .. } => true,
            SemanticStatementKind::ConditionalBranch { condition, .. } => Self::is_inert(condition),
            SemanticStatementKind::Assign { target, value } => {
                matches!(target.kind, SemanticExpressionKind::Local { .. }) && Self::is_inert(value)
            }
            _ => false,
        }
    }

    /// 除法 / 取余会除零，转换会失败：不算。
    fn is_inert(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => !matches!(
                    operator.as_ref(),
                    "/" | "%" | "div" | "rem" | "udiv" | "sdiv" | "urem" | "srem"
                ),
                SemanticExpressionKind::Unary { operator, .. } => {
                    matches!(operator.as_ref(), "!" | "-" | "~")
                }
                _ => false,
            })
    }
}
