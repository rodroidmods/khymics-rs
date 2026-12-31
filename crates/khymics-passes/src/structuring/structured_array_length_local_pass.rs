//! Port of `Khymics.Decompiler/Structuring/StructuredArrayLengthLocalPass.cs` (74 lines):
//! 循环不变量外提、LSR 改写上界之后留下的长度局部：<c>int last = arr.Length - 1; for (i = 0; i &lt; last + 1; i++) { … if (i &lt; last) … }</c>，
//! 源码是 <c>i &lt; arr.Length</c>、<c>i &lt; arr.Length - 1</c>。数组引用不变长度就不变，读它不写东西。有一处读正好抵消了偏移（<c>last + 1</c>）才算：
//! 那是 LSR 留下的证据，源码里写的 <c>int last = arr.Length - 1;</c> 不会再加回去。局部的读都写回 <c>arr.Length - 1</c>，偏移由后面的常数合并收掉。

use std::sync::Arc;

use khymics_core::ir::{
    ManagedArrayType, SemanticExpression, SemanticExpressionKind, SemanticStatementKind,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_componentwise_vector_pass::{Census, StructuredComponentwiseVectorPass};
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredArrayLengthLocalPass : IStructuredResugaringPass`。
pub struct StructuredArrayLengthLocalPass;

impl IStructuredResugaringPass for StructuredArrayLengthLocalPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let census = StructuredComponentwiseVectorPass::count(&body);
        let mut result = body;
        // 先收成 Vec：迭代 census 的同时按判据改写 result（census 本身不变）。
        let values: Vec<(i32, Arc<SemanticExpression>)> = census
            .values
            .iter()
            .map(|(id, value)| (*id, value.clone()))
            .collect();
        for (id, value) in values {
            let Some((length, offset)) = Self::length_with_offset(&value) else {
                continue;
            };
            if census.writes.get(&id).copied().unwrap_or(0) != 1
                || !Self::stable(
                    match &length.kind {
                        SemanticExpressionKind::Field {
                            receiver: Some(receiver),
                            ..
                        } => receiver,
                        _ => continue,
                    },
                    &census,
                )
                || !StructuredExpressionWalk::all(&result)
                    .iter()
                    .any(|node| Self::cancels(node, id, offset))
            {
                continue;
            }

            let replacement = value.clone();
            let none: Option<
                &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
            > = None;
            let without = Self::without(&result, id);
            result = Box::new(StructuredExpressionMap::map_block(
                &without,
                &|expression: Arc<SemanticExpression>| {
                    if matches!(&expression.kind, SemanticExpressionKind::Local { id: read, .. } if *read == id)
                    {
                        replacement.clone()
                    } else {
                        expression
                    }
                },
                none,
            ));
        }

        result
    }
}

impl StructuredArrayLengthLocalPass {
    /// C# `LengthWithOffset`：返回 (Length 字段读, 偏移)。
    fn length_with_offset(
        value: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "-") {
            return None;
        }
        let SemanticExpressionKind::Field {
            key,
            is_static: false,
            receiver: Some(receiver),
        } = &left.kind
        else {
            return None;
        };
        if key.name.as_ref() != "Length" || !ManagedArrayType::is_array(&receiver.ty) {
            return None;
        }
        let constant = SemanticConstants::try_int64(right)?;
        if constant == 0 {
            return None;
        }
        Some((
            left.clone(),
            if operator.as_ref() == "+" {
                constant
            } else {
                -constant
            },
        ))
    }

    /// C# `Stable`。
    fn stable(receiver: &Arc<SemanticExpression>, census: &Census) -> bool {
        match &receiver.kind {
            SemanticExpressionKind::Local { id, .. } => {
                census.writes.get(id).copied().unwrap_or(0) <= 1
                    && census.reads_follow_definition(*id)
            }
            SemanticExpressionKind::Parameter { index, .. } => !census.parameters.contains(index),
            _ => false,
        }
    }

    /// C# `Cancels`。
    fn cancels(node: &Arc<SemanticExpression>, id: i32, offset: i64) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &node.kind
        else {
            return false;
        };
        if !matches!(operator.as_ref(), "+" | "-") {
            return false;
        }
        let SemanticExpressionKind::Local { id: read, .. } = &left.kind else {
            return false;
        };
        if *read != id {
            return false;
        }
        let Some(constant) = SemanticConstants::try_int64(right) else {
            return false;
        };
        (if operator.as_ref() == "+" {
            constant
        } else {
            -constant
        }) == -offset
    }

    /// C# `Without`：删掉写这个局部的那句（各层只删顶层的）。
    fn without(block: &StructuredStatement, id: i32) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let kept: Vec<StructuredStatement> = statements
            .iter()
            .filter(|statement| {
                !matches!(
                    statement,
                    StructuredStatement::Semantic { statement, .. }
                        if matches!(
                            &statement.kind,
                            SemanticStatementKind::Assign { target, .. }
                                if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id)
                        )
                )
            })
            .map(|statement| {
                StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                    Self::without(child, id)
                })
            })
            .collect();
        StructuredStatement::Block {
            statements: Arc::from(kept),
            evidence: evidence.clone(),
        }
    }
}
