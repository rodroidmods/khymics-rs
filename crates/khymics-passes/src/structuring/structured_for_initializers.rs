//! Port of `Khymics.Decompiler/Structuring/StructuredForInitializers.cs` (83 lines):
//! for 头里「重述」的初值：走到 for 时循环变量已经是这个值，头部那句执行不执行都一样。两处会造出这种头：
//! 循环之后还读计数器（查找循环）时 <see cref="ForLoopResugaringPass"/> 把初值句留在循环前、头部挂同一句；
//! 回边 goto 收成 for 时 <see cref="StructuredGotoLatchLoopPass"/> 找不到初值，头部写自赋值 <c>i = i</c>。
//! <para>
//! 判据：自赋值；或者从 for 往前，第一句提到循环变量的就是给它整句赋同一个值的那句，中间的语句不提初值读到的局部 / 形参，
//! 初值不只是常量与局部 / 形参的算术时（读字段、调用）中间不许有语句；隔着标签不算（别处可能跳进来）。
//! 发射层只在重述时不写头部初值（<c>int i = 0; … for (; i &lt; n; i++)</c>），不是重述而变量已经声明过的照写 <c>for (i = 0; …)</c>；
//! 按到达定义拆网时重述的初值只是读，不起新值（<see cref="StructuredValueWebSplitPass"/>）。
//! </para>
//!
//! NOTE(port): C# `Restated` 返回 `HashSet<StructuredStatement.For>`（按引用身份）；
/// Rust 语句是值，此处按 sibling `structured_value_web_split_pass.rs` 的 `restated_for_ptrs`
/// 口径返回语句节点地址集（`statement as *const _ as usize`）。本文件为独立正本；
/// `structured_value_web_split_pass.rs` 里的本地内联副本不改（见任务口径，lead 后续去重）。
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatementKind,
};

use crate::semantics::semantic_definitions::SemanticDefinitions;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::JumpScope;

/// C# `StructuredForInitializers`（internal static）。
pub struct StructuredForInitializers;

impl StructuredForInitializers {
    /// <summary><paramref name="statements"/> 里第 <paramref name="index"/> 句是 for、头部初值是重述。</summary>
    pub fn restates(statements: &[StructuredStatement], index: usize) -> bool {
        let StructuredStatement::For { initializer, .. } = &statements[index] else {
            return false;
        };
        let SemanticStatementKind::Assign {
            target: counter,
            value: initial_value,
        } = &initializer.kind
        else {
            return false;
        };
        let SemanticExpressionKind::Local { id: counter_id, .. } = &counter.kind else {
            return false;
        };
        let counter_id = *counter_id;

        if matches!(&initial_value.kind, SemanticExpressionKind::Local { id, .. } if *id == counter_id)
        {
            return true;
        }

        let read: Vec<Arc<SemanticExpression>> = SemanticExpressionWalk::all(Some(initial_value));
        let arithmetic = read.iter().all(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Binary { .. }
                    | SemanticExpressionKind::Unary { .. }
            )
        });
        fn touches(
            node: &SemanticExpression,
            counter_id: i32,
            read: &[Arc<SemanticExpression>],
        ) -> bool {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    *id == counter_id
                        || read.iter().any(|item| {
                            matches!(&item.kind, SemanticExpressionKind::Local { id: used, .. } if used == id)
                        })
                }
                SemanticExpressionKind::Parameter { index, .. } => read.iter().any(|item| {
                    matches!(&item.kind, SemanticExpressionKind::Parameter { index: used, .. } if used == index)
                }),
                _ => false,
            }
        }
        for at in (0..index).rev() {
            if let StructuredStatement::Semantic { statement, .. } = &statements[at]
                && let SemanticStatementKind::Assign {
                    target,
                    value: stored,
                } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == counter_id)
            {
                return SemanticDefinitions::structurally_equal(stored, initial_value)
                    && (arithmetic || at + 1 == index);
            }

            if matches!(statements[at], StructuredStatement::Label { .. })
                || StructuredExpressionWalk::all(&statements[at])
                    .iter()
                    .any(|node| touches(node, counter_id, &read))
            {
                return false;
            }
        }

        false
    }

    /// <summary>树里头部初值是重述的那些 for（按对象认；Rust 以节点地址认，见文件头 NOTE）。</summary>
    pub fn restated(body: &StructuredStatement) -> HashSet<usize> {
        fn visit(statement: &StructuredStatement, restated: &mut HashSet<usize>) {
            if let StructuredStatement::Block { statements, .. } = statement {
                for index in 0..statements.len() {
                    if matches!(statements[index], StructuredStatement::For { .. })
                        && StructuredForInitializers::restates(statements, index)
                    {
                        restated.insert(&statements[index] as *const StructuredStatement as usize);
                    }
                    visit(&statements[index], restated);
                }
                return;
            }
            for (child, _) in JumpScope::children(statement, JumpScope::root(None)) {
                visit(child, restated);
            }
        }

        let mut restated: HashSet<usize> = HashSet::new();
        visit(body, &mut restated);
        restated
    }
}
