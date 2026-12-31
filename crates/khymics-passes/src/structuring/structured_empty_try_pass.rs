//! Port of `Khymics.Decompiler/Structuring/StructuredEmptyTryPass.cs` (51 lines):
//! 体已经空了的 try：`try { } catch { … }` 的处理器永远到不了（空体不会抛），整句删；`try { } finally { F }` 就是 F。
//!
//! 体变空是前面几趟的结果：catch 臂里受 finally 落地点保护的那段只有类型过滤（`ex as T`），过滤被收成 catch 的类型、
//! 未读的赋值删掉之后，嵌套 try 只剩一个处理器（ConsentWrapperAndroid.InvokeLoadMessage 的
//! `try { } catch (Exception e) { Log(…); throw e; }`）。处理器里有标签（可能被外面的 goto 跳进来）时不动。

use std::sync::Arc;

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_jump_scopes::StructuredRewrite;
use super::structured_labels::StructuredLabels;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredEmptyTryPass : IStructuredResugaringPass`。
pub struct StructuredEmptyTryPass;

impl IStructuredResugaringPass for StructuredEmptyTryPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl StructuredEmptyTryPass {
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut changed = false;
        for statement in statements.iter() {
            let rewritten = Self::rewrite_nested(statement);
            // NOTE(port): C# 以 `rewritten is Try { Body.Statements.IsEmpty: true }` 试探，
            // Rust 在此处直接对 `rewritten` 分解。
            let empty_body = matches!(
                &rewritten,
                StructuredStatement::Try {
                    body,
                    ..
                } if matches!(&**body, StructuredStatement::Block { statements, .. } if statements.is_empty())
            );
            if empty_body && !Self::has_label_children(&rewritten) {
                if let Some(finally_block) = rewritten.try_effective_finally() {
                    // C# `EffectiveFinally.Statements`：finally 块恒为 Block。
                    if let StructuredStatement::Block {
                        statements: finally_statements,
                        ..
                    } = &*finally_block
                    {
                        output.extend(finally_statements.iter().cloned());
                    } else {
                        output.push(*finally_block);
                    }
                }

                changed = true;
                continue;
            }

            // NOTE(port): C# 以 `!ReferenceEquals(rewritten, statement)` 判变；Rust 值语义以结构不等判。
            changed |= rewritten != *statement;
            output.push(rewritten);
        }

        if changed {
            StructuredStatement::Block {
                statements: Arc::from(output),
                evidence: evidence.clone(),
            }
        } else {
            block.clone()
        }
    }

    fn rewrite_nested(statement: &StructuredStatement) -> StructuredStatement {
        StructuredRewrite::map_blocks(statement, &|inner| Self::rewrite_block(inner))
    }

    fn has_label_children(statement: &StructuredStatement) -> bool {
        StructuredBlocks::children(statement)
            .iter()
            .any(|child| Self::has_label(child))
    }

    fn has_label(statement: &StructuredStatement) -> bool {
        StructuredLabels::contains_label(statement)
    }
}
