//! Port of `Khymics.Decompiler/Structuring/StructuredRecoveredBoxPass.cs` (23 lines):
//! 尾部合并的装箱：几条路把不同的值放进同一个帧槽、<c>x0</c> 放各自的类型，汇合到同一句 <c>Box(x0, &slot)</c>。语义层看 <c>x0</c> 有几个定义，说不出装的是什么；
//! 尾巴抄进各臂、内联代进去之后类型才定下来：判据和语义层同一份（<see cref="ValueBoxFolding.RecoveredPayload"/>）。传给 object 就是隐式装箱。
//!
//! NOTE(port): C# `ValueBoxFolding.SingleAssignments` / `CollectAddressLocals` 在 Rust
//! `value_box_folding.rs` 里仍是私有 `fn`（未公开）。`SingleAssignments` 的 Rust 本地实现
//! 即 `SemanticDefinitions::collect`，此处直接用它；`CollectAddressLocals` 按原式委托语义层实现
//! （连同其 `LooksDirectlyAddressLike` 的 Rust 既有口径）。待语义层公开后应改接线去重。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticMethod};

use crate::semantics::semantic_definitions::SemanticDefinitions;
use crate::semantics::value_box_folding::ValueBoxFolding;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredRecoveredBoxPass : IStructuredResugaringPass`。
pub struct StructuredRecoveredBoxPass;

impl IStructuredResugaringPass for StructuredRecoveredBoxPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let declaring = context.semantic.method.declaring_type.clone();
        let assignments = SemanticDefinitions::collect(&context.semantic);
        let address_locals = collect_address_locals(&context.semantic);
        let lookup = context.field_lookup.as_deref();
        let payload = |node: &SemanticExpression| {
            ValueBoxFolding::recovered_payload(
                node,
                Some(&declaring),
                lookup,
                &assignments,
                Some(&address_locals),
            )
        };
        if !StructuredExpressionWalk::all(&body)
            .iter()
            .any(|node| payload(node).is_some())
        {
            return body;
        }
        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        Box::new(StructuredExpressionMap::map_block(
            &body,
            &|node: Arc<SemanticExpression>| payload(&node).unwrap_or(node),
            none,
        ))
    }
}

/// C# `ValueBoxFolding.CollectAddressLocals`：唯一实现在语义层
/// （`ValueBoxFolding::collect_address_locals`，含 OriginScope definite 支），
/// 此处直接委托，不再保留委托语义层实现。
fn collect_address_locals(method: &SemanticMethod) -> HashSet<i32> {
    crate::semantics::value_box_folding::ValueBoxFolding::collect_address_locals(method)
}
