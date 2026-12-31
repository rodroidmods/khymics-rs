//! Port of `Khymics.Decompiler/Emit/EvidenceWalker.cs` (246 lines).
//!
//! Contract (existing call site in `csharp_emitter.rs`):
//! `EvidenceWalker::collect(&method.body) -> Vec<EvidenceRef>`.
//! `EvidenceRef` is `khymics_core::evidence::EvidenceRef` (verified: struct
//! with `source_kind/confidence/rule_id/note/address_*/metadata_token/
//! image_hash/unity_profile`, value equality + hash — the C# `record`
//! semantics the walker's `HashSet<EvidenceRef>` dedup relies on).
//!
//! Mapping notes (faithful oddities kept, per the C# switch):
//! - The C# `Visit(SemanticExpression)` switch has no arms for `StackAlloc`,
//!   `Dereference`, `AddressOf`, `Lambda`, `Await`, `Parameter`, `Local` or
//!   `Constant`: those nodes contribute only their own `Evidence` (added at
//!   entry). `ArrayElement.ExtraIndices` (3rd+ dimensions) and
//!   `NewArray.Elements` (initializer elements) are likewise *not* visited —
//!   `NewArray` visits `Lengths` (all dimension lengths) only. Ported as-is.
//! - `Call` visits receiver + arguments only (not structure_return /
//!   hidden_method_info, which the C# record's `Visit` also skips).
//! - Structured `SwitchCase` nodes are handled inline by the `Switch` arm
//!   (visit matches, visit body, add the case's own evidence), exactly as C#;
//!   `GotoCase`'s case-value expression is not visited (no C# arm).
//! - The final ordering C# builds with a 9-key `OrderBy…ThenBy` chain is
//!   identical to `EvidenceSet`'s total order in `khymics-core`, so the
//!   dedup+sort is delegated to `EvidenceSet::new(...).items()`.

use std::collections::HashSet;

use khymics_core::evidence::{EvidenceRef, EvidenceSet};
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticStatement, SemanticStatementKind,
};
use khymics_passes::structuring::structured_ast::StructuredStatement;

pub struct EvidenceWalker;

impl EvidenceWalker {
    pub fn collect(root: &StructuredStatement) -> Vec<EvidenceRef> {
        let mut result: HashSet<EvidenceRef> = HashSet::new();
        Self::visit_statement(root, &mut result);
        // C# `Distinct()` + the 9-key ordering == EvidenceSet's dedup+order.
        EvidenceSet::new(result.into_iter().collect::<Vec<_>>())
            .items()
            .to_vec()
    }

    fn visit_statement(statement: &StructuredStatement, result: &mut HashSet<EvidenceRef>) {
        add(statement.evidence(), result);
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => Self::visit_semantic_statement(semantic, result),
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::visit_statement(child, result);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                Self::visit_expression(condition, result);
                Self::visit_statement(then, result);
                if let Some(otherwise) = otherwise {
                    Self::visit_statement(otherwise, result);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                Self::visit_expression(condition, result);
                Self::visit_statement(body, result);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                Self::visit_statement(body, result);
                Self::visit_expression(condition, result);
            }
            StructuredStatement::For {
                initializer,
                extra_initializers,
                condition,
                iterator,
                extra_iterators,
                body,
                ..
            } => {
                Self::visit_semantic_statement(initializer, result);
                for extra in extra_initializers.iter() {
                    Self::visit_semantic_statement(extra, result);
                }
                Self::visit_expression(condition, result);
                Self::visit_semantic_statement(iterator, result);
                for extra in extra_iterators.iter() {
                    Self::visit_semantic_statement(extra, result);
                }
                Self::visit_statement(body, result);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                if let Some(item) = item {
                    Self::visit_expression(item, result);
                }
                Self::visit_expression(collection, result);
                Self::visit_statement(body, result);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                Self::visit_expression(resource, result);
                Self::visit_expression(initializer, result);
                Self::visit_statement(body, result);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                Self::visit_expression(selector, result);
                for case in cases.iter() {
                    match case {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            ..
                        } => {
                            for m in matches.iter() {
                                Self::visit_expression(m, result);
                            }
                            Self::visit_statement(body, result);
                            add(evidence, result);
                        }
                        // C# `Cases` elements are always SwitchCase; anything
                        // else is visited whole (defensive, unreachable in C#).
                        other => Self::visit_statement(other, result),
                    }
                }
                Self::visit_statement(default, result);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                catches,
                finally,
                ..
            } => {
                if let Some(exception) = exception {
                    Self::visit_expression(exception, result);
                }
                Self::visit_statement(body, result);
                Self::visit_statement(handler, result);
                for clause in catches.iter() {
                    if let Some(exception) = &clause.exception {
                        Self::visit_expression(exception, result);
                    }
                    if let Some(filter) = &clause.filter {
                        Self::visit_expression(filter, result);
                    }
                    Self::visit_statement(&clause.body, result);
                    add(&clause.evidence, result);
                }
                if let Some(finally) = finally {
                    Self::visit_statement(finally, result);
                }
            }
            // Break / Continue / Label / Goto / GotoCase / SwitchCase-as-root:
            // no C# arm — own evidence (added above) only.
            _ => {}
        }
    }

    fn visit_semantic_statement(statement: &SemanticStatement, result: &mut HashSet<EvidenceRef>) {
        add(&statement.evidence, result);
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                Self::visit_expression(target, result);
                Self::visit_expression(value, result);
            }
            SemanticStatementKind::Expression { value } => {
                Self::visit_expression(value, result);
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                Self::visit_expression(value, result);
            }
            SemanticStatementKind::Throw { value, .. } => {
                Self::visit_expression(value, result);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::visit_expression(argument, result);
                }
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::visit_expression(condition, result);
            }
            SemanticStatementKind::IndirectBranch { target } => {
                Self::visit_expression(target, result);
            }
            // MemoryFence / Branch / Return-without-value: no C# arm.
            _ => {}
        }
    }

    fn visit_expression(expression: &SemanticExpression, result: &mut HashSet<EvidenceRef>) {
        Self::visit_arc(expression, result);
    }

    fn visit_arc(expression: &SemanticExpression, result: &mut HashSet<EvidenceRef>) {
        add(&expression.evidence, result);
        match &expression.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::visit_arc(left, result);
                Self::visit_arc(right, result);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::visit_arc(operand, result);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::visit_arc(receiver, result);
                }
                for argument in arguments.iter() {
                    Self::visit_expression(argument, result);
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                Self::visit_arc(receiver, result);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::visit_arc(array, result);
                Self::visit_arc(index, result);
                if let Some(trailing) = second {
                    Self::visit_arc(trailing, result);
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::visit_expression(argument, result);
                }
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                ..
            } => {
                // C# `array.Lengths` = Length + ExtraLengths (not Elements).
                Self::visit_arc(length, result);
                for extra in extra_lengths.iter() {
                    Self::visit_expression(extra, result);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::visit_expression(argument, result);
                }
            }
            // Constant / Parameter / Local / StackAlloc / Dereference /
            // AddressOf / Lambda / Await / Unknown / Field-without-receiver:
            // no C# arm — own evidence only.
            _ => {}
        }
    }
}

fn add(evidence: &EvidenceSet, result: &mut HashSet<EvidenceRef>) {
    for item in evidence.items() {
        result.insert(item.clone());
    }
}
