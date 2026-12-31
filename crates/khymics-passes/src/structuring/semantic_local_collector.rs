//! Port of `Khymics.Decompiler/Structuring/SemanticLocalCollector.cs` (149 lines):
//! 收集语义方法里出现过的所有局部编号。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, StructuredExpressionWalk,
};

/// C# `SemanticLocalCollector`（internal static）。
pub struct SemanticLocalCollector;

impl SemanticLocalCollector {
    /// C# `Collect(method)`：逐块逐句访问，收全部出现过的局部编号。
    pub fn collect(method: &SemanticMethod) -> HashSet<i32> {
        let mut result = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                Self::visit_statement(statement, &mut result);
            }
        }
        result
    }

    fn visit_statement(statement: &SemanticStatement, result: &mut HashSet<i32>) {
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
                    Self::visit_expression(&Arc::new(argument.clone()), result);
                }
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::visit_expression(condition, result);
            }
            SemanticStatementKind::IndirectBranch { target } => {
                Self::visit_expression(target, result);
            }
            _ => {}
        }
    }

    fn visit_expression(expression: &Arc<SemanticExpression>, result: &mut HashSet<i32>) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                result.insert(*id);
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::visit_expression(left, result);
                Self::visit_expression(right, result);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::visit_expression(operand, result);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::visit_expression(receiver, result);
                }
                for argument in arguments.iter() {
                    Self::visit_expression(&Arc::new(argument.clone()), result);
                }
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                Self::visit_expression(receiver, result);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::visit_expression(array, result);
                Self::visit_expression(index, result);
                if let Some(trailing) = second {
                    Self::visit_expression(trailing, result);
                }
                for extra in extra_indices.iter() {
                    Self::visit_expression(&Arc::new(extra.clone()), result);
                }
            }
            SemanticExpressionKind::Dereference { pointer } => {
                Self::visit_expression(pointer, result);
            }
            SemanticExpressionKind::AddressOf { target } => {
                Self::visit_expression(target, result);
            }
            SemanticExpressionKind::StackAlloc { count, .. } => {
                Self::visit_expression(count, result);
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::visit_expression(&Arc::new(argument.clone()), result);
                }
            }
            SemanticExpressionKind::NewArray { elements, .. } => {
                // C# `array.Lengths.Concat(array.Elements)`：各维长度在前、元素在后。
                for item in expression.lengths() {
                    Self::visit_expression(&item, result);
                }
                for item in elements.iter() {
                    Self::visit_expression(&Arc::new(item.clone()), result);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::visit_expression(&Arc::new(argument.clone()), result);
                }
            }
            SemanticExpressionKind::Await { expression: inner } => {
                Self::visit_expression(inner, result);
            }
            SemanticExpressionKind::Lambda { structured_body, .. } => {
                // C# 先看 `Lambda.StructuredBody`（结构化体），有则用
                // `StructuredExpressionWalk.All` 收局部；否则走 `BodyStatements`。
                if let Some(structured) = structured_body.as_deref() {
                    for local in StructuredExpressionWalk::all(structured) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                            result.insert(*id);
                        }
                    }
                } else {
                    for item in expression.body_statements() {
                        Self::visit_statement(item, result);
                    }
                }
            }
            _ => {}
        }
    }
}
