//! Port of `Khymics.Decompiler/Semantics/SemanticVariableWrites.cs`.
//!
//! 这条语句写了哪些局部 / 形参：赋值目标；调用 / 新建的 by-ref 实参；
//! `RuntimeIntrinsic` 的实参本身（out 参数的地址实参在那里）。说不清写了什么时
//! `Anything` 为真。

use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

#[derive(Clone, Debug, PartialEq)]
pub struct SemanticVariableWrites {
    pub locals: IndexSet<i32>,
    pub parameters: IndexSet<i32>,
    pub anything: bool,
}

impl SemanticVariableWrites {
    pub fn of(statement: &SemanticStatement) -> Self {
        let nodes = SemanticExpressionWalk::all_statement(statement);
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            || nodes
                .iter()
                .any(|node| matches!(node.kind, SemanticExpressionKind::Unknown { .. }))
        {
            return Self {
                locals: IndexSet::new(),
                parameters: IndexSet::new(),
                anything: true,
            };
        }

        let mut locals: IndexSet<i32> = IndexSet::new();
        let mut parameters: IndexSet<i32> = IndexSet::new();
        fn written(
            locals: &mut IndexSet<i32>,
            parameters: &mut IndexSet<i32>,
            expression: &SemanticExpression,
        ) {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    parameters.insert(*index);
                }
                _ => {}
            }
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            written(&mut locals, &mut parameters, target);
        }

        for node in &nodes {
            match &node.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver {
                        written(&mut locals, &mut parameters, receiver);
                    }
                    Self::by_reference(
                        &mut locals,
                        &mut parameters,
                        arguments,
                        parameter_types.as_ref(),
                    );
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    Self::by_reference(
                        &mut locals,
                        &mut parameters,
                        arguments,
                        parameter_types.as_ref(),
                    );
                }
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    for argument in arguments.iter() {
                        written(&mut locals, &mut parameters, argument);
                    }
                }
                _ => {}
            }
        }

        Self {
            locals,
            parameters,
            anything: false,
        }
    }

    /// `expression` 里有没有碰到这组写过的局部 / 形参。
    pub fn touches(&self, expression: &Arc<SemanticExpression>) -> bool {
        if self.anything {
            return true;
        }
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => self.locals.contains(id),
                SemanticExpressionKind::Parameter { index, .. } => self.parameters.contains(index),
                _ => false,
            })
    }

    fn by_reference(
        locals: &mut IndexSet<i32>,
        parameters: &mut IndexSet<i32>,
        arguments: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
    ) {
        fn written(
            locals: &mut IndexSet<i32>,
            parameters: &mut IndexSet<i32>,
            expression: &SemanticExpression,
        ) {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    parameters.insert(*index);
                }
                _ => {}
            }
        }
        for (index, argument) in arguments.iter().enumerate() {
            if parameter_types.is_empty()
                || index >= parameter_types.len()
                || matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
            {
                written(locals, parameters, argument);
            }
        }
    }
}
