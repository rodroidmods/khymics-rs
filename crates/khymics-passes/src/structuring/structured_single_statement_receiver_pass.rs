//! Port of `Khymics.Decompiler/Structuring/StructuredSingleStatementReceiverPass.cs` (212 lines):
//! 只为紧跟的一句而读出来的接收者写回原读。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap as CoreMap,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

fn type_render_name(ty: &TypeConstraint) -> String {
    crate::semantics::semantic_dump::type_name(ty)
}

/// C# `StructuredSingleStatementReceiverPass : IStructuredResugaringPass`。
pub struct StructuredSingleStatementReceiverPass;

impl Default for StructuredSingleStatementReceiverPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredSingleStatementReceiverPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredSingleStatementReceiverPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut mentions: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(&body) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                *mentions.entry(*id).or_insert(0) += 1;
            }
        }
        let rewriter = Rewriter {
            mentions,
            lookup: context.field_lookup.as_deref(),
        };
        Box::new(rewriter.block(&body))
    }
}

struct Rewriter<'a> {
    mentions: HashMap<i32, i32>,
    lookup: Option<&'a dyn IInstanceFieldLookup>,
}

impl Rewriter<'_> {
    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        let mut index = 0usize;
        while index < statements.len() {
            let statement = &statements[index];
            if index + 1 < statements.len() {
                let fold = if let StructuredStatement::Semantic { statement: sem, .. } = statement
                    && let SemanticStatementKind::Assign { target, value } = &sem.kind
                    && let SemanticExpressionKind::Local { .. } = &target.kind
                    && let StructuredStatement::Semantic {
                        statement: next_stmt,
                        evidence: next_evidence,
                    } = &statements[index + 1]
                {
                    let receiver_expr = target.clone();
                    let receiver_id = if let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        *id
                    } else {
                        -1
                    };
                    if self.folds(&receiver_expr, receiver_id, value, next_stmt) {
                        Some((
                            next_stmt.clone(),
                            next_evidence.clone(),
                            value.clone(),
                            receiver_id,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some((next_stmt, next_evidence, read, receiver_id)) = fold {
                    let mapped = CoreMap::map_statement(&next_stmt, &|expression: Arc<
                        SemanticExpression,
                    >| {
                        if matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == receiver_id)
                        {
                            read.clone()
                        } else {
                            expression
                        }
                    });
                    output.push(StructuredStatement::Semantic {
                        statement: mapped,
                        evidence: next_evidence,
                    });
                    index += 2;
                    changed = true;
                    continue;
                }
            }
            let rewritten = self.statement(statement);
            if rewritten != *statement {
                changed = true;
            }
            output.push(rewritten);
            index += 1;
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

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _scope| {
            self.block(child)
        })
    }

    fn folds(
        &self,
        receiver: &Arc<SemanticExpression>,
        receiver_id: i32,
        read: &Arc<SemanticExpression>,
        use_stmt: &SemanticStatement,
    ) -> bool {
        let uses = CoreWalk::all_statement(use_stmt)
            .iter()
            .filter(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == receiver_id))
            .count() as i32;
        if uses <= 0 {
            return false;
        }
        if self.mentions.get(&receiver_id).copied().unwrap_or(0) != uses + 1 {
            return false;
        }
        let receiver_type: Option<TypeKeyOwned> = match &receiver.ty {
            TypeConstraint::ManagedReference { ty: Some(t), .. } => Some(TypeKeyOwned(t.clone())),
            _ => None,
        };
        let Some(receiver_type) = receiver_type else {
            return false;
        };
        if self
            .lookup
            .and_then(|l| l.is_value_type(&receiver_type.0, None))
            == Some(true)
        {
            return false;
        }
        is_path(read)
            && !CoreWalk::all(Some(read))
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == receiver_id))
            && type_render_name(&receiver.ty) == type_render_name(&read.ty)
            && !StructuredLocalWrites::writes_statement(use_stmt, receiver_id)
            && !inside_lambda(use_stmt, receiver_id)
            && reads_before_any_call(use_stmt, receiver_id)
    }
}

struct TypeKeyOwned(khymics_core::model::TypeKey);

fn is_path(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Field {
            is_static: true,
            receiver: None,
            ..
        } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_root(receiver) || is_path(receiver),
        SemanticExpressionKind::Call {
            receiver: Some(receiver),
            ..
        } => {
            InlinedAccessorPurity::is_pure_load(expression)
                && (is_root(receiver) || is_path(receiver))
        }
        _ => false,
    }
}

fn is_root(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
    )
}

/// lambda 里的读是调用 lambda 时才求值，不能换成此刻的 P。
fn inside_lambda(use_stmt: &SemanticStatement, id: i32) -> bool {
    CoreWalk::all_statement(use_stmt)
        .iter()
        .filter(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
        .any(|lambda| {
            CoreWalk::all(Some(lambda))
                .into_iter()
                .skip(1)
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: inner, .. } if *inner == id))
        })
}

/// 按 C# 求值次序排出节点，每次读都落在第一个调用之前。
fn reads_before_any_call(statement: &SemanticStatement, id: i32) -> bool {
    let mut called = false;
    let mut late = false;
    visit_stmt(statement, id, &mut called, &mut late);
    !late
}

fn visit_expr(
    expression: Option<&SemanticExpression>,
    id: i32,
    called: &mut bool,
    late: &mut bool,
) {
    let Some(expression) = expression else {
        return;
    };
    match &expression.kind {
        SemanticExpressionKind::Local { id: local, .. } if *local == id => {
            if *called {
                *late = true;
            }
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            visit_expr(receiver.as_deref(), id, called, late);
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            visit_expr(Some(array), id, called, late);
            visit_expr(Some(index), id, called, late);
            visit_expr(second.as_deref(), id, called, late);
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            visit_expr(Some(left), id, called, late);
            visit_expr(Some(right), id, called, late);
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            visit_expr(Some(operand), id, called, late);
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            visit_expr(receiver.as_deref(), id, called, late);
            for argument in arguments.iter() {
                visit_expr(Some(argument), id, called, late);
            }
            if !InlinedAccessorPurity::is_pure_load(expression) {
                *called = true;
            }
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            for argument in arguments.iter() {
                visit_expr(Some(argument), id, called, late);
            }
            *called = true;
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => {
            for argument in arguments.iter() {
                visit_expr(Some(argument), id, called, late);
            }
            if !name.starts_with("arm64.") && !name.starts_with("ssa.") {
                *called = true;
            }
        }
        _ => {
            let nodes = CoreWalk::all(Some(&Arc::new(expression.clone())));
            if nodes
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: inner, .. } if *inner == id))
            {
                if *called {
                    *late = true;
                }
            }
            if nodes.iter().any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                )
            }) {
                *called = true;
            }
        }
    }
}

fn visit_stmt(statement: &SemanticStatement, id: i32, called: &mut bool, late: &mut bool) -> bool {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value: _ } => match &target.kind {
            SemanticExpressionKind::Field { receiver, .. } => {
                visit_expr(receiver.as_deref(), id, called, late);
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                visit_expr(Some(array), id, called, late);
                visit_expr(Some(index), id, called, late);
                visit_expr(second.as_deref(), id, called, late);
            }
            SemanticExpressionKind::Local { .. } => {}
            _ => return false,
        },
        SemanticStatementKind::Expression { value } => {
            visit_expr(Some(value), id, called, late);
            return !*late;
        }
        SemanticStatementKind::Return {
            value: Some(returned),
        } => {
            visit_expr(Some(returned), id, called, late);
            return !*late;
        }
        _ => return false,
    }
    let value_arc = value_of(statement);
    visit_expr(Some(&value_arc), id, called, late);
    !*late
}

fn value_of(statement: &SemanticStatement) -> Arc<SemanticExpression> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => value.clone(),
        SemanticStatementKind::Expression { value } => value.clone(),
        SemanticStatementKind::Return { value: Some(value) } => value.clone(),
        _ => Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::Undef,
                written_to_register: false,
            },
            TypeConstraint::Unknown {
                evidence: statement.evidence.clone(),
            },
            statement.evidence.clone(),
        )),
    }
}
