//! Port of `Khymics.Decompiler/Structuring/StructuredAliasCopyPass.cs` (247 lines):
//! 方法头上把形参 / 局部原样抄一份的别名写回原名。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ByRefDirection, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// NOTE(port): `Emit.CSharpTypeRenderer.RenderName` 尚未落地，暂用
/// `semantics::semantic_dump::type_name`（同 `pass_hits` 口径）。Emit 落地后换为
/// `CSharpTypeRenderer::render_name`。
fn type_render_name(ty: &TypeConstraint) -> String {
    crate::semantics::semantic_dump::type_name(ty)
}

/// C# `StructuredAliasCopyPass : IStructuredResugaringPass`。
pub struct StructuredAliasCopyPass;

impl Default for StructuredAliasCopyPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredAliasCopyPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredAliasCopyPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if StructuredLabels::contains_jump_or_label(&body) {
            return body;
        }
        let mut writes = Writes::default();
        writes.statement(&body);
        let StructuredStatement::Block { statements, .. } = &*body else {
            return body;
        };
        let statements_vec: Vec<StructuredStatement> = statements.iter().cloned().collect();
        let mut aliases: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut copies: HashSet<usize> = HashSet::new();
        for index in 0..statements_vec.len() {
            let (copy_id, copy_ty, source) = if let StructuredStatement::Semantic {
                statement: sem,
                ..
            } = &statements_vec[index]
                && let SemanticStatementKind::Assign { target, value } = &sem.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                (*id, target.ty.clone(), value.clone())
            } else {
                continue;
            };
            if writes.definitions.get(&copy_id).copied().unwrap_or(0) != 1
                || writes.taken.contains(&copy_id)
                || !stable(&source, &writes, &statements_vec, index)
                || type_render_name(&copy_ty) != type_render_name(&source.ty)
                || statements_vec[..index].iter().any(|s| reads(s, copy_id))
            {
                continue;
            }
            let aliased = if let SemanticExpressionKind::Local { id, .. } = &source.kind
                && let Some(earlier) = aliases.get(id)
            {
                earlier.clone()
            } else {
                source.clone()
            };
            aliases.insert(copy_id, aliased);
            copies.insert(index);
        }
        if aliases.is_empty() {
            return body;
        }
        let kept_items: Vec<StructuredStatement> = statements_vec
            .iter()
            .enumerate()
            .filter(|(index, _)| !copies.contains(index))
            .map(|(_, s)| s.clone())
            .collect();
        let kept = StructuredStatementFactory::block(kept_items);
        Box::new(StructuredExpressionMap::map(
            &kept,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && let Some(original) = aliases.get(id)
                {
                    return original.clone();
                }
                expression
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        ))
    }
}

fn stable(
    source: &SemanticExpression,
    writes: &Writes,
    body_statements: &[StructuredStatement],
    index: usize,
) -> bool {
    match &source.kind {
        SemanticExpressionKind::Parameter { index: p, .. } => !writes.parameters.contains(p),
        SemanticExpressionKind::Local { id, .. } => {
            writes.definitions.get(id).copied().unwrap_or(0) == 1
                && !writes.taken.contains(id)
                && body_statements[..index].iter().any(|statement| {
                    matches!(statement, StructuredStatement::Semantic { statement: sem, .. } if matches!(&sem.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id: defined, .. } if defined == id)))
                })
        }
        _ => false,
    }
}

fn reads(statement: &StructuredStatement, id: i32) -> bool {
    StructuredExpressionWalk::all(statement).iter().any(
        |node| matches!(&node.kind, SemanticExpressionKind::Local { id: seen, .. } if *seen == id),
    )
}

/// 全树里的写（C# 私有 `Writes` 类）。
#[derive(Default)]
struct Writes {
    definitions: HashMap<i32, i32>,
    parameters: HashSet<i32>,
    taken: HashSet<i32>,
}

impl Writes {
    fn statement(&mut self, statement: &StructuredStatement) {
        match statement {
            StructuredStatement::Semantic { statement: sem, .. } => self.semantic(Some(sem)),
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    self.statement(child);
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                self.expressions(Some(condition));
                self.statement(then);
                if let Some(otherwise) = otherwise {
                    self.statement(otherwise);
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                self.expressions(Some(condition));
                self.statement(body);
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                self.expressions(Some(condition));
                self.statement(body);
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                self.semantic(Some(initializer));
                self.expressions(Some(condition));
                self.semantic(Some(iterator));
                self.statement(body);
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                ..
            } => {
                if let Some(item) = item {
                    self.define(Some(item));
                }
                self.expressions(Some(collection));
                self.statement(body);
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                ..
            } => {
                self.define(Some(resource));
                self.expressions(Some(initializer));
                self.statement(body);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                self.expressions(Some(selector));
                for case in cases.iter() {
                    if let StructuredStatement::SwitchCase { body, .. } = case {
                        self.statement(body);
                    }
                }
                self.statement(default);
            }
            StructuredStatement::Try {
                body,
                handler,
                exception,
                ..
            } => {
                if let Some(exception) = exception {
                    self.define(Some(exception));
                }
                self.statement(body);
                self.statement(handler);
            }
            _ => {}
        }
    }

    fn semantic(&mut self, statement: Option<&SemanticStatement>) {
        if let Some(SemanticStatementKind::Assign { target, .. }) = statement.map(|s| &s.kind) {
            // root 逐层穿 Field.Receiver；ReferenceEquals(root, target) 判整颗赋值。
            let mut root: &SemanticExpression = target;
            let mut is_target_direct = true;
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &root.kind
            {
                is_target_direct = false;
                root = receiver;
            }
            match &root.kind {
                SemanticExpressionKind::Local { id, .. } if is_target_direct => {
                    self.define(Some(root));
                }
                SemanticExpressionKind::Local { id, .. } => {
                    self.define(Some(root));
                    self.taken.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    self.parameters.insert(*index);
                }
                _ => {}
            }
            let _ = is_target_direct;
        }
        if let Some(stmt) = statement {
            for root in CoreWalk::roots(stmt) {
                self.expressions(Some(&root));
            }
        }
    }

    fn define(&mut self, expression: Option<&SemanticExpression>) {
        if let Some(SemanticExpressionKind::Local { id, .. }) = expression.map(|e| &e.kind) {
            *self.definitions.entry(*id).or_insert(0) += 1;
        }
    }

    fn expressions(&mut self, expression: Option<&Arc<SemanticExpression>>) {
        let Some(expression) = expression else {
            return;
        };
        for item in CoreWalk::all(Some(expression)) {
            match &item.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "&" | "ref" | "out") =>
                {
                    self.mark(operand);
                }
                SemanticExpressionKind::Call {
                    receiver,
                    inlined_accessor,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver
                        && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                        && *inlined_accessor != InlinedAccessorKind::Getter
                    {
                        self.mark(receiver);
                    }
                    for (index, argument) in arguments.iter().enumerate() {
                        if parameter_types.is_empty()
                            || index >= parameter_types.len()
                            || (index < parameter_types.len()
                                && matches!(
                                    &parameter_types[index],
                                    TypeConstraint::ManagedByRef { .. }
                                )
                                && !matches!(
                                    &parameter_types[index],
                                    TypeConstraint::ManagedByRef {
                                        direction: ByRefDirection::In,
                                        ..
                                    }
                                ))
                        {
                            if matches!(
                                argument.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                            ) {
                                self.mark(&Arc::new(argument.clone()));
                            }
                        }
                    }
                }
                SemanticExpressionKind::Lambda { body, .. } => {
                    for nested in body.iter() {
                        self.semantic(Some(nested));
                    }
                }
                _ => {}
            }
        }
    }

    fn mark(&mut self, expression: &Arc<SemanticExpression>) {
        self.mark_expr(expression);
    }

    fn mark_expr(&mut self, expression: &SemanticExpression) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                self.taken.insert(*id);
            }
            SemanticExpressionKind::Parameter { index, .. } => {
                self.parameters.insert(*index);
            }
            _ => {}
        }
    }
}
