//! Port of `Khymics.Decompiler/Semantics/HelperTypeOperandForwarding.cs`.
//!
//! NOTE(port): C# matches on `RuntimeIntrinsic.Operation`
//! (IsInst/CastClass/Box/Unbox/ObjectNew/ArrayNew/ClassInit), a field the
//! Rust IR does not carry yet. The intrinsic is recognised here only when
//! its name parses as an `il2cpp.*` runtime operation; everything else
//! (assigned/sameToken bookkeeping, reaching resolution, block rebuild)
//! is ported.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::access_path_folding::AccessPathFolding;
use super::reaching_definitions::ReachingDefinitions;
use super::runtime_operations::RuntimeOperation;

/// 把复用的 metadata.type 操作数转发进 helper 实参。
pub struct HelperTypeOperandForwarding;

impl HelperTypeOperandForwarding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut assigned: IndexMap<i32, i32> = IndexMap::new();
        // `x ? a.Length : 0` 之类反复赋同一 typeof 时，记下那个 token 本身。
        let mut same_token: IndexMap<i32, Option<Arc<SemanticExpression>>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *assigned.entry(*id).or_insert(0) += 1;
                let token = match &value.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.starts_with("metadata.type:") =>
                    {
                        match same_token.get(id) {
                            None => Some(value.clone()),
                            Some(Some(_seen)) => {
                                // seen is an intrinsic with the same name?
                                match &value.kind {
                                    SemanticExpressionKind::RuntimeIntrinsic {
                                        name: new_name,
                                        ..
                                    } if same_token_name(same_token.get(id).unwrap())
                                        == Some(new_name.as_ref()) =>
                                    {
                                        Some(value.clone())
                                    }
                                    _ => None,
                                }
                            }
                            Some(None) => None,
                        }
                    }
                    _ => None,
                };
                same_token.insert(*id, token);
            }
        }

        // `SemanticExpressionRewrite` takes an `Fn`, so the lazy reaching set is a RefCell.
        let reaching = std::cell::RefCell::new(None::<ReachingDefinitions>);
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        let mut changed = false;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for (index, statement) in block.statements.iter().enumerate() {
                let rewritten = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::forward_in_helper(
                            expression,
                            &assigned,
                            &same_token,
                            &reaching,
                            &method,
                            (block.id, index as i32),
                        )
                    },
                    true,
                );
                changed |= rewritten != *statement;
                statements.push(rewritten);
            }
            blocks.push(SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }

        if changed {
            AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    fn forward_in_helper(
        expression: Arc<SemanticExpression>,
        assigned: &IndexMap<i32, i32>,
        same_token: &IndexMap<i32, Option<Arc<SemanticExpression>>>,
        reaching: &std::cell::RefCell<Option<ReachingDefinitions>>,
        method: &SemanticMethod,
        use_site: (i32, i32),
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return expression;
        };
        let is_helper = expression.runtime_operation().is_some_and(|operation| {
            matches!(
                operation,
                RuntimeOperation::IsInst
                    | RuntimeOperation::CastClass
                    | RuntimeOperation::Box
                    | RuntimeOperation::Unbox
                    | RuntimeOperation::ObjectNew
                    | RuntimeOperation::ArrayNew
                    | RuntimeOperation::ClassInit
            )
        });
        if !is_helper
            || !arguments
                .iter()
                .any(|argument| Self::reused(argument, assigned))
        {
            return expression;
        }
        let new_arguments: Vec<SemanticExpression> = arguments
            .iter()
            .map(|argument| {
                (*Self::forward(
                    &Arc::new(argument.clone()),
                    use_site,
                    assigned,
                    same_token,
                    reaching,
                    method,
                ))
                .clone()
            })
            .collect();
        if new_arguments[..] == arguments[..] {
            return expression;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
            ..
        } = &expression.kind
        else {
            unreachable!()
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Arc::from(new_arguments),
                access: access.clone(),
                is_slot_address: *is_slot_address,
                access_width: *access_width,
                structure_return: structure_return.clone(),
                calls_resolved_method: *calls_resolved_method,
                float_registers: float_registers.clone(),
                argument_registers: argument_registers.clone(),
                usage_method: usage_method.clone(),
                usage_field: usage_field.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn reused(argument: &SemanticExpression, assigned: &IndexMap<i32, i32>) -> bool {
        matches!(&argument.kind, SemanticExpressionKind::Local { id, .. }
            if assigned.get(id).copied().unwrap_or(0) >= 2)
    }

    fn forward(
        argument: &Arc<SemanticExpression>,
        use_site: (i32, i32),
        assigned: &IndexMap<i32, i32>,
        same_token: &IndexMap<i32, Option<Arc<SemanticExpression>>>,
        reaching: &std::cell::RefCell<Option<ReachingDefinitions>>,
        method: &SemanticMethod,
    ) -> Arc<SemanticExpression> {
        if !Self::reused(argument, assigned) {
            return argument.clone();
        }
        let SemanticExpressionKind::Local { id, .. } = &argument.kind else {
            return argument.clone();
        };
        if let Some(Some(token)) = same_token.get(id) {
            return token.clone();
        }
        let mut reaching = reaching.borrow_mut();
        let reaching = reaching.get_or_insert_with(|| ReachingDefinitions::new(method));
        match reaching.try_resolve(*id, use_site) {
            Some(value) if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("metadata.type:")) => {
                value
            }
            _ => argument.clone(),
        }
    }
}

fn same_token_name(token: &Option<Arc<SemanticExpression>>) -> Option<&str> {
    match token {
        Some(expression) => match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => Some(name.as_ref()),
            _ => None,
        },
        None => None,
    }
}
