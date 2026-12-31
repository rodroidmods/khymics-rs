//! Port of `Khymics.Decompiler/Semantics/DelegateMethodChoiceSplitting.cs`.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
};

#[derive(Clone, Debug)]
pub struct DelegateMethodChoiceSplittingResult {
    pub method: SemanticMethod,
    pub split: i32,
}

/// 方法在运行时才选定的委托构造：`new D(t, c ? M1 : M2)` 拆回 `c ? new D(t, M1) : new D(t, M2)`。
pub struct DelegateMethodChoiceSplitting;

impl DelegateMethodChoiceSplitting {
    pub fn apply(method: SemanticMethod) -> DelegateMethodChoiceSplittingResult {
        let definitions = Self::single_definitions(&method);
        // `SemanticExpressionRewrite` takes an `Fn`, so the counter is a Cell.
        let split = std::cell::Cell::new(0i32);
        let mut rewritten = method.clone();
        for block in rewritten.blocks.iter_mut() {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| {
                    SemanticExpressionRewrite::statement(
                        statement,
                        &|expression: Arc<SemanticExpression>| {
                            let mut count = split.get();
                            let next = Self::split_choice(
                                Self::see_choice(expression, &definitions),
                                &mut count,
                            );
                            split.set(count);
                            next
                        },
                        true,
                    )
                })
                .collect();
            *block = SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            );
        }
        if split.get() == 0 {
            DelegateMethodChoiceSplittingResult { method, split: 0 }
        } else {
            // NOTE(port): C# rebuilds via AccessPathFolding.WithBlocks (F1);
            // blocks were rewritten in place here instead.
            DelegateMethodChoiceSplittingResult {
                method: rewritten,
                split: split.get(),
            }
        }
    }

    /// NOTE(port): C# uses `SemanticDefinitions.Collect` (foundation). This is the
    /// single-assignment subset that `SeeChoice` reads: a local defined exactly once.
    fn single_definitions(method: &SemanticMethod) -> IndexMap<i32, Arc<SemanticExpression>> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        let mut definitions: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                definitions.insert(*id, value.clone());
            }
        }
        definitions.retain(|id, _| counts.get(id).copied() == Some(1));
        definitions
    }

    fn see_choice(
        expression: Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind else {
            return expression;
        };
        if arguments.len() != 2 {
            return expression;
        }
        let SemanticExpressionKind::Local { id: chosen, .. } = &arguments[1].kind else {
            return expression;
        };
        let Some(value) = definitions.get(chosen) else {
            return expression;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: select_arguments,
            ..
        } = &value.kind
        else {
            return expression;
        };
        if name.as_ref() != "ssa.select" || select_arguments.len() < 3 {
            return expression;
        }
        let condition = &select_arguments[0];
        let quiet = SemanticExpressionWalk::all(Some(&Arc::new(condition.clone())))
            .into_iter()
            .all(|node| {
                !matches!(
                    node.kind,
                    SemanticExpressionKind::Field { .. } | SemanticExpressionKind::Call { .. }
                ) && match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => definitions.contains_key(id),
                    _ => true,
                }
            });
        if !quiet {
            return expression;
        }
        // Replace the local with its definition, keeping the rest of the NewObject.
        let SemanticExpressionKind::NewObject {
            object_type,
            parameter_types,
            members,
            collection_items,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: Arc::from(vec![arguments[0].clone(), (**value).clone()]),
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn split_choice(
        expression: Arc<SemanticExpression>,
        split: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind else {
            return expression;
        };
        if arguments.len() != 2 {
            return expression;
        }
        let target = &arguments[0];
        let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
            name,
            arguments: choice_arguments,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        } = &arguments[1].kind
        else {
            return expression;
        };
        if name.as_ref() != "ssa.select" || choice_arguments.len() != 3 {
            return expression;
        }
        let (condition, first, second) = (
            &choice_arguments[0],
            &choice_arguments[1],
            &choice_arguments[2],
        );
        if !Self::is_method_usage(first)
            || !Self::is_method_usage(second)
            || !Self::is_quiet(target)
            || !Self::is_quiet(condition)
        {
            return expression;
        }
        *split += 1;
        let with_argument = |expression: &Arc<SemanticExpression>,
                             argument: &SemanticExpression| {
            let SemanticExpressionKind::NewObject {
                object_type,
                parameter_types,
                members,
                collection_items,
                ..
            } = &expression.kind
            else {
                unreachable!("checked NewObject above")
            };
            SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Arc::from(vec![target.clone(), argument.clone()]),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Arc::from(vec![
                    condition.clone(),
                    with_argument(&expression, first),
                    with_argument(&expression, second),
                ]),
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

    /// 方法用法槽里的值（MethodInfo*）：委托构造的方法实参。
    fn is_method_usage(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, is_slot_address: false, .. }
            if name.starts_with("metadata.method:"))
    }

    fn is_quiet(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_quiet(receiver),
            },
            SemanticExpressionKind::Unary { operand, .. } => Self::is_quiet(operand),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                operator.as_ref() != "/"
                    && operator.as_ref() != "%"
                    && Self::is_quiet(left)
                    && Self::is_quiet(right)
            }
            _ => false,
        }
    }
}
