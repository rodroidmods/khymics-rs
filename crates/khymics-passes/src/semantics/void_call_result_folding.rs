//! Port of `Khymics.Decompiler/Semantics/VoidCallResultFolding.cs`.

use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

#[derive(Clone, Debug)]
pub struct VoidCallResultFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把 void 调用从「值」里拆出来，并把随后误用 caller-saved 残值当 receiver 的实例调用收回 `this`。
pub struct VoidCallResultFolding;

impl VoidCallResultFolding {
    pub fn apply(mut method: SemanticMethod) -> VoidCallResultFoldingResult {
        let this = Self::this_parameter(&method);
        let assigned = Self::assigned_locals(&method);
        let mut folded = 0i32;
        let original_blocks = method.blocks.clone();
        for (block, original) in method.blocks.iter_mut().zip(original_blocks.iter()) {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in original.statements.iter() {
                let mut peeled: Vec<Arc<SemanticExpression>> = Vec::new();
                let next = Self::rewrite_statement(
                    statement,
                    &method.method,
                    this.as_ref(),
                    &assigned,
                    &mut peeled,
                    &mut folded,
                );
                if !peeled.is_empty() || next != *statement {
                    changed = true;
                }
                for call in peeled {
                    let evidence = call.evidence.clone();
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: call },
                        evidence,
                    });
                }
                statements.push(next);
            }
            if changed {
                *block = SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    original.exception_successors.clone(),
                );
            }
        }
        if folded == 0 {
            VoidCallResultFoldingResult { method, folded: 0 }
        } else {
            // NOTE(port): C# returns SemanticReachability.KeepReachable(method, rewritten)
            // (foundation, lead-owned). Blocks are already rewritten in place here.
            VoidCallResultFoldingResult { method, folded }
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        current: &khymics_core::model::MethodKey,
        this: Option<&SemanticExpression>,
        assigned: &IndexSet<i32>,
        peeled: &mut Vec<Arc<SemanticExpression>>,
        folded: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&value.kind, SemanticExpressionKind::Call { .. })
                    && Self::is_void(&value.ty) =>
            {
                *folded += 1;
                let next_value = Self::rewrite_expression(
                    value.clone(),
                    current,
                    this,
                    assigned,
                    peeled,
                    folded,
                );
                SemanticStatement {
                    kind: SemanticStatementKind::Expression { value: next_value },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_expression(
                        value.clone(),
                        current,
                        this,
                        assigned,
                        peeled,
                        folded,
                    ),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_expression(
                        value.clone(),
                        current,
                        this,
                        assigned,
                        peeled,
                        folded,
                    ),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expression(
                        value.clone(),
                        current,
                        this,
                        assigned,
                        peeled,
                        folded,
                    )),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_expression(
        expression: Arc<SemanticExpression>,
        current: &khymics_core::model::MethodKey,
        this: Option<&SemanticExpression>,
        assigned: &IndexSet<i32>,
        peeled: &mut Vec<Arc<SemanticExpression>>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        let mut next_receiver = match receiver {
            Some(nested) => Some(Self::rewrite_expression(
                nested.clone(),
                current,
                this,
                assigned,
                peeled,
                folded,
            )),
            None => None,
        };
        if let Some(receiver_arc) = &next_receiver
            && matches!(receiver_arc.kind, SemanticExpressionKind::Call { .. })
            && Self::is_void(&receiver_arc.ty)
        {
            peeled.push(receiver_arc.clone());
            *folded += 1;
            let inner_receiver = match &receiver_arc.kind {
                SemanticExpressionKind::Call { receiver, .. } => receiver.clone(),
                _ => None,
            };
            next_receiver = Self::replacement_receiver(&expression, inner_receiver, current, this);
        } else if let Some(receiver_arc) = &next_receiver
            && let SemanticExpressionKind::Local { id, .. } = &receiver_arc.kind
            && !assigned.contains(id)
            && Self::is_current_instance_call(&expression, current)
            && this.is_some()
        {
            *folded += 1;
            next_receiver = this.map(|this| Arc::new(this.clone()));
        }
        let next_arguments =
            Self::rewrite_arguments(arguments, current, this, assigned, peeled, folded);
        let receiver_unchanged = match (&next_receiver, receiver) {
            (None, None) => true,
            (Some(next), Some(old)) => Arc::ptr_eq(next, old),
            _ => false,
        };
        if receiver_unchanged && Arc::ptr_eq(&next_arguments, arguments) {
            return expression;
        }
        Arc::new(Self::with_call_children(
            &expression,
            next_receiver,
            next_arguments,
        ))
    }

    fn rewrite_arguments(
        arguments: &Arc<[SemanticExpression]>,
        current: &khymics_core::model::MethodKey,
        this: Option<&SemanticExpression>,
        assigned: &IndexSet<i32>,
        peeled: &mut Vec<Arc<SemanticExpression>>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            let next = Self::rewrite_expression(
                argument_arc.clone(),
                current,
                this,
                assigned,
                peeled,
                folded,
            );
            if !Arc::ptr_eq(&next, &argument_arc) {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn replacement_receiver(
        outer: &Arc<SemanticExpression>,
        inner_receiver: Option<Arc<SemanticExpression>>,
        current: &khymics_core::model::MethodKey,
        this: Option<&SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        if Self::is_current_instance_call(outer, current) && this.is_some() {
            this.map(|this| Arc::new(this.clone()))
        } else {
            inner_receiver
        }
    }

    fn is_current_instance_call(
        call: &Arc<SemanticExpression>,
        current: &khymics_core::model::MethodKey,
    ) -> bool {
        matches!(&call.kind, SemanticExpressionKind::Call { method: Some(key), .. }
            if Self::same_declaring_type(&key.declaring_type, &current.declaring_type))
    }

    fn this_parameter(method: &SemanticMethod) -> Option<SemanticExpression> {
        if method.is_static {
            return None;
        }
        method
            .parameters
            .iter()
            .find(|parameter| {
                matches!(
                    &parameter.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                )
            })
            .cloned()
            .or_else(|| {
                Some(SemanticExpression::parameter(
                    -1,
                    "this",
                    TypeConstraint::ManagedReference {
                        ty: Some(method.method.declaring_type.clone()),
                        evidence: EvidenceSet::empty(),
                    },
                    EvidenceSet::empty(),
                ))
            })
    }

    fn assigned_locals(method: &SemanticMethod) -> IndexSet<i32> {
        let mut assigned = IndexSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned.insert(*id);
            }
        }
        assigned
    }

    fn with_call_children(
        expression: &Arc<SemanticExpression>,
        receiver: Option<Arc<SemanticExpression>>,
        arguments: Arc<[SemanticExpression]>,
    ) -> SemanticExpression {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
            ..
        } = &expression.kind
        else {
            return (**expression).clone();
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver,
                arguments,
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }
    }

    fn same_declaring_type(left: &TypeKey, right: &TypeKey) -> bool {
        // NOTE(port): C# delegates to CompilerGeneratedNames.SameTypeName/Same
        // (foundation, not yet ported); full-name / simple-name equality is the stand-in.
        left.full_name() == right.full_name() || left.name == right.name
    }

    pub fn is_void(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Void")
    }
}
