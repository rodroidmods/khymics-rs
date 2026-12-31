//! Port of `Khymics.Decompiler/Ir/SemanticExpressionRewrite.cs`.

use std::sync::Arc;

use super::semantic_ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};
use super::structured_expression_map::StructuredExpressionMap;
use super::type_constraints::TypeConstraint;

/// Bottom-up rewrite of semantic expressions: rewrite children first, then hand
/// the result to `rewrite`. The child list matches `SemanticExpressionWalk`.
/// Returns the original reference when the subtree did not change.
pub struct SemanticExpressionRewrite;

impl SemanticExpressionRewrite {
    pub fn statement<F>(
        statement: &SemanticStatement,
        rewrite: &F,
        descend_into_lambdas: bool,
    ) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::statement_core(statement, rewrite, descend_into_lambdas, false)
            .unwrap_or_else(|| statement.clone())
    }

    /// Rewrite only the positions that are read. Assignment targets that are
    /// bare locals/parameters or value-type receiver chains are not rewritten
    /// (so `assign x = v` cannot become `assign 0 = v`, and `s.x = v` cannot
    /// mutate `a.x = v`); reference receivers, array indices and dereferences
    /// are rewritten normally.
    pub fn statement_reads<F>(
        statement: &SemanticStatement,
        rewrite: &F,
        descend_into_lambdas: bool,
    ) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            let new_value =
                Self::expression_core(value.clone(), rewrite, descend_into_lambdas, true);
            let new_target =
                Self::rewrite_target_reads(target.clone(), rewrite, descend_into_lambdas, true);
            if Arc::ptr_eq(&new_target, target) && Arc::ptr_eq(&new_value, value) {
                return statement.clone();
            }

            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: new_target,
                    value: new_value,
                },
                evidence: statement.evidence.clone(),
            };
        }

        Self::statement_core(statement, rewrite, descend_into_lambdas, true)
            .unwrap_or_else(|| statement.clone())
    }

    pub fn expression<F>(
        expression: Arc<SemanticExpression>,
        rewrite: &F,
        descend_into_lambdas: bool,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::expression_core(expression, rewrite, descend_into_lambdas, false)
    }

    fn statement_core<F>(
        statement: &SemanticStatement,
        rewrite: &F,
        descend_into_lambdas: bool,
        reads_only: bool,
    ) -> Option<SemanticStatement>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_target = if reads_only {
                    Self::rewrite_target_reads(target.clone(), rewrite, descend_into_lambdas, true)
                } else {
                    Self::expression_core(target.clone(), rewrite, descend_into_lambdas, false)
                };
                let new_value =
                    Self::expression_core(value.clone(), rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&new_target, target) && Arc::ptr_eq(&new_value, value) {
                    None
                } else {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: new_target,
                            value: new_value,
                        },
                        evidence: statement.evidence.clone(),
                    })
                }
            }
            SemanticStatementKind::Expression { value } => {
                let new_value =
                    Self::expression_core(value.clone(), rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&new_value, value) {
                    None
                } else {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: new_value },
                        evidence: statement.evidence.clone(),
                    })
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let new_value =
                    Self::expression_core(value.clone(), rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&new_value, value) {
                    None
                } else {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(new_value),
                        },
                        evidence: statement.evidence.clone(),
                    })
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow: false,
            } => {
                let new_value =
                    Self::expression_core(value.clone(), rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&new_value, value) {
                    None
                } else {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: new_value,
                            runtime_raised: *runtime_raised,
                            is_rethrow: false,
                        },
                        evidence: statement.evidence.clone(),
                    })
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let new_arguments =
                    Self::rewrite_arguments(arguments, rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&new_arguments, arguments) {
                    None
                } else {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: new_arguments,
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    })
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let new_condition = Self::expression_core(
                    condition.clone(),
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                if Arc::ptr_eq(&new_condition, condition) {
                    None
                } else {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: new_condition,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    })
                }
            }
            SemanticStatementKind::IndirectBranch { target } => {
                let new_target = Self::expression_core(
                    target.clone(),
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                if Arc::ptr_eq(&new_target, target) {
                    None
                } else {
                    Some(SemanticStatement {
                        kind: SemanticStatementKind::IndirectBranch { target: new_target },
                        evidence: statement.evidence.clone(),
                    })
                }
            }
            _ => None,
        }
    }

    fn is_value_storage_chain(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } => {
                matches!(&expression.ty, TypeConstraint::ManagedValue { .. })
                    && Self::is_value_storage_chain(receiver)
            }
            _ => false,
        }
    }

    fn rewrite_target_reads<F>(
        target: Arc<SemanticExpression>,
        rewrite: &F,
        descend_into_lambdas: bool,
        reads_only: bool,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        match &target.kind {
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => {
                target.clone()
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                if Self::is_value_storage_chain(receiver) {
                    return target.clone();
                }

                let next_receiver = Self::expression_core(
                    receiver.clone(),
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                if Arc::ptr_eq(&next_receiver, receiver) {
                    target.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(next_receiver),
                            is_static: *is_static,
                        },
                        ty: target.ty.clone(),
                        evidence: target.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::ArrayElement { .. } => {
                Self::rewrite_element(&target, rewrite, descend_into_lambdas, reads_only)
            }
            SemanticExpressionKind::Dereference { pointer } => {
                let next_pointer = Self::expression_core(
                    pointer.clone(),
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                if Arc::ptr_eq(&next_pointer, pointer) {
                    target.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Dereference {
                            pointer: next_pointer,
                        },
                        ty: target.ty.clone(),
                        evidence: target.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                Self::expression_core(target.clone(), rewrite, descend_into_lambdas, reads_only)
            }
            _ => target.clone(),
        }
    }

    fn expression_core<F>(
        expression: Arc<SemanticExpression>,
        rewrite: &F,
        descend_into_lambdas: bool,
        reads_only: bool,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let rebuilt = match &expression.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let next = Self::expression_core(
                    receiver.clone(),
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                if Arc::ptr_eq(&next, receiver) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(next),
                            is_static: *is_static,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left =
                    Self::expression_core(left.clone(), rewrite, descend_into_lambdas, reads_only);
                let new_right =
                    Self::expression_core(right.clone(), rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: new_left,
                            right: new_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let next = Self::expression_core(
                    operand.clone(),
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                if Arc::ptr_eq(&next, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: next,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Call { .. } => {
                Self::rewrite_call(&expression, rewrite, descend_into_lambdas, reads_only)
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                Self::rewrite_intrinsic(&expression, rewrite, descend_into_lambdas, reads_only)
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments =
                    Self::rewrite_arguments(arguments, rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&new_arguments, arguments) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: new_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                raw_byte_elements,
            } => {
                let new_length = Self::expression_core(
                    length.clone(),
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                let new_extra = Self::rewrite_arguments(
                    extra_lengths,
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                let new_elements =
                    Self::rewrite_arguments(elements, rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&new_length, length)
                    && Arc::ptr_eq(&new_extra, extra_lengths)
                    && Arc::ptr_eq(&new_elements, elements)
                {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewArray {
                            element_type: element_type.clone(),
                            length: new_length,
                            extra_lengths: new_extra,
                            elements: new_elements,
                            raw_byte_elements: raw_byte_elements.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Lambda { .. } if descend_into_lambdas => {
                Self::rewrite_lambda(&expression, rewrite, reads_only)
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let next =
                    Self::expression_core(inner.clone(), rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&next, inner) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Await { expression: next },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::ArrayElement { .. } => {
                Self::rewrite_element(&expression, rewrite, descend_into_lambdas, reads_only)
            }
            SemanticExpressionKind::StackAlloc {
                element_type,
                count,
            } => {
                let next =
                    Self::expression_core(count.clone(), rewrite, descend_into_lambdas, reads_only);
                if Arc::ptr_eq(&next, count) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::StackAlloc {
                            element_type: element_type.clone(),
                            count: next,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Dereference { pointer } => {
                let next = Self::expression_core(
                    pointer.clone(),
                    rewrite,
                    descend_into_lambdas,
                    reads_only,
                );
                if Arc::ptr_eq(&next, pointer) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Dereference { pointer: next },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::AddressOf { target } => {
                let next = if reads_only {
                    Self::rewrite_target_reads(
                        target.clone(),
                        rewrite,
                        descend_into_lambdas,
                        reads_only,
                    )
                } else {
                    Self::expression_core(target.clone(), rewrite, descend_into_lambdas, reads_only)
                };
                if Arc::ptr_eq(&next, target) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::AddressOf { target: next },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        };

        rewrite(rebuilt)
    }

    fn rewrite_intrinsic<F>(
        expression: &Arc<SemanticExpression>,
        rewrite: &F,
        descend_into_lambdas: bool,
        reads_only: bool,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
            name,
            arguments,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        } = &expression.kind
        else {
            return expression.clone();
        };

        let new_arguments =
            Self::rewrite_arguments(arguments, rewrite, descend_into_lambdas, reads_only);
        let new_structure = match structure_return {
            Some(slot) => Some(Self::expression_core(
                slot.clone(),
                rewrite,
                descend_into_lambdas,
                reads_only,
            )),
            None => None,
        };
        let new_floats =
            Self::rewrite_arguments(float_registers, rewrite, descend_into_lambdas, reads_only);
        if Arc::ptr_eq(&new_arguments, arguments)
            && option_ptr_eq(&new_structure, structure_return)
            && Arc::ptr_eq(&new_floats, float_registers)
        {
            expression.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: new_arguments,
                    access: access.clone(),
                    is_slot_address: *is_slot_address,
                    access_width: *access_width,
                    structure_return: new_structure,
                    calls_resolved_method: *calls_resolved_method,
                    float_registers: new_floats,
                    argument_registers: argument_registers.clone(),
                    usage_method: usage_method.clone(),
                    usage_field: usage_field.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            })
        }
    }

    fn rewrite_lambda<F>(
        expression: &Arc<SemanticExpression>,
        rewrite: &F,
        reads_only: bool,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let SemanticExpressionKind::Lambda {
            delegate_type,
            parameters,
            body,
            graph,
            structured_body,
            type_parameters,
        } = &expression.kind
        else {
            return expression.clone();
        };

        let mut body_changed = false;
        let mut next_body: Vec<SemanticStatement> = Vec::with_capacity(body.len());
        for statement in body.iter() {
            match Self::statement_core(statement, rewrite, true, reads_only) {
                Some(next) => {
                    body_changed = true;
                    next_body.push(next);
                }
                None => next_body.push(statement.clone()),
            }
        }
        let next_body: Arc<[SemanticStatement]> = if body_changed {
            Arc::from(next_body)
        } else {
            body.clone()
        };

        let mut graph_changed = false;
        let next_graph = match graph {
            Some(graph) => {
                let mut rebuilt = SemanticMethod::new(
                    graph.method.clone(),
                    graph.is_static,
                    graph.return_type.clone(),
                    graph.parameters.clone(),
                );
                rebuilt.entry_block_id = graph.entry_block_id;
                rebuilt.copy_metadata_from(graph, false);
                for block in &graph.blocks {
                    let mut block_changed = false;
                    let mut statements: Vec<SemanticStatement> =
                        Vec::with_capacity(block.statements.len());
                    for statement in block.statements.iter() {
                        match Self::statement_core(statement, rewrite, true, reads_only) {
                            Some(next) => {
                                block_changed = true;
                                statements.push(next);
                            }
                            None => statements.push(statement.clone()),
                        }
                    }

                    if block_changed {
                        graph_changed = true;
                        rebuilt.add_block(SemanticBlock::with_exception_successors(
                            block.id,
                            statements,
                            block.exception_successors.clone(),
                        ));
                    } else {
                        rebuilt.add_block(block.clone());
                    }
                }

                if graph_changed {
                    rebuilt.diagnostics.extend_from(&graph.diagnostics);
                    Some(Arc::new(rebuilt))
                } else {
                    Some(graph.clone())
                }
            }
            None => None,
        };

        let next_structured_body = structured_body.as_ref().map(|structured| {
            Box::new(if reads_only {
                StructuredExpressionMap::map_reads(structured, rewrite)
            } else {
                StructuredExpressionMap::map(
                    structured,
                    rewrite,
                    None::<&fn(&SemanticStatement) -> SemanticStatement>,
                )
            })
        });
        let structured_changed = next_structured_body.as_deref() != structured_body.as_deref();
        if !body_changed && !graph_changed && !structured_changed {
            return expression.clone();
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Lambda {
                delegate_type: delegate_type.clone(),
                parameters: parameters.clone(),
                body: next_body,
                graph: next_graph,
                structured_body: next_structured_body,
                type_parameters: type_parameters.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn rewrite_call<F>(
        expression: &Arc<SemanticExpression>,
        rewrite: &F,
        descend_into_lambdas: bool,
        reads_only: bool,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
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
        } = &expression.kind
        else {
            return expression.clone();
        };

        let new_receiver = match receiver {
            Some(existing) => Some(Self::expression_core(
                existing.clone(),
                rewrite,
                descend_into_lambdas,
                reads_only,
            )),
            None => None,
        };
        let new_structure = match structure_return {
            Some(slot) => Some(Self::expression_core(
                slot.clone(),
                rewrite,
                descend_into_lambdas,
                reads_only,
            )),
            None => None,
        };
        let new_arguments =
            Self::rewrite_arguments(arguments, rewrite, descend_into_lambdas, reads_only);
        let new_hidden = match hidden_method_info {
            Some(info) => Some(Self::expression_core(
                info.clone(),
                rewrite,
                descend_into_lambdas,
                reads_only,
            )),
            None => None,
        };

        if option_ptr_eq(&new_receiver, receiver)
            && option_ptr_eq(&new_structure, structure_return)
            && Arc::ptr_eq(&new_arguments, arguments)
            && option_ptr_eq(&new_hidden, hidden_method_info)
        {
            expression.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: new_receiver,
                    arguments: new_arguments,
                    dispatch: *dispatch,
                    parameter_types: parameter_types.clone(),
                    structure_return: new_structure,
                    inlined_accessor: *inlined_accessor,
                    inlined_field: inlined_field.clone(),
                    hidden_method_info: new_hidden,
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
            })
        }
    }

    fn rewrite_element<F>(
        expression: &Arc<SemanticExpression>,
        rewrite: &F,
        descend_into_lambdas: bool,
        reads_only: bool,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } = &expression.kind
        else {
            return expression.clone();
        };

        let new_array =
            Self::expression_core(array.clone(), rewrite, descend_into_lambdas, reads_only);
        let new_index =
            Self::expression_core(index.clone(), rewrite, descend_into_lambdas, reads_only);
        let new_second = match second {
            Some(existing) => Some(Self::expression_core(
                existing.clone(),
                rewrite,
                descend_into_lambdas,
                reads_only,
            )),
            None => None,
        };
        let new_extra =
            Self::rewrite_arguments(extra_indices, rewrite, descend_into_lambdas, reads_only);
        if Arc::ptr_eq(&new_array, array)
            && Arc::ptr_eq(&new_index, index)
            && option_ptr_eq(&new_second, second)
            && Arc::ptr_eq(&new_extra, extra_indices)
        {
            expression.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: new_array,
                    index: new_index,
                    second: new_second,
                    extra_indices: new_extra,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            })
        }
    }

    fn rewrite_arguments<F>(
        arguments: &Arc<[SemanticExpression]>,
        rewrite: &F,
        descend_into_lambdas: bool,
        reads_only: bool,
    ) -> Arc<[SemanticExpression]>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        if arguments.is_empty() {
            return arguments.clone();
        }

        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            let next = Self::expression_core(
                argument_arc.clone(),
                rewrite,
                descend_into_lambdas,
                reads_only,
            );
            if !Arc::ptr_eq(&next, &argument_arc) {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = Arc::try_unwrap(next).unwrap_or_else(|arc| (*arc).clone());
            }
        }

        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }
}

fn option_ptr_eq<T>(left: &Option<Arc<T>>, right: &Option<Arc<T>>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}
