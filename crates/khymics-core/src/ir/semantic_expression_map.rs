//! Port of `Khymics.Decompiler/Ir/SemanticExpressionMap.cs`.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use super::semantic_ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind,
};
use super::structured_expression_map::StructuredExpressionMap;
use super::type_constraints::TypeConstraint;

/// Bottom-up rewrite of semantic expressions. Children are mapped first, the
/// rebuilt expression is then handed to `map`; lambda straight-line bodies and
/// CFGs are entered.
pub struct SemanticExpressionMap;


pub(crate) static C_MAP_CORE: crate::prof::Counter = crate::prof::Counter::new("map.expr_core");
pub(crate) static C_MAP_STATEMENT: crate::prof::Counter = crate::prof::Counter::new("map.statement");
pub(crate) static C_MAP_METHOD: crate::prof::Counter = crate::prof::Counter::new("map.method");
impl SemanticExpressionMap {
    pub fn map<F>(expression: Arc<SemanticExpression>, map: &F) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::core(expression, map, true, false)
    }

    /// Like `map`, but does not enter lambda bodies. The lambda node itself is
    /// still handed to `map`.
    pub fn map_evaluated<F>(expression: Arc<SemanticExpression>, map: &F) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::core(expression, map, false, false)
    }

    fn core<F>(
        expression: Arc<SemanticExpression>,
        map: &F,
        lambdas: bool,
        reads_only: bool,
    ) -> Arc<SemanticExpression>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        C_MAP_CORE.time(|| Self::core_inner(expression, map, lambdas, reads_only))
    }

    fn core_inner<F>(
        expression: Arc<SemanticExpression>,
        map: &F,
        lambdas: bool,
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
                let next = Self::core(receiver.clone(), map, lambdas, reads_only);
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
                let new_left = Self::core(left.clone(), map, lambdas, reads_only);
                let new_right = Self::core(right.clone(), map, lambdas, reads_only);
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
                let next = Self::core(operand.clone(), map, lambdas, reads_only);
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
                Self::map_call(&expression, map, lambdas, reads_only)
            }
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                Self::map_intrinsic(&expression, map, lambdas, reads_only)
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let next = Self::map_all(arguments, map, lambdas, reads_only);
                if Arc::ptr_eq(&next, arguments) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: next,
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
                let new_length = Self::core(length.clone(), map, lambdas, reads_only);
                let new_extra = Self::map_all(extra_lengths, map, lambdas, reads_only);
                let new_elements = Self::map_all(elements, map, lambdas, reads_only);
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
            SemanticExpressionKind::Lambda { .. } if lambdas => {
                Self::map_lambda(&expression, map, reads_only)
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let next = Self::core(inner.clone(), map, lambdas, reads_only);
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
                Self::map_element(&expression, map, lambdas, reads_only)
            }
            SemanticExpressionKind::StackAlloc {
                element_type,
                count,
            } => {
                let next = Self::core(count.clone(), map, lambdas, reads_only);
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
                let next = Self::core(pointer.clone(), map, lambdas, reads_only);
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
                    Self::map_target_reads(target.clone(), map, lambdas)
                } else {
                    Self::core(target.clone(), map, lambdas, reads_only)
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

        map(rebuilt)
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

    fn map_target_reads<F>(
        target: Arc<SemanticExpression>,
        map: &F,
        lambdas: bool,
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

                let next_receiver = Self::core(receiver.clone(), map, lambdas, true);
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
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::core(array.clone(), map, lambdas, true),
                    index: Self::core(index.clone(), map, lambdas, true),
                    second: second
                        .as_ref()
                        .map(|second| Self::core(second.clone(), map, lambdas, true)),
                    extra_indices: Self::map_all(extra_indices, map, lambdas, true),
                },
                ty: target.ty.clone(),
                evidence: target.evidence.clone(),
            }),
            SemanticExpressionKind::Dereference { pointer } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Dereference {
                    pointer: Self::core(pointer.clone(), map, lambdas, true),
                },
                ty: target.ty.clone(),
                evidence: target.evidence.clone(),
            }),
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                Self::core(target.clone(), map, lambdas, true)
            }
            _ => target.clone(),
        }
    }

    /// Like `map` for statements, but assignment targets (including value-type
    /// receiver chains) are not treated as reads. `written` rewrites the target
    /// itself after its receiver/index have been mapped; `None` leaves it alone.
    pub fn map_reads<F, W>(
        statement: &SemanticStatement,
        map: &F,
        written: Option<&W>,
    ) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
        W: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return Self::core_statement(statement, map, true, true);
        };

        let target = Self::map_target_reads(target.clone(), map, true);
        let target = match written {
            Some(written) => written(target),
            None => target,
        };
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target,
                value: Self::core(value.clone(), map, true, true),
            },
            evidence: statement.evidence.clone(),
        }
    }

    pub fn map_reads_without_written<F>(statement: &SemanticStatement, map: &F) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::map_reads::<F, fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>>(
            statement, map, None,
        )
    }

    pub fn map_statement<F>(statement: &SemanticStatement, map: &F) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        C_MAP_STATEMENT.time(|| Self::core_statement(statement, map, true, false))
    }

    /// Like `map_statement`, but does not enter lambda bodies.
    pub fn map_statement_evaluated<F>(statement: &SemanticStatement, map: &F) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::core_statement(statement, map, false, false)
    }

    fn core_statement<F>(
        statement: &SemanticStatement,
        map: &F,
        lambdas: bool,
        reads_only: bool,
    ) -> SemanticStatement
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let changed: Option<SemanticStatement> = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_target = if reads_only {
                    Self::map_target_reads(target.clone(), map, lambdas)
                } else {
                    Self::core(target.clone(), map, lambdas, false)
                };
                let new_value = Self::core(value.clone(), map, lambdas, reads_only);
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
                let new_value = Self::core(value.clone(), map, lambdas, reads_only);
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
                let new_value = Self::core(value.clone(), map, lambdas, reads_only);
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
                let new_value = Self::core(value.clone(), map, lambdas, reads_only);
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
                let new_arguments = Self::map_all(arguments, map, lambdas, reads_only);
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
                let new_condition = Self::core(condition.clone(), map, lambdas, reads_only);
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
                let new_target = Self::core(target.clone(), map, lambdas, reads_only);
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
        };
        changed.unwrap_or_else(|| statement.clone())
    }

    /// Rewrite every block of the method; block ids, entry, exception
    /// successors and the local symbol table are preserved.
    pub fn map_method<F>(method: &SemanticMethod, map: &F) -> SemanticMethod
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::map_method_core(method, map, false)
    }

    /// Rewrite only the read positions of the whole method (protects every
    /// assignment lvalue and value-type receiver storage chain).
    pub fn map_read_method<F>(method: &SemanticMethod, map: &F) -> SemanticMethod
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::map_method_core(method, map, true)
    }

    fn map_method_core<F>(method: &SemanticMethod, map: &F, reads_only: bool) -> SemanticMethod
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        C_MAP_METHOD.time(|| Self::map_method_core_inner(method, map, reads_only))
    }

    fn map_method_core_inner<F>(method: &SemanticMethod, map: &F, reads_only: bool) -> SemanticMethod
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        let mut rebuilt = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rebuilt.copy_metadata_from(method, false);
        for block in &method.blocks {
            let mut changed: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let mapped = if reads_only {
                    Self::map_reads_without_written(statement, map)
                } else {
                    Self::map_statement(statement, map)
                };
                if !mapped.ptr_eq(statement) {
                    let builder = changed.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..index].iter().cloned());
                        prefix
                    });
                    builder.push(mapped);
                } else if let Some(builder) = changed.as_mut() {
                    builder.push(mapped);
                }
            }
            match changed {
                Some(statements) => rebuilt.add_block(SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                )),
                None => rebuilt.add_block(block.clone()),
            }
        }

        rebuilt.entry_block_id = method.entry_block_id;
        rebuilt.diagnostics.extend_from(&method.diagnostics);

        rebuilt
    }

    fn map_call<F>(
        expression: &Arc<SemanticExpression>,
        map: &F,
        lambdas: bool,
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

        let new_receiver = receiver
            .as_ref()
            .map(|receiver| Self::core(receiver.clone(), map, lambdas, reads_only));
        let new_arguments = Self::map_all(arguments, map, lambdas, reads_only);
        let new_structure = structure_return
            .as_ref()
            .map(|slot| Self::core(slot.clone(), map, lambdas, reads_only));
        let new_hidden = hidden_method_info
            .as_ref()
            .map(|info| Self::core(info.clone(), map, lambdas, reads_only));
        if option_ptr_eq(&new_receiver, receiver)
            && Arc::ptr_eq(&new_arguments, arguments)
            && option_ptr_eq(&new_structure, structure_return)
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

    fn map_intrinsic<F>(
        expression: &Arc<SemanticExpression>,
        map: &F,
        lambdas: bool,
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

        let new_arguments = Self::map_all(arguments, map, lambdas, reads_only);
        let new_structure = structure_return
            .as_ref()
            .map(|slot| Self::core(slot.clone(), map, lambdas, reads_only));
        let new_floats = Self::map_all(float_registers, map, lambdas, reads_only);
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

    fn map_element<F>(
        expression: &Arc<SemanticExpression>,
        map: &F,
        lambdas: bool,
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

        let new_array = Self::core(array.clone(), map, lambdas, reads_only);
        let new_index = Self::core(index.clone(), map, lambdas, reads_only);
        let new_second = second
            .as_ref()
            .map(|second| Self::core(second.clone(), map, lambdas, reads_only));
        let new_extra = Self::map_all(extra_indices, map, lambdas, reads_only);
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

    fn map_lambda<F>(
        expression: &Arc<SemanticExpression>,
        map: &F,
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

        let new_body = if reads_only {
            Self::map_read_statements(body, map)
        } else {
            Self::map_statements(body, map)
        };
        let new_graph = graph.as_ref().map(|graph| {
            Arc::new(if reads_only {
                Self::map_read_method(graph, map)
            } else {
                Self::map_method(graph, map)
            })
        });
        let new_structured_body = structured_body.as_ref().map(|structured| {
            Box::new(if reads_only {
                StructuredExpressionMap::map_reads(structured, map)
            } else {
                StructuredExpressionMap::map(
                    structured,
                    map,
                    None::<&fn(&SemanticStatement) -> SemanticStatement>,
                )
            })
        });
        // `MapMethodCore` always builds a new method, so a present graph is
        // always considered changed (as in C# `ReferenceEquals`).
        let graph_changed = graph.is_some();
        let structured_changed = new_structured_body.as_deref() != structured_body.as_deref();
        if Arc::ptr_eq(&new_body, body) && !graph_changed && !structured_changed {
            expression.clone()
        } else {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Lambda {
                    delegate_type: delegate_type.clone(),
                    parameters: parameters.clone(),
                    body: new_body,
                    graph: new_graph,
                    structured_body: new_structured_body,
                    type_parameters: type_parameters.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            })
        }
    }

    fn map_all<F>(
        items: &Arc<[SemanticExpression]>,
        map: &F,
        lambdas: bool,
        reads_only: bool,
    ) -> Arc<[SemanticExpression]>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        if items.is_empty() {
            return items.clone();
        }

        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, item) in items.iter().enumerate() {
            let item_arc = Arc::new(item.clone());
            let next = Self::core(item_arc.clone(), map, lambdas, reads_only);
            if !Arc::ptr_eq(&next, &item_arc) && builder.is_none() {
                builder = Some(items.to_vec());
            }

            if let Some(builder) = builder.as_mut() {
                builder[index] = Arc::try_unwrap(next).unwrap_or_else(|arc| (*arc).clone());
            }
        }

        builder.map(Arc::from).unwrap_or_else(|| items.clone())
    }

    fn map_statements<F>(items: &Arc<[SemanticStatement]>, map: &F) -> Arc<[SemanticStatement]>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::map_statements_core(items, map, false)
    }

    fn map_read_statements<F>(items: &Arc<[SemanticStatement]>, map: &F) -> Arc<[SemanticStatement]>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        Self::map_statements_core(items, map, true)
    }

    fn map_statements_core<F>(
        items: &Arc<[SemanticStatement]>,
        map: &F,
        reads_only: bool,
    ) -> Arc<[SemanticStatement]>
    where
        F: Fn(Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    {
        if items.is_empty() {
            return items.clone();
        }

        let mut builder: Option<Vec<SemanticStatement>> = None;
        for (index, item) in items.iter().enumerate() {
            let next = if reads_only {
                Self::map_reads_without_written(item, map)
            } else {
                Self::map_statement(item, map)
            };
            if builder.is_none() && !statement_same(&next, item) {
                builder = Some(items.to_vec());
            }

            if let Some(builder) = builder.as_mut() {
                builder[index] = next;
            }
        }

        builder.map(Arc::from).unwrap_or_else(|| items.clone())
    }
}

fn option_ptr_eq<T>(left: &Option<Arc<T>>, right: &Option<Arc<T>>) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// C# uses `ReferenceEquals` for statements; Rust statements are values, so
/// compare structurally. Callers only use this to avoid rebuilding an array.
fn statement_same(left: &SemanticStatement, right: &SemanticStatement) -> bool {
    left == right
}

/// Shifts a method body's locals into another numbering range. When a closure
/// body is merged into the outer method as a lambda, both sides number from 0;
/// without the shift they are treated as the same variable.
pub struct SemanticLocalRenumbering;

impl SemanticLocalRenumbering {
    const MAX_WRAP_BUCKETS: u32 = 20_000;

    /// Outer-method locals are below this; every merged lambda CFG gets a
    /// `RANGE_SIZE`-wide range.
    pub const NESTED_BASE: i32 = 1_000_000;

    pub const RANGE_SIZE: i32 = 100_000;

    /// Deterministically allocate the next non-overlapping range base inside the
    /// given host method (C# host overload `NextDisjointBase(SemanticMethod)`).
    pub fn next_disjoint_base_for_host(host: &mut SemanticMethod) -> i32 {
        host.allocate_lambda_bucket_base()
    }

    /// Allocation without a host: wraps modulo `[1, MAX_WRAP_BUCKETS]`, never
    /// overflowing into a negative int. (C# parameterless `NextDisjointBase()`.)
    pub fn next_disjoint_base() -> i32 {
        static SERIAL: AtomicU32 = AtomicU32::new(0);
        let raw = SERIAL.fetch_add(1, Ordering::SeqCst).wrapping_add(1);
        let bucket = (raw % Self::MAX_WRAP_BUCKETS) + 1;
        Self::NESTED_BASE + (bucket as i32) * Self::RANGE_SIZE
    }

    /// The numbering bucket a local belongs to: 0 for outer locals, one bucket
    /// per lambda CFG.
    pub fn bucket(local_id: i32) -> i32 {
        if local_id < Self::NESTED_BASE {
            0
        } else {
            local_id / Self::RANGE_SIZE
        }
    }

    /// The bucket of a graph's own locals: the highest nested bucket among
    /// locals assigned in direct statements.
    pub fn own_bucket(graph: &SemanticMethod) -> i32 {
        let mut own = -1;
        for block in &graph.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        if *id >= Self::NESTED_BASE {
                            let bucket = Self::bucket(*id);
                            if bucket > own {
                                own = bucket;
                            }
                        }
                    }
                }
            }
        }

        own
    }

    pub fn shift(method: &SemanticMethod, offset: i32) -> SemanticMethod {
        if offset == 0 {
            return method.clone();
        }

        let mut shifted = SemanticExpressionMap::map_method(method, &|expression| {
            if let SemanticExpressionKind::Local {
                id,
                preferred_name,
                ssa_identity,
            } = &expression.kind
            {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: Self::shift_id(*id, offset),
                        preferred_name: preferred_name.as_ref().cloned(),
                        ssa_identity: *ssa_identity,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            } else {
                expression
            }
        });
        for symbol in method.locals.symbols().values() {
            let next_id = Self::shift_id(symbol.id, offset);
            let mut next = symbol.clone();
            next.id = next_id;
            next.scope_bucket = Self::bucket(next_id);
            shifted.locals.declare(next);
        }

        shifted
    }

    pub fn shift_id(id: i32, offset: i32) -> i32 {
        let sum = id as i64 + offset as i64;
        if (0..=i32::MAX as i64).contains(&sum) {
            return sum as i32;
        }

        let slot = (id % Self::RANGE_SIZE).abs();
        let id_bucket: i64 = if id >= Self::NESTED_BASE {
            (id - Self::NESTED_BASE) as i64 / Self::RANGE_SIZE as i64
        } else {
            0
        };
        let offset_bucket: i64 = if offset >= Self::NESTED_BASE {
            (offset - Self::NESTED_BASE) as i64 / Self::RANGE_SIZE as i64
        } else {
            offset as i64 / Self::RANGE_SIZE as i64
        };
        let wrapped_bucket =
            (((id_bucket + offset_bucket + 1) as u64) % (Self::MAX_WRAP_BUCKETS as u64)) as i32 + 1;
        Self::NESTED_BASE + wrapped_bucket * Self::RANGE_SIZE + slot
    }
}
