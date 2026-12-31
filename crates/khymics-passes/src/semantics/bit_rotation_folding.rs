//! Port of `Khymics.Decompiler/Semantics/BitRotationFolding.cs`.
//!
//! `ror` 是循环右移：源码里是 `(x >> n) | (x << (32 - n))` 一类的旋转，clang 认成了一条 `ror`。
//! 按指令宽度 w 写回 `(x >>> n) | (x << (w - n))`：C# 的移位数按 w 取模，n = 0 时左移 w 位就是不移，
//! 两半或起来还是 x，与 `ror #0` 一样，所以对任何 n 都精确。操作数带内存读或调用、在当前语句里必然求值时
//! 先落进一颗临时局部只求值一次，避免重复求值。宽度不是 32 / 64 的不动。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};

use super::async_state_machine_graph::AsyncStateMachineGraph;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

pub struct BitRotationFolding;

struct Rewriter {
    hoisted: Vec<SemanticStatement>,
    next_local_id: i32,
}

impl BitRotationFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut next_local_id = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut changed = false;
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for statement in block.statements.iter() {
                let mut rewriter = Rewriter {
                    hoisted: Vec::new(),
                    next_local_id,
                };
                let next = rewriter.rewrite_statement(statement);
                next_local_id = rewriter.next_local_id;
                if !rewriter.hoisted.is_empty() || next != *statement {
                    statements.extend(rewriter.hoisted);
                    statements.push(next);
                    changed = true;
                } else {
                    statements.push(statement.clone());
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn zero_into_default_lane(node: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
        else {
            return None;
        };
        if name.as_ref() != "insert.register_lane" || arguments.len() != 3 {
            return None;
        }
        let aggregate = &arguments[0];
        if matches!(&aggregate.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty())
            && SemanticConstants::try_int64(&arguments[2]) == Some(0)
        {
            return Some(Arc::new(aggregate.clone()));
        }
        None
    }

    fn rotate_right(
        node: &Arc<SemanticExpression>,
        unconditional: bool,
        hoisted: &mut Vec<SemanticStatement>,
        next_local_id: &mut i32,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
        else {
            return None;
        };
        if name.as_ref() != "arm64.ror" || arguments.len() != 2 {
            return None;
        }
        let TypeConstraint::Integer { width, .. } = &node.ty else {
            return None;
        };
        if !matches!(width, 32 | 64) {
            return None;
        }
        let width = *width;
        let mut value = Arc::new(arguments[0].clone());
        let mut amount = Arc::new(arguments[1].clone());
        let value_pure = AsyncStateMachineGraph::is_side_effect_free(&value);
        let amount_pure = AsyncStateMachineGraph::is_side_effect_free(&amount);
        if (!value_pure || !amount_pure)
            && (!unconditional
                || Self::has_call_or_allocation(&value)
                || Self::has_call_or_allocation(&amount))
        {
            return None;
        }

        if !value_pure {
            let temp = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *next_local_id,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: if matches!(&value.ty, TypeConstraint::Unknown { .. }) {
                    node.ty.clone()
                } else {
                    value.ty.clone()
                },
                evidence: node.evidence.clone(),
            });
            *next_local_id += 1;
            hoisted.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: temp.clone(),
                    value: value.clone(),
                },
                evidence: node.evidence.clone(),
            });
            value = temp;
        }

        let count_type = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: node.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        if !amount_pure {
            let temp = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: *next_local_id,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: if matches!(&amount.ty, TypeConstraint::Unknown { .. }) {
                    count_type.clone()
                } else {
                    amount.ty.clone()
                },
                evidence: node.evidence.clone(),
            });
            *next_local_id += 1;
            hoisted.push(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: temp.clone(),
                    value: amount.clone(),
                },
                evidence: node.evidence.clone(),
            });
            amount = temp;
        }

        let complement = match SemanticConstants::try_int64(&amount) {
            Some(constant) => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64((width as i64 - constant % width as i64) % width as i64),
                    written_to_register: false,
                },
                ty: count_type.clone(),
                evidence: node.evidence.clone(),
            }),
            None => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("-"),
                    left: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(width as i64),
                            written_to_register: false,
                        },
                        ty: count_type.clone(),
                        evidence: node.evidence.clone(),
                    }),
                    right: amount.clone(),
                },
                ty: count_type.clone(),
                evidence: node.evidence.clone(),
            }),
        };
        let binary =
            |operator: &str, left: Arc<SemanticExpression>, right: Arc<SemanticExpression>| {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from(operator),
                        left,
                        right,
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                })
            };
        Some(binary(
            "|",
            binary(">>u", value.clone(), amount),
            binary("<<", value, complement),
        ))
    }

    /// 含调用 / 分配 / await / lambda 的操作数不提升，避免改变可见调用次序或破坏不复制调用结果的契约。
    fn has_call_or_allocation(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call {
                    inlined_accessor: InlinedAccessorKind::None,
                    ..
                } => true,
                SemanticExpressionKind::NewObject { .. } => {
                    !matches!(&node.ty, TypeConstraint::ManagedValue { .. })
                }
                SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. } => true,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("call."),
                _ => false,
            })
    }
}

impl Rewriter {
    fn rewrite_statement(&mut self, statement: &SemanticStatement) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_target = self.rewrite(target, true);
                let new_value = self.rewrite(value, true);
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value: new_value,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: self.rewrite(value, true),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(self.rewrite(value, true)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: self.rewrite(value, true),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: self.rewrite(condition, true),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|arg| (*self.rewrite(&Arc::new(arg.clone()), true)).clone())
                    .collect();
                SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: Arc::from(new_arguments),
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            _ => statement.clone(),
        }
    }

    fn rewrite(
        &mut self,
        node: &Arc<SemanticExpression>,
        unconditional: bool,
    ) -> Arc<SemanticExpression> {
        let updated = self.rewrite_children(node, unconditional);
        BitRotationFolding::rotate_right(
            &updated,
            unconditional,
            &mut self.hoisted,
            &mut self.next_local_id,
        )
        .or_else(|| BitRotationFolding::zero_into_default_lane(&updated))
        .unwrap_or(updated)
    }

    fn rewrite_children(
        &mut self,
        node: &Arc<SemanticExpression>,
        unconditional: bool,
    ) -> Arc<SemanticExpression> {
        match &node.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = self.rewrite(left, unconditional);
                let right_unconditional =
                    unconditional && !matches!(operator.as_ref(), "&&" | "||");
                let new_right = self.rewrite(right, right_unconditional);
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    node.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: new_left,
                            right: new_right,
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = self.rewrite(operand, unconditional);
                if Arc::ptr_eq(&new_operand, operand) {
                    node.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_operand,
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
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
            } => {
                if arguments.is_empty() {
                    return node.clone();
                }
                let is_select = matches!(name.as_ref(), "cselect" | "ssa.select");
                let mut changed = false;
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .enumerate()
                    .map(|(i, arg)| {
                        let arg_unconditional = unconditional && (!is_select || i == 0);
                        let original = Arc::new(arg.clone());
                        let next = self.rewrite(&original, arg_unconditional);
                        if !Arc::ptr_eq(&next, &original) {
                            changed = true;
                        }
                        (*next).clone()
                    })
                    .collect();
                if !changed {
                    node.clone()
                } else {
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
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Call {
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
            } => {
                let new_receiver = receiver
                    .as_ref()
                    .map(|recv| self.rewrite(recv, unconditional));
                let mut args_changed = false;
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|arg| {
                        let original = Arc::new(arg.clone());
                        let next = self.rewrite(&original, unconditional);
                        if !Arc::ptr_eq(&next, &original) {
                            args_changed = true;
                        }
                        (*next).clone()
                    })
                    .collect();
                let receiver_unchanged = match (&new_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(original)) => Arc::ptr_eq(next, original),
                    _ => false,
                };
                if receiver_unchanged && !args_changed {
                    node.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Call {
                            method: method.clone(),
                            display_name: display_name.clone(),
                            receiver: new_receiver,
                            arguments: Arc::from(new_arguments),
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
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                if arguments.is_empty() {
                    return node.clone();
                }
                let mut changed = false;
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|arg| {
                        let original = Arc::new(arg.clone());
                        let next = self.rewrite(&original, unconditional);
                        if !Arc::ptr_eq(&next, &original) {
                            changed = true;
                        }
                        (*next).clone()
                    })
                    .collect();
                if !changed {
                    node.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: Arc::from(new_arguments),
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => match receiver {
                Some(recv) => {
                    let next_recv = self.rewrite(recv, unconditional);
                    if Arc::ptr_eq(&next_recv, recv) {
                        node.clone()
                    } else {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key: key.clone(),
                                receiver: Some(next_recv),
                                is_static: *is_static,
                            },
                            ty: node.ty.clone(),
                            evidence: node.evidence.clone(),
                        })
                    }
                }
                None => node.clone(),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = self.rewrite(array, unconditional);
                let new_index = self.rewrite(index, unconditional);
                let new_second = second.as_ref().map(|s| self.rewrite(s, unconditional));
                let second_unchanged = match (&new_second, second) {
                    (None, None) => true,
                    (Some(next), Some(original)) => Arc::ptr_eq(next, original),
                    _ => false,
                };
                if Arc::ptr_eq(&new_array, array)
                    && Arc::ptr_eq(&new_index, index)
                    && second_unchanged
                {
                    node.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: new_array,
                            index: new_index,
                            second: new_second,
                            extra_indices: extra_indices.clone(),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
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
                let new_length = self.rewrite(length, unconditional);
                let mut changed = !Arc::ptr_eq(&new_length, length);
                let new_extra: Vec<SemanticExpression> = extra_lengths
                    .iter()
                    .map(|arg| {
                        let original = Arc::new(arg.clone());
                        let next = self.rewrite(&original, unconditional);
                        if !Arc::ptr_eq(&next, &original) {
                            changed = true;
                        }
                        (*next).clone()
                    })
                    .collect();
                let new_elements: Vec<SemanticExpression> = elements
                    .iter()
                    .map(|arg| {
                        let original = Arc::new(arg.clone());
                        let next = self.rewrite(&original, unconditional);
                        if !Arc::ptr_eq(&next, &original) {
                            changed = true;
                        }
                        (*next).clone()
                    })
                    .collect();
                if !changed {
                    node.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewArray {
                            element_type: element_type.clone(),
                            length: new_length,
                            extra_lengths: Arc::from(new_extra),
                            elements: Arc::from(new_elements),
                            raw_byte_elements: raw_byte_elements.clone(),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Await { expression } => {
                let new_expression = self.rewrite(expression, unconditional);
                if Arc::ptr_eq(&new_expression, expression) {
                    node.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Await {
                            expression: new_expression,
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    })
                }
            }
            _ => node.clone(),
        }
    }
}
