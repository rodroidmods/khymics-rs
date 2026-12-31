//! Port of `Khymics.Decompiler/Semantics/DelegateBeginInvoke.cs`.
//!
//! 在栈槽按单值分析之前，按运行时委托签名收回传给 `BeginInvoke` 的对象数组。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use super::runtime_operations::RuntimeOperation;
use khymics_core::model::TypeKey;

use super::delegate_types::{DelegateAsyncCall, IRuntimeDelegateLookup};
use super::frame_address_slot_folding::FrameAddressSlotFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_layout_helper::SemanticLayoutHelper;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

pub struct DelegateBeginInvoke;

impl DelegateBeginInvoke {
    pub fn recover_arguments(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        if method.is_static
            || method.method.name.as_ref() != "BeginInvoke"
            || method.parameters.len() < 2
        {
            return method;
        }
        let Some(runtime) = fields.and_then(|fields| fields.runtime_delegate_lookup()) else {
            return method;
        };
        if !runtime.is_runtime_delegate_method(&method.method) {
            return method;
        }

        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut visited: HashSet<i32> = HashSet::new();
        let mut steps: Vec<SemanticStatement> = Vec::new();
        let mut id = method.entry_block_id;
        while visited.insert(id)
            && let Some(block) = blocks.get(&id)
            && block.exception_successors.is_empty()
            && !block.statements.is_empty()
        {
            let last = block.statements.last().unwrap();
            steps.extend(block.statements[..block.statements.len() - 1].iter().cloned());
            if let SemanticStatementKind::Branch { target_block } = &last.kind {
                id = *target_block;
            } else {
                steps.push(last.clone());
                break;
            }
        }

        if visited.len() != blocks.len() || steps.len() < 2 {
            return method;
        }
        let invocation = steps[steps.len() - 2].clone();
        let exit = steps[steps.len() - 1].clone();
        let SemanticStatementKind::Assign { target, value } = &invocation.kind else {
            return method;
        };
        let SemanticExpressionKind::Local { id: result_id, .. } = &target.kind else {
            return method;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: call_name,
            arguments: call_arguments,
            operation: call_operation,
            ..
        } = &value.kind
        else {
            return method;
        };
        if !DelegateAsyncCall::matches_parts(
            *call_operation,
            call_name.as_ref(),
            "delegate_begin_invoke",
            "DelegateBeginInvoke",
        ) || call_arguments.len() != 4
        {
            return method;
        }
        let (
            SemanticExpressionKind::Parameter { index: -1, .. },
            buffer,
            SemanticExpressionKind::Parameter {
                index: callback_index,
                ..
            },
            SemanticExpressionKind::Parameter {
                index: state_index,
                ..
            },
        ) = (
            &call_arguments[0].kind,
            &call_arguments[1],
            &call_arguments[2].kind,
            &call_arguments[3].kind,
        )
        else {
            return method;
        };
        let SemanticStatementKind::Return {
            value: Some(returned),
        } = &exit.kind
        else {
            return method;
        };
        let SemanticExpressionKind::Local {
            id: returned_id, ..
        } = &returned.kind
        else {
            return method;
        };
        if returned_id != result_id {
            return method;
        }
        let Some(callback_param) = parameter_index(&method.parameters[method.parameters.len() - 2])
        else {
            return method;
        };
        let Some(state_param) = parameter_index(&method.parameters[method.parameters.len() - 1])
        else {
            return method;
        };
        if *callback_index != callback_param || *state_index != state_param {
            return method;
        }

        // 直线代码只允许读取已经到达的定义，避免把后面的赋值当成前面的槽值。
        let mut definitions: Definitions = IndexMap::new();
        let width = SemanticLayoutHelper::resolve_pointer_size(&method, fields);
        let width64 = i64::from(width);
        if width <= 0 {
            return method;
        }
        let all_definitions = SemanticDefinitions::collect(&method);
        let Some(start) = FrameAddressSlotFolding::frame_offset(buffer, &all_definitions, 0)
        else {
            return method;
        };
        let values_len = method.parameters.len() - 1;
        if start < i64::from(i32::MIN)
            || start > -(values_len as i64) * width64
            || start % width64 != 0
        {
            return method;
        }

        let mut consumed: HashSet<SemanticStatement> = HashSet::new();
        let mut box_slots: HashMap<i64, SemanticExpression> = HashMap::new();
        let mut values: Vec<Option<SemanticExpression>> = vec![None; values_len];
        let mut seen_zero_init = false;
        let mut evidence = buffer.evidence.clone();
        let loop_end = steps.len() - 2;
        for step in steps.iter().take(loop_end) {
            if let SemanticStatementKind::Assign {
                target,
                value: assign_value,
            } = &step.kind
                && let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind
            {
                let is_definition = FrameAddressSlotFolding::frame_offset(
                    assign_value,
                    &definitions,
                    0,
                )
                .is_some()
                    || matches!(
                        &assign_value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            operation: Some(RuntimeOperation::Box),
                            arguments,
                            ..
                        } if arguments.len() == 2
                            && matches!(
                                arguments[1].kind,
                                SemanticExpressionKind::Parameter { .. }
                            )
                    )
                    || matches!(
                        &assign_value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            operation: Some(RuntimeOperation::Box),
                            arguments,
                            ..
                        } if arguments.len() == 2
                            && FrameAddressSlotFolding::frame_offset(&arguments[1], &definitions, 0)
                                .is_some_and(|addr| box_slots.contains_key(&addr))
                    )
                    || matches!(
                        &assign_value.kind,
                        SemanticExpressionKind::Unary { operator, operand }
                            if operator.as_ref() == "box"
                                && matches!(operand.kind, SemanticExpressionKind::Parameter { .. })
                    )
                    || matches!(
                        &assign_value.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.starts_with("metadata.type:")
                    );
                if is_definition && local_id != result_id {
                    definitions
                        .entry(*local_id)
                        .or_insert_with(|| assign_value.clone());
                    continue;
                }
            }

            let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                ..
            } = &step.kind
            else {
                return method;
            };
            if !matches!(name.as_ref(), "store.unknown" | "store.compound")
                || !matches!(arguments.len(), 3 | 4)
            {
                return method;
            }
            let count = arguments.len() - 2;
            let frame_arg = &arguments[arguments.len() - 2];
            let offset_arg = &arguments[arguments.len() - 1];
            let Some(frame) = FrameAddressSlotFolding::frame_offset(frame_arg, &definitions, 0)
            else {
                return method;
            };
            let Some(offset) = SemanticConstants::try_int64(offset_arg) else {
                return method;
            };
            if offset < i64::from(i32::MIN)
                || offset > i64::from(i32::MAX)
                || frame < i64::from(i32::MIN)
                || frame > i64::from(i32::MAX)
            {
                return method;
            }
            let relative = frame + offset - start;
            if relative >= (values_len as i64) * width64
                && count == 1
                && *value_count == 1
                && let SemanticExpressionKind::Parameter { .. } = &arguments[0].kind
            {
                // 值类型装箱的源槽位在参数区外，保留给普通栈分析并记录供后续 Box 识别。
                box_slots.insert(frame + offset, arguments[0].clone());
                continue;
            }
            if relative < 0
                || relative % width64 != 0
                || relative / width64 + count as i64 > values_len as i64
                || *value_count != count as i32
                || *access_width != count as i32 * width
            {
                return method;
            }

            for lane in 0..count {
                let slot = (relative / width64) as usize + lane;
                let payload = &arguments[lane];
                if values[slot]
                    .as_ref()
                    .is_some_and(|existing| {
                        !matches!(existing.kind, SemanticExpressionKind::Constant { .. })
                    })
                {
                    return method;
                }
                if SemanticConstants::try_int64(payload) == Some(0) {
                    values[slot] = Some(payload.clone());
                    seen_zero_init = true;
                    continue;
                }

                let derefed = SemanticDefinitions::deref(
                    &Arc::new(payload.clone()),
                    &definitions,
                );
                let source: Option<SemanticExpression> = match &derefed.kind {
                    SemanticExpressionKind::Parameter { .. }
                        if matches!(
                            derefed.ty,
                            TypeConstraint::ManagedReference { .. }
                        ) =>
                    {
                        Some((*derefed).clone())
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        operation: Some(RuntimeOperation::Box),
                        arguments,
                        ..
                    } if arguments.len() == 2 => match &arguments[1].kind {
                        SemanticExpressionKind::Parameter { .. } => {
                            Some(arguments[1].clone())
                        }
                        _ => FrameAddressSlotFolding::frame_offset(
                            &arguments[1],
                            &definitions,
                            0,
                        )
                        .and_then(|box_addr| box_slots.get(&box_addr).cloned()),
                    },
                    SemanticExpressionKind::Unary { operator, operand }
                        if operator.as_ref() == "box" =>
                    {
                        match &operand.kind {
                            SemanticExpressionKind::Parameter { .. } => {
                                Some((**operand).clone())
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some(source) = source else {
                    return method;
                };
                let Some(source_index) = parameter_index(&source) else {
                    return method;
                };
                if slot == values_len - 1
                    || parameter_index(&method.parameters[slot]) != Some(source_index)
                {
                    return method;
                }
                values[slot] = Some(payload.clone());
            }
            consumed.insert(step.clone());
            evidence = evidence.union(&step.evidence);
        }

        let last_is_constant = values[values_len - 1]
            .as_ref()
            .is_some_and(|value| matches!(value.kind, SemanticExpressionKind::Constant { .. }));
        if (!last_is_constant && !seen_zero_init)
            || values[..values_len - 1].iter().any(|value| {
                value.is_none()
                    || value
                        .as_ref()
                        .is_some_and(|value| matches!(value.kind, SemanticExpressionKind::Constant { .. }))
            })
        {
            return method;
        }

        let element = TypeKey::new(
            SemanticLayoutHelper::core_lib_assembly(&method, fields),
            "System",
            "Object",
        );
        let null_value = SemanticExpression::constant(
            ConstValue::Null,
            TypeConstraint::ManagedReference {
                ty: Some(element.clone()),
                evidence: evidence.clone(),
            },
            evidence.clone(),
        );
        values[values_len - 1] = Some(null_value);
        let elements: Vec<SemanticExpression> = values
            .into_iter()
            .map(|value| value.unwrap())
            .collect();
        let mut array_type = element.clone();
        array_type.name = Arc::from("Object[]");
        let length = SemanticExpression::constant(
            ConstValue::I32(elements.len() as i32),
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        );
        let array = SemanticExpression {
            kind: SemanticExpressionKind::NewArray {
                element_type: element,
                length: Arc::new(length),
                extra_lengths: Arc::from(Vec::<SemanticExpression>::new()),
                elements: Arc::from(elements),
                raw_byte_elements: Arc::from(Vec::<u8>::new()),
            },
            ty: TypeConstraint::ManagedReference {
                ty: Some(array_type),
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        };

        let mut resolved = (**value).clone();
        if matches!(resolved.ty, TypeConstraint::Unknown { .. })
            && let TypeConstraint::ManagedReference {
                ty: Some(key), ..
            } = &method.return_type
            && key.namespace.as_ref() == "System"
            && key.name.as_ref() == "IAsyncResult"
            && TypeKey::is_core_lib_assembly(key.assembly.as_ref())
        {
            resolved.ty = method.return_type.clone();
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut resolved.kind
            && arguments.len() == 4
        {
            let mut replaced_args: Vec<SemanticExpression> = arguments.iter().cloned().collect();
            replaced_args[1] = array;
            *arguments = Arc::from(replaced_args);
        }
        let replaced_invocation = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: Arc::new(resolved),
            },
            evidence: invocation.evidence.clone(),
        };

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in method.blocks.iter() {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| !consumed.contains(*statement))
                .map(|statement| {
                    if *statement == invocation {
                        replaced_invocation.clone()
                    } else {
                        statement.clone()
                    }
                })
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
        SemanticReachability::keep_reachable(&method, &rewritten)
    }
}

fn parameter_index(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Parameter { index, .. } => Some(*index),
        _ => None,
    }
}
