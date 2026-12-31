//! Port of `Khymics.Decompiler/Semantics/OriginOutgoingArgumentLanding.cs`.
//!
//! 栈传实参的占位（`stack.argument(位移, 宽度)`）按来源引擎的事实填上，限调用时 sp 已经被挪到运行期栈块之下的情形。
//!
//! NOTE(port): `StackArgumentBinding.IsPlaceholder/HasPendingStackArguments`（F2）尚未落地其
//! 占位 API（`stack_argument_binding.rs` 现为 deferred stub），本地镜像 `is_placeholder` /
//! `has_pending_stack_arguments` 按 StackArgumentBinding.cs 的 Placeholder 形状实现。
//! `AccessPathFolding.WithBlocks`（F1 未落地）本地镜像 `with_blocks`。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::access_path_folding::AccessPathFolding;
use super::origin_frame_nodes::OriginFrameNodes;
use super::origin_semantic_frame::OriginSemanticFrame;
use super::semantic_constants::SemanticConstants;
use crate::analysis::origins::frame_contents::OutgoingStore;
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::specialization::runtime_specializer::operation_match_key;

pub struct OriginOutgoingArgumentLanding;

impl OriginOutgoingArgumentLanding {
    pub fn apply(method: SemanticMethod) -> (SemanticMethod, i32) {
        let Some(facts) = OriginScope::current() else {
            return (method, 0);
        };
        let Some(types) = OriginScope::current_types() else {
            return (method, 0);
        };
        let mut has_candidate = false;
        'scan: for block in &method.blocks {
            for statement in block.statements.iter() {
                if SemanticExpressionWalk::any_statement(statement, &mut |node| {
                    Self::is_pending(node) || Self::is_full_gpr_unknown_call(node)
                }) {
                    has_candidate = true;
                    break 'scan;
                }
            }
        }
        if !has_candidate {
            return (method, 0);
        }

        let frame = OriginSemanticFrame::for_frame(&facts, &types, &method);
        let trace = crate::cached_env!("IL2CPP_TRACE_ORIGINS") == Some("1");
        let mut landed = 0;
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut removed: IndexSet<usize> = IndexSet::new();
            let mut changed = false;
            for index in 0..statements.len() {
                // 目标未定型的调用没有 stack.argument 占位，但出参区里紧挨着调用压下去的值仍由来源引擎精确标出。
                if Self::try_land_unknown_call(
                    &mut statements,
                    index,
                    &facts,
                    &frame,
                    &mut removed,
                    &method.method.name,
                    trace,
                ) {
                    changed = true;
                    landed += 1;
                    continue;
                }

                let mut pending_call: Option<Arc<SemanticExpression>> = None;
                SemanticExpressionWalk::for_each_statement(&statements[index], &mut |node| {
                    if pending_call.is_none() && Self::is_pending(node) {
                        pending_call = Some(Arc::new(node.clone()));
                    }
                });
                let Some(call) = pending_call else {
                    continue;
                };
                if !matches!(call.kind, SemanticExpressionKind::Call { .. }) {
                    continue;
                }
                let operations = facts.calls_in(&call.evidence);
                if operations.len() != 1 {
                    continue;
                }
                let operation = &operations[0];
                let Some(stores) = frame.outgoing_stores_below_blocks(operation) else {
                    continue;
                };
                if stores.is_empty() {
                    continue;
                }

                // 每条存储指令对回它在这一块里、这次调用之前的那一句。
                let written = Self::written_map(&statements, index, &facts, &stores);

                let SemanticExpressionKind::Call {
                    arguments,
                    runtime_method_stack_offset,
                    hidden_method_info,
                    ..
                } = &call.kind
                else {
                    continue;
                };
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                let mut used: Vec<OutgoingStore> = Vec::new();
                let mut declared: i64 = 0;
                let mut complete = true;
                for position in 0..new_arguments.len() {
                    let Some((offset, size, tail_call)) =
                        Self::is_placeholder(&new_arguments[position])
                    else {
                        continue;
                    };
                    declared = declared.max(i64::from(offset) + i64::from(size));
                    let hit = stores
                        .iter()
                        .find(|item| item.offset == i64::from(offset) && item.width == size);
                    let Some(hit) = hit else {
                        complete = false;
                        break;
                    };
                    let Some(at) = written.get(&operation_match_key(&hit.store)) else {
                        complete = false;
                        break;
                    };
                    let Some(value) = Self::value_of(&statements[*at], hit.lane) else {
                        complete = false;
                        break;
                    };
                    if tail_call {
                        complete = false;
                        break;
                    }
                    new_arguments[position] = value;
                    used.push(hit.clone());
                }

                if !complete || used.is_empty() {
                    if trace {
                        eprintln!(
                            "[origin-outgoing?] {} {} 0x{:X} 出参区 {} 对不上占位",
                            method.method.name,
                            call_display_name(&call),
                            operation.address,
                            stores
                                .iter()
                                .map(|item| format!("+{}:{}", item.offset, item.width))
                                .collect::<Vec<_>>()
                                .join(",")
                        );
                    }
                    continue;
                }

                let mut replacement = with_call_arguments(&call, new_arguments);
                // 隐藏的 MethodInfo* 说的是这次调用的实例：写进那一格的值先挂在调用上。
                if hidden_method_info.is_none()
                    && let Some(passed_at) = runtime_method_stack_offset
                    && let Some(method_cell) = stores
                        .iter()
                        .find(|item| item.offset == *passed_at && item.width == 8)
                    && let Some(method_at) = written.get(&operation_match_key(&method_cell.store))
                    && let Some(runtime_method) =
                        Self::value_of(&statements[*method_at], method_cell.lane)
                {
                    replacement = with_hidden_method_info(&replacement, runtime_method);
                }

                let original_call = call.clone();
                statements[index] = SemanticExpressionRewrite::statement(
                    &statements[index],
                    &|node: Arc<SemanticExpression>| {
                        if Arc::ptr_eq(&node, &original_call) {
                            replacement.clone()
                        } else {
                            node
                        }
                    },
                    true,
                );
                changed = true;
                // 用掉的写，和签名之后只为这次调用摆的隐藏实参：整句的每一路都归这次调用的才删。
                for (store_key, at) in &written {
                    let covering: Vec<&OutgoingStore> = stores
                        .iter()
                        .filter(|item| &operation_match_key(&item.store) == store_key)
                        .collect();
                    if covering.iter().all(|item| {
                        used.iter().any(|u| same_store(u, item)) || item.offset >= declared
                    }) {
                        removed.insert(*at);
                    }
                }

                landed += 1;
                if trace {
                    eprintln!(
                        "[origin-outgoing] {} {} 0x{:X} 栈传实参 {} 个，去掉写 {} 句",
                        method.method.name,
                        call_display_name(&call),
                        operation.address,
                        used.len(),
                        written.values().filter(|at| removed.contains(*at)).count()
                    );
                }
            }

            if !changed {
                blocks.push(block.clone());
            } else {
                blocks.push(SemanticBlock {
                    id: block.id,
                    statements: Arc::from(
                        statements
                            .into_iter()
                            .enumerate()
                            .filter(|(index, _)| !removed.contains(index))
                            .map(|(_, statement)| statement)
                            .collect::<Vec<_>>(),
                    ),
                    exception_successors: block.exception_successors.clone(),
                });
            }
        }

        if landed == 0 {
            (method, 0)
        } else {
            (AccessPathFolding::with_blocks(&method, blocks), landed)
        }
    }

    fn written_map(
        statements: &[SemanticStatement],
        index: usize,
        facts: &crate::analysis::origins::origin_analysis::OriginFacts,
        stores: &[OutgoingStore],
    ) -> IndexMap<crate::analysis::specialization::runtime_specializer::OperationMatchKey, usize>
    {
        let store_keys: IndexSet<_> = stores
            .iter()
            .map(|item| operation_match_key(&item.store))
            .collect();
        let mut written = IndexMap::new();
        for earlier in (0..index).rev() {
            if let Some(store) = OriginFrameNodes::store_operation(facts, &statements[earlier]) {
                let key = operation_match_key(&store);
                if store_keys.contains(&key) {
                    written.entry(key).or_insert(earlier);
                }
            }
        }
        written
    }

    /// 还带着栈传实参占位的调用。
    fn is_pending(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Call { arguments, .. }
            if arguments.iter().any(|arg| Self::is_placeholder(arg).is_some()))
    }

    /// 占满 8 个整型实参寄存器的未定名调用：多余实参（含共享泛型的隐藏 MethodInfo*）按 AAPCS64 走栈。
    /// NOTE(port): C# 的 `Operation: null` 条件在 Rust core 里没有对应字段（RuntimeIntrinsic
    /// 的 operation 未落地），只剩名字与实参个数。
    fn is_full_gpr_unknown_call(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        let min = 8 + if name.as_ref() == "call.indirect" {
            1
        } else {
            0
        };
        matches!(name.as_ref(), "call.unknown" | "call.indirect") && arguments.len() >= min
    }

    #[allow(clippy::too_many_arguments)]
    fn try_land_unknown_call(
        statements: &mut Vec<SemanticStatement>,
        index: usize,
        facts: &crate::analysis::origins::origin_analysis::OriginFacts,
        frame: &crate::analysis::origins::frame_contents::FrameContents<'static>,
        removed: &mut IndexSet<usize>,
        method_name: &Arc<str>,
        trace: bool,
    ) -> bool {
        let statement = statements[index].clone();
        let call = match &statement.kind {
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) =>
            {
                value.clone()
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) =>
            {
                value.clone()
            }
            _ => return false,
        };
        if !Self::is_full_gpr_unknown_call(&call) {
            return false;
        }
        let operations = facts.calls_in(&call.evidence);
        if operations.len() != 1 {
            return false;
        }
        let operation = &operations[0];
        let Some(stores) = frame.outgoing_stores_below_blocks(operation) else {
            return false;
        };
        if stores.is_empty() {
            return false;
        }

        let written = Self::written_map(statements, index, facts, &stores);

        let mut tail: Vec<SemanticExpression> = Vec::new();
        let mut used: Vec<OutgoingStore> = Vec::new();
        let mut offset: i64 = 0;
        loop {
            let hit = stores
                .iter()
                .find(|item| item.offset == offset && item.width == 8);
            let Some(hit) = hit else { break };
            let Some(at) = written.get(&operation_match_key(&hit.store)) else {
                break;
            };
            let Some(value) = Self::value_of(&statements[*at], hit.lane) else {
                break;
            };
            tail.push(value);
            used.push(hit.clone());
            offset += 8;
        }
        if tail.is_empty() {
            return false;
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            argument_registers,
            ..
        } = &call.kind
        else {
            return false;
        };
        let mut insert_at = 8usize;
        if !argument_registers.is_empty() && argument_registers.len() == arguments.len() {
            let mut last_gpr: i32 = -1;
            for (i, register) in argument_registers.iter().enumerate() {
                let bytes = register.as_bytes();
                if bytes.len() == 2
                    && matches!(bytes[0], b'x' | b'w')
                    && (b'0'..=b'7').contains(&bytes[1])
                {
                    last_gpr = i as i32;
                }
            }
            if last_gpr < 7 {
                return false;
            }
            insert_at = last_gpr as usize + 1;
        }

        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
        for (i, value) in tail.iter().enumerate() {
            new_arguments.insert(insert_at + i, value.clone());
        }
        let mut new_registers: Vec<Arc<str>> = argument_registers.to_vec();
        if !new_registers.is_empty() && new_registers.len() == arguments.len() {
            for i in (0..tail.len()).rev() {
                new_registers.insert(
                    insert_at + i,
                    Arc::from(format!("stack+{}", i * 8).as_str()),
                );
            }
        }

        let replacement = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.clone(),
                    _ => unreachable!(),
                },
                arguments: Arc::from(new_arguments),
                access: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { access, .. } => access.clone(),
                    _ => unreachable!(),
                },
                is_slot_address: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        is_slot_address, ..
                    } => *is_slot_address,
                    _ => unreachable!(),
                },
                access_width: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
                    _ => unreachable!(),
                },
                structure_return: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        structure_return, ..
                    } => structure_return.clone(),
                    _ => unreachable!(),
                },
                calls_resolved_method: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        calls_resolved_method,
                        ..
                    } => *calls_resolved_method,
                    _ => unreachable!(),
                },
                float_registers: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        float_registers, ..
                    } => float_registers.clone(),
                    _ => unreachable!(),
                },
                argument_registers: Arc::from(new_registers),
                usage_method: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { usage_method, .. } => {
                        usage_method.clone()
                    }
                    _ => unreachable!(),
                },
                usage_field: match &call.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { usage_field, .. } => {
                        usage_field.clone()
                    }
                    _ => unreachable!(),
                },
            },
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        });

        statements[index] = SemanticStatement {
            kind: match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: replacement,
                },
                _ => SemanticStatementKind::Expression { value: replacement },
            },
            evidence: statement.evidence.clone(),
        };
        for (store_key, at) in &written {
            if stores
                .iter()
                .filter(|item| &operation_match_key(&item.store) == store_key)
                .all(|item| used.iter().any(|u| same_store(u, item)))
            {
                removed.insert(*at);
            }
        }

        if trace {
            eprintln!(
                "[origin-outgoing-unknown] {} 0x{:X} 挂上栈传实参 {} 个，去掉写 {} 句",
                method_name,
                operation.address,
                tail.len(),
                written.values().filter(|at| removed.contains(*at)).count()
            );
        }
        true
    }

    /// 这句写的第 `lane` 路写下去的值（降层记了值的个数的才认）。
    fn value_of(statement: &SemanticStatement, lane: i32) -> Option<SemanticExpression> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        let values = statement.known_address_start()?;
        if lane < 0 || lane as usize >= values as usize || lane as usize >= arguments.len() {
            return None;
        }
        Some(arguments[lane as usize].clone())
    }

    /// NOTE(port): `StackArgumentBinding.IsPlaceholder` 本地镜像（`stack.argument` 占位形状）。
    fn is_placeholder(expression: &SemanticExpression) -> Option<(i32, i32, bool)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "stack.argument" || !(2..=4).contains(&arguments.len()) {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[0])?;
        let size = SemanticConstants::try_int64(&arguments[1])?;
        let tail_call = arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[2]).is_some_and(|tail| tail != 0);
        Some((offset as i32, size as i32, tail_call))
    }
}

fn same_store(left: &OutgoingStore, right: &OutgoingStore) -> bool {
    left.offset == right.offset
        && left.width == right.width
        && left.lane == right.lane
        && operation_match_key(&left.store) == operation_match_key(&right.store)
}

fn call_display_name(call: &SemanticExpression) -> String {
    match &call.kind {
        SemanticExpressionKind::Call { display_name, .. } => display_name.to_string(),
        _ => String::new(),
    }
}

fn with_call_arguments(
    call: &Arc<SemanticExpression>,
    arguments: Vec<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        receiver,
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
    } = &call.kind
    else {
        return call.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: method.clone(),
            display_name: display_name.clone(),
            receiver: receiver.clone(),
            arguments: Arc::from(arguments),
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
        ty: call.ty.clone(),
        evidence: call.evidence.clone(),
    })
}

fn with_hidden_method_info(
    call: &Arc<SemanticExpression>,
    hidden: SemanticExpression,
) -> Arc<SemanticExpression> {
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
        runtime_method_stack_offset,
        generic_arguments_proven,
        instance_value_return,
        usage_instance,
        receiver_read,
        limited_argument,
        is_fully_shared_callee,
        shared_generic_pointer_param_mask,
        ..
    } = &call.kind
    else {
        return call.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: method.clone(),
            display_name: display_name.clone(),
            receiver: receiver.clone(),
            arguments: arguments.clone(),
            dispatch: *dispatch,
            parameter_types: parameter_types.clone(),
            structure_return: structure_return.clone(),
            inlined_accessor: *inlined_accessor,
            inlined_field: inlined_field.clone(),
            hidden_method_info: Some(Arc::new(hidden)),
            runtime_method_stack_offset: *runtime_method_stack_offset,
            generic_arguments_proven: *generic_arguments_proven,
            instance_value_return: instance_value_return.clone(),
            usage_instance: usage_instance.clone(),
            receiver_read: *receiver_read,
            limited_argument: *limited_argument,
            is_fully_shared_callee: *is_fully_shared_callee,
            shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
        },
        ty: call.ty.clone(),
        evidence: call.evidence.clone(),
    })
}
