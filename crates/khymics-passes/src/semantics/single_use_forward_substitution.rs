//! Port of `Khymics.Decompiler/Semantics/SingleUseForwardSubstitution.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::semantic_def_use::SemanticDefUse;
use super::semantic_substitution::SemanticSubstitution;

/// 把「只被用一次的局部」代入它的使用处（定义与使用紧邻、使用处是下一句求值序第一叶子；
/// 或纯寄存器地址计算跨语句代入）。
pub struct SingleUseForwardSubstitution;

impl SingleUseForwardSubstitution {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).0
    }
}

/// C# `ForwardSubstitutionResult`（公开 `apply` 保持既有签名，这里备内部计数）。
pub struct ForwardSubstitutionResult {
    pub method: SemanticMethod,
    pub substituted: i32,
}

pub fn apply_result(method: SemanticMethod) -> (SemanticMethod, i32) {
    let uses = count_local_uses(&method);
    // 快速前置判定：没有「只被用一次」的局部、方法里也没有 lambda 时，两处代入都
    // 不可能命中，直接原样返回，不再逐块重建整棵表达式树。
    if !uses.values().any(|&count| count == 1) && !contains_lambda(&method) {
        return (method, 0);
    }
    let mut substituted = 0i32;
    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.copy_metadata_from(&method, false);
    for block in &method.blocks {
        let with_lambdas = rewrite_lambdas(&block.statements, &mut substituted);
        let rewritten = rewrite(with_lambdas, &uses, &mut substituted);
        result.add_block(SemanticBlock::with_exception_successors(
            block.id,
            rewritten,
            block.exception_successors.clone(),
        ));
    }
    result.entry_block_id = method.entry_block_id;
    result.diagnostics.extend_from(&method.diagnostics);
    if substituted == 0 {
        // 扫描了但没有一处命中：返回原方法，避免把整棵重建出来的同构体传给下游。
        return (method, 0);
    }
    (result, substituted)
}

fn contains_lambda(method: &SemanticMethod) -> bool {
    use khymics_core::ir::SemanticExpressionWalk;
    method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
        .any(|node| matches!(&node.kind, SemanticExpressionKind::Lambda { .. }))
}

fn rewrite(
    mut output: Vec<SemanticStatement>,
    uses: &IndexMap<i32, i32>,
    substituted: &mut i32,
) -> Vec<SemanticStatement> {
    // 折出来的语句还要再当一次代入的源；每折一次退回去重看前一对。
    let mut index: i32 = 0;
    while index + 1 < output.len() as i32 {
        let i = index as usize;
        let folded = match &output[i].kind {
            SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if uses.get(id).copied().unwrap_or(0) == 1) =>
            {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    unreachable!()
                };
                if is_void_result(value) {
                    None
                } else {
                    SemanticSubstitution::try_leftmost_statement(&output[i + 1], *id, value, false)
                }
            }
            _ => None,
        };
        match folded {
            Some(next) => {
                output[i + 1] = next;
                output.remove(i);
                *substituted += 1;
                // C#: `index -= 2; index = Math.Max(index, -1)` inside a `for`
                // loop whose `index++` then lands on max(i-1, 0) — this manual
                // loop has no post-increment on this path, so step back one pair
                // directly (floor 0) instead of emulating the pre-increment -1.
                index -= 1;
                if index < 0 {
                    index = 0;
                }
            }
            None => index += 1,
        }
    }
    forward_register_addresses(&mut output, uses, substituted);
    output
}

/// 只由寄存器算出来的地址跨语句代入：只用一次、中间没改写它提到的局部才行。
fn forward_register_addresses(
    output: &mut Vec<SemanticStatement>,
    uses: &IndexMap<i32, i32>,
    substituted: &mut i32,
) {
    let mut index = 0usize;
    while index < output.len() {
        let matched = match &output[index].kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(
                    target.ty,
                    TypeConstraint::Integer { .. }
                        | TypeConstraint::Unknown { .. }
                        | TypeConstraint::NativePointer { .. }
                ) =>
            {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    index += 1;
                    continue;
                };
                if uses.get(id).copied().unwrap_or(0) != 1 {
                    index += 1;
                    continue;
                }
                register_address_base(value)
                    .filter(|basis| basis != id)
                    .map(|basis| (*id, basis, value.clone()))
            }
            _ => {
                index += 1;
                continue;
            }
        };
        let Some((id, basis, address)) = matched else {
            index += 1;
            continue;
        };
        let mut at = index + 1;
        let mut moved = false;
        while at < output.len() {
            let (reads, defines) = SemanticDefUse::effect_statement(&output[at]);
            let mentioned = {
                use khymics_core::ir::SemanticExpressionWalk;
                SemanticExpressionWalk::roots(&output[at])
                    .iter()
                    .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                    .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id: other, .. } if *other == id))
            };
            if mentioned {
                let assigns_it = matches!(&output[at].kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: written, .. } if *written == id));
                if reads.contains(&id) && !defines.contains(&id) && !assigns_it {
                    output[at] = SemanticExpressionMap::map_statement(
                        &output[at],
                        &|node: Arc<SemanticExpression>| {
                            if matches!(&node.kind, SemanticExpressionKind::Local { id: other, .. } if *other == id)
                            {
                                address.clone()
                            } else {
                                node
                            }
                        },
                    );
                    output.remove(index);
                    *substituted += 1;
                    moved = true;
                }
                break;
            }
            if defines.contains(&basis)
                || matches!(&output[at].kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: reassigned, .. } if *reassigned == basis))
            {
                break;
            }
            at += 1;
        }
        if !moved {
            index += 1;
        }
    }
}

/// `局部 ± 常数`（或 `常数 + 局部`）里的那颗局部。
fn register_address_base(value: &Arc<SemanticExpression>) -> Option<i32> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "-") {
        return None;
    }
    let is_number_const = |expr: &SemanticExpression| {
        matches!(&expr.kind, SemanticExpressionKind::Constant { value, .. }
            if !matches!(value, khymics_core::ir::ConstValue::Null | khymics_core::ir::ConstValue::F32(_) | khymics_core::ir::ConstValue::F64(_) | khymics_core::ir::ConstValue::Str(_) | khymics_core::ir::ConstValue::Bool(_)))
    };
    if let SemanticExpressionKind::Local { id, .. } = &left.kind
        && is_number_const(right)
    {
        Some(*id)
    } else if operator.as_ref() == "+"
        && is_number_const(left)
        && let SemanticExpressionKind::Local { id, .. } = &right.kind
    {
        Some(*id)
    } else {
        None
    }
}

fn rewrite_lambdas(
    statements: &[SemanticStatement],
    substituted: &mut i32,
) -> Vec<SemanticStatement> {
    statements
        .iter()
        .map(|statement| rewrite_lambda_statement(statement, substituted))
        .collect()
}

fn rewrite_lambda_statement(
    statement: &SemanticStatement,
    substituted: &mut i32,
) -> SemanticStatement {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: rewrite_lambda_expression(value, substituted),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Expression { value } => SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: rewrite_lambda_expression(value, substituted),
            },
            evidence: statement.evidence.clone(),
        },
        SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(rewrite_lambda_expression(value, substituted)),
            },
            evidence: statement.evidence.clone(),
        },
        _ => statement.clone(),
    }
}

fn rewrite_lambda_expression(
    expression: &Arc<SemanticExpression>,
    substituted: &mut i32,
) -> Arc<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Lambda {
            delegate_type,
            parameters,
            body,
            graph,
            type_parameters,
            structured_body,
        } => {
            // 每个 lambda 体单独计数、单独代入（计数按外层编号会把两个 lambda 的一次使用算成两次）。
            let mut uses: IndexMap<i32, i32> = IndexMap::new();
            for statement in body.iter() {
                SemanticSubstitution::count_uses_statement(statement, &mut uses);
            }
            let nested = rewrite_lambdas(body, substituted);
            let rewritten = rewrite(nested, &uses, substituted);
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Lambda {
                    delegate_type: delegate_type.clone(),
                    parameters: parameters.clone(),
                    body: Arc::from(rewritten),
                    graph: graph.clone(),
                    type_parameters: type_parameters.clone(),
                    structured_body: structured_body.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ))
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
            let rewritten_receiver = receiver
                .as_ref()
                .map(|r| rewrite_lambda_expression(r, substituted));
            let receiver_changed = receiver
                .as_ref()
                .zip(rewritten_receiver.as_ref())
                .is_some_and(|(old, new)| !Arc::ptr_eq(old, new));
            let rewritten_arguments = rewrite_args(arguments, substituted);
            if !receiver_changed && Arc::ptr_eq(arguments, &rewritten_arguments) {
                // 子树里没有 lambda 被改写：保留原节点，不重建整棵表达式。
                return expression.clone();
            }
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: rewritten_receiver,
                    arguments: rewritten_arguments,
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ))
        }
        SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } => {
            let rewritten_arguments = rewrite_args(arguments, substituted);
            if Arc::ptr_eq(arguments, &rewritten_arguments) {
                return expression.clone();
            }
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: rewritten_arguments,
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ))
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
            let rewritten_arguments = rewrite_args(arguments, substituted);
            if Arc::ptr_eq(arguments, &rewritten_arguments) {
                return expression.clone();
            }
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: rewritten_arguments,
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
                expression.ty.clone(),
                expression.evidence.clone(),
            ))
        }
        _ => expression.clone(),
    }
}

fn rewrite_args(
    arguments: &Arc<[SemanticExpression]>,
    substituted: &mut i32,
) -> Arc<[SemanticExpression]> {
    let mut changed = false;
    let rewritten: Vec<SemanticExpression> = arguments
        .iter()
        .map(|argument| {
            let original = Arc::new(argument.clone());
            let next = rewrite_lambda_expression(&original, substituted);
            if Arc::ptr_eq(&next, &original) {
                argument.clone()
            } else {
                changed = true;
                (*next).clone()
            }
        })
        .collect();
    if changed {
        Arc::from(rewritten)
    } else {
        arguments.clone()
    }
}

fn count_local_uses(method: &SemanticMethod) -> IndexMap<i32, i32> {
    let mut uses: IndexMap<i32, i32> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            SemanticSubstitution::count_uses_statement(statement, &mut uses);
        }
    }
    uses
}

/// void 方法的「返回值」只是 caller-saved 寄存器的残值，代入会粘成假的链式调用。
fn is_void_result(value: &SemanticExpression) -> bool {
    matches!(&value.ty, TypeConstraint::ManagedValue { ty, .. }
        if ty.name.as_ref() == "Void"
            && (ty.namespace.as_ref() == "System" || ty.namespace.is_empty()))
        && matches!(value.kind, SemanticExpressionKind::Call { .. })
}

#[allow(dead_code)]
fn _indexset_marker(_: &IndexSet<i32>) {}
