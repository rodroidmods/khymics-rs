//! Port of `Khymics.Decompiler/Semantics/DelegateEndInvoke.cs`.
//!
//! `EndInvoke` 取回装箱的返回值后逐分量装入浮点返回寄存器；保留原始取回调用。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, MemoryRegion, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use super::runtime_operations::RuntimeOperation;
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use super::delegate_types::DelegateAsyncCall;
use super::semantic_constants::SemanticConstants;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct DelegateEndInvoke;

struct EndPattern {
    fetch: Option<SemanticStatement>,
    unbox: SemanticStatement,
    unbox_value: SemanticExpression,
    ret: SemanticStatement,
    end: SemanticExpression,
    source_index: i32,
    out_args: SemanticExpression,
    payload_id: i32,
    packed: SemanticExpression,
    boxed_local: Option<SemanticExpression>,
    lane_assign_start: usize,
}

impl DelegateEndInvoke {
    pub fn fold_unbox(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        if method.is_static
            || method.method.name.as_ref() != "EndInvoke"
            || method.parameters.len() != 1
        {
            return method;
        }
        let Some(runtime) = fields.and_then(|fields| fields.runtime_delegate_lookup()) else {
            return method;
        };
        if !runtime.is_runtime_delegate_method(&method.method) {
            return method;
        }
        let Some(linear) = flatten_linear_blocks(&method) else {
            return method;
        };
        let Some(result_index) = parameter_index(&method.parameters[0]) else {
            return method;
        };

        if let TypeConstraint::ManagedValue { ty, .. } = &method.return_type
            && ty.namespace.as_ref() == "System"
            && ty.name.as_ref() == "Void"
            && linear.len() == 2
        {
            let SemanticStatementKind::Expression { value } = &linear[0].kind else {
                return method;
            };
            let SemanticStatementKind::Return { value: None } = &linear[1].kind else {
                return method;
            };
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                operation,
                ..
            } = &value.kind
            else {
                return method;
            };
            if !DelegateAsyncCall::matches_parts(
                *operation,
                name.as_ref(),
                "delegate_end_invoke",
                "DelegateEndInvoke",
            ) || arguments.len() != 2
            {
                return method;
            }
            let SemanticExpressionKind::Parameter {
                index: input_index,
                ..
            } = &arguments[0].kind
            else {
                return method;
            };
            if *input_index != result_index || !is_null_pointer(&arguments[1]) {
                return method;
            }
            let resolved = resolve_end_invoke(value);
            if resolved == **value && method.blocks.len() == 1 {
                return method;
            }
            let updated = SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(resolved),
                },
                evidence: linear[0].evidence.clone(),
            };
            let replacement = SemanticBlock {
                id: method.entry_block_id,
                statements: Arc::from(vec![updated, linear[1].clone()]),
                exception_successors: Arc::from(Vec::<i32>::new()),
            };
            let mut updated_method = method;
            updated_method.blocks = vec![replacement];
            return updated_method;
        }

        let TypeConstraint::ManagedValue { ty: returned_ty, .. } = &method.return_type else {
            return method;
        };
        let Some(fields) = fields else {
            return method;
        };
        let Some(hfa) = fields.try_classify_value_type_return(&method.return_type) else {
            return method;
        };
        if !hfa.is_homogeneous_floating_aggregate() || hfa.homogeneous_element_count < 2 {
            return method;
        }
        let Some(pattern) = match_end_pattern(&linear) else {
            return method;
        };
        if pattern.source_index != result_index
            || !is_null_pointer(&pattern.out_args)
        {
            return method;
        }
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments: packed_args,
            members,
            collection_items,
            ..
        } = &pattern.packed.kind
        else {
            return method;
        };
        if !TypeKey::same_definition(object_type, returned_ty)
            || (!object_type.assembly.is_empty()
                && !returned_ty.assembly.is_empty()
                && object_type.assembly != returned_ty.assembly)
            || packed_args.len() as i32 != hfa.homogeneous_element_count
            || !members.is_empty()
            || !collection_items.is_empty()
        {
            return method;
        }

        let mut lane_locals: HashMap<i32, SemanticExpression> = HashMap::new();
        for statement in linear
            .iter()
            .take(linear.len() - 1)
            .skip(pattern.lane_assign_start)
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return method;
            };
            let SemanticExpressionKind::Local { id: lane_loc, .. } = &target.kind else {
                return method;
            };
            if *lane_loc == pattern.payload_id
                || pattern
                    .boxed_local
                    .as_ref()
                    .is_some_and(|boxed| {
                        matches!(&boxed.kind, SemanticExpressionKind::Local { id, .. } if id == lane_loc)
                    })
                || lane_locals.contains_key(lane_loc)
            {
                return method;
            }
            lane_locals.insert(*lane_loc, (**value).clone());
        }

        let bytes = match hfa.homogeneous_element_kind {
            Some(Aapcs64TypeKind::Float32) => 4,
            Some(Aapcs64TypeKind::Float64) => 8,
            _ => 0,
        };
        if bytes == 0 || hfa.size != bytes * packed_args.len() as i32 {
            return method;
        }

        let mut used_lane_locals: HashSet<i32> = HashSet::new();
        let mut evidence = pattern
            .packed
            .evidence
            .union(&pattern.unbox.evidence)
            .union(&pattern.unbox_value.evidence);
        for (index, original) in packed_args.iter().enumerate() {
            let mut raw = original.clone();
            loop {
                match &raw.kind {
                    SemanticExpressionKind::Unary { operator, operand }
                        if !matches!(
                            operator.as_ref(),
                            "!" | "~" | "-" | "not" | "as" | "throw"
                        ) =>
                    {
                        raw = (**operand).clone();
                        continue;
                    }
                    SemanticExpressionKind::Local { id, .. }
                        if lane_locals.contains_key(id) =>
                    {
                        used_lane_locals.insert(*id);
                        raw = lane_locals.get(id).unwrap().clone();
                        continue;
                    }
                    _ => {}
                }
                break;
            }
            let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments: load_args,
                access_width,
                ..
            } = &raw.kind
            else {
                return method;
            };
            if name.as_ref() != "load.unknown" || !(1..=2).contains(&load_args.len()) {
                return method;
            }
            let SemanticExpressionKind::Local {
                id: pointer_id, ..
            } = &load_args[0].kind
            else {
                return method;
            };
            if *pointer_id != pattern.payload_id
                || (*access_width != 0 && *access_width != bytes)
            {
                return method;
            }
            let offset = if load_args.len() == 2 {
                match SemanticConstants::try_int64(&load_args[1]) {
                    Some(offset) => offset,
                    None => return method,
                }
            } else {
                0
            };
            if offset != i64::from(index as i32 * bytes) {
                return method;
            }
            evidence = evidence.union(&raw.evidence);
        }
        if used_lane_locals.len() != lane_locals.len() {
            return method;
        }

        let helper = resolve_end_invoke(&pattern.end);
        let out_statements: Vec<SemanticStatement> = if let Some(fetch) = &pattern.fetch {
            let Some(boxed_local) = &pattern.boxed_local else {
                return method;
            };
            let cast = SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(boxed_local.clone()),
                },
                ty: method.return_type.clone(),
                evidence: evidence.clone(),
            };
            let SemanticStatementKind::Assign { target, value } = &fetch.kind else {
                return method;
            };
            let updated_value = if helper != pattern.end {
                Arc::new(helper)
            } else {
                value.clone()
            };
            let updated_fetch = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: updated_value,
                },
                evidence: fetch.evidence.clone(),
            };
            vec![updated_fetch, return_statement(&pattern.ret, cast)]
        } else {
            let cast = SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(helper),
                },
                ty: method.return_type.clone(),
                evidence: evidence.clone(),
            };
            vec![return_statement(&pattern.ret, cast)]
        };
        let replacement = SemanticBlock {
            id: method.entry_block_id,
            statements: Arc::from(out_statements),
            exception_successors: Arc::from(Vec::<i32>::new()),
        };
        let mut updated_method = method;
        updated_method.blocks = vec![replacement];
        updated_method
    }
}

fn flatten_linear_blocks(method: &SemanticMethod) -> Option<Vec<SemanticStatement>> {
    if method.blocks.is_empty()
        || method
            .blocks
            .iter()
            .any(|block| !block.exception_successors.is_empty())
    {
        return None;
    }
    let by_id: IndexMap<i32, &SemanticBlock> = method
        .blocks
        .iter()
        .map(|block| (block.id, block))
        .collect();
    let mut visited: HashSet<i32> = HashSet::new();
    let mut flattened: Vec<SemanticStatement> = Vec::new();
    let mut current = method.entry_block_id;
    while visited.insert(current)
        && let Some(block) = by_id.get(&current)
    {
        if block.statements.is_empty() {
            return None;
        }
        let last = block.statements.last().unwrap();
        if let SemanticStatementKind::Branch { target_block } = &last.kind {
            flattened.extend(
                block.statements[..block.statements.len() - 1]
                    .iter()
                    .cloned(),
            );
            current = *target_block;
            continue;
        }
        flattened.extend(block.statements.iter().cloned());
        return if visited.len() == method.blocks.len() {
            Some(flattened)
        } else {
            None
        };
    }
    None
}

fn match_end_pattern(linear: &[SemanticStatement]) -> Option<EndPattern> {
    if linear.len() >= 3
        && let SemanticStatementKind::Assign {
            target: boxed_target,
            value: fetch_value,
        } = &linear[0].kind
        && let SemanticExpressionKind::Local {
            id: boxed_id, ..
        } = &boxed_target.kind
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name: end_name,
            arguments: end_args,
            operation: end_operation,
            ..
        } = &fetch_value.kind
        && DelegateAsyncCall::matches_parts(
            *end_operation,
            end_name.as_ref(),
            "delegate_end_invoke",
            "DelegateEndInvoke",
        )
        && end_args.len() == 2
        && let SemanticExpressionKind::Parameter {
            index: source_index,
            ..
        } = &end_args[0].kind
        && let SemanticStatementKind::Assign {
            target: payload_target,
            value: unbox_value,
        } = &linear[1].kind
        && let SemanticExpressionKind::Local {
            id: payload_id, ..
        } = &payload_target.kind
        && let SemanticExpressionKind::RuntimeIntrinsic {
            operation: Some(RuntimeOperation::Unbox),
            arguments: unbox_args,
            ..
        } = &unbox_value.kind
        && unbox_args.len() == 1
        && let SemanticExpressionKind::Local {
            id: unboxed_id, ..
        } = &unbox_args[0].kind
        && let SemanticStatementKind::Return {
            value: Some(packed_value),
        } = &linear[linear.len() - 1].kind
        && matches!(packed_value.kind, SemanticExpressionKind::NewObject { .. })
    {
        if unboxed_id != boxed_id || payload_id == boxed_id {
            return None;
        }
        return Some(EndPattern {
            fetch: Some(linear[0].clone()),
            unbox: linear[1].clone(),
            unbox_value: (**unbox_value).clone(),
            ret: linear[linear.len() - 1].clone(),
            end: (**fetch_value).clone(),
            source_index: *source_index,
            out_args: end_args[1].clone(),
            payload_id: *payload_id,
            packed: (**packed_value).clone(),
            boxed_local: Some((**boxed_target).clone()),
            lane_assign_start: 2,
        });
    }

    if linear.len() >= 2
        && let SemanticStatementKind::Assign {
            target: payload_target,
            value: unbox_value,
        } = &linear[0].kind
        && let SemanticExpressionKind::Local {
            id: payload_id, ..
        } = &payload_target.kind
        && let SemanticExpressionKind::RuntimeIntrinsic {
            operation: Some(RuntimeOperation::Unbox),
            arguments: unbox_args,
            ..
        } = &unbox_value.kind
        && unbox_args.len() == 1
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name: end_name,
            arguments: end_args,
            operation: end_operation,
            ..
        } = &unbox_args[0].kind
        && DelegateAsyncCall::matches_parts(
            *end_operation,
            end_name.as_ref(),
            "delegate_end_invoke",
            "DelegateEndInvoke",
        )
        && end_args.len() == 2
        && let SemanticExpressionKind::Parameter {
            index: source_index,
            ..
        } = &end_args[0].kind
        && let SemanticStatementKind::Return {
            value: Some(packed_value),
        } = &linear[linear.len() - 1].kind
        && matches!(packed_value.kind, SemanticExpressionKind::NewObject { .. })
    {
        return Some(EndPattern {
            fetch: None,
            unbox: linear[0].clone(),
            unbox_value: (**unbox_value).clone(),
            ret: linear[linear.len() - 1].clone(),
            end: unbox_args[0].clone(),
            source_index: *source_index,
            out_args: end_args[1].clone(),
            payload_id: *payload_id,
            packed: (**packed_value).clone(),
            boxed_local: None,
            lane_assign_start: 1,
        });
    }

    None
}

fn resolve_end_invoke(original: &SemanticExpression) -> SemanticExpression {
    let mut resolved = original.clone();
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        operation,
        ..
    } = &resolved.kind
    else {
        return resolved;
    };
    if !DelegateAsyncCall::matches_parts(
        *operation,
        name.as_ref(),
        "delegate_end_invoke",
        "DelegateEndInvoke",
    ) || arguments.len() < 2
    {
        return resolved;
    }
    let SemanticExpressionKind::Constant {
        value: zero_value, ..
    } = &arguments[1].kind
    else {
        return resolved;
    };
    if matches!(zero_value, ConstValue::Null) {
        return resolved;
    }

    // il2cpp_codegen_delegate_end_invoke 的第二项是 void** out_args。没有 ref/out 时不写回。
    let evidence = arguments[1].evidence.clone();
    let slot = TypeConstraint::NativePointer {
        pointee: None,
        address_space: MemoryRegion::UnknownHeap,
        evidence: evidence.clone(),
    };
    let pointer = TypeConstraint::NativePointer {
        pointee: Some(Box::new(slot)),
        address_space: MemoryRegion::UnknownHeap,
        evidence: evidence.clone(),
    };
    let zero = SemanticExpression::constant(ConstValue::Null, pointer, evidence);
    let mut updated_args: Vec<SemanticExpression> = arguments.iter().cloned().collect();
    updated_args[1] = zero;
    if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut resolved.kind {
        *arguments = Arc::from(updated_args);
    }
    resolved
}

fn is_null_pointer(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::Constant {
            value: ConstValue::Null,
            ..
        } if matches!(value.ty, TypeConstraint::NativePointer { .. }) => true,
        SemanticExpressionKind::Constant { value, .. } => {
            matches!(
                value,
                ConstValue::I8(_)
                    | ConstValue::I16(_)
                    | ConstValue::I32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U8(_)
                    | ConstValue::U16(_)
                    | ConstValue::U32(_)
                    | ConstValue::U64(_)
            ) && SemanticConstants::try_int64_value(value) == Some(0)
        }
        _ => false,
    }
}

fn return_statement(original: &SemanticStatement, value: SemanticExpression) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Return {
            value: Some(Arc::new(value)),
        },
        evidence: original.evidence.clone(),
    }
}

fn parameter_index(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Parameter { index, .. } => Some(*index),
        _ => None,
    }
}
