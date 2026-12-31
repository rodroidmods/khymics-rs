//! Port of `Khymics.Decompiler/Semantics/InlinedForwarderFolding.cs`.
//!
//! NOTE(port): `AreArgumentsCompatible`'s `RuntimeIntrinsic.Operation == Box`
//! test has no IR counterpart yet; it is approximated by the canonical
//! `il2cpp.box` intrinsic name (the name-based half of the C# test is ported).

use std::cell::Cell;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    TypeConstraint,
};
use khymics_core::model::MethodKey;

use super::inlined_accessors::IInlinedAccessorPolicy;
use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

#[derive(Clone, Debug)]
pub struct InlinedForwarderFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把经不可达转发方法内联掉的调用还原成可达的转发调用。
pub struct InlinedForwarderFolding;

type ExprRef = Arc<SemanticExpression>;
type Definitions = IndexMap<i32, ExprRef>;

impl InlinedForwarderFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInlinedAccessorPolicy>,
    ) -> InlinedForwarderFoldingResult {
        let Some(policy) = lookup else {
            return InlinedForwarderFoldingResult { method, folded: 0 };
        };
        let mut candidate = false;
        'scan: for block in &method.blocks {
            for statement in block.statements.iter() {
                if SemanticExpressionWalk::any_statement(statement, &mut |expression| {
                    matches!(
                        &expression.kind,
                        SemanticExpressionKind::Call {
                            method: Some(_),
                            ..
                        }
                    )
                }) {
                    candidate = true;
                    break 'scan;
                }
            }
        }
        if !candidate {
            return InlinedForwarderFoldingResult { method, folded: 0 };
        }
        let current = method.method.clone();
        let definitions = SemanticDefinitions::collect(&method);
        let folded_count = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let statements: Vec<_> = block
                .statements
                .iter()
                .map(|statement| {
                    SemanticExpressionRewrite::statement(
                        statement,
                        &|expression: ExprRef| {
                            Self::rewrite(expression, &current, policy, &definitions, &folded_count)
                        },
                        true,
                    )
                })
                .collect();
            if !SemanticStatement::slice_ptr_eq(&statements, &block.statements) {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        let folded = folded_count.get();
        if folded == 0 {
            InlinedForwarderFoldingResult { method, folded: 0 }
        } else {
            InlinedForwarderFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn rewrite(
        expression: ExprRef,
        current: &MethodKey,
        policy: &dyn IInlinedAccessorPolicy,
        definitions: &Definitions,
        folded: &Cell<i32>,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
            method: Some(callee),
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if policy.can_call_directly(
            callee,
            &current.declaring_type,
            receiver.as_deref().map(|r| &r.ty),
        ) {
            return expression;
        }
        let Some(forwarder) = policy.find_forwarder(
            callee,
            receiver.is_none(),
            arguments.len() as i32,
            &expression.ty,
            *dispatch,
            &current.declaring_type,
        ) else {
            return expression;
        };

        let source = |position: i32| -> ExprRef {
            if position < 0 {
                receiver
                    .clone()
                    .expect("forwarder source -1 needs a receiver")
            } else {
                Arc::new(arguments[position as usize].clone())
            }
        };
        let forwarded_arguments: Vec<ExprRef> =
            forwarder.sources.iter().map(|p| source(*p)).collect();

        // 转发包装的形参类型往往比私有目标更窄：与该公开转发包装的形参大类冲突时绝不硬套。
        let declared_parameters = policy.method_parameter_types(&forwarder.method);
        if let Some(param_types) = &declared_parameters
            && !param_types.is_empty()
            && param_types.len() == forwarded_arguments.len()
            && !Self::are_arguments_compatible(&forwarded_arguments, param_types, definitions)
        {
            return expression;
        }

        folded.set(folded.get() + 1);
        let new_parameter_types: Arc<[TypeConstraint]> =
            if parameter_types.is_empty() || parameter_types.len() != arguments.len() {
                Arc::from(Vec::<TypeConstraint>::new())
            } else {
                let source_type = |position: i32| -> TypeConstraint {
                    if position < 0 {
                        receiver
                            .as_ref()
                            .expect("forwarder source -1 needs a receiver")
                            .ty
                            .clone()
                    } else if (position as usize) < parameter_types.len() {
                        parameter_types[position as usize].clone()
                    } else {
                        TypeConstraint::unknown(expression.evidence.clone())
                    }
                };
                Self::merge_forwarded_parameter_types(
                    &forwarder.sources,
                    &source_type,
                    declared_parameters.as_deref(),
                )
            };

        let SemanticExpressionKind::Call {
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
            unreachable!()
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(forwarder.method.clone()),
                display_name: forwarder.method.name.clone(),
                receiver: if forwarder.is_static {
                    None
                } else {
                    receiver.clone()
                },
                arguments: Arc::from(
                    forwarded_arguments
                        .iter()
                        .map(|argument| (**argument).clone())
                        .collect::<Vec<_>>(),
                ),
                dispatch: if forwarder.is_static {
                    CallDispatch::Direct
                } else {
                    *dispatch
                },
                parameter_types: new_parameter_types,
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
        })
    }

    fn merge_forwarded_parameter_types(
        sources: &[i32],
        source_type: &dyn Fn(i32) -> TypeConstraint,
        declared_parameters: Option<&[TypeConstraint]>,
    ) -> Arc<[TypeConstraint]> {
        let has_declared = declared_parameters
            .is_some_and(|resolved| !resolved.is_empty() && resolved.len() == sources.len());
        Arc::from(
            sources
                .iter()
                .enumerate()
                .map(|(index, position)| {
                    let src = source_type(*position);
                    if has_declared
                        && !Self::same_type_shape(&src, &declared_parameters.unwrap()[index])
                    {
                        declared_parameters.unwrap()[index].clone()
                    } else {
                        src
                    }
                })
                .collect::<Vec<_>>(),
        )
    }

    fn same_type_shape(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::ManagedReference { ty: a, .. },
                TypeConstraint::ManagedReference { ty: b, .. },
            ) => a == b,
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => a == b,
            (
                TypeConstraint::ManagedByRef { ty: a, .. },
                TypeConstraint::ManagedByRef { ty: b, .. },
            ) => a == b,
            (
                TypeConstraint::Integer {
                    width: aw,
                    signedness: asg,
                    ..
                },
                TypeConstraint::Integer {
                    width: bw,
                    signedness: bsg,
                    ..
                },
            ) => aw == bw && asg == bsg,
            (TypeConstraint::Float { width: aw, .. }, TypeConstraint::Float { width: bw, .. }) => {
                aw == bw
            }
            (TypeConstraint::Enum { ty: a, .. }, TypeConstraint::Enum { ty: b, .. }) => a == b,
            _ => std::mem::discriminant(left) == std::mem::discriminant(right),
        }
    }

    fn are_arguments_compatible(
        arguments: &[ExprRef],
        parameter_types: &[TypeConstraint],
        definitions: &Definitions,
    ) -> bool {
        for (actual, declared) in arguments.iter().zip(parameter_types.iter()) {
            let resolved = SemanticDefinitions::deref(actual, definitions);
            let is_boxed = matches!(&resolved.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if resolved.runtime_operation() == Some(RuntimeOperation::Box)
                    || name.as_ref() == "box"
                    || name.as_ref() == "value.box");
            let is_string_type = |ty: &TypeConstraint| {
                matches!(ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                    if key.namespace.as_ref() == "System" && key.name.as_ref() == "String")
            };
            let is_string = !is_boxed
                && (matches!(
                    &resolved.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Str(_),
                        ..
                    }
                ) || is_string_type(&actual.ty)
                    || is_string_type(&resolved.ty));
            let is_bool = matches!(
                &resolved.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(_),
                    ..
                }
            ) || matches!(&actual.ty, TypeConstraint::Integer { width: 1, .. })
                || matches!(&resolved.ty, TypeConstraint::Integer { width: 1, .. });
            let is_float = matches!(
                &resolved.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(_) | ConstValue::F64(_),
                    ..
                }
            ) || matches!(actual.ty, TypeConstraint::Float { .. })
                || matches!(resolved.ty, TypeConstraint::Float { .. });
            let is_non_zero_int = matches!(
                &resolved.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::I8(_)
                        | ConstValue::U8(_)
                        | ConstValue::I16(_)
                        | ConstValue::U16(_)
                        | ConstValue::I32(_)
                        | ConstValue::U32(_)
                        | ConstValue::I64(_)
                        | ConstValue::U64(_),
                    ..
                }
            ) && SemanticConstants::try_int64(&resolved)
                .is_none_or(|v| v != 0);

            if is_string_type(declared) && (is_boxed || is_bool || is_float || is_non_zero_int) {
                return false;
            }
            if let TypeConstraint::Float {
                width: declared_float_width,
                ..
            } = declared
            {
                let is_double = matches!(
                    &resolved.kind,
                    SemanticExpressionKind::Constant {
                        value: ConstValue::F64(_),
                        ..
                    }
                ) || matches!(&actual.ty, TypeConstraint::Float { width: 64, .. })
                    || matches!(&resolved.ty, TypeConstraint::Float { width: 64, .. });
                if is_boxed || is_string || is_bool || (*declared_float_width == 32 && is_double) {
                    return false;
                }
            }
            if matches!(declared, TypeConstraint::Integer { width: 1, .. })
                && (is_boxed || is_string || is_float)
            {
                return false;
            }
            if matches!(declared, TypeConstraint::Integer { width, .. } if *width > 1)
                && (is_boxed
                    || is_string
                    || is_float
                    || matches!(
                        &resolved.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Bool(_),
                            ..
                        }
                    ))
            {
                return false;
            }
        }
        true
    }
}
