//! Port of `Khymics.Decompiler/Semantics/ReceiverDowncastFolding.cs`.
//!
//! 成员声明在 D 上，接收者的静态类型却是 D 的基类或接口：源码在这里转换过（`((Registerations<T>)value).TheObjs`），isinst / castclass 的检查被内联或并掉了，
//! 局部按赋值定成了基类。层次由 metadata 证明，查不出就不动；`this` 和基类调用不算。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticMethod, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_resolvers::IInstanceFieldLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;

pub struct ReceiverDowncastFolding;

impl ReceiverDowncastFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };

        let context = method.method.declaring_type.clone();
        let changed = Cell::new(false);

        // 共享代码里成员键上的声明类型可能是占位（`Registerations<object>`）或未带实参的开放泛型定义（`Serializer`1`）：
        // 方法里已经有写明实参的同一泛型（`Serializer<T>`、`new Registerations<T>()`）就按它转；
        // 若连唯一闭合实例也找不到且声明类型是未闭合的开放泛型定义，绝不插开放转型（发射端会补成 `<object>`，运行期抛 InvalidCastException）。
        let mut closed: Vec<TypeKey> = Vec::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in khymics_core::ir::SemanticExpressionWalk::all_statement(statement) {
                    if let TypeConstraint::ManagedReference {
                        ty: Some(ty @ TypeKey { .. }),
                        ..
                    } = &node.ty
                        && ty.is_constructed()
                        && !ty
                            .arguments()
                            .iter()
                            .any(SharedGenericUseFolding::is_system_object)
                        && !closed.contains(ty)
                    {
                        closed.push(ty.clone());
                    }
                }
            }
        }

        fn is_unclosed_generic(key: &TypeKey) -> bool {
            key.name.contains('`') && key.arguments().is_empty()
        }

        let cast =
            |receiver: &Arc<SemanticExpression>, declared: &TypeKey| -> Arc<SemanticExpression> {
                changed.set(true);
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("cast"),
                        operand: receiver.clone(),
                    },
                    TypeConstraint::ManagedReference {
                        ty: Some(declared.clone()),
                        evidence: receiver.evidence.clone(),
                    },
                    receiver.evidence.clone(),
                ))
            };

        let narrower = |receiver: &SemanticExpression, declared: &TypeKey| -> bool {
            let is_this_or_cast = matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) || matches!(
                &receiver.kind,
                SemanticExpressionKind::Unary { operator, .. }
                    if operator.as_ref() == "cast" || operator.as_ref() == "as"
            );
            if is_this_or_cast {
                return false;
            }
            let TypeConstraint::ManagedReference { ty: Some(held), .. } = &receiver.ty else {
                return false;
            };
            !TypeKey::same_definition(held, declared)
                && lookup.is_assignable_to(held, declared, Some(&context)) != Some(true)
                && lookup.is_assignable_to(declared, held, Some(&context)) == Some(true)
        };

        let stated = |declared: &TypeKey| -> Option<TypeKey> {
            if declared
                .arguments()
                .iter()
                .any(SharedGenericUseFolding::is_system_object)
                || is_unclosed_generic(declared)
            {
                let candidates: Vec<&TypeKey> = closed
                    .iter()
                    .filter(|ty| TypeKey::same_definition(ty, declared))
                    .collect();
                if candidates.len() == 1 {
                    return Some(candidates[0].clone());
                }
            }
            if is_unclosed_generic(declared) {
                None
            } else {
                Some(declared.clone())
            }
        };

        // 值类型在偏移 0 处被提前折成首字段的调用接收者（如完全共享枚举器栈槽上的 `enumerator._list.Dispose()`）：
        // 若首字段类型确定不可赋给被调方法声明类型（List<T> 不实现 IDisposable），而值类型宿主本身正是（或实现）该声明类型，
        // 按 ECMA-335 调用接收者实为该值类型宿主本身。
        let try_unwrap_zero_offset_value_field_receiver =
            |receiver: &Arc<SemanticExpression>,
             declared: &TypeKey|
             -> Option<Arc<SemanticExpression>> {
                let SemanticExpressionKind::Field {
                    key: field_key,
                    receiver: Some(host),
                    is_static: false,
                } = &receiver.kind
                else {
                    return None;
                };
                let TypeConstraint::ManagedValue { ty: host_type, .. } = &host.ty else {
                    return None;
                };
                if lookup.is_value_type(host_type, Some(&context)) != Some(true) {
                    return None;
                }
                let zero_field = lookup.find_instance_field(host_type, 0, Some(&context))?;
                if zero_field.key.name != field_key.name {
                    return None;
                }
                let field_type_key = ManagedArrayType::key_of(&receiver.ty)?;
                if lookup.is_assignable_to(&field_type_key, declared, Some(&context)) != Some(false)
                {
                    return None;
                }
                if TypeKey::same_definition(host_type, declared)
                    || lookup.is_assignable_to(host_type, declared, Some(&context)) == Some(true)
                {
                    changed.set(true);
                    return Some(host.clone());
                }
                None
            };

        let result =
            SemanticExpressionMap::map_method(&method, &|expression| match &expression.kind {
                SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } if narrower(receiver, &key.declaring_type) => {
                    let Some(target) = stated(&key.declaring_type) else {
                        return expression;
                    };
                    let new_receiver = cast(receiver, &target);
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: Some(new_receiver),
                            is_static: false,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
                SemanticExpressionKind::Call {
                    method: Some(callee),
                    receiver: Some(receiver),
                    dispatch: _,
                    ..
                } => {
                    if let Some(host) = try_unwrap_zero_offset_value_field_receiver(
                        receiver,
                        &callee.declaring_type,
                    ) {
                        return Self::with_receiver(&expression, host);
                    }
                    let SemanticExpressionKind::Call { dispatch, .. } = &expression.kind else {
                        return expression;
                    };
                    if *dispatch != CallDispatch::Base
                        && narrower(receiver, &callee.declaring_type)
                        && let Some(target) = stated(&callee.declaring_type)
                    {
                        let new_receiver = cast(receiver, &target);
                        return Self::with_receiver(&expression, new_receiver);
                    }
                    expression
                }
                _ => expression,
            });

        if changed.get() { result } else { method }
    }

    fn with_receiver(
        expression: &Arc<SemanticExpression>,
        receiver: Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: _,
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
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: Some(receiver),
                arguments: arguments.clone(),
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
        })
    }
}
