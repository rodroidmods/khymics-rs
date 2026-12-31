//! Port of `Khymics.Decompiler/Semantics/ValueReinterpretFolding.cs`.
//!
//! 布局完全相同的两种结构体之间的「整颗搬运」：`new SerializableVector3(v.x, v.y, v.z)`、`new Vector4(q.x, q.y, q.z, q.w)` 的构造内联之后，机器码只是一次宽拷贝，
//! 目的和来源的类型对不上。C# 里两个不相关的结构体之间没有转换（CS0030），源码只能是逐字段拿来构造；有用户定义的转换运算符时源码写的是它，不动。
//! 按字段（偏移、类型都对得上）写成 `new T(s.a, s.b, …)`：T 没有这个元数的构造函数时由 `FieldwiseValueConstruction` 改成对象初始化器。
//! 来源只认一读无副作用的值（局部、形参、字段），字段类型有一个对不上就不动。
//!
//! NOTE(port): `AccessPathFolding.with_blocks`（F1 约定签名）见报告。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticMethod,
    SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_resolvers::{
    IConstructorSignatureLookup, IInstanceFieldLookup, ValueTypeField,
};

pub struct ValueReinterpretFolding;

impl ValueReinterpretFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        constructors: Option<&dyn IConstructorSignatureLookup>,
    ) -> SemanticMethod {
        let Some(lookup) = lookup else {
            return method;
        };
        let context = method.method.declaring_type.clone();
        let changed = Cell::new(false);

        let convert = |value: &Arc<SemanticExpression>,
                       expected: &TypeConstraint|
         -> Arc<SemanticExpression> {
            let TypeConstraint::ManagedValue { ty: to, .. } = expected else {
                return value.clone();
            };
            let TypeConstraint::ManagedValue { ty: from, .. } = &value.ty else {
                return value.clone();
            };
            if TypeKey::same_definition(from, to)
                || constructors.is_some_and(|c| c.has_conversion_operator(from, to))
            {
                return value.clone();
            }
            let Some(source) = lookup.value_type_instance_fields(from, Some(&context)) else {
                return value.clone();
            };
            let Some(target) = lookup.value_type_instance_fields(to, Some(&context)) else {
                return value.clone();
            };
            if source.is_empty() || target.is_empty() || target.len() != source.len() {
                return value.clone();
            }
            // 两边都是枚举时不是「逐字段构造」：枚举之间 C# 有显式转换。
            if Self::is_enum_layout(&source) && Self::is_enum_layout(&target) {
                return value.clone();
            }
            if !source.iter().zip(target.iter()).all(|(first, second)| {
                first.offset == second.offset && Self::same_storage(&first.ty, &second.ty)
            }) {
                return value.clone();
            }

            // 有吃这颗值的构造就是它（不用把取值的式子写几遍）。
            if let Some(param_types) =
                constructors.and_then(|c| c.constructor_parameter_types(to, 1))
                && param_types.len() == 1
                && let TypeConstraint::ManagedValue { ty: parameter, .. } = &param_types[0]
                && TypeKey::same_definition(parameter, from)
            {
                changed.set(true);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: to.clone(),
                        arguments: Arc::from(vec![SemanticExpression::clone(&*value)]),
                        parameter_types: Arc::from(vec![value.ty.clone()]),
                        members: Arc::from(Vec::new()),
                        collection_items: Arc::from(Vec::new()),
                    },
                    ty: expected.clone(),
                    evidence: value.evidence.clone(),
                });
            }

            if !matches!(
                value.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
            ) {
                return value.clone();
            }

            changed.set(true);
            let arguments: Vec<SemanticExpression> = source
                .iter()
                .map(|field| SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: field.key.clone(),
                        receiver: Some(value.clone()),
                        is_static: false,
                    },
                    ty: field.ty.clone(),
                    evidence: value.evidence.clone(),
                })
                .collect();
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: to.clone(),
                    arguments: Arc::from(arguments),
                    parameter_types: Arc::from(
                        target.iter().map(|f| f.ty.clone()).collect::<Vec<_>>(),
                    ),
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: expected.clone(),
                evidence: value.evidence.clone(),
            })
        };

        let rewrite_arguments = |arguments: &Arc<[SemanticExpression]>,
                                 types: &[TypeConstraint]|
         -> Arc<[SemanticExpression]> {
            if types.is_empty() || types.len() != arguments.len() {
                return arguments.clone();
            }
            let mut builder: Vec<SemanticExpression> = arguments.to_vec();
            for index in 0..builder.len() {
                let current = Arc::new(builder[index].clone());
                builder[index] = (*convert(&current, &types[index])).clone();
            }
            Arc::from(builder)
        };

        let expression_rewrite = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            match &expression.kind {
                SemanticExpressionKind::Call {
                    method: call_method,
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
                } if !parameter_types.is_empty() => {
                    let new_arguments = rewrite_arguments(arguments, parameter_types);
                    if Arc::ptr_eq(&new_arguments, arguments) {
                        expression
                    } else {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Call {
                                method: call_method.clone(),
                                display_name: display_name.clone(),
                                receiver: receiver.clone(),
                                arguments: new_arguments,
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
                                shared_generic_pointer_param_mask:
                                    *shared_generic_pointer_param_mask,
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        })
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() => {
                    let new_arguments = rewrite_arguments(arguments, parameter_types);
                    if Arc::ptr_eq(&new_arguments, arguments) {
                        expression
                    } else {
                        let SemanticExpressionKind::NewObject {
                            object_type,
                            members,
                            collection_items,
                            ..
                        } = &expression.kind
                        else {
                            return expression;
                        };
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
                _ => expression,
            }
        };

        let mut blocks: Vec<khymics_core::ir::SemanticBlock> =
            Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut statements: Vec<khymics_core::ir::SemanticStatement> =
                Vec::with_capacity(block.statements.len());
            for statement in block.statements.iter() {
                let mapped = SemanticExpressionMap::map_statement(statement, &expression_rewrite);
                let next = match &mapped.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        let converted = convert(value, &target.ty);
                        if Arc::ptr_eq(&converted, value) {
                            mapped.clone()
                        } else {
                            khymics_core::ir::SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: converted,
                                },
                                evidence: mapped.evidence.clone(),
                            }
                        }
                    }
                    SemanticStatementKind::Return { value: Some(value) } => {
                        let converted = convert(value, &method.return_type);
                        if Arc::ptr_eq(&converted, value) {
                            mapped.clone()
                        } else {
                            khymics_core::ir::SemanticStatement {
                                kind: SemanticStatementKind::Return {
                                    value: Some(converted),
                                },
                                evidence: mapped.evidence.clone(),
                            }
                        }
                    }
                    _ => mapped.clone(),
                };
                statements.push(next);
            }
            blocks.push(khymics_core::ir::SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }

        if changed.get() {
            super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    /// 枚举的布局：唯一的实例字段是 `value__`（ECMA-335 II.14.3）。
    fn is_enum_layout(fields: &[ValueTypeField]) -> bool {
        fields.len() == 1 && fields[0].key.name.as_ref() == "value__"
    }

    /// 同一种存储：宽度和类别（浮点 / 整数 / 引用 / 同一个值类型）都一样。
    fn same_storage(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => {
                a == b
            }
            (
                TypeConstraint::Integer { width: a, .. },
                TypeConstraint::Integer { width: b, .. },
            ) => a == b,
            (
                TypeConstraint::Enum {
                    underlying: a_underlying,
                    ..
                },
                TypeConstraint::Enum {
                    underlying: b_underlying,
                    ..
                },
            ) => match (&**a_underlying, &**b_underlying) {
                (
                    TypeConstraint::Integer { width: a, .. },
                    TypeConstraint::Integer { width: b, .. },
                ) => a == b,
                _ => false,
            },
            (TypeConstraint::ManagedReference { .. }, TypeConstraint::ManagedReference { .. }) => {
                true
            }
            (
                TypeConstraint::ManagedValue { ty: a, .. },
                TypeConstraint::ManagedValue { ty: b, .. },
            ) => TypeKey::same_definition(a, b),
            _ => false,
        }
    }
}
