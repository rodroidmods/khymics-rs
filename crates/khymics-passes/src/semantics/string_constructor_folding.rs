//! Port of `Khymics.Decompiler/Semantics/StringConstructorFolding.cs`.
//!
//! 把 IL2CPP 的字符串构造收成 `new string(...)`。
//!
//! 2020–6000 的 `String::RedirectToCreateString` 都写明：所有字符串构造函数
//! 都改调 `String.CreateString`。这个实例方法不使用 `this`，调用点传的是空指针，
//! 返回值才是新字符串。`new string(c, 1)` 在 C++ 签名里第一参是 `Il2CppChar`
//! （`uint16_t`），源码里就是 `char`。
//!
//! NOTE(port): `SemanticReachability.KeepReachable` 本地镜像（见 `keep_reachable`）。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

pub struct StringConstructorFolding;

impl StringConstructorFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_statement(statement, &mut folded);
                changed |= next != *statement;
                statements.push(next);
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

        if folded == 0 {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        }
    }

    fn rewrite_statement(statement: &SemanticStatement, folded: &mut i32) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite(value, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite(value, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite(value, folded)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite(value, folded),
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
                    condition: Self::rewrite(condition, folded),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite(expression: &Arc<SemanticExpression>, folded: &mut i32) -> Arc<SemanticExpression> {
        let rewritten = Self::rewrite_children(expression, folded);
        if let SemanticExpressionKind::Call { .. } = &rewritten.kind
            && let Some(created) = Self::try_create(&rewritten)
        {
            *folded += 1;
            return created;
        }
        rewritten
    }

    fn rewrite_children(
        expression: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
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
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|receiver| Self::rewrite(receiver, folded)),
                    arguments: Self::rewrite_all(arguments, folded),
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
            }),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite(left, folded),
                    right: Self::rewrite(right, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite(operand, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Self::rewrite_all(arguments, folded),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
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
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::rewrite_all(arguments, folded),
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
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|receiver| Self::rewrite(receiver, folded)),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        }
    }

    fn rewrite_all(
        expressions: &[SemanticExpression],
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::<SemanticExpression>::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|expression| (*Self::rewrite(&Arc::new(expression.clone()), folded)).clone())
                .collect::<Vec<_>>(),
        )
    }

    fn try_create(call: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };
        // System.String.CreateString 是 IL2CPP (2020–6000) 专供 `new string(...)` 重定向的内部入口，从不读取 this。
        // 链接时死实参消除 (DAE) 常省略 `mov x0, xzr`，调用点 x0 会残留其它 string 局部；
        // 对 CreateString 必须无条件折回 `new string(...)`，仅对裸 `.ctor` 才要求 receiver 为空。
        let is_create_string = method
            .as_ref()
            .map(|m| m.name.as_ref() == "CreateString")
            .unwrap_or_else(|| display_name.as_ref() == "CreateString");
        if !Self::is_string_constructor(call)
            || (!is_create_string && !Self::is_null_this(receiver.as_deref()))
        {
            return None;
        }

        let mut arguments = Self::strip_method_info(arguments);
        if !parameter_types.is_empty()
            && !parameter_types.is_empty()
            && parameter_types.len() < arguments.len()
        {
            arguments.truncate(parameter_types.len());
        }

        if Self::is_char_count(&arguments, parameter_types) {
            arguments[0] = Self::as_char(&arguments[0]);
        }

        let type_key = match method {
            Some(method)
                if method.declaring_type.name.as_ref() == "String"
                    && method.declaring_type.namespace.as_ref() == "System" =>
            {
                method.declaring_type.clone()
            }
            _ => TypeKey::new("mscorlib.dll", "System", "String"),
        };
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: type_key,
                arguments: Arc::from(arguments),
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                members: Arc::from(Vec::<khymics_core::model::FieldKey>::new()),
                collection_items: Arc::from(
                    Vec::<khymics_core::ir::CollectionInitializerItem>::new(),
                ),
            },
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        }))
    }

    fn is_string_constructor(call: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        if let Some(method) = method {
            return matches!(method.name.as_ref(), "CreateString" | ".ctor")
                && method.declaring_type.name.as_ref() == "String"
                && method.declaring_type.namespace.as_ref() == "System";
        }
        matches!(display_name.as_ref(), "CreateString" | ".ctor")
            && matches!(&call.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.name.as_ref() == "String" && key.namespace.as_ref() == "System")
    }

    fn is_null_this(receiver: Option<&SemanticExpression>) -> bool {
        match receiver {
            Some(expression) => {
                matches!(
                    expression.kind,
                    SemanticExpressionKind::Constant {
                        value: khymics_core::ir::ConstValue::Null,
                        ..
                    }
                ) || SemanticConstants::try_int64(expression).is_some_and(|value| value == 0)
            }
            None => false,
        }
    }

    /// `CreateString(Il2CppChar c, int count)`。字符在 2020–6000 都是 16 位无符号，
    /// 元数据或 C++ 签名经常标成 `ushort`，源码构造函数的形参是 `char`。
    fn is_char_count(arguments: &[SemanticExpression], parameters: &[TypeConstraint]) -> bool {
        if arguments.len() < 2 || Self::is_pointer(&arguments[0]) {
            return false;
        }
        if !parameters.is_empty() && parameters.len() >= 2 {
            return Self::is_sixteen_bit(&parameters[0]) && Self::is_int32(&parameters[1]);
        }
        Self::is_int32(&arguments[1].ty)
            || (matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
                && SemanticConstants::try_int64(&arguments[1]).is_some())
    }

    fn as_char(value: &SemanticExpression) -> SemanticExpression {
        if matches!(
            &value.ty,
            TypeConstraint::Integer {
                is_character: true,
                ..
            }
        ) || matches!(&value.ty, TypeConstraint::ManagedValue { ty, .. }
                if ty.name.as_ref() == "Char" && ty.namespace.as_ref() == "System")
        {
            return value.clone();
        }
        SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: Arc::new(value.clone()),
            },
            ty: TypeConstraint::Integer {
                width: 16,
                signedness: Signedness::Unsigned,
                evidence: value.evidence.clone(),
                is_character: true,
                is_zero_literal: false,
            },
            evidence: value.evidence.clone(),
        }
    }

    fn strip_method_info(arguments: &[SemanticExpression]) -> Vec<SemanticExpression> {
        let mut result = arguments.to_vec();
        if matches!(result.last().map(|arg| &arg.kind), Some(SemanticExpressionKind::RuntimeIntrinsic { name, .. }) if name.as_ref() == "runtime.methodinfo")
        {
            result.pop();
        }
        result
    }

    fn is_pointer(expression: &SemanticExpression) -> bool {
        matches!(expression.ty, TypeConstraint::NativePointer { .. })
    }

    fn is_sixteen_bit(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 16, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
                if matches!(key.name.as_ref(), "Char" | "UInt16") && key.namespace.as_ref() == "System")
    }

    fn is_int32(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 32, .. })
            || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
                if key.name.as_ref() == "Int32" && key.namespace.as_ref() == "System")
    }
}
