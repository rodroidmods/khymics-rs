//! Port of `Khymics.Decompiler/Semantics/TypeHandleFolding.cs`.
//!
//! 把 `Type.GetTypeFromHandle(typeof(T))` 收成 `typeof(T)`。
//! IL 是 `ldtoken` + `GetTypeFromHandle`，C# 源码就是 `typeof`。
//! TypeInfo 槽的语义类型经常还是 `T` 本身，接到 `System.Type` 形参上
//! 会在发射层绕成 `(RuntimeTypeHandle)((object)typeof(T))`。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint, TypeofName,
};
use khymics_core::model::TypeKey;

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

#[derive(Clone, Debug)]
pub struct TypeHandleFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

impl TypeHandleFoldingResult {
    pub fn new(method: SemanticMethod, folded: i32) -> Self {
        Self { method, folded }
    }
}

pub struct TypeHandleFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

impl TypeHandleFolding {
    fn system_type() -> TypeKey {
        TypeKey::new("mscorlib.dll", "System", "Type")
    }

    /// IL2CPP 中 `Il2CppClass::byval_arg` 相对类头的固定偏移（image / gc_desc / name / namespaze 共 4 个指针 = 32 字节，Unity 2020–6000 不变）。
    pub const BYVAL_ARG_OFFSET: i64 = 32;

    pub fn apply(method: SemanticMethod) -> TypeHandleFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::TYPE_HANDLE) {
            return TypeHandleFoldingResult {
                method,
                folded: 0,
            };
        }
        let definitions = SemanticDefinitions::collect_seeing_through_copies(&method);
        let multi_handle_locals =
            Self::collect_multi_assigned_type_handle_locals(&method, &definitions);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let folded = Cell::new(0i32);
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let next =
                    Self::rewrite_statement(statement, &definitions, &multi_handle_locals, &folded);
                changed |= next != *statement;
                statements.push(next);
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if rewritten.is_empty() {
            TypeHandleFoldingResult::new(method, 0)
        } else {
            TypeHandleFoldingResult::new(
                SemanticReachability::keep_reachable(&method, &rewritten),
                folded.get(),
            )
        }
    }

    /// 多分支合流赋值的 `RuntimeTypeHandle` 局部（各臂分别赋 `typeof(T1) + 32` / `typeof(T2)`，
    /// 汇合处统一调 `Type.GetTypeFromHandle(local)`）：每处赋值都可解析为 `typeof(T)` 且所有使用点都是
    /// `GetTypeFromHandle(local)` 或 `System.Type` 时，直接把各臂改成 `typeof(T)`、汇合处省掉 `GetTypeFromHandle`。
    fn collect_multi_assigned_type_handle_locals(
        method: &SemanticMethod,
        definitions: &Definitions,
    ) -> HashSet<i32> {
        let mut assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut handle_calls: HashSet<i32> = HashSet::new();
        let mut other_uses: HashSet<i32> = HashSet::new();

        fn scan_uses(
            expression: &Arc<SemanticExpression>,
            in_handle_call: bool,
            handle_calls: &mut HashSet<i32>,
            other_uses: &mut HashSet<i32>,
        ) {
            if let SemanticExpressionKind::Call { .. } = &expression.kind
                && super::type_handle_folding::TypeHandleFolding::is_get_type_from_handle(
                    expression,
                )
                && let SemanticExpressionKind::Call { arguments, .. } = &expression.kind
                && arguments.len() == 1
            {
                let arg = Arc::new(arguments[0].clone());
                let peeled = TypeHandleFolding::peel_handle_wrapper(&arg);
                if let SemanticExpressionKind::Local { id, .. } = &peeled.kind {
                    handle_calls.insert(*id);
                    return;
                }
                scan_uses(&arg, true, handle_calls, other_uses);
                return;
            }

            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                if !in_handle_call {
                    other_uses.insert(*id);
                }
                return;
            }

            for child in SemanticExpressionWalk::children(expression) {
                scan_uses(&child, false, handle_calls, other_uses);
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assignments.entry(*id).or_default().push(value.clone());
                    scan_uses(value, false, &mut handle_calls, &mut other_uses);
                    continue;
                }
                for root in SemanticExpressionWalk::roots(statement) {
                    scan_uses(&root, false, &mut handle_calls, &mut other_uses);
                }
            }
        }

        let mut result: HashSet<i32> = HashSet::new();
        for (id, values) in &assignments {
            if values.len() >= 2
                && handle_calls.contains(id)
                && !other_uses.contains(id)
                && values
                    .iter()
                    .all(|value| Self::try_typeof(value, definitions).is_some())
            {
                result.insert(*id);
            }
        }
        result
    }

    fn peel_handle_wrapper(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = operand.clone();
                    continue;
                }
                SemanticExpressionKind::NewObject {
                    object_type,
                    arguments,
                    ..
                } if object_type.namespace.as_ref() == "System"
                    && object_type.name.as_ref() == "RuntimeTypeHandle"
                    && arguments.len() == 1 =>
                {
                    current = Arc::new(arguments[0].clone());
                    continue;
                }
                _ => break,
            }
        }
        current
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
        multi_handle_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && multi_handle_locals.contains(id)
            && let Some(multi_type_of) = Self::try_typeof(value, definitions)
        {
            folded.set(folded.get() + 1);
            let typed_target = Arc::new(SemanticExpression {
                kind: target.kind.clone(),
                ty: TypeConstraint::ManagedReference {
                    ty: Some(Self::system_type()),
                    evidence: target.evidence.clone(),
                },
                evidence: target.evidence.clone(),
            });
            return SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: typed_target,
                    value: Self::with_system_type(&multi_type_of),
                },
                evidence: statement.evidence.clone(),
            };
        }

        let rebuild = |kind: SemanticStatementKind| SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        };

        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                rebuild(SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_expression(
                        value,
                        definitions,
                        multi_handle_locals,
                        Some(&target.ty),
                        folded,
                    ),
                })
            }
            SemanticStatementKind::Expression { value } => {
                rebuild(SemanticStatementKind::Expression {
                    value: Self::rewrite_expression(
                        value,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    ),
                })
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                rebuild(SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expression(
                        value,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    )),
                })
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => rebuild(SemanticStatementKind::Throw {
                value: Self::rewrite_expression(
                    value,
                    definitions,
                    multi_handle_locals,
                    None,
                    folded,
                ),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            }),
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => rebuild(SemanticStatementKind::ConditionalBranch {
                condition: Self::rewrite_expression(
                    condition,
                    definitions,
                    multi_handle_locals,
                    None,
                    folded,
                ),
                true_block: *true_block,
                false_block: *false_block,
            }),
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => rebuild(SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Self::rewrite_all(arguments, definitions, multi_handle_locals, folded),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            }),
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        expressions: &[SemanticExpression],
        definitions: &Definitions,
        multi_handle_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|expression| {
                    let arc = Arc::new(expression.clone());
                    (*Self::rewrite_expression(
                        &arc,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    ))
                    .clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        multi_handle_locals: &HashSet<i32>,
        expected: Option<&TypeConstraint>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some(type_of) =
            Self::try_type_from_handle(expression, definitions, multi_handle_locals, folded)
        {
            return type_of;
        }
        if let Some(bare) = Self::try_bare_typeof(expression, definitions, expected, folded) {
            return bare;
        }

        match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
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
                    unreachable!()
                };
                let new_receiver = receiver.as_ref().map(|receiver| {
                    Self::rewrite_expression(
                        receiver,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    )
                });
                let new_arguments: Vec<SemanticExpression> = arguments
                    .iter()
                    .enumerate()
                    .map(|(index, argument)| {
                        let arg_arc = Arc::new(argument.clone());
                        let expected = Self::parameter_type(expression, index);
                        (*Self::rewrite_expression(
                            &arg_arc,
                            definitions,
                            multi_handle_locals,
                            expected.as_ref(),
                            folded,
                        ))
                        .clone()
                    })
                    .collect();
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
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = receiver.as_ref().map(|receiver| {
                    Self::rewrite_expression(
                        receiver,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    )
                });
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: key.clone(),
                        receiver: new_receiver,
                        is_static: *is_static,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_expression(
                        left,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    ),
                    right: Self::rewrite_expression(
                        right,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    ),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_expression(
                        operand,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    ),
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
                    arguments: Self::rewrite_all(
                        arguments,
                        definitions,
                        multi_handle_locals,
                        folded,
                    ),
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
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Self::rewrite_all(
                        arguments,
                        definitions,
                        multi_handle_locals,
                        folded,
                    ),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite_expression(
                        array,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    ),
                    index: Self::rewrite_expression(
                        index,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    ),
                    second: second.as_ref().map(|trailing| {
                        Self::rewrite_expression(
                            trailing,
                            definitions,
                            multi_handle_locals,
                            None,
                            folded,
                        )
                    }),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => {
                let new_body =
                    Self::rewrite_lambda_body(body, definitions, multi_handle_locals, folded);
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: delegate_type.clone(),
                        parameters: parameters.clone(),
                        body: new_body,
                        graph: graph.clone(),
                        type_parameters: type_parameters.clone(),
                        structured_body: structured_body.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Await { expression: inner } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Await {
                    expression: Self::rewrite_expression(
                        inner,
                        definitions,
                        multi_handle_locals,
                        None,
                        folded,
                    ),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        }
    }

    fn rewrite_lambda_body(
        body: &[SemanticStatement],
        definitions: &Definitions,
        multi_handle_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return Arc::from(Vec::new());
        }
        Arc::from(
            body.iter()
                .map(|statement| {
                    Self::rewrite_statement(statement, definitions, multi_handle_locals, folded)
                })
                .collect::<Vec<_>>(),
        )
    }

    fn try_type_from_handle(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        multi_handle_locals: &HashSet<i32>,
        folded: &Cell<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call { arguments, .. } = &expression.kind else {
            return None;
        };
        if !Self::is_get_type_from_handle(expression) || arguments.len() != 1 {
            return None;
        }
        let arg = Arc::new(arguments[0].clone());

        if let SemanticExpressionKind::Local { id, .. } = &Self::peel_handle_wrapper(&arg).kind
            && multi_handle_locals.contains(id)
        {
            let local = Self::peel_handle_wrapper(&arg);
            folded.set(folded.get() + 1);
            return Some(Arc::new(SemanticExpression {
                kind: local.kind.clone(),
                ty: TypeConstraint::ManagedReference {
                    ty: Some(Self::system_type()),
                    evidence: local.evidence.clone(),
                },
                evidence: local.evidence.clone(),
            }));
        }

        let type_of = Self::try_typeof(&arg, definitions)?;
        folded.set(folded.get() + 1);
        Some(Self::with_system_type(&type_of))
    }

    fn try_bare_typeof(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        expected: Option<&TypeConstraint>,
        folded: &Cell<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let type_of = Self::try_typeof(expression, definitions)?;

        let needs_type = (expected.is_some_and(Self::is_system_type))
            || matches!(
                &expression.kind,
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } if !arguments.is_empty()
            );
        if !needs_type {
            return None;
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &type_of.kind
            && (!arguments.is_empty() || !Self::is_system_type(&type_of.ty))
        {
            folded.set(folded.get() + 1);
            let cleared = Self::with_arguments_cleared(&type_of);
            return Some(Self::with_system_type(&cleared));
        }

        if !Self::is_system_type(&type_of.ty) {
            folded.set(folded.get() + 1);
            return Some(Self::with_system_type(&type_of));
        }

        None
    }

    fn with_arguments_cleared(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Arc::from(Vec::new()),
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
        })
    }

    fn try_typeof(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(defined) = definitions.get(id)
            {
                current = defined.clone();
                continue;
            }

            // GetTypeFromHandle 的形参是 RuntimeTypeHandle：codegen 会先
            // `(RuntimeTypeHandle)typeof(T)` / `new RuntimeTypeHandle(...)` / `&klass->byval_arg`（klass + 32）。
            if let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
                current = operand.clone();
                continue;
            }

            if let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } = &current.kind
                && object_type.namespace.as_ref() == "System"
                && object_type.name.as_ref() == "RuntimeTypeHandle"
                && arguments.len() == 1
            {
                current = Arc::new(arguments[0].clone());
                continue;
            }

            if let Some(klass) = Self::try_unwrap_byval_arg(&current) {
                current = klass;
                continue;
            }

            return if Self::is_typeof(&current) {
                Some(current)
            } else {
                None
            };
        }
        if Self::is_typeof(&current) {
            Some(current)
        } else {
            None
        }
    }

    /// `klass + 32` / `ptr.add(klass, 32)`：取 `&Il2CppClass::byval_arg` 作为 `Il2CppType*`（`RuntimeTypeHandle`）。
    fn try_unwrap_byval_arg(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if SemanticConstants::try_int64(right) == Some(Self::BYVAL_ARG_OFFSET) {
                    return Some(left.clone());
                }
                if SemanticConstants::try_int64(left) == Some(Self::BYVAL_ARG_OFFSET) {
                    return Some(right.clone());
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                if SemanticConstants::try_int64(&arguments[1]) == Some(Self::BYVAL_ARG_OFFSET) {
                    return Some(Arc::new(arguments[0].clone()));
                }
                if SemanticConstants::try_int64(&arguments[0]) == Some(Self::BYVAL_ARG_OFFSET) {
                    return Some(Arc::new(arguments[1].clone()));
                }
                None
            }
            _ => None,
        }
    }

    fn with_system_type(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let with_args = Self::with_arguments(expression);
        Arc::new(SemanticExpression {
            kind: with_args.kind.clone(),
            ty: TypeConstraint::ManagedReference {
                ty: Some(Self::system_type()),
                evidence: expression.evidence.clone(),
            },
            evidence: expression.evidence.clone(),
        })
    }

    /// 换成 System.Type 之前，令牌自己的类型是封闭泛型（`List<int>`）时把实参写进名字（见 `TypeofName`）：
    /// usage 名不带实参，类型一换掉实参就没了，发射时只能按 arity 补 object。
    fn with_arguments(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let key: Option<TypeKey> = match &expression.ty {
            TypeConstraint::ManagedReference { ty, .. } => ty.clone(),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        };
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
        if let Some(constructed) = key
            && constructed.is_constructed()
            && name.starts_with("metadata.type:")
            && let Some((_assembly, full_name)) =
                super::allocation_ctor_folding::try_parse_type_usage_name(name)
            && full_name == constructed.full_name()
        {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from(format!("metadata.type:{}", TypeofName::of(&constructed))),
                    arguments: arguments.clone(),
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
            });
        }
        expression.clone()
    }

    fn is_get_type_from_handle(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &expression.kind
        else {
            return false;
        };
        let name: &str = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| display_name.as_ref());
        if !name.ends_with("GetTypeFromHandle") {
            return false;
        }
        match method {
            None => true,
            Some(method) => {
                method.declaring_type.name.as_ref() == "Type"
                    && method.declaring_type.namespace.as_ref() == "System"
            }
        }
    }

    fn is_typeof(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return false;
        };
        name.starts_with("metadata.type:")
            || name.starts_with("typeof:")
            || super::allocation_ctor_folding::try_parse_type_usage_name(name).is_some()
    }

    fn parameter_type(
        call_expression: &Arc<SemanticExpression>,
        index: usize,
    ) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            parameter_types,
            ..
        } = &call_expression.kind
        else {
            return None;
        };
        if !parameter_types.is_empty() && index < parameter_types.len() {
            return Some(parameter_types[index].clone());
        }
        let declaring = method.as_ref().map(|m| &m.declaring_type);
        let name = method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or_else(|| display_name.as_ref());
        if Self::is_system_type_name(declaring, "Type") && name == "GetTypeFromHandle" {
            Some(TypeConstraint::ManagedValue {
                ty: TypeKey::new("mscorlib.dll", "System", "RuntimeTypeHandle"),
                evidence: call_expression.evidence.clone(),
            })
        } else {
            None
        }
    }

    fn is_system_type(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_system_type_name(Some(key), "Type")
            }
            _ => false,
        }
    }

    fn is_system_type_name(ty: Option<&TypeKey>, name: &str) -> bool {
        ty.is_some_and(|key| key.namespace.as_ref() == "System" && key.name.as_ref() == name)
    }
}
