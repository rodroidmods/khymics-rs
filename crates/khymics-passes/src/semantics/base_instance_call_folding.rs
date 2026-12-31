//! Port of `Khymics.Decompiler/Semantics/BaseInstanceCallFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IVirtualDispatchResolver;

#[derive(Clone, Debug)]
pub struct BaseInstanceCallFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把对 `this` 的别名调用还原成 `CallDispatch::Base` 的 `base.M()`。
pub struct BaseInstanceCallFolding;

type ExprRef = Arc<SemanticExpression>;

struct RewriteState<'a> {
    current: &'a MethodKey,
    resolver: Option<&'a dyn IVirtualDispatchResolver>,
    // `Cell` because `SemanticExpression::map_operands` takes an `Fn` closure.
    folded: std::cell::Cell<i32>,
}

impl BaseInstanceCallFolding {
    pub fn apply(
        method: SemanticMethod,
        resolver: Option<&dyn IVirtualDispatchResolver>,
    ) -> BaseInstanceCallFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::BASE_CALL) {
            return BaseInstanceCallFoldingResult {
                method,
                folded: 0,
            };
        }
        let this_aliases = Self::this_alias_locals(&method, None);
        let state = RewriteState {
            current: &method.method,
            resolver,
            folded: std::cell::Cell::new(0),
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| Self::rewrite_statement(statement, &this_aliases, &state))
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
        if state.folded.get() == 0 {
            BaseInstanceCallFoldingResult { method, folded: 0 }
        } else {
            BaseInstanceCallFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: state.folded.get(),
            }
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        this_aliases: &IndexSet<i32>,
        state: &RewriteState,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let next_target = Self::rewrite(target, this_aliases, state);
                let next_value = Self::rewrite(value, this_aliases, state);
                if Arc::ptr_eq(&next_target, target) && Arc::ptr_eq(&next_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: next_target,
                            value: next_value,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let next = Self::rewrite(value, this_aliases, state);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: next },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let next = Self::rewrite(value, this_aliases, state);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return { value: Some(next) },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let next = Self::rewrite(value, this_aliases, state);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: next,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let next = Self::rewrite(condition, this_aliases, state);
                if Arc::ptr_eq(&next, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: next,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    fn rewrite(
        expression: &ExprRef,
        this_aliases: &IndexSet<i32>,
        state: &RewriteState,
    ) -> ExprRef {
        if matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && let Some(marked) = Self::try_mark_base(expression, this_aliases, state)
        {
            state.folded.set(state.folded.get() + 1);
            let SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } = &marked.kind
            else {
                unreachable!()
            };
            let next_receiver = receiver
                .as_ref()
                .map(|receiver| Self::rewrite(receiver, this_aliases, state));
            let next_arguments = Self::rewrite_arguments(arguments, this_aliases, state);
            return Self::with_call_children(&marked, next_receiver, next_arguments);
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let next_receiver = receiver
                    .as_ref()
                    .map(|receiver| Self::rewrite(receiver, this_aliases, state));
                let next_arguments = Self::rewrite_arguments(arguments, this_aliases, state);
                let receiver_unchanged = match (&next_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if receiver_unchanged && Arc::ptr_eq(&next_arguments, arguments) {
                    expression.clone()
                } else {
                    Self::with_call_children(expression, next_receiver, next_arguments)
                }
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let next_receiver = receiver
                    .as_ref()
                    .map(|receiver| Self::rewrite(receiver, this_aliases, state));
                let unchanged = match (&next_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if unchanged {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: next_receiver,
                            is_static: *is_static,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let next_left = Self::rewrite(left, this_aliases, state);
                let next_right = Self::rewrite(right, this_aliases, state);
                if Arc::ptr_eq(&next_left, left) && Arc::ptr_eq(&next_right, right) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: next_left,
                            right: next_right,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let next = Self::rewrite(operand, this_aliases, state);
                if Arc::ptr_eq(&next, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: next,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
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
                let next_arguments = Self::rewrite_arguments(arguments, this_aliases, state);
                if Arc::ptr_eq(&next_arguments, arguments) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: next_arguments,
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
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let next_arguments = Self::rewrite_arguments(arguments, this_aliases, state);
                if Arc::ptr_eq(&next_arguments, arguments) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: next_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::NewArray { .. } => {
                SemanticExpression::map_operands(expression, &|item: ExprRef| {
                    Self::rewrite(&item, this_aliases, state)
                })
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let next_array = Self::rewrite(array, this_aliases, state);
                let next_index = Self::rewrite(index, this_aliases, state);
                let next_second = second
                    .as_ref()
                    .map(|second| Self::rewrite(second, this_aliases, state));
                let next_extra = Self::rewrite_arguments(extra_indices, this_aliases, state);
                let second_unchanged = match (&next_second, second) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if Arc::ptr_eq(&next_array, array)
                    && Arc::ptr_eq(&next_index, index)
                    && second_unchanged
                    && Arc::ptr_eq(&next_extra, extra_indices)
                {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: next_array,
                            index: next_index,
                            second: next_second,
                            extra_indices: next_extra,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Dereference { pointer } => {
                let next = Self::rewrite(pointer, this_aliases, state);
                if Arc::ptr_eq(&next, pointer) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Dereference { pointer: next },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::AddressOf { target } => {
                let next = Self::rewrite(target, this_aliases, state);
                if Arc::ptr_eq(&next, target) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::AddressOf { target: next },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::StackAlloc {
                element_type,
                count,
            } => {
                let next = Self::rewrite(count, this_aliases, state);
                if Arc::ptr_eq(&next, count) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::StackAlloc {
                            element_type: element_type.clone(),
                            count: next,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let next = Self::rewrite(inner, this_aliases, state);
                if Arc::ptr_eq(&next, inner) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Await { expression: next },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                Self::rewrite_lambda(expression, this_aliases, state)
            }
            _ => expression.clone(),
        }
    }

    fn rewrite_lambda(
        expression: &ExprRef,
        this_aliases: &IndexSet<i32>,
        state: &RewriteState,
    ) -> ExprRef {
        let SemanticExpressionKind::Lambda {
            delegate_type,
            parameters,
            body,
            graph,
            type_parameters,
            structured_body,
        } = &expression.kind
        else {
            return expression.clone();
        };
        let mut changed = false;
        let mut next_body = body.clone();
        if !body.is_empty() {
            // C# seeds the lambda scope with the enclosing aliases.
            let body_aliases =
                Self::collect_this_aliases_from_statements(body.iter(), Some(this_aliases));
            let rewritten_body: Vec<SemanticStatement> = body
                .iter()
                .map(|statement| Self::rewrite_statement(statement, &body_aliases, state))
                .collect();
            if rewritten_body[..] != body[..] {
                next_body = Arc::from(rewritten_body);
                changed = true;
            }
        }
        let mut next_graph = graph.clone();
        if let Some(graph) = graph {
            let graph_aliases = Self::this_alias_locals(graph, Some(this_aliases));
            let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
            for block in &graph.blocks {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .map(|statement| Self::rewrite_statement(statement, &graph_aliases, state))
                    .collect();
                if !SemanticStatement::slice_ptr_eq(&statements, &block.statements) {
                    rewritten_blocks.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            statements,
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }
            if !rewritten_blocks.is_empty() {
                next_graph = Some(Arc::new(SemanticReachability::keep_reachable(
                    graph,
                    &rewritten_blocks,
                )));
                changed = true;
            }
        }
        if !changed {
            return expression.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Lambda {
                delegate_type: delegate_type.clone(),
                parameters: parameters.clone(),
                body: next_body,
                graph: next_graph,
                type_parameters: type_parameters.clone(),
                structured_body: structured_body.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn rewrite_arguments(
        arguments: &Arc<[SemanticExpression]>,
        this_aliases: &IndexSet<i32>,
        state: &RewriteState,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            let next = Self::rewrite(&argument_arc, this_aliases, state);
            if !Arc::ptr_eq(&next, &argument_arc) {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn try_mark_base(
        expression: &ExprRef,
        this_aliases: &IndexSet<i32>,
        state: &RewriteState,
    ) -> Option<ExprRef> {
        let SemanticExpressionKind::Call {
            method: Some(callee),
            receiver,
            arguments,
            dispatch: CallDispatch::Direct,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if matches!(callee.name.as_ref(), ".ctor" | ".cctor")
            || TypeKey::same_definition(&callee.declaring_type, &state.current.declaring_type)
            || !Self::is_this(receiver.as_ref(), this_aliases)
            || !(Self::current_type_overrides(state.current, &callee.name, state.resolver)
                || state.resolver.is_some_and(|resolver| {
                    resolver.is_virtual_instance_method(&callee.declaring_type, &callee.name)
                }))
        {
            return None;
        }
        Some(Self::with_call_dispatch(
            expression,
            receiver.clone(),
            arguments.clone(),
            CallDispatch::Base,
        ))
    }

    fn with_call_dispatch(
        expression: &ExprRef,
        receiver: Option<ExprRef>,
        arguments: Arc<[SemanticExpression]>,
        dispatch: CallDispatch,
    ) -> ExprRef {
        let rebuilt = Self::with_call_children(expression, receiver, arguments);
        match &rebuilt.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                receiver,
                arguments,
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
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.clone(),
                    arguments: arguments.clone(),
                    dispatch,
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
                ty: rebuilt.ty.clone(),
                evidence: rebuilt.evidence.clone(),
            }),
            _ => rebuilt,
        }
    }

    fn with_call_children(
        expression: &ExprRef,
        receiver: Option<ExprRef>,
        arguments: Arc<[SemanticExpression]>,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
            method,
            display_name,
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
        } = &expression.kind
        else {
            return expression.clone();
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver,
                arguments,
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

    fn this_alias_locals(
        method: &SemanticMethod,
        inherited: Option<&IndexSet<i32>>,
    ) -> IndexSet<i32> {
        Self::collect_this_aliases_from_statements(
            method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter()),
            inherited,
        )
    }

    /// 在所有赋值点上值都恒为 `this`（或其同类别名局部）的局部集合（不动点）。
    fn collect_this_aliases_from_statements<'a>(
        statements: impl Iterator<Item = &'a SemanticStatement> + Clone,
        inherited_aliases: Option<&IndexSet<i32>>,
    ) -> IndexSet<i32> {
        let mut all_assigns: IndexMap<i32, Vec<ExprRef>> = IndexMap::new();
        let mut mutated_by_address: IndexSet<i32> = IndexSet::new();
        for statement in statements.clone() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                all_assigns.entry(*id).or_default().push(value.clone());
            }
            for expr in SemanticExpressionWalk::all_statement(statement) {
                match &expr.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                            unreachable!()
                        };
                        mutated_by_address.insert(*id);
                    }
                    SemanticExpressionKind::Unary { operator, operand }
                        if matches!(operator.as_ref(), "addr" | "address_of" | "byref")
                            && matches!(operand.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let SemanticExpressionKind::Local { id, .. } = &operand.kind else {
                            unreachable!()
                        };
                        mutated_by_address.insert(*id);
                    }
                    SemanticExpressionKind::Call {
                        structure_return: Some(sret),
                        ..
                    } if matches!(sret.kind, SemanticExpressionKind::Local { .. }) => {
                        let SemanticExpressionKind::Local { id, .. } = &sret.kind else {
                            unreachable!()
                        };
                        mutated_by_address.insert(*id);
                    }
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } if !parameter_types.is_empty() => {
                        for (arg, param_ty) in arguments.iter().zip(parameter_types.iter()) {
                            if matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                                && let SemanticExpressionKind::Local { id, .. } = &arg.kind
                            {
                                mutated_by_address.insert(*id);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut aliases: IndexSet<i32> = all_assigns.keys().copied().collect();
        if let Some(inherited) = inherited_aliases {
            for id in inherited {
                if !all_assigns.contains_key(id) {
                    aliases.insert(*id);
                }
            }
        }
        aliases.retain(|id| !mutated_by_address.contains(id));

        loop {
            let mut changed = false;
            for (id, rhs_list) in &all_assigns {
                if !aliases.contains(id) {
                    continue;
                }
                let still_alias = rhs_list.iter().all(|rhs| {
                    matches!(&rhs.kind, SemanticExpressionKind::Parameter { index: -1, .. })
                        || matches!(&rhs.kind, SemanticExpressionKind::Local { id: other, .. } if aliases.contains(other))
                });
                if !still_alias {
                    aliases.shift_remove(id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        aliases
    }

    fn is_this(expression: Option<&ExprRef>, this_aliases: &IndexSet<i32>) -> bool {
        match expression.map(|e| &e.kind) {
            Some(SemanticExpressionKind::Parameter { index: -1, .. }) => true,
            Some(SemanticExpressionKind::Local { id, .. }) => this_aliases.contains(id),
            _ => false,
        }
    }

    fn current_type_overrides(
        current: &MethodKey,
        name: &str,
        resolver: Option<&dyn IVirtualDispatchResolver>,
    ) -> bool {
        if resolver.is_some_and(|resolver| {
            resolver.type_declares_instance_method(&current.declaring_type, name)
        }) {
            return true;
        }
        // 没有方法表时：正在编译的方法与被调方法同名，就是 Unity 生命周期里最常见的 `base.Awake()`。
        current.name.as_ref() == name
    }
}
