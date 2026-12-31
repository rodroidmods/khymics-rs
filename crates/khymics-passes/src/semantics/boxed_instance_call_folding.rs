//! Port of `Khymics.Decompiler/Semantics/BoxedInstanceCallFolding.cs`.
//!
//! NOTE(port): `IsMetadataUsage` in C# also consults
//! `FactDbVirtualDispatchResolver.TryParseUsageName` (private in the ported
//! `semantic_call_names`); the `metadata.`/`got.` prefixes plus the type-usage
//! parse cover the same names here.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    CallDispatch, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::instance_offset_fields::InstanceOffsetFields;
use super::semantic_call_names::SemanticCallNames;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

#[derive(Clone, Debug)]
pub struct BoxedInstanceCallFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 值类型装箱后调 `object` 方法（ToString / GetHashCode / Equals / GetType）的还原。
pub struct BoxedInstanceCallFolding;

const OBJECT_METHODS: [&str; 4] = ["ToString", "GetHashCode", "Equals", "GetType"];

type ExprRef = Arc<SemanticExpression>;
type Assignments = IndexMap<i32, ExprRef>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct BoxSlot {
    base_id: i32,
    offset: i64,
}

#[derive(Clone, Debug)]
struct DeferredBoxWrite {
    block_id: i32,
    statement_index: usize,
    replace_statement: bool,
    statement: SemanticStatement,
}

#[derive(Clone, Debug)]
struct BoxedCallMatch {
    receiver: ExprRef,
    declaring_type: TypeKey,
    dispatch: CallDispatch,
    sites: Vec<BoxSite>,
    extra_consumed_store: Option<(i32, usize)>,
    deferred_writes: Option<Vec<DeferredBoxWrite>>,
}

#[derive(Clone, Debug)]
struct BoxSite {
    slot: BoxSlot,
    ty: TypeKey,
    block_id: i32,
    store_index: usize,
    payload: Option<ExprRef>,
    payload_index: Option<usize>,
    merged_payloads: Vec<(i32, usize, ExprRef)>,
}

struct State<'a> {
    assignments: &'a Assignments,
    boxes: Vec<BoxSite>,
    consumed: IndexSet<(i32, usize)>,
    deferred_writes: Vec<DeferredBoxWrite>,
    method: &'a SemanticMethod,
    blocks: &'a IndexMap<i32, SemanticBlock>,
    predecessors: IndexMap<i32, Vec<i32>>,
    next_local: i32,
    folded: i32,
}

impl BoxedInstanceCallFolding {
    pub fn apply(method: SemanticMethod) -> BoxedInstanceCallFoldingResult {
        let assignments = Self::single_assignments(&method);
        let next_local_max = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(khymics_core::ir::SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(-1)
            + 1;
        let predecessors = Self::predecessors(&method);
        let blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let (boxes, next_local_after_collect) =
            Self::collect_boxes(&method, &assignments, next_local_max);
        if boxes.is_empty() {
            return BoxedInstanceCallFoldingResult { method, folded: 0 };
        }

        let mut state = State {
            assignments: &assignments,
            boxes: boxes.clone(),
            consumed: IndexSet::new(),
            deferred_writes: Vec::new(),
            method: &method,
            blocks: &blocks,
            predecessors,
            next_local: next_local_after_collect,
            folded: 0,
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .map(|(index, statement)| {
                    Self::rewrite_statement(statement, block, index, &mut state)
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
        if state.folded == 0 {
            return BoxedInstanceCallFoldingResult { method, folded: 0 };
        }

        let replaced_by_deferred: IndexSet<(i32, usize)> = state
            .deferred_writes
            .iter()
            .filter(|write| write.replace_statement)
            .map(|write| (write.block_id, write.statement_index))
            .collect();
        for site in &boxes {
            if site.merged_payloads.is_empty()
                || !state.consumed.contains(&(site.block_id, site.store_index))
            {
                continue;
            }
            let Some(payload) = &site.payload else {
                continue;
            };
            for (block_id, index, value) in &site.merged_payloads {
                if replaced_by_deferred.contains(&(*block_id, *index)) {
                    continue;
                }
                let base = rewritten
                    .get(block_id)
                    .cloned()
                    .unwrap_or_else(|| blocks[block_id].clone());
                let mut statements: Vec<SemanticStatement> = base.statements.to_vec();
                statements[*index] = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: payload.clone(),
                        value: value.clone(),
                    },
                    evidence: base.statements[*index].evidence.clone(),
                };
                rewritten.insert(
                    *block_id,
                    SemanticBlock::with_exception_successors(
                        base.id,
                        statements,
                        base.exception_successors.clone(),
                    ),
                );
            }
        }

        if !state.deferred_writes.is_empty() {
            let deferred = std::mem::take(&mut state.deferred_writes);
            let consumed = state.consumed.clone();
            return BoxedInstanceCallFoldingResult {
                method: Self::finalize_blocks(&method, rewritten, &blocks, &deferred, &consumed),
                folded: state.folded,
            };
        }

        let replaced = SemanticReachability::keep_reachable(&method, &rewritten);
        BoxedInstanceCallFoldingResult {
            method: Self::strip_consumed_stores(&replaced, &state.consumed),
            folded: state.folded,
        }
    }

    fn supports_boxed_call_arity(method_name: &str, user_arg_count: i32) -> bool {
        match method_name {
            "GetHashCode" | "GetType" => user_arg_count == 0,
            "Equals" => user_arg_count == 1,
            "ToString" => user_arg_count <= 2,
            _ => false,
        }
    }

    pub fn is_object_method(method_name: &str) -> bool {
        OBJECT_METHODS.contains(&method_name)
    }

    fn system_object() -> TypeKey {
        TypeKey::new("mscorlib.dll", "System", "Object")
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        block: &SemanticBlock,
        statement_index: usize,
        state: &mut State,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite(value, block, statement_index, state),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite(value, block, statement_index, state),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite(value, block, statement_index, state)),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite(
        expression: &ExprRef,
        block: &SemanticBlock,
        statement_index: usize,
        state: &mut State,
    ) -> ExprRef {
        if let SemanticExpressionKind::Call {
            receiver: Some(receiver),
            ..
        } = &expression.kind
        {
            let call_method_name = Self::call_method_name(expression);
            let user_args: Vec<ExprRef> = match &expression.kind {
                SemanticExpressionKind::Call { arguments, .. } => arguments
                    .iter()
                    .map(|a| Arc::new(a.clone()))
                    .filter(|arg| !Self::is_metadata_usage(arg))
                    .collect(),
                _ => Vec::new(),
            };
            if OBJECT_METHODS.contains(&call_method_name.as_str())
                && Self::supports_boxed_call_arity(&call_method_name, user_args.len() as i32)
                && let Some(matched) = Self::try_boxed_call(receiver, block, statement_index, state)
            {
                state.folded += 1;
                Self::consume(&matched, state);
                let rewritten_args: Arc<[SemanticExpression]> = Arc::from(
                    user_args
                        .iter()
                        .map(|arg| (*Self::rewrite(arg, block, statement_index, state)).clone())
                        .collect::<Vec<_>>(),
                );
                return Self::with_call(
                    expression,
                    matched.receiver.clone(),
                    Some(MethodKey::new(
                        matched.declaring_type.clone(),
                        call_method_name.clone(),
                    )),
                    Arc::from(call_method_name.as_str()),
                    matched.dispatch,
                    rewritten_args,
                );
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && matches!(name.as_ref(), "call.unknown" | "call.indirect")
            && let Some(intrinsic_method_name) = SemanticCallNames::method_name(Some(expression))
            && OBJECT_METHODS.contains(&intrinsic_method_name.as_str())
        {
            let user_arguments = Self::user_arguments(expression);
            if !user_arguments.is_empty()
                && Self::supports_boxed_call_arity(
                    &intrinsic_method_name,
                    user_arguments.len() as i32 - 1,
                )
                && let Some(matched) =
                    Self::try_boxed_call(&user_arguments[0], block, statement_index, state)
            {
                state.folded += 1;
                Self::consume(&matched, state);
                let rewritten_extra: Arc<[SemanticExpression]> = Arc::from(
                    user_arguments[1..]
                        .iter()
                        .map(|arg| (*Self::rewrite(arg, block, statement_index, state)).clone())
                        .collect::<Vec<_>>(),
                );
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Call {
                        method: Some(MethodKey::new(
                            matched.declaring_type.clone(),
                            intrinsic_method_name.clone(),
                        )),
                        display_name: Arc::from(intrinsic_method_name.as_str()),
                        receiver: Some(matched.receiver.clone()),
                        arguments: rewritten_extra,
                        dispatch: matched.dispatch,
                        parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                        structure_return: None,
                        inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
                        inlined_field: None,
                        hidden_method_info: None,
                        runtime_method_stack_offset: None,
                        generic_arguments_proven: false,
                        instance_value_return: None,
                        usage_instance: None,
                        receiver_read: None,
                        limited_argument: None,
                        is_fully_shared_callee: false,
                        shared_generic_pointer_param_mask: 0,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Call { .. } => Self::with_call_children(
                expression,
                Self::rewrite_receiver(expression, block, statement_index, state),
                Self::rewrite_arguments(expression, block, statement_index, state),
            ),
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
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
                    unreachable!()
                };
                let rewritten: Vec<SemanticExpression> = arguments
                    .iter()
                    .map(|a| {
                        (*Self::rewrite(&Arc::new(a.clone()), block, statement_index, state))
                            .clone()
                    })
                    .collect();
                if rewritten[..] == arguments[..] {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: Arc::from(rewritten),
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
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Self::rewrite(r, block, statement_index, state)),
                    is_static: *is_static,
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
                    left: Self::rewrite(left, block, statement_index, state),
                    right: Self::rewrite(right, block, statement_index, state),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite(operand, block, statement_index, state),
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
                    arguments: Self::rewrite_arguments_list(
                        arguments,
                        block,
                        statement_index,
                        state,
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
                    array: Self::rewrite(array, block, statement_index, state),
                    index: Self::rewrite(index, block, statement_index, state),
                    second: second
                        .as_ref()
                        .map(|s| Self::rewrite(s, block, statement_index, state)),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        }
    }

    fn call_method_name(expression: &ExprRef) -> String {
        match &expression.kind {
            SemanticExpressionKind::Call {
                display_name,
                method,
                ..
            } => Self::simple_name(Some(display_name)).unwrap_or_else(|| {
                method
                    .as_ref()
                    .map(|m| m.name.to_string())
                    .unwrap_or_default()
            }),
            _ => String::new(),
        }
    }

    fn rewrite_receiver(
        expression: &ExprRef,
        block: &SemanticBlock,
        statement_index: usize,
        state: &mut State,
    ) -> Option<ExprRef> {
        match &expression.kind {
            SemanticExpressionKind::Call { receiver, .. } => receiver
                .as_ref()
                .map(|r| Self::rewrite(r, block, statement_index, state)),
            _ => None,
        }
    }

    fn rewrite_arguments(
        expression: &ExprRef,
        block: &SemanticBlock,
        statement_index: usize,
        state: &mut State,
    ) -> Arc<[SemanticExpression]> {
        match &expression.kind {
            SemanticExpressionKind::Call { arguments, .. } => {
                Self::rewrite_arguments_list(arguments, block, statement_index, state)
            }
            _ => Arc::from(Vec::<SemanticExpression>::new()),
        }
    }

    fn rewrite_arguments_list(
        expressions: &Arc<[SemanticExpression]>,
        block: &SemanticBlock,
        statement_index: usize,
        state: &mut State,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        Arc::from(
            expressions
                .iter()
                .map(|e| {
                    (*Self::rewrite(&Arc::new(e.clone()), block, statement_index, state)).clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn collect_boxes(
        method: &SemanticMethod,
        assignments: &Assignments,
        mut next_local: i32,
    ) -> (Vec<BoxSite>, i32) {
        let mut boxes: Vec<BoxSite> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                else {
                    continue;
                };
                if name.as_ref() != "store.compound" || arguments.len() < 3 {
                    continue;
                }
                // 哨兵必须是 UINTPTR_MAX。
                if arguments.len() < 2
                    || SemanticConstants::try_int64(&arguments[1]) != Some(-1)
                    || Self::try_type_usage(&arguments[0], assignments).is_none()
                    || Self::try_slot(arguments, assignments).is_none()
                {
                    continue;
                }
                let ty = Self::try_type_usage(&arguments[0], assignments).unwrap();
                let slot = Self::try_slot(arguments, assignments).unwrap();
                let (mut payload, payload_index) =
                    Self::find_payload_in_block(block, &slot, index, assignments);
                let mut merged: Vec<(i32, usize, ExprRef)> = Vec::new();
                if payload.is_none()
                    && let Some(before) =
                        Self::find_payloads_before_block(method, block, &slot, assignments)
                    && !before.is_empty()
                {
                    if before
                        .iter()
                        .all(|write| Self::same_boxed_value(&write.2, &before[0].2))
                    {
                        payload = Some(before[0].2.clone());
                    } else {
                        // 各路写的是不同的值：汇合到一个新局部，调用的接收者就是它。
                        payload = Some(Arc::new(SemanticExpression::local(
                            next_local,
                            None,
                            TypeConstraint::ManagedValue {
                                ty: ty.clone(),
                                evidence: statement.evidence.clone(),
                            },
                            statement.evidence.clone(),
                        )));
                        next_local += 1;
                        merged = before;
                    }
                }
                boxes.push(BoxSite {
                    slot,
                    ty,
                    block_id: block.id,
                    store_index: index,
                    payload,
                    payload_index,
                    merged_payloads: merged,
                });
            }
        }
        (boxes, next_local)
    }

    fn try_slot(arguments: &[SemanticExpression], assignments: &Assignments) -> Option<BoxSlot> {
        if arguments.len() == 4
            && let Some(dest) = Self::try_local_id(&arguments[2], assignments)
            && let Some(offset) = SemanticConstants::try_int64(&arguments[3])
        {
            return Some(BoxSlot {
                base_id: dest,
                offset,
            });
        }
        if arguments.len() == 3
            && let Some(dest_at) = Self::try_local_id(&arguments[1], assignments)
            && let Some(at) = SemanticConstants::try_int64(&arguments[2])
        {
            return Some(BoxSlot {
                base_id: dest_at,
                offset: at,
            });
        }
        if arguments.len() == 3
            && let Some(boxed) = Self::try_local_id(&arguments[2], assignments)
            && SemanticConstants::try_int64(&arguments[1]).is_some()
        {
            return Some(BoxSlot {
                base_id: boxed,
                offset: 0,
            });
        }
        None
    }

    fn try_box_slot(
        expression: &ExprRef,
        block: &SemanticBlock,
        statement_index: usize,
        assignments: &Assignments,
    ) -> Option<BoxSlot> {
        if let Some(slot) = Self::try_pointer_add(expression, assignments)
            .or_else(|| Self::try_pointer_add(&Self::unwrap(expression, assignments), assignments))
        {
            return Some(slot);
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(defined) = Self::preceding_definition(*id, block, statement_index)
        {
            if let Some(slot) = Self::try_pointer_add(&defined, assignments) {
                return Some(slot);
            }
            if let Some(boxed) = Self::try_local_id(&defined, assignments) {
                return Some(BoxSlot {
                    base_id: boxed,
                    offset: 0,
                });
            }
        }
        None
    }

    fn preceding_definition(
        local_id: i32,
        block: &SemanticBlock,
        statement_index: usize,
    ) -> Option<ExprRef> {
        for statement in block.statements[..statement_index.min(block.statements.len())]
            .iter()
            .rev()
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                return Some(value.clone());
            }
        }
        None
    }

    fn try_pointer_add(expression: &ExprRef, assignments: &Assignments) -> Option<BoxSlot> {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if let Some(left_id) = Self::try_local_id(left, assignments)
                    && let Some(right_off) = SemanticConstants::try_int64(right)
                {
                    return Some(BoxSlot {
                        base_id: left_id,
                        offset: right_off,
                    });
                }
                if let Some(right_id) = Self::try_local_id(right, assignments)
                    && let Some(left_off) = SemanticConstants::try_int64(left)
                {
                    return Some(BoxSlot {
                        base_id: right_id,
                        offset: left_off,
                    });
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                let base_id = Self::try_local_id(&arguments[0], assignments)?;
                let offset = SemanticConstants::try_int64(&arguments[1])?;
                Some(BoxSlot { base_id, offset })
            }
            _ => None,
        }
    }

    fn try_type_usage(
        expression: &SemanticExpression,
        assignments: &Assignments,
    ) -> Option<TypeKey> {
        let mut current = Self::unwrap(&Arc::new(expression.clone()), assignments);
        if let Some(token) = Self::is_get_type_from_handle(&current) {
            current = Self::unwrap(&token, assignments);
        }
        if let Some(token_type) = Self::try_type_token(&current)
            && !Self::is_system_type_name(&token_type)
        {
            return Some(token_type);
        }
        let resolved = match &current.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            _ => None,
        }?;
        if resolved.name.is_empty() || Self::is_system_type_name(&resolved) {
            return None;
        }
        Some(resolved)
    }

    fn try_type_token(expression: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return None;
        };
        if let Some((assembly, full_name)) = try_parse_type_usage_name(name)
            && let Some(parsed) = type_key_from_full_name(&assembly, &full_name)
            && !Self::is_system_type_name(&parsed)
        {
            return Some(parsed);
        }
        let name = name.strip_prefix("typeof:")?;
        if name.trim().is_empty() {
            return None;
        }
        let from_typeof = type_key_from_full_name("", name)?;
        if Self::is_system_type_name(&from_typeof) {
            return None;
        }
        Some(from_typeof)
    }

    fn is_get_type_from_handle(expression: &ExprRef) -> Option<ExprRef> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if arguments.len() != 1 {
            return None;
        }
        let name = method
            .as_ref()
            .map(|m| m.name.clone())
            .unwrap_or_else(|| display_name.clone());
        if !name.ends_with("GetTypeFromHandle") {
            return None;
        }
        Some(Arc::new(arguments[0].clone()))
    }

    fn is_system_type_name(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && matches!(
                ty.name.as_ref(),
                "Type" | "RuntimeTypeHandle" | "RuntimeType"
            )
    }

    fn try_boxed_call(
        expression: &ExprRef,
        block: &SemanticBlock,
        statement_index: usize,
        state: &mut State,
    ) -> Option<BoxedCallMatch> {
        // 调用接收者就是装箱槽。
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            let direct_slot = BoxSlot {
                base_id: *id,
                offset: 0,
            };
            if let Some(matched) =
                Self::try_tail_merged_header_box(&direct_slot, block, statement_index, state)
            {
                return Some(matched);
            }
            let sites = Self::match_all_reaching_sites(
                &direct_slot,
                block.id,
                statement_index,
                &state.boxes,
                &state.predecessors,
            );
            if let Some(matched) = Self::try_build_sites_match(&sites, state) {
                return Some(matched);
            }
        }

        if let Some(slot) =
            Self::try_box_slot(expression, block, statement_index, state.assignments)
        {
            if let Some(matched) =
                Self::try_tail_merged_header_box(&slot, block, statement_index, state)
            {
                return Some(matched);
            }
            let sites = Self::match_all_reaching_sites(
                &slot,
                block.id,
                statement_index,
                &state.boxes,
                &state.predecessors,
            );
            if let Some(matched) = Self::try_build_sites_match(&sites, state) {
                return Some(matched);
            }
        }

        let SemanticExpressionKind::Local { id: local_id, .. } = &expression.kind else {
            return None;
        };
        let defs = Self::try_reaching_defs(
            *local_id,
            block.id,
            statement_index,
            state.blocks,
            &state.predecessors,
        )?;
        let mut common: Option<ExprRef> = None;
        let mut matched: Vec<BoxSite> = Vec::new();
        for def in &defs {
            let reaching = Self::try_slot_from_definition(&def.0, state.assignments)?;
            let sites = Self::match_all_reaching_sites(
                &reaching,
                def.1,
                usize::MAX,
                &state.boxes,
                &state.predecessors,
            );
            let (next, next_sites) = Self::try_sites_value(&sites)?;
            match &common {
                None => common = Some(next),
                Some(existing) => {
                    if !Self::same_boxed_value(existing, &next) {
                        return None;
                    }
                }
            }
            matched.extend(next_sites);
        }
        let common = common?;
        if matched.is_empty() {
            return None;
        }
        Some(BoxedCallMatch {
            declaring_type: matched[0].ty.clone(),
            receiver: common,
            dispatch: CallDispatch::Direct,
            sites: matched,
            extra_consumed_store: None,
            deferred_writes: None,
        })
    }

    fn try_tail_merged_header_box(
        slot: &BoxSlot,
        block: &SemanticBlock,
        statement_index: usize,
        state: &mut State,
    ) -> Option<BoxedCallMatch> {
        if state.boxes.iter().any(|site| {
            site.slot == *slot && site.block_id == block.id && site.store_index < statement_index
        }) {
            return None;
        }
        let (payload, payload_index) =
            Self::find_payload_in_block(block, slot, statement_index, state.assignments);
        let payload = payload?;
        let call_payload_index = payload_index?;
        if call_payload_index >= statement_index {
            return None;
        }
        let reaching_sites = Self::match_all_reaching_sites(
            slot,
            block.id,
            statement_index,
            &state.boxes,
            &state.predecessors,
        );
        if reaching_sites.is_empty() {
            return None;
        }
        let first_type = reaching_sites[0].ty.clone();
        if reaching_sites
            .iter()
            .all(|site| TypeKey::same_definition(&site.ty, &first_type))
        {
            let receiver = Self::unwrap_enum_payload(&payload);
            return Some(BoxedCallMatch {
                receiver,
                declaring_type: first_type,
                dispatch: CallDispatch::Direct,
                sites: reaching_sites,
                extra_consumed_store: Some((block.id, call_payload_index)),
                deferred_writes: None,
            });
        }

        let SemanticExpressionKind::Local {
            id: payload_local_id,
            ..
        } = &payload.kind
        else {
            return None;
        };
        let payload_local_id = *payload_local_id;
        let payload_local = payload.clone();
        let raw_defs = Self::try_reaching_def_locations(
            payload_local_id,
            block.id,
            call_payload_index,
            state.blocks,
            &state.predecessors,
        )?;
        let mut seen_locations: IndexSet<(i32, usize)> = IndexSet::new();
        let def_locations: Vec<(i32, usize, ExprRef)> = raw_defs
            .into_iter()
            .filter(|def| seen_locations.insert((def.0, def.1)))
            .collect();
        if def_locations.is_empty() {
            return None;
        }
        let mut def_types: Vec<(i32, usize, ExprRef, TypeKey)> = Vec::new();
        for def in &def_locations {
            let sites_at_def = Self::match_all_reaching_sites(
                slot,
                def.0,
                usize::MAX,
                &state.boxes,
                &state.predecessors,
            );
            if sites_at_def.is_empty() {
                return None;
            }
            let branch_type = sites_at_def[0].ty.clone();
            if !sites_at_def
                .iter()
                .all(|site| TypeKey::same_definition(&site.ty, &branch_type))
            {
                return None;
            }
            def_types.push((def.0, def.1, def.2.clone(), branch_type));
        }

        let object_type = TypeConstraint::ManagedReference {
            ty: Some(Self::system_object()),
            evidence: payload.evidence.clone(),
        };
        let boxed_local = SemanticExpression::local(
            state.next_local,
            None,
            object_type,
            payload.evidence.clone(),
        );
        state.next_local += 1;
        let boxed_local_arc = Arc::new(boxed_local.clone());
        let (total_defs, total_reads) =
            Self::count_local_occurrences(state.method, payload_local_id);
        let replace_defs = total_reads == 1 && total_defs == def_types.len() as i32;

        let mut writes: Vec<DeferredBoxWrite> = Vec::new();
        for (def_block_id, def_index, def_expr, branch_type) in &def_types {
            let source_expr = if replace_defs {
                def_expr.clone()
            } else {
                payload_local.clone()
            };
            let typed_source = Self::typed_box_operand(&source_expr, branch_type);
            let evidence = state.blocks[def_block_id].statements[*def_index]
                .evidence
                .clone();
            writes.push(DeferredBoxWrite {
                block_id: *def_block_id,
                statement_index: *def_index,
                replace_statement: replace_defs,
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: boxed_local_arc.clone(),
                        value: typed_source,
                    },
                    evidence,
                },
            });
        }

        Some(BoxedCallMatch {
            receiver: boxed_local_arc,
            declaring_type: Self::system_object(),
            dispatch: CallDispatch::Virtual,
            sites: reaching_sites,
            extra_consumed_store: Some((block.id, call_payload_index)),
            deferred_writes: Some(writes),
        })
    }

    fn typed_box_operand(expression: &ExprRef, box_type: &TypeKey) -> ExprRef {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(owner),
            ..
        } = &expression.kind
            && key.name.as_ref() == "value__"
            && Self::same_type(&owner.ty, box_type)
        {
            return owner.clone();
        }
        if Self::same_type(&expression.ty, box_type) {
            return expression.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("cast"),
                operand: expression.clone(),
            },
            ty: TypeConstraint::ManagedValue {
                ty: box_type.clone(),
                evidence: expression.evidence.clone(),
            },
            evidence: expression.evidence.clone(),
        })
    }

    fn match_all_reaching_sites(
        slot: &BoxSlot,
        block_id: i32,
        before_statement_index: usize,
        boxes: &[BoxSite],
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Vec<BoxSite> {
        let in_block = boxes
            .iter()
            .filter(|site| {
                site.slot == *slot
                    && site.block_id == block_id
                    && site.store_index < before_statement_index
            })
            .max_by_key(|site| site.store_index)
            .cloned();
        if let Some(in_block) = in_block {
            return vec![in_block];
        }
        let Some(direct_preds) = predecessors.get(&block_id) else {
            return Vec::new();
        };
        if direct_preds.is_empty() {
            return Vec::new();
        }
        let mut seen: IndexSet<i32> = IndexSet::new();
        seen.insert(block_id);
        let mut pending: Vec<i32> = direct_preds.clone();
        let mut found: Vec<BoxSite> = Vec::new();
        let mut found_keys: IndexSet<(i32, usize)> = IndexSet::new();
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            if seen.len() > 256 {
                return Vec::new();
            }
            let site = boxes
                .iter()
                .filter(|candidate| candidate.slot == *slot && candidate.block_id == id)
                .max_by_key(|candidate| candidate.store_index)
                .cloned();
            if let Some(site) = site {
                if found_keys.insert((site.block_id, site.store_index)) {
                    found.push(site);
                }
                continue;
            }
            let Some(preds) = predecessors.get(&id) else {
                return Vec::new();
            };
            if preds.is_empty() {
                return Vec::new();
            }
            pending.extend(preds.iter().copied());
        }
        found
    }

    fn try_reaching_def_locations(
        local_id: i32,
        block_id: i32,
        before: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Option<Vec<(i32, usize, ExprRef)>> {
        let mut defs: Vec<(i32, usize, ExprRef)> = Vec::new();
        let mut walking: IndexSet<i32> = IndexSet::new();
        if Self::collect_reaching_locations(
            local_id,
            block_id,
            before,
            blocks,
            predecessors,
            &mut walking,
            &mut defs,
        ) && !defs.is_empty()
        {
            Some(defs)
        } else {
            None
        }
    }

    fn collect_reaching_locations(
        local_id: i32,
        block_id: i32,
        before: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        walking: &mut IndexSet<i32>,
        defs: &mut Vec<(i32, usize, ExprRef)>,
    ) -> bool {
        let Some(block) = blocks.get(&block_id) else {
            return false;
        };
        let limit = before.min(block.statements.len());
        for index in (0..limit).rev() {
            if let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                defs.push((block_id, index, value.clone()));
                return true;
            }
        }
        if !walking.insert(block_id) {
            return true;
        }
        let Some(preds) = predecessors.get(&block_id) else {
            return false;
        };
        if preds.is_empty() {
            return false;
        }
        for pred in preds.clone() {
            let Some(pred_block) = blocks.get(&pred) else {
                return false;
            };
            if !Self::collect_reaching_locations(
                local_id,
                pred,
                pred_block.statements.len(),
                blocks,
                predecessors,
                walking,
                defs,
            ) {
                return false;
            }
        }
        true
    }

    fn count_local_occurrences(method: &SemanticMethod, local_id: i32) -> (i32, i32) {
        let mut definitions = 0;
        let mut reads = 0;
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                {
                    definitions += 1;
                }
                reads += khymics_core::ir::SemanticExpressionWalk::all(Some(value))
                    .iter()
                    .filter(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
                    .count() as i32;
                continue;
            }
            reads += khymics_core::ir::SemanticExpressionWalk::all_statement(statement)
                .iter()
                .filter(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
                .count() as i32;
        }
        (definitions, reads)
    }

    fn try_slot_from_definition(
        expression: &ExprRef,
        assignments: &Assignments,
    ) -> Option<BoxSlot> {
        Self::try_pointer_add(expression, assignments)
            .or_else(|| Self::try_pointer_add(&Self::unwrap(expression, assignments), assignments))
            .or_else(|| {
                Self::try_local_id(expression, assignments).map(|boxed| BoxSlot {
                    base_id: boxed,
                    offset: 0,
                })
            })
    }

    fn try_build_sites_match(sites: &[BoxSite], state: &mut State) -> Option<BoxedCallMatch> {
        if sites.is_empty() {
            return None;
        }
        let first_type = sites[0].ty.clone();
        let same_type = sites
            .iter()
            .all(|site| TypeKey::same_definition(&site.ty, &first_type));
        if same_type && let Some((single_value, matched_sites)) = Self::try_sites_value(sites) {
            return Some(BoxedCallMatch {
                receiver: single_value,
                declaring_type: first_type,
                dispatch: CallDispatch::Direct,
                sites: matched_sites,
                extra_consumed_store: None,
                deferred_writes: None,
            });
        }
        if sites.len() < 2 {
            return None;
        }
        for site in sites {
            if site.payload.is_none()
                || (site.payload_index.is_none() && site.merged_payloads.is_empty())
            {
                return None;
            }
        }
        let evidence = state.blocks[&sites[0].block_id].statements[sites[0].store_index]
            .evidence
            .clone();
        let merged_type = if same_type {
            TypeConstraint::ManagedValue {
                ty: first_type.clone(),
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(Self::system_object()),
                evidence: evidence.clone(),
            }
        };
        let merged_local =
            SemanticExpression::local(state.next_local, None, merged_type, evidence.clone());
        state.next_local += 1;
        let merged_local_arc = Arc::new(merged_local);
        let mut writes: Vec<DeferredBoxWrite> = Vec::new();
        let mut written_locations: IndexSet<(i32, usize)> = IndexSet::new();
        for site in sites {
            if !site.merged_payloads.is_empty() {
                for (m_block_id, m_index, m_value) in &site.merged_payloads {
                    if !written_locations.insert((*m_block_id, *m_index)) {
                        continue;
                    }
                    let rhs = if same_type {
                        Self::unwrap_enum_payload(m_value)
                    } else {
                        Self::typed_box_operand(m_value, &site.ty)
                    };
                    writes.push(DeferredBoxWrite {
                        block_id: *m_block_id,
                        statement_index: *m_index,
                        replace_statement: true,
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: merged_local_arc.clone(),
                                value: rhs,
                            },
                            evidence: state.blocks[m_block_id].statements[*m_index]
                                .evidence
                                .clone(),
                        },
                    });
                }
            } else if let (Some(p_index), Some(p_value)) =
                (site.payload_index, site.payload.clone())
            {
                if !written_locations.insert((site.block_id, p_index)) {
                    continue;
                }
                let rhs = if same_type {
                    Self::unwrap_enum_payload(&p_value)
                } else {
                    Self::typed_box_operand(&p_value, &site.ty)
                };
                writes.push(DeferredBoxWrite {
                    block_id: site.block_id,
                    statement_index: p_index,
                    replace_statement: true,
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: merged_local_arc.clone(),
                            value: rhs,
                        },
                        evidence: state.blocks[&site.block_id].statements[p_index]
                            .evidence
                            .clone(),
                    },
                });
            }
        }
        if writes.is_empty() {
            return None;
        }
        Some(BoxedCallMatch {
            receiver: merged_local_arc,
            declaring_type: if same_type {
                first_type
            } else {
                Self::system_object()
            },
            dispatch: if same_type {
                CallDispatch::Direct
            } else {
                CallDispatch::Virtual
            },
            sites: sites.to_vec(),
            extra_consumed_store: None,
            deferred_writes: Some(writes),
        })
    }

    fn unwrap_enum_payload(payload: &ExprRef) -> ExprRef {
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(owner),
            ..
        } = &payload.kind
            && key.name.as_ref() == "value__"
        {
            return owner.clone();
        }
        payload.clone()
    }

    fn try_sites_value(sites: &[BoxSite]) -> Option<(ExprRef, Vec<BoxSite>)> {
        if sites.is_empty() {
            return None;
        }
        let mut common: Option<ExprRef> = None;
        for site in sites {
            let next = Self::find_boxed_value(site)?;
            match &common {
                None => common = Some(next),
                Some(existing) => {
                    if !Self::same_boxed_value(existing, &next) {
                        return None;
                    }
                }
            }
        }
        Some((common?, sites.to_vec()))
    }

    fn try_reaching_defs(
        local_id: i32,
        block_id: i32,
        before: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
    ) -> Option<Vec<(ExprRef, i32)>> {
        let mut defs: Vec<(ExprRef, i32)> = Vec::new();
        let mut walking: IndexSet<i32> = IndexSet::new();
        if Self::collect_reaching(
            local_id,
            block_id,
            before,
            blocks,
            predecessors,
            &mut walking,
            &mut defs,
        ) && !defs.is_empty()
        {
            Some(defs)
        } else {
            None
        }
    }

    fn collect_reaching(
        local_id: i32,
        block_id: i32,
        before: usize,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Vec<i32>>,
        walking: &mut IndexSet<i32>,
        defs: &mut Vec<(ExprRef, i32)>,
    ) -> bool {
        let Some(block) = blocks.get(&block_id) else {
            return false;
        };
        let limit = before.min(block.statements.len());
        for index in (0..limit).rev() {
            if let SemanticStatementKind::Assign { target, value } = &block.statements[index].kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                defs.push((value.clone(), block_id));
                return true;
            }
        }
        if !walking.insert(block_id) {
            return true;
        }
        let Some(preds) = predecessors.get(&block_id) else {
            return false;
        };
        if preds.is_empty() {
            return false;
        }
        for pred in preds.clone() {
            let Some(pred_block) = blocks.get(&pred) else {
                return false;
            };
            if !Self::collect_reaching(
                local_id,
                pred,
                pred_block.statements.len(),
                blocks,
                predecessors,
                walking,
                defs,
            ) {
                return false;
            }
        }
        true
    }

    fn find_boxed_value(site: &BoxSite) -> Option<ExprRef> {
        // 绝不退回到"唯一同类型形参"瞎猜。
        site.payload
            .clone()
            .map(|payload| Self::unwrap_enum_payload(&payload))
    }

    fn find_payloads_before_block(
        method: &SemanticMethod,
        block: &SemanticBlock,
        slot: &BoxSlot,
        assignments: &Assignments,
    ) -> Option<Vec<(i32, usize, ExprRef)>> {
        let blocks: IndexMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let predecessors = super::semantic_flow::SemanticFlow::predecessors(method, false, None);
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut pending: Vec<i32> = predecessors.get(&block.id).cloned().unwrap_or_default();
        let mut writes: Vec<(i32, usize, ExprRef)> = Vec::new();
        if pending.is_empty() {
            return None;
        }
        while let Some(id) = pending.pop() {
            if !seen.insert(id) || seen.len() > 64 {
                continue;
            }
            let Some(current) = blocks.get(&id) else {
                continue;
            };
            let mut found = false;
            for index in (0..current.statements.len()).rev() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &current.statements[index].kind
                    && name.as_ref() == "store.unknown"
                    && Self::try_payload_slot(arguments, assignments).is_some_and(|written| {
                        written.base_id == slot.base_id
                            && written.offset - slot.offset == InstanceOffsetFields::OBJECT_HEADER
                    })
                {
                    writes.push((id, index, Arc::new(arguments[0].clone())));
                    found = true;
                    break;
                }
            }
            if found {
                continue;
            }
            let Some(before) = predecessors.get(&id) else {
                return None;
            };
            if before.is_empty() {
                return None;
            }
            pending.extend(before.iter().copied());
        }
        Some(writes)
    }

    fn find_payload_in_block(
        block: &SemanticBlock,
        slot: &BoxSlot,
        compound_index: usize,
        assignments: &Assignments,
    ) -> (Option<ExprRef>, Option<usize>) {
        let mut matches: Vec<(usize, ExprRef, i64)> = Vec::new();
        for (index, statement) in block.statements.iter().enumerate() {
            let SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } = &statement.kind
            else {
                continue;
            };
            if name.as_ref() != "store.unknown" {
                continue;
            }
            let Some(payload) = Self::try_payload_slot(arguments, assignments) else {
                continue;
            };
            if payload.base_id != slot.base_id {
                continue;
            }
            let delta = payload.offset - slot.offset;
            // Il2CppObject 头是两个指针：64 位游戏值在 +16，32 位在 +8。64 位优先。
            if delta != InstanceOffsetFields::OBJECT_HEADER && delta != 8 {
                continue;
            }
            matches.push((index, Arc::new(arguments[0].clone()), delta));
        }
        if matches.is_empty() {
            return (None, None);
        }
        let wide: Vec<_> = matches
            .iter()
            .filter(|m| m.2 == InstanceOffsetFields::OBJECT_HEADER)
            .cloned()
            .collect();
        let pool = if wide.is_empty() { &matches } else { &wide };
        let chosen = pool
            .iter()
            .filter(|m| m.0 < compound_index)
            .last()
            .unwrap_or(&pool[0]);
        (Some(chosen.1.clone()), Some(chosen.0))
    }

    fn try_payload_slot(
        arguments: &[SemanticExpression],
        assignments: &Assignments,
    ) -> Option<BoxSlot> {
        if arguments.len() == 3
            && let Some(base_id) = Self::try_local_id(&arguments[1], assignments)
            && let Some(offset) = SemanticConstants::try_int64(&arguments[2])
        {
            Some(BoxSlot { base_id, offset })
        } else {
            None
        }
    }

    fn same_type(ty: &TypeConstraint, key: &TypeKey) -> bool {
        match ty {
            TypeConstraint::ManagedValue { ty: value, .. } => TypeKey::same_definition(value, key),
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => TypeKey::same_definition(reference, key),
            TypeConstraint::Enum {
                ty: enumeration, ..
            } => TypeKey::same_definition(enumeration, key),
            _ => false,
        }
    }

    fn strip_consumed_stores(
        method: &SemanticMethod,
        consumed: &IndexSet<(i32, usize)>,
    ) -> SemanticMethod {
        if consumed.is_empty() {
            return method.clone();
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !consumed.contains(&(block.id, *index)))
                .map(|(_, statement)| statement.clone())
                .collect();
            if kept.len() != block.statements.len() {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        kept,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &rewritten)
        }
    }

    fn finalize_blocks(
        method: &SemanticMethod,
        rewritten: IndexMap<i32, SemanticBlock>,
        blocks: &IndexMap<i32, SemanticBlock>,
        deferred_writes: &[DeferredBoxWrite],
        consumed: &IndexSet<(i32, usize)>,
    ) -> SemanticMethod {
        let mut replacements: IndexMap<(i32, usize), SemanticStatement> = IndexMap::new();
        let mut insertions: IndexMap<(i32, usize), Vec<SemanticStatement>> = IndexMap::new();
        for write in deferred_writes {
            if write.replace_statement {
                replacements.insert(
                    (write.block_id, write.statement_index),
                    write.statement.clone(),
                );
            } else {
                insertions
                    .entry((write.block_id, write.statement_index))
                    .or_default()
                    .push(write.statement.clone());
            }
        }
        let mut final_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for original_block in &method.blocks {
            let block = rewritten
                .get(&original_block.id)
                .cloned()
                .unwrap_or_else(|| blocks[&original_block.id].clone());
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = rewritten.contains_key(&original_block.id);
            for (index, statement) in block.statements.iter().enumerate() {
                if consumed.contains(&(block.id, index)) {
                    changed = true;
                    continue;
                }
                if let Some(replacement) = replacements.get(&(block.id, index)) {
                    statements.push(replacement.clone());
                    changed = true;
                } else {
                    statements.push(statement.clone());
                }
                if let Some(extra) = insertions.get(&(block.id, index)) {
                    statements.extend(extra.iter().cloned());
                    changed = true;
                }
            }
            if changed {
                final_blocks.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if final_blocks.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &final_blocks)
        }
    }

    fn consume(matched: &BoxedCallMatch, state: &mut State) {
        let replaced_by_deferred: Option<IndexSet<(i32, usize)>> =
            matched.deferred_writes.as_ref().map(|writes| {
                writes
                    .iter()
                    .filter(|write| write.replace_statement)
                    .map(|write| (write.block_id, write.statement_index))
                    .collect()
            });
        for site in &matched.sites {
            state.consumed.insert((site.block_id, site.store_index));
            if matched.extra_consumed_store.is_none()
                && let Some(payload) = site.payload_index
                && replaced_by_deferred
                    .as_ref()
                    .is_none_or(|replaced| !replaced.contains(&(site.block_id, payload)))
            {
                state.consumed.insert((site.block_id, payload));
            }
        }
        if let Some(extra) = matched.extra_consumed_store {
            state.consumed.insert(extra);
        }
        if let Some(writes) = &matched.deferred_writes {
            state.deferred_writes.extend(writes.iter().cloned());
        }
    }

    fn same_boxed_value(left: &ExprRef, right: &ExprRef) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    receiver: a_receiver,
                    is_static: a_static,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    receiver: b_receiver,
                    is_static: b_static,
                },
            ) => {
                a_key == b_key
                    && a_static == b_static
                    && match (a_receiver, b_receiver) {
                        (None, None) => true,
                        (Some(a), Some(b)) => Self::same_boxed_value(a, b),
                        _ => false,
                    }
            }
            _ => **left == **right,
        }
    }

    fn predecessors(method: &SemanticMethod) -> IndexMap<i32, Vec<i32>> {
        let mut predecessors: IndexMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in &method.blocks {
            for successor in SemanticReachability::statement_successors(block) {
                if let Some(list) = predecessors.get_mut(&successor)
                    && !list.contains(&block.id)
                {
                    list.push(block.id);
                }
            }
        }
        predecessors
    }

    fn user_arguments(expression: &ExprRef) -> Vec<ExprRef> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind else {
            return Vec::new();
        };
        arguments
            .iter()
            .map(|a| Arc::new(a.clone()))
            .filter(|arg| !Self::is_metadata_usage(arg))
            .collect()
    }

    fn is_metadata_usage(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.starts_with("metadata.")
                || name.starts_with("got.")
                || try_parse_type_usage_name(name).is_some())
    }

    fn try_local_id(expression: &SemanticExpression, assignments: &Assignments) -> Option<i32> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            return Some(*id);
        }
        let unwrapped = Self::unwrap(&Arc::new(expression.clone()), assignments);
        match &unwrapped.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn simple_name(name: Option<&str>) -> Option<String> {
        let name = name.filter(|name| !name.is_empty())?;
        let name = match name.find('`') {
            Some(tick) => &name[..tick],
            None => name,
        };
        match name.rfind("::") {
            Some(separator) => Some(name[separator + 2..].to_string()),
            None => Some(name.to_string()),
        }
    }

    fn unwrap(expression: &ExprRef, assignments: &Assignments) -> ExprRef {
        let mut current = expression.clone();
        for _ in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = assignments.get(id)
            {
                current = definition.clone();
                continue;
            }
            return current;
        }
        current
    }

    fn single_assignments(method: &SemanticMethod) -> Assignments {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        let mut values: Assignments = IndexMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                values.insert(*id, value.clone());
            }
        }
        values
            .into_iter()
            .filter(|(id, _)| counts.get(id).copied() == Some(1))
            .collect()
    }

    fn with_call(
        call: &ExprRef,
        receiver: ExprRef,
        method: Option<MethodKey>,
        display_name: Arc<str>,
        dispatch: CallDispatch,
        arguments: Arc<[SemanticExpression]>,
    ) -> ExprRef {
        let SemanticExpressionKind::Call {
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
                method,
                display_name,
                receiver: Some(receiver),
                arguments,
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
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    fn with_call_children(
        call: &ExprRef,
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
        } = &call.kind
        else {
            return call.clone();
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
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }
}
