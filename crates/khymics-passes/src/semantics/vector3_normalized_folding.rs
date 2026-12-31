//! Port of `Khymics.Decompiler/Semantics/Vector3NormalizedFolding.cs`.
//!
//! 把 `magnitude > 1e-5 ? v / mag : 0` 的三分量菱形收成 `v.normalized`。
//! Unity 的 `Vector3.Normalize` / `normalized` 就是这个阈值（`Vector3.kEpsilon`）。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    CallDispatch, ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};

use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

pub struct Vector3NormalizedFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct Vector3NormalizedFolding;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

impl Vector3NormalizedFolding {
    pub fn apply(method: SemanticMethod) -> Vector3NormalizedFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return Vector3NormalizedFoldingResult {
                method,
                folded: 0,
            };
        }
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut predecessors: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                *predecessors.entry(successor).or_insert(0) += 1;
            }
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut replacements: Vec<(Arc<SemanticExpression>, IndexMap<i32, Arc<str>>)> = Vec::new();
        let mut next_local = Self::next_local_id(&method);
        for block in &method.blocks {
            let current = rewritten
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.clone());
            match Self::try_fold(&current, &blocks, &predecessors, &definitions, next_local) {
                Some((next, normalized, components)) => {
                    rewritten.insert(block.id, next);
                    replacements.push((normalized, components));
                    next_local += 1;
                }
                None => continue,
            }
        }

        if replacements.is_empty() {
            return Vector3NormalizedFoldingResult { method, folded: 0 };
        }

        for (normalized, components) in &replacements {
            for block in &method.blocks {
                let current = rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone());
                let mut statements: Vec<SemanticStatement> = Vec::new();
                let mut changed = false;
                for statement in current.statements.iter() {
                    let next = Self::rewrite_statement(statement, components, normalized);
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
        }

        Vector3NormalizedFoldingResult {
            folded: replacements.len() as i32,
            method: SemanticReachability::keep_reachable(&method, &rewritten),
        }
    }

    fn try_fold(
        block: &SemanticBlock,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, i32>,
        definitions: &Definitions,
        next_local: i32,
    ) -> Option<(
        SemanticBlock,
        Arc<SemanticExpression>,
        IndexMap<i32, Arc<str>>,
    )> {
        let last = block.statements.last()?;
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            return None;
        };
        let (vector, zero_on_true) = Self::try_magnitude_compare(condition, definitions)?;

        let ty = match &vector.ty {
            TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
            _ => TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector3"),
        };
        let zero_block = Self::skip_empty(
            blocks,
            if zero_on_true {
                *true_block
            } else {
                *false_block
            },
        );
        let div_block = Self::skip_empty(
            blocks,
            if zero_on_true {
                *false_block
            } else {
                *true_block
            },
        );
        let zeros = Self::arm(zero_block, blocks, predecessors)?;
        let divided = Self::arm(div_block, blocks, predecessors)?;
        let components = Self::try_divide_arm(&divided, &vector, definitions)?;
        if !Self::try_zero_arm(&zeros, &components, &ty) {
            return None;
        }
        let join_divided = Self::join_of(&divided, blocks)?;
        let join_zeros = Self::join_of(&zeros, blocks)?;
        if join_divided != join_zeros {
            return None;
        }
        let join = join_divided;

        let evidence = last.evidence.union(&vector.evidence);
        let vector_type = TypeConstraint::ManagedValue {
            ty: ty.clone(),
            evidence: evidence.clone(),
        };
        let normalized = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: next_local,
                preferred_name: Some(Arc::from("normalized")),
                ssa_identity: 0,
            },
            ty: vector_type.clone(),
            evidence: evidence.clone(),
        });
        let call = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(ty, "get_normalized")),
                display_name: Arc::from("get_normalized"),
                receiver: Some(vector.clone()),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                dispatch: CallDispatch::Direct,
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
            ty: vector_type,
            evidence: evidence.clone(),
        });
        let mut statements: Vec<SemanticStatement> =
            block.statements[..block.statements.len() - 1].to_vec();
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: normalized.clone(),
                value: call,
            },
            evidence: evidence.clone(),
        });
        statements.push(SemanticStatement {
            kind: SemanticStatementKind::Branch { target_block: join },
            evidence: evidence.clone(),
        });
        Some((
            SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            },
            normalized,
            components,
        ))
    }

    /// 一臂：从 `start` 起沿无条件跳转走，后继只有这一个前驱、异常后继相同时并进来。
    fn arm(
        start: i32,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, i32>,
    ) -> Option<SemanticBlock> {
        let first = blocks.get(&start)?;
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut current = first.clone();
        loop {
            if !seen.insert(current.id) {
                return None;
            }
            let target_block = match current.statements.last() {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Branch { target_block },
                    ..
                }) => *target_block,
                _ => return None,
            };
            statements.extend(
                current.statements[..current.statements.len() - 1]
                    .iter()
                    .cloned(),
            );
            let merge = predecessors.get(&target_block).copied().unwrap_or(0) == 1
                && blocks
                    .get(&target_block)
                    .is_some_and(|next| next.exception_successors == first.exception_successors);
            if !merge {
                statements.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch { target_block },
                    evidence: current.statements.last().unwrap().evidence.clone(),
                });
                return Some(SemanticBlock {
                    id: first.id,
                    statements: Arc::from(statements),
                    exception_successors: first.exception_successors.clone(),
                });
            }
            current = blocks[&target_block].clone();
        }
    }

    fn try_magnitude_compare(
        condition: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        let derefed = SemanticDefinitions::deref(condition, definitions);
        // 条件折叠常把分支写成 `!(mag > eps)`：取反只是换了哪一臂是零。
        if let SemanticExpressionKind::Unary { operator, operand } = &derefed.kind
            && operator.as_ref() == "!"
        {
            let (vector, zero_on_false) = Self::try_magnitude_compare(operand, definitions)?;
            return Some((vector, !zero_on_false));
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &derefed.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
            return None;
        }
        if let Some(vector) = Self::try_magnitude(left, definitions)
            && Self::is_k_epsilon(right, definitions)
        {
            return Some((vector, matches!(operator.as_ref(), "<" | "<=")));
        }
        if let Some(vector) = Self::try_magnitude(right, definitions)
            && Self::is_k_epsilon(left, definitions)
        {
            return Some((vector, matches!(operator.as_ref(), ">" | ">=")));
        }
        None
    }

    fn try_magnitude(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            ..
        } = &derefed.kind
        else {
            return None;
        };
        let name = method
            .as_ref()
            .map(|m| m.name.clone())
            .unwrap_or_else(|| display_name.clone());
        if !Self::is_name(&name, "magnitude") {
            return None;
        }
        receiver.clone()
    }

    fn try_divide_arm(
        block: &SemanticBlock,
        vector: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<IndexMap<i32, Arc<str>>> {
        if block.statements.len() < 4
            || !matches!(
                block.statements.last().unwrap().kind,
                SemanticStatementKind::Branch { .. }
            )
        {
            return None;
        }
        let mut components: IndexMap<i32, Arc<str>> = IndexMap::new();
        for statement in block.statements[..block.statements.len() - 1].iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return None;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return None;
            };
            let name = Self::try_scaled_component(value, vector, definitions)?;
            if components.insert(*id, name).is_some() {
                return None;
            }
        }
        let values: IndexSet<&str> = components.values().map(|v| v.as_ref()).collect();
        if components.len() == 3
            && values.len() == 3
            && values.contains("x")
            && values.contains("y")
            && values.contains("z")
        {
            Some(components)
        } else {
            None
        }
    }

    /// 零臂：每个分量局部各赋一次 0，或赋同一类型 `zero` 的同名分量。
    fn try_zero_arm(
        block: &SemanticBlock,
        components: &IndexMap<i32, Arc<str>>,
        ty: &TypeKey,
    ) -> bool {
        if block.statements.len() != components.len() + 1
            || !matches!(
                block.statements.last().unwrap().kind,
                SemanticStatementKind::Branch { .. }
            )
        {
            return false;
        }
        let mut seen: IndexSet<i32> = IndexSet::new();
        for statement in block.statements[..block.statements.len() - 1].iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return false;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return false;
            };
            let Some(component) = components.get(id) else {
                return false;
            };
            if !seen.insert(*id)
                || !(Self::is_zero(value) || Self::is_zero_vector_component(value, ty, component))
            {
                return false;
            }
        }
        seen.len() == components.len()
    }

    fn try_scaled_component(
        expression: &Arc<SemanticExpression>,
        vector: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<str>> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &derefed.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "/" | "/f") {
            return None;
        }
        let field = if Self::is_magnitude_of(right, vector, definitions) {
            left.clone()
        } else if Self::is_magnitude_of(left, vector, definitions) {
            right.clone()
        } else {
            return None;
        };
        let field_derefed = SemanticDefinitions::deref(&field, definitions);
        let SemanticExpressionKind::Field { key, receiver, .. } = &field_derefed.kind else {
            return None;
        };
        if !matches!(key.name.as_ref(), "x" | "y" | "z") {
            return None;
        }
        let receiver = receiver.as_ref()?;
        if !Self::same(receiver, vector, definitions) {
            return None;
        }
        Some(key.name.clone())
    }

    fn is_magnitude_of(
        expression: &Arc<SemanticExpression>,
        vector: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        Self::try_magnitude(expression, definitions)
            .is_some_and(|receiver| Self::same(&receiver, vector, definitions))
    }

    fn join_of(block: &SemanticBlock, blocks: &IndexMap<i32, SemanticBlock>) -> Option<i32> {
        match &block.statements.last()?.kind {
            SemanticStatementKind::Branch { target_block } => {
                Some(Self::skip_empty(blocks, *target_block))
            }
            _ => None,
        }
    }

    fn skip_empty(blocks: &IndexMap<i32, SemanticBlock>, id: i32) -> i32 {
        let mut seen: IndexSet<i32> = IndexSet::new();
        let mut current = id;
        while seen.insert(current)
            && blocks.get(&current).is_some_and(|block| {
                block.statements.len() == 1
                    && matches!(
                        block.statements[0].kind,
                        SemanticStatementKind::Branch { .. }
                    )
            })
        {
            if let SemanticStatementKind::Branch { target_block } =
                &blocks[&current].statements[0].kind
            {
                current = *target_block;
            }
        }
        current
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        components: &IndexMap<i32, Arc<str>>,
        normalized: &Arc<SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite(value, components, normalized),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite(value, components, normalized),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite(value, components, normalized)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite(value, components, normalized),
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
                    condition: Self::rewrite(condition, components, normalized),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::rewrite_all(arguments, components, normalized),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_all(
        expressions: &[SemanticExpression],
        components: &IndexMap<i32, Arc<str>>,
        normalized: &Arc<SemanticExpression>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::<SemanticExpression>::new());
        }
        Arc::from(
            expressions
                .iter()
                .map(|expr| {
                    (*Self::rewrite(&Arc::new(expr.clone()), components, normalized)).clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite(
        expression: &Arc<SemanticExpression>,
        components: &IndexMap<i32, Arc<str>>,
        normalized: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(name) = components.get(id)
        {
            let owner = match &normalized.ty {
                TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                _ => TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Vector3"),
            };
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: FieldKey::new(owner, name.clone()),
                    receiver: Some(normalized.clone()),
                    is_static: false,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            });
        }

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
                        .map(|r| Self::rewrite(r, components, normalized)),
                    arguments: Self::rewrite_all(arguments, components, normalized),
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
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Self::rewrite(r, components, normalized)),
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
                    left: Self::rewrite(left, components, normalized),
                    right: Self::rewrite(right, components, normalized),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite(operand, components, normalized),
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
                    arguments: Self::rewrite_all(arguments, components, normalized),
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
                    arguments: Self::rewrite_all(arguments, components, normalized),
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
                    array: Self::rewrite(array, components, normalized),
                    index: Self::rewrite(index, components, normalized),
                    second: second
                        .as_ref()
                        .map(|s| Self::rewrite(s, components, normalized)),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        }
    }

    fn is_k_epsilon(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        match &derefed.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(real),
                ..
            } => (*real - 1e-5f32).abs() <= 1e-8f32,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(real),
                ..
            } => (*real - 1e-5f64).abs() <= 1e-8f64,
            _ => false,
        }
    }

    fn is_zero_vector_component(
        expression: &SemanticExpression,
        ty: &TypeKey,
        component: &Arc<str>,
    ) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(inner),
            ..
        } = &expression.kind
        else {
            return false;
        };
        if &key.name != component {
            return false;
        }
        let SemanticExpressionKind::Field {
            key: inner_key,
            receiver: None,
            is_static: true,
        } = &inner.kind
        else {
            return false;
        };
        inner_key.name.as_ref() == "zero" && TypeKey::same_definition(&inner_key.declaring_type, ty)
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if value.is_zero())
    }

    fn is_name(actual: &Arc<str>, expected: &str) -> bool {
        actual.as_ref() == expected || actual.as_ref() == format!("get_{}", expected)
    }

    fn same(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let first = SemanticDefinitions::deref(left, definitions);
        let second = SemanticDefinitions::deref(right, definitions);
        match (&first.kind, &second.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            _ => first == second,
        }
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = -1;
        for expression in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                max = max.max(*id);
            }
        }
        max + 1
    }
}
