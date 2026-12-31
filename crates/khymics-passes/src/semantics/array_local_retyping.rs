//! Port of `Khymics.Decompiler/Semantics/ArrayLocalRetyping.cs` (459 lines).
//!
//! 把已经能定成 `T[]` 的局部类型写回每一次使用。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

#[derive(Debug)]
pub struct ArrayLocalRetypingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct ArrayLocalRetyping;

impl ArrayLocalRetyping {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> ArrayLocalRetypingResult {
        let types = Self::infer(&method, lookup);
        if types.is_empty() {
            return ArrayLocalRetypingResult { method, folded: 0 };
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let folded_cell = Cell::new(0);
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| Self::rewrite_statement(statement, &types, &folded_cell))
                .collect();
            folded += folded_cell.get();
            let changed = statements
                .iter()
                .zip(block.statements.iter())
                .any(|(next, old)| next != old);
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
            ArrayLocalRetypingResult { method, folded: 0 }
        } else {
            ArrayLocalRetypingResult {
                method: if rewritten.is_empty() {
                    method
                } else {
                    SemanticReachability::keep_reachable(&method, &rewritten)
                },
                folded,
            }
        }
    }

    /// 每颗局部能定到的数组类型（定不到的局部不在表里）。
    pub fn infer(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HashMap<i32, TypeConstraint> {
        let mut found: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
        let mut copies: Vec<(i32, i32)> = Vec::new();
        let mut not_array: HashSet<i32> = HashSet::new();
        // 两个具体数组类型合并出的 object[] 是公共基：再遇到具体类型时不能被拉回去。
        let mut widened: HashSet<i32> = HashSet::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    if Self::is_clearly_not_array(value)
                        || Self::is_class_instance(&value.ty, lookup)
                    {
                        not_array.insert(*id);
                    } else {
                        Self::mark(&mut found, &mut widened, *id, &target.ty);
                        Self::mark(&mut found, &mut widened, *id, &value.ty);
                        if matches!(value.kind, SemanticExpressionKind::NewArray { .. }) {
                            Self::mark(&mut found, &mut widened, *id, &value.ty);
                        }
                    }
                    if let SemanticExpressionKind::Local { id: source, .. } = &value.kind {
                        copies.push((*id, *source));
                    }
                } else if let SemanticExpressionKind::Local { id: copied, .. } = &value.kind {
                    Self::mark(&mut found, &mut widened, *copied, &target.ty);
                }
            } else if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &value.kind
            {
                Self::mark(&mut found, &mut widened, *id, &method.return_type);
            }
        }

        let mut changed = true;
        while changed {
            changed = false;
            for (destination, source) in &copies {
                let (destination, source) = (*destination, *source);
                if not_array.contains(&source) {
                    // 回边上 `x = cond` 会把数组指针和 0/1 写到同一个 SSA 名：只作废目的地。
                    changed |= not_array.insert(destination);
                    if found.contains_key(&destination) {
                        found.insert(destination, None);
                    }
                    continue;
                }
                if not_array.contains(&destination) {
                    continue;
                }
                changed |= Self::propagate(&mut found, &mut widened, destination, source);
                changed |= Self::propagate(&mut found, &mut widened, source, destination);
            }
        }

        for id in &not_array {
            found.insert(*id, None);
        }

        found
            .into_iter()
            .filter_map(|(id, ty)| ty.map(|ty| (id, ty)))
            .collect()
    }

    /// 比较、整数、取反这类定义成不了数组指针。
    fn is_clearly_not_array(value: &SemanticExpression) -> bool {
        if ManagedArrayType::is_array(&value.ty) {
            return false;
        }
        if let SemanticExpressionKind::Call { .. } = &value.kind
            && Self::is_comparison_call(value)
        {
            return true;
        }
        matches!(
            value.kind,
            SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. }
                | SemanticExpressionKind::Constant { .. }
        ) || matches!(
            value.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        ) || matches!(&value.ty, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean")
    }

    /// 值的类型是认得出的一个类（不是 object / System.Array、查得到不是接口）。
    fn is_class_instance(ty: &TypeConstraint, lookup: Option<&dyn IInstanceFieldLookup>) -> bool {
        let TypeConstraint::ManagedReference { ty: Some(key), .. } = ty else {
            return false;
        };
        !ManagedArrayType::is_array(ty)
            && !(key.namespace.as_ref() == "System"
                && matches!(key.name.as_ref(), "Object" | "Array"))
            && lookup.is_some_and(|l| l.is_interface(key, None) == Some(false))
    }

    fn is_comparison_call(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name: &str = match method {
            Some(method) => &method.name,
            None => display_name,
        };
        let simple = match name.rfind('.') {
            Some(mark) => &name[mark + 1..],
            None => name,
        };
        matches!(
            simple,
            "op_Equality"
                | "op_Inequality"
                | "op_GreaterThan"
                | "op_GreaterThanOrEqual"
                | "op_LessThan"
                | "op_LessThanOrEqual"
        )
    }

    fn mark(
        found: &mut HashMap<i32, Option<TypeConstraint>>,
        widened: &mut HashSet<i32>,
        id: i32,
        ty: &TypeConstraint,
    ) {
        if !ManagedArrayType::is_array(ty) {
            return;
        }
        match found.get(&id) {
            None => {
                found.insert(id, Some(ty.clone()));
            }
            Some(Some(existing)) => {
                if widened.contains(&id) || TypeConstraintShape::same(Some(existing), Some(ty)) {
                    return;
                }
                let existing = existing.clone();
                let merged = Self::widen(existing, ty, id, widened);
                found.insert(id, merged);
            }
            Some(None) => {}
        }
    }

    /// 合并两个候选，并记下结果是不是"两个具体类型退出来的公共基"。
    fn widen(
        existing: TypeConstraint,
        ty: &TypeConstraint,
        id: i32,
        widened: &mut HashSet<i32>,
    ) -> Option<TypeConstraint> {
        let merged = Self::merge(&existing, ty);
        if let Some(merged_ty) = &merged
            && Self::is_object_array(merged_ty)
            && !Self::is_object_array(&existing)
            && !Self::is_object_array(ty)
        {
            widened.insert(id);
        }
        merged
    }

    fn is_object_array(ty: &TypeConstraint) -> bool {
        ManagedArrayType::try_element(ty)
            .as_ref()
            .is_some_and(Self::is_object_element)
    }

    /// 同一个 SSA 名上出现两种数组类型：引用元素协变取具体侧，两侧都具体退到 object[]。
    fn merge(existing: &TypeConstraint, ty: &TypeConstraint) -> Option<TypeConstraint> {
        let left = ManagedArrayType::try_element(existing)?;
        let right = ManagedArrayType::try_element(ty)?;
        if !Self::is_reference_element(&left) || !Self::is_reference_element(&right) {
            return None;
        }
        if Self::is_object_element(&left) {
            return Some(ty.clone());
        }
        if Self::is_object_element(&right) {
            return Some(existing.clone());
        }
        let object_key = TypeKey::new("System.Private.CoreLib", "System", "Object");
        let element = TypeConstraint::ManagedReference {
            ty: Some(object_key),
            evidence: existing.evidence().clone(),
        };
        ManagedArrayType::try_create(&element).map(|shared| TypeConstraint::ManagedReference {
            ty: Some(shared),
            evidence: existing.evidence().clone(),
        })
    }

    fn is_reference_element(element: &TypeConstraint) -> bool {
        matches!(element, TypeConstraint::ManagedReference { .. })
    }

    fn is_object_element(element: &TypeConstraint) -> bool {
        matches!(
            element,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object"
        )
    }

    fn propagate(
        found: &mut HashMap<i32, Option<TypeConstraint>>,
        widened: &mut HashSet<i32>,
        from: i32,
        to: i32,
    ) -> bool {
        let Some(Some(ty)) = found.get(&from).cloned() else {
            return false;
        };
        match found.get(&to).cloned() {
            None => {
                found.insert(to, Some(ty));
                true
            }
            Some(None) => false,
            Some(Some(existing)) => {
                if widened.contains(&to) || TypeConstraintShape::same(Some(&existing), Some(&ty)) {
                    return false;
                }
                // 合并结果只可能是两侧之一或公共基；再按结构比较判是否真变。
                let merged = Self::widen(existing.clone(), &ty, to, widened);
                if TypeConstraintShape::same(Some(&existing), merged.as_ref()) {
                    return false;
                }
                found.insert(to, merged);
                true
            }
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        types: &HashMap<i32, TypeConstraint>,
        folded: &Cell<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Self::rewrite_expr(target.clone(), types, folded),
                    value: Self::rewrite_expr(value.clone(), types, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_expr(value.clone(), types, folded),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: value
                        .as_ref()
                        .map(|v| Self::rewrite_expr(v.clone(), types, folded)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_expr(value.clone(), types, folded),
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
                    condition: Self::rewrite_expr(condition.clone(), types, folded),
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
                    arguments: Self::rewrite_all(arguments, types, folded),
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
        types: &HashMap<i32, TypeConstraint>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticExpression]> {
        Arc::from(
            expressions
                .iter()
                .map(|e| (*Self::rewrite_expr(Arc::new(e.clone()), types, folded)).clone())
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_lambda_body(
        body: &[SemanticStatement],
        types: &HashMap<i32, TypeConstraint>,
        folded: &Cell<i32>,
    ) -> Arc<[SemanticStatement]> {
        Arc::from(
            body.iter()
                .map(|statement| Self::rewrite_statement(statement, types, folded))
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_expr(
        expression: Arc<SemanticExpression>,
        types: &HashMap<i32, TypeConstraint>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let expression = if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(ty) = types.get(id)
            && !TypeConstraintShape::same(Some(&expression.ty), Some(ty))
        {
            folded.set(folded.get() + 1);
            let mut retyped = (*expression).clone();
            retyped.ty = ty.clone();
            Arc::new(retyped)
        } else {
            expression
        };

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
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Self::rewrite_expr(r.clone(), types, folded)),
                    arguments: Self::rewrite_all(arguments, types, folded),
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
            )),
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver
                        .as_ref()
                        .map(|r| Self::rewrite_expr(r.clone(), types, folded)),
                    is_static: *is_static,
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            )),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_expr(left.clone(), types, folded),
                    right: Self::rewrite_expr(right.clone(), types, folded),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            )),
            SemanticExpressionKind::Unary { operator, operand } => {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: Self::rewrite_expr(operand.clone(), types, folded),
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
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::NewObject {
                    object_type: object_type.clone(),
                    arguments: Self::rewrite_all(arguments, types, folded),
                    parameter_types: parameter_types.clone(),
                    members: members.clone(),
                    collection_items: collection_items.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            )),
            SemanticExpressionKind::NewArray {
                element_type,
                length,
                extra_lengths,
                elements,
                raw_byte_elements,
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::NewArray {
                    element_type: element_type.clone(),
                    length: Self::rewrite_expr(length.clone(), types, folded),
                    extra_lengths: Self::rewrite_all(extra_lengths, types, folded),
                    elements: Self::rewrite_all(elements, types, folded),
                    raw_byte_elements: raw_byte_elements.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            )),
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
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Self::rewrite_all(arguments, types, folded),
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
            )),
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite_expr(array.clone(), types, folded),
                    index: Self::rewrite_expr(index.clone(), types, folded),
                    second: second
                        .as_ref()
                        .map(|s| Self::rewrite_expr(s.clone(), types, folded)),
                    extra_indices: extra_indices.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            )),
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Lambda {
                    delegate_type: delegate_type.clone(),
                    parameters: parameters.clone(),
                    body: Self::rewrite_lambda_body(body, types, folded),
                    graph: graph.clone(),
                    type_parameters: type_parameters.clone(),
                    structured_body: structured_body.clone(),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            )),
            SemanticExpressionKind::Await { expression: inner } => {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Await {
                        expression: Self::rewrite_expr(inner.clone(), types, folded),
                    },
                    expression.ty.clone(),
                    expression.evidence.clone(),
                ))
            }
            _ => expression,
        }
    }
}
