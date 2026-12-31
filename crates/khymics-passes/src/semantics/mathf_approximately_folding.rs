//! Port of `Khymics.Decompiler/Semantics/MathfApproximatelyFolding.cs` (492 lines).
//!
//! 把内联的 `Mathf.Approximately` 收回去。
//!
//! Unity 的实现是
//! `Abs(b - a) < Max(1e-6 * Max(Abs(a), Abs(b)), Epsilon * 8)`。
//! 和 0 比时 `Abs(0)` 会收成 `Max(Abs(a), 0)`，也认。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

/// C# `record MathfApproximatelyFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct MathfApproximatelyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

fn mathf_type() -> TypeKey {
    TypeKey::new("UnityEngine.CoreModule.dll", "UnityEngine", "Mathf")
}

fn int_type(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn float_type(width: i32, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Float {
        width,
        evidence: evidence.clone(),
    }
}

fn const_expr(value: ConstValue, ty: TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value,
            written_to_register: false,
        },
        ty,
        evidence.clone(),
    )
}

pub struct MathfApproximatelyFolding;

impl MathfApproximatelyFolding {
    pub fn apply(method: SemanticMethod) -> MathfApproximatelyFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::MATH_VECTOR) {
            return MathfApproximatelyFoldingResult {
                method,
                folded: 0,
            };
        }
        let definitions = SemanticDefinitions::collect(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let mut reachable = definitions.clone();
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for index in 0..statements.len() {
                let next = Self::rewrite_statement(&statements[index], &reachable, &mut folded);
                if !next.ptr_eq(&statements[index]) {
                    statements[index] = next;
                    changed = true;
                }

                if let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    reachable.insert(*id, value.clone());
                }
            }

            if changed {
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

        if folded == 0 {
            MathfApproximatelyFoldingResult { method, folded: 0 }
        } else {
            MathfApproximatelyFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn rewrite_statement(
        statement: &SemanticStatement,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_expression(value, definitions, folded),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Expression { value } => SemanticStatement::new(
                SemanticStatementKind::Expression {
                    value: Self::rewrite_expression(value, definitions, folded),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement::new(
                SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expression(value, definitions, folded)),
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement::new(
                SemanticStatementKind::Throw {
                    value: Self::rewrite_expression(value, definitions, folded),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement::new(
                SemanticStatementKind::ConditionalBranch {
                    condition: Self::rewrite_expression(condition, definitions, folded),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                statement.evidence.clone(),
            ),
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement::new(
                SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Self::rewrite_arguments(arguments, definitions, folded),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                statement.evidence.clone(),
            ),
            _ => statement.clone(),
        }
    }

    fn rewrite_arguments(
        expressions: &Arc<[SemanticExpression]>,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }

        Arc::from(
            expressions
                .iter()
                .map(|expression| {
                    let rewritten = Self::rewrite_expression(
                        &Arc::new(expression.clone()),
                        definitions,
                        folded,
                    );
                    (*rewritten).clone()
                })
                .collect::<Vec<_>>(),
        )
    }

    fn rewrite_expression(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let current = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_expression(left, definitions, folded),
                    right: Self::rewrite_expression(right, definitions, folded),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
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
                        .map(|receiver| Self::rewrite_expression(receiver, definitions, folded)),
                    arguments: Self::rewrite_arguments(arguments, definitions, folded),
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
            SemanticExpressionKind::Unary { operator, operand } => Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_expression(operand, definitions, folded),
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
                    arguments: Self::rewrite_arguments(arguments, definitions, folded),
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
                        .map(|receiver| Self::rewrite_expression(receiver, definitions, folded)),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }),
            _ => expression.clone(),
        };

        if let Some(matched) = Self::try_approximately(&current, definitions) {
            *folded += 1;
            matched
        } else {
            current
        }
    }

    fn try_approximately(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let derefed = SemanticDefinitions::deref(expression, definitions);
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

        let less = matches!(operator.as_ref(), "<" | "<=");
        let (left_arc, right_arc) = (left.clone(), right.clone());

        if let Some((first, second)) = Self::try_abs_diff(&left_arc, definitions)
            && Self::try_threshold(&right_arc, &first, &second, definitions)
        {
            let call = Self::approximately(&first, &second, &derefed);
            return Some(if less {
                call
            } else {
                Self::negate(call, &derefed)
            });
        }

        if let Some((first, second)) = Self::try_abs_diff(&right_arc, definitions)
            && Self::try_threshold(&left_arc, &first, &second, definitions)
        {
            let call = Self::approximately(&first, &second, &derefed);
            return Some(if less {
                Self::negate(call, &derefed)
            } else {
                call
            });
        }

        None
    }

    fn try_threshold(
        expression: &Arc<SemanticExpression>,
        first: &Arc<SemanticExpression>,
        second: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let Some((left, right)) = Self::try_max(expression, definitions) else {
            return false;
        };

        (Self::try_scaled_abs_max(&left, first, second, definitions)
            && Self::try_epsilon8(&right, definitions))
            || (Self::try_scaled_abs_max(&right, first, second, definitions)
                && Self::try_epsilon8(&left, definitions))
    }

    fn try_scaled_abs_max(
        expression: &Arc<SemanticExpression>,
        first: &Arc<SemanticExpression>,
        second: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        let Some((left, right)) = Self::try_mul(expression, definitions) else {
            return false;
        };

        (Self::is_tiny(left.as_ref(), 1e-6, Some(definitions))
            && Self::try_abs_pair_max(&right, first, second, definitions))
            || (Self::is_tiny(right.as_ref(), 1e-6, Some(definitions))
                && Self::try_abs_pair_max(&left, first, second, definitions))
    }

    fn try_abs_pair_max(
        expression: &Arc<SemanticExpression>,
        first: &Arc<SemanticExpression>,
        second: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        if let Some((left, right)) = Self::try_max(expression, definitions) {
            return (Self::is_abs_of(&left, first, definitions)
                && Self::is_abs_of_or_zero(&right, second, definitions))
                || (Self::is_abs_of(&right, first, definitions)
                    && Self::is_abs_of_or_zero(&left, second, definitions))
                || (Self::is_abs_of(&left, second, definitions)
                    && Self::is_abs_of_or_zero(&right, first, definitions))
                || (Self::is_abs_of(&right, second, definitions)
                    && Self::is_abs_of_or_zero(&left, first, definitions));
        }

        (Self::is_abs_of(expression, first, definitions) && Self::is_zero(second, definitions))
            || (Self::is_abs_of(expression, second, definitions)
                && Self::is_zero(first, definitions))
    }

    fn try_abs_diff(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let inner = Self::try_abs(expression, definitions)?;

        if let Some(pair) = Self::try_sub(&inner, definitions) {
            return Some(pair);
        }

        Some((
            inner.clone(),
            Arc::new(const_expr(
                ConstValue::F32(0.0),
                float_type(32, &inner.evidence),
                &inner.evidence,
            )),
        ))
    }

    fn try_epsilon8(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let Some((left, right)) = Self::try_mul(expression, definitions) else {
            return false;
        };

        (Self::is_eight(&left, definitions) && Self::is_epsilon(&right, definitions))
            || (Self::is_eight(&right, definitions) && Self::is_epsilon(&left, definitions))
    }

    fn try_abs(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(expression, definitions);
        match &current.kind {
            SemanticExpressionKind::Call {
                method,
                display_name,
                arguments,
                ..
            } => {
                if arguments.len() == 1 && Self::call_name(method, display_name) == "Abs" {
                    Some(Arc::new(arguments[0].clone()))
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "arm64.fabs" && arguments.len() == 1 => {
                Some(Arc::new(arguments[0].clone()))
            }
            _ => None,
        }
    }

    fn try_sub(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "-" | "-f") {
            return None;
        }
        Some((left.clone(), right.clone()))
    }

    fn try_mul(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let current = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "*" | "*f") {
            return None;
        }
        Some((left.clone(), right.clone()))
    }

    fn try_max(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            arguments,
            ..
        } = &current.kind
            && arguments.len() == 2
            && Self::call_name(method, display_name) == "Max"
        {
            return Some((
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
            ));
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "ssa.select"
            && arguments.len() == 3
        {
            let condition =
                SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &condition.kind
                && matches!(operator.as_ref(), ">" | ">=" | "<" | "<=")
            {
                if matches!(operator.as_ref(), ">" | ">=") {
                    let (left_arc, right_arc) = (left.clone(), right.clone());
                    if Self::same(&arguments[1], &left_arc, definitions)
                        && Self::same(&arguments[2], &right_arc, definitions)
                    {
                        return Some((left_arc, right_arc));
                    }
                } else {
                    let (left_arc, right_arc) = (right.clone(), left.clone());
                    if Self::same(&arguments[1], &right_arc, definitions)
                        && Self::same(&arguments[2], &left_arc, definitions)
                    {
                        return Some((left_arc, right_arc));
                    }
                }
            }
        }

        None
    }

    fn is_abs_of(
        expression: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        match Self::try_abs(expression, definitions) {
            Some(inner) => Self::same(inner.as_ref(), value.as_ref(), definitions),
            None => false,
        }
    }

    fn is_abs_of_or_zero(
        expression: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> bool {
        Self::is_abs_of(expression, value, definitions)
            || (Self::is_zero(value, definitions) && Self::is_zero(expression, definitions))
    }

    fn is_zero(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        match &current.kind {
            SemanticExpressionKind::Constant { value, .. } => Self::is_zero_value(value),
            _ => false,
        }
    }

    fn is_eight(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        SemanticConstants::try_int64(&current).is_some_and(|bits| bits == 8)
            || Self::is_tiny(current.as_ref(), 8.0, None)
    }

    fn is_tiny(
        expression: &SemanticExpression,
        expected: f32,
        definitions: Option<&Definitions>,
    ) -> bool {
        let derefed: Option<Arc<SemanticExpression>> = definitions.map(|definitions| {
            SemanticDefinitions::deref(&Arc::new(expression.clone()), definitions)
        });
        let current: &SemanticExpression = derefed.as_deref().unwrap_or(expression);
        match &current.kind {
            SemanticExpressionKind::Constant { value, .. } => match value {
                ConstValue::F32(real) => (*real - expected).abs() <= expected * 0.01 + 1e-12_f32,
                ConstValue::F64(real) => {
                    (*real - expected as f64).abs() <= expected as f64 * 0.01 + 1e-12
                }
                _ => false,
            },
            _ => false,
        }
    }

    fn is_epsilon(expression: &Arc<SemanticExpression>, definitions: &Definitions) -> bool {
        let current = SemanticDefinitions::deref(expression, definitions);
        match &current.kind {
            SemanticExpressionKind::Field { key, .. } => key.name.as_ref() == "Epsilon",
            SemanticExpressionKind::Call {
                method,
                display_name,
                ..
            } => matches!(
                Self::call_name(method, display_name),
                "get_Epsilon" | "Epsilon"
            ),
            _ => false,
        }
    }

    fn approximately(
        first: &Arc<SemanticExpression>,
        second: &Arc<SemanticExpression>,
        origin: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        let mut left = (**first).clone();
        let mut right = (**second).clone();
        if Self::is_literal_zero(&left) && !Self::is_literal_zero(&right) {
            std::mem::swap(&mut left, &mut right);
        }

        if Self::is_literal_zero(&right) {
            right = const_expr(
                ConstValue::F32(0.0),
                float_type(32, &origin.evidence),
                &origin.evidence,
            );
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(mathf_type(), "Approximately")),
                display_name: Arc::from("Approximately"),
                receiver: None,
                arguments: Arc::from([left, right]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                structure_return: None,
                inlined_accessor: InlinedAccessorKind::None,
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
            ty: int_type(1, Signedness::Unsigned, &origin.evidence),
            evidence: origin.evidence.clone(),
        })
    }

    fn negate(
        call: Arc<SemanticExpression>,
        origin: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        let ty = call.ty.clone();
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("!"),
                operand: call,
            },
            ty,
            evidence: origin.evidence.clone(),
        })
    }

    fn same(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: &Definitions,
    ) -> bool {
        let first = SemanticDefinitions::deref(&Arc::new(left.clone()), definitions);
        let second = SemanticDefinitions::deref(&Arc::new(right.clone()), definitions);
        match (&first.kind, &second.kind) {
            (
                SemanticExpressionKind::Local { id: left_id, .. },
                SemanticExpressionKind::Local { id: right_id, .. },
            ) => left_id == right_id,
            _ => first == second,
        }
    }

    fn call_name<'a>(method: &'a Option<MethodKey>, display_name: &'a Arc<str>) -> &'a str {
        match method {
            Some(method) => method.name.as_ref(),
            None => display_name.as_ref(),
        }
    }

    fn is_zero_value(value: &ConstValue) -> bool {
        match value {
            ConstValue::I32(v) => *v == 0,
            ConstValue::I64(v) => *v == 0,
            ConstValue::U32(v) => *v == 0,
            ConstValue::U64(v) => *v == 0,
            ConstValue::F32(v) => *v == 0.0,
            ConstValue::F64(v) => *v == 0.0,
            _ => false,
        }
    }

    fn is_literal_zero(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => Self::is_zero_value(value),
            _ => false,
        }
    }
}
