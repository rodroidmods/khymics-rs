//! Port of `Khymics.Decompiler/Structuring/StructuredEnumRangeCheckPass.cs` (441 lines):
//! 把「枚举区间检查」里被减掉的立即数收成该枚举的成员。
//!
//! C# / il2cpp（2020–6000）把 `(uint)(e - E.First) <= span` 编成
//! `sub; cmp; b.hi`。选择子来自同方法里 `switch (E)` 的汇合局部时，
//! 被减的常量若是这个 switch 的 case 值（或成员表能命名），写成 `E.First`。
//! 跨度立即数保持整数，不猜成另一个成员。不绑脚本或具体枚举名。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredEnumRangeCheckPass : IStructuredResugaringPass`。
pub struct StructuredEnumRangeCheckPass;

impl IStructuredResugaringPass for StructuredEnumRangeCheckPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut related: HashMap<i32, TypeKey> = HashMap::new();
        let mut ambiguous: HashSet<i32> = HashSet::new();
        let mut case_values: HashMap<TypeKey, HashSet<i64>> = HashMap::new();
        Self::collect(&body, &mut related, &mut ambiguous, &mut case_values);
        for id in ambiguous.iter() {
            related.remove(id);
        }

        if related.is_empty() {
            body
        } else {
            Box::new(Self::apply_block(&body, &related, &case_values, context))
        }
    }
}

impl StructuredEnumRangeCheckPass {
    fn collect(
        statement: &StructuredStatement,
        related: &mut HashMap<i32, TypeKey>,
        ambiguous: &mut HashSet<i32>,
        case_values: &mut HashMap<TypeKey, HashSet<i64>>,
    ) {
        match statement {
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect(child, related, ambiguous, case_values);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect(then, related, ambiguous, case_values);
                if let Some(otherwise) = otherwise {
                    Self::collect(otherwise, related, ambiguous, case_values);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                Self::collect(body, related, ambiguous, case_values);
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                if let Some(key) = Self::switch_enum(selector, cases) {
                    Self::bind_assigned(selector, cases, default, &key, related, ambiguous);
                    Self::remember_cases(cases, &key, case_values);
                }

                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        continue;
                    };
                    Self::collect(body, related, ambiguous, case_values);
                }

                Self::collect(default, related, ambiguous, case_values);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect(body, related, ambiguous, case_values);
                Self::collect(handler, related, ambiguous, case_values);
            }
            _ => {}
        }
    }

    fn switch_enum(
        selector: &Arc<SemanticExpression>,
        cases: &[StructuredStatement],
    ) -> Option<TypeKey> {
        if let Some(from_selector) = Self::enum_key(&selector.ty) {
            return Some(from_selector);
        }

        for item in cases.iter() {
            let StructuredStatement::SwitchCase { matches, .. } = item else {
                continue;
            };
            for matched in matches.iter() {
                if let Some(key) = Self::enum_key(&matched.ty) {
                    return Some(key);
                }
            }
        }

        None
    }

    fn bind_assigned(
        selector: &Arc<SemanticExpression>,
        cases: &[StructuredStatement],
        default: &StructuredStatement,
        key: &TypeKey,
        related: &mut HashMap<i32, TypeKey>,
        ambiguous: &mut HashSet<i32>,
    ) {
        if let Some(id) = Self::peel_local(selector) {
            Self::bind(id, key, related, ambiguous);
        }

        for id in Self::assigned_locals(cases, default) {
            Self::bind(id, key, related, ambiguous);
        }
    }

    fn bind(
        id: i32,
        key: &TypeKey,
        related: &mut HashMap<i32, TypeKey>,
        ambiguous: &mut HashSet<i32>,
    ) {
        if ambiguous.contains(&id) {
            return;
        }

        if let Some(existing) = related.get(&id)
            && !TypeKey::same_definition(existing, key)
        {
            related.remove(&id);
            ambiguous.insert(id);
            return;
        }

        related.insert(id, key.clone());
    }

    fn assigned_locals(cases: &[StructuredStatement], default: &StructuredStatement) -> Vec<i32> {
        let mut ids: HashSet<i32> = HashSet::new();
        Self::collect_assigned(default, &mut ids);
        for item in cases.iter() {
            let StructuredStatement::SwitchCase { body, .. } = item else {
                continue;
            };
            Self::collect_assigned(body, &mut ids);
        }

        ids.into_iter().collect()
    }

    fn collect_assigned(statement: &StructuredStatement, ids: &mut HashSet<i32>) {
        match statement {
            StructuredStatement::Semantic { statement, .. } => {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    ids.insert(*id);
                }
            }
            StructuredStatement::Block { statements, .. } => {
                for child in statements.iter() {
                    Self::collect_assigned(child, ids);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::collect_assigned(then, ids);
                if let Some(otherwise) = otherwise {
                    Self::collect_assigned(otherwise, ids);
                }
            }
            StructuredStatement::Switch { cases, default, .. } => {
                for item in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        continue;
                    };
                    Self::collect_assigned(body, ids);
                }

                Self::collect_assigned(default, ids);
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. } => {
                Self::collect_assigned(body, ids);
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::collect_assigned(body, ids);
                Self::collect_assigned(handler, ids);
            }
            _ => {}
        }
    }

    fn remember_cases(
        cases: &[StructuredStatement],
        key: &TypeKey,
        case_values: &mut HashMap<TypeKey, HashSet<i64>>,
    ) {
        let values = case_values.entry(key.clone()).or_default();
        for item in cases.iter() {
            let StructuredStatement::SwitchCase { matches, .. } = item else {
                continue;
            };
            for matched in matches.iter() {
                if let Some(bits) = SemanticConstants::try_int64(matched) {
                    values.insert(bits);
                }
            }
        }
    }

    fn apply_block(
        block: &StructuredStatement,
        related: &HashMap<i32, TypeKey>,
        case_values: &HashMap<TypeKey, HashSet<i64>>,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        match block {
            StructuredStatement::Block { statements, .. } => StructuredStatementFactory::block(
                statements
                    .iter()
                    .map(|item| Self::apply(item, related, case_values, context)),
            ),
            other => Self::apply(other, related, case_values, context),
        }
    }

    fn apply(
        statement: &StructuredStatement,
        related: &HashMap<i32, TypeKey>,
        case_values: &HashMap<TypeKey, HashSet<i64>>,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::apply_semantic(semantic, related, case_values, context),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => {
                Self::apply_block(statement, related, case_values, context)
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: Arc::new(Self::rewrite(condition, related, case_values, context)),
                then: Box::new(Self::apply(then, related, case_values, context)),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(Self::apply(otherwise, related, case_values, context))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: Arc::new(Self::rewrite(condition, related, case_values, context)),
                body: Box::new(Self::apply(body, related, case_values, context)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::apply(body, related, case_values, context)),
                condition: Arc::new(Self::rewrite(condition, related, case_values, context)),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: Arc::new(Self::rewrite(condition, related, case_values, context)),
                iterator: iterator.clone(),
                body: Box::new(Self::apply(body, related, case_values, context)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: Arc::new(Self::rewrite(selector, related, case_values, context)),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence: case_evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::apply(body, related, case_values, context)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::apply(default, related, case_values, context)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::apply(body, related, case_values, context)),
                handler: Box::new(Self::apply(handler, related, case_values, context)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn apply_semantic(
        statement: &SemanticStatement,
        related: &HashMap<i32, TypeKey>,
        case_values: &HashMap<TypeKey, HashSet<i64>>,
        context: &StructuredResugaringContext,
    ) -> SemanticStatement {
        let kind = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatementKind::Assign {
                target: target.clone(),
                value: Arc::new(Self::rewrite(value, related, case_values, context)),
            },
            SemanticStatementKind::Expression { value } => SemanticStatementKind::Expression {
                value: Arc::new(Self::rewrite(value, related, case_values, context)),
            },
            SemanticStatementKind::Return { value } => SemanticStatementKind::Return {
                value: value
                    .as_ref()
                    .map(|value| Arc::new(Self::rewrite(value, related, case_values, context))),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatementKind::Throw {
                value: Arc::new(Self::rewrite(value, related, case_values, context)),
                runtime_raised: *runtime_raised,
                is_rethrow: *is_rethrow,
            },
            other => other.clone(),
        };

        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    fn rewrite(
        expression: &SemanticExpression,
        related: &HashMap<i32, TypeKey>,
        case_values: &HashMap<TypeKey, HashSet<i64>>,
        context: &StructuredResugaringContext,
    ) -> SemanticExpression {
        let current = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Arc::new(Self::rewrite(left, related, case_values, context)),
                    right: Arc::new(Self::rewrite(right, related, case_values, context)),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::Unary { operator, operand } => SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(Self::rewrite(operand, related, case_values, context)),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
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
            } => SemanticExpression {
                kind: SemanticExpressionKind::Call {
                    method: method.clone(),
                    display_name: display_name.clone(),
                    receiver: receiver.as_ref().map(|receiver| {
                        Arc::new(Self::rewrite(receiver, related, case_values, context))
                    }),
                    arguments: Arc::from(
                        arguments
                            .iter()
                            .map(|item| Self::rewrite(item, related, case_values, context))
                            .collect::<Vec<_>>(),
                    ),
                    dispatch: dispatch.clone(),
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
            },
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: receiver.as_ref().map(|receiver| {
                        Arc::new(Self::rewrite(receiver, related, case_values, context))
                    }),
                    is_static: *is_static,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: Arc::new(Self::rewrite(array, related, case_values, context)),
                    index: Arc::new(Self::rewrite(index, related, case_values, context)),
                    second: second.as_ref().map(|trailing| {
                        Arc::new(Self::rewrite(trailing, related, case_values, context))
                    }),
                    extra_indices: extra_indices.clone(),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            },
            _ => expression.clone(),
        };

        if let SemanticExpressionKind::Binary { operator, .. } = &current.kind
            && matches!(operator.as_ref(), "<" | "<=" | ">" | ">=")
        {
            let SemanticExpressionKind::Binary { left, right, .. } = &current.kind else {
                unreachable!("checked above")
            };
            let new_left = Self::name_range_base(left, related, case_values, context);
            let new_right = Self::name_range_base(right, related, case_values, context);
            let operator = operator.clone();
            return SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator,
                    left: Arc::new(new_left),
                    right: Arc::new(new_right),
                },
                ty: current.ty.clone(),
                evidence: current.evidence.clone(),
            };
        }

        current
    }

    fn name_range_base(
        expression: &SemanticExpression,
        related: &HashMap<i32, TypeKey>,
        case_values: &HashMap<TypeKey, HashSet<i64>>,
        context: &StructuredResugaringContext,
    ) -> SemanticExpression {
        let peeled = Self::peel_convert(expression);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        else {
            return expression.clone();
        };
        if operator.as_ref() != "-" {
            return expression.clone();
        }

        let Some(local_id) = Self::peel_local(left) else {
            return expression.clone();
        };
        let Some(key) = related.get(&local_id) else {
            return expression.clone();
        };
        let Some(bits) = SemanticConstants::try_int64(right) else {
            return expression.clone();
        };
        if bits == 0 || !Self::is_member(key, bits, case_values, context) {
            return expression.clone();
        }

        let constant = {
            let peeled_right = Self::peel_convert(right);
            if matches!(peeled_right.kind, SemanticExpressionKind::Constant { .. }) {
                (*peeled_right).clone()
            } else {
                SemanticExpression::constant(
                    ConstValue::I64(bits),
                    right.ty.clone(),
                    right.evidence.clone(),
                )
            }
        };
        let underlying = match &constant.ty {
            TypeConstraint::Integer { .. } => constant.ty.clone(),
            _ => TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: constant.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
        };
        let named = SemanticExpression {
            kind: constant.kind.clone(),
            ty: TypeConstraint::Enum {
                ty: key.clone(),
                underlying: Box::new(underlying),
                evidence: constant.evidence.clone(),
            },
            evidence: constant.evidence.clone(),
        };
        let rewritten = SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: left.clone(),
                right: Arc::new(named),
            },
            ty: peeled.ty.clone(),
            evidence: peeled.evidence.clone(),
        };

        if let SemanticExpressionKind::Unary { operator, .. } = &expression.kind {
            SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Arc::new(rewritten),
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }
        } else {
            rewritten
        }
    }

    fn is_member(
        key: &TypeKey,
        bits: i64,
        case_values: &HashMap<TypeKey, HashSet<i64>>,
        context: &StructuredResugaringContext,
    ) -> bool {
        if let Some(values) = case_values.get(key)
            && values.contains(&bits)
        {
            return true;
        }

        let unsigned = bits as u64;
        context
            .enums
            .as_ref()
            .is_some_and(|enums| enums.is_enum(key) && enums.try_name(key, unsigned).is_some())
    }

    fn peel_convert(expression: &SemanticExpression) -> &SemanticExpression {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(
                operator.as_ref(),
                "truncate"
                    | "zero_extend"
                    | "sign_extend"
                    | "int_convert"
                    | "uint_convert"
                    | "cast"
            )
        {
            return Self::peel_convert(operand);
        }

        expression
    }

    fn peel_local(expression: &SemanticExpression) -> Option<i32> {
        if let SemanticExpressionKind::Local { id, .. } = &Self::peel_convert(expression).kind {
            Some(*id)
        } else {
            None
        }
    }

    fn enum_key(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }
}
