//! Port of `Khymics.Decompiler/Structuring/StructuredConstructorChainArgumentPass.cs`
//! (257 lines): 构造初始化器里只能写表达式，局部提不上去——紧挨着构造调用的
//! if/else 两臂都只是给同一组局部赋纯读、这些局部又只当这次调用的实参时，
//! 收回三目（`ssa.select`）。单臂条件赋值与紧邻的单次使用临时局部同理代入。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredConstructorChainArgumentPass : IStructuredResugaringPass`。
pub struct StructuredConstructorChainArgumentPass;

impl Default for StructuredConstructorChainArgumentPass {
    fn default() -> Self {
        Self
    }
}

fn select_intrinsic(
    condition: SemanticExpression,
    when_true: SemanticExpression,
    when_false: SemanticExpression,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression::new(
        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("ssa.select"),
            arguments: Arc::from(vec![condition, when_true, when_false]),
            access: None,
            is_slot_address: false,
            access_width: 0,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::new()),
            argument_registers: Arc::from(Vec::new()),
            usage_method: None,
            usage_field: None,
        },
        ty,
        evidence.clone(),
    )
}

impl StructuredConstructorChainArgumentPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: StructuredStatement,
        context: &StructuredResugaringContext,
    ) -> StructuredStatement {
        if context.semantic.method.name.as_ref() != ".ctor" || context.semantic.is_static {
            return body;
        }
        let StructuredStatement::Block {
            statements: body_statements,
            ..
        } = &body
        else {
            return body;
        };
        let mut statements: Vec<StructuredStatement> = body_statements.iter().cloned().collect();
        let mut chain: Option<usize> =
            (0..statements.len()).find(|index| Self::chain_call(&statements[*index]).is_some());
        let mut changed = false;

        while let Some(chain_index) = chain {
            if chain_index == 0 {
                break;
            }
            let Some(call) = Self::chain_call(&statements[chain_index]) else {
                break;
            };

            // 双臂条件赋值收回三目。
            if let StructuredStatement::If {
                condition,
                then,
                otherwise: Some(otherwise),
                ..
            } = &statements[chain_index - 1]
                && Self::is_pure(condition)
                && let Some(when_true) = Self::assignments(then)
                && let Some(when_false) = Self::assignments(otherwise)
                && !when_true.is_empty()
                && when_true.keys().collect::<HashSet<_>>()
                    == when_false.keys().collect::<HashSet<_>>()
                && Self::only_chain_arguments(&body, &call, when_true.keys())
            {
                let arguments: Vec<SemanticExpression> = Self::call_arguments(&call)
                    .iter()
                    .map(|argument| {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && let Some(value) = when_true.get(id)
                        {
                            select_intrinsic(
                                (**condition).clone(),
                                value.clone(),
                                when_false[id].clone(),
                                argument.ty.clone(),
                                &argument.evidence,
                            )
                        } else {
                            argument.clone()
                        }
                    })
                    .collect();
                Self::replace_chain_arguments(
                    &mut statements,
                    chain_index,
                    &call,
                    Arc::from(arguments),
                );
                statements.remove(chain_index - 1);
                chain = Some(chain_index - 1);
                changed = true;
                continue;
            }

            // 单臂条件赋值（`x = a ?? b` 降成的形状）收回 `ssa.select` 并代入初始化器。
            if chain_index >= 2
                && let StructuredStatement::If {
                    condition,
                    then,
                    otherwise: None,
                    ..
                } = &statements[chain_index - 1]
                && Self::is_pure(condition)
                && Self::single_assignment(then).is_some()
            {
                let (fallback_target, fallback_value) =
                    Self::single_assignment(then).expect("checked");
                if Self::is_chain_argument_expression(&fallback_value)
                    && !CoreWalk::all(Some(&Arc::new(fallback_value.clone()))).iter().any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == fallback_target.0)
                    })
                    && let StructuredStatement::Semantic { statement: init_sem, .. } =
                        &statements[chain_index - 2]
                    && let SemanticStatementKind::Assign {
                        target: init_target,
                        value: init_value,
                    } = &init_sem.kind
                    && matches!(&init_target.kind, SemanticExpressionKind::Local { id, .. } if *id == fallback_target.0)
                    && Self::is_pure(init_value)
                    && let Some(single_arg_index) =
                        Self::try_single_chain_argument_index(&call, fallback_target.0)
                    && Self::preceding_arguments_are_pure(&call, single_arg_index)
                    && Self::mentions_in(&body, fallback_target.0)
                        == 3 + Self::mentions_in_expression(condition, fallback_target.0)
                {
                    let init_value_owned = (**init_value).clone();
                    let substituted = SemanticExpressionRewrite::expression(
                        condition.clone(),
                        &|expr: Arc<SemanticExpression>| {
                            if matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if *id == fallback_target.0)
                            {
                                Arc::new(init_value_owned.clone())
                            } else {
                                expr
                            }
                        },
                        true,
                    );
                    let selected = select_intrinsic(
                        (*substituted).clone(),
                        fallback_value.clone(),
                        (**init_value).clone(),
                        fallback_target.1.clone(),
                        &Self::call_arguments(&call)[single_arg_index].evidence,
                    );
                    let mut arguments: Vec<SemanticExpression> =
                        Self::call_arguments(&call).iter().cloned().collect();
                    arguments[single_arg_index] = selected;
                    Self::replace_chain_arguments(
                        &mut statements,
                        chain_index,
                        &call,
                        Arc::from(arguments),
                    );
                    statements.remove(chain_index - 1);
                    statements.remove(chain_index - 2);
                    chain = Some(chain_index - 2);
                    changed = true;
                    continue;
                }
            }

            // 紧邻构造链调用前的单次使用临时局部直接代入初始化器。
            if let StructuredStatement::Semantic { statement: sem, .. } =
                &statements[chain_index - 1]
                && let SemanticStatementKind::Assign {
                    target: temp_target,
                    value: initializer_value,
                } = &sem.kind
                && let SemanticExpressionKind::Local { id: temp_id, .. } = &temp_target.kind
                && Self::is_chain_argument_expression(initializer_value)
                && let Some(arg_index) = Self::try_single_chain_argument_index(&call, *temp_id)
                && Self::preceding_arguments_are_pure(&call, arg_index)
                && Self::mentions_in(&body, *temp_id) == 2
            {
                let mut arguments: Vec<SemanticExpression> =
                    Self::call_arguments(&call).iter().cloned().collect();
                arguments[arg_index] = (**initializer_value).clone();
                Self::replace_chain_arguments(
                    &mut statements,
                    chain_index,
                    &call,
                    Arc::from(arguments),
                );
                statements.remove(chain_index - 1);
                chain = Some(chain_index - 1);
                changed = true;
                continue;
            }

            break;
        }

        if changed {
            StructuredStatementFactory::block(statements)
        } else {
            body
        }
    }

    fn call_arguments(call: &SemanticExpression) -> &Arc<[SemanticExpression]> {
        match &call.kind {
            SemanticExpressionKind::Call { arguments, .. } => arguments,
            _ => unreachable!(),
        }
    }

    fn replace_chain_arguments(
        statements: &mut [StructuredStatement],
        chain_index: usize,
        call: &SemanticExpression,
        arguments: Arc<[SemanticExpression]>,
    ) {
        let mut rewritten_call = call.clone();
        if let SemanticExpressionKind::Call {
            arguments: slot, ..
        } = &mut rewritten_call.kind
        {
            *slot = arguments;
        }
        let StructuredStatement::Semantic {
            statement: site_statement,
            evidence: site_evidence,
        } = &statements[chain_index]
        else {
            unreachable!()
        };
        statements[chain_index] = StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(rewritten_call),
                },
                evidence: site_statement.evidence.clone(),
            },
            evidence: site_evidence.clone(),
        };
    }

    fn mentions_in_expression(expression: &SemanticExpression, local_id: i32) -> usize {
        CoreWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .filter(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
            .count()
    }

    fn mentions_in(body: &StructuredStatement, local_id: i32) -> usize {
        StructuredExpressionWalk::all(body)
            .iter()
            .filter(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
            .count()
    }

    fn is_chain_argument_expression(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_chain_argument_expression(receiver),
            },
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::is_chain_argument_expression(operand)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_chain_argument_expression(left)
                    && Self::is_chain_argument_expression(right)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => name.as_ref() == "Default" && arguments.is_empty(),
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                (receiver
                    .as_ref()
                    .is_none_or(|item| Self::is_chain_argument_expression(item)))
                    && arguments.iter().all(Self::is_chain_argument_expression)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                arguments.iter().all(Self::is_chain_argument_expression)
            }
            // C# `array.Length is null` 一支：Rust 的 length 恒在，直接验它。
            SemanticExpressionKind::NewArray {
                length, elements, ..
            } => {
                Self::is_chain_argument_expression(length)
                    && elements.iter().all(Self::is_chain_argument_expression)
            }
            _ => false,
        }
    }

    fn try_single_chain_argument_index(call: &SemanticExpression, local_id: i32) -> Option<usize> {
        let mut found: Option<usize> = None;
        for (index, argument) in Self::call_arguments(call).iter().enumerate() {
            if matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) {
                if found.is_some() {
                    return None;
                }
                found = Some(index);
            } else if CoreWalk::all(Some(&Arc::new(argument.clone()))).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            }) {
                return None;
            }
        }
        found
    }

    fn preceding_arguments_are_pure(call: &SemanticExpression, arg_index: usize) -> bool {
        Self::call_arguments(call)[..arg_index].iter().all(|arg| {
            Self::is_pure(arg)
                || matches!(&arg.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty())
        })
    }

    fn chain_call(statement: &StructuredStatement) -> Option<SemanticExpression> {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return None;
        };
        if let SemanticStatementKind::Expression { value } = &sem.kind
            && let SemanticExpressionKind::Call {
                method: Some(method),
                receiver: Some(receiver),
                ..
            } = &value.kind
            && method.name.as_ref() == ".ctor"
            && matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            )
        {
            Some((**value).clone())
        } else {
            None
        }
    }

    /// 一臂的语句全是给局部赋纯读（每个局部一次）时的 局部 → 值。
    fn assignments(arm: &StructuredStatement) -> Option<HashMap<i32, SemanticExpression>> {
        let StructuredStatement::Block { statements, .. } = arm else {
            return None;
        };
        let mut values: HashMap<i32, SemanticExpression> = HashMap::new();
        for statement in statements.iter() {
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                return None;
            };
            let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                return None;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return None;
            };
            if !Self::is_pure(value) || values.contains_key(id) {
                return None;
            }
            values.insert(*id, (**value).clone());
        }
        Some(values)
    }

    /// 单臂恰好一句给局部赋值时返回 (id, ty) 与值。
    fn single_assignment(
        arm: &StructuredStatement,
    ) -> Option<((i32, TypeConstraint), SemanticExpression)> {
        let StructuredStatement::Block { statements, .. } = arm else {
            return None;
        };
        if statements.len() != 1 {
            return None;
        }
        let StructuredStatement::Semantic { statement: sem, .. } = &statements[0] else {
            return None;
        };
        let SemanticStatementKind::Assign { target, value } = &sem.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        Some(((*id, target.ty.clone()), (**value).clone()))
    }

    fn is_pure(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_pure(receiver),
            },
            SemanticExpressionKind::Unary { operand, .. } => Self::is_pure(operand),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure(left) && Self::is_pure(right)
            }
            _ => false,
        }
    }

    /// 这组局部在这个 if/else 之外只作为这次调用的整条实参出现。
    fn only_chain_arguments<'a>(
        body: &StructuredStatement,
        call: &SemanticExpression,
        locals: impl Iterator<Item = &'a i32>,
    ) -> bool {
        let ids: HashSet<i32> = locals.copied().collect();
        if ids.iter().any(|id| {
            Self::call_arguments(call)
                .iter()
                .filter(|argument| {
                    matches!(&argument.kind, SemanticExpressionKind::Local { id: local_id, .. } if local_id == id)
                })
                .count()
                != 1
        }) {
            return false;
        }
        let allowed = ids.len() * 3;
        let mentions = StructuredExpressionWalk::all(body)
            .iter()
            .filter(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if ids.contains(id))
            })
            .count();
        mentions == allowed
    }
}

impl IStructuredResugaringPass for StructuredConstructorChainArgumentPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_core(*body, context))
    }
}
