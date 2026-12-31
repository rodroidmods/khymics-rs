//! Port of `Khymics.Decompiler/Structuring/StructuredUnboundEnumArgumentPass.cs`
//! (343 lines): 把「枚举形参上的未绑定 live-in」收成该枚举的默认值 0。
//!
//! ARM64 上枚举 0 经常是 `wzr`，调用一过 SSA 就变成
//! `unknown(未绑定的 SSA live-in)`。C# 里会变成未声明的 `x23`。
//! 形参类型必须来自调用点已有的 `ParameterTypes`，或 metadata 里
//! 唯一匹配 arity 的实例 `.ctor`（il2cpp 2020–6000 都不含 this）。
//! 只收 0，不猜非零，不绑成员名或脚本。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticAbi, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

type Reaching = HashMap<i32, Arc<SemanticExpression>>;

/// C# `StructuredUnboundEnumArgumentPass : IStructuredResugaringPass`。
pub struct StructuredUnboundEnumArgumentPass;

impl Default for StructuredUnboundEnumArgumentPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredUnboundEnumArgumentPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_block(
        block: &StructuredStatement,
        context: &StructuredResugaringContext,
        parent: &Reaching,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut reaching: Reaching = parent.clone();
        let mut rewritten_statements: Vec<StructuredStatement> = Vec::new();
        for statement in statements.iter() {
            let rewritten = Self::rewrite_structured(statement, context, &reaching);
            if let StructuredStatement::Semantic { statement, .. } = &rewritten
                && let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                reaching.insert(*id, value.clone());
            }
            rewritten_statements.push(rewritten);
        }
        StructuredStatementFactory::block(rewritten_statements)
    }

    fn rewrite_structured(
        statement: &StructuredStatement,
        context: &StructuredResugaringContext,
        reaching: &Reaching,
    ) -> StructuredStatement {
        if let StructuredStatement::Block { .. } = statement {
            return Self::rewrite_block(statement, context, reaching);
        }

        let mut out = statement.clone();
        match &mut out {
            StructuredStatement::Semantic { statement, .. } => {
                *statement = Self::rewrite_semantic(statement, context, reaching);
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                ..
            } => {
                *condition = Self::rewrite_expr(condition, context, reaching);
                let copy = reaching.clone();
                *then = Box::new(Self::rewrite_block(then, context, &copy));
                if let Some(otherwise) = otherwise {
                    let copy = reaching.clone();
                    *otherwise = Box::new(Self::rewrite_block(otherwise, context, &copy));
                }
            }
            StructuredStatement::While {
                condition, body, ..
            } => {
                *condition = Self::rewrite_expr(condition, context, reaching);
                let copy = reaching.clone();
                *body = Box::new(Self::rewrite_block(body, context, &copy));
            }
            StructuredStatement::DoWhile {
                body, condition, ..
            } => {
                let copy = reaching.clone();
                *body = Box::new(Self::rewrite_block(body, context, &copy));
                *condition = Self::rewrite_expr(condition, context, reaching);
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => {
                *initializer = Self::rewrite_semantic(initializer, context, reaching);
                *condition = Self::rewrite_expr(condition, context, reaching);
                *iterator = Self::rewrite_semantic(iterator, context, reaching);
                let copy = reaching.clone();
                *body = Box::new(Self::rewrite_block(body, context, &copy));
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                ..
            } => {
                *selector = Self::rewrite_expr(selector, context, reaching);
                let cases_snapshot: Vec<StructuredStatement> = cases.iter().cloned().collect();
                let mut rewritten_cases: Vec<StructuredStatement> =
                    Vec::with_capacity(cases_snapshot.len());
                for case in cases_snapshot.iter() {
                    if let StructuredStatement::SwitchCase { matches, body, .. } = case {
                        let rewritten_matches: Arc<[SemanticExpression]> = matches
                            .iter()
                            .map(|matched| {
                                (*Self::rewrite_expr(&Arc::new(matched.clone()), context, reaching))
                                    .clone()
                            })
                            .collect();
                        let copy = reaching.clone();
                        let rewritten_body = Self::rewrite_block(body, context, &copy);
                        let mut rewritten_case = case.clone();
                        if let StructuredStatement::SwitchCase {
                            matches: case_matches,
                            body: case_body,
                            ..
                        } = &mut rewritten_case
                        {
                            *case_matches = rewritten_matches;
                            *case_body = Box::new(rewritten_body);
                        }
                        rewritten_cases.push(rewritten_case);
                    } else {
                        rewritten_cases.push(case.clone());
                    }
                }
                *cases = Arc::from(rewritten_cases);
                let copy = reaching.clone();
                *default = Box::new(Self::rewrite_block(default, context, &copy));
            }
            StructuredStatement::Try { body, handler, .. } => {
                let copy = reaching.clone();
                *body = Box::new(Self::rewrite_block(body, context, &copy));
                let copy = reaching.clone();
                *handler = Box::new(Self::rewrite_block(handler, context, &copy));
            }
            _ => {}
        }
        out
    }

    fn rewrite_semantic(
        statement: &SemanticStatement,
        context: &StructuredResugaringContext,
        reaching: &Reaching,
    ) -> SemanticStatement {
        let mut out = statement.clone();
        match &mut out.kind {
            SemanticStatementKind::Assign { target, value } => {
                *target = Self::rewrite_expr(target, context, reaching);
                *value = Self::rewrite_expr(value, context, reaching);
            }
            SemanticStatementKind::Expression { value } => {
                *value = Self::rewrite_expr(value, context, reaching);
            }
            SemanticStatementKind::Return { value } => {
                if let Some(value) = value {
                    *value = Self::rewrite_expr(value, context, reaching);
                }
            }
            SemanticStatementKind::Throw { value, .. } => {
                *value = Self::rewrite_expr(value, context, reaching);
            }
            _ => {}
        }
        out
    }

    fn rewrite_expr(
        expression: &Arc<SemanticExpression>,
        context: &StructuredResugaringContext,
        reaching: &Reaching,
    ) -> Arc<SemanticExpression> {
        let mut current = (**expression).clone();
        match &mut current.kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                let old_left = left.clone();
                let old_right = right.clone();
                *left = Self::rewrite_expr(&old_left, context, reaching);
                *right = Self::rewrite_expr(&old_right, context, reaching);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let old = operand.clone();
                *operand = Self::rewrite_expr(&old, context, reaching);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    let old = receiver.clone();
                    *receiver = Self::rewrite_expr(&old, context, reaching);
                }
                let old_arguments: Vec<SemanticExpression> = arguments.iter().cloned().collect();
                *arguments = old_arguments
                    .iter()
                    .map(|argument| {
                        (*Self::rewrite_expr(&Arc::new(argument.clone()), context, reaching))
                            .clone()
                    })
                    .collect();
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let old_arguments: Vec<SemanticExpression> = arguments.iter().cloned().collect();
                *arguments = old_arguments
                    .iter()
                    .map(|argument| {
                        (*Self::rewrite_expr(&Arc::new(argument.clone()), context, reaching))
                            .clone()
                    })
                    .collect();
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                if let Some(receiver) = receiver {
                    let old = receiver.clone();
                    *receiver = Self::rewrite_expr(&old, context, reaching);
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let old_array = array.clone();
                *array = Self::rewrite_expr(&old_array, context, reaching);
                let old_index = index.clone();
                *index = Self::rewrite_expr(&old_index, context, reaching);
                if let Some(second) = second {
                    let old = second.clone();
                    *second = Self::rewrite_expr(&old, context, reaching);
                }
            }
            SemanticExpressionKind::Await { expression } => {
                let old = expression.clone();
                *expression = Self::rewrite_expr(&old, context, reaching);
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let old_arguments: Vec<SemanticExpression> = arguments.iter().cloned().collect();
                *arguments = old_arguments
                    .iter()
                    .map(|argument| {
                        (*Self::rewrite_expr(&Arc::new(argument.clone()), context, reaching))
                            .clone()
                    })
                    .collect();
            }
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => {
                let old_length = length.clone();
                *length = Self::rewrite_expr(&old_length, context, reaching);
                let old_extra: Vec<SemanticExpression> = extra_lengths.iter().cloned().collect();
                *extra_lengths = old_extra
                    .iter()
                    .map(|item| {
                        (*Self::rewrite_expr(&Arc::new(item.clone()), context, reaching)).clone()
                    })
                    .collect();
                let old_elements: Vec<SemanticExpression> = elements.iter().cloned().collect();
                *elements = old_elements
                    .iter()
                    .map(|item| {
                        (*Self::rewrite_expr(&Arc::new(item.clone()), context, reaching)).clone()
                    })
                    .collect();
            }
            _ => {}
        }
        let current = Arc::new(current);
        match &current.kind {
            SemanticExpressionKind::Call { .. } => Self::bind_call(&current, context, reaching),
            SemanticExpressionKind::NewObject { .. } => Self::bind_new(&current, context, reaching),
            _ => current,
        }
    }

    fn bind_call(
        call: &Arc<SemanticExpression>,
        context: &StructuredResugaringContext,
        reaching: &Reaching,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        if parameter_types.is_empty() {
            return call.clone();
        }

        let bound = Self::bind_arguments(arguments, parameter_types, context, reaching);
        let mut rewritten = (**call).clone();
        if let SemanticExpressionKind::Call {
            arguments: rewritten_arguments,
            ..
        } = &mut rewritten.kind
        {
            *rewritten_arguments = bound;
        }
        Arc::new(rewritten)
    }

    fn bind_new(
        created: &Arc<SemanticExpression>,
        context: &StructuredResugaringContext,
        reaching: &Reaching,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            ..
        } = &created.kind
        else {
            return created.clone();
        };

        let declared: Option<Arc<[TypeConstraint]>> = if !parameter_types.is_empty() {
            Some(parameter_types.clone())
        } else {
            context.constructor_lookup().and_then(|lookup| {
                lookup.constructor_parameter_types(object_type, arguments.len() as i32)
            })
        };
        let Some(declared) = declared else {
            return created.clone();
        };
        if declared.is_empty() || declared.len() != arguments.len() {
            return created.clone();
        }

        let bound = Self::bind_arguments(arguments, &declared, context, reaching);
        let mut rewritten = (**created).clone();
        if let SemanticExpressionKind::NewObject {
            arguments: rewritten_arguments,
            parameter_types: rewritten_types,
            ..
        } = &mut rewritten.kind
        {
            *rewritten_arguments = bound;
            *rewritten_types = declared;
        }
        Arc::new(rewritten)
    }

    fn bind_arguments(
        arguments: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
        context: &StructuredResugaringContext,
        reaching: &Reaching,
    ) -> Arc<[SemanticExpression]> {
        let mut builder: Vec<SemanticExpression> = arguments.to_vec();
        let count = builder.len().min(parameter_types.len());
        for index in 0..count {
            if !Self::is_enum_parameter(&parameter_types[index], context)
                || !Self::is_unbound(&builder[index], reaching)
            {
                continue;
            }

            builder[index] = SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: ConstValue::I64(0),
                    written_to_register: false,
                },
                Self::as_enum(&parameter_types[index], &arguments[index].evidence),
                arguments[index].evidence.clone(),
            );
        }

        Arc::from(builder)
    }

    fn is_unbound(expression: &SemanticExpression, reaching: &Reaching) -> bool {
        // 局部上的 Default 只是声明占位，真正的值在分支里赋
        // （FighterDataBase.CalcAttackDamage 的 reportType，机器码 mov w1, w20），不是枚举 0。
        // 只有真正没绑定的寄存器才是 wzr 留下的 0。
        let mut current = expression.clone();
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(defined) = reaching.get(id)
        {
            current = (**defined).clone();
        }

        SemanticAbi::is_unbound_live_in(&current)
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    fn is_enum_parameter(ty: &TypeConstraint, context: &StructuredResugaringContext) -> bool {
        if matches!(ty, TypeConstraint::Enum { .. }) {
            return true;
        }

        let Some(key) = Self::type_key_of(ty) else {
            return false;
        };
        if Self::is_system_enum(&key) {
            return false;
        }

        context
            .enums
            .as_deref()
            .is_some_and(|enums| enums.is_enum(&key))
            || context.field_lookup.as_deref().is_some_and(|lookup| {
                lookup
                    .find_instance_field_by_name(&key, "value__", None)
                    .is_some()
            })
    }

    fn as_enum(ty: &TypeConstraint, evidence: &EvidenceSet) -> TypeConstraint {
        if matches!(ty, TypeConstraint::Enum { .. }) {
            return ty.clone();
        }
        TypeConstraint::Enum {
            ty: Self::type_key_of(ty).unwrap(),
            underlying: Box::new(TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }),
            evidence: evidence.clone(),
        }
    }

    fn is_system_enum(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && matches!(ty.name.as_ref(), "Enum" | "ValueType")
    }

    fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Enum { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }
}

impl IStructuredResugaringPass for StructuredUnboundEnumArgumentPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(StructuredUnboundEnumArgumentPass::rewrite_block(
            &body,
            context,
            &HashMap::new(),
        ))
    }
}
