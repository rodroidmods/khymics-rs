//! Port of `Khymics.Decompiler/Structuring/StructuredEnumBoxPass.cs`
//! (356 lines): 把「枚举类型上的多参 `new T(…)`」收成被装箱的那个枚举值。
//!
//! il2cpp（2020–6000）装箱走 `il2cpp_value_box(klass, &value)`，
//! 枚举的托管布局只有编译器生成的 `value__`（ECMA-335）。
//! TypeInfo 加载加上调用后残留的 ABI 寄存器，常被收成
//! `new SomeEnum(live-in, live-in, Default(), …)`——C# 里枚举没有这种构造。
//!
//! 只在 metadata / `value__` 认定这是枚举时改写。普通结构的
//! `new Vector3(x, y, z)` 不动。不绑成员名、脚本或 Unity 版本。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticAbi, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

type Reaching = HashMap<i32, Arc<SemanticExpression>>;

/// C# `StructuredEnumBoxPass : IStructuredResugaringPass`。
pub struct StructuredEnumBoxPass;

impl Default for StructuredEnumBoxPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredEnumBoxPass {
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
            Self::remember(&rewritten, &mut reaching);
            rewritten_statements.push(rewritten);
        }
        StructuredStatementFactory::block(rewritten_statements)
    }

    fn remember(statement: &StructuredStatement, reaching: &mut Reaching) {
        if let StructuredStatement::Semantic { statement, .. } = statement
            && let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            reaching.insert(*id, value.clone());
        }
    }

    fn rewrite_structured(
        statement: &StructuredStatement,
        context: &StructuredResugaringContext,
        reaching: &Reaching,
    ) -> StructuredStatement {
        // 嵌套块沿用当前 reaching（块内副本的写入不外泄，与 C# 一致）。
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
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                *condition = Self::rewrite_expr(condition, context, reaching);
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
                // 先取出已克隆的子节点再递归，避免借用冲突。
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
            _ => {}
        }
        let current = Arc::new(current);
        Self::try_box(&current, context, reaching).unwrap_or(current)
    }

    fn try_box(
        expression: &Arc<SemanticExpression>,
        context: &StructuredResugaringContext,
        reaching: &Reaching,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !Self::is_enum_type(expression, object_type, context) {
            return None;
        }

        let payload = Self::try_payload(arguments, reaching)?;
        let enum_type = TypeConstraint::Enum {
            ty: object_type.clone(),
            underlying: Box::new(TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: expression.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }),
            evidence: expression.evidence.clone(),
        };
        let boxed = match payload {
            None => SemanticExpression::new(
                SemanticExpressionKind::Constant {
                    value: ConstValue::I64(0),
                    written_to_register: false,
                },
                enum_type,
                expression.evidence.clone(),
            ),
            Some(payload) => {
                if let SemanticExpressionKind::Constant { value, .. } = &payload.kind
                    && let Some(bits) = SemanticConstants::try_int64_value(value)
                {
                    let mut rewritten = payload.clone();
                    if let SemanticExpressionKind::Constant {
                        value: rewritten_value,
                        ..
                    } = &mut rewritten.kind
                    {
                        *rewritten_value = ConstValue::I64(bits);
                    }
                    rewritten.ty = enum_type;
                    rewritten
                } else {
                    let mut rewritten = payload.clone();
                    rewritten.evidence = payload.evidence.union(&expression.evidence);
                    rewritten.ty = enum_type;
                    rewritten
                }
            }
        };
        Some(Arc::new(boxed))
    }

    /// 外层 `None` 表示有不止一个载荷候选（放弃）；内层 `None` 表示全是残留。
    fn try_payload(
        arguments: &[SemanticExpression],
        reaching: &Reaching,
    ) -> Option<Option<SemanticExpression>> {
        let mut payload: Option<SemanticExpression> = None;
        for argument in arguments {
            let current = Self::resolve(argument, reaching);
            if Self::is_leftover(&current) {
                continue;
            }

            // 多参一定是 TypeInfo + ABI 残留。只有整数字面量才是装箱载荷；
            // 单独一个实参才可能是 `box(e, &local)` 的那个 local。
            if SemanticConstants::try_int64(&current).is_none() && arguments.len() > 1 {
                continue;
            }

            if payload.is_some() {
                return None;
            }

            payload = Some(current);
        }

        Some(payload)
    }

    fn resolve(expression: &SemanticExpression, reaching: &Reaching) -> SemanticExpression {
        let current = Self::peel(expression);
        if let SemanticExpressionKind::Local { id, .. } = &current.kind
            && let Some(defined) = reaching.get(id)
        {
            return Self::peel(defined);
        }
        current
    }

    fn is_leftover(expression: &SemanticExpression) -> bool {
        if SemanticAbi::is_placeholder(expression)
            || matches!(expression.kind, SemanticExpressionKind::Unknown { .. })
            || matches!(
                expression.ty,
                TypeConstraint::Unknown { .. }
                    | TypeConstraint::Conflict { .. }
                    | TypeConstraint::Float { .. }
            )
        {
            return true;
        }

        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    fn is_enum_type(
        created: &SemanticExpression,
        object_type: &TypeKey,
        context: &StructuredResugaringContext,
    ) -> bool {
        if Self::is_system_enum(object_type) {
            return false;
        }

        if matches!(created.ty, TypeConstraint::Enum { .. }) {
            return true;
        }

        if context
            .enums
            .as_deref()
            .is_some_and(|enums| enums.is_enum(object_type))
        {
            return true;
        }

        context.field_lookup.as_deref().is_some_and(|lookup| {
            lookup
                .find_instance_field_by_name(object_type, "value__", None)
                .is_some()
        })
    }

    fn is_system_enum(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System" && matches!(ty.name.as_ref(), "Enum" | "ValueType")
    }

    fn peel(expression: &SemanticExpression) -> SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
                && arguments.len() == 1 =>
            {
                Self::peel(&arguments[0])
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "int_convert"
                        | "uint_convert"
                        | "cast"
                        | "truncate"
                        | "zero_extend"
                        | "sign_extend"
                ) =>
            {
                Self::peel(operand)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "op_Implicit" | "op_Explicit" | "int_convert" | "uint_convert" | "cast"
            ) && arguments.len() == 1 =>
            {
                Self::peel(&arguments[0])
            }
            _ => expression.clone(),
        }
    }
}

impl IStructuredResugaringPass for StructuredEnumBoxPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(StructuredEnumBoxPass::rewrite_block(
            &body,
            context,
            &HashMap::new(),
        ))
    }
}
