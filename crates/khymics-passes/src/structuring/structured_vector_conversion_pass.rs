//! Port of `Khymics.Decompiler/Structuring/StructuredVectorConversionPass.cs` (91 lines):
//! Unity 向量之间的隐式转换被内联成逐分量构造：<c>new Vector2(p.x, p.y)</c>（p 是 Vector3，源码是把 p 交给 Vector2 形参，
//! trench 的 <c>Physics2D.Raycast(position, right, …)</c>）、<c>new Vector3(v.x, v.y, 0f)</c>（v 是 Vector2）、Vector4 与 Vector2 / Vector3 互转。
//! 写回那次转换（<c>op_Implicit</c>，发射成 <c>(Vector2)p</c>）；同一类型的逐分量构造就是 p 本身。目标多出的分量必须是 +0f（Unity 的转换补 0），
//! 每个分量按序取自同一个 p，p 求值不写任何东西才收（多读的几次只是同一个值）。

use std::sync::Arc;

use khymics_core::ir::{
    CallDispatch, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_remainder_pass::StructuredRemainderPass;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredVectorConversionPass : IStructuredResugaringPass`。
pub struct StructuredVectorConversionPass;

const COMPONENTS: [&str; 4] = ["x", "y", "z", "w"];

impl IStructuredResugaringPass for StructuredVectorConversionPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        Box::new(StructuredExpressionMap::map_block(
            &body,
            &Self::convert,
            none,
        ))
    }
}

impl StructuredVectorConversionPass {
    /// C# `Convert`。
    fn convert(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let TypeConstraint::ManagedValue { .. } = &expression.ty else {
            return expression;
        };
        let SemanticExpressionKind::NewObject {
            object_type: created_type,
            arguments,
            members,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if !members.is_empty() {
            return expression;
        }
        let Some(width) = Self::width(created_type) else {
            return expression;
        };
        if arguments.len() as i32 != width || arguments.is_empty() {
            return expression;
        }
        let SemanticExpressionKind::Field {
            receiver: Some(source),
            ..
        } = &arguments[0].kind
        else {
            return expression;
        };
        let TypeConstraint::ManagedValue {
            ty: source_type, ..
        } = &source.ty
        else {
            return expression;
        };
        let source_type = source_type.clone();
        let Some(source_width) = Self::width(&source_type) else {
            return expression;
        };
        if !StructuredRemainderPass::reads_only(source) {
            return expression;
        }

        for index in 0..width {
            let argument = &arguments[index as usize];
            let matches = if index < source_width {
                let SemanticExpressionKind::Field {
                    key,
                    receiver: Some(receiver),
                    is_static: false,
                } = &argument.kind
                else {
                    return expression;
                };
                key.name.as_ref() == COMPONENTS[index as usize]
                    && TypeKey::same_definition(&key.declaring_type, &source_type)
                    && StructuralEquality::equal_expression(receiver, source)
            } else {
                Self::is_positive_zero(argument)
            };
            if !matches {
                return expression;
            }
        }

        if width == source_width {
            return source.clone();
        }

        // 运算符声明在哪个类型上：Vector2 ↔ Vector3 在 Vector2 里，涉及 Vector4 的在 Vector4 里。
        let owner = if width == 4 || source_width == 4 {
            if width == 4 {
                created_type.clone()
            } else {
                source_type.clone()
            }
        } else if width == 2 {
            created_type.clone()
        } else {
            source_type.clone()
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: Some(MethodKey::new(owner, "op_Implicit")),
                display_name: Arc::from("op_Implicit"),
                receiver: None,
                arguments: Arc::from(vec![(**source).clone()]),
                dispatch: CallDispatch::Direct,
                parameter_types: Arc::from(vec![source.ty.clone()]),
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
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    /// C# `Width`。
    fn width(ty: &TypeKey) -> Option<i32> {
        if ty.namespace.as_ref() != "UnityEngine" {
            return None;
        }
        match ty.name.as_ref() {
            "Vector2" => Some(2),
            "Vector3" => Some(3),
            "Vector4" => Some(4),
            _ => None,
        }
    }

    /// C# `IsPositiveZero`。
    fn is_positive_zero(expression: &SemanticExpression) -> bool {
        if !matches!(expression.ty, TypeConstraint::Float { .. }) {
            return false;
        }
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return false;
        };
        match value {
            ConstValue::F32(single) => single.to_bits() == 0,
            ConstValue::F64(wide) => wide.to_bits() == 0,
            ConstValue::Null => false,
            _ => SemanticConstants::try_int64(expression) == Some(0),
        }
    }
}
