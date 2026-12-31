//! Port of `Khymics.Decompiler/Structuring/StructuredDefaultArgumentOverloadPass.cs` (82 lines):
//! 内联掉的默认实参重载折回。Unity 的 <c>Mathf.SmoothDamp(c, t, ref v, smoothTime)</c> 本体是补上 <c>Mathf.Infinity, Time.deltaTime</c>
//! 再调全参版本；clang 把它内联了，调用方剩下 <c>Mathf.SmoothDamp(c, t, ref v, smoothTime, float.PositiveInfinity, Time.deltaTime)</c>（g2 22 处）。
//! 尾部实参正是某个较短重载补上的那几个固定值（同一个常量、同一个无参静态调用 / 静态字段 / 固定分配）时换成那个重载：调的还是同一个方法，
//! 尾部那几个都在头几个实参之后、按实参次序求值，换过去次序不变。判据见 <see cref="IInlinedAccessorPolicy.FindShortOverloads"/>，取形参最少的那个。
//! 放在最后一次内联之后：那时尾部的 <c>Time.deltaTime</c> 才代进了实参。不折进正在反编译的方法自己——那个较短重载自己的本体就是这次调用，
//! 折了成自己调自己（g2 AudioManager.PlayClipAtPosition 的两参版本）。较短重载的形参类型要与这次调用头几个实参的形参类型逐个相同
//! （<c>M(string a) =&gt; M(a, 0)</c> 时 <c>M(obj, 0)</c> 写成 <c>M(obj)</c> 就编不过）；查不到的不折。
//!
//! NOTE(port): C# 的 `context.FieldLookup is IInlinedAccessorPolicy` 向下转型在 Rust 里以
//! 显式槽位承载（`with_lookups`，默认 `None`），找不到槽位等价于转型失败。
//! C# `ParameterTypes.IsDefault` 按 sibling 口径以零长 `Arc<[…]>` 承接（见文件头）。

use std::sync::Arc;

use khymics_core::ir::{CallDispatch, ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::MethodKey;

use crate::semantics::inlined_accessors::{IInlinedAccessorPolicy, InlinedAccessorBodies};
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDefaultArgumentOverloadPass : IStructuredResugaringPass`。
pub struct StructuredDefaultArgumentOverloadPass {
    policy: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
}

impl Default for StructuredDefaultArgumentOverloadPass {
    fn default() -> Self {
        Self::new()
    }
}

impl StructuredDefaultArgumentOverloadPass {
    pub fn new() -> Self {
        Self { policy: None }
    }

    /// 槽位装配：C# 从 `context.FieldLookup` 向下转型取 `IInlinedAccessorPolicy` 的面。
    pub fn with_lookups(
        mut self,
        policy: Option<Arc<dyn IInlinedAccessorPolicy + Send + Sync>>,
    ) -> Self {
        self.policy = policy;
        self
    }
}

impl IStructuredResugaringPass for StructuredDefaultArgumentOverloadPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let policy_face = self
            .policy
            .clone()
            .or_else(|| context.accessor_policy.clone());
        let Some(policy) = policy_face.as_ref() else {
            return body;
        };
        let current = context.semantic.method.clone();
        let policy: &dyn IInlinedAccessorPolicy = policy.as_ref();
        let none: Option<
            &fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement,
        > = None;
        Box::new(StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| Self::shorten(expression, &current, policy),
            none,
        ))
    }
}

impl StructuredDefaultArgumentOverloadPass {
    /// C# `Shorten`。
    fn shorten(
        expression: Arc<SemanticExpression>,
        current: &MethodKey,
        policy: &dyn IInlinedAccessorPolicy,
    ) -> Arc<SemanticExpression> {
        let (callee, receiver_is_null, arguments, parameter_types) = match &expression.kind {
            SemanticExpressionKind::Call {
                dispatch: CallDispatch::Direct,
                method: Some(callee),
                receiver,
                arguments,
                parameter_types,
                structure_return: None,
                ..
            } => (
                callee.clone(),
                receiver.is_none(),
                arguments.clone(),
                parameter_types.clone(),
            ),
            _ => return expression,
        };

        for overload in policy.find_short_overloads(
            &callee,
            receiver_is_null,
            arguments.len() as i32,
            &current.declaring_type,
        ) {
            let parameters = overload.parameters as usize;
            if parameters + overload.tail.len() != arguments.len()
                || InlinedAccessorBodies::same_method(&overload.method, current)
                || overload.parameter_types.is_empty()
                || parameter_types.is_empty()
                || overload.parameter_types.len() != parameters
                || parameter_types.len() != arguments.len()
                || overload.parameter_types.len() > parameter_types.len()
                || !overload
                    .parameter_types
                    .iter()
                    .enumerate()
                    .all(|(index, ty)| Self::same_type(ty, &parameter_types[index]))
                || !overload
                    .tail
                    .iter()
                    .enumerate()
                    .all(|(index, fixed_value)| {
                        Self::equal_fixed_value(
                            &Self::normalized(Arc::new(arguments[parameters + index].clone())),
                            &Self::normalized(Arc::new(fixed_value.clone())),
                        )
                    })
            {
                continue;
            }

            let mut rewritten = (*expression).clone();
            if let SemanticExpressionKind::Call {
                method,
                display_name,
                arguments: rewritten_arguments,
                parameter_types: rewritten_types,
                ..
            } = &mut rewritten.kind
            {
                *method = Some(overload.method.clone());
                *display_name = overload.method.name.clone();
                *rewritten_arguments = Arc::from(arguments[..parameters].to_vec());
                *rewritten_types = Arc::from(parameter_types[..parameters].to_vec());
            }
            return Arc::new(rewritten);
        }

        expression
    }

    fn equal_fixed_value(actual: &SemanticExpression, expected: &SemanticExpression) -> bool {
        if let (
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(left),
                ..
            },
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(right),
                ..
            },
        ) = (&actual.kind, &expected.kind)
        {
            return left.to_bits() == right.to_bits();
        }
        if let (
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(left),
                ..
            },
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(right),
                ..
            },
        ) = (&actual.kind, &expected.kind)
        {
            return left.to_bits() == right.to_bits();
        }
        StructuralEquality::equal_expression(actual, expected)
    }

    /// <summary>形参类型相同：同一种约束、同宽同符号、同一个类型键、同一引用方向（不比证据——两边是各自解析出来的）。</summary>
    fn same_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (TypeConstraint::Float { width: lw, .. }, TypeConstraint::Float { width: rw, .. }) => {
                lw == rw
            }
            (
                TypeConstraint::Integer {
                    width: lw,
                    signedness: ls,
                    is_character: lc,
                    ..
                },
                TypeConstraint::Integer {
                    width: rw,
                    signedness: rs,
                    is_character: rc,
                    ..
                },
            ) => lw == rw && ls == rs && lc == rc,
            (
                TypeConstraint::Enum { ty: l, .. },
                TypeConstraint::Enum { ty: r, .. },
            ) => l.to_string() == r.to_string(),
            (
                TypeConstraint::ManagedValue { ty: l, .. },
                TypeConstraint::ManagedValue { ty: r, .. },
            ) => l.to_string() == r.to_string(),
            (
                TypeConstraint::ManagedReference { ty: Some(l), .. },
                TypeConstraint::ManagedReference { ty: Some(r), .. },
            ) => l.to_string() == r.to_string(),
            (
                TypeConstraint::ManagedByRef {
                    ty: Some(l),
                    direction: ld,
                    ..
                },
                TypeConstraint::ManagedByRef {
                    ty: Some(r),
                    direction: rd,
                    ..
                },
            ) => ld == rd && l.to_string() == r.to_string(),
            _ => false,
        }
    }

    /// <summary>
    /// 去掉窄转换；浮点定型、值还是寄存器位的常量写成浮点值（提升出来的重载本体里 +Inf 还是 <c>0x7F800000</c>，调用方那边已折成 Infinity）。
    /// </summary>
    fn normalized(value: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let peeled = InlinedAccessorBodies::peel_conversions(value);
        if let SemanticExpressionKind::Constant {
            value: raw,
            written_to_register,
        } = &peeled.kind
            && let TypeConstraint::Float { width, .. } = &peeled.ty
            && !matches!(raw, ConstValue::F32(_) | ConstValue::F64(_))
            && let Some(bits) = SemanticConstants::try_int64(&peeled)
        {
            let converted = if *width == 64 {
                ConstValue::F64(f64::from_bits(bits as u64))
            } else {
                ConstValue::F32(f32::from_bits(bits as i32 as u32))
            };
            let mut rewritten = (*peeled).clone();
            rewritten.kind = SemanticExpressionKind::Constant {
                value: converted,
                written_to_register: *written_to_register,
            };
            return Arc::new(rewritten);
        }
        peeled
    }
}
