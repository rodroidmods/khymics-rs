//! Port of `Khymics.Decompiler/Structuring/StructuredOperatorComponentPass.cs` (85 lines):
//! 按分量算的标量运算结果上再读分量（代入之后才连起来的 <c>(safeArea /f w).xMin</c>）：写成分量上的运算 <c>safeArea.xMin / w</c>。
//! 结构体没有这种运算符，运算对象是首 lane 寄存器代表的那颗值，读的就是它的这个成员。字段读和内联的取值器一样。
//! 对象初始化器上读成员同理。

use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::semantics::known_pure_calls::KnownPureCalls;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredOperatorComponentPass : IStructuredResugaringPass`。
pub struct StructuredOperatorComponentPass;

impl IStructuredResugaringPass for StructuredOperatorComponentPass {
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

impl StructuredOperatorComponentPass {
    /// C# `Rewrite` 的表达式映射。
    fn convert(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        // 字段读：接收者是逐 lane 的标量运算。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &receiver.kind
            && matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
        {
            let declaring = &key.declaring_type;
            let new_left = match &left.ty {
                TypeConstraint::ManagedValue { ty: lt, .. }
                    if TypeKey::same_definition(lt, declaring) =>
                {
                    let mut field = (*expression).clone();
                    if let SemanticExpressionKind::Field { receiver, .. } = &mut field.kind {
                        *receiver = Some(left.clone());
                    }
                    Arc::new(field)
                }
                _ => left.clone(),
            };
            let new_right = match &right.ty {
                TypeConstraint::ManagedValue { ty: rt, .. }
                    if TypeKey::same_definition(rt, declaring) =>
                {
                    let mut field = (*expression).clone();
                    if let SemanticExpressionKind::Field { receiver, .. } = &mut field.kind {
                        *receiver = Some(right.clone());
                    }
                    Arc::new(field)
                }
                _ => right.clone(),
            };
            let mut lanes = (**receiver).clone();
            if let SemanticExpressionKind::Binary { left, right, .. } = &mut lanes.kind {
                *left = new_left;
                *right = new_right;
            }
            lanes.ty = expression.ty.clone();
            return Arc::new(lanes);
        }

        // 内联取值器：接收者是逐 lane 的标量运算。
        if let SemanticExpressionKind::Call {
            method,
            arguments,
            inlined_accessor: InlinedAccessorKind::Getter,
            inlined_field: Some(_),
            receiver: Some(receiver),
            ..
        } = &expression.kind
            && arguments.is_empty()
            && let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &receiver.kind
            && matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f")
        {
            let make = |side: &Arc<SemanticExpression>| {
                let side_declaring = match &side.ty {
                    TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                    _ => None,
                };
                let matches_declaring = method.as_ref().is_some_and(|method| {
                    side_declaring
                        .as_ref()
                        .is_some_and(|ty| TypeKey::same_definition(ty, &method.declaring_type))
                });
                if matches_declaring {
                    let mut getter = (*expression).clone();
                    if let SemanticExpressionKind::Call { receiver, .. } = &mut getter.kind {
                        *receiver = Some(side.clone());
                    }
                    Arc::new(getter)
                } else {
                    side.clone()
                }
            };
            let new_left = make(left);
            let new_right = make(right);
            let mut lanes = (**receiver).clone();
            if let SemanticExpressionKind::Binary { left, right, .. } = &mut lanes.kind {
                *left = new_left;
                *right = new_right;
            }
            lanes.ty = expression.ty.clone();
            return Arc::new(lanes);
        }

        // 指针经过 φ 的读（`p = i == 2 ? &this.z : i == 1 ? &this.y : &this.x; return *p`）：字段是按最后那路的外层类型解的，写在别的路上读的就是这颗值本身。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(holder),
            is_static: false,
        } = &expression.kind
            && let TypeConstraint::ManagedValue { ty: held, .. } = &holder.ty
            && let TypeConstraint::ManagedValue { ty: read, .. } = &expression.ty
            && TypeKey::same_definition(held, read)
            && !TypeKey::same_definition(held, &key.declaring_type)
        {
            return holder.clone();
        }

        // 对象初始化器上读刚写的成员（位域打包的 `new Range { lower = x }` 取回 lower）：就是那个值。
        // 仅当构造本身无副作用（值类型无构造器对象初始化器或已知纯构造器）且其余成员值均纯、不抛时才可折叠。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(created),
            is_static: false,
        } = &expression.kind
            && let SemanticExpressionKind::NewObject {
                members,
                arguments: values,
                ..
            } = &created.kind
            && !members.is_empty()
            && (matches!(created.ty, TypeConstraint::ManagedValue { .. })
                || KnownPureCalls::is_pure(created))
            && members.len() == values.len()
            && let Some(position) = members
                .iter()
                .position(|member| FieldKey::same_definition(member, key))
            && values
                .iter()
                .enumerate()
                .all(|(index, value)| index == position || Self::is_pure(value))
        {
            return Arc::new(values[position].clone());
        }

        expression
    }

    /// C# `IsPure`。
    fn is_pure(value: &SemanticExpression) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => {
                    !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                }
                SemanticExpressionKind::Unary { operator, .. } => !matches!(
                    operator.as_ref(),
                    "pre_inc" | "post_inc" | "pre_dec" | "post_dec" | "cast" | "unbox" | "box"
                ),
                SemanticExpressionKind::Field {
                    is_static: true,
                    receiver: None,
                    ..
                } => KnownPureCalls::is_constant_field(node),
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => {
                    StructuredLocalWrites::stack_root(receiver).is_some()
                        || matches!(
                            &receiver.kind,
                            SemanticExpressionKind::Parameter { index: -1, .. }
                        )
                }
                _ => false,
            })
    }
}
