//! Port of `Khymics.Decompiler/Structuring/StructuredSelectMemberPass.cs` (50 lines):
//! clang 把两臂上同一个取值器提到选择外面只调一次：源码 <c>main != null ? main.transform : transform</c> 成了
//! <c>((main != null) ? main : this).transform</c>（g2 SeaWaterPlane.GetFollowPosition、sa Weapon.GetFireDirWithoutPed）。
//! 两臂类型不同（Camera / SeaWaterPlane）时 C# 定不出条件表达式的类型（CS0173），把这次无参调用 / 字段读分进两臂：
//! <c>(c ? a.transform : this.transform)</c>。每次仍只有一臂求值、恰好读一次。两臂是同一个类型时原样（本来就编得过）。

use std::sync::Arc;

use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, TypeConstraint};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredSelectMemberPass : IStructuredResugaringPass`。
pub struct StructuredSelectMemberPass;

impl IStructuredResugaringPass for StructuredSelectMemberPass {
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
            &Self::distribute,
            none,
        ))
    }
}

impl StructuredSelectMemberPass {
    /// C# `Distribute`。
    fn distribute(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                arguments,
                structure_return: None,
                ..
            } if arguments.is_empty()
                && matches!(
                    &receiver.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { .. }
                )
                && Self::different_arms(receiver) =>
            {
                let (condition, when_true, when_false) = Self::select_arms(receiver);
                let mut rewritten = (**receiver).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                    &mut rewritten.kind
                {
                    let with_receiver = |arm: &Arc<SemanticExpression>| {
                        let mut call = (*expression).clone();
                        if let SemanticExpressionKind::Call { receiver, .. } = &mut call.kind {
                            *receiver = Some(arm.clone());
                        }
                        Arc::new(call)
                    };
                    *arguments = Arc::from(vec![
                        (*condition).clone(),
                        (*with_receiver(&when_true)).clone(),
                        (*with_receiver(&when_false)).clone(),
                    ]);
                }
                rewritten.ty = expression.ty.clone();
                Arc::new(rewritten)
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } if matches!(
                &receiver.kind,
                SemanticExpressionKind::RuntimeIntrinsic { .. }
            ) && Self::different_arms(receiver) =>
            {
                let (condition, when_true, when_false) = Self::select_arms(receiver);
                let mut rewritten = (**receiver).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                    &mut rewritten.kind
                {
                    let with_receiver = |arm: &Arc<SemanticExpression>| {
                        let mut field = (*expression).clone();
                        if let SemanticExpressionKind::Field { receiver, .. } = &mut field.kind {
                            *receiver = Some(arm.clone());
                        }
                        Arc::new(field)
                    };
                    *arguments = Arc::from(vec![
                        (*condition).clone(),
                        (*with_receiver(&when_true)).clone(),
                        (*with_receiver(&when_false)).clone(),
                    ]);
                }
                rewritten.ty = expression.ty.clone();
                Arc::new(rewritten)
            }
            _ => expression,
        }
    }

    /// 选择的三份实参（条件、真臂、假臂）。
    fn select_arms(
        select: &Arc<SemanticExpression>,
    ) -> (
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    ) {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &select.kind else {
            unreachable!("checked by caller")
        };
        (
            Arc::new(arguments[0].clone()),
            Arc::new(arguments[1].clone()),
            Arc::new(arguments[2].clone()),
        )
    }

    /// <summary>两臂是不同的引用类型的选择。</summary>
    fn different_arms(select: &Arc<SemanticExpression>) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &select.kind
        else {
            return false;
        };
        SemanticSubstitution::is_select(name)
            && arguments.len() == 3
            && matches!(
                &arguments[1].ty,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            )
            && matches!(
                &arguments[2].ty,
                TypeConstraint::ManagedReference { ty: Some(_), .. }
            )
            && {
                let TypeConstraint::ManagedReference { ty: Some(left), .. } = &arguments[1].ty
                else {
                    return false;
                };
                let TypeConstraint::ManagedReference {
                    ty: Some(right), ..
                } = &arguments[2].ty
                else {
                    return false;
                };
                !TypeKey::same_definition(left, right)
            }
    }
}
