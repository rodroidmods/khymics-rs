//! Port of `Khymics.Decompiler/Semantics/EvaluationEffects.cs`.
//!
//! 求值一个表达式结点的效果——各趟问「这次求值纯不纯」都问这里，不再各自列一份「哪些调用算纯」。
//! 两个问题，答案出自同一组事实：
//! - `WritesMemory`：这次求值可能改掉别的读会读到的东西吗（别名 / 稳定性分析问它）。
//! - `IsObservable`：结果没人用时，把这次求值删掉会改变程序的行为吗。
//!
//! NOTE(port): core 的 `RuntimeIntrinsic` 没有 C# 的 `Operation` 字段（见 core 的 TODO），
//! 已绑定运行时操作那两条分支在本结构里取不到操作、永不命中；其余分支照原式。

use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
};

use super::known_pure_calls::KnownPureCalls;
use super::semantic_value_stability::SemanticValueStability;

pub struct EvaluationEffects;

impl EvaluationEffects {
    /// 求值这一个结点本身可能写内存：调用 / 分配 / 挂起 / 不明的运行期调用。
    pub fn writes_memory(node: &SemanticExpression) -> bool {
        match &node.kind {
            // 折回的 getter 在二进制里只是一次字段读。
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                ..
            } => false,
            SemanticExpressionKind::Call { .. }
                if KnownPureCalls::is_pure(node) || KnownPureCalls::is_pure_value_query(node) =>
            {
                false
            }
            SemanticExpressionKind::NewObject { .. }
                if KnownPureCalls::is_pure_new_object(node) =>
            {
                false
            }
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::StackAlloc { .. }
            | SemanticExpressionKind::Await { .. } => true,
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) =>
            {
                true
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                !SemanticValueStability::is_pure_intrinsic(name)
            }
            _ => false,
        }
    }

    /// 结果没人用时这次求值还有没有可观察的效果。读、算术、条件码、地址运算没有；
    /// 调用 / 分配 / lambda / await / 指针解引用 / 可抛强转拆箱 有，除非上面那组事实证明没有；
    /// 已绑定的运行时操作只读时没有，会抛的（castclass）算有——删掉就丢了那次异常。
    pub fn is_observable(node: &SemanticExpression) -> bool {
        match &node.kind {
            SemanticExpressionKind::Lambda { .. } | SemanticExpressionKind::Dereference { .. } => {
                true
            }
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(operator.as_ref(), "cast" | "unbox") =>
            {
                true
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("call."),
            _ => Self::writes_memory(node),
        }
    }

    /// 整颗表达式里有没有哪个结点的求值是可观察的。
    pub fn any_observable(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression))
            .iter()
            .any(|node| Self::is_observable(node))
    }
}
