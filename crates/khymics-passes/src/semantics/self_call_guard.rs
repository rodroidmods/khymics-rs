//! Port of `Khymics.Decompiler/Semantics/SelfCallGuard.cs`.

use khymics_core::ir::{
    CallDispatch, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
};
use khymics_core::model::TypeKey;

/// 折叠趟的自检：结果里新出现了“在 this 上调用当前方法自己”的直接调用，说明把方法自己的体
/// 认成了内联副本（例如分析 `Clear()` 本身时把它的体折成 `this.Clear()`），那是无限递归。
pub struct SelfCallGuard;

impl SelfCallGuard {
    pub fn introduced(before: &SemanticMethod, after: &SemanticMethod) -> bool {
        Self::count(after) > Self::count(before)
    }

    fn count(method: &SemanticMethod) -> i32 {
        let this = &method.method;
        let mut count = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                    if let SemanticExpressionKind::Call {
                        method: Some(target),
                        receiver: Some(receiver),
                        dispatch: CallDispatch::Direct,
                        ..
                    } = &expression.kind
                        && matches!(
                            &receiver.kind,
                            SemanticExpressionKind::Parameter { index: -1, .. }
                        )
                        && target.name == this.name
                        && TypeKey::same_definition(&target.declaring_type, &this.declaring_type)
                    {
                        count += 1;
                    }
                });
            }
        }
        count
    }
}
