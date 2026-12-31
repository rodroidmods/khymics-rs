//! Port of `Khymics.Decompiler/Semantics/TrivialConstructorBodies.cs`.
//!
//! 平凡构造器的体：除了不带值的 return，只有「第 k 个形参写进 this 的一个字段」，每个形参、每个字段各一次
//! （`Vector3(float x, float y, float z) { this.x = x; this.y = y; this.z = z; }`）。
//! 窄字段写进 W 寄存器时的宽度转换不算计算。与 `InlinedAccessorBodies` 同样只看可达块、略过 ABI 占位。
//!
//! NOTE(port): `SemanticReachability.StatementReachable` 在 Wave 0 落地后应改引
//! （本地镜像见下方 `statement_reachable`）；`SemanticAbi` 用 core 的已落地版本。

use std::sync::Arc;

use indexmap::IndexSet;
use khymics_core::ir::{
    ConstValue, SemanticAbi, SemanticExpression, SemanticExpressionKind, SemanticMethod,
    SemanticStatementKind,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

pub struct TrivialConstructorBodies;

impl TrivialConstructorBodies {
    /// 按形参位置给出写进的字段名；体里有别的语句、某个形参没写或写了两次时返回 null。
    pub fn fields(body: &SemanticMethod, arity: i32) -> Option<Arc<[Arc<str>]>> {
        if body.is_static || arity <= 0 {
            return None;
        }

        let mut fields: Vec<Option<Arc<str>>> = vec![None; arity as usize];
        // 构造体里把别的字段写成零 / 默认值（`UniTask<T>(source, token)` 的 `this.result = default(T)`）：调用方清零之后按字段写也是从全零开始，
        // 这一写对结果没有影响；只要它不是哪个形参写的那个字段。
        let mut zeroed: IndexSet<Arc<str>> = IndexSet::new();
        let reachable = SemanticReachability::statement_reachable(body);
        for block in &body.blocks {
            if !reachable.contains(&block.id) {
                continue;
            }
            for statement in block.statements.iter() {
                if matches!(statement.kind, SemanticStatementKind::Branch { .. })
                    || SemanticAbi::is_placeholder_statement(statement)
                {
                    continue;
                }
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if is_this_field(&target.kind) =>
                    {
                        let field_name = this_field_name(&target.kind);
                        match Self::peel(value) {
                            peeled
                                if matches!(
                                    &peeled.kind,
                                    SemanticExpressionKind::Parameter { index, .. }
                                        if *index >= 0 && *index < arity
                                ) =>
                            {
                                let SemanticExpressionKind::Parameter { index, .. } = &peeled.kind
                                else {
                                    unreachable!()
                                };
                                let index = *index as usize;
                                if fields[index].is_some()
                                    || fields.iter().any(|name| name == &field_name)
                                {
                                    return None;
                                }
                                fields[index] = field_name;
                            }
                            _ if Self::is_zero_value(value) => {
                                if let Some(field_name) = field_name {
                                    zeroed.insert(field_name);
                                }
                            }
                            _ => return None,
                        }
                    }
                    SemanticStatementKind::Return { value: None } => continue,
                    _ => return None,
                }
            }
        }

        if fields.iter().all(|name| name.is_some())
            && !fields
                .iter()
                .any(|name| name.as_ref().is_some_and(|n| zeroed.contains(n)))
        {
            Some(Arc::from(
                fields
                    .into_iter()
                    .map(|name| name.unwrap())
                    .collect::<Vec<_>>(),
            ))
        } else {
            None
        }
    }

    fn is_zero_value(value: &SemanticExpression) -> bool {
        let peeled = Self::peel(value);
        matches!(
            &peeled.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "Default" && arguments.is_empty()
        ) || SemanticConstants::try_int64(&peeled).is_some_and(|bits| bits == 0)
            || matches!(
                &peeled.kind,
                SemanticExpressionKind::Constant { value, .. }
                    if matches!(value, ConstValue::Null | ConstValue::Bool(false) | ConstValue::F32(0.0) | ConstValue::F64(0.0))
            )
    }

    fn peel(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &current.kind
            && matches!(
                operator.as_ref(),
                "truncate" | "zero_extend" | "sign_extend" | "cast"
            )
        {
            current = (**operand).clone();
        }
        current
    }
}

fn is_this_field(kind: &SemanticExpressionKind) -> bool {
    matches!(
        kind,
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
    )
}

fn this_field_name(kind: &SemanticExpressionKind) -> Option<Arc<str>> {
    match kind {
        SemanticExpressionKind::Field { key, .. } => Some(key.name.clone()),
        _ => None,
    }
}
