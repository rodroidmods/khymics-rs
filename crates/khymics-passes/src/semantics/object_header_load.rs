//! Port of `Khymics.Decompiler/Semantics/ObjectHeaderLoad.cs`.

use khymics_core::ir::{ConstValue, SemanticExpression, SemanticExpressionKind, TypeConstraint};

/// 读对象头：64 位 `Il2CppObject` 的 `klass` 在偏移 0。接收者是托管引用（类实例 / 数组），
/// 位移缺失或为 0；值类型字段可以从 0 起排，那种不算。没有 C# 对应物，虚 / 接口派发读 vtable 之前才用它。
pub struct ObjectHeaderLoad;

impl ObjectHeaderLoad {
    pub fn is(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown" && name.as_ref() != "load.compound" {
            return false;
        }
        if arguments.is_empty() {
            return false;
        }
        if !matches!(arguments[0].ty, TypeConstraint::ManagedReference { .. })
            || Self::is_interior_pointer(&arguments[0])
        {
            return false;
        }
        arguments.len() == 1 || (arguments.len() >= 2 && Self::is_zero(&arguments[1]))
    }

    /// `<c>ptr.add(k, obj)</c>`（k ≠ 0）：对象内部的地址，类型虽然还挂着托管引用，读它读的是偏移 k 处的字段，不是对象头。
    fn is_interior_pointer(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        (name.as_ref() == "ptr.add" || name.as_ref() == "ptr.sub")
            && arguments
                .iter()
                .any(|part| try_i64(part).is_some_and(|o| o != 0))
    }

    fn is_zero(expression: &SemanticExpression) -> bool {
        try_i64(expression).is_some_and(|v| v == 0)
    }
}

/// 本地 `SemanticConstants.TryInt64` 等价物（常量表达式 -> i64），只认整数常量载荷。
pub(crate) fn try_i64(expression: &SemanticExpression) -> Option<i64> {
    let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
        return None;
    };
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::U64(v) => Some(*v as i64),
        ConstValue::Bool(v) => Some(i64::from(*v)),
        ConstValue::Char(v) => Some(*v as i64),
        _ => None,
    }
}
