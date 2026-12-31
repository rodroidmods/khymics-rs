//! Port of `Khymics.Decompiler/Structuring/StructuredCompilerCheck.cs` (429 lines):
//! 结构化阶段认出「编译器插入的检查」时共用的形状：空 else、物化赋值、
//! 宽度转换。不绑脚本、不绑类型名。
//!
//! NOTE(port): C# 的 `StructuredStatement.Block?` 形参在 Rust 侧是封闭枚举
//! `StructuredStatement`，块形参统一收 `Option<&StructuredStatement>` /
//! `&StructuredStatement`；非 Block 变体按空块处理之外一律不算（IsEmpty 对
//! 非 Block 返回 false，IsThrowFailPath / IsLeftoverInvokeFailPath 对无语句
//! 列返回 false）。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, SyntheticNoreturn,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_definitions::SemanticDefinitions;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_statement_factory::StructuredStatementFactory;

/// C# `StructuredCompilerCheck`（internal static）。
pub struct StructuredCompilerCheck;

impl StructuredCompilerCheck {
    /// C# `IsEmpty(block)`：`null` 算空；只剩标签 / 不可见句 / 空嵌套块算空。
    pub fn is_empty(block: Option<&StructuredStatement>) -> bool {
        let Some(block) = block else {
            return true;
        };
        let StructuredStatement::Block { statements, .. } = block else {
            return false;
        };
        for statement in statements.iter() {
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
            {
                continue;
            }

            if matches!(statement, StructuredStatement::Block { .. })
                && Self::is_empty(Some(statement))
            {
                continue;
            }

            return false;
        }

        true
    }

    /// codegen 在真正的下标 / 调用前常先把 0、Length、live-in 抄进寄存器。
    /// 这些句子没有用户可见的副作用，找「第一处访问」时跳过。
    /// 用户自己的调用、下标、字段写不跳。
    /// C# `IsMaterialization(statement)`。
    pub fn is_materialization(statement: &StructuredStatement) -> bool {
        if matches!(statement, StructuredStatement::Label { .. })
            || StructuredContinuation::is_invisible(statement)
        {
            return true;
        }

        let StructuredStatement::Semantic { statement, .. } = statement else {
            return false;
        };

        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Self::is_trivial_value(value)
            }
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                Self::is_trivial_call(value)
            }
            _ => false,
        }
    }

    /// C# `FirstUse(block)`：跳过物化句子后第一句可见语句（最多下钻 4 层嵌套块）。
    pub fn first_use<'a>(block: &'a StructuredStatement) -> Option<&'a StructuredStatement> {
        let mut current = block;
        for _depth in 0..4 {
            let mut found: Option<&StructuredStatement> = None;
            let StructuredStatement::Block { statements, .. } = current else {
                return None;
            };
            for statement in statements.iter() {
                if Self::is_materialization(statement) {
                    continue;
                }

                found = Some(statement);
                break;
            }

            if let Some(found_statement) = found
                && matches!(found_statement, StructuredStatement::Block { .. })
            {
                current = found_statement;
                continue;
            }

            return found;
        }

        None
    }

    /// C# `PeelConversion(expression)`：剥 Unary（任意运算符）与单实参的
    /// float_convert / int_convert / uint_convert / cast 内建（最多 6 层）。
    pub fn peel_conversion<'a>(mut expression: &'a SemanticExpression) -> &'a SemanticExpression {
        for _depth in 0..6 {
            match &expression.kind {
                SemanticExpressionKind::Unary { operand, .. } => {
                    expression = operand.as_ref();
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "float_convert" | "int_convert" | "uint_convert" | "cast"
                ) && arguments.len() == 1 =>
                {
                    expression = &arguments[0];
                }
                _ => return expression,
            }
        }

        expression
    }

    /// C# `UnwrapNot(expression)`。
    pub fn unwrap_not(expression: &SemanticExpression) -> SemanticExpression {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "!"
        {
            let negated = StructuredStatementFactory::negate(operand);
            return (*negated).clone();
        }

        expression.clone()
    }

    /// C# `Same(left, right)`。
    pub fn same(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        SemanticDefinitions::structurally_equal(&Arc::new(left.clone()), &Arc::new(right.clone()))
            || SemanticConstants::try_int64(left).is_some_and(|first| {
                SemanticConstants::try_int64(right).is_some_and(|second| first == second)
            })
    }

    /// 同一接收者：局部 / 字段对得上，或都是某类型的静态 Instance /
    /// `get_Instance`（codegen 两种写法会并存在条件和调用上）。
    /// C# `SameReceiver(left, right)`。
    pub fn same_receiver(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let left = Self::peel_conversion(left);
        let right = Self::peel_conversion(right);
        if Self::same(left, right) {
            return true;
        }

        if let (
            SemanticExpressionKind::Call {
                method: first_method,
                display_name: first_display,
                receiver: first_receiver,
                ..
            },
            SemanticExpressionKind::Call {
                method: second_method,
                display_name: second_display,
                receiver: second_receiver,
                ..
            },
        ) = (&left.kind, &right.kind)
            && first_display == second_display
            && first_method == second_method
        {
            if first_receiver.is_none() && second_receiver.is_none() {
                return true;
            }

            return match (first_receiver, second_receiver) {
                (Some(left_receiver), Some(right_receiver)) => {
                    Self::same_receiver(left_receiver.as_ref(), right_receiver.as_ref())
                }
                _ => false,
            };
        }

        Self::try_singleton_type(left).is_some_and(|left_type| {
            Self::try_singleton_type(right)
                .is_some_and(|right_type| TypeKey::same_definition(&left_type, &right_type))
        })
    }

    fn try_singleton_type(expression: &SemanticExpression) -> Option<TypeKey> {
        if let SemanticExpressionKind::Field {
            key,
            is_static: true,
            ..
        } = &expression.kind
            && matches!(key.name.as_ref(), "Instance" | "<Instance>k__BackingField")
        {
            return Some(key.declaring_type.clone());
        }

        if let SemanticExpressionKind::Call {
            receiver,
            display_name,
            method: Some(method),
            ..
        } = &expression.kind
            && receiver.is_none()
            && matches!(display_name.as_ref(), "get_Instance" | "get_instance")
        {
            return Some(method.declaring_type.clone());
        }

        None
    }

    /// C# `IsZero(expression)`。
    pub fn is_zero(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression).is_some_and(|value| value == 0)
    }

    /// C# `IsOne(expression)`。
    pub fn is_one(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression).is_some_and(|value| value == 1)
    }

    /// C# `Zero(template)`：`0L` 常量，类型与证据取模板。
    pub fn zero(template: &SemanticExpression) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I64(0),
                written_to_register: false,
            },
            ty: template.ty.clone(),
            evidence: template.evidence.clone(),
        }
    }

    /// C# `IsNullLike(expression)`。
    pub fn is_null_like(expression: &SemanticExpression) -> bool {
        Self::is_zero(expression)
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Null,
                    ..
                }
            )
    }

    /// 编译器插入的检查失败边：throw helper，或 throw 丢掉之后只剩
    /// `call.unknown` / `CallUnknown`。
    /// C# `IsCompilerFailPath(block)`。
    pub fn is_compiler_fail_path(block: Option<&StructuredStatement>) -> bool {
        Self::is_throw_fail_path(block) || Self::is_leftover_invoke_fail_path(block)
    }

    /// 失败边还留着 throw helper（外加 spill）。只有 spill、没有 throw 的
    /// else 可能是用户 `else { y = 1; }`，不能当成检查失败边。
    /// C# `IsThrowFailPath(block)`。
    pub fn is_throw_fail_path(block: Option<&StructuredStatement>) -> bool {
        let Some(block) = block else {
            return false;
        };
        let StructuredStatement::Block { statements, .. } = block else {
            return false;
        };

        let mut saw_throw = false;
        for statement in statements.iter() {
            if matches!(statement, StructuredStatement::Label { .. }) {
                continue;
            }

            // 合成 noreturn 对相邻判断是不可见的，但正是失败边的终结符。
            // 先跳过的话 else 只剩 spill，会被误判成用户分支。
            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
                && SyntheticNoreturn::is_terminator(semantic)
            {
                saw_throw = true;
                continue;
            }

            if StructuredContinuation::is_invisible(statement) {
                continue;
            }

            if matches!(statement, StructuredStatement::Block { .. }) {
                if !Self::is_throw_fail_path(Some(statement)) && !Self::is_empty(Some(statement)) {
                    return false;
                }

                saw_throw |= !Self::is_empty(Some(statement));
                continue;
            }

            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
                && let SemanticStatementKind::Throw { value, .. } = &semantic.kind
            {
                if !Self::is_check_throw(value.as_ref()) {
                    return false;
                }

                saw_throw = true;
                continue;
            }

            // 失败边上的赋值只是 caller-saved / TypeInfo spill，值里出现
            // get_Instance 也不是用户工作。有 throw 就够了。
            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
                && matches!(semantic.kind, SemanticStatementKind::Assign { .. })
            {
                continue;
            }

            return false;
        }

        saw_throw
    }

    /// codegen 的空引用检查（`NullCheck`）失败时抛的只会是运行时自己造的 `NullReferenceException`
    /// （`il2cpp_codegen_raise_null_reference_exception`），helper 没解出来时是未知值。
    /// 源码里的 `throw` 也走 Raise helper，但异常对象是代码自己 new 的（进了局部、带实参、或别的异常类型）：
    /// `if (value == null) throw new ArgumentNullException("value");` 后面紧跟 `value.Foo()` 时，
    /// 把它当检查删掉就成了抛 NullReferenceException（Newtonsoft `JToken.EnsureValue`）。
    fn is_check_throw(value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::NewObject { object_type, .. } => {
                object_type.namespace.as_ref() == "System"
                    && object_type.name.as_ref() == "NullReferenceException"
            }
            SemanticExpressionKind::Unknown { .. } => true,
            _ => false,
        }
    }

    /// throw helper 没折成 `throw` 时，失败边只剩未绑定调用：
    /// `CallUnknown(".ctor", …)`、`call.unknown`。
    /// 方法组已经收成局部之后，委托 `.ctor` 也会掉进这条边。
    /// 有用户调用或属性写的不算。
    /// C# `IsLeftoverInvokeFailPath(block)`。
    pub fn is_leftover_invoke_fail_path(block: Option<&StructuredStatement>) -> bool {
        let Some(block) = block else {
            return false;
        };
        let StructuredStatement::Block { statements, .. } = block else {
            return false;
        };

        let mut saw_invoke = false;
        for statement in statements.iter() {
            if matches!(statement, StructuredStatement::Label { .. })
                || StructuredContinuation::is_invisible(statement)
            {
                continue;
            }

            if matches!(statement, StructuredStatement::Block { .. }) {
                if !Self::is_leftover_invoke_fail_path(Some(statement))
                    && !Self::is_empty(Some(statement))
                {
                    return false;
                }

                saw_invoke |= !Self::is_empty(Some(statement));
                continue;
            }

            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
                && let SemanticStatementKind::Expression { value: invoked } = &semantic.kind
                && Self::is_unresolved_invoke(invoked.as_ref())
            {
                saw_invoke = true;
                continue;
            }

            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = statement
                && let SemanticStatementKind::Assign { value, .. } = &semantic.kind
            {
                if Self::is_unresolved_invoke(value.as_ref()) {
                    saw_invoke = true;
                    continue;
                }

                if !Self::has_call_or_element(semantic) {
                    continue;
                }
            }

            return false;
        }

        saw_invoke
    }

    /// C# `IsUnresolvedInvoke(expression)`。
    pub fn is_unresolved_invoke(expression: &SemanticExpression) -> bool {
        let peeled = Self::peel_conversion(expression);
        match &peeled.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                matches!(name.as_ref(), "call.unknown" | "call.indirect")
            }
            SemanticExpressionKind::Call {
                display_name,
                method,
                ..
            } => {
                matches!(
                    display_name.as_ref(),
                    "call.unknown" | "call.indirect" | "CallUnknown"
                ) || method.is_none()
                    || Self::is_constructor_name(&peeled.kind)
            }
            _ => false,
        }
    }

    /// 语句级 `.ctor` 不是 C#：源码是 `new T(…)` 或方法组。
    /// 发射层对构造器走 `CallUnknown`，Method 却常常已经绑上。
    fn is_constructor_name(kind: &SemanticExpressionKind) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = kind
        else {
            return false;
        };
        let name_owned: Arc<str> = match method {
            Some(method_key) => method_key.name.clone(),
            None => display_name.clone(),
        };
        let name: &str = &name_owned;
        matches!(name, ".ctor" | ".cctor")
            || name.ends_with("..ctor")
            || name.ends_with(".ctor")
            || name.ends_with("..cctor")
            || name.ends_with(".cctor")
    }

    /// C# `HasCallOrElement(statement)`。
    pub fn has_call_or_element(statement: &SemanticStatement) -> bool {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if matches!(
                expression.kind,
                SemanticExpressionKind::Call { .. } | SemanticExpressionKind::ArrayElement { .. }
            ) {
                return true;
            }
        }

        false
    }

    fn is_trivial_call(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            receiver: None,
            arguments,
            ..
        } = &expression.kind
        else {
            return false;
        };

        arguments.iter().all(Self::is_trivial_value)
    }

    fn is_trivial_value(expression: &SemanticExpression) -> bool {
        let current = Self::peel_conversion(expression);
        match &current.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::Field {
                key,
                is_static: false,
                ..
            } => key.name.as_ref() == "Length",
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() == 2 =>
            {
                SemanticConstants::try_int64(&arguments[1]).is_some_and(|displacement| {
                    displacement == i64::from(ManagedArrayType::LENGTH_OFFSET)
                })
            }
            _ => false,
        }
    }
}
