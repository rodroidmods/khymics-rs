//! Port of `Khymics.Decompiler/Structuring/StructuredCxxPersonality.cs` (478 lines):
//! Itanium / libstdc++ 的 catch personality 识别。
//!
//! NOTE(port): C# `SemanticExpression.RuntimeIntrinsic.Operation`
//! 在 Rust 核心 IR 上尚无字段（见 semantic_ir.rs 的 TODO），`IsBoundUnwind`
//! 的绑定面降级为 `RuntimeOperation::try_parse_intrinsic(name)` 判
//! `UnwindResume` / `Terminate`；`IsUnknownCall` 的 `Operation: null` 条件
//! 相应恒真（只剩名字与参数数判据）。
//! NOTE(port): C# `SemanticExpression.Lambda.StructuredBody` 对应核心 IR 的
//! `structured_body` 字段；本文件 `ContainsBeginCatch` / `IsUnwindStatement`
//! 按 C# 口径走 `SemanticExpressionWalk` 的 Evaluated 面（核心
//! `evaluated_statement` 同样跳过 lambda 体，不进入 `structured_body`）。
//!
//! `region_structurer.rs` 既有签名桩
//! `structured_cxx_personality_contains_begin_catch` /
//! `structured_cxx_personality_is_personality_residue`（`fn(&SemanticStatement) -> bool`）
//! 在本文件末尾以同名 `pub fn` 提供真身，lead 改接线时删桩直调即可。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    MemoryRegion, SemanticAbi, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, SyntheticNoreturn, TypeConstraint,
};
use khymics_core::model::TypeKey;

use crate::semantics::runtime_operations::RuntimeOperation;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_compiler_check::StructuredCompilerCheck;
use super::structured_continuation::StructuredContinuation;

/// `__cxa_begin_catch` 的返回值是 `Il2CppExceptionWrapper*`。
/// 2020–6000 的 wrapper 只有一个指针字段 `ex`，就在偏移 0。
/// C# `CaughtWrapperName`。
pub const CAUGHT_WRAPPER_NAME: &str = "caught.wrapper";

/// wrapper 剥开之后的托管异常对象。C# `CaughtExceptionName`。
pub const CAUGHT_EXCEPTION_NAME: &str = "caught.exception";

/// C# `StructuredCxxPersonality`（internal static）。
pub struct StructuredCxxPersonality;

impl StructuredCxxPersonality {
    /// C# `SystemException`。
    pub fn system_exception() -> TypeKey {
        TypeKey::new("mscorlib.dll", "System", "Exception")
    }

    /// C# `ExceptionReference(evidence)`。
    pub fn exception_reference(evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::ManagedReference {
            ty: Some(Self::system_exception()),
            evidence: evidence.clone(),
        }
    }

    /// C# `CaughtWrapper(evidence)`。
    pub fn caught_wrapper(evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(CAUGHT_WRAPPER_NAME),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: TypeConstraint::NativePointer {
                pointee: None,
                address_space: MemoryRegion::UnknownHeap,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    /// C# `CaughtException(evidence)`。
    pub fn caught_exception(evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(CAUGHT_EXCEPTION_NAME),
                arguments: Arc::from(Vec::<SemanticExpression>::new()),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty: Self::exception_reference(evidence),
            evidence: evidence.clone(),
        }
    }

    /// C# `IsCaughtWrapper(expression)`。
    pub fn is_caught_wrapper(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == CAUGHT_WRAPPER_NAME
        )
    }

    /// C# `IsCaughtException(expression)`。
    pub fn is_caught_exception(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref() == CAUGHT_EXCEPTION_NAME
        )
    }

    /// C# `IsBeginCatch(expression)`。
    pub fn is_begin_catch(expression: &SemanticExpression) -> bool {
        Self::is_cxa(expression, "begin_catch")
    }

    /// C# `IsEndCatch(expression)`。
    pub fn is_end_catch(expression: &SemanticExpression) -> bool {
        Self::is_cxa(expression, "end_catch")
    }

    /// C# `IsCxaThrow(expression)`。
    pub fn is_cxa_throw(expression: &SemanticExpression) -> bool {
        Self::is_cxa(expression, "throw")
            || Self::is_cxa(expression, "rethrow")
            || Self::is_cxa(expression, "allocate_exception")
    }

    /// C# `IsCxa(expression, leaf)`。
    pub fn is_cxa(expression: &SemanticExpression, leaf: &str) -> bool {
        let Some(name) = Self::name_of(expression) else {
            return false;
        };

        let suffix = format!("__cxa_{leaf}");
        name.as_ref() == suffix.as_str()
            || name.as_ref() == format!("call.{suffix}").as_str()
            || name.ends_with(&format!(".{suffix}"))
    }

    /// C# `IsResume(expression)`。
    pub fn is_resume(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Unknown { .. })
            || Self::is_unknown_call(expression)
    }

    /// 全程序 helper 识别或 ELF PLT 导入认出来的展开收尾：`_Unwind_Resume`、`__clang_call_terminate`、`_ZSt9terminatev`。
    /// 名字可能是 `call.unknown`（静态链接 helper，操作挂在 `SemanticExpression.RuntimeIntrinsic.Operation` 上），
    /// 也可能是 PLT 导入名 `call._Unwind_Resume` / `_Unwind_Resume`。
    /// C# `IsBoundUnwind(expression)`。
    pub fn is_bound_unwind(expression: &SemanticExpression) -> bool {
        // NOTE(port): `Operation` 面缺席，绑定面以 intrinsic 名字解析降级（见文件头 NOTE）。
        (matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if matches!(
            RuntimeOperation::try_parse_intrinsic(name),
            Some(RuntimeOperation::UnwindResume) | Some(RuntimeOperation::Terminate)
        ))) || Self::is_named_unwind(expression)
    }

    fn is_named_unwind(expression: &SemanticExpression) -> bool {
        let Some(name) = Self::name_of(expression) else {
            return false;
        };

        matches!(
            name.as_ref(),
            "_Unwind_Resume"
                | "call._Unwind_Resume"
                | "__clang_call_terminate"
                | "call.__clang_call_terminate"
                | "_ZSt9terminatev"
                | "call._ZSt9terminatev"
        ) || name.ends_with("._Unwind_Resume")
            || name.ends_with(".__clang_call_terminate")
            || name.ends_with("._ZSt9terminatev")
    }

    /// 落地点里真正的 personality 值：end_catch / resume / 占位 / 合成默认。
    /// 用户局部和参数不是——`depth = depth` 是 switch 第三路 default
    /// 对归纳变量的抄写，2020–6000 的二分 `switch (c)` 都会留下这一路。
    /// C# `IsPersonalityValue(expression)`。
    pub fn is_personality_value(expression: &SemanticExpression) -> bool {
        Self::is_end_catch(expression)
            || Self::is_cxa_throw(expression)
            || Self::is_resume(expression)
            || SemanticAbi::is_placeholder(expression)
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized" | "load.unknown"))
    }

    /// 臂里有真正的展开：`__cxa_*`、resume（`call.unknown`）、
    /// 合成 noreturn。只有局部抄写 / Default 的不算——那是用户 default 臂。
    ///
    /// `bound` 只认认得准的展开：`__cxa_*`、认出来的 `_Unwind_Resume` / terminate、合成 noreturn。目标没认出来的调用不算——
    /// 在落地点之外，一次没解析的调用就是一次没解析的调用，不能凭它把所在的臂当成再抛臂拆掉。
    /// C# `ContainsUnwind(block, bound = false)`。
    ///
    /// NOTE(port): C# 形参是 `Block`；Rust 侧各子句的 Body/Then 恒为
    /// Block 变体，这里直接对任意语句递归（非 Block 入参按其本身处理）。
    pub fn contains_unwind(statement: &StructuredStatement, bound: bool) -> bool {
        match statement {
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::contains_unwind(item, bound)),
            StructuredStatement::Try { body, handler, .. } => {
                Self::contains_unwind(body, bound) || Self::contains_unwind(handler, bound)
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::contains_unwind(then, bound)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::contains_unwind(otherwise, bound))
            }
            StructuredStatement::Semantic {
                statement: semantic,
                ..
            } => Self::is_unwind_statement(semantic, bound),
            _ => false,
        }
    }

    fn is_unwind_statement(statement: &SemanticStatement, bound: bool) -> bool {
        if SyntheticNoreturn::is_terminator(statement) {
            return true;
        }

        for expression in SemanticExpressionWalk::evaluated_statement(statement) {
            if Self::is_cxa_throw(&expression)
                || Self::is_end_catch(&expression)
                || (if bound {
                    Self::is_bound_unwind(&expression)
                } else {
                    Self::is_unknown_call(&expression)
                })
            {
                return true;
            }
        }

        false
    }

    /// 目标没认出来的调用，可能是 Itanium ABI 的 `_Unwind_Resume(void* exception_object)` / `std::terminate()`：
    /// 仅认可已显式绑定为 `UnwindResume` / `Terminate` 的调用，或未绑定但参数数 ≤ 1（符合 `_Unwind_Resume(ex)` / `terminate()` 签名的无返回值调用），
    /// 防止把带多参数的普通用户未解析调用误判为展开收尾而删掉整个分支。
    fn is_unknown_call(expression: &SemanticExpression) -> bool {
        Self::is_bound_unwind(expression)
            || (matches!(&expression.kind, SemanticExpressionKind::Call { display_name, arguments, .. }
                if arguments.len() <= 1)
                && matches!(&expression.kind, SemanticExpressionKind::Call { display_name, .. }
                    if display_name.starts_with("call.unknown")))
            || (matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if arguments.len() <= 1)
                && matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("call.unknown")))
    }

    /// 这一句自己做了 `__cxa_begin_catch`。只看它自己执行到的表达式：实参里的 lambda 带着自己那份落地点脚手架
    /// （体里有 using / try），那是另一个函数的，不能把宿主这一句认成 personality 残渣（整条 else 臂会被当成再抛臂拆掉）。
    /// C# `ContainsBeginCatch(statement)`。
    pub fn contains_begin_catch(statement: &SemanticStatement) -> bool {
        for expression in SemanticExpressionWalk::evaluated_statement(statement) {
            if Self::is_begin_catch(&expression) {
                return true;
            }
        }

        false
    }

    /// C# `IsPersonalityResidue(statement)`。
    pub fn is_personality_residue(statement: &SemanticStatement) -> bool {
        if Self::contains_begin_catch(statement) {
            return false;
        }

        if SyntheticNoreturn::is_terminator(statement) {
            return true;
        }

        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => {
                Self::is_personality_value(value.as_ref())
                    || Self::is_personality_copy(value.as_ref())
            }
            SemanticStatementKind::Expression { value } => {
                Self::is_personality_value(value.as_ref())
            }
            // 运行时抛出 helper 自己造的异常（隐式检查失败：`throw new NullReferenceException()`，没有实参）：仍是展开残渣，不是用户 throw。
            // 带着消息的（il2cpp 生成的 NotSupported 之类）和交给 `il2cpp_codegen_raise_exception(ex)` 的（源码里的 throw、
            // finally 的 RETHROW_IF_UNHANDLED，后者不标运行时抛出）是处理器真正的内容，不剥——剥了异常就被吞了。
            SemanticStatementKind::Throw {
                value,
                runtime_raised: true,
                ..
            } if matches!(&value.kind, SemanticExpressionKind::NewObject { arguments, .. } if arguments.is_empty()) => {
                true
            }
            SemanticStatementKind::Throw { value, .. } => {
                Self::is_personality_value(value.as_ref())
                    || SyntheticNoreturn::is_throw_value(value.as_ref())
            }
            _ => false,
        }
    }

    /// C# `IsRethrowArm(block)`。
    pub fn is_rethrow_arm(block: &StructuredStatement) -> bool {
        Self::is_personality_only(block, true)
    }

    /// 块里除标签 / 不可见句 / 落到已吸收落地点的 goto 外，全是
    /// end_catch、resume、合成 noreturn，或再包一层 catch-goto 的
    /// personality try。空块不算——那可能是源码里的空臂。
    /// C# `IsPersonalityOnly(block, requireResidue = true)`。
    pub fn is_personality_only(statement: &StructuredStatement, require_residue: bool) -> bool {
        let StructuredStatement::Block { statements, .. } = statement else {
            return false;
        };

        let mut saw_residue = false;
        for item in statements.iter() {
            if StructuredContinuation::is_invisible(item)
                || matches!(item, StructuredStatement::Label { .. })
                || matches!(item, StructuredStatement::Goto { .. })
            {
                continue;
            }

            if matches!(item, StructuredStatement::Block { .. }) {
                if !Self::is_personality_only(item, false)
                    && !StructuredCompilerCheck::is_empty(Some(item))
                {
                    return false;
                }

                if Self::is_personality_only(item, true) {
                    saw_residue = true;
                }

                continue;
            }

            if matches!(item, StructuredStatement::Try { .. }) && Self::is_personality_try(item) {
                saw_residue = true;
                continue;
            }

            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = item
                && (Self::is_personality_residue(semantic) || Self::contains_begin_catch(semantic))
            {
                saw_residue = true;
                continue;
            }

            return false;
        }

        !require_residue || saw_residue
    }

    /// C# `IsPersonalityTry(guarded)`。
    pub fn is_personality_try(guarded: &StructuredStatement) -> bool {
        let StructuredStatement::Try { body, handler, .. } = guarded else {
            return false;
        };

        Self::is_end_catch_only(body.as_ref())
            || ((Self::is_catch_goto(handler.as_ref()).is_some()
                || StructuredCompilerCheck::is_empty(Some(handler.as_ref()))
                || Self::is_personality_only(handler.as_ref(), false))
                && (Self::is_personality_only(body.as_ref(), true)
                    || StructuredCompilerCheck::is_empty(Some(body.as_ref()))))
    }

    /// 体里只剩 `__cxa_end_catch`：这层 try 是 clang 给 end_catch
    /// 自己套的落地点。handler 经常是抄出来的 `Dispose` / 空 / goto，
    /// 不是源码嵌套 catch。只认 end_catch，不把 `load.unknown` 当脚手架。
    /// C# `IsEndCatchOnly(block)`。
    pub fn is_end_catch_only(statement: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = statement else {
            return false;
        };

        let mut saw_end = false;
        for item in statements.iter() {
            if StructuredContinuation::is_invisible(item)
                || matches!(item, StructuredStatement::Label { .. })
                || matches!(item, StructuredStatement::Goto { .. })
            {
                continue;
            }

            if matches!(item, StructuredStatement::Block { .. }) {
                if !Self::is_end_catch_only(item) && !StructuredCompilerCheck::is_empty(Some(item))
                {
                    return false;
                }

                saw_end |= Self::is_end_catch_only(item);
                continue;
            }

            if let StructuredStatement::Semantic {
                statement: semantic,
                ..
            } = item
                && let SemanticStatementKind::Expression { value } = &semantic.kind
                && Self::is_end_catch(value.as_ref())
            {
                saw_end = true;
                continue;
            }

            return false;
        }

        saw_end
    }

    /// C# `IsCatchGoto(block, out label)`：`Some(label)` 对应 `true` 并给出标签；
    /// `None` 对应 `false`（无 goto 或不止一个目标标签）。
    pub fn is_catch_goto(statement: &StructuredStatement) -> Option<Arc<str>> {
        let StructuredStatement::Block { statements, .. } = statement else {
            return None;
        };

        let mut found: Option<Arc<str>> = None;
        for item in statements.iter() {
            if StructuredContinuation::is_invisible(item)
                || matches!(item, StructuredStatement::Label { .. })
            {
                continue;
            }

            if let StructuredStatement::Goto { target_label, .. } = item {
                if found.is_some_and(|found_label| &found_label != target_label) {
                    return None;
                }

                found = Some(target_label.clone());
                continue;
            }

            return None;
        }

        found
    }

    /// C# `NameOf(expression)`。
    pub fn name_of(expression: &SemanticExpression) -> Option<Arc<str>> {
        match &expression.kind {
            SemanticExpressionKind::Call { display_name, .. } => Some(display_name.clone()),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => Some(name.clone()),
            _ => None,
        }
    }

    fn is_personality_copy(value: &SemanticExpression) -> bool {
        matches!(value.kind, SemanticExpressionKind::Unknown { .. })
            || SemanticAbi::is_placeholder(value)
            || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    /// `x = __cxa_begin_catch(...)` 收成 wrapper；
    /// `x = load(begin_catch, 0)` 直接收成托管异常。
    /// 单独成句的 begin_catch 没有绑定，丢掉。
    /// C# `TryRewriteCatchBinding(statement, out rewritten)`：
    /// 外层 `None` 对应 C# 返回 `false`；`Some(None)` 对应返回 `true` 且
    /// `rewritten` 为 null（丢句）；`Some(Some(s))` 对应返回 `true` 且给出改写句。
    pub fn try_rewrite_catch_binding(
        statement: &SemanticStatement,
    ) -> Option<Option<SemanticStatement>> {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. }
                if Self::contains_begin_catch(statement) =>
            {
                let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                    unreachable!("checked above")
                };
                Some(Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(Self::rewrite_catch_value(
                            value.as_ref(),
                            &statement.evidence,
                        )),
                    },
                    evidence: statement.evidence.clone(),
                }))
            }
            SemanticStatementKind::Expression { value } if Self::is_begin_catch(value.as_ref()) => {
                Some(None)
            }
            _ => None,
        }
    }

    /// C# `RewriteCatchValue(expression, evidence)`。
    pub fn rewrite_catch_value(
        expression: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(operator.as_ref(), "as" | "cast")
        {
            let inner = Self::rewrite_catch_value(operand.as_ref(), evidence);
            if Self::is_caught_exception(&inner) || Self::is_caught_wrapper(&inner) {
                let mut caught = Self::caught_exception(evidence);
                caught.ty = expression.ty.clone();
                return caught;
            }

            return expression.clone();
        }

        if let Some(source) = Self::try_offset_zero_load(expression)
            && Self::is_begin_catch(source)
        {
            return Self::caught_exception(evidence);
        }

        if Self::is_begin_catch(expression) {
            Self::caught_wrapper(evidence)
        } else {
            expression.clone()
        }
    }

    /// wrapper 只有 `ex` 一个指针字段，就在偏移 0。ARM64 上常编成
    /// 单参数 `load.unknown(wrapper)`（隐式 0），和显式
    /// `load(wrapper, 0)` 是同一件事。不是任意对象的 `klass`
    /// （也在 0）。只在源是 wrapper / begin_catch 时剥。
    /// C# `TryOffsetZeroLoad(expression, out source)`：`Some(source)` 对应
    /// 返回 `true` 并给出源表达式。
    pub fn try_offset_zero_load<'a>(
        expression: &'a SemanticExpression,
    ) -> Option<&'a SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }

        if arguments.len() >= 2
            && (!SemanticConstants::try_int64(&arguments[1]).is_some_and(|offset| offset == 0))
        {
            return None;
        }

        Some(&arguments[0])
    }

    /// C# `IsWrapperBinding(expression)`。
    pub fn is_wrapper_binding(expression: &SemanticExpression) -> bool {
        Self::is_caught_wrapper(expression) || Self::is_begin_catch(expression)
    }
}

/// `StructuredCxxPersonality.ContainsBeginCatch` 的真身面（与
/// `region_structurer.rs` 既有签名桩同名同签名，lead 改接线时删桩直调）。
pub fn structured_cxx_personality_contains_begin_catch(statement: &SemanticStatement) -> bool {
    StructuredCxxPersonality::contains_begin_catch(statement)
}

/// `StructuredCxxPersonality.IsPersonalityResidue` 的真身面（同上）。
pub fn structured_cxx_personality_is_personality_residue(statement: &SemanticStatement) -> bool {
    StructuredCxxPersonality::is_personality_residue(statement)
}
