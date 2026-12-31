//! Port of `Khymics.Decompiler/Structuring/StructuredContinuation.cs` (133 lines):
//! 看「下一句」时跳过发射层本来就不会写出来的语句。归约器留下的合成 noreturn
//! 终结符夹在 switch 和汇合标签之间，不跳过的话相邻判断会失效，跟 Unity /
//! metadata 版本无关。
//!
//! NOTE(port): C# `EndsWithTransfer(StructuredStatement.Block)` 的形参类型在
//! Rust 侧是封闭枚举 `StructuredStatement`（各子句的 Body/Then 恒为 Block 变体）；
//! 非 Block 入参按 `AlwaysTransfers` 本身处理，等价面签名为
//! `ends_with_transfer(block: &StructuredStatement) -> bool`。

use khymics_core::ir::{
    ConstValue, SemanticAbi, SemanticExpression, SemanticExpressionKind, SemanticStatementKind,
    SyntheticNoreturn,
};

use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;

/// C# `StructuredContinuation`（internal static）。
pub struct StructuredContinuation;

impl StructuredContinuation {
    pub fn is_invisible(statement: &StructuredStatement) -> bool {
        let StructuredStatement::Semantic { statement, .. } = statement else {
            return false;
        };
        SyntheticNoreturn::is_terminator(statement)
            || SemanticAbi::is_placeholder_statement(statement)
    }

    /// C# `AlwaysTransfers`：这条语句走完之后一定已经转移走了，不会落到同一块里的下一句。
    pub fn always_transfers(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Goto { .. }
            | StructuredStatement::GotoCase { .. }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. } => true,
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                ) =>
            {
                true
            }
            StructuredStatement::Block { .. } => Self::ends_with_transfer(statement),
            StructuredStatement::Try { .. } => Self::try_always_transfers(statement),
            StructuredStatement::If {
                then,
                otherwise: Some(otherwise),
                ..
            } => Self::ends_with_transfer(then) && Self::ends_with_transfer(otherwise),
            _ => false,
        }
    }

    fn try_always_transfers(guarded: &StructuredStatement) -> bool {
        if let Some(fin) = guarded.try_effective_finally()
            && Self::ends_with_transfer(&fin)
        {
            return true;
        }

        let StructuredStatement::Try { body, .. } = guarded else {
            return false;
        };
        if !Self::ends_with_transfer(body) {
            return false;
        }

        guarded
            .try_all_catches()
            .iter()
            .all(|clause| Self::ends_with_transfer(&clause.body))
    }

    pub fn ends_with_transfer(block: &StructuredStatement) -> bool {
        let StructuredStatement::Block { statements, .. } = block else {
            return Self::always_transfers(block);
        };
        for index in (0..statements.len()).rev() {
            if Self::is_invisible(&statements[index]) {
                continue;
            }

            return Self::always_transfers(&statements[index]);
        }

        false
    }

    pub fn next_visible(statements: &[StructuredStatement], index: i32) -> i32 {
        let mut next = index + 1;
        while next >= 0
            && (next as usize) < statements.len()
            && Self::is_invisible(&statements[next as usize])
        {
            next += 1;
        }

        next
    }

    pub fn previous_visible(statements: &[StructuredStatement], index: i32) -> i32 {
        let mut previous = index - 1;
        while previous >= 0 && Self::is_invisible(&statements[previous as usize]) {
            previous -= 1;
        }

        previous
    }

    /// C# `CanCompleteNormally`：语句能不能正常落到同一块里的下一句（C# 规范的
    /// 「终点可达」；保守，拿不准就说能——只用来证明「不能」）。
    /// return / throw / goto / break / continue 不能；块看最后一句可见的语句；
    /// if 两臂都不能才不能；switch 有 default、每一臂都落不出、也没有跳出它的
    /// break 才不能；条件恒真的 while / do / for 体里没有跳出它的 break 才不能
    /// （只经 return / goto 离开的死循环：bdg BattleUtil.ParseExtra 循环后的标签体
    /// 曾被当成「上一句会落进来」留在原处，成了死代码）；try / catch 两边都不能
    /// 才不能，try / finally 有一边不能就不能；using 看体。
    pub fn can_complete_normally(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Goto { .. }
            | StructuredStatement::GotoCase { .. }
            | StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. } => false,
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
                ) =>
            {
                false
            }
            StructuredStatement::Block { statements, .. } => {
                let last = Self::previous_visible(statements, statements.len() as i32);
                last < 0 || Self::can_complete_normally(&statements[last as usize])
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                otherwise.is_none()
                    || Self::can_complete_normally(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::can_complete_normally(otherwise))
            }
            StructuredStatement::Switch { cases, default, .. } => {
                let default_empty = matches!(
                    &**default,
                    StructuredStatement::Block { statements, .. } if statements.is_empty()
                );
                (default_empty
                    && !cases.iter().any(|item| {
                        matches!(
                            item,
                            StructuredStatement::SwitchCase {
                                includes_default: true,
                                ..
                            }
                        )
                    }))
                    || cases.iter().any(|item| {
                        let StructuredStatement::SwitchCase { body, .. } = item else {
                            return false;
                        };
                        Self::can_complete_normally(body) || Self::breaks_out(body)
                    })
                    || (!default_empty
                        && (Self::can_complete_normally(default) || Self::breaks_out(default)))
            }
            StructuredStatement::While {
                condition, body, ..
            } => !Self::is_true(condition) || Self::breaks_out(body),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => !Self::is_true(condition) || Self::breaks_out(body),
            StructuredStatement::For {
                condition, body, ..
            } => !Self::is_true(condition) || Self::breaks_out(body),
            StructuredStatement::Try { .. } => {
                let finally_completes = match statement.try_effective_finally() {
                    Some(fin) => Self::can_complete_normally(&fin),
                    None => true,
                };
                let StructuredStatement::Try { body, .. } = statement else {
                    return true;
                };
                finally_completes
                    && (Self::can_complete_normally(body)
                        || statement
                            .try_all_catches()
                            .iter()
                            .any(|clause| Self::can_complete_normally(&clause.body)))
            }
            StructuredStatement::Using { body, .. } => Self::can_complete_normally(body),
            _ => true,
        }
    }

    fn is_true(condition: &SemanticExpression) -> bool {
        matches!(
            &condition.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(true),
                ..
            }
        )
    }

    /// C# `BreaksOut`：有没有跳出外围这个 switch / 循环的 break（嵌套的循环 /
    /// switch 里的 break 归它们自己；using / try 体里的照算）。
    fn breaks_out(statement: &StructuredStatement) -> bool {
        match statement {
            StructuredStatement::Break { .. } => true,
            StructuredStatement::Block { statements, .. } => {
                statements.iter().any(|item| Self::breaks_out(item))
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::breaks_out(then)
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| Self::breaks_out(otherwise))
            }
            StructuredStatement::Try { .. } => StructuredBlocks::children(statement)
                .iter()
                .any(|child| Self::breaks_out(child)),
            StructuredStatement::Using { body, .. } => Self::breaks_out(body),
            _ => false,
        }
    }
}
