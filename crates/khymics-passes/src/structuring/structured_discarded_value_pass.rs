//! Port of `Khymics.Decompiler/Structuring/StructuredDiscardedValuePass.cs` (104 lines):
//! 丢掉没有副作用的表达式语句。
//!
//! il2cpp 常把一次转换单独落成语句：源码里的
//! <c>if ((int)arr[i] != 0)</c> 旁边多出 <c>op_Implicit(arr[i])</c>。
//! 发射层只能写成 <c>_ = (int)arr[i];</c>，用户不会这么写。
//!
//! 只删纯读 / 纯转换。调用、分配、await 都留着——那可能是用户要的副作用。
//! 不绑类型名、脚本或 Unity 版本。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticAbi, SemanticExpression, SemanticExpressionKind, SemanticStatementKind,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;

use super::structured_ast::StructuredStatement;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDiscardedValuePass : IStructuredResugaringPass`。
pub struct StructuredDiscardedValuePass;

impl IStructuredResugaringPass for StructuredDiscardedValuePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(Self::rewrite_block(&body))
    }
}

impl StructuredDiscardedValuePass {
    /// C# `RewriteBlock`。
    fn rewrite_block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(Self::rewrite_nested)
                .filter(|statement| !Self::is_discarded(statement)),
        )
    }

    /// C# `RewriteNested`。
    fn rewrite_nested(statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => Self::rewrite_block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(Self::rewrite_block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(Self::rewrite_block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(Self::rewrite_block(body)),
                condition: condition.clone(),
                evidence: evidence.clone(),
            },
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => StructuredStatement::For {
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(Self::rewrite_block(body)),
                evidence: evidence.clone(),
                extra_initializers: extra_initializers.clone(),
                extra_iterators: extra_iterators.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|case| match case {
                            StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(Self::rewrite_block(default)),
                evidence: evidence.clone(),
            },
            StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches,
                finally,
                is_fault,
            } => StructuredStatement::Try {
                body: Box::new(Self::rewrite_block(body)),
                handler: Box::new(Self::rewrite_block(handler)),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: catches.clone(),
                finally: finally.clone(),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// C# `IsDiscarded`。
    fn is_discarded(statement: &StructuredStatement) -> bool {
        let StructuredStatement::Semantic { statement, .. } = statement else {
            return false;
        };
        matches!(&statement.kind, SemanticStatementKind::Expression { value }
            if Self::is_side_effect_free(value))
    }

    /// C# `IsSideEffectFree`。
    fn is_side_effect_free(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            // 未绑定 live-in / caller-saved 残留是 ABI 的账，可以丢；别的 Unknown
            // 是没认出来的东西，可能带副作用，留着让读者看见。
            SemanticExpressionKind::Unknown { .. } => SemanticAbi::is_placeholder(expression),
            SemanticExpressionKind::Unary { operand, .. } => Self::is_side_effect_free(operand),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_side_effect_free(left) && Self::is_side_effect_free(right)
            }
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_side_effect_free(receiver),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                Self::is_side_effect_free(array)
                    && Self::is_side_effect_free(index)
                    && second
                        .as_ref()
                        .is_none_or(|second| Self::is_side_effect_free(second))
            }
            SemanticExpressionKind::Call {
                display_name,
                receiver: None,
                arguments,
                ..
            } if matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit")
                && arguments.len() == 1 =>
            {
                Self::is_side_effect_free(&arguments[0])
            }
            // 内联访问器折回的读：机器码里是一次字段读，与 Field 同账。
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } if InlinedAccessorPurity::is_pure_load(expression) => {
                Self::is_side_effect_free(receiver)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_conversion_or_type(name)
                && arguments.iter().all(Self::is_side_effect_free) =>
            {
                true
            }
            _ => false,
        }
    }

    /// C# `IsConversionOrType`。
    fn is_conversion_or_type(name: &str) -> bool {
        matches!(
            name,
            "op_Implicit"
                | "op_Explicit"
                | "abi.return_cast"
                | "Default"
                | "Uninitialized"
                | "truncate"
                | "zero_extend"
                | "sign_extend"
                | "int_convert"
                | "uint_convert"
                | "float_convert"
                | "cast"
        ) || name.starts_with("metadata.type:")
            || name.starts_with("typeof:")
    }
}
