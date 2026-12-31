//! Port of `Khymics.Decompiler/Structuring/StructuredBooleanReturnPass.cs` (61 lines):
//! `if (c) { return true; } return false;` 就是 `return c;`，反过来是
//! `return !c;`，带 else 的同理：布尔值走分支（条件里有调用、`&&`）是编译器的
//! 做法，尾部复制又把汇合点上的 `return x` 抄进了两臂。放在布尔值定型之后。

use khymics_core::ir::{ConstValue, SemanticExpressionKind, SemanticStatementKind, TypeConstraint};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredBooleanReturnPass : IStructuredResugaringPass`。
pub struct StructuredBooleanReturnPass;

impl Default for StructuredBooleanReturnPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredBooleanReturnPass {
    pub fn new() -> Self {
        Self
    }

    fn block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let original: Vec<StructuredStatement> = statements.iter().cloned().collect();
        let mut items: Vec<StructuredStatement> = statements
            .iter()
            .map(|statement| {
                StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                    Self::block(child)
                })
            })
            .collect();
        let mut index = 0;
        while index < items.len() {
            // `if (c) { return true; }` 且 Then 恰一句。
            let StructuredStatement::If {
                condition,
                then,
                otherwise: branch_else,
                evidence,
            } = &items[index]
            else {
                index += 1;
                continue;
            };
            let StructuredStatement::Block {
                statements: then_statements,
                ..
            } = &**then
            else {
                index += 1;
                continue;
            };
            if then_statements.len() != 1 {
                index += 1;
                continue;
            }
            let taken = then_statements[0].clone();
            let condition = condition.clone();
            let evidence = evidence.clone();
            // `branch.Else is { Statements: [arm] } ? arm
            //  : branch.Else is null or { Statements.IsEmpty: true } && index+1 < Count ? statements[index+1] : null`
            let else_is_null_or_empty = match branch_else.as_deref() {
                None => true,
                Some(StructuredStatement::Block { statements, .. }) => statements.is_empty(),
                Some(_) => false,
            };
            let otherwise: Option<StructuredStatement> = match branch_else.as_deref() {
                Some(StructuredStatement::Block { statements, .. }) if statements.len() == 1 => {
                    Some(statements[0].clone())
                }
                _ if else_is_null_or_empty && index + 1 < items.len() => {
                    Some(items[index + 1].clone())
                }
                _ => None,
            };
            let (Some(when_true), Some(otherwise_stmt)) =
                (Self::constant(&taken), otherwise.clone())
            else {
                index += 1;
                continue;
            };
            let Some(when_false) = Self::constant(&otherwise_stmt) else {
                index += 1;
                continue;
            };
            if when_true == when_false {
                index += 1;
                continue;
            }

            let returned = if when_true {
                condition
            } else {
                StructuredStatementFactory::negate(&condition)
            };
            items[index] = StructuredStatement::Semantic {
                statement: khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(returned),
                    },
                    evidence: evidence.clone(),
                },
                evidence,
            };
            if else_is_null_or_empty {
                items.remove(index + 1);
            }
            index += 1;
        }

        // C# 以逐项 ReferenceEquals 判未变则原样返回块；Rust 值语义以结构相等判。
        if items.len() == original.len() && items.iter().zip(original.iter()).all(|(a, b)| a == b) {
            block.clone()
        } else {
            StructuredStatementFactory::block(items)
        }
    }

    fn constant(statement: &StructuredStatement) -> Option<bool> {
        let StructuredStatement::Semantic {
            statement:
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Return { value: Some(value) },
                    ..
                },
            ..
        } = statement
        else {
            return None;
        };
        if let SemanticExpressionKind::Constant {
            value: ConstValue::Bool(flag),
            ..
        } = &value.kind
        {
            return Some(*flag);
        }
        match SemanticConstants::try_int64(value) {
            Some(0) => Some(false),
            Some(1) => Some(true),
            _ => None,
        }
    }
}

impl IStructuredResugaringPass for StructuredBooleanReturnPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let returns_bool = matches!(
            &context.semantic.return_type,
            TypeConstraint::Integer { width: 1, .. }
        ) || matches!(
            &context.semantic.return_type,
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean"
        );
        if returns_bool {
            Box::new(Self::block(&body))
        } else {
            body
        }
    }
}
