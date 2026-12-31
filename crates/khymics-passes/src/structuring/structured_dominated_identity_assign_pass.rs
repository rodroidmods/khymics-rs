//! Port of `Khymics.Decompiler/Structuring/StructuredDominatedIdentityAssignPass.cs` (225 lines):
//! 删掉支配条件已经证明成立的恒等赋值。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatementKind,
};

use crate::semantics::integer_width_masks::IntegerWidthMasks;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDominatedIdentityAssignPass : IStructuredResugaringPass`。
pub struct StructuredDominatedIdentityAssignPass;

impl Default for StructuredDominatedIdentityAssignPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredDominatedIdentityAssignPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredDominatedIdentityAssignPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(rewrite_block(&body, &HashMap::new()))
    }
}

fn rewrite_block(block: &StructuredStatement, proven: &HashMap<i32, i64>) -> StructuredStatement {
    let flattened = StructuredBlocks::flatten(block);
    let StructuredStatement::Block { statements, .. } = &flattened else {
        return block.clone();
    };
    let mut output: Vec<StructuredStatement> = Vec::new();
    let mut current: HashMap<i32, i64> = proven.clone();
    for statement in statements.iter() {
        if is_proven_identity(statement, &current)
            || is_self_assign(statement)
            || output
                .last()
                .is_some_and(|previous| rewrites_whole_assignment(previous, statement))
        {
            continue;
        }
        output.push(rewrite_nested(statement, &current));
        current = invalidate(statement, current);
    }
    StructuredStatementFactory::block(output)
}

fn rewrite_nested(
    statement: &StructuredStatement,
    proven: &HashMap<i32, i64>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => rewrite_block(statement, proven),
        StructuredStatement::If { .. } => rewrite_if(statement, proven),
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(rewrite_block(body, proven)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(rewrite_block(body, proven)),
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
            body: Box::new(rewrite_block(body, proven)),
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
                            evidence: case_evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(rewrite_block(body, proven)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(rewrite_block(default, proven)),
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
            body: Box::new(rewrite_block(body, proven)),
            handler: Box::new(rewrite_block(handler, proven)),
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

fn rewrite_if(
    conditional: &StructuredStatement,
    proven: &HashMap<i32, i64>,
) -> StructuredStatement {
    let StructuredStatement::If {
        condition,
        then,
        otherwise,
        evidence,
    } = conditional
    else {
        return conditional.clone();
    };
    let mut then_proven = proven.clone();
    let mut else_proven = proven.clone();
    if let Some((local, value, negated)) = try_equality(condition) {
        if negated {
            else_proven.insert(local, value);
        } else {
            then_proven.insert(local, value);
        }
    }
    StructuredStatement::If {
        condition: condition.clone(),
        then: Box::new(rewrite_block(then, &then_proven)),
        otherwise: otherwise
            .as_ref()
            .map(|otherwise| Box::new(rewrite_block(otherwise, &else_proven))),
        evidence: evidence.clone(),
    }
}

fn try_equality(condition: &SemanticExpression) -> Option<(i32, i64, bool)> {
    let mut negated = false;
    let mut current: &SemanticExpression = condition;
    while matches!(&current.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
    {
        negated = !negated;
        if let SemanticExpressionKind::Unary { operand, .. } = &current.kind {
            current = operand;
        } else {
            break;
        }
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &current.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
        return None;
    }
    if matches!(operator.as_ref(), "!=" | "ne") {
        negated = !negated;
    }
    if let SemanticExpressionKind::Local { id, .. } = &left.kind
        && let Some(value) = SemanticConstants::try_int64(&IntegerWidthMasks::peel_widening(right))
    {
        return Some((*id, value, negated));
    }
    if let SemanticExpressionKind::Local { id, .. } = &right.kind
        && let Some(value) = SemanticConstants::try_int64(&IntegerWidthMasks::peel_widening(left))
    {
        return Some((*id, value, negated));
    }
    None
}

fn is_proven_identity(statement: &StructuredStatement, proven: &HashMap<i32, i64>) -> bool {
    let StructuredStatement::Semantic { statement: sem, .. } = statement else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &sem.kind else {
        return false;
    };
    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
        return false;
    };
    let Some(expected) = proven.get(id) else {
        return false;
    };
    SemanticConstants::try_int64(&IntegerWidthMasks::peel_widening(value))
        .is_some_and(|w| w == *expected)
}

fn is_self_assign(statement: &StructuredStatement) -> bool {
    let StructuredStatement::Semantic { statement: sem, .. } = statement else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &sem.kind else {
        return false;
    };
    let SemanticExpressionKind::Local { id: a, .. } = &target.kind else {
        return false;
    };
    matches!(&value.kind, SemanticExpressionKind::Local { id: b, .. } if a == b)
}

fn rewrites_whole_assignment(
    previous: &StructuredStatement,
    statement: &StructuredStatement,
) -> bool {
    let (whole, assigned_value) = if let StructuredStatement::Semantic { statement: sem, .. } =
        previous
        && let SemanticStatementKind::Assign { target, value } = &sem.kind
    {
        (target.clone(), value.clone())
    } else {
        return false;
    };
    let StructuredStatement::Semantic { statement: sem, .. } = statement else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &sem.kind else {
        return false;
    };
    let (written, target_key) = if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
    } = &target.kind
    {
        (receiver.clone(), key.clone())
    } else {
        return false;
    };
    let (read, source_key) = if let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
    } = &value.kind
    {
        (receiver.clone(), key.clone())
    } else {
        return false;
    };
    target_key == source_key
        && is_pure_lvalue(&whole)
        && StructuralEquality::equal_expression(&written, &whole)
        && (StructuralEquality::equal_expression(&read, &whole)
            || (matches!(
                assigned_value.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) && !StructuralEquality::equal_expression(&whole, &assigned_value)
                && StructuralEquality::equal_expression(&read, &assigned_value)))
}

fn is_pure_lvalue(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_pure_lvalue(receiver),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => {
            is_pure_lvalue(array)
                && is_pure_index(index)
                && second.as_ref().is_none_or(|s| is_pure_index(s))
        }
        _ => false,
    }
}

fn is_pure_index(index: &SemanticExpression) -> bool {
    CoreWalk::all(Some(&Arc::new(index.clone())))
        .iter()
        .all(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::Unary { .. }
                    | SemanticExpressionKind::Binary { .. }
            )
        })
}

fn invalidate(statement: &StructuredStatement, mut proven: HashMap<i32, i64>) -> HashMap<i32, i64> {
    if let StructuredStatement::Semantic { statement: sem, .. } = statement
        && let SemanticStatementKind::Assign { target, .. } = &sem.kind
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
    {
        proven.remove(id);
    }
    proven
}
