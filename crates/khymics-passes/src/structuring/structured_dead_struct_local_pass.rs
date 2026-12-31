//! Port of `Khymics.Decompiler/Structuring/StructuredDeadStructLocalPass.cs` (187 lines):
//! 从没被读过的值类型局部的整组赋值删掉。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticStatementKind,
    TypeConstraint,
};

use crate::semantics::inlined_accessors::InlinedAccessorPurity;
use crate::semantics::known_pure_calls::KnownPureCalls;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredDeadStructLocalPass : IStructuredResugaringPass`。
pub struct StructuredDeadStructLocalPass;

impl Default for StructuredDeadStructLocalPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredDeadStructLocalPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredDeadStructLocalPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mentions = StructuredExpressionWalk::count_locals(&body);
        let mut writes: HashMap<i32, i32> = HashMap::new();
        let mut removable: HashSet<i32> = HashSet::new();
        let mut blocked: HashSet<i32> = HashSet::new();
        collect(&body, &mut writes, &mut removable, &mut blocked);
        let dead: HashSet<i32> = removable
            .iter()
            .copied()
            .filter(|id| {
                !blocked.contains(id)
                    && mentions.get(id).copied().unwrap_or(0)
                        == writes.get(id).copied().unwrap_or(0)
            })
            .collect();
        if dead.is_empty() {
            body
        } else {
            Box::new(sweep_block(&body, &dead))
        }
    }
}

/// C# `Collect`。
fn collect(
    statement: &StructuredStatement,
    writes: &mut HashMap<i32, i32>,
    removable: &mut HashSet<i32>,
    blocked: &mut HashSet<i32>,
) {
    if let StructuredStatement::Semantic { statement: sem, .. } = statement
        && let SemanticStatementKind::Assign { target, value } = &sem.kind
        && let Some(root_id) = root(target)
    {
        *writes.entry(root_id).or_insert(0) += 1;
        if is_trivially_pure(value) {
            removable.insert(root_id);
        } else {
            blocked.insert(root_id);
        }
        return;
    }
    for child in children(statement) {
        collect(&child, writes, removable, blocked);
    }
}

/// C# `Sweep(Block, …)`。
fn sweep_block(block: &StructuredStatement, dead: &HashSet<i32>) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let mut changed = false;
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for statement in statements.iter() {
        if let StructuredStatement::Semantic { statement: sem, .. } = statement
            && let SemanticStatementKind::Assign { target, .. } = &sem.kind
            && let Some(root_id) = root(target)
            && dead.contains(&root_id)
        {
            changed = true;
            continue;
        }
        let rewritten = sweep(statement, dead);
        if rewritten != *statement {
            // C# `ReferenceEquals` 的值语义近似（同口径见 structured_constant_sink_pass）。
            changed = true;
        }
        output.push(rewritten);
    }
    if changed {
        StructuredStatement::Block {
            statements: Arc::from(output),
            evidence: evidence.clone(),
        }
    } else {
        block.clone()
    }
}

/// C# `Sweep(StructuredStatement, …)`。
fn sweep(statement: &StructuredStatement, dead: &HashSet<i32>) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => sweep_block(statement, dead),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => {
            let new_then = Box::new(sweep(then, dead));
            let new_otherwise = otherwise
                .as_ref()
                .map(|otherwise| Box::new(sweep(otherwise, dead)));
            if *new_then == **then && new_otherwise == *otherwise {
                statement.clone()
            } else {
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: new_then,
                    otherwise: new_otherwise,
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => {
            let new_body = sweep(body, dead);
            if new_body == **body {
                statement.clone()
            } else {
                StructuredStatement::While {
                    condition: condition.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => {
            let new_body = sweep(body, dead);
            if new_body == **body {
                statement.clone()
            } else {
                StructuredStatement::DoWhile {
                    body: Box::new(new_body),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
                }
            }
        }
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } => {
            let new_body = sweep(body, dead);
            if new_body == **body {
                statement.clone()
            } else {
                StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }
            }
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => {
            let new_body = sweep(body, dead);
            if new_body == **body {
                statement.clone()
            } else {
                StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }
            }
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => {
            let new_body = sweep(body, dead);
            if new_body == **body {
                statement.clone()
            } else {
                StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: initializer.clone(),
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                }
            }
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let new_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|case| match case {
                    StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence: case_evidence,
                        includes_default,
                    } => StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(sweep(body, dead)),
                        evidence: case_evidence.clone(),
                        includes_default: *includes_default,
                    },
                    other => other.clone(),
                })
                .collect();
            let new_default = Box::new(sweep(default, dead));
            let cases_unchanged = new_cases
                .iter()
                .zip(cases.iter())
                .all(|(new_case, old_case)| new_case == old_case);
            if cases_unchanged && *new_default == **default {
                statement.clone()
            } else {
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(new_cases),
                    default: new_default,
                    evidence: evidence.clone(),
                }
            }
        }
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
        } => {
            let new_body = Box::new(sweep(body, dead));
            let new_handler = Box::new(sweep(handler, dead));
            let new_catches = if catches.is_empty() {
                catches.clone()
            } else {
                Arc::from(
                    catches
                        .iter()
                        .map(|clause| super::structured_ast::CatchClause {
                            body: Box::new(sweep(&clause.body, dead)),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.clone(),
                        })
                        .collect::<Vec<_>>(),
                )
            };
            let new_finally = finally.as_ref().map(|fin| Box::new(sweep(fin, dead)));
            let catches_unchanged = catches.is_empty()
                || new_catches
                    .iter()
                    .zip(catches.iter())
                    .all(|(a, b)| a.body == b.body);
            if *new_body == **body
                && *new_handler == **handler
                && catches_unchanged
                && new_finally == *finally
            {
                statement.clone()
            } else {
                StructuredStatement::Try {
                    body: new_body,
                    handler: new_handler,
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: new_catches,
                    finally: new_finally,
                    is_fault: *is_fault,
                }
            }
        }
        _ => statement.clone(),
    }
}

/// C# `Root`：沿全值类型字段链落到的那个值类型局部 id。
/// NOTE(port): C# 返回 `SemanticExpression.Local`，此处只用其 `Id`，返回 `Option<i32>`。
fn root(target: &SemanticExpression) -> Option<i32> {
    let mut current: &SemanticExpression = target;
    loop {
        match &current.kind {
            SemanticExpressionKind::Field {
                receiver: Some(owner),
                is_static: false,
                ..
            } if matches!(owner.ty, TypeConstraint::ManagedValue { .. }) => {
                current = owner;
            }
            SemanticExpressionKind::Call {
                inlined_accessor: InlinedAccessorKind::Getter,
                receiver: Some(owner),
                ..
            } if matches!(owner.ty, TypeConstraint::ManagedValue { .. }) => {
                current = owner;
            }
            _ => break,
        }
    }
    if let SemanticExpressionKind::Local { id, .. } = &current.kind
        && matches!(current.ty, TypeConstraint::ManagedValue { .. })
    {
        Some(*id)
    } else {
        None
    }
}

/// C# `IsTriviallyPure`。
fn is_trivially_pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Call {
            receiver: Some(receiver),
            ..
        } if is_pure_getter_with_value_receiver(expression, receiver) => {
            is_trivially_pure(receiver)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "truncate" | "sign_extend" | "zero_extend" | "float_convert" | "-" | "~" | "!"
            ) =>
        {
            is_trivially_pure(operand)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
            is_trivially_pure(left) && is_trivially_pure(right)
        }
        SemanticExpressionKind::Field { .. } => is_struct_member(expression),
        SemanticExpressionKind::NewObject { arguments, .. }
            if matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                && KnownPureCalls::is_pure_new_object(expression) =>
        {
            arguments.iter().all(is_trivially_pure)
        }
        _ => false,
    }
}

fn is_pure_getter_with_value_receiver(
    expression: &SemanticExpression,
    receiver: &SemanticExpression,
) -> bool {
    let SemanticExpressionKind::Call {
        inlined_accessor, ..
    } = &expression.kind
    else {
        return false;
    };
    // C# 两条臂：Getter 且接收者为值类型；或接收者为值类型且 IsPureLoad。
    let value_receiver = matches!(receiver.ty, TypeConstraint::ManagedValue { .. });
    value_receiver
        && (*inlined_accessor == InlinedAccessorKind::Getter
            || InlinedAccessorPurity::is_pure_load(expression))
}

/// C# `IsStructMember`。
fn is_struct_member(field: &SemanticExpression) -> bool {
    let mut current: &SemanticExpression = field;
    loop {
        let SemanticExpressionKind::Field {
            receiver: Some(owner),
            is_static: false,
            ..
        } = &current.kind
        else {
            break;
        };
        if let SemanticExpressionKind::Parameter { name, .. } = &owner.kind
            && name.as_ref() == "this"
        {
            return true;
        }
        if !matches!(owner.ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        current = owner;
    }
    matches!(
        current.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
    )
}

/// C# `Children`。
fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.to_vec(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut result = vec![(**then).clone()];
            if let Some(otherwise) = otherwise {
                result.push((**otherwise).clone());
            }
            result
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut result: Vec<StructuredStatement> = cases
                .iter()
                .filter_map(|case| match case {
                    StructuredStatement::SwitchCase { body, .. } => Some((**body).clone()),
                    _ => None,
                })
                .collect();
            result.push((**default).clone());
            result
        }
        StructuredStatement::Try { body, handler, .. } => {
            vec![(**body).clone(), (**handler).clone()]
        }
        _ => Vec::new(),
    }
}
