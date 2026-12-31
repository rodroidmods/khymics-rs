//! Port of `Khymics.Decompiler/Structuring/StructuredConstantSinkPass.cs` (215 lines):
//! 局部赋常量的语句放回紧挨着第一次用它的地方。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpressionKind, SemanticExpressionWalk as CoreWalk, SemanticStatementKind,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredConstantSinkPass : IStructuredResugaringPass`。
pub struct StructuredConstantSinkPass;

impl Default for StructuredConstantSinkPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredConstantSinkPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredConstantSinkPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut pinned: HashSet<i32> = HashSet::new();
        collect_pinned(&body, &mut pinned);
        for node in StructuredExpressionWalk::all(&body) {
            match &node.kind {
                SemanticExpressionKind::Lambda { .. } => {
                    for inner in CoreWalk::all(Some(&node)) {
                        if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                            pinned.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::AddressOf { target } => {
                    if let Some(root) = StructuredLocalWrites::stack_root(target)
                        && let SemanticExpressionKind::Local { id, .. } = &root.kind
                    {
                        pinned.insert(*id);
                    }
                }
                SemanticExpressionKind::Call {
                    method,
                    parameter_types,
                    arguments,
                    ..
                } => {
                    for (i, argument) in arguments.iter().enumerate() {
                        let by_ref_unknown = (method.is_none() && parameter_types.is_empty())
                            || (!parameter_types.is_empty()
                                && i < parameter_types.len()
                                && matches!(
                                    parameter_types[i],
                                    khymics_core::ir::TypeConstraint::ManagedByRef { .. }
                                ));
                        if by_ref_unknown {
                            let argument_arc = Arc::new(argument.clone());
                            if let Some(root) = StructuredLocalWrites::stack_root(&argument_arc)
                                && let SemanticExpressionKind::Local { id, .. } = &root.kind
                            {
                                pinned.insert(*id);
                            }
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    parameter_types,
                    arguments,
                    ..
                } if !parameter_types.is_empty() => {
                    for (i, argument) in arguments.iter().enumerate() {
                        if i < parameter_types.len()
                            && matches!(
                                parameter_types[i],
                                khymics_core::ir::TypeConstraint::ManagedByRef { .. }
                            )
                        {
                            let argument_arc = Arc::new(argument.clone());
                            if let Some(root) = StructuredLocalWrites::stack_root(&argument_arc)
                                && let SemanticExpressionKind::Local { id, .. } = &root.kind
                            {
                                pinned.insert(*id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        Box::new(sink(&body, &pinned))
    }
}

/// C# `CollectPinned`。
fn collect_pinned(statement: &StructuredStatement, pinned: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Block { statements, .. } => {
            for item in statements.iter() {
                collect_pinned(item, pinned);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect_pinned(then, pinned);
            if let Some(otherwise) = otherwise {
                collect_pinned(otherwise, pinned);
            }
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => {
            collect_pinned(body, pinned);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for case in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = case {
                    collect_pinned(body, pinned);
                }
            }
            collect_pinned(default, pinned);
        }
        StructuredStatement::Try { .. } => {
            for clause in statement.try_all_catches().iter() {
                if let Some(filter) = &clause.filter {
                    for node in StructuredExpressionWalk::all(&StructuredStatement::Semantic {
                        statement: khymics_core::ir::SemanticStatement {
                            kind: SemanticStatementKind::Expression {
                                value: filter.clone(),
                            },
                            evidence: filter.evidence.clone(),
                        },
                        evidence: filter.evidence.clone(),
                    }) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            pinned.insert(*id);
                        }
                    }
                }
                for node in StructuredExpressionWalk::all(&clause.body) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        pinned.insert(*id);
                    }
                }
                collect_pinned(&clause.body, pinned);
            }
            if let Some(fin) = statement.try_effective_finally() {
                for node in StructuredExpressionWalk::all(&fin) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        pinned.insert(*id);
                    }
                }
                collect_pinned(&fin, pinned);
            }
            if let StructuredStatement::Try { body, .. } = statement {
                collect_pinned(body, pinned);
            }
        }
        _ => {}
    }
}

fn sink(block: &StructuredStatement, pinned: &HashSet<i32>) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    let mut items: Vec<StructuredStatement> =
        statements.iter().map(|item| nested(item, pinned)).collect();
    if !items.iter().any(StructuredLabels::contains_jump_or_label) && items.len() >= 2 {
        let mut index = items.len() as i32 - 2;
        while index >= 0 {
            let i = index as usize;
            let const_parts = if let StructuredStatement::Semantic { statement: sem, .. } =
                &items[i]
                && let SemanticStatementKind::Assign { target, value } = &sem.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && matches!(value.kind, SemanticExpressionKind::Constant { .. })
            {
                Some(*id)
            } else {
                None
            };
            if let Some(target_id) = const_parts {
                if !pinned.contains(&target_id) {
                    let mut stop = i + 1;
                    while stop < items.len() {
                        let is_return_throw = matches!(
                            &items[stop],
                            StructuredStatement::Semantic { statement: sem, .. }
                                if matches!(sem.kind, SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. })
                        );
                        if is_return_throw
                            || leaves_early(&items[stop])
                            || StructuredExpressionWalk::count_locals(&items[stop])
                                .contains_key(&target_id)
                        {
                            break;
                        }
                        stop += 1;
                    }
                    if stop > i + 1 {
                        let constant = items.remove(i);
                        items.insert(stop - 1, constant);
                    }
                }
            }
            index -= 1;
        }
    }
    let unchanged =
        items.len() == statements.len() && items.iter().zip(statements.iter()).all(|(a, b)| a == b);
    if unchanged {
        block.clone()
    } else {
        StructuredStatementFactory::block(items)
    }
}

/// C# `LeavesEarly`。
fn leaves_early(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Break { .. } | StructuredStatement::Continue { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(leaves_early),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            leaves_early(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| leaves_early(otherwise))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => leaves_early(body),
        StructuredStatement::Switch {
            cases, default, ..
        } => {
            cases
                .iter()
                .any(|case| matches!(case, StructuredStatement::SwitchCase { body, .. } if leaves_early(body)))
                || leaves_early(default)
        }
        StructuredStatement::Try { body, .. } => {
            leaves_early(body)
                || statement
                    .try_all_catches()
                    .iter()
                    .any(|c| leaves_early(&c.body))
                || statement
                    .try_effective_finally()
                    .as_ref()
                    .is_some_and(|fin| leaves_early(fin))
        }
        _ => false,
    }
}

/// C# `Nested`。
fn nested(statement: &StructuredStatement, pinned: &HashSet<i32>) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => sink(statement, pinned),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(sink(then, pinned)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(sink(otherwise, pinned))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(sink(body, pinned)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(sink(body, pinned)),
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
            body: Box::new(sink(body, pinned)),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        },
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => StructuredStatement::ForEach {
            item: item.clone(),
            collection: collection.clone(),
            body: Box::new(sink(body, pinned)),
            evidence: evidence.clone(),
            typed_item: *typed_item,
        },
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => StructuredStatement::Using {
            resource: resource.clone(),
            initializer: initializer.clone(),
            body: Box::new(sink(body, pinned)),
            evidence: evidence.clone(),
            is_lock: *is_lock,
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
                            body: Box::new(sink(body, pinned)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(sink(default, pinned)),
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
            body: Box::new(sink(body, pinned)),
            handler: Box::new(sink(handler, pinned)),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: if catches.is_empty() {
                catches.clone()
            } else {
                Arc::from(
                    catches
                        .iter()
                        .map(|clause| super::structured_ast::CatchClause {
                            body: Box::new(sink(&clause.body, pinned)),
                            evidence: clause.evidence.clone(),
                            exception: clause.exception.clone(),
                            catch_type: clause.catch_type.clone(),
                            filter: clause.filter.clone(),
                        })
                        .collect::<Vec<_>>(),
                )
            },
            finally: finally.as_ref().map(|fin| Box::new(sink(fin, pinned))),
            is_fault: *is_fault,
        },
        _ => statement.clone(),
    }
}
