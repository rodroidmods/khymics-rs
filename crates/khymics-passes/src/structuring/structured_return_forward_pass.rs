//! Port of `Khymics.Decompiler/Structuring/StructuredReturnForwardPass.cs` (251 lines):
//! 同一块里紧挨着的 `v = e; return v;` 写成 `return e;`，以及推广形态（死写删掉、
//! 代入一次读并折常量比较）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ByRefDirection, ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreMap, SemanticExpressionWalk as CoreWalk, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use crate::semantics::by_ref_field_address_folding::ByRefFieldAddressFolding;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredReturnForwardPass : IStructuredResugaringPass`。
pub struct StructuredReturnForwardPass;

impl Default for StructuredReturnForwardPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredReturnForwardPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredReturnForwardPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let captured: HashSet<i32> = StructuredExpressionWalk::all(&body)
            .iter()
            .filter_map(|node| {
                if let SemanticExpressionKind::Lambda { .. } = &node.kind {
                    Some(node.clone())
                } else {
                    None
                }
            })
            .flat_map(|lambda| {
                CoreWalk::children(&lambda)
                    .into_iter()
                    .flat_map(|child| CoreWalk::all(Some(&child)))
            })
            .filter_map(|node| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    Some(*id)
                } else {
                    None
                }
            })
            .collect();
        let block = block_of(&body, &captured);
        Box::new(drop_orphan_declarations(block))
    }
}

/// C# `DropOrphanDeclarations`。
fn drop_orphan_declarations(body: StructuredStatement) -> StructuredStatement {
    let counts = StructuredExpressionWalk::count_locals(&body);
    let mut placeholders: HashMap<i32, i32> = HashMap::new();
    for statement in structured_statements(&body) {
        if let StructuredStatement::Semantic { statement: sem, .. } = statement
            && let SemanticStatementKind::Assign { target, value } = &sem.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            && matches!(name.as_ref(), "Uninitialized" | "Default")
            && arguments.is_empty()
        {
            *placeholders.entry(*id).or_insert(0) += 1;
        }
    }
    let orphans: HashSet<i32> = placeholders
        .iter()
        .filter(|(key, value)| counts.get(*key).copied().unwrap_or(0) == **value)
        .map(|(key, _)| *key)
        .collect();
    if orphans.is_empty() {
        body
    } else {
        prune(&body, &orphans)
    }
}

fn structured_statements(statement: &StructuredStatement) -> Vec<&StructuredStatement> {
    let mut output = vec![statement];
    for child in children_refs(statement) {
        output.extend(structured_statements(child));
    }
    output
}

fn children_refs(statement: &StructuredStatement) -> Vec<&StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![then.as_ref()];
            if let Some(otherwise) = otherwise {
                children.push(otherwise.as_ref());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![body.as_ref()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<&StructuredStatement> = cases
                .iter()
                .map(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        unreachable!("Switch.cases 恒为 SwitchCase 变体")
                    };
                    body.as_ref()
                })
                .collect();
            children.push(default.as_ref());
            children
        }
        StructuredStatement::Try { body, handler, .. } => {
            vec![body.as_ref(), handler.as_ref()]
        }
        _ => Vec::new(),
    }
}

/// C# `Prune`。
fn prune(block: &StructuredStatement, orphans: &HashSet<i32>) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let mut output: Vec<StructuredStatement> = Vec::new();
    for statement in statements.iter() {
        let is_orphan_assign = if let StructuredStatement::Semantic { statement: sem, .. } =
            statement
            && let SemanticStatementKind::Assign { target, .. } = &sem.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            orphans.contains(id)
        } else {
            false
        };
        if is_orphan_assign {
            continue;
        }
        output.push(prune_statement(statement, orphans));
    }
    StructuredStatement::Block {
        statements: Arc::from(output),
        evidence: evidence.clone(),
    }
}

fn prune_statement(statement: &StructuredStatement, orphans: &HashSet<i32>) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => prune(statement, orphans),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(prune(then, orphans)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(prune(otherwise, orphans))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(prune(body, orphans)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(prune(body, orphans)),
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
            body: Box::new(prune(body, orphans)),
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
            body: Box::new(prune(body, orphans)),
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
            body: Box::new(prune(body, orphans)),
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
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = case
                        else {
                            return case.clone();
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(prune(body, orphans)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(prune(default, orphans)),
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
            body: Box::new(prune(body, orphans)),
            handler: Box::new(prune(handler, orphans)),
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

/// C# `Block`。
fn block_of(block: &StructuredStatement, captured: &HashSet<i32>) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return statement_of(block, captured);
    };
    let mut stmts: Vec<StructuredStatement> = statements
        .iter()
        .map(|statement| statement_of(statement, captured))
        .collect();
    if stmts.len() < 2 {
        return StructuredStatement::Block {
            statements: Arc::from(stmts),
            evidence: evidence.clone(),
        };
    }
    let mut index = stmts.len() as i32 - 2;
    while index >= 0 {
        let i = index as usize;
        let assign_parts = if let StructuredStatement::Semantic { statement: sem, .. } = &stmts[i]
            && let SemanticStatementKind::Assign { target, value } = &sem.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
        {
            Some((*id, value.clone(), sem.evidence.clone()))
        } else {
            None
        };
        let return_parts =
            if let StructuredStatement::Semantic { statement: sem, .. } = &stmts[i + 1] {
                if let SemanticStatementKind::Return { value } = &sem.kind {
                    Some((value.clone(), sem.evidence.clone()))
                } else {
                    None
                }
            } else {
                None
            };
        if let (Some((local_id, value, assign_evidence)), Some((result, exit_evidence))) =
            (assign_parts, return_parts)
        {
            if !captured.contains(&local_id) {
                let occurrences = match &result {
                    None => 0,
                    Some(result_expr) => CoreWalk::all(Some(result_expr))
                        .iter()
                        .filter(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
                        .count() as i32,
                };
                let is_direct = matches!(
                    &result,
                    Some(r) if matches!(&r.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                );
                if is_direct
                    || (occurrences == 1
                        && result
                            .as_ref()
                            .is_some_and(|r| !requires_variable_storage(r, local_id))
                        && (quiet(&value, -1)
                            || result.as_ref().is_some_and(|r| quiet(r, local_id))))
                {
                    let result_expr = result
                        .clone()
                        .expect("occurrences==1/direct 时 result 非空");
                    let forwarded = CoreMap::map(result_expr, &|expression: Arc<
                        SemanticExpression,
                    >| {
                        if matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                        {
                            value.clone()
                        } else {
                            fold(&expression)
                        }
                    });
                    // `exit with { Value = forwarded, Evidence = assign.Evidence }`
                    let evidence_of_stmt = stmts[i].evidence().clone();
                    let _ = evidence_of_stmt;
                    stmts[i] = StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(forwarded),
                            },
                            evidence: assign_evidence.clone(),
                        },
                        evidence: exit_evidence.clone(),
                    };
                    stmts.remove(i + 1);
                } else if occurrences == 0 && quiet(&value, -1) {
                    stmts.remove(i);
                }
            }
        }
        index -= 1;
    }
    StructuredStatement::Block {
        statements: Arc::from(stmts),
        evidence: evidence.clone(),
    }
}

/// C# `RequiresVariableStorage`。
fn requires_variable_storage(expression: &SemanticExpression, local_id: i32) -> bool {
    CoreWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|node| match &node.kind {
            SemanticExpressionKind::Call {
                receiver,
                inlined_accessor,
                parameter_types,
                arguments,
                ..
            } => {
                (receiver.as_ref().is_some_and(|r| matches!(&r.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    && matches!(r.ty, TypeConstraint::ManagedValue { .. })
                    && *inlined_accessor != InlinedAccessorKind::Getter
                    && !ByRefFieldAddressFolding::is_read_only_instance_method(node)))
                    || (!parameter_types.is_empty()
                        && arguments.iter().zip(parameter_types.iter()).any(|(arg, param_ty)| {
                            (matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                                    && !matches!(param_ty, TypeConstraint::ManagedByRef { direction: ByRefDirection::In, .. })
                                    && matches!(&arg.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
                        }))
            }
            SemanticExpressionKind::NewObject {
                parameter_types,
                arguments,
                ..
            } => {
                !parameter_types.is_empty()
                    && arguments.iter().zip(parameter_types.iter()).any(|(arg, param_ty)| {
                        matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                            && !matches!(param_ty, TypeConstraint::ManagedByRef { direction: ByRefDirection::In, .. })
                            && matches!(&arg.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    })
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "&" | "ref" | "out") =>
            {
                matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            }
            _ => false,
        })
}

/// C# `Quiet`。
fn quiet(expression: &SemanticExpression, except: i32) -> bool {
    let _ = except;
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Local { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "Default" | "Uninitialized") && arguments.is_empty() => true,
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if name.as_ref() == "abi.return_cast" && arguments.len() == 1 => {
            quiet(&arguments[0], except)
        }
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } if matches!(
            receiver.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        ) =>
        {
            matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
        }
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "cast" => {
            matches!(
                expression.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            ) && quiet(operand, except)
        }
        SemanticExpressionKind::Unary { operator, operand } => {
            !matches!(operator.as_ref(), "&" | "ref" | "out") && quiet(operand, except)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u" | "sdiv" | "udiv") => {
            matches!(expression.ty, TypeConstraint::Float { .. })
                && quiet(left, except)
                && quiet(right, except)
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            quiet(left, except) && quiet(right, except)
        }
        _ => false,
    }
}

/// C# `Fold`。
fn fold(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return expression.clone();
    };
    if !matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
        return expression.clone();
    }
    let left_unwrapped = unwrap(left);
    let right_unwrapped = unwrap(right);
    if matches!(
        &left_unwrapped.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::F32(_) | ConstValue::F64(_),
            ..
        }
    ) || matches!(
        &right_unwrapped.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::F32(_) | ConstValue::F64(_),
            ..
        }
    ) {
        return expression.clone();
    }
    let (Some(left_value), Some(right_value)) = (
        SemanticConstants::try_int64(&left_unwrapped),
        SemanticConstants::try_int64(&right_unwrapped),
    ) else {
        return expression.clone();
    };
    let truth = match operator.as_ref() {
        "==" => left_value == right_value,
        "!=" => left_value != right_value,
        "<" => left_value < right_value,
        "<=" => left_value <= right_value,
        ">" => left_value > right_value,
        _ => left_value >= right_value,
    };
    Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(truth),
            written_to_register: false,
        },
        TypeConstraint::Integer {
            width: 1,
            signedness: khymics_core::ir::Signedness::Unsigned,
            evidence: expression.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        expression.evidence.clone(),
    ))
}

fn unwrap(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && matches!(
            operator.as_ref(),
            "cast" | "zero_extend" | "sign_extend" | "truncate" | "int_convert" | "uint_convert"
        )
    {
        return unwrap(operand);
    }
    expression.clone()
}

/// C# `Statement`。
fn statement_of(statement: &StructuredStatement, captured: &HashSet<i32>) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => block_of(statement, captured),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(block_of(then, captured)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(block_of(otherwise, captured))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(block_of(body, captured)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(block_of(body, captured)),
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
            body: Box::new(block_of(body, captured)),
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
            body: Box::new(block_of(body, captured)),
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
            body: Box::new(block_of(body, captured)),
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
                    .map(|case| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence: case_evidence,
                            includes_default,
                        } = case
                        else {
                            return case.clone();
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(block_of(body, captured)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(block_of(default, captured)),
            evidence: evidence.clone(),
        },
        _ => statement.clone(),
    }
}
