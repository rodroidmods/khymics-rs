//! Port of `Khymics.Decompiler/Structuring/StructuredIndexLocalTypingPass.cs`:
//! 只当数组下标用的局部按 int 定型。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};
use khymics_core::evidence::EvidenceSet;

/// C# `StructuredIndexLocalTypingPass : IStructuredResugaringPass`。
pub struct StructuredIndexLocalTypingPass;

impl Default for StructuredIndexLocalTypingPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredIndexLocalTypingPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredIndexLocalTypingPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);
        let mut indexed: HashMap<i32, i32> = HashMap::new();
        let mut captured: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(&body) {
            match &node.kind {
                SemanticExpressionKind::ArrayElement { index, second, .. } => {
                    if let SemanticExpressionKind::Local { id, .. } = &index.kind {
                        *indexed.entry(*id).or_insert(0) += 1;
                    }
                    if let Some(SemanticExpressionKind::Local { id, .. }) =
                        second.as_ref().map(|s| &s.kind)
                    {
                        *indexed.entry(*id).or_insert(0) += 1;
                    }
                }
                SemanticExpressionKind::Lambda { .. } => {
                    for child in CoreWalk::children(&node) {
                        for descendant in CoreWalk::all(Some(&child)) {
                            if let SemanticExpressionKind::Local { id, .. } = &descendant.kind {
                                captured.insert(*id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 值：(目标是否 64 位整数, 赋值的值) —— C# 判据首重定义目标 `Integer { Width: 64 }`。
        let mut definitions: HashMap<i32, Vec<(bool, Arc<SemanticExpression>)>> = HashMap::new();
        collect_definitions(&body, &mut definitions);
        let mut narrowed: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for (id, assigns) in &definitions {
            if assigns.len() == 1
                && assigns[0].0
                && indexed.get(id).copied().unwrap_or(0) > 0
                && counts.get(id).copied().unwrap_or(0) == indexed.get(id).copied().unwrap_or(0) + 1
                && !captured.contains(id)
                && let Some(value) = narrow(&assigns[0].1)
            {
                narrowed.insert(*id, value);
            }
        }
        if narrowed.is_empty() {
            return body;
        }
        let defined = define(&body, &narrowed);
        Box::new(StructuredExpressionMap::map(
            &defined,
            &|node: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && narrowed.contains_key(id)
                {
                    let mut rebuilt = (*node).clone();
                    rebuilt.ty = int32(&node.evidence);
                    Arc::new(rebuilt)
                } else {
                    node
                }
            },
            None::<&fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement>,
        ))
    }
}

fn int32(evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width: 32,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

/// C# `Narrow`：抬宽之前那颗 32 位以内的值；枚举写成到 int 的转换。认不出返回 `None`。
fn narrow(value: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    match &value.kind {
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert" | "cast"
            ) =>
        {
            match &operand.ty {
                TypeConstraint::Integer { width, .. } if *width <= 32 => Some(operand.clone()),
                TypeConstraint::Enum { underlying, .. } => {
                    if let TypeConstraint::Integer { width, .. } = underlying.as_ref()
                        && *width <= 32
                    {
                        Some(Arc::new(SemanticExpression::new(
                            SemanticExpressionKind::Unary {
                                operator: Arc::from("cast"),
                                operand: operand.clone(),
                            },
                            int32(&operand.evidence),
                            operand.evidence.clone(),
                        )))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-" | "*")
            && matches!(&value.ty, TypeConstraint::Integer { width: 64, .. }) =>
        {
            let left = operand(left)?;
            let right = operand(right)?;
            let mut rebuilt = (**value).clone();
            if let SemanticExpressionKind::Binary {
                left: slot_l,
                right: slot_r,
                ..
            } = &mut rebuilt.kind
            {
                *slot_l = left;
                *slot_r = right;
            }
            rebuilt.ty = int32(&value.evidence);
            Some(Arc::new(rebuilt))
        }
        _ => None,
    }
}

/// C# `Operand`。
fn operand(operand: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    if let Some(narrowed) = narrow(operand) {
        return Some(narrowed);
    }
    match &operand.kind {
        SemanticExpressionKind::Constant { .. } => {
            let number = SemanticConstants::try_int64(operand)?;
            if !(i32::MIN as i64..=i32::MAX as i64).contains(&number) {
                return None;
            }
            let mut rebuilt = (**operand).clone();
            if let SemanticExpressionKind::Constant { value, .. } = &mut rebuilt.kind {
                *value = ConstValue::I32(number as i32);
            }
            rebuilt.ty = int32(&rebuilt.evidence);
            Some(Arc::new(rebuilt))
        }
        _ => match &operand.ty {
            TypeConstraint::Integer { width, .. } if *width <= 32 => Some(operand.clone()),
            _ => None,
        },
    }
}

/// C# `CollectDefinitions`（存 (目标 64 位?, 值)；目标按单定义计数，值即 `Assign.Value`）。
fn collect_definitions(
    statement: &StructuredStatement,
    definitions: &mut HashMap<i32, Vec<(bool, Arc<SemanticExpression>)>>,
) {
    fn is_int64(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Integer { width: 64, .. })
    }
    match statement {
        StructuredStatement::Semantic { statement: sem, .. } => {
            if let SemanticStatementKind::Assign { target, value } = &sem.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions
                    .entry(*id)
                    .or_default()
                    .push((is_int64(&target.ty), value.clone()));
            }
        }
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            ..
        } => {
            for sem in [initializer, iterator] {
                if let SemanticStatementKind::Assign { target, value } = &sem.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    definitions
                        .entry(*id)
                        .or_default()
                        .push((is_int64(&target.ty), value.clone()));
                }
            }
            collect_definitions(body, definitions);
        }
        _ => {
            for child in children(statement) {
                collect_definitions(&child, definitions);
            }
        }
    }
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

/// C# `Define(Block, …)`。
fn define(
    block: &StructuredStatement,
    narrowed: &HashMap<i32, Arc<SemanticExpression>>,
) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    StructuredStatementFactory::block(
        statements
            .iter()
            .map(|statement| define_stmt(statement, narrowed)),
    )
}

/// C# `Define(StructuredStatement, …)`。
fn define_stmt(
    statement: &StructuredStatement,
    narrowed: &HashMap<i32, Arc<SemanticExpression>>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Semantic {
            statement: sem,
            evidence,
        } => {
            if let SemanticStatementKind::Assign { target, .. } = &sem.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let Some(value) = narrowed.get(id)
            {
                let mut new_sem = sem.clone();
                if let SemanticStatementKind::Assign { value: slot, .. } = &mut new_sem.kind {
                    *slot = value.clone();
                }
                return StructuredStatement::Semantic {
                    statement: new_sem,
                    evidence: evidence.clone(),
                };
            }
            statement.clone()
        }
        StructuredStatement::Block { .. } => define(statement, narrowed),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(define_stmt(then, narrowed)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(define_stmt(otherwise, narrowed))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(define_stmt(body, narrowed)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(define_stmt(body, narrowed)),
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
            body: Box::new(define_stmt(body, narrowed)),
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
            body: Box::new(define_stmt(body, narrowed)),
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
            body: Box::new(define_stmt(body, narrowed)),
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
                            body: Box::new(define_stmt(body, narrowed)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(define_stmt(default, narrowed)),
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
            body: Box::new(define_stmt(body, narrowed)),
            handler: Box::new(define_stmt(handler, narrowed)),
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
