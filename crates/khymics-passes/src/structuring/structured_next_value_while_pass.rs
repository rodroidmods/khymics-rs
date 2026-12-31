//! Port of `Khymics.Decompiler/Structuring/StructuredNextValueWhilePass.cs` (167 lines):
//! 循环体要用计数器的旧值时，clang 提前把下一值算进另一个寄存器：`i = 0; t = 0; while (t < n) { B(i); t = i + 1; C(i); i = t; }`。
//! 进循环和每圈回到头上时 t 都等于 i（初值相同，圈尾 `i = t`），循环条件读 t 就是读 i；t 只是这一圈里下一值的别名，源码只有一个计数器：
//! `for (i = 0; i < n; i++) { B(i); C(i); }`。
//! t 只在 `t = i + d` 写，i 只在 `i = t` 写，两句都在循环体顶层，循环后不读 t，体里没有 continue 跳过步进。判据只看数据流。
//!
//! NOTE(port): C# `StructuredEntryTestedDoWhilePass.Children` 尚未落地到 Rust（其移植
//! 在另一波次）；此处按原式转写为本文件私有面 `entry_children_refs`（含 Try 的
//! `TryChildren` 口径），待该 pass 落地后可归位，语义不变。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap as CoreExpressionMap, SemanticExpressionWalk as CoreExpressionWalk,
    SemanticStatement, SemanticStatementKind,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_compiler_check::StructuredCompilerCheck;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_liveness::StructuredLiveness;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredNextValueWhilePass : IStructuredResugaringPass`。
pub struct StructuredNextValueWhilePass;

impl Default for StructuredNextValueWhilePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredNextValueWhilePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredNextValueWhilePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(block(&body, &StructuredExpressionWalk::count_locals(&body)))
    }
}

fn block(block: &StructuredStatement, mentions: &IndexMap<i32, i32>) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    let mut statements: Vec<StructuredStatement> = statements
        .iter()
        .map(|statement| nested(statement, mentions))
        .collect();
    let mut index = 0usize;
    while index < statements.len() {
        if matches!(statements[index], StructuredStatement::While { .. })
            && let Some(rewritten) = split(&statements, index, mentions)
        {
            statements = rewritten;
        }
        index += 1;
    }
    StructuredStatementFactory::block(statements)
}

fn split(
    statements: &[StructuredStatement],
    index: usize,
    mentions: &IndexMap<i32, i32>,
) -> Option<Vec<StructuredStatement>> {
    let (condition, loop_body) = match &statements[index] {
        StructuredStatement::While {
            condition, body, ..
        } => (condition.clone(), (**body).clone()),
        _ => return None,
    };
    let items: Vec<StructuredStatement> = statements_of(&loop_body).to_vec();
    for back in (1..items.len()).rev() {
        // t = i + d，只此一处写 t；i 只在圈尾写。
        let (counter, next, copy_back) = match &items[back] {
            StructuredStatement::Semantic { statement, .. } => {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let (
                    SemanticExpressionKind::Local { id: counter_id, .. },
                    SemanticExpressionKind::Local { id: next_id, .. },
                ) = (&target.kind, &value.kind)
                else {
                    continue;
                };
                let _ = (counter_id, next_id);
                ((**target).clone(), (**value).clone(), statement.clone())
            }
            _ => continue,
        };
        let counter_id = local_id(&counter)?;
        let next_id = local_id(&next)?;
        if counter_id == next_id {
            continue;
        }

        let mut step: Option<usize> = None;
        let mut delta: i64 = 0;
        for at in 0..back {
            if step.is_some() {
                break;
            }
            if let StructuredStatement::Semantic { statement, .. } = &items[at]
                && let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: written_id, .. } = &target.kind
                && *written_id == next_id
                && let Some(offset) = offset(value, counter_id)
            {
                step = Some(at);
                delta = offset;
            }
        }

        let Some(step_at) = step else {
            continue;
        };
        if items
            .iter()
            .enumerate()
            .filter(|(position, _)| *position != step_at)
            .any(|(_, item)| StructuredLocalWrites::writes(item, next_id))
            || items
                .iter()
                .enumerate()
                .filter(|(position, _)| *position != back)
                .any(|(_, item)| StructuredLocalWrites::writes(item, counter_id))
            || !CoreExpressionWalk::all(Some(&condition)).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == next_id)
            })
            || items.iter().any(has_continue)
        {
            continue;
        }
        let Some((next_start, next_value)) = initial_value(statements, index, next_id) else {
            continue;
        };
        let Some((_, counter_value)) = initial_value(statements, index, counter_id) else {
            continue;
        };
        if !StructuredCompilerCheck::same(next_value.as_ref(), counter_value.as_ref()) {
            continue;
        }

        // 除了条件、这两句和初值，t 只在循环体里被读（那句之前就是 i，这两句之间是 i + d）；循环后没人读。圈尾那句之后不再有读。
        let inside: i32 = items
            .iter()
            .enumerate()
            .filter(|(position, _)| *position != step_at && *position != back)
            .map(|(_, item)| {
                StructuredExpressionWalk::all(item)
                    .iter()
                    .filter(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == next_id)
                    })
                    .count() as i32
            })
            .sum();
        let in_condition = CoreExpressionWalk::all(Some(&condition))
            .iter()
            .filter(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == next_id)
            })
            .count() as i32;
        if mentions.get(&next_id).copied().unwrap_or(0) != inside + in_condition + 3
            || items
                .iter()
                .skip(back + 1)
                .any(|item| StructuredLiveness::mentions(item, next_id))
        {
            continue;
        }

        let evidence = copy_back.evidence.clone();
        let counter_arc = Arc::new(counter.clone());
        let make_advanced = || -> Arc<SemanticExpression> {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: counter_arc.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(delta),
                            written_to_register: false,
                        },
                        ty: counter.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                ty: counter.ty.clone(),
                evidence: evidence.clone(),
            })
        };
        let mut body: Vec<StructuredStatement> = Vec::with_capacity(items.len());
        for position in 0..items.len() {
            if position == step_at {
                continue;
            }
            if position == back {
                let tail = match &items[position] {
                    StructuredStatement::Semantic { evidence, .. } => {
                        StructuredStatement::Semantic {
                            statement: SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(counter.clone()),
                                    value: make_advanced(),
                                },
                                evidence: copy_back.evidence.clone(),
                            },
                            evidence: evidence.clone(),
                        }
                    }
                    other => other.clone(),
                };
                body.push(tail);
            } else {
                let map = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                    if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == next_id)
                    {
                        if position > step_at {
                            make_advanced()
                        } else {
                            counter_arc.clone()
                        }
                    } else {
                        node
                    }
                };
                body.push(StructuredExpressionMap::map(
                    &items[position],
                    &map,
                    None::<&fn(&SemanticStatement) -> SemanticStatement>,
                ));
            }
        }

        let condition_map = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == next_id) {
                counter_arc.clone()
            } else {
                node
            }
        };
        let new_condition = CoreExpressionMap::map(condition.clone(), &condition_map);
        let mut result: Vec<StructuredStatement> = statements.to_vec();
        result[index] = match &result[index] {
            StructuredStatement::While { evidence, .. } => StructuredStatement::While {
                condition: new_condition,
                body: Box::new(with_statements(&loop_body, body)),
                evidence: evidence.clone(),
            },
            other => other.clone(),
        };
        result.remove(next_start);
        return Some(result);
    }
    None
}

/// <summary>循环前同一块里最近一次写这个局部（之间可以夹别的语句，只要不写它）：下标和值（常数，或不在循环里写的局部）。</summary>
fn initial_value(
    statements: &[StructuredStatement],
    index: usize,
    local: i32,
) -> Option<(usize, Arc<SemanticExpression>)> {
    let mut at = index as i64 - 1;
    while at >= 0 {
        let statement = &statements[at as usize];
        if let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
            && let SemanticStatementKind::Assign { target, value } = &semantic.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && *id == local
        {
            return if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
                Some((at as usize, value.clone()))
            } else {
                None
            };
        }
        if StructuredLocalWrites::writes(statement, local) {
            return None;
        }
        at -= 1;
    }
    None
}

fn offset(value: &SemanticExpression, counter: i32) -> Option<i64> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    else {
        return None;
    };
    if operator.as_ref() != "+" {
        return None;
    }
    let other: &SemanticExpression = match (&left.kind, &right.kind) {
        (SemanticExpressionKind::Local { id, .. }, _) if *id == counter => right.as_ref(),
        (_, SemanticExpressionKind::Local { id, .. }) if *id == counter => left.as_ref(),
        _ => return None,
    };
    SemanticConstants::try_int64(other)
}

fn has_continue(statement: &StructuredStatement) -> bool {
    matches!(statement, StructuredStatement::Continue { .. })
        || !matches!(
            statement,
            StructuredStatement::While { .. }
                | StructuredStatement::DoWhile { .. }
                | StructuredStatement::For { .. }
                | StructuredStatement::ForEach { .. }
        ) && entry_children_refs(statement)
            .iter()
            .any(|child| has_continue(child))
}

fn nested(statement: &StructuredStatement, mentions: &IndexMap<i32, i32>) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => block(statement, mentions),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(block(then, mentions)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(block(otherwise, mentions))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
            ..
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(block(body, mentions)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(block(body, mentions)),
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
            body: Box::new(block(body, mentions)),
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
            body: Box::new(block(body, mentions)),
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
            body: Box::new(block(body, mentions)),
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
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(block(body, mentions)),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(block(default, mentions)),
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
            body: Box::new(block(body, mentions)),
            handler: Box::new(block(handler, mentions)),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        },
        other => other.clone(),
    }
}

// ---- NOTE(port): StructuredEntryTestedDoWhilePass.Children 等价转写（见文件头 NOTE）----

/// C# `StructuredEntryTestedDoWhilePass.Children`（按引用版；原版返回语句引用序列）。
fn entry_children_refs<'x>(statement: &'x StructuredStatement) -> Vec<&'x StructuredStatement> {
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
                .filter_map(|case| {
                    let StructuredStatement::SwitchCase { body, .. } = case else {
                        return None;
                    };
                    Some(body.as_ref())
                })
                .collect();
            children.push(default.as_ref());
            children
        }
        StructuredStatement::Try {
            body,
            handler,
            catches,
            finally,
            ..
        } => {
            let mut children = vec![body.as_ref()];
            if !catches.is_empty() {
                for clause in catches.iter() {
                    children.push(clause.body.as_ref());
                }
            } else if !statements_of(handler).is_empty() {
                children.push(handler.as_ref());
            }
            if let Some(fin) = finally {
                children.push(fin.as_ref());
            }
            children
        }
        _ => Vec::new(),
    }
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

/// C# `block with { Statements = ... }`：保留原块证据。
fn with_statements(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match block {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: block.evidence().clone(),
        },
    }
}
