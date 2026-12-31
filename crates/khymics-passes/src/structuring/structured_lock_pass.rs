//! Port of `Khymics.Decompiler/Structuring/StructuredLockPass.cs` (150 lines):
//! <c>bool t = false; try { Monitor.Enter(o, ref t); … } finally { if (t) Monitor.Exit(o); }</c> 就是 C# 编译器给 <c>lock (o) { … }</c> 生成的写法（ECMA-334 §13.13，C# 4 起），逐句对应，写回 <c>lock</c>。
//! 标志 t 只能出现在这几处（寄存器分配可能让几个 lock 共用一个局部，一起算）；o 的初值没有副作用、除此之外没人读时代进 <c>lock (…)</c>。
//!
//! NOTE(port): C# 的嵌套本地函数 `Visit`（自递归）无法直译为 Rust 闭包（`Fn` 闭包不能
//! 捕获自身），此处以同等逻辑的自由函数 + `LockState`（计次表、编号器、标志集、
//! changed 标记）承担，递归关系与判据逐句对应。

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatementKind,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::StructuredRewrite;
use super::structured_labels::StructuredLabels;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredLockPass : IStructuredResugaringPass`。
pub struct StructuredLockPass;

struct LockState {
    counts: indexmap::IndexMap<i32, i32>,
    numbering: RefCell<StructuredLocalNumbering>,
    flags: RefCell<HashSet<i32>>,
    changed: Cell<bool>,
}

impl IStructuredResugaringPass for StructuredLockPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let state = LockState {
            counts: StructuredExpressionWalk::count_locals(&body),
            numbering: RefCell::new(StructuredLocalNumbering::new(&body)),
            flags: RefCell::new(HashSet::new()),
            changed: Cell::new(false),
        };
        let result = visit_block(&body, &state);
        if !state.changed.get() {
            return body;
        }
        let after = StructuredExpressionWalk::count_locals(&result);
        if state
            .flags
            .borrow()
            .iter()
            .any(|flag| after.contains_key(flag))
        {
            return body;
        }
        Box::new(result)
    }
}

/// C# 嵌套函数 `Visit`。
fn visit_block(block: &StructuredStatement, state: &LockState) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for statement in statements.iter() {
        let locked = match statement {
            StructuredStatement::Try {
                is_finally: true, ..
            } => try_lock(statement, &mut output, state),
            _ => None,
        };
        if let Some((locked, flag)) = locked {
            state.flags.borrow_mut().insert(flag);
            output.push(locked);
            state.changed.set(true);
            continue;
        }
        output.push(StructuredRewrite::map_blocks(statement, &|child| {
            visit_block(child, state)
        }));
    }
    StructuredStatement::Block {
        statements: Arc::from(output),
        evidence: evidence.clone(),
    }
}

/// C# `TryLock`。
fn try_lock(
    guarded: &StructuredStatement,
    before: &mut Vec<StructuredStatement>,
    state: &LockState,
) -> Option<(StructuredStatement, i32)> {
    let StructuredStatement::Try {
        body: guarded_body,
        handler,
        evidence: guarded_evidence,
        ..
    } = guarded
    else {
        return None;
    };
    let StructuredStatement::Block {
        statements: body_statements,
        evidence: body_evidence,
    } = &**guarded_body
    else {
        return None;
    };
    // try 首句是 Monitor.Enter(entered, taken)。
    let first = body_statements.first()?;
    let StructuredStatement::Semantic { statement, .. } = first else {
        return None;
    };
    let SemanticStatementKind::Expression { value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Call {
        method: Some(enter_method),
        arguments: enter_arguments,
        ..
    } = &value.kind
    else {
        return None;
    };
    if enter_method.name.as_ref() != "Enter"
        || enter_method.declaring_type.namespace.as_ref() != "System.Threading"
        || enter_method.declaring_type.name.as_ref() != "Monitor"
        || enter_arguments.len() != 2
    {
        return None;
    }
    let entered = &enter_arguments[0];
    let SemanticExpressionKind::Local { id: taken_id, .. } = &enter_arguments[1].kind else {
        return None;
    };
    let taken_id = *taken_id;

    // finally 恰是 if (taken) Monitor.Exit(exited)。
    let StructuredStatement::Block {
        statements: handler_statements,
        ..
    } = &**handler
    else {
        return None;
    };
    if handler_statements.len() != 1 {
        return None;
    }
    let StructuredStatement::If {
        condition: tested,
        then: tested_then,
        otherwise,
        ..
    } = &handler_statements[0]
    else {
        return None;
    };
    if otherwise.is_some() {
        return None;
    }
    let SemanticExpressionKind::Local { id: tested_id, .. } = &tested.kind else {
        return None;
    };
    if *tested_id != taken_id {
        return None;
    }
    let StructuredStatement::Block {
        statements: then_statements,
        ..
    } = &**tested_then
    else {
        return None;
    };
    if then_statements.len() != 1 {
        return None;
    }
    let StructuredStatement::Semantic {
        statement: then_statement,
        ..
    } = &then_statements[0]
    else {
        return None;
    };
    let SemanticStatementKind::Expression { value: exit_value } = &then_statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Call {
        method: Some(exit_method),
        arguments: exit_arguments,
        ..
    } = &exit_value.kind
    else {
        return None;
    };
    if exit_method.name.as_ref() != "Exit"
        || exit_method.declaring_type.namespace.as_ref() != "System.Threading"
        || exit_method.declaring_type.name.as_ref() != "Monitor"
        || exit_arguments.len() != 1
        || !StructuralEquality::equal_expression(entered, &exit_arguments[0])
        || StructuredLocalWrites::writes_same(guarded_body, &|expr| {
            StructuralEquality::equal_expression(expr, entered)
        })
    {
        return None;
    }

    // try 前面把标志清零的那句：之间不许有别的语句碰标志，也不许跨过标签或 goto。
    let mut cleared: Option<usize> = None;
    for index in (0..before.len()).rev() {
        let target_is_flag = matches!(
            &before[index],
            StructuredStatement::Semantic { statement, .. }
                if matches!(
                    &statement.kind,
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == taken_id)
                )
        );
        if target_is_flag {
            let StructuredStatement::Semantic { statement, .. } = &before[index] else {
                unreachable!("checked above")
            };
            let SemanticStatementKind::Assign { value, .. } = &statement.kind else {
                unreachable!("checked above")
            };
            let is_false = matches!(
                &value.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::Bool(false),
                    ..
                }
            ) || SemanticConstants::try_int64(value) == Some(0);
            if !is_false {
                return None;
            }
            cleared = Some(index);
            break;
        }
        if StructuredLabels::contains_jump_or_label(&before[index])
            || StructuredExpressionWalk::count_locals(&before[index]).contains_key(&taken_id)
        {
            return None;
        }
    }

    let cleared = cleared?;
    let new_id = state.numbering.borrow_mut().allocate(taken_id)?;
    before.remove(cleared);

    let mut resource: Arc<SemanticExpression> = Arc::new(entered.clone());
    if let SemanticExpressionKind::Local { id: holder_id, .. } = &entered.kind
        && state.counts.get(holder_id).copied() == Some(3)
        && let Some((definition_index, definition_value)) = holder(before, *holder_id)
    {
        resource = definition_value;
        before.remove(definition_index);
    }

    let remaining_body = StructuredStatement::Block {
        statements: Arc::from(body_statements[1..].to_vec()),
        evidence: body_evidence.clone(),
    };
    let visited_body = visit_block(&remaining_body, state);
    let placeholder =
        SemanticExpression::local(new_id, None, resource.ty.clone(), guarded_evidence.clone());
    Some((
        StructuredStatement::Using {
            resource: Arc::new(placeholder),
            initializer: resource,
            body: Box::new(visited_body),
            evidence: guarded_evidence.clone(),
            is_lock: true,
        },
        taken_id,
    ))
}

/// <summary>紧挨在前面的 <c>o = 没有副作用的读</c>：中间只隔着不覆写该读所依赖局部的常量赋值（清零、占位）。</summary>
fn holder(before: &[StructuredStatement], id: i32) -> Option<(usize, Arc<SemanticExpression>)> {
    let mut overwritten: HashSet<i32> = HashSet::new();
    for index in (0..before.len()).rev() {
        let StructuredStatement::Semantic { statement, .. } = &before[index] else {
            return None;
        };
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
            return None;
        };
        if *target_id == id {
            let reads_overwritten = SemanticExpressionWalk::all(Some(value))
                .iter()
                .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id: read, .. } if overwritten.contains(read))
                });
            return if is_plain_read(value) && !reads_overwritten {
                Some((index, value.clone()))
            } else {
                None
            };
        }
        let is_plain_value = matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || matches!(
                &value.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "Uninitialized" || name.as_ref() == "Default"
            );
        if !is_plain_value {
            return None;
        }
        overwritten.insert(*target_id);
    }
    None
}

/// C# `IsPlainRead`。
fn is_plain_read(value: &SemanticExpression) -> bool {
    match &value.kind {
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => is_plain_read(receiver),
        _ => false,
    }
}
