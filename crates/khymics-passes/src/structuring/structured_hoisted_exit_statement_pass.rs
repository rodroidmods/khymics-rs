//! Port of `Khymics.Decompiler/Structuring/StructuredHoistedExitStatementPass.cs` (255 lines):
//! 循环出口测试之前那句两条后继共有的语句放回两边（clang SimplifyCFG 把共同开头提到分叉前）。
//! 写回 `while (true) { len = arr.Length; if (i >= len) break; S; …; i++; } S;`，
//! 之后的头部读值 / for 识别接手。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreWalk, SemanticStatement, SemanticStatementKind,
};

use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredHoistedExitStatementPass : IStructuredResugaringPass`。
pub struct StructuredHoistedExitStatementPass;

impl Default for StructuredHoistedExitStatementPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredHoistedExitStatementPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredHoistedExitStatementPass {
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
            .flat_map(|lambda| CoreWalk::all(Some(&lambda)))
            .filter_map(|node| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    Some(*id)
                } else {
                    None
                }
            })
            .collect();
        let changed = Cell::new(false);
        let result = visit(&body, &captured, &changed);
        if changed.get() {
            Box::new(result)
        } else {
            body
        }
    }
}

/// C# 本地 `Visit`。
fn visit(
    block: &StructuredStatement,
    captured: &HashSet<i32>,
    changed: &Cell<bool>,
) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = block
    else {
        return block.clone();
    };
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for original in statements.iter() {
        let statement =
            StructuredRewrite::map_children(original, JumpScope::root(None), &|child, _scope| {
                visit(child, captured, changed)
            });
        if let Some((loop_stmt, copy)) = sunk(&statement, captured) {
            output.push(loop_stmt);
            output.push(copy);
            changed.set(true);
            continue;
        }
        output.push(statement);
    }
    let _ = evidence;
    // 复刻 `block with { Statements = … }`：保持块证据。
    StructuredStatement::Block {
        statements: Arc::from(output),
        evidence: block.evidence().clone(),
    }
}

/// C# 本地 `Sunk`，返回 (Loop, Copy)。
fn sunk(
    statement: &StructuredStatement,
    captured: &HashSet<i32>,
) -> Option<(StructuredStatement, StructuredStatement)> {
    let StructuredStatement::While {
        condition,
        body,
        evidence,
    } = statement
    else {
        return None;
    };
    if !matches!(
        &condition.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    ) {
        return None;
    }
    if breaks(body) != 1 || has_jump(body) {
        return None;
    }
    let StructuredStatement::Block {
        statements: items, ..
    } = &**body
    else {
        return None;
    };
    let mut at = 0usize;
    while at < items.len() && is_pure_definition(&items[at]) {
        at += 1;
    }
    let mut sunk_at = at;
    if at >= 1 && at < items.len() {
        if let StructuredStatement::If {
            condition: direct,
            then,
            otherwise,
            ..
        } = &items[at]
            && otherwise.is_none()
            && is_break_only(then)
        {
            for candidate in (0..at).rev() {
                let Some(defined) = (if let StructuredStatement::Semantic { statement: sem, .. } =
                    &items[candidate]
                    && let SemanticStatementKind::Assign { target, .. } = &sem.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    Some(*id)
                } else {
                    None
                }) else {
                    continue;
                };
                let StructuredStatement::Semantic {
                    statement: moved, ..
                } = &items[candidate]
                else {
                    continue;
                };
                if reads(direct, defined) {
                    continue;
                }
                let touched: HashSet<i32> = CoreWalk::all_statement(moved)
                    .iter()
                    .filter_map(|node| {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            Some(*id)
                        } else {
                            None
                        }
                    })
                    .collect();
                let crossed_ok = !items[candidate + 1..at].iter().any(|later| {
                    StructuredExpressionWalk::all(later)
                        .iter()
                        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == defined))
                        || (if let StructuredStatement::Semantic { statement: crossed, .. } = later {
                            written(crossed).iter().any(|id| touched.contains(id))
                        } else {
                            false
                        })
                });
                if crossed_ok {
                    sunk_at = candidate;
                    break;
                }
            }
        }
    }

    let test_at = if sunk_at == at { at + 1 } else { at };
    if test_at >= items.len() {
        return None;
    }
    let hoisted = &items[sunk_at];
    let StructuredStatement::Semantic {
        statement: hoisted_stmt,
        ..
    } = hoisted
    else {
        return None;
    };
    if !matches!(
        hoisted_stmt.kind,
        SemanticStatementKind::Assign { .. } | SemanticStatementKind::Expression { .. }
    ) {
        return None;
    }
    let StructuredStatement::If {
        condition: test,
        then: exit_then,
        otherwise: exit_else,
        ..
    } = &items[test_at]
    else {
        return None;
    };
    if exit_else.is_some() || !is_break_only(exit_then) {
        return None;
    }
    if !(is_register_value(test) || (is_pure_definition(hoisted) && is_memory_value(test))) {
        return None;
    }
    if !items[test_at + 1..]
        .iter()
        .any(|item| !is_register_step(item) && !is_pure_definition(item))
    {
        return None;
    }
    let written_set = written(hoisted_stmt);
    if written_set.iter().any(|id| captured.contains(id)) {
        return None;
    }
    if CoreWalk::all(Some(test))
        .iter()
        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if written_set.contains(id)))
    {
        return None;
    }
    // rest = items.RemoveAt(sunkAt).Insert(testAt, hoisted)：
    // RemoveAt 之后原 testAt 之后一位（sunkAt 之前时），插入点按 C# ImmutableArray.Insert 语义
    // 在移除后的数组 testAt 处插入——当 sunk_at<at 时 test_at==at，位置落在原出口测试之后。
    let mut rest: Vec<StructuredStatement> = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        if idx == sunk_at {
            continue;
        }
        rest.push(item.clone());
    }
    let insert_at = if sunk_at < test_at { test_at } else { test_at };
    let _ = insert_at;
    // C# `RemoveAt(sunkAt).Insert(testAt, hoisted)`：移除后下标 testAt 即原 testAt（已后移一位的元素前）。
    // 当 sunkAt<testAt 时这把 hoisted 放到原 exit 的后一位；当 sunkAt==testAt-1 时放到 exit 后。
    rest.insert(test_at.min(rest.len()), hoisted.clone());
    let new_body = StructuredStatement::Block {
        statements: Arc::from(rest),
        evidence: (**body).evidence().clone(),
    };
    let new_loop = StructuredStatement::While {
        condition: condition.clone(),
        body: Box::new(new_body),
        evidence: evidence.clone(),
    };
    Some((new_loop, hoisted.clone()))
}

fn is_break_only(block: &StructuredStatement) -> bool {
    matches!(block, StructuredStatement::Block { statements, .. } if statements.len() == 1 && matches!(statements[0], StructuredStatement::Break { .. }))
}

fn reads(expression: &SemanticExpression, local: i32) -> bool {
    CoreWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local))
}

/// S 写的局部：赋值目标，以及按引用交出去的局部。
fn written(statement: &SemanticStatement) -> HashSet<i32> {
    let mut written: HashSet<i32> = HashSet::new();
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
    {
        written.insert(*id);
    }
    for root in CoreWalk::roots(statement) {
        for node in CoreWalk::all(Some(&root)) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && StructuredLocalWrites::writes_statement(statement, *id)
            {
                written.insert(*id);
            }
        }
    }
    written
}

fn is_register_step(statement: &StructuredStatement) -> bool {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return false;
    };
    matches!(target.kind, SemanticExpressionKind::Local { .. }) && is_register_arithmetic(value)
}

fn is_register_arithmetic(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Unary { operator, operand } => {
            !matches!(operator.as_ref(), "as" | "unbox") && is_register_arithmetic(operand)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
            if let Some(by) = SemanticConstants::try_int64(right)
                && by != 0
                && by != -1
            {
                is_register_arithmetic(left)
            } else {
                false
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            is_register_arithmetic(left) && is_register_arithmetic(right)
        }
        _ => false,
    }
}

fn is_pure_definition(statement: &StructuredStatement) -> bool {
    let StructuredStatement::Semantic { statement, .. } = statement else {
        return false;
    };
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return false;
    };
    matches!(target.kind, SemanticExpressionKind::Local { .. }) && is_pure(value)
}

fn is_pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Local { .. }
        | SemanticExpressionKind::Parameter { .. } => true,
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            (KnownPureCalls::is_pure(expression) || KnownPureCalls::is_read_only(expression))
                && receiver.as_ref().is_none_or(|r| is_pure(r))
                && arguments.iter().all(is_pure)
        }
        SemanticExpressionKind::Field { receiver, .. } => {
            receiver.as_ref().is_none_or(|r| is_pure(r))
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            ..
        } => second.is_none() && is_pure(array) && is_pure(index),
        SemanticExpressionKind::Unary { operator, operand } => {
            !matches!(operator.as_ref(), "as" | "cast" | "unbox") && is_pure(operand)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") && is_pure(left) && is_pure(right)
        }
        _ => false,
    }
}

fn is_register_value(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. } => true,
        SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } if key.name.as_ref() == "Length" => {
            matches!(receiver.kind, SemanticExpressionKind::Local { .. })
                && ManagedArrayType::is_array(&receiver.ty)
        }
        SemanticExpressionKind::Unary { operator, operand }
            if !matches!(operator.as_ref(), "as" | "cast" | "unbox") =>
        {
            is_register_value(operand)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
            is_register_value(left) && is_register_value(right)
        }
        _ => false,
    }
}

fn is_memory_value(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. } => true,
        SemanticExpressionKind::Field { receiver: None, .. } => true,
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => {
            if let SemanticExpressionKind::Parameter { index, .. } = &receiver.kind {
                *index == -1
            } else {
                is_memory_value(receiver)
            }
        }
        SemanticExpressionKind::Unary { operator, operand }
            if !matches!(operator.as_ref(), "as" | "cast" | "unbox") =>
        {
            is_memory_value(operand)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
            is_memory_value(left) && is_memory_value(right)
        }
        _ => false,
    }
}

/// 体里本循环的 break（内层循环、switch 里的不算）。
fn breaks(statement: &StructuredStatement) -> i32 {
    match statement {
        StructuredStatement::Break { .. } => 1,
        StructuredStatement::Block { statements, .. } => statements.iter().map(breaks).sum(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            breaks(then)
                + otherwise
                    .as_ref()
                    .map(|otherwise| breaks(otherwise))
                    .unwrap_or(0)
        }
        StructuredStatement::Using { body, .. } => breaks(body),
        StructuredStatement::Try { body, handler, .. } => breaks(body) + breaks(handler),
        _ => 0,
    }
}

/// 标签 / goto：别处可能跳进来。
fn has_jump(statement: &StructuredStatement) -> bool {
    if matches!(
        statement,
        StructuredStatement::Label { .. } | StructuredStatement::Goto { .. }
    ) {
        return true;
    }
    if let StructuredStatement::Block { statements, .. } = statement {
        return statements.iter().any(has_jump);
    }
    let found = Cell::new(false);
    StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _scope| {
        if has_jump(child) {
            found.set(true);
        }
        child.clone()
    });
    found.get()
}
