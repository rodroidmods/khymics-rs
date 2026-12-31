//! Port of `Khymics.Decompiler/Semantics/OverwrittenInitSinking.cs`.

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;

/// C# `{struct}Result`（`SemanticMethod Method, int Folded`）— 内部计数；公开 `apply` 保持既有签名。
pub struct OverwrittenInitSinkingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把「先写一个常量初值，成功路径再覆盖」沉到失败路径。
pub struct OverwrittenInitSinking;

impl OverwrittenInitSinking {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}

pub fn apply_result(method: SemanticMethod) -> OverwrittenInitSinkingResult {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let definitions = SemanticDefinitions::collect(&method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = 0i32;
    for block in &method.blocks {
        let current = rewritten
            .get(&block.id)
            .cloned()
            .unwrap_or_else(|| block.clone());
        if let Some((next, fail)) = try_sink(&current, &blocks, &definitions) {
            rewritten.insert(next.id, next);
            rewritten.insert(fail.id, fail);
            folded += 1;
        }
    }
    if folded == 0 {
        OverwrittenInitSinkingResult { method, folded: 0 }
    } else {
        OverwrittenInitSinkingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

fn try_sink(
    block: &SemanticBlock,
    blocks: &IndexMap<i32, SemanticBlock>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<(SemanticBlock, SemanticBlock)> {
    for index in 0..block.statements.len() {
        let statement = &block.statements[index];
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        if !is_init(value, definitions) {
            continue;
        }
        let rest = &block.statements[index + 1..];
        if reads_target(rest, target) {
            continue;
        }
        let Some((true_block, false_block)) = try_branch_after(block, index, target, blocks) else {
            continue;
        };
        let Some((fail_id, success_id)) = try_classify(true_block, false_block, target, blocks)
        else {
            continue;
        };
        if fail_id == success_id {
            continue;
        }
        let Some(fail_block) = blocks.get(&fail_id) else {
            continue;
        };
        let init = peel_init(value, definitions);
        let mut remaining: Vec<_> = block.statements.to_vec();
        remaining.remove(index);
        let next = SemanticBlock::with_exception_successors(
            block.id,
            remaining,
            block.exception_successors.clone(),
        );
        let mut fail_statements: Vec<_> = vec![khymics_core::ir::SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: target.clone(),
                value: init,
            },
            evidence: statement.evidence.clone(),
        }];
        fail_statements.extend(fail_block.statements.iter().cloned());
        let fail = SemanticBlock::with_exception_successors(
            fail_block.id,
            fail_statements,
            fail_block.exception_successors.clone(),
        );
        return Some((next, fail));
    }
    None
}

fn try_branch_after(
    block: &SemanticBlock,
    assign_index: usize,
    target: &Arc<SemanticExpression>,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> Option<(i32, i32)> {
    let rest = &block.statements[assign_index + 1..];
    if rest.is_empty() {
        return None;
    }
    let last = &rest[rest.len() - 1];
    if let SemanticStatementKind::ConditionalBranch {
        true_block,
        false_block,
        ..
    } = &last.kind
        && !reads_target(&rest[..rest.len() - 1], target)
    {
        return Some((*true_block, *false_block));
    }
    let SemanticStatementKind::Branch { target_block } = &last.kind else {
        return None;
    };
    if rest[..rest.len() - 1].iter().any(|s| {
        matches!(s.kind, SemanticStatementKind::ConditionalBranch { .. }) || reads(s, target)
    }) {
        return None;
    }
    let mut seen: HashSet<i32> = HashSet::from([block.id]);
    let mut current = *target_block;
    while seen.insert(current) {
        let next = blocks.get(&current)?;
        if let Some(last) = next.statements.last()
            && let SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            } = &last.kind
            && !reads_target(&next.statements[..next.statements.len() - 1], target)
        {
            return Some((*true_block, *false_block));
        }
        if next.statements.len() == 1
            && let SemanticStatementKind::Branch {
                target_block: tramp,
            } = &next.statements[0].kind
        {
            current = *tramp;
            continue;
        }
        return None;
    }
    None
}

fn try_classify(
    true_block: i32,
    false_block: i32,
    target: &Arc<SemanticExpression>,
    blocks: &IndexMap<i32, SemanticBlock>,
) -> Option<(i32, i32)> {
    let mut results: IndexMap<i32, bool> = IndexMap::new();
    if !walk(
        true_block,
        false,
        target,
        blocks,
        &mut results,
        &mut HashSet::new(),
    ) || !walk(
        false_block,
        false,
        target,
        blocks,
        &mut results,
        &mut HashSet::new(),
    ) {
        return None;
    }
    let fails: Vec<i32> = results
        .iter()
        .filter_map(|(id, overwritten)| (!overwritten).then_some(*id))
        .collect();
    let successes: Vec<i32> = results
        .iter()
        .filter_map(|(id, overwritten)| (*overwritten).then_some(*id))
        .collect();
    if fails.len() != 1 || successes.is_empty() || fails.iter().any(|f| successes.contains(f)) {
        return None;
    }
    Some((fails[0], successes[0]))
}

fn walk(
    block_id: i32,
    overwritten: bool,
    target: &Arc<SemanticExpression>,
    blocks: &IndexMap<i32, SemanticBlock>,
    results: &mut IndexMap<i32, bool>,
    seen: &mut HashSet<(i32, bool)>,
) -> bool {
    if !seen.insert((block_id, overwritten)) {
        return seen.contains(&(block_id, overwritten));
    }
    let Some(block) = blocks.get(&block_id) else {
        return false;
    };
    let mut overwritten = overwritten;
    for statement in block.statements.iter() {
        if !overwritten && reads(statement, target) {
            return false;
        }
        if writes(statement, target) {
            overwritten = true;
        }
        match &statement.kind {
            SemanticStatementKind::Return { .. } => return record(block_id, overwritten, results),
            SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            } => {
                return walk(*true_block, overwritten, target, blocks, results, seen)
                    && walk(*false_block, overwritten, target, blocks, results, seen);
            }
            SemanticStatementKind::Branch { target_block } => {
                return walk(*target_block, overwritten, target, blocks, results, seen);
            }
            SemanticStatementKind::IndirectBranch { .. } => return false,
            _ => {}
        }
    }
    true
}

fn record(block_id: i32, overwritten: bool, results: &mut IndexMap<i32, bool>) -> bool {
    match results.get(&block_id) {
        Some(existing) => *existing == overwritten,
        None => {
            results.insert(block_id, overwritten);
            true
        }
    }
}

fn reads_target(
    statements: &[khymics_core::ir::SemanticStatement],
    target: &Arc<SemanticExpression>,
) -> bool {
    statements.iter().any(|s| reads(s, target))
}

fn reads(
    statement: &khymics_core::ir::SemanticStatement,
    target: &Arc<SemanticExpression>,
) -> bool {
    match &statement.kind {
        SemanticStatementKind::Assign {
            target: assign_target,
            value,
        } => {
            mentions(value, target)
                || (!matches!(
                    assign_target.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) && mentions(assign_target, target))
        }
        _ => SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| same_target(item, target)),
    }
}

fn writes(
    statement: &khymics_core::ir::SemanticStatement,
    target: &Arc<SemanticExpression>,
) -> bool {
    matches!(&statement.kind, SemanticStatementKind::Assign { target: t, .. } if same_target(t, target))
}

fn mentions(expression: &SemanticExpression, target: &Arc<SemanticExpression>) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|item| same_target(item, target))
}

fn same_target(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        _ => false,
    }
}

fn is_init(
    expression: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> bool {
    let current = peel_init(&Arc::new(expression.clone()), definitions);
    // 常量 0（各种整数/浮点/bool 形态）或静态零字段。
    let zero_const = matches!(&current.kind, SemanticExpressionKind::Constant { value, .. }
        if matches!(value, ConstValue::Bool(false))
            || SemanticConstants::try_int64(&current) == Some(0)
            || matches!(value, ConstValue::F32(v) if *v == 0.0)
            || matches!(value, ConstValue::F64(v) if *v == 0.0));
    zero_const
        || matches!(&current.kind, SemanticExpressionKind::Field { key, is_static: true, .. }
            if matches!(key.name.as_ref(), "zero" | "zeroVector" | "Zero"))
}

fn peel_init(
    expression: &Arc<SemanticExpression>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    let mut seen: HashSet<i32> = HashSet::new();
    while let SemanticExpressionKind::Local { id, .. } = &current.kind {
        if !seen.insert(*id) {
            break;
        }
        let Some(definition) = definitions.get(id) else {
            break;
        };
        current = definition.clone();
    }
    current
}
