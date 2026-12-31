//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.Sink.cs`.
//!
//! 游标表由 `ArrayAddressing::collect_byte_cursors`（F2 已落地）填充；其
//! `ArrayByteCursor`（`array: Option<SemanticExpression>`）与 F8
//! `RuntimeStructureQueries::ArrayByteCursor`（`array: Option<Arc<…>>`）是两颗
//! 同名结构，填充时逐字段转换（`array` 包 `Arc::new`）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::AddressEvaluator;

impl AccessPathFolding {
    /// clang 尾合并：两条路各算一个地址，汇合块里只剩一次 `t = load(L)`，L 是写多次的局部。
    /// 每条前驱里 L 的定义都解得出托管左值时，把读提到各前驱末尾，汇合块里的读删掉。
    pub(crate) fn sink_merged_loads(
        method: SemanticMethod,
        resolver: &mut AccessPathResolver,
        folded: &mut i32,
    ) -> SemanticMethod {
        if method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
        }) {
            return method;
        }
        let facts = Arc::new(AccessPathFacts::new(&method, None));
        let mut evaluator = AddressEvaluator::new(facts.clone());
        let cursors: IndexMap<i32, super::access_path_folding_sink_resolve::ArrayByteCursor> =
            super::array_addressing::ArrayAddressing::collect_byte_cursors(&method)
                .into_iter()
                .map(|(id, c)| {
                    (
                        id,
                        super::runtime_structure_queries::ArrayByteCursor {
                            index_id: c.index_id,
                            stride: c.stride,
                            origin: c.origin,
                            array: c.array.map(Arc::new),
                        },
                    )
                })
                .collect();
        let mut blocks: IndexMap<i32, SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b.clone())).collect();
        let (predecessors, exceptional) = Self::predecessors(&method);
        let mut changed = false;
        for join in method.blocks.clone() {
            if join.id == method.entry_block_id
                || exceptional.contains(&join.id)
                || !predecessors.contains_key(&join.id)
            {
                continue;
            }
            let preds = predecessors[&join.id].clone();
            if preds.contains(&join.id) {
                continue;
            }
            let Some(found) = Self::find_merged_load(&blocks[&join.id], &facts) else {
                continue;
            };
            let (index, target, load, address) = found;
            let Some(offset) = Self::load_offset(&load) else {
                continue;
            };
            let mut inserts: IndexMap<i32, SemanticStatement> = IndexMap::new();
            let mut ok = true;
            for pred_id in &preds {
                let extra = vec![Self::local_key(&target)];
                let Some(lvalue) = Self::resolve_at_predecessor_end(
                    &blocks[pred_id].clone(),
                    &blocks[&join.id].clone(),
                    &address,
                    offset,
                    &load_ty(&load),
                    load_access_width(&load),
                    load.evidence.clone(),
                    &extra,
                    local_id(&target),
                    &mut evaluator,
                    resolver,
                    &cursors,
                ) else {
                    inserts.clear();
                    ok = false;
                    break;
                };
                inserts.insert(
                    *pred_id,
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: lvalue,
                        },
                        evidence: load.evidence.clone(),
                    },
                );
            }
            if !ok || inserts.len() != preds.len() {
                continue;
            }
            for (pred_id, assign) in &inserts {
                let pred = blocks[pred_id].clone();
                let mut stmts: Vec<SemanticStatement> = pred.statements.to_vec();
                let at = stmts.len().saturating_sub(1);
                stmts.insert(at, assign.clone());
                blocks.insert(
                    *pred_id,
                    SemanticBlock {
                        id: pred.id,
                        statements: stmts.into(),
                        exception_successors: pred.exception_successors.clone(),
                    },
                );
            }
            let current = blocks[&join.id].clone();
            let mut stmts: Vec<SemanticStatement> = current.statements.to_vec();
            stmts.remove(index as usize);
            blocks.insert(
                join.id,
                SemanticBlock {
                    id: current.id,
                    statements: stmts.into(),
                    exception_successors: current.exception_successors.clone(),
                },
            );
            *folded += 1;
            changed = true;
        }
        if changed {
            Self::with_blocks(
                &method,
                method
                    .blocks
                    .iter()
                    .map(|b| blocks[&b.id].clone())
                    .collect(),
            )
        } else {
            method
        }
    }

    pub(crate) fn find_merged_load(
        block: &SemanticBlock,
        facts: &AccessPathFacts,
    ) -> Option<(
        i32,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
    )> {
        for (index, statement) in block.statements.iter().enumerate() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { .. } = &target.kind
                && let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                && name.as_ref() == "load.unknown"
                && !arguments.is_empty()
                && arguments.len() <= 2
                && let SemanticExpressionKind::Local { id: address_id, .. } = &arguments[0].kind
                && facts.assign_count(*address_id) >= 2
                && local_id(target) != *address_id
                && block
                    .statements
                    .iter()
                    .take(index)
                    .all(|prior| Self::is_quiet_local_assign(prior, local_id(target), *address_id))
            {
                return Some((
                    index as i32,
                    target.clone(),
                    value.clone(),
                    Arc::new(arguments[0].clone()),
                ));
            }
            if !Self::is_quiet_local_assign(statement, -1, -1) {
                break;
            }
        }
        None
    }

    /// 纯局部赋值：目标是普通值/引用局部（非 ManagedByRef）、值里没有调用 / intrinsic / 访存 / 分配 / 除零运算。
    pub(crate) fn is_quiet_local_assign(statement: &SemanticStatement, a: i32, b: i32) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return false;
        };
        if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) {
            return false;
        }
        if *id == a || *id == b {
            return false;
        }
        if !Self::is_relocatable(value) {
            return false;
        }
        !SemanticExpressionWalk::all(Some(value)).iter().any(|item| {
            matches!(&item.kind, SemanticExpressionKind::Local { id: rid, .. } if *rid == a || *rid == b)
        })
    }

    pub(crate) fn is_relocatable(value: &Arc<SemanticExpression>) -> bool {
        !SemanticExpressionWalk::all(Some(value))
            .iter()
            .any(|item| match &item.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Unknown { .. }
                | SemanticExpressionKind::Dereference { .. }
                | SemanticExpressionKind::StackAlloc { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => {
                    matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => !matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
                ),
                _ => false,
            })
    }

    pub(crate) fn local_key(expression: &SemanticExpression) -> Option<String> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(format!("l{id}")),
            SemanticExpressionKind::Parameter { index, .. } => Some(format!("p{index}")),
            _ => None,
        }
    }

    pub(crate) fn predecessors(method: &SemanticMethod) -> (IndexMap<i32, Vec<i32>>, HashSet<i32>) {
        let mut result: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut exceptional: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            let mut targets: Vec<i32> = Vec::new();
            if let Some(last) = block.statements.last() {
                match &last.kind {
                    SemanticStatementKind::Branch { target_block } => {
                        targets.push(*target_block);
                    }
                    SemanticStatementKind::ConditionalBranch {
                        true_block,
                        false_block,
                        ..
                    } => {
                        targets.push(*true_block);
                        targets.push(*false_block);
                    }
                    _ => {}
                }
            }
            let mut seen: IndexSet<i32> = IndexSet::new();
            for target in targets {
                if seen.insert(target) {
                    result.entry(target).or_default().push(block.id);
                }
            }
            exceptional.extend(block.exception_successors.iter().copied());
        }
        (result, exceptional)
    }
}

pub(crate) fn local_id(expression: &Arc<SemanticExpression>) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

pub(crate) fn load_ty(load: &Arc<SemanticExpression>) -> TypeConstraint {
    load.ty.clone()
}

pub(crate) fn load_access_width(load: &Arc<SemanticExpression>) -> i32 {
    match &load.kind {
        SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } => *access_width,
        _ => 0,
    }
}
