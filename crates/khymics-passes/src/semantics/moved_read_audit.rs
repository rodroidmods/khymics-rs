//! Port of `Khymics.Decompiler/Semantics/MovedReadAudit.cs`.
//! 诊断：每趟之后查「读内存的节点被抄进别的语句、原位置与新位置之间隔着可能写那块内存的语句」。
//! NOTE(port): C# 引用相等换成 `Arc` 指针身份（同一活方法分配内的节点）；
//! 跨趟若某趟整树克隆则身份断裂、该节点认不出（漏报不误报）。诊断文本用
//! `Debug` 近似 `SemanticDump`（未移植）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::semantic_forwarding::SemanticForwarding;
use super::semantic_reachability::SemanticReachability;

type Pos = (i32, i32);

fn ptr_of(expression: &Arc<SemanticExpression>) -> usize {
    Arc::as_ptr(expression) as *const _ as usize
}

fn stmt_ptr(statement: &SemanticStatement) -> usize {
    statement as *const SemanticStatement as usize
}

/// 诊断（`IL2CPP_TRACE_MOVEDREADS=1`）：读节点被搬进别处且中间隔着写。
pub struct MovedReadAudit {
    verbose: bool,
    before: Option<SemanticMethod>,
    reads_before: HashMap<usize, Vec<Pos>>,
    nodes_before: HashMap<usize, Pos>,
    statements_before: HashMap<usize, Pos>,
    assignments_before: HashMap<i32, Pos>,
}

impl MovedReadAudit {
    pub fn new() -> Self {
        Self {
            verbose: crate::cached_env!("IL2CPP_TRACE_MOVEDREADS_VERBOSE") == Some("1"),
            before: None,
            reads_before: HashMap::new(),
            nodes_before: HashMap::new(),
            statements_before: HashMap::new(),
            assignments_before: HashMap::new(),
        }
    }

    pub fn is_verbose(&self) -> bool {
        self.verbose
    }

    pub fn check(&mut self, stage: &str, current: &SemanticMethod) -> Vec<String> {
        let mut findings: Vec<String> = Vec::new();
        if let Some(before) = &self.before {
            let old_blocks: HashMap<i32, &SemanticBlock> =
                before.blocks.iter().map(|b| (b.id, b)).collect();
            for block in &current.blocks {
                for (index, statement) in block.statements.iter().enumerate() {
                    if self.statements_before.contains_key(&stmt_ptr(statement)) {
                        continue;
                    }
                    let mut seen: HashSet<usize> = HashSet::new();
                    for node in read_nodes(statement) {
                        let key = ptr_of(&node);
                        if !seen.insert(key) {
                            continue;
                        }
                        let at = self.old_position(statement, &node, block, index as i32);
                        let Some(origins) = self.reads_before.get(&key) else {
                            continue;
                        };
                        let verbose_skip = at.is_none() || origins.contains(&at.unwrap());
                        if verbose_skip {
                            if self.verbose {
                                eprintln!(
                                    "[movedread?] stage={} read={} now=B{}:{} from={} at={}",
                                    stage,
                                    short(&format!("{:?}", node.kind)),
                                    block.id,
                                    index,
                                    origins
                                        .iter()
                                        .map(|o| format!("B{}:{}", o.0, o.1))
                                        .collect::<Vec<_>>()
                                        .join(","),
                                    at.map(|a| format!("B{}:{}", a.0, a.1))
                                        .unwrap_or_else(|| "-".to_string()),
                                );
                            }
                            continue;
                        }
                        let at = at.expect("checked");
                        let mut write: Option<String> = None;
                        let mut all_found = true;
                        for from in origins.iter() {
                            match intervening_write(&old_blocks, *from, at, &node) {
                                Some(found) => {
                                    if write.is_none() {
                                        write = Some(found);
                                    }
                                }
                                None => {
                                    all_found = false;
                                    break;
                                }
                            }
                        }
                        if all_found && let Some(write) = write {
                            findings.push(format!(
                                "[movedread] {}::{} stage={} read={} from={} to=B{}:{} now=B{}:{} past={}",
                                current.method.declaring_type.full_name(),
                                current.method.name,
                                stage,
                                short(&format!("{:?}", node.kind)),
                                origins
                                    .iter()
                                    .map(|o| format!("B{}:{}", o.0, o.1))
                                    .collect::<Vec<_>>()
                                    .join(","),
                                at.0,
                                at.1,
                                block.id,
                                index,
                                short(&write),
                            ));
                        }
                    }
                }
            }
        }
        let (reads, nodes, statements) = index_method(current);
        self.reads_before = reads;
        self.nodes_before = nodes;
        self.statements_before = statements;
        self.assignments_before = HashMap::new();
        for block in &current.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    let entry = self
                        .assignments_before
                        .entry(*id)
                        .or_insert((block.id, index as i32));
                    if *entry != (block.id, index as i32) {
                        *entry = (-1, -1);
                    }
                }
            }
        }
        self.before = Some(current.clone());
        findings
    }

    fn old_position(
        &self,
        statement: &SemanticStatement,
        moved: &Arc<SemanticExpression>,
        block: &SemanticBlock,
        index: i32,
    ) -> Option<Pos> {
        let mut excluded: HashSet<usize> = HashSet::new();
        for root in SemanticExpressionWalk::roots(statement) {
            mark_ancestors(&root, ptr_of(moved), &mut excluded);
        }
        for inner in SemanticExpressionWalk::all(Some(moved)) {
            excluded.insert(ptr_of(&inner));
        }
        let mut votes: HashMap<Pos, i32> = HashMap::new();
        for node in SemanticExpressionWalk::all_statement(statement) {
            let key = ptr_of(&node);
            if excluded.contains(&key)
                || matches!(node.kind, SemanticExpressionKind::Constant { .. })
            {
                continue;
            }
            let Some(position) = self.nodes_before.get(&key) else {
                continue;
            };
            if position.0 < 0 {
                continue;
            }
            let weight = if matches!(
                node.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                1
            } else {
                4
            };
            *votes.entry(*position).or_insert(0) += weight;
        }
        if !votes.is_empty() {
            return votes
                .into_iter()
                .max_by_key(|(_, weight)| *weight)
                .map(|(pos, _)| pos);
        }
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && let Some(assigned) = self.assignments_before.get(id)
            && assigned.0 >= 0
        {
            return Some(*assigned);
        }
        if let Some(before) = &self.before
            && let Some(same) = before.blocks.iter().find(|b| b.id == block.id)
            && same.statements.len() == block.statements.len()
        {
            return Some((block.id, index));
        }
        for earlier in (0..index).rev() {
            let stmt = &block.statements[earlier as usize];
            if let Some(anchor) = self.statements_before.get(&stmt_ptr(stmt)) {
                return (anchor.0 == block.id).then_some((anchor.0, anchor.1 + 1));
            }
        }
        None
    }
}

impl Default for MovedReadAudit {
    fn default() -> Self {
        Self::new()
    }
}

fn mark_ancestors(
    node: &Arc<SemanticExpression>,
    target: usize,
    marked: &mut HashSet<usize>,
) -> bool {
    if ptr_of(node) == target {
        return true;
    }
    let mut contains = false;
    for child in SemanticExpressionWalk::children(node) {
        contains |= mark_ancestors(&child, target, marked);
    }
    if contains {
        marked.insert(ptr_of(node));
    }
    contains
}

fn index_method(
    method: &SemanticMethod,
) -> (
    HashMap<usize, Vec<Pos>>,
    HashMap<usize, Pos>,
    HashMap<usize, Pos>,
) {
    let mut reads: HashMap<usize, Vec<Pos>> = HashMap::new();
    let mut nodes: HashMap<usize, Pos> = HashMap::new();
    let mut statements: HashMap<usize, Pos> = HashMap::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let pos = (block.id, index as i32);
            statements.entry(stmt_ptr(statement)).or_insert(pos);
            for node in SemanticExpressionWalk::all_statement(statement) {
                let key = ptr_of(&node);
                match nodes.get(&key) {
                    None => {
                        nodes.insert(key, pos);
                    }
                    Some(existing) if *existing != pos => {
                        nodes.insert(key, (-1, -1));
                    }
                    _ => {}
                }
            }
            for node in read_nodes(statement) {
                let entry = reads.entry(ptr_of(&node)).or_default();
                if !entry.contains(&pos) {
                    entry.push(pos);
                }
            }
        }
    }
    (reads, nodes, statements)
}

fn read_nodes(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
    // 赋值目标本身是写，不算读（接收者/下标照样是读）：近似为全部节点
    // （目标根节点本身经 target 排除根局部时少见，诊断用途可接受）。
    SemanticExpressionWalk::all_statement(statement)
        .into_iter()
        .filter(|node| SemanticForwarding::is_memory_read(node))
        .collect()
}

fn local_root(expression: &SemanticExpression) -> Option<i32> {
    let mut current: &SemanticExpression = expression;
    loop {
        match &current.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if !matches!(current.ty, TypeConstraint::Unknown { .. }) => {
                current = receiver;
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                current = receiver;
            }
            _ => break,
        }
    }
    match &current.kind {
        SemanticExpressionKind::Local { id, .. }
            if matches!(current.ty, TypeConstraint::ManagedValue { .. })
                && !std::ptr::eq(current, expression) =>
        {
            Some(*id)
        }
        _ => None,
    }
}

fn writes(statement: &SemanticStatement, local_root_id: Option<i32>) -> bool {
    if let Some(root) = local_root_id {
        return match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => *id == root,
                _ => local_root(target).is_some_and(|r| r == root),
            },
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .flat_map(|a| SemanticExpressionWalk::all(Some(&Arc::new(a.clone()))))
                .any(
                    |n| matches!(&n.kind, SemanticExpressionKind::Local { id, .. } if *id == root),
                ),
            _ => false,
        };
    }
    if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
        || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if !matches!(target.kind, SemanticExpressionKind::Local { .. }))
    {
        return true;
    }
    SemanticExpressionWalk::all_statement(statement)
        .iter()
        .any(|node| match &node.kind {
            SemanticExpressionKind::Call { .. } => {
                !super::inlined_accessors::InlinedAccessorPurity::is_pure_load(node)
                    && !super::inlined_accessors::InlinedAccessorPurity::is_pure_static_load(node)
            }
            SemanticExpressionKind::NewObject { .. } | SemanticExpressionKind::Await { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.as_ref().starts_with("call.")
            }
            _ => false,
        })
}

fn first_write(
    statements: &[SemanticStatement],
    low: i32,
    high: i32,
    root: Option<i32>,
) -> Option<String> {
    let low = low.max(0) as usize;
    let high = (high.max(0) as usize).min(statements.len());
    for index in low..high {
        if writes(&statements[index], root) {
            return Some(format!("{:?}", statements[index].kind));
        }
    }
    None
}

fn closure(start: i32, blocks: &HashMap<i32, &SemanticBlock>, successors: bool) -> HashSet<i32> {
    let mut seen: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = vec![start];
    while let Some(id) = pending.pop() {
        let nexts: Vec<i32> = if successors {
            blocks
                .get(&id)
                .map(|b| SemanticReachability::successors(b))
                .unwrap_or_default()
        } else {
            blocks
                .values()
                .filter(|b| SemanticReachability::successors(b).contains(&id))
                .map(|b| b.id)
                .collect()
        };
        for next in nexts {
            if blocks.contains_key(&next) && seen.insert(next) {
                pending.push(next);
            }
        }
    }
    seen
}

fn between(
    blocks: &HashMap<i32, &SemanticBlock>,
    start: i32,
    start_index: i32,
    end: i32,
    end_index: i32,
    root: Option<i32>,
) -> Option<String> {
    let start_block = blocks.get(&start)?;
    if let Some(tail) = first_write(&start_block.statements, start_index, i32::MAX, root) {
        return Some(tail);
    }
    let forward = closure(start, blocks, true);
    let backward = closure(end, blocks, false);
    for id in forward.iter().filter(|id| backward.contains(id)) {
        if let Some(block) = blocks.get(id)
            && let Some(inside) = first_write(&block.statements, 0, i32::MAX, root)
        {
            return Some(inside);
        }
    }
    let end_block = blocks.get(&end)?;
    first_write(&end_block.statements, 0, end_index, root)
}

fn intervening_write(
    blocks: &HashMap<i32, &SemanticBlock>,
    from: Pos,
    to: Pos,
    read: &Arc<SemanticExpression>,
) -> Option<String> {
    if !blocks.contains_key(&from.0) || !blocks.contains_key(&to.0) {
        return None;
    }
    let root = local_root(read);
    if from.0 == to.0 {
        let block = blocks[&from.0];
        let (low, high) = if from.1 < to.1 {
            (from.1 + 1, to.1)
        } else {
            (to.1, from.1)
        };
        return first_write(&block.statements, low, high, root);
    }
    let forward = closure(from.0, blocks, true);
    if forward.contains(&to.0) {
        return between(blocks, from.0, from.1 + 1, to.0, to.1, root);
    }
    let backward = closure(to.0, blocks, true);
    if backward.contains(&from.0) {
        return between(blocks, to.0, to.1, from.0, from.1, root);
    }
    None
}

fn short(text: &str) -> String {
    if text.chars().count() <= 140 {
        text.to_string()
    } else {
        let clipped: String = text.chars().take(140).collect();
        format!("{clipped}…")
    }
}
