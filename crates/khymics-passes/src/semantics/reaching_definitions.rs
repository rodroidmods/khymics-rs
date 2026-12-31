//! Port of `Khymics.Decompiler/Semantics/AccessPaths/ReachingDefinitions.cs`.
//!
//! 写多次的局部在某个使用点上的唯一到达定义。
//!
//! 构造走 `SemanticCfg::build`（含 `SemanticJumpTables` 跳转表边）与
//! `SemanticDefinitions::by_ref_arguments`（均已落地）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

fn local_key(expression: &SemanticExpression) -> Option<String> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(format!("l{id}")),
        SemanticExpressionKind::Parameter { index, .. } => Some(format!("p{index}")),
        _ => None,
    }
}

fn value_root_key(expr: Option<&SemanticExpression>) -> Option<String> {
    let mut current = expr?;
    loop {
        match &current.kind {
            SemanticExpressionKind::Field {
                receiver: Some(inner),
                ..
            } => current = inner,
            _ => break,
        }
    }
    match &current.kind {
        SemanticExpressionKind::Local { id, .. }
            if matches!(
                current.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::ManagedByRef { .. }
                    | TypeConstraint::Unknown { .. }
            ) =>
        {
            Some(format!("l{id}"))
        }
        SemanticExpressionKind::Parameter { index, .. }
            if matches!(
                current.ty,
                TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
            ) =>
        {
            Some(format!("p{index}"))
        }
        _ => None,
    }
}

/// 一条语句可能改写的全部局部/形参键。
fn written_keys(statement: &SemanticStatement, out: &mut Vec<String>) {
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
        if let Some(direct) = local_key(target) {
            out.push(direct);
        } else if let SemanticExpressionKind::Field { receiver, .. } = &target.kind
            && let Some(root) = value_root_key(receiver.as_deref())
        {
            out.push(root);
        }
    }
    for node in SemanticExpressionWalk::all_statement(statement) {
        match &node.kind {
            SemanticExpressionKind::AddressOf { target } => {
                if let Some(k) = local_key(target) {
                    out.push(k);
                } else if let SemanticExpressionKind::Field { receiver, .. } = &target.kind
                    && let Some(root) = value_root_key(receiver.as_deref())
                {
                    out.push(root);
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                parameter_types,
                ..
            } => {
                if let Some(recv) = receiver
                    && matches!(
                        recv.ty,
                        TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
                    )
                    && let Some(k) = value_root_key(Some(recv))
                {
                    out.push(k);
                }
                if !parameter_types.is_empty() {
                    for (i, arg) in arguments.iter().enumerate() {
                        if i < parameter_types.len()
                            && matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                        {
                            if let Some(k) = local_key(arg) {
                                out.push(k);
                            } else if let SemanticExpressionKind::Field { receiver, .. } = &arg.kind
                                && let Some(root) = value_root_key(receiver.as_deref())
                            {
                                out.push(root);
                            }
                        }
                    }
                }
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                if !parameter_types.is_empty() {
                    for (i, arg) in arguments.iter().enumerate() {
                        if i < parameter_types.len()
                            && matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                        {
                            if let Some(k) = local_key(arg) {
                                out.push(k);
                            } else if let SemanticExpressionKind::Field { receiver, .. } = &arg.kind
                                && let Some(root) = value_root_key(receiver.as_deref())
                            {
                                out.push(root);
                            }
                        }
                    }
                }
            }
            SemanticExpressionKind::Lambda { body, graph, .. } => {
                let stmts: Vec<SemanticStatement> = if let Some(g) = graph {
                    g.blocks
                        .iter()
                        .flat_map(|b| b.statements.iter().cloned())
                        .collect()
                } else {
                    body.iter().cloned().collect()
                };
                // C#: only straight-line Body counts (`!lambda.Body.IsDefaultOrEmpty`).
                if graph.is_none() {
                    for s in &stmts {
                        written_keys(s, out);
                    }
                }
            }
            _ => {}
        }
    }
}

fn by_ref_arguments(method: &SemanticMethod) -> HashSet<i32> {
    super::semantic_definitions::SemanticDefinitions::by_ref_arguments(method, None)
        .into_iter()
        .collect()
}

pub struct ReachingDefinitions {
    method: SemanticMethod,
    blocks: IndexMap<i32, SemanticBlock>,
    normal_predecessors: IndexMap<i32, Vec<i32>>,
    predecessors: IndexMap<i32, Vec<i32>>,
    successors: IndexMap<i32, Vec<i32>>,
    exception_targets: HashSet<i32>,
    assign_blocks: IndexMap<String, HashSet<i32>>,
    opaque: bool,
    by_ref: HashSet<i32>,
}

impl ReachingDefinitions {
    pub fn new(method: &SemanticMethod) -> Self {
        let by_ref = by_ref_arguments(method);
        let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut normal_predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut predecessors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut successors: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut assign_blocks: IndexMap<String, HashSet<i32>> = IndexMap::new();
        for block in &method.blocks {
            blocks.insert(block.id, block.clone());
            normal_predecessors.insert(block.id, Vec::new());
            predecessors.insert(block.id, Vec::new());
            successors.insert(block.id, Vec::new());
            for statement in block.statements.iter() {
                let mut keys = Vec::new();
                written_keys(statement, &mut keys);
                for key in keys {
                    assign_blocks.entry(key).or_default().insert(block.id);
                }
            }
        }
        let cfg = super::semantic_cfg::SemanticCfg::build(method, None);
        // 仅当存在未能经 SemanticCfg（含 JumpTableRegistry）解析出目标的 IndirectBranch 时才视为不可见 CFG。
        let opaque = method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
                && cfg.successors_of(block.id, false).is_empty()
        });
        let mut exception_targets: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            let mut seen: IndexSet<i32> = IndexSet::new();
            for target in cfg.successors_of(block.id, false).iter().copied() {
                if blocks.contains_key(&target) && seen.insert(target) {
                    normal_predecessors
                        .get_mut(&target)
                        .expect("block key")
                        .push(block.id);
                    predecessors
                        .get_mut(&target)
                        .expect("block key")
                        .push(block.id);
                    successors
                        .get_mut(&block.id)
                        .expect("block key")
                        .push(target);
                }
            }
            let mut seen_ex: IndexSet<i32> = IndexSet::new();
            for target in block.exception_successors.iter() {
                if blocks.contains_key(target) && seen_ex.insert(*target) {
                    exception_targets.insert(*target);
                    predecessors
                        .get_mut(target)
                        .expect("block key")
                        .push(block.id);
                    successors
                        .get_mut(&block.id)
                        .expect("block key")
                        .push(*target);
                }
            }
        }
        Self {
            method: method.clone(),
            blocks,
            normal_predecessors,
            predecessors,
            successors,
            exception_targets,
            assign_blocks,
            opaque,
            by_ref,
        }
    }

    pub fn try_resolve(&self, local: i32, use_site: (i32, i32)) -> Option<Arc<SemanticExpression>> {
        if self.by_ref.contains(&local) {
            return None;
        }
        let use_block = self.blocks.get(&use_site.0)?;
        let site = self.find_site(local, use_site, use_block)?;
        let SemanticStatementKind::Assign { value: defined, .. } =
            &self.blocks[&site.0].statements[site.1 as usize].kind
        else {
            return None;
        };
        // 有未解析的间接分支时前驱不完整，只信同块里定义在前、使用在后的直线情形。
        if self.opaque && site.0 != use_site.0 {
            return None;
        }
        let leaves: HashSet<String> = SemanticExpressionWalk::all(Some(defined))
            .iter()
            .filter_map(|e| local_key(e))
            .collect();
        if leaves.contains(&format!("l{local}")) || !self.transparent(site, use_site, &leaves) {
            return None;
        }
        Some(defined.clone())
    }

    fn find_site(
        &self,
        local: i32,
        use_site: (i32, i32),
        use_block: &SemanticBlock,
    ) -> Option<(i32, i32)> {
        let before = Self::last_assign(
            use_block,
            local,
            use_site.1.min(use_block.statements.len() as i32),
        );
        if before >= 0 {
            return Some((use_site.0, before));
        }
        if self.opaque
            || use_site.0 == self.method.entry_block_id
            || self.exception_targets.contains(&use_site.0)
        {
            return None;
        }
        let mut found: Option<(i32, i32)> = None;
        let mut visited: HashSet<i32> = HashSet::new();
        let mut work: Vec<i32> = self.normal_predecessors[&use_site.0].clone();
        while let Some(id) = work.pop() {
            if !visited.insert(id) {
                continue;
            }
            let block = &self.blocks[&id];
            let last = Self::last_assign(block, local, block.statements.len() as i32);
            if last >= 0 {
                if let Some(seen) = found
                    && seen != (id, last)
                {
                    return None;
                }
                found = Some((id, last));
                continue;
            }
            if id == self.method.entry_block_id || self.exception_targets.contains(&id) {
                return None;
            }
            for p in &self.normal_predecessors[&id] {
                work.push(*p);
            }
        }
        found
    }

    /// 从定义到使用的所有路径（不再穿过定义块）上，`leaves` 都没被重新赋值。
    fn transparent(
        &self,
        site: (i32, i32),
        use_site: (i32, i32),
        leaves: &HashSet<String>,
    ) -> bool {
        let def_block = &self.blocks[&site.0];
        let use_block = &self.blocks[&use_site.0];
        if site.0 == use_site.0 {
            return site.1 < use_site.1 && Self::clean(use_block, site.1 + 1, use_site.1, leaves);
        }
        if !Self::clean(
            def_block,
            site.1 + 1,
            def_block.statements.len() as i32,
            leaves,
        ) || !Self::clean(use_block, 0, use_site.1, leaves)
        {
            return false;
        }
        let use_block_dirty_after = !Self::clean(
            use_block,
            use_site.1,
            use_block.statements.len() as i32,
            leaves,
        );
        let mut dirty_blocks: Option<HashSet<i32>> = None;
        for leaf in leaves {
            let Some(blocks) = self.assign_blocks.get(leaf) else {
                continue;
            };
            for id in blocks {
                if *id == site.0 || (*id == use_site.0 && !use_block_dirty_after) {
                    continue;
                }
                dirty_blocks.get_or_insert_with(HashSet::new).insert(*id);
            }
        }
        let Some(dirty_blocks) = dirty_blocks else {
            return true;
        };
        let back = Self::reach(
            &self.predecessors[&use_site.0].clone(),
            &self.predecessors,
            Some(site.0),
        );
        if !dirty_blocks.iter().any(|id| back.contains(id)) {
            return true;
        }
        let mut seen: HashSet<i32> = HashSet::new();
        let mut work: Vec<i32> = Vec::new();
        for next in &self.successors[&site.0] {
            if *next != site.0 && back.contains(next) && seen.insert(*next) {
                work.push(*next);
            }
        }
        while let Some(id) = work.pop() {
            if dirty_blocks.contains(&id) {
                return false;
            }
            for next in &self.successors[&id] {
                if *next != site.0 && back.contains(next) && seen.insert(*next) {
                    work.push(*next);
                }
            }
        }
        true
    }

    fn reach(start: &[i32], edges: &IndexMap<i32, Vec<i32>>, stop: Option<i32>) -> HashSet<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut work: Vec<i32> = start.to_vec();
        while let Some(id) = work.pop() {
            if Some(id) == stop || !seen.insert(id) {
                continue;
            }
            if let Some(nexts) = edges.get(&id) {
                work.extend(nexts.iter().copied());
            }
        }
        seen
    }

    fn clean(block: &SemanticBlock, from: i32, to: i32, leaves: &HashSet<String>) -> bool {
        let from = from.max(0);
        let to = to.min(block.statements.len() as i32);
        for index in from..to {
            let mut keys = Vec::new();
            written_keys(&block.statements[index as usize], &mut keys);
            if keys.iter().any(|k| leaves.contains(k)) {
                return false;
            }
        }
        true
    }

    fn last_assign(block: &SemanticBlock, local: i32, end: i32) -> i32 {
        for index in (0..end.min(block.statements.len() as i32)).rev() {
            if let SemanticStatementKind::Assign { target, .. } =
                &block.statements[index as usize].kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && *id == local
            {
                return index;
            }
        }
        -1
    }
}
