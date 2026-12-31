//! Port of `Khymics.Decompiler/Structuring/ThreadedEdgeRejoining.cs` (568 lines):
//! 撤销 clang 的跳转穿线（jump threading）。
//!
//! NOTE(port): C# `Trace` 为进程静态初始化时读一次的环境开关；此处每次调用现读
//! （行为等价，除非运行中改环境变量）。`Facts` 的递归 DFS 以显式递归函数承接
//! （深度由块图决定，与 C# 递归同形）。`Retarget` 对 Branch 无条件改目标，与 C# 一致。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use crate::semantics::semantic_reachability::SemanticReachability;
use crate::semantics::semantic_variable_writes::SemanticVariableWrites;

use super::flow_equivalence::FlowEquivalence;

/// C# `ThreadedEdgeRejoining`（internal static）。
pub struct ThreadedEdgeRejoining;

/// C# `Rewrite` 私有记录。
struct Rewrite {
    join: i32,
    test: i32,
    sources: Vec<i32>,
}

/// C# 原子：条件表达式 + 它读的局部 / 形参集合。
struct Atom {
    condition: Arc<SemanticExpression>,
    locals: HashSet<i32>,
    parameters: HashSet<i32>,
}

impl ThreadedEdgeRejoining {
    /// C# `MaximumRounds`。
    const MAXIMUM_ROUNDS: i32 = 64;

    /// C# `Trace`（IL2CPP_TRACE_REJOIN=1）。
    fn trace() -> bool {
        crate::cached_env!("IL2CPP_TRACE_REJOIN") == Some("1")
    }

    /// C# `Apply`。
    pub fn apply(method: &SemanticMethod) -> SemanticMethod {
        let mut current = method.clone();
        for _round in 0..Self::MAXIMUM_ROUNDS {
            match Self::rejoin_once(&current) {
                Some(next) => current = next,
                None => break,
            }
        }
        current
    }

    /// C# `RejoinOnce`。
    fn rejoin_once(method: &SemanticMethod) -> Option<SemanticMethod> {
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        if !blocks.contains_key(&method.entry_block_id) {
            return None;
        }

        let mut atoms: Vec<Atom> = Vec::new();
        let mut tests: HashMap<i32, (i32, bool)> = HashMap::new();
        for block in method.blocks.iter() {
            if let Some(SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            }) = block.statements.last().map(|statement| &statement.kind)
                && true_block != false_block
                && let Some(atom) = Self::intern(&mut atoms, condition)
            {
                tests.insert(block.id, atom);
            }
        }

        if tests.len() < 2 {
            return None;
        }

        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        let mut exception_targets: HashSet<i32> = HashSet::new();
        for block in method.blocks.iter() {
            let mut seen: Vec<i32> = Vec::new();
            for successor in SemanticReachability::statement_successors(block) {
                if !seen.contains(&successor) {
                    seen.push(successor);
                }
            }
            for successor in seen {
                predecessors.entry(successor).or_default().push(block.id);
            }

            exception_targets.extend(block.exception_successors.iter().copied());
        }

        let exits = Self::facts(method, &blocks, &atoms, &tests);
        let (component_of, cyclic) = Self::components(method, &blocks);
        let mut used: HashSet<i32> = HashSet::new();
        let mut rewrites: Vec<Rewrite> = Vec::new();
        for join in method.blocks.iter() {
            if join.id == method.entry_block_id
                || exception_targets.contains(&join.id)
                || used.contains(&join.id)
            {
                continue;
            }
            let Some(incoming) = predecessors.get(&join.id).cloned() else {
                continue;
            };
            if incoming.len() < 2 {
                continue;
            }

            for test in incoming.iter().copied() {
                if used.contains(&test) {
                    continue;
                }
                let Some(tested) = tests.get(&test).copied() else {
                    continue;
                };
                let Some(branch) = blocks.get(&test).and_then(|block| {
                    match block.statements.last().map(|statement| &statement.kind) {
                        Some(kind @ SemanticStatementKind::ConditionalBranch { .. }) => Some(kind),
                        _ => None,
                    }
                }) else {
                    continue;
                };
                let SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } = branch
                else {
                    continue;
                };

                // T 走 X 需要条件取什么值：X 是真臂就要条件为真。条件 = Positive ? 原子 : !原子。
                let takes_join_when_true = *true_block == join.id;
                let needed = takes_join_when_true == tested.1;
                let other = if takes_join_when_true {
                    *false_block
                } else {
                    *true_block
                };
                let sources: Vec<i32> = incoming.iter().copied().filter(|id| *id != test).collect();
                // 测试块在环里时，接进来的边必须也从这个环里出发：从环外接到环中段的测试，测试就成了环的第二个入口，
                // 块图从可约变成不可约。
                let test_component = component_of.get(&test).copied();
                let cyclic_mismatch = match test_component {
                    Some(test_component_value) => {
                        cyclic.contains(&test_component_value)
                            && sources
                                .iter()
                                .any(|source| component_of.get(source).copied() != test_component)
                    }
                    None => false,
                };
                if sources.iter().any(|source| used.contains(source))
                    || !sources.iter().all(|source| {
                        Self::bypasses(&blocks[source], join.id, tested.0, needed, &exits, &tests)
                    })
                    || !sources
                        .iter()
                        .all(|source| Self::same_region(&blocks[source], &blocks[&test]))
                    || cyclic_mismatch
                    || Self::reaches(&blocks, &[join.id, other], &sources)
                {
                    continue;
                }

                rewrites.push(Rewrite {
                    join: join.id,
                    test,
                    sources: sources.clone(),
                });
                used.insert(join.id);
                used.insert(test);
                used.extend(sources.iter().copied());
                break;
            }
        }

        if rewrites.is_empty() {
            return None;
        }

        let trace_enabled = Self::trace();
        let mut next_id: i32 = method.blocks.iter().map(|block| block.id).max()? + 1;
        let mut rewritten: IndexMap<i32, SemanticBlock> = blocks.clone();
        for rewrite in rewrites.iter() {
            let join = rewrite.join;
            let test = rewrite.test;
            let block = rewritten.get(&test).expect("test block exists").clone();
            let mut target = test;
            if block.statements.len() > 1 {
                // 测试前面还有语句（上一段的收尾）：测试单独成块，绕过的边只接到测试上。
                target = next_id;
                next_id += 1;
                let last = block
                    .statements
                    .last()
                    .expect("block has statements")
                    .clone();
                rewritten.insert(
                    target,
                    SemanticBlock::with_exception_successors(
                        target,
                        Arc::from(vec![last.clone()]),
                        block.exception_successors.clone(),
                    ),
                );
                let mut trimmed: Vec<SemanticStatement> = block.statements
                    [..block.statements.len() - 1]
                    .iter()
                    .cloned()
                    .collect();
                trimmed.push(SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: target,
                    },
                    evidence: last.evidence.clone(),
                });
                rewritten.insert(
                    test,
                    SemanticBlock::with_exception_successors(
                        test,
                        Arc::from(trimmed),
                        block.exception_successors.clone(),
                    ),
                );
            }

            for source in rewrite.sources.iter().copied() {
                let origin = rewritten.get(&source).expect("source block exists").clone();
                let mut statements: Vec<SemanticStatement> =
                    origin.statements.iter().cloned().collect();
                let last_index = statements.len() - 1;
                let last = origin
                    .statements
                    .last()
                    .expect("source block has statements")
                    .clone();
                statements[last_index] = Self::retarget(&last, join, target);
                rewritten.insert(
                    source,
                    SemanticBlock::with_exception_successors(
                        source,
                        Arc::from(statements),
                        origin.exception_successors.clone(),
                    ),
                );
            }

            if trace_enabled {
                let source_list = rewrite
                    .sources
                    .iter()
                    .map(|id| format!("B{id}"))
                    .collect::<Vec<_>>()
                    .join(",");
                eprintln!(
                    "[rejoin] {} B{join}: {source_list} → B{target}（B{test} 的测试）",
                    method.method
                );
            }
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in method.blocks.iter() {
            result.add_block(rewritten.get(&block.id).expect("block rewritten").clone());
        }

        let mut added_ids: Vec<i32> = rewritten
            .keys()
            .copied()
            .filter(|id| !blocks.contains_key(id))
            .collect();
        added_ids.sort_unstable();
        for id in added_ids {
            result.add_block(rewritten.get(&id).expect("added block exists").clone());
        }

        result.diagnostics.extend_from(&method.diagnostics);

        Some(result)
    }

    /// C# `Intern`：只读局部 / 形参与常量的条件收成原子（与已有原子同形或互为反面就复用）。
    fn intern(atoms: &mut Vec<Atom>, condition: &Arc<SemanticExpression>) -> Option<(i32, bool)> {
        if !Self::is_variable_condition(condition) {
            return None;
        }

        for (index, atom) in atoms.iter().enumerate() {
            if let Some(positive) = FlowEquivalence::polarity(condition, &atom.condition) {
                return Some((index as i32, positive));
            }
        }

        let nodes = SemanticExpressionWalk::all(Some(condition));
        let mut locals: HashSet<i32> = HashSet::new();
        let mut parameters: HashSet<i32> = HashSet::new();
        for node in nodes.iter() {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    parameters.insert(*index);
                }
                _ => {}
            }
        }
        atoms.push(Atom {
            condition: condition.clone(),
            locals,
            parameters,
        });
        Some((atoms.len() as i32 - 1, true))
    }

    /// C# `IsVariableCondition`。
    fn is_variable_condition(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Unary { operand, .. } => Self::is_variable_condition(operand),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_variable_condition(left) && Self::is_variable_condition(right)
            }
            _ => false,
        }
    }

    /// C# `Facts`：每块出口处已定的原子取值（must 分析）。没收敛时全不信（返回空表）。
    fn facts(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
        atoms: &[Atom],
        tests: &HashMap<i32, (i32, bool)>,
    ) -> HashMap<i32, HashMap<i32, bool>> {
        fn visit(
            id: i32,
            blocks: &IndexMap<i32, SemanticBlock>,
            seen: &mut HashSet<i32>,
            order: &mut Vec<i32>,
        ) {
            if !seen.insert(id) {
                return;
            }
            let Some(block) = blocks.get(&id).cloned() else {
                return;
            };

            for successor in SemanticReachability::statement_successors(&block) {
                visit(successor, blocks, seen, order);
            }

            for successor in block.exception_successors.iter().copied() {
                visit(successor, blocks, seen, order);
            }

            order.push(id);
        }

        let mut order: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        visit(method.entry_block_id, blocks, &mut seen, &mut order);
        order.reverse();

        let mut incoming: HashMap<i32, Vec<(i32, bool)>> = HashMap::new();
        for id in order.iter().copied() {
            let block = &blocks[&id];
            let mut distinct: Vec<i32> = Vec::new();
            for successor in SemanticReachability::statement_successors(block) {
                if !distinct.contains(&successor) {
                    distinct.push(successor);
                }
            }
            for successor in distinct {
                incoming.entry(successor).or_default().push((id, false));
            }

            if !block.exception_successors.is_empty() {
                let mut distinct_exceptions: Vec<i32> = Vec::new();
                for successor in block.exception_successors.iter().copied() {
                    if !distinct_exceptions.contains(&successor) {
                        distinct_exceptions.push(successor);
                    }
                }
                for successor in distinct_exceptions {
                    incoming.entry(successor).or_default().push((id, true));
                }
            }
        }

        let mut exits: HashMap<i32, HashMap<i32, bool>> = HashMap::new();
        let mut changed = true;
        let mut pass = 0;
        while changed && pass < 32 {
            changed = false;
            pass += 1;
            for id in order.iter().copied() {
                let mut entry: Option<HashMap<i32, bool>> = if id == method.entry_block_id {
                    Some(HashMap::new())
                } else {
                    None
                };

                if let Some(sources) = incoming.get(&id).cloned() {
                    for (source, exceptional) in sources {
                        let Some(source_exit) = exits.get(&source).cloned() else {
                            continue;
                        };

                        let mut along = source_exit;
                        if !exceptional
                            && let Some(tested) = tests.get(&source).copied()
                            && let Some(block) = blocks.get(&source)
                            && let Some(SemanticStatementKind::ConditionalBranch {
                                true_block, ..
                            }) = block.statements.last().map(|statement| &statement.kind)
                        {
                            // 同一后继两条边都到不了这里（已排除 TrueBlock == FalseBlock）。
                            along.insert(tested.0, (*true_block == id) == tested.1);
                        }

                        entry = Some(match entry {
                            None => along,
                            Some(current) => Self::intersect(&current, &along),
                        });
                    }
                }

                let Some(entry_facts) = entry else {
                    continue;
                };

                let exit = Self::transfer(entry_facts, &blocks[&id], atoms);
                let previous_same = exits
                    .get(&id)
                    .is_some_and(|previous| Self::same(previous, &exit));
                if !previous_same {
                    exits.insert(id, exit);
                    changed = true;
                }
            }
        }

        // 没收敛的乐观解可能多算取值：一处都不信。
        if changed { HashMap::new() } else { exits }
    }

    /// C# `Transfer`。
    fn transfer(
        entry: HashMap<i32, bool>,
        block: &SemanticBlock,
        atoms: &[Atom],
    ) -> HashMap<i32, bool> {
        let mut facts = entry;
        for statement in block.statements.iter() {
            if facts.is_empty() {
                break;
            }

            if matches!(
                statement.kind,
                SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
            ) {
                continue;
            }

            let writes = SemanticVariableWrites::of(statement);
            if writes.anything {
                facts.clear();
                break;
            }

            let atom_ids: Vec<i32> = facts.keys().copied().collect();
            for atom in atom_ids {
                let atom_info = &atoms[atom as usize];
                if atom_info
                    .locals
                    .iter()
                    .any(|local| writes.locals.contains(local))
                    || atom_info
                        .parameters
                        .iter()
                        .any(|parameter| writes.parameters.contains(parameter))
                {
                    facts.remove(&atom);
                }
            }
        }

        facts
    }

    /// C# `Bypasses`：S → X 是普通跳转或条件的一臂，这条边上原子已定为 `needed`。
    fn bypasses(
        source: &SemanticBlock,
        join: i32,
        atom: i32,
        needed: bool,
        exits: &HashMap<i32, HashMap<i32, bool>>,
        tests: &HashMap<i32, (i32, bool)>,
    ) -> bool {
        let Some(exit) = exits.get(&source.id) else {
            return false;
        };

        match source.statements.last().map(|statement| &statement.kind) {
            Some(SemanticStatementKind::Branch { target_block }) if *target_block == join => exit
                .get(&atom)
                .copied()
                .is_some_and(|value| value == needed),
            // 源块自己测的就是这个原子：那是 `a && b` 的短路求值（同一个结果局部先后测两次），不是被穿过线的汇合，不接。
            Some(SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            }) if true_block != false_block && (*true_block == join || *false_block == join) => {
                !(tests.get(&source.id).is_some_and(|tested| tested.0 == atom))
                    && exit
                        .get(&atom)
                        .copied()
                        .is_some_and(|known| known == needed)
            }
            _ => false,
        }
    }

    /// C# `SameRegion`（internal static）。
    pub fn same_region(left: &SemanticBlock, right: &SemanticBlock) -> bool {
        let left_set: HashSet<i32> = left.exception_successors.iter().copied().collect();
        let right_set: HashSet<i32> = right.exception_successors.iter().copied().collect();
        left_set == right_set
    }

    /// C# `Reaches`（internal static）：从 `starts` 出发（普通边与异常边）能否走到 `targets` 里的块。
    pub fn reaches(blocks: &IndexMap<i32, SemanticBlock>, starts: &[i32], targets: &[i32]) -> bool {
        let goal: HashSet<i32> = targets.iter().copied().collect();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = starts.to_vec();
        while let Some(id) = pending.pop() {
            if goal.contains(&id) {
                return true;
            }

            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };

            for successor in SemanticReachability::statement_successors(block) {
                pending.push(successor);
            }
            for successor in block.exception_successors.iter().copied() {
                pending.push(successor);
            }
        }

        false
    }

    /// C# `Components`（internal static）：强连通分量（普通边与异常边）。
    pub fn components(
        method: &SemanticMethod,
        blocks: &IndexMap<i32, SemanticBlock>,
    ) -> (HashMap<i32, i32>, HashSet<i32>) {
        fn next_ids(id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> Vec<i32> {
            let Some(block) = blocks.get(&id) else {
                return Vec::new();
            };
            let mut result = SemanticReachability::statement_successors(block);
            if !block.exception_successors.is_empty() {
                result.extend(block.exception_successors.iter().copied());
            }
            result.retain(|target| blocks.contains_key(target));
            result
        }

        let mut index: HashMap<i32, i32> = HashMap::new();
        let mut low: HashMap<i32, i32> = HashMap::new();
        let mut on_stack: HashSet<i32> = HashSet::new();
        let mut stack: Vec<i32> = Vec::new();
        let mut of: HashMap<i32, i32> = HashMap::new();
        let mut cyclic: HashSet<i32> = HashSet::new();
        let mut counter: i32 = 0;
        let mut component: i32 = 0;
        for root in method.blocks.iter().map(|block| block.id) {
            if index.contains_key(&root) {
                continue;
            }

            // Tarjan，显式栈。
            let mut work: Vec<(i32, Vec<i32>, usize)> = Vec::new();
            index.insert(root, counter);
            low.insert(root, counter);
            counter += 1;
            stack.push(root);
            on_stack.insert(root);
            work.push((root, next_ids(root, blocks), 0));
            while let Some(frame) = work.last() {
                let (frame_id, successors, position) = (frame.0, frame.1.clone(), frame.2);
                if position < successors.len() {
                    work.pop();
                    work.push((frame_id, successors.clone(), position + 1));
                    let next = successors[position];
                    if !index.contains_key(&next) {
                        index.insert(next, counter);
                        low.insert(next, counter);
                        counter += 1;
                        stack.push(next);
                        on_stack.insert(next);
                        work.push((next, next_ids(next, blocks), 0));
                    } else if on_stack.contains(&next) {
                        let next_index = index[&next];
                        let entry = low.get_mut(&frame_id).expect("indexed");
                        *entry = (*entry).min(next_index);
                    }

                    continue;
                }

                work.pop();
                if let Some(parent) = work.last() {
                    let parent_id = parent.0;
                    let child_low = low[&frame_id];
                    let entry = low.get_mut(&parent_id).expect("indexed");
                    *entry = (*entry).min(child_low);
                }

                if low[&frame_id] != index[&frame_id] {
                    continue;
                }

                let mut members: Vec<i32> = Vec::new();
                loop {
                    let member = stack.pop().expect("Tarjan stack non-empty at SCC root");
                    on_stack.remove(&member);
                    of.insert(member, component);
                    members.push(member);
                    if member == frame_id {
                        break;
                    }
                }

                if members.len() > 1 || next_ids(frame_id, blocks).contains(&frame_id) {
                    cyclic.insert(component);
                }

                component += 1;
            }
        }

        (of, cyclic)
    }

    /// C# `Retarget`。
    fn retarget(terminator: &SemanticStatement, from: i32, to: i32) -> SemanticStatement {
        match &terminator.kind {
            SemanticStatementKind::Branch { .. } => SemanticStatement {
                kind: SemanticStatementKind::Branch { target_block: to },
                evidence: terminator.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: if *true_block == from { to } else { *true_block },
                    false_block: if *false_block == from {
                        to
                    } else {
                        *false_block
                    },
                },
                evidence: terminator.evidence.clone(),
            },
            _ => terminator.clone(),
        }
    }

    /// C# `Intersect`。
    fn intersect(left: &HashMap<i32, bool>, right: &HashMap<i32, bool>) -> HashMap<i32, bool> {
        let mut result: HashMap<i32, bool> = HashMap::new();
        for (atom, value) in left.iter() {
            if right
                .get(atom)
                .copied()
                .is_some_and(|other| other == *value)
            {
                result.insert(*atom, *value);
            }
        }
        result
    }

    /// C# `Same`。
    fn same(left: &HashMap<i32, bool>, right: &HashMap<i32, bool>) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .all(|(key, value)| right.get(key).copied().is_some_and(|other| other == *value))
    }
}
