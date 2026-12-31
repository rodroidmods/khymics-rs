//! Port of `Khymics.Decompiler/Structuring/LocalWebSplitting.cs` (733 lines):
//! 局部的活跃范围分裂：把一个变量名下互不相干的几段生命期拆成各自独立的变量。
//!
//! 出 SSA 时的 φ 拷贝合并（`BuildCoalescing`）把汇合点上的多个值并进同一个名字；尾部复制
//! 把汇合点拆开之后，这些值其实各自在自己的那份尾巴里独立——可名字已经合在一起了，于是一个变量
//! 在方法里有十几处赋值，每处各配一次使用。后面的单次使用内联按「整个方法里只用一次」判，认不出
//! `text = x; text2 = "…"; Debug.Log(text2 + text); return false;` 里两个临时其实各自只用一次，
//! 只好原样留着。寄存器复用也一样：同一个 `x20` 先后装不相干的值，声明被迫提到最外层并补 `default`。
//!
//! 做法是经典的 web 分析：在 CFG 上算到达定义，凡是被同一次使用读到的定义连成一个 web，
//! 每个 web 改成各自的变量。判据只有数据流事实——定义能否到达使用——与块的形状、名字无关。
//!
//! 保守边界（这些局部一律不分裂）：可能被原地修改的（值类型做调用接收者 / 字段写的接收者、按引用传递、sret 目标、
//! 取地址）、出现在 lambda 里的（lambda 捕获的是变量本身，不是值）。
//! 跳转表的选择子记在登记表里（按局部号），不在语句里：它在间接分支那一块的末尾读一次，读到的那几个定义是一个 web，
//! 这个 web 沿用原号（登记表才对得上），同一个寄存器上别的几段照拆——x8 这类临时寄存器先装选择子、各个 case 里再装别的，
//! 整颗不拆的话选择子就和数组、长度并成一个变量（Spine SkeletonBinary.ReadAttachment：`int[] hulllength = input.ReadByte(); switch (hulllength)`）。
//! 到达定义把异常边算进去：落地点读到的是受保护块里任何一处之后的状态。
//!
//! NOTE(port): C# 位向量 `BitArray` 在 Rust 侧以 `Vec<bool>` 表达（长度恒为定义总数），
//! C# `Same` 的按字比较即 `Vec<bool>` 的相等。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionRewrite, SemanticExpressionWalk as CoreWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::dead_local_elimination::DeadLocalElimination;

use super::control_flow_graph::{ControlFlowGraph, StructuredEdgeKind};
use super::semantic_local_collector::SemanticLocalCollector;
use super::structured_local_numbering::StructuredLocalNumbering;

/// C# `LocalWebSplitting`（internal static class）。
pub struct LocalWebSplitting;

impl LocalWebSplitting {
    /// C# `Apply(method, graph, dropDeadPureDefinitions = false)`。
    pub fn apply(
        method: &SemanticMethod,
        graph: &ControlFlowGraph,
        drop_dead_pure_definitions: bool,
    ) -> SemanticMethod {
        if !graph.is_valid() {
            return method.clone();
        }

        let splittable = Self::splittable_locals(method, graph, false);
        if splittable.is_empty() {
            return method.clone();
        }

        let mut order: Vec<i32> = graph
            .reachable_with_exceptions()
            .iter()
            .copied()
            .filter(|id| graph.nodes().contains_key(id))
            .collect();
        order.sort_unstable();
        let mut definition: HashMap<(i32, i32), usize> = HashMap::new();
        let mut owner: Vec<i32> = Vec::new();
        for id in &order {
            let statements = graph.nodes()[id].block.statements.clone();
            for (index, statement) in statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && splittable.contains(target_id)
                {
                    definition.insert((*id, index as i32), owner.len());
                    owner.push(*target_id);
                }
            }
        }

        if owner.is_empty() {
            return method.clone();
        }

        // 每个局部再加一条「入口处未定义」的伪定义：读得到它说明有一条路径没赋过值。
        let mut undefined: HashMap<i32, usize> = HashMap::new();
        let mut splittable_sorted: Vec<i32> = splittable.iter().copied().collect();
        splittable_sorted.sort_unstable();
        for local in &splittable_sorted {
            undefined.insert(*local, owner.len());
            owner.push(*local);
        }

        let total = owner.len();
        let mut defs_of: IndexMap<i32, Vec<usize>> = IndexMap::new();
        for d in 0..total {
            defs_of.entry(owner[d]).or_default().push(d);
        }

        let mut generated: HashMap<i32, Vec<bool>> = HashMap::new();
        for id in &order {
            let mut all = vec![false; total];
            let statements = graph.nodes()[id].block.statements.clone();
            for (index, _) in statements.iter().enumerate() {
                if let Some(d) = definition.get(&(*id, index as i32)) {
                    all[*d] = true;
                }
            }
            generated.insert(*id, all);
        }

        let mut in_set: HashMap<i32, Vec<bool>> =
            order.iter().map(|id| (*id, vec![false; total])).collect();
        let mut out_set: HashMap<i32, Vec<bool>> =
            order.iter().map(|id| (*id, vec![false; total])).collect();
        let entry = graph.entry_block();
        for bit in undefined.values() {
            if let Some(entry_set) = in_set.get_mut(&entry) {
                entry_set[*bit] = true;
            }
        }

        // 前向数据流按逆后序扫：一轮里前驱（回边除外）都先算过，轮数只随循环嵌套深度增长。
        // 按块编号扫在几万块的方法里要几十轮，每轮每块复制整条位向量（不动点相同，只是收敛快慢）。
        let sweep = Self::reverse_post_order(graph, &in_set.keys().copied().collect());
        for round in 0..64 {
            let mut changed = false;
            for id in &sweep {
                let mut incoming = in_set[id].clone();
                for edge in graph.nodes()[id].predecessors().iter() {
                    let Some(from_out) = out_set.get(&edge.source) else {
                        continue;
                    };
                    if edge.kind == StructuredEdgeKind::Exception {
                        // 异常边：落地点看到的是受保护块里任何一处之后的状态，保守取「入口状态 ∪ 块内全部定义」。
                        let edge_in = in_set.get(&edge.source).cloned().unwrap_or_default();
                        let edge_gen = generated.get(&edge.source).cloned().unwrap_or_default();
                        for i in 0..total {
                            incoming[i] |= edge_in.get(i).copied().unwrap_or(false)
                                || edge_gen.get(i).copied().unwrap_or(false);
                        }
                    } else {
                        for i in 0..total {
                            incoming[i] |= from_out[i];
                        }
                    }
                }
                if incoming != in_set[id] {
                    in_set.insert(*id, incoming);
                    changed = true;
                }
                let mut current = in_set[id].clone();
                let node = &graph.nodes()[id];
                Self::transfer(
                    &node.block.statements,
                    *id,
                    &definition,
                    &owner,
                    &defs_of,
                    &mut current,
                );
                if current != out_set[id] {
                    out_set.insert(*id, current);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            if round == 63 {
                return method.clone();
            }
        }

        let mut parent: Vec<usize> = (0..total).collect();

        // 每条语句的读：同一条语句里读到的同一个局部，到达定义全部归到一个 web。
        let mut reads: HashMap<(i32, i32), HashMap<i32, usize>> = HashMap::new();
        // 跳转表选择子在块末读到的定义（每个局部一个代表）：这个 web 沿用原号。
        let mut selector_webs: HashMap<i32, usize> = HashMap::new();
        for id in &order {
            let mut current = in_set[id].clone();
            let node = graph.nodes()[id].clone();
            for (index, statement) in node.block.statements.iter().enumerate() {
                let index_key = index as i32;
                let mut seen_locals: HashSet<i32> = HashSet::new();
                for local in Self::read_locals(statement) {
                    if !splittable.contains(&local) || !seen_locals.insert(local) {
                        continue;
                    }
                    let mut representative: Option<usize> = None;
                    if let Some(defs) = defs_of.get(&local) {
                        for d in defs {
                            if !current[*d] {
                                continue;
                            }
                            match representative {
                                None => representative = Some(*d),
                                Some(rep) => union(&mut parent, rep, *d),
                            }
                        }
                    }
                    if let Some(rep) = representative {
                        reads
                            .entry((*id, index_key))
                            .or_default()
                            .insert(local, rep);
                    }
                }
                if let Some(d2) = definition.get(&(*id, index_key)).copied() {
                    let same_local = defs_of[&owner[d2]].clone();
                    kill(&mut current, &same_local, d2);
                }
            }

            if let Some(table) = &node.switch {
                let mut seen_locals: HashSet<i32> = HashSet::new();
                for expression in CoreWalk::all(Some(&table.selector)) {
                    let SemanticExpressionKind::Local { id: local_id, .. } = &expression.kind
                    else {
                        continue;
                    };
                    if !splittable.contains(local_id) || !seen_locals.insert(*local_id) {
                        continue;
                    }
                    // 同一个局部给几张表当选择子时，那几个 web 都得叫原号：并成一个。
                    let mut representative: Option<usize> = selector_webs.get(local_id).copied();
                    if let Some(defs) = defs_of.get(local_id) {
                        for d in defs {
                            if !current[*d] {
                                continue;
                            }
                            match representative {
                                None => representative = Some(*d),
                                Some(rep) => union(&mut parent, rep, *d),
                            }
                        }
                    }
                    if let Some(rep) = representative {
                        selector_webs.insert(*local_id, rep);
                    }
                }
            }
        }

        // 每个局部的 web 清单；第一个出现的 web 沿用原号，其余换新号。
        // 只有被读过的 web 参与分裂：没人读的定义（死存储）值不会被任何读取观察到，留在原变量里既安全，
        // 也不会把两臂里本来相同的赋值拆成互不相同的两句，破坏后面的公共前缀提升。
        let mut used_roots: HashSet<usize> = HashSet::new();
        for per_statement in reads.values() {
            for representative in per_statement.values() {
                used_roots.insert(find(&mut parent, *representative));
            }
        }
        for representative in selector_webs.values() {
            used_roots.insert(find(&mut parent, *representative));
        }

        let mut next_id = Self::next_local_id(method);
        let mut web_id: HashMap<usize, i32> = HashMap::new();
        let mut renamed = false;
        for (local, defs) in defs_of.iter() {
            let mut roots: Vec<usize> = Vec::new();
            for d in defs {
                let root = find(&mut parent, *d);
                if used_roots.contains(&root) && !roots.contains(&root) {
                    roots.push(root);
                }
            }
            roots.sort_unstable();
            if roots.len() <= 1 {
                continue;
            }
            // 选择子读到的那个 web 沿用原号；没有选择子的照旧让第一个出现的沿用。
            let keeps = match selector_webs.get(local) {
                Some(selected) => find(&mut parent, *selected),
                None => roots[0],
            };
            for root in &roots {
                if *root == keeps {
                    web_id.insert(*root, *local);
                } else {
                    web_id.insert(*root, next_id);
                    next_id += 1;
                }
            }
            renamed = true;
        }

        let mut dropped: HashSet<(i32, i32)> = HashSet::new();
        if drop_dead_pure_definitions {
            let read_locals_set: HashSet<i32> =
                used_roots.iter().map(|root| owner[*root]).collect();
            for ((block, index), d) in definition.iter() {
                let root = find(&mut parent, *d);
                if !used_roots.contains(&root) && read_locals_set.contains(&owner[*d]) {
                    let SemanticStatementKind::Assign { value, .. } =
                        &graph.nodes()[block].block.statements[*index as usize].kind
                    else {
                        continue;
                    };
                    if DeadLocalElimination::is_removable_value(value) {
                        dropped.insert((*block, *index));
                    }
                }
            }
        }

        if !renamed && dropped.is_empty() {
            return method.clone();
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for id in &order {
            let block = graph.nodes()[id].block.clone();
            let mut statements: Vec<SemanticStatement> = block.statements.iter().cloned().collect();
            let mut changed_block = false;
            for index in 0..statements.len() {
                let statement_owned = statements[index].clone();
                let statement = &statement_owned;
                let index_key = index as i32;
                let mut read_rename: HashMap<i32, i32> = HashMap::new();
                if let Some(per_statement) = reads.get(&(*id, index_key)) {
                    for (local, representative) in per_statement.iter() {
                        let root = find(&mut parent, *representative);
                        if let Some(renamed_id) = web_id.get(&root)
                            && *renamed_id != *local
                        {
                            read_rename.insert(*local, *renamed_id);
                        }
                    }
                }
                let mut def_rename: Option<i32> = None;
                if let Some(d) = definition.get(&(*id, index_key)).copied() {
                    let root = find(&mut parent, d);
                    if let Some(def_id) = web_id.get(&root)
                        && *def_id != owner[d]
                    {
                        def_rename = Some(*def_id);
                    }
                }
                if read_rename.is_empty() && def_rename.is_none() {
                    continue;
                }

                let read = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                    if let SemanticExpressionKind::Local {
                        id: local_id,
                        preferred_name,
                        ssa_identity,
                    } = &expression.kind
                        && let Some(next) = read_rename.get(local_id)
                    {
                        return Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Local {
                                id: *next,
                                preferred_name: preferred_name.clone(),
                                ssa_identity: *ssa_identity,
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        });
                    }
                    expression
                };

                let next_statement: SemanticStatement = match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let new_value =
                            SemanticExpressionRewrite::expression(value.clone(), &read, false);
                        let new_target = match def_rename {
                            Some(renamed_target) => {
                                let mut owned = (**target).clone();
                                if let SemanticExpressionKind::Local { id, .. } = &mut owned.kind {
                                    *id = renamed_target;
                                }
                                Arc::new(owned)
                            }
                            None => target.clone(),
                        };
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: new_target,
                                value: new_value,
                            },
                            evidence: statement.evidence.clone(),
                        }
                    }
                    _ => SemanticExpressionRewrite::statement(statement, &read, false),
                };

                if next_statement != *statement {
                    statements[index] = next_statement;
                    changed_block = true;
                }
            }

            if dropped.iter().any(|(site_block, _)| site_block == id) {
                let kept: Vec<SemanticStatement> = statements
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| !dropped.contains(&(*id, *index as i32)))
                    .map(|(_, statement)| statement.clone())
                    .collect();
                rewritten.insert(
                    *id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(kept),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            } else if changed_block {
                rewritten.insert(
                    *id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            return method.clone();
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
            result.add_block(
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone()),
            );
        }
        result.diagnostics.extend_from(&method.diagnostics);

        let webs: HashSet<i32> = web_id.values().copied().collect();
        Self::retype_from_fields(result, &webs)
    }

    fn transfer(
        statements: &[SemanticStatement],
        block: i32,
        definition: &HashMap<(i32, i32), usize>,
        owner: &[i32],
        defs_of: &IndexMap<i32, Vec<usize>>,
        current: &mut Vec<bool>,
    ) {
        for (index, _) in statements.iter().enumerate() {
            if let Some(d) = definition.get(&(block, index as i32)).copied() {
                let same_local = defs_of[&owner[d]].clone();
                kill(current, &same_local, d);
            }
        }
    }

    /// `blocks` 的逆后序（沿全部后继，含异常边）；从入口走不到的排在后面（按编号）。
    fn reverse_post_order(graph: &ControlFlowGraph, blocks: &HashSet<i32>) -> Vec<i32> {
        let mut visited: HashSet<i32> = HashSet::new();
        let mut post_order: Vec<i32> = Vec::with_capacity(blocks.len());
        let mut stack: Vec<(i32, usize)> = Vec::new();
        if blocks.contains(&graph.entry_block()) {
            visited.insert(graph.entry_block());
            stack.push((graph.entry_block(), 0));
        }
        while let Some((block, next)) = stack.pop() {
            let successors = graph.nodes()[&block].successors().to_vec();
            if next < successors.len() {
                stack.push((block, next + 1));
                let target = successors[next].target;
                if blocks.contains(&target)
                    && graph.node(target).is_some()
                    && visited.insert(target)
                {
                    stack.push((target, 0));
                }
                continue;
            }
            post_order.push(block);
        }
        post_order.reverse();
        let mut unseen: Vec<i32> = blocks
            .iter()
            .copied()
            .filter(|block| !visited.contains(block))
            .collect();
        unseen.sort_unstable();
        post_order.extend(unseen);
        post_order
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let from_statements = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(|statement| CoreWalk::all_statement(statement))
            .filter_map(|expression| match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            });
        let from_collector = SemanticLocalCollector::collect(method);
        StructuredLocalNumbering::next_outer_id(from_statements.chain(from_collector.into_iter()))
    }

    /// 这条语句读到的局部（赋值左边直接是局部时它不算读）。
    pub fn read_locals(statement: &SemanticStatement) -> Vec<i32> {
        let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                vec![value.clone()]
            }
            _ => CoreWalk::roots(statement),
        };
        let mut result: Vec<i32> = Vec::new();
        for root in &roots {
            for expression in CoreWalk::all(Some(root)) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    result.push(*id);
                }
            }
        }
        result
    }

    /// `pin_selectors`：跳转表选择子引用的局部也不动（登记表按局部号记着它，改名的趟用）。
    /// 分裂自己不用钉：它让选择子读到的那个 web 沿用原号。
    pub fn splittable_locals(
        method: &SemanticMethod,
        graph: &ControlFlowGraph,
        pin_selectors: bool,
    ) -> HashSet<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pinned: HashSet<i32> = HashSet::new();
        if pin_selectors {
            for node in graph.nodes().values() {
                if let Some(table) = &node.switch {
                    for expression in CoreWalk::all(Some(&table.selector)) {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                            pinned.insert(*id);
                        }
                    }
                }
            }
        }

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        seen.insert(*id);
                    }
                    Self::visit(value, &mut seen, &mut pinned);
                }
                SemanticStatementKind::Assign { target, value } => {
                    Self::pin_in_place_receiver(target, &mut pinned);
                    Self::visit(target, &mut seen, &mut pinned);
                    Self::visit(value, &mut seen, &mut pinned);
                }
                _ => {
                    for root in CoreWalk::roots(statement) {
                        Self::visit(&root, &mut seen, &mut pinned);
                    }
                }
            }
        }

        seen.difference(&pinned).copied().collect()
    }

    /// 字段 / 元素写：接收者要是值类型（或说不清类型）的局部，这次写就是对它的原地修改。
    fn pin_in_place_receiver(target: &SemanticExpression, pinned: &mut HashSet<i32>) {
        let receiver: Option<&Arc<SemanticExpression>> = match &target.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Some(receiver),
            SemanticExpressionKind::ArrayElement { array, .. } => Some(array),
            _ => None,
        };
        if let Some(receiver) = receiver
            && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
            && !matches!(receiver.ty, TypeConstraint::ManagedReference { .. })
        {
            pinned.insert(*id);
        }
    }

    fn visit(expression: &SemanticExpression, seen: &mut HashSet<i32>, pinned: &mut HashSet<i32>) {
        let root: Arc<SemanticExpression> = Arc::new(expression.clone());
        for node in CoreWalk::all(Some(&root)) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    seen.insert(*id);
                }
                SemanticExpressionKind::Lambda { .. } => {
                    for inner in CoreWalk::all(Some(&node)) {
                        if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                            pinned.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::Call {
                    receiver,
                    structure_return,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver
                        && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                        && !matches!(receiver.ty, TypeConstraint::ManagedReference { .. })
                    {
                        pinned.insert(*id);
                    }
                    if let Some(sret) = structure_return
                        && let SemanticExpressionKind::Local { id, .. } = &sret.kind
                    {
                        pinned.insert(*id);
                    }
                    for (i, argument) in arguments.iter().enumerate() {
                        let SemanticExpressionKind::Local { id, .. } = &argument.kind else {
                            continue;
                        };
                        let by_ref = if !parameter_types.is_empty() && i < parameter_types.len() {
                            matches!(&parameter_types[i], TypeConstraint::ManagedByRef { .. })
                        } else {
                            matches!(
                                &argument.ty,
                                TypeConstraint::ManagedValue { .. }
                                    | TypeConstraint::ManagedByRef { .. }
                            )
                        };
                        if by_ref {
                            pinned.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            && matches!(
                                &argument.ty,
                                TypeConstraint::ManagedValue { .. }
                                    | TypeConstraint::ManagedByRef { .. }
                            )
                        {
                            pinned.insert(*id);
                        }
                    }
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(&operand.kind, SemanticExpressionKind::Local { .. })
                        && (operator.to_lowercase().contains("addr")
                            || matches!(operator.as_ref(), "&" | "ref" | "out")) =>
                {
                    if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                        pinned.insert(*id);
                    }
                }
                _ => {}
            }
        }
    }

    /// 合并时的类型是几段值混出来的（同一个 w8 先后装枚举字段和 int 字段，局部定成了枚举）。拆开之后，
    /// 这一段的定义全是读同一种标量字段：它就是那个类型。引用类型不动：字段声明的基类不比局部已有的类型更准。
    /// 还没解出字段的读按指令宽度：这一段的定义全是 4 / 8 字节的读（`ldr x8, [x22]`），局部却标成更窄的整数
    /// （同一个 x8 另一段装的是 `ldrb` 读出的 bool，g3 AdsKeys.InitAdUnits），那个窄类型不是这一段的；按读宽定成整数，
    /// 留给后面按字段定型（否则判空 `cbz x8` 写成了 `!this.AdUnits`）。
    fn retype_from_fields(method: SemanticMethod, webs: &HashSet<i32>) -> SemanticMethod {
        let mut read: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };
            if !matches!(
                &target.ty,
                TypeConstraint::ManagedValue { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::Float { .. }
            ) || !webs.contains(target_id)
            {
                continue;
            }
            let inferred: Option<TypeConstraint> = match &value.kind {
                SemanticExpressionKind::Field { .. }
                    if matches!(
                        &value.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Float { .. }
                    ) =>
                {
                    Some(value.ty.clone())
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, access_width, ..
                } if matches!(*access_width, 4 | 8)
                    && name.starts_with("load.")
                    && matches!(
                        &target.ty,
                        TypeConstraint::Integer { width: held, .. } if *held < access_width * 8
                    ) =>
                {
                    Some(TypeConstraint::Integer {
                        width: access_width * 8,
                        signedness: Signedness::Unknown,
                        evidence: target.ty.evidence().clone(),
                        is_character: false,
                        is_zero_literal: false,
                    })
                }
                _ => None,
            };
            let next_value: Option<TypeConstraint> = match read.get(target_id) {
                None => inferred.clone(),
                Some(Some(seen)) => match &inferred {
                    Some(inferred_type) if same_scalar(seen, inferred_type) => inferred.clone(),
                    _ => None,
                },
                Some(None) => None,
            };
            read.insert(*target_id, next_value);
        }

        let retyped: HashMap<i32, TypeConstraint> = read
            .into_iter()
            .filter_map(|(id, value)| value.map(|ty| (id, ty)))
            .collect();
        if retyped.is_empty() {
            return method;
        }

        SemanticExpressionMap::map_method(&method, &|node| {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && let Some(ty) = retyped.get(id)
                && !same_scalar(&node.ty, ty)
            {
                let mut owned = (*node).clone();
                owned.ty = ty.clone();
                return Arc::new(owned);
            }
            node
        })
    }
}

/// 定义 `defined` 杀掉同一局部的其余定义：只清这个局部自己那几位，不扫整条位向量。
fn kill(current: &mut [bool], same_local: &[usize], defined: usize) {
    for other in same_local {
        current[*other] = false;
    }
    current[defined] = true;
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        x = parent[x];
    }
    x
}

fn union(parent: &mut [usize], a: usize, b: usize) {
    let ra = find(parent, a);
    let rb = find(parent, b);
    if ra != rb {
        parent[ra.max(rb)] = ra.min(rb);
    }
}

/// 同一种标量：整数与整数（宽度和有无符号相同）、浮点与浮点（宽度相同）。
fn same_scalar(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    match (left, right) {
        (
            TypeConstraint::Integer {
                width: a,
                signedness: c,
                ..
            },
            TypeConstraint::Integer {
                width: b,
                signedness: d,
                ..
            },
        ) => a == b && c == d,
        (TypeConstraint::Float { width: a, .. }, TypeConstraint::Float { width: b, .. }) => a == b,
        _ => false,
    }
}
