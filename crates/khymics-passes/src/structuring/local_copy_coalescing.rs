//! Port of `Khymics.Decompiler/Structuring/LocalCopyCoalescing.cs` (1032 lines):
//! 局部拷贝合并：<c>a = b</c> 两侧生命期不相交（交叠处值相同）时并成一个变量，拷贝随之消失。
//!
//! 出 SSA 的 φ 拷贝合并（<c>BuildCoalescing</c>）只合「源值只被这条 φ 用一次、定义就在前驱块」的那种；
//! 循环里转手的变量不满足——每条臂末尾 <c>next = cur</c>（源值还有别的读）、latch 上 <c>cur = next</c>，
//! 一个循环变量以两套名字轮流出现，latch 块因此不空，do-while / for 都认不出来，每条臂多出几行搬运。
//!
//! 判据是经典的干扰图（Chaitin 式合并）：<c>a</c> 的某次定义之后 <c>b</c> 仍活跃（或反过来）即干扰；
//! 那一刻两者值相同时不算：拷贝 <c>a = b</c>，或 <c>a</c> 得到的常量正是 <c>b</c> 此刻确知的常量（循环头的 φ 初值 <c>i = 0</c> 与
//! 状态机提升字段的初值 <c>h = 0</c>）。两个不干扰的类合并后仍不能与对方任何邻居共存。
//! 并成一个变量的几个局部里恰有一个源码名时整类都叫它（同 `Semantics.IdentityCopyFolding`）：代表按编号取小的，
//! 常常只有寄存器名，按出现顺序起名会把源码名丢掉。
//! 活跃性在语义 CFG 上逐句算。异常只在可能抛出的语句（调用、访问、转换……）处离开受保护块，而且发生在那一句
//! 给目标赋值之前：落地点入口活跃的局部只在这些语句之前算活跃（块里一句都不像会抛时退回整块都算）。
//!
//! 按值传入的形参也参与：被拷进局部的形参先在入口物化成一个局部（入口块不是循环头时），合并完若它谁也没并上就
//! 原样换回形参；并上了的，结构化收尾时由 `ParameterLocalFusion` 把代表局部写回形参名。
//! 不参与合并的局部：同 `LocalWebSplitting` 的保守边界（原地修改、按引用、sret、取地址、
//! lambda 捕获、跳转表选择子），入口处就活跃（先读后写）的，以及两侧类型不同的。
//! 只改局部编号、删自拷贝，不改块与边。
//!
//! NOTE(port): C# `LocalWebSplitting.SplittableLocals(method, graph)`（Structuring/LocalWebSplitting.cs:554）
//! 尚未在 Rust 侧落地为共享模块（control_flow_structurer.rs 仅有 Apply 的桩面），以精确桩
//! `splittable_locals` 代替：返回空集——`Apply` 在候选少于 2 时原样返回（合并整体未生效）。
//! 待 LocalWebSplitting 落地后替换为真实调用。`LocalWebSplitting.ReadLocals`（LocalWebSplitting.cs:532）
//! 本文件按 C# 原式私有实现。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};

use crate::semantics::identity_copy_folding::is_placeholder_name;
use crate::semantics::semantic_constants::SemanticConstants;

use super::control_flow_graph::{ControlFlowGraph, StructuredEdgeKind};
use super::local_web_splitting::LocalWebSplitting;
use super::semantic_local_collector::SemanticLocalCollector;
use super::structured_local_numbering::StructuredLocalNumbering;

/// C# `LocalCopyCoalescing`（internal static class）：`Apply(method, graph)`。
pub struct LocalCopyCoalescing;

impl LocalCopyCoalescing {
    /// C# `Apply(SemanticMethod, ControlFlowGraph)`。
    pub fn apply(method: &SemanticMethod, graph: &ControlFlowGraph) -> SemanticMethod {
        if !graph.is_valid() {
            return method.clone();
        }

        let original = method.clone();
        let mut method = method.clone();
        let entry_copies = Self::materialize_parameters(&mut method, graph);
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let candidates = LocalWebSplitting::splittable_locals(&method, graph, true);
        if candidates.len() < 2 {
            return original;
        }

        let trace = crate::cached_env!("IL2CPP_TRACE_COALESCE") == Some("1");

        let order = reachable_order(graph, &blocks);
        let types = Self::definition_types(&order, &blocks, &candidates);
        let mut copies: Vec<(i32, i32, i32)> = Vec::new();
        for id in &order {
            let statements = &blocks[id].statements;
            // 纯 φ 转发边块（仅一条拷贝加无条件跳转）：并掉它能让整块变空、消除多余分支/else 臂，权重高于普通块内拷贝。
            let single_copy_forwarder = (statements.len() == 1 || statements.len() == 2)
                && matches!(
                    statements.last().map(|statement| &statement.kind),
                    Some(SemanticStatementKind::Branch { .. })
                )
                && statements
                    .iter()
                    .filter(|statement| {
                        !matches!(statement.kind, SemanticStatementKind::Branch { .. })
                    })
                    .count()
                    == 1;
            let weight = if single_copy_forwarder { 3 } else { 1 };
            for statement in statements.iter() {
                if trace
                    && let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id: copy_target_id, ..
                    } = &target.kind
                    && let SemanticExpressionKind::Local {
                        id: copy_source_id, ..
                    } = &value.kind
                {
                    eprintln!(
                        "[coalesce] B{} #{} = #{} 候选 {}/{} 类型 {}/{}",
                        id,
                        copy_target_id,
                        copy_source_id,
                        bool_name(candidates.contains(copy_target_id)),
                        bool_name(candidates.contains(copy_source_id)),
                        type_name_for_trace(types.get(copy_target_id)),
                        type_name_for_trace(types.get(copy_source_id)),
                    );
                }

                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind
                    && target_id != source_id
                    && candidates.contains(target_id)
                    && candidates.contains(source_id)
                    && let Some(Some(target_type)) = types.get(target_id)
                    && let Some(Some(source_type)) = types.get(source_id)
                    && TypeConstraintShape::same(Some(target_type), Some(source_type))
                {
                    copies.push((*target_id, *source_id, weight));
                }
            }
        }

        if copies.is_empty() {
            return original;
        }

        let Some(live_in) = Self::live_in(&order, graph, &blocks, &candidates) else {
            return original;
        };

        let mut neighbors = Self::interference(&order, graph, &blocks, &candidates, &live_in);
        let entering_live = live_in
            .get(&graph.entry_block())
            .cloned()
            .unwrap_or_default();
        let mut parent: HashMap<i32, i32> = HashMap::new();

        // 按合并收益动态贪心合并（加权 Chaitin 合并）：优先并掉跨多条边/重复出现以及能清空转发块的拷贝类，
        // 避免任意语句序下先并掉单次循环初值拷贝（如 `i = firstEscape`）而挤掉多条 φ 边（如 `lastWrite = firstEscape`）。
        let mut affinities: HashMap<(i32, i32), (i32, i32)> = HashMap::new();
        for (i, (target, source, weight)) in copies.iter().enumerate() {
            if entering_live.contains(target) || entering_live.contains(source) {
                continue;
            }
            let key = if target < source {
                (*target, *source)
            } else {
                (*source, *target)
            };
            if let Some(existing) = affinities.get(&key).copied() {
                affinities.insert(key, (existing.0 + *weight, existing.1));
            } else {
                affinities.insert(key, (*weight, i as i32));
            }
        }

        let mut merged = false;
        while !affinities.is_empty() {
            let mut best_key: (i32, i32) = (0, 0);
            let mut best_weight: i32 = -1;
            let mut best_order: i32 = i32::MAX;
            let mut dead: Option<Vec<(i32, i32)>> = None;

            for (key, info) in affinities.iter() {
                if neighbors
                    .get(&key.0)
                    .is_some_and(|around| around.contains(&key.1))
                {
                    dead.get_or_insert_with(Vec::new).push(*key);
                    if trace {
                        eprintln!("[coalesce] #{} = #{} interferes", key.0, key.1);
                    }
                    continue;
                }
                if info.0 > best_weight || (info.0 == best_weight && info.1 < best_order) {
                    best_key = *key;
                    best_weight = info.0;
                    best_order = info.1;
                }
            }

            if let Some(dead) = dead {
                for key in dead {
                    affinities.remove(&key);
                }
            }

            if best_weight < 0 {
                break;
            }

            let keep = best_key.0;
            let drop = best_key.1;
            affinities.remove(&best_key);
            parent.insert(drop, keep);
            let drop_neighbors: Vec<i32> = neighbors
                .get(&drop)
                .map(|set| set.iter().copied().collect())
                .unwrap_or_default();
            for other in drop_neighbors {
                if let Some(other_neighbors) = neighbors.get_mut(&other) {
                    other_neighbors.remove(&drop);
                    other_neighbors.insert(keep);
                }
                if let Some(keep_neighbors) = neighbors.get_mut(&keep) {
                    keep_neighbors.insert(other);
                }
            }
            neighbors.remove(&drop);

            // 把连向 drop 的其余亲和边重映射到 keep 并累加权重。
            let remap: Vec<((i32, i32), (i32, i32))> = affinities
                .iter()
                .filter(|(key, _)| key.0 == drop || key.1 == drop)
                .map(|(key, info)| (*key, *info))
                .collect();
            for (old_key, info) in remap {
                affinities.remove(&old_key);
                let other = if old_key.0 == drop {
                    old_key.1
                } else {
                    old_key.0
                };
                if other == keep {
                    continue;
                }
                let new_key = if keep < other {
                    (keep, other)
                } else {
                    (other, keep)
                };
                if let Some(existing) = affinities.get(&new_key).copied() {
                    affinities.insert(new_key, (existing.0 + info.0, existing.1.min(info.1)));
                } else {
                    affinities.insert(new_key, info);
                }
            }

            merged = true;
        }

        if !merged {
            return original;
        }

        // 物化出来的形参局部谁也没并上：换回形参本身，入口那句拷贝随之成了自拷贝。
        let mut restored: HashMap<i32, SemanticExpression> = HashMap::new();
        for (local, parameter) in &entry_copies {
            let root = find_representative(&parent, *local);
            if root == *local
                && !parent
                    .keys()
                    .any(|&key| key != *local && find_representative(&parent, key) == *local)
            {
                restored.insert(*local, parameter.clone());
            }
        }

        let classes: HashSet<i32> = parent
            .keys()
            .map(|&key| find_representative(&parent, key))
            .collect();
        let renamed = Self::rename(
            &method,
            &|local| find_representative(&parent, local),
            &restored,
            &Self::class_names(&method, &classes, &|local| {
                find_representative(&parent, local)
            }),
        );
        Self::drop_overwritten(&renamed, graph, &classes)
    }

    /// 并成一个变量之后，某个成员的定义可能在被读之前就被另一个成员的定义盖掉（提升字段的初值 <c>i = 0</c> 之后循环头 φ 的
    /// <c>i = 0</c>）：这种只算纯值、之后不再活跃的赋值删掉，留下真正被读的那一次（for 才拿得到紧挨着的初值）。
    fn drop_overwritten(
        method: &SemanticMethod,
        graph: &ControlFlowGraph,
        classes: &HashSet<i32>,
    ) -> SemanticMethod {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let order = reachable_order(graph, &blocks);
        if classes.is_empty() {
            return method.clone();
        }
        let Some(live_in) = Self::live_in(&order, graph, &blocks, classes) else {
            return method.clone();
        };

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for id in &order {
            let mut live = Self::live_out(graph, *id, &live_in);
            let thrown = Self::thrown(graph, *id, &live_in);
            let statements: Vec<SemanticStatement> =
                blocks[id].statements.iter().cloned().collect();
            let anywhere = !thrown.is_empty() && !statements.iter().any(Self::may_throw);
            if anywhere {
                live.extend(thrown.iter().copied());
            }

            let mut dropped: HashSet<usize> = HashSet::new();
            for index in (0..statements.len()).rev() {
                if let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && classes.contains(target_id)
                    && !live.contains(target_id)
                    && Self::inert(value)
                {
                    dropped.insert(index);
                    continue;
                }
                Self::step(&statements[index], &mut live, classes);
                if anywhere || Self::may_throw(&statements[index]) {
                    live.extend(thrown.iter().copied());
                }
            }

            if !dropped.is_empty() {
                let block = &blocks[id];
                let kept: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| !dropped.contains(index))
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
        result
    }

    /// 合并过的类（代表 → 名字）：类里各局部出现处的名字（寄存器名、占位名不算）恰好一个时取它。
    fn class_names(
        method: &SemanticMethod,
        merged: &HashSet<i32>,
        representative: &dyn Fn(i32) -> i32,
    ) -> HashMap<i32, String> {
        let mut names: HashMap<i32, HashSet<String>> = HashMap::new();
        for local in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            let SemanticExpressionKind::Local {
                id, preferred_name, ..
            } = &local.kind
            else {
                continue;
            };
            let root = representative(*id);
            if !merged.contains(&root) || is_placeholder_name(preferred_name.as_deref()) {
                continue;
            }
            if let Some(preferred_name) = preferred_name {
                names
                    .entry(root)
                    .or_default()
                    .insert(preferred_name.to_string());
            }
        }
        names
            .into_iter()
            .filter(|(_, found)| found.len() == 1)
            .map(|(key, found)| (key, found.into_iter().next().expect("count == 1")))
            .collect()
    }

    /// 被拷进局部（<c>x = p</c>）的按值形参在入口物化成局部：入口块开头补 <c>t = p</c>，其余对 p 的读都改读 t。
    /// 跳过 this、按引用传入的、体里被赋过值的、出现在 lambda 里的（lambda 自己的形参可能同号）、当跳转表选择子的；
    /// 入口块有前驱（是循环头）时整体不做。返回物化局部 → 形参。
    fn materialize_parameters(
        method: &mut SemanticMethod,
        graph: &ControlFlowGraph,
    ) -> HashMap<i32, SemanticExpression> {
        let mut result: HashMap<i32, SemanticExpression> = HashMap::new();
        let Some(entry) = graph.node(graph.entry_block()) else {
            return result;
        };
        if !entry.predecessors().is_empty() || !Self::has_block(method, method.entry_block_id) {
            return result;
        }

        let mut copied: HashMap<i32, SemanticExpression> = HashMap::new();
        let mut excluded: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                match &target.kind {
                    SemanticExpressionKind::Parameter { index, .. } => {
                        excluded.insert(*index);
                    }
                    SemanticExpressionKind::Local { .. } => {
                        if let SemanticExpressionKind::Parameter { index, .. } = &value.kind {
                            copied.entry(*index).or_insert_with(|| (**value).clone());
                        }
                    }
                    _ => {}
                }
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::Lambda { parameters, .. } = &expression.kind else {
                    continue;
                };
                for inner in expression
                    .body_statements()
                    .iter()
                    .flat_map(|inner| SemanticExpressionWalk::all_statement(inner))
                {
                    if let SemanticExpressionKind::Parameter { index, .. } = &inner.kind {
                        excluded.insert(*index);
                    }
                }
                for own in parameters.iter() {
                    if let SemanticExpressionKind::Parameter { index, .. } = &own.kind {
                        excluded.insert(*index);
                    }
                }
            }
        }

        for node in graph.nodes().values() {
            if let Some(table) = &node.switch {
                for expression in SemanticExpressionWalk::all(Some(&table.selector)) {
                    if let SemanticExpressionKind::Parameter { index, .. } = &expression.kind {
                        excluded.insert(*index);
                    }
                }
            }
        }

        let mut next =
            StructuredLocalNumbering::next_outer_id(SemanticLocalCollector::collect(method));
        let mut replacements: HashMap<i32, SemanticExpression> = HashMap::new();
        let mut copied_keys: Vec<i32> = copied.keys().copied().collect();
        copied_keys.sort_unstable();
        for index in copied_keys {
            let parameter = copied.get(&index).expect("copied key").clone();
            let SemanticExpressionKind::Parameter { name, .. } = &parameter.kind else {
                continue;
            };
            if index < 0
                || excluded.contains(&index)
                || name.as_ref() == "this"
                || matches!(
                    parameter.ty,
                    TypeConstraint::ManagedByRef { .. } | TypeConstraint::Unknown { .. }
                )
            {
                continue;
            }
            let local = SemanticExpression::local(
                next,
                None,
                parameter.ty.clone(),
                parameter.evidence.clone(),
            );
            next += 1;
            replacements.insert(index, local.clone());
            result.insert(local_id_of(&local).expect("materialized local"), parameter);
        }

        if replacements.is_empty() {
            return result;
        }

        let map = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            match &expression.kind {
                SemanticExpressionKind::Parameter { index, .. } => replacements
                    .get(index)
                    .cloned()
                    .map_or(expression, |local| Arc::new(local)),
                _ => expression,
            }
        };

        let mut rewritten = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        rewritten.entry_block_id = method.entry_block_id;
        rewritten.copy_metadata_from(method, false);
        let mut replacement_keys: Vec<i32> = replacements.keys().copied().collect();
        replacement_keys.sort_unstable();
        for block in method.blocks.iter() {
            // C# `SemanticExpressionRewrite.Statement(statement, Map)`：descendIntoLambdas 默认 false。
            let mut statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| SemanticExpressionRewrite::statement(statement, &map, false))
                .collect();
            if block.id == method.entry_block_id {
                let mut prefix: Vec<SemanticStatement> = Vec::with_capacity(replacement_keys.len());
                for index in &replacement_keys {
                    let local = replacements.get(index).expect("replacement").clone();
                    let local_id = local_id_of(&local).expect("materialized local");
                    prefix.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(local.clone()),
                            value: Arc::new(
                                result
                                    .get(&local_id)
                                    .expect("materialized parameter")
                                    .clone(),
                            ),
                        },
                        evidence: local.evidence.clone(),
                    });
                }
                prefix.extend(statements);
                statements = prefix;
            }
            rewritten.add_block(SemanticBlock {
                id: block.id,
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }
        rewritten.diagnostics.extend_from(&method.diagnostics);

        *method = rewritten;
        result
    }

    fn has_block(method: &SemanticMethod, id: i32) -> bool {
        method.blocks.iter().any(|block| block.id == id)
    }

    /// 这句会不会把控制交给异常落地点：只搬运局部 / 形参 / 常量、做不会抛的算术与位运算的不会，其余（调用、字段 /
    /// 元素访问、分配、转换、除法……）都按会抛算。
    fn may_throw(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    !Self::inert(value)
                } else {
                    true
                }
            }
            SemanticStatementKind::Branch { .. } => false,
            SemanticStatementKind::ConditionalBranch { condition, .. } => !Self::inert(condition),
            SemanticStatementKind::Return { value: Some(value) } => !Self::inert(value),
            SemanticStatementKind::Return { value: None } => false,
            _ => true,
        }
    }

    fn inert(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Unary { operator, operand } => {
                matches!(
                    operator.as_ref(),
                    "!" | "~" | "-" | "truncate" | "zero_extend" | "sign_extend"
                ) && Self::inert(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                    && Self::inert(left)
                    && Self::inert(right)
            }
            _ => false,
        }
    }

    /// 每个候选局部在定义处（赋值左边）的类型；同一局部各处类型不一致时记 null（不合并）。
    /// NOTE(port): C# 在全部出现处（不止定义处）记录类型，与注释「定义处」字面按原文（Walk 全部出现）。
    fn definition_types(
        order: &[i32],
        blocks: &HashMap<i32, SemanticBlock>,
        candidates: &HashSet<i32>,
    ) -> HashMap<i32, Option<TypeConstraint>> {
        let mut types: HashMap<i32, Option<TypeConstraint>> = HashMap::new();
        for id in order {
            for statement in blocks[id].statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Local { id: local_id, .. } = &expression.kind
                    else {
                        continue;
                    };
                    if !candidates.contains(local_id) {
                        continue;
                    }
                    match types.get(local_id) {
                        None => {
                            types.insert(*local_id, Some(expression.ty.clone()));
                        }
                        Some(Some(known)) => {
                            if !TypeConstraintShape::same(Some(known), Some(&expression.ty)) {
                                types.insert(*local_id, None);
                            }
                        }
                        Some(None) => {}
                    }
                }
            }
        }
        types
    }

    fn defined_local(statement: &SemanticStatement) -> Option<i32> {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return None;
        };
        match &target.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    fn exception_targets(graph: &ControlFlowGraph, block: i32) -> Vec<i32> {
        graph
            .nodes()
            .get(&block)
            .map(|node| {
                node.successors()
                    .iter()
                    .filter(|edge| edge.kind == StructuredEdgeKind::Exception)
                    .map(|edge| edge.target)
                    .collect()
            })
            .unwrap_or_default()
    }

    fn normal_targets(graph: &ControlFlowGraph, block: i32) -> Vec<i32> {
        graph
            .nodes()
            .get(&block)
            .map(|node| {
                node.successors()
                    .iter()
                    .filter(|edge| edge.kind != StructuredEdgeKind::Exception)
                    .map(|edge| edge.target)
                    .collect()
            })
            .unwrap_or_default()
    }

    /// 块入口的活跃候选局部（异常落地点的入口活跃集在受保护块内处处活跃）。迭代不收敛时返回 null。
    fn live_in(
        order: &[i32],
        graph: &ControlFlowGraph,
        blocks: &HashMap<i32, SemanticBlock>,
        candidates: &HashSet<i32>,
    ) -> Option<HashMap<i32, HashSet<i32>>> {
        let mut live_in: HashMap<i32, HashSet<i32>> =
            order.iter().map(|id| (*id, HashSet::new())).collect();
        for _round in 0..256 {
            let mut changed = false;
            for position in (0..order.len()).rev() {
                let id = order[position];
                let mut live = Self::live_out(graph, id, &live_in);
                let thrown = Self::thrown(graph, id, &live_in);
                let statements = &blocks[&id].statements;
                let anywhere = !thrown.is_empty() && !statements.iter().any(Self::may_throw);
                if anywhere {
                    live.extend(thrown.iter().copied());
                }
                for index in (0..statements.len()).rev() {
                    Self::step(&statements[index], &mut live, candidates);
                    if anywhere || Self::may_throw(&statements[index]) {
                        live.extend(thrown.iter().copied());
                    }
                }
                if live_in.get(&id) != Some(&live) {
                    live_in.insert(id, live);
                    changed = true;
                }
            }
            if !changed {
                return Some(live_in);
            }
        }
        None
    }

    fn live_out(
        graph: &ControlFlowGraph,
        block: i32,
        live_in: &HashMap<i32, HashSet<i32>>,
    ) -> HashSet<i32> {
        let mut live: HashSet<i32> = HashSet::new();
        for target in Self::normal_targets(graph, block) {
            if let Some(set) = live_in.get(&target) {
                live.extend(set.iter().copied());
            }
        }
        live
    }

    fn thrown(
        graph: &ControlFlowGraph,
        block: i32,
        live_in: &HashMap<i32, HashSet<i32>>,
    ) -> HashSet<i32> {
        let mut live: HashSet<i32> = HashSet::new();
        for target in Self::exception_targets(graph, block) {
            if let Some(set) = live_in.get(&target) {
                live.extend(set.iter().copied());
            }
        }
        live
    }

    /// 逆着一条语句走一步：先去掉它定义的，再加上它读的。
    fn step(statement: &SemanticStatement, live: &mut HashSet<i32>, candidates: &HashSet<i32>) {
        if let Some(defined) = Self::defined_local(statement) {
            live.remove(&defined);
        }
        for read in read_locals(statement) {
            if candidates.contains(&read) {
                live.insert(read);
            }
        }
    }

    /// 干扰边：每次定义 <c>a</c> 之后仍活跃的 <c>b</c>；拷贝 <c>a = b</c> 不连 <c>a</c>–<c>b</c>，也不连和 <c>b</c> 同值的局部（`CopyValues`）：
    /// 寄存器分配把一个值转手几次（<c>c = a; d = a; … e = a; e = d; a = e</c>）时，这几个名字活跃区间互相重叠，值却一直是同一个。
    /// 入口活跃的局部彼此相连（它们都在入口处“被定义”为各自的进入值）。
    fn interference(
        order: &[i32],
        graph: &ControlFlowGraph,
        blocks: &HashMap<i32, SemanticBlock>,
        candidates: &HashSet<i32>,
        live_in: &HashMap<i32, HashSet<i32>>,
    ) -> HashMap<i32, HashSet<i32>> {
        fn edge(neighbors: &mut HashMap<i32, HashSet<i32>>, a: i32, b: i32) {
            if a == b {
                return;
            }
            neighbors.entry(a).or_default().insert(b);
            neighbors.entry(b).or_default().insert(a);
        }

        let constants_in = Self::constants_in(order, graph, blocks, candidates);
        let copy_values = Self::copy_values(order, graph, blocks, candidates, live_in);
        let mut neighbors: HashMap<i32, HashSet<i32>> = HashMap::new();
        for id in order {
            let mut live = Self::live_out(graph, *id, live_in);
            let thrown = Self::thrown(graph, *id, live_in);
            let statements = &blocks[id].statements;
            let anywhere = !thrown.is_empty() && !statements.iter().any(Self::may_throw);
            if anywhere {
                live.extend(thrown.iter().copied());
            }

            // 各定义之后确知的常量（只在定义得到常量的那几句留一份）。
            let mut known: HashMap<i32, SemanticExpression> = constants_in
                .as_ref()
                .and_then(|map| map.get(id))
                .cloned()
                .unwrap_or_default();
            let mut after: HashMap<usize, HashMap<i32, SemanticExpression>> = HashMap::new();
            for (index, statement) in statements.iter().enumerate() {
                Self::track(statement, &mut known, candidates);
                if let Some(assigned) = Self::defined_local(statement)
                    && known.contains_key(&assigned)
                {
                    after.insert(index, known.clone());
                }
            }

            for index in (0..statements.len()).rev() {
                let statement = &statements[index];
                if let Some(defined) = Self::defined_local(statement)
                    && candidates.contains(&defined)
                {
                    let copied: Option<i32> = match &statement.kind {
                        SemanticStatementKind::Assign {
                            value: value_expression,
                            ..
                        } => match &value_expression.kind {
                            SemanticExpressionKind::Local { id: source_id, .. } => Some(*source_id),
                            _ => None,
                        },
                        _ => None,
                    };
                    let values = after.get(&index);
                    for other in live.iter().copied().collect::<Vec<_>>() {
                        let same_copied_value = copied.is_some_and(|from| {
                            copy_values.get(&from).is_some_and(|value| {
                                copy_values.get(&other).copied().unwrap_or(-1) == *value
                            })
                        });
                        let same_constant_value = values.is_some_and(|values| {
                            values.get(&other).is_some_and(|theirs| {
                                values
                                    .get(&defined)
                                    .is_some_and(|mine| Self::same_constant(mine, theirs))
                            })
                        });
                        if Some(other) != copied && !same_copied_value && !same_constant_value {
                            edge(&mut neighbors, defined, other);
                        }
                    }
                }

                Self::step(statement, &mut live, candidates);
                if anywhere || Self::may_throw(statement) {
                    live.extend(thrown.iter().copied());
                }
            }
        }

        let entering = live_in
            .get(&graph.entry_block())
            .cloned()
            .unwrap_or_default();
        for a in entering.iter() {
            for b in entering.iter() {
                edge(&mut neighbors, *a, *b);
            }
        }

        neighbors
    }

    /// 拷贝网上每个局部装的是哪一个值（根局部的编号）：乐观地算，所有定义都是拷贝、来源都是同一个值的局部就是那个值；有别的定义的局部自己是根。
    /// 根重新算了一次（不是从同一个值抄来的定义）时还有同值的局部活着，那个局部装的是上一次的值：这一网都不算（经典的丢拷贝问题）。没有同伴的局部不出现。
    fn copy_values(
        order: &[i32],
        graph: &ControlFlowGraph,
        blocks: &HashMap<i32, SemanticBlock>,
        candidates: &HashSet<i32>,
        live_in: &HashMap<i32, HashSet<i32>>,
    ) -> HashMap<i32, i32> {
        let mut sources: HashMap<i32, HashSet<i32>> = HashMap::new();
        let mut roots: HashSet<i32> = HashSet::new();
        for id in order {
            for statement in blocks[id].statements.iter() {
                let Some(defined) = Self::defined_local(statement) else {
                    continue;
                };
                if !candidates.contains(&defined) {
                    continue;
                }
                let copied_source: Option<i32> = match &statement.kind {
                    SemanticStatementKind::Assign { value, .. } => match &value.kind {
                        SemanticExpressionKind::Local { id: source_id, .. } => Some(*source_id),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(source_id) = copied_source.filter(|source| candidates.contains(source))
                {
                    if source_id != defined {
                        sources.entry(defined).or_default().insert(source_id);
                    }
                } else {
                    roots.insert(defined);
                }
            }
        }

        if sources.is_empty() {
            return HashMap::new();
        }

        let mut values: HashMap<i32, i32> = HashMap::new();
        for root in roots.iter() {
            values.insert(*root, *root);
        }

        // 只往下走：未知 → 某个值 → 自己是根，所以一定收敛。
        let mut changed = true;
        while changed {
            changed = false;
            let snapshot: Vec<(i32, HashSet<i32>)> = sources
                .iter()
                .map(|(local, from)| (*local, from.clone()))
                .collect();
            for (local, from) in snapshot {
                if roots.contains(&local) {
                    continue;
                }
                let mut met: Option<i32> = None;
                let mut conflict = false;
                for source in &from {
                    if let Some(value) = values.get(source) {
                        conflict |= met.is_some_and(|seen| seen != *value);
                        met = Some(*value);
                    }
                }
                if conflict {
                    roots.insert(local);
                    values.insert(local, local);
                    changed = true;
                } else if let Some(only) = met
                    && values.get(&local).copied().unwrap_or(-1) != only
                {
                    values.insert(local, only);
                    changed = true;
                }
            }
        }

        // 根的每次重新计算：同值的局部不能还活着。
        let mut stale: HashSet<i32> = HashSet::new();
        for id in order {
            let mut live = Self::live_out(graph, *id, live_in);
            let thrown = Self::thrown(graph, *id, live_in);
            let statements = &blocks[id].statements;
            let anywhere = !thrown.is_empty() && !statements.iter().any(Self::may_throw);
            if anywhere {
                live.extend(thrown.iter().copied());
            }

            for index in (0..statements.len()).rev() {
                let statement = &statements[index];
                // 抄来的也可能是新值：根局部从别的值抄（`i = next`）同样算重新计算，只有从同一个值抄才不是。
                let recomputed = Self::defined_local(statement).is_some_and(|defined| {
                    values.get(&defined).is_some_and(|value| {
                        let copied_from_same = match &statement.kind {
                            SemanticStatementKind::Assign {
                                value: assigned, ..
                            } => match &assigned.kind {
                                SemanticExpressionKind::Local {
                                    id: copied_from, ..
                                } => values.get(copied_from).copied().unwrap_or(-1) == *value,
                                _ => false,
                            },
                            _ => false,
                        };
                        !copied_from_same
                            && live.iter().any(|other| {
                                *other != defined
                                    && values.get(other).copied().unwrap_or(-1) == *value
                            })
                    })
                });
                if recomputed
                    && let Some(defined) = Self::defined_local(statement)
                    && let Some(value) = values.get(&defined)
                {
                    stale.insert(*value);
                }

                Self::step(statement, &mut live, candidates);
                if anywhere || Self::may_throw(statement) {
                    live.extend(thrown.iter().copied());
                }
            }
        }

        values
            .into_iter()
            .filter(|(_, value)| !stale.contains(value))
            .collect()
    }

    /// 每块入口各候选局部确知的常量：可达的前驱出口都是同一个常量才算；异常落地点一律不知道。没有前驱的入口块什么都不知道；
    /// 入口块是循环头时，在它开头活着的局部在方法入口就活着，早已不是候选，从回边带来的值没人用得上。
    /// 只有赋常量、拷贝确知常量的局部会留下值。迭代不收敛时返回 null（谁的值都不知道）。
    fn constants_in(
        order: &[i32],
        graph: &ControlFlowGraph,
        blocks: &HashMap<i32, SemanticBlock>,
        candidates: &HashSet<i32>,
    ) -> Option<HashMap<i32, HashMap<i32, SemanticExpression>>> {
        let mut outs: HashMap<i32, HashMap<i32, SemanticExpression>> = HashMap::new();
        let mut ins: HashMap<i32, HashMap<i32, SemanticExpression>> = HashMap::new();
        for _round in 0..256 {
            let mut changed = false;
            for id in order {
                let predecessors: Vec<(i32, StructuredEdgeKind)> = graph
                    .nodes()
                    .get(id)
                    .map(|node| {
                        node.predecessors()
                            .iter()
                            .map(|edge| (edge.source, edge.kind))
                            .collect()
                    })
                    .unwrap_or_default();
                let mut state: Option<HashMap<i32, SemanticExpression>> = None;
                if predecessors
                    .iter()
                    .all(|(_, kind)| *kind != StructuredEdgeKind::Exception)
                {
                    // 还没算出出口的前驱先不管（乐观初值），收敛时都已算到。
                    for (source, _) in &predecessors {
                        let Some(incoming) = outs.get(source) else {
                            continue;
                        };
                        state = Some(match state {
                            None => incoming.clone(),
                            Some(state) => state
                                .into_iter()
                                .filter(|(key, value)| {
                                    incoming
                                        .get(key)
                                        .is_some_and(|other| Self::same_constant(value, other))
                                })
                                .collect(),
                        });
                    }
                }

                let mut state = state.unwrap_or_default();
                ins.insert(*id, state.clone());
                for statement in blocks[id].statements.iter() {
                    Self::track(statement, &mut state, candidates);
                }

                let same_as_before = outs
                    .get(id)
                    .is_some_and(|previous| Self::same_state(previous, &state));
                if !same_as_before {
                    outs.insert(*id, state);
                    changed = true;
                }
            }
            if !changed {
                return Some(ins);
            }
        }
        None
    }

    fn same_state(
        left: &HashMap<i32, SemanticExpression>,
        right: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        left.len() == right.len()
            && left.iter().all(|(key, value)| {
                right
                    .get(key)
                    .is_some_and(|other| Self::same_constant(value, other))
            })
    }

    /// 顺着一条语句更新确知常量：赋常量或拷贝确知常量的候选局部得到那个值，别的定义让它不再确知。
    fn track(
        statement: &SemanticStatement,
        known: &mut HashMap<i32, SemanticExpression>,
        candidates: &HashSet<i32>,
    ) {
        let Some(defined) = Self::defined_local(statement) else {
            return;
        };
        if !candidates.contains(&defined) {
            return;
        }

        let value: Option<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => match &value.kind {
                SemanticExpressionKind::Constant { .. } => Some((**value).clone()),
                SemanticExpressionKind::Local { id: source_id, .. } => {
                    known.get(source_id).cloned()
                }
                _ => None,
            },
            _ => None,
        };
        match value {
            None => {
                known.remove(&defined);
            }
            Some(value) => {
                known.insert(defined, value);
            }
        }
    }

    /// 同一个值：浮点按位，整数位型按 64 位数值，其余（null、字符串）按值相等。
    fn same_constant(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Constant {
            value: left_value, ..
        } = &left.kind
        else {
            return false;
        };
        let SemanticExpressionKind::Constant {
            value: right_value, ..
        } = &right.kind
        else {
            return false;
        };
        match (left_value, right_value) {
            (ConstValue::F32(a), ConstValue::F32(b)) => a.to_bits() == b.to_bits(),
            (ConstValue::F64(a), ConstValue::F64(b)) => a.to_bits() == b.to_bits(),
            (ConstValue::F32(_), _) | (_, ConstValue::F32(_)) => false,
            (ConstValue::F64(_), _) | (_, ConstValue::F64(_)) => false,
            _ => {
                match (
                    SemanticConstants::try_int64_value(left_value),
                    SemanticConstants::try_int64_value(right_value),
                ) {
                    (Some(x), Some(y)) => x == y,
                    _ => left_value == right_value,
                }
            }
        }
    }

    fn rename(
        method: &SemanticMethod,
        representative: &dyn Fn(i32) -> i32,
        restored: &HashMap<i32, SemanticExpression>,
        names: &HashMap<i32, String>,
    ) -> SemanticMethod {
        let map = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            let SemanticExpressionKind::Local {
                id,
                preferred_name,
                ssa_identity,
            } = &expression.kind
            else {
                return expression;
            };
            if let Some(parameter) = restored.get(id) {
                return Arc::new(parameter.clone());
            }
            let representative_id = representative(*id);
            let name: Option<String> = names
                .get(&representative_id)
                .cloned()
                .or_else(|| preferred_name.as_ref().map(|name| name.to_string()));
            if representative_id != *id || name.as_deref() != preferred_name.as_deref() {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: representative_id,
                        preferred_name: name.map(Arc::from),
                        ssa_identity: *ssa_identity,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            expression
        };

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in method.blocks.iter() {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                // C# `SemanticExpressionRewrite.Statement(statement, Map)`：descendIntoLambdas 默认 false。
                let next = SemanticExpressionRewrite::statement(statement, &map, false);
                let is_local_self_copy = matches!(
                    &next.kind,
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if matches!(&value.kind, SemanticExpressionKind::Local { id: source_id, .. } if target_id == source_id))
                );
                let is_parameter_self_copy = matches!(
                    &next.kind,
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Parameter { index: assigned, .. } if matches!(&value.kind, SemanticExpressionKind::Parameter { index: read, .. } if assigned == read))
                );
                if is_local_self_copy || is_parameter_self_copy {
                    changed = true;
                    continue;
                }
                changed |= next != *statement;
                statements.push(next);
            }

            result.add_block(if changed {
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            } else {
                block.clone()
            });
        }

        result.diagnostics.extend_from(&method.diagnostics);
        result
    }
}

fn find_representative(parent: &HashMap<i32, i32>, mut local: i32) -> i32 {
    while let Some(next) = parent.get(&local).copied() {
        if next == local {
            break;
        }
        local = next;
    }
    local
}

fn local_id_of(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// C# `graph.ReachableWithExceptions.Where(Nodes.ContainsKey).Where(blocks.ContainsKey).Order()`。
fn reachable_order(graph: &ControlFlowGraph, blocks: &HashMap<i32, SemanticBlock>) -> Vec<i32> {
    let mut order: Vec<i32> = graph
        .reachable_with_exceptions()
        .iter()
        .copied()
        .filter(|id| graph.nodes().contains_key(id))
        .filter(|id| blocks.contains_key(id))
        .collect();
    order.sort_unstable();
    order
}

fn bool_name(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// C# `types.GetValueOrDefault(id)?.GetType().Name`（trace 行）：无类型时为空串。
fn type_name_for_trace(ty: Option<&Option<TypeConstraint>>) -> &'static str {
    match ty {
        Some(Some(ty)) => match ty {
            TypeConstraint::Unknown { .. } => "Unknown",
            TypeConstraint::Integer { .. } => "Integer",
            TypeConstraint::Float { .. } => "Float",
            TypeConstraint::NativePointer { .. } => "NativePointer",
            TypeConstraint::ManagedReference { .. } => "ManagedReference",
            TypeConstraint::ManagedByRef { .. } => "ManagedByRef",
            TypeConstraint::ManagedValue { .. } => "ManagedValue",
            TypeConstraint::Enum { .. } => "Enum",
            TypeConstraint::FunctionPointer { .. } => "FunctionPointer",
            TypeConstraint::Conflict { .. } => "Conflict",
        },
        _ => "",
    }
}

/// C# `LocalWebSplitting.ReadLocals(statement)`（LocalWebSplitting.cs:532）：
/// 直接赋值读右边、其余读全部根；收全部 Local 编号。
fn read_locals(statement: &SemanticStatement) -> Vec<i32> {
    let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
        SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
        {
            vec![value.clone()]
        }
        _ => SemanticExpressionWalk::roots(statement),
    };
    let mut result: Vec<i32> = Vec::new();
    for root in &roots {
        for expression in SemanticExpressionWalk::all(Some(root)) {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                result.push(*id);
            }
        }
    }
    result
}

// ---------------------------------------------------------------------
// NOTE(port) 桩：尚未落地的前置文件（见文件头 NOTE）。签名与 C# 对应，
// 待对应文件落地后删除改为真实调用。

// NOTE(port): `splittable_locals` 桩已删——现直调 LocalWebSplitting::splittable_locals(.., true)。
