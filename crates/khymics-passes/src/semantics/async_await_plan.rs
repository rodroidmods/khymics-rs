//! Port of `Khymics.Decompiler/Semantics/AsyncAwaitPlan.cs`.
//!
//! 按协议锚规划 `MoveNext` 里的每一个 await。awaiter 的 `GetAwaiter` / `IsCompleted` / `GetResult` 都可能被
//! 内联成任意形状（值类型 awaiter、接口调用、字段读），调用名靠不住；内联消不掉的只有 Roslyn 协议写在 MoveNext 自己身上的副作用：
//! `state = k`、`<>u__N` 的写、以状态机自身为实参的 `Await*OnCompleted`、恢复块里的 `state = -1`。
//!
//! 对每个挂起点 k：
//! 1. 挂起链：从 `state = k` 起，按效果证明只有协议存储写和一次 Await*OnCompleted，然后 return。
//! 2. 恢复块：把分发按 state = k 求值，第一个写 `state = -1` 的块；它的后继（穿过 φ 拷贝块）是汇合点 J。
//! 3. 完成测试：从挂起链往回长。一个条件块算完成测试，要求一条边进挂起区、另一条边到 J，而且条件只由 awaitable / awaiter 向前推出；
//! 用户的 `if (flag) await 内联的Yield` 条件读的是用户数据，不算，await 就落在那条分支里。
//! 4. 被 await 的值：`GetAwaiter` 调用的接收者；否则是测试 / 挂起链读到的、类型按元数据声明了返回这个 awaiter 的 `GetAwaiter()` 的值。
//! 5. 结果切片：从 J 起，读 awaiter 存储的语句归协议（内联的 GetResult）。结果值在切片之外才被读，读它的语句是用户代码，切片停在那里。
//!
//! NOTE(port): C# 用引用身份的字典/集合（`ReferenceEqualityComparer`）记语句；
//! 本文件用值相等（`SemanticStatement` 的 Eq/Hash），同形语句在不同块可能互相
//! 遮蔽——与 C# 的差别仅在重复同形语句上，留待引用身份表接入时校准。
//! `DeclaresAwaiter`/`ResultTypeOf` 的 C# 向下转型（`fields as IMethodReturnTypeLookup`）
//! 在 Rust 里没有等价物：用 `IInstanceFieldLookup::method_return_type` 代替
//! `MethodReturnTypeDefinition`（两者在 `SameDefinition` 比较下对声明了 GetAwaiter 的
//! 类型等价，泛型实参一侧可能略有出入）。Trace 输出（IL2CPP_TRACE_ASYNC）省略。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::async_state_machine_folding::AsyncStateMachineFolding;
use super::async_state_machine_graph::{AsyncStateMachineGraph, ISwitchStructureProvider};
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::semantic_variable_writes::SemanticVariableWrites;
use super::straight_line_merge::statement_successors;

const MAXIMUM_DEPTH: usize = 16;

/// 一次 await：在 `head` 块的 `anchor` 处放 `await`，然后跳到 `continuation`。
#[derive(Clone, Debug)]
pub struct Site {
    pub state: i32,
    pub head: i32,
    pub anchor: SemanticStatement,
    pub continuation: i32,
    pub awaitable: SemanticExpression,
    /// 切片里定义的局部：哪个在切片之外被读，哪个就是 await 的结果。
    pub defined: HashSet<i32>,
    /// await 可能抛出的落地点：测试区与切片里所有块的异常边之并。
    pub exceptions: Arc<[i32]>,
}

#[derive(Clone, Debug, Default)]
pub struct AsyncAwaitPlan {
    anchors: HashMap<SemanticStatement, usize>,
    sites: Vec<Site>,
    /// 规划时认定属于协议的语句（内联的 IsCompleted / GetResult 等），重建时跳过。
    pub excised: HashSet<SemanticStatement>,
    /// 切片里按 awaiter 分叉的条件：两臂都是内联的 GetResult，重建时直接跳到汇合点。
    pub slice_jumps: HashMap<SemanticStatement, i32>,
    /// 保留臂里直接读 `awaiter.task.result` 子字段时，用单颗 await 结果局部代换整颗结果字段读。
    pub result_substitutions: HashMap<i32, (SemanticExpression, SemanticExpression)>,
    /// 规划阶段需要原地改写的语句。
    pub statement_replacements: HashMap<SemanticStatement, SemanticStatement>,
    /// awaiter 存储的局部：写它们的语句在没有别人读时一并摘掉。
    pub awaiter_locals: HashSet<i32>,
    /// 是否在规划中切除了由 `GetAwaiter()` 定义的 awaiter 局部。
    pub has_excised_get_awaiter: bool,
}

impl AsyncAwaitPlan {
    pub fn new() -> Self {
        Self::default()
    }

    /// 规划阶段合成的局部最大编号（供重建期 `HoistedLocals` 避开，防止 ID 碰撞）。
    pub fn max_synthesized_local_id(&self) -> i32 {
        let mut max: i32 = -1;
        for (_, replacement) in self.result_substitutions.values() {
            if let SemanticExpressionKind::Local { id, .. } = &replacement.kind {
                max = max.max(*id);
            }
        }
        for replacement in self.statement_replacements.values() {
            if let SemanticStatementKind::Assign { target, .. } = &replacement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    max = max.max(*id);
                }
            }
        }
        max
    }

    pub fn sites(&self) -> &[Site] {
        &self.sites
    }

    pub fn anchors(&self) -> &HashMap<SemanticStatement, usize> {
        &self.anchors
    }

    pub fn site_at(&self, statement: &SemanticStatement) -> Option<&Site> {
        self.anchors.get(statement).map(|index| &self.sites[*index])
    }

    /// C# `internal static bool SameGetResultCall`：按引用相同、或同名同形调用。
    pub fn same_get_result_call(node: &SemanticExpression, target: &SemanticExpression) -> bool {
        if crate::semantics::async_state_machine_folding::method_name(node)
            == crate::semantics::async_state_machine_folding::method_name(target)
        {
            // 调用形状比较（接收者与实参结构相等）。
            match (&node.kind, &target.kind) {
                (
                    SemanticExpressionKind::Call {
                        receiver: ar,
                        arguments: aa,
                        ..
                    },
                    SemanticExpressionKind::Call {
                        receiver: br,
                        arguments: ba,
                        ..
                    },
                ) => {
                    return aa.len() == ba.len()
                        && match (ar, br) {
                            (None, None) => true,
                            (Some(a), Some(b)) => {
                                super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                    a, b,
                                )
                            }
                            _ => false,
                        }
                        && aa.iter().zip(ba.iter()).all(|(a, b)| {
                            super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                &Arc::new(a.clone()),
                                &Arc::new(b.clone()),
                            )
                        });
                }
                _ => {}
            }
        }
        super::semantic_definitions::SemanticDefinitions::structurally_equal(
            &Arc::new(node.clone()),
            &Arc::new(target.clone()),
        )
    }

    /// C# `Build(moveNext, blocks, fields, switches, out string? reject) -> AsyncAwaitPlan?`，
    /// Rust 用 `(Option<plan>, Option<reject>)` 元组对应 `out` 参数。
    pub fn build(
        move_next: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        fields: Option<&dyn IInstanceFieldLookup>,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> (Option<AsyncAwaitPlan>, Option<String>) {
        let mut plan = AsyncAwaitPlan::new();
        let mut builder = Builder::new(move_next, blocks, fields, switches);
        for block in &move_next.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                // Roslyn 给普通 await 分配 state >= 0，给 IAsyncEnumerable<T> 中 finally/DisposeAsync 内的 await 分配负状态（-4, -5, ...）；
                // 仅跳过运行态 -1、完成态 -2 与异步迭代器初始态 -3。
                let Some(state) = AsyncStateMachineGraph::state_written(statement) else {
                    continue;
                };
                if matches!(state, -1 | -2 | -3) {
                    continue;
                }
                match builder.add(block, index, state, &mut plan) {
                    Ok(()) => {}
                    Err(reject) => return (None, Some(reject)),
                }
            }
        }
        match builder.finish(&plan) {
            Ok(()) => (Some(plan), None),
            Err(reject) => (None, Some(reject)),
        }
    }
}

#[derive(Clone)]
struct AwaitFacts {
    awaiter_locals: HashSet<i32>,
    awaiter_type: Option<TypeKey>,
    payloads: Vec<SemanticExpression>,
    awaitable_type: Option<TypeKey>,
}

struct TestRegion {
    head: i32,
    blocks: HashSet<i32>,
}

struct Builder<'a> {
    move_next: &'a SemanticMethod,
    blocks: &'a HashMap<i32, SemanticBlock>,
    fields: Option<&'a dyn IInstanceFieldLookup>,
    switches: Option<&'a dyn ISwitchStructureProvider>,
    predecessors: HashMap<i32, Vec<i32>>,
    slice_blocks: HashSet<i32>,
    protocol_edges: HashSet<i32>,
    /// 按 state 分发进恢复块的那条边（分发块 → 恢复块）。
    protocol_entries: HashSet<(i32, i32)>,
    post_dominators: HashMap<i32, i32>,
    definitions: HashMap<i32, Vec<SemanticExpression>>,
    following: std::cell::RefCell<HashSet<i32>>,
    next_synth_local: i32,
}

impl<'a> Builder<'a> {
    fn new(
        move_next: &'a SemanticMethod,
        blocks: &'a HashMap<i32, SemanticBlock>,
        fields: Option<&'a dyn IInstanceFieldLookup>,
        switches: Option<&'a dyn ISwitchStructureProvider>,
    ) -> Self {
        Self {
            move_next,
            blocks,
            fields,
            switches,
            predecessors: Self::predecessors(move_next, switches),
            slice_blocks: HashSet::new(),
            protocol_edges: HashSet::new(),
            protocol_entries: HashSet::new(),
            post_dominators: Self::post_dominators(move_next, switches),
            definitions: Self::all_definitions(move_next),
            following: std::cell::RefCell::new(HashSet::new()),
            next_synth_local: Self::next_local_id(move_next),
        }
    }

    fn add(
        &mut self,
        suspend: &SemanticBlock,
        state_index: usize,
        state: i32,
        plan: &mut AsyncAwaitPlan,
    ) -> Result<(), String> {
        if !AsyncStateMachineGraph::is_proven_suspend_chain(
            self.blocks,
            suspend.id,
            state_index,
            Some(state),
        ) {
            // 没有 Await*OnCompleted 跟着的 state 写不是挂起点；有却证不出，形状不认识，不能摘。
            if !AsyncStateMachineGraph::reaches_builder_await(self.blocks, suspend.id) {
                return Ok(());
            }
            return Err("unproven-suspension".to_string());
        }

        let mut awaiter_locals: HashSet<i32> = HashSet::new();
        let (mut awaiter_type, payloads) =
            self.collect_suspend_facts(suspend, state_index, &mut awaiter_locals);
        // 恢复块只是佐证和 awaiter 局部的来源：分发解不开（表没解出来）时完成测试只看条件。
        let (resume_blocks, dispatched_from) = self.find_resume(state);
        let resume = resume_blocks.last().copied();
        for resumed in &resume_blocks {
            self.collect_resume_facts(*resumed, &mut awaiter_locals, &mut awaiter_type);
        }

        self.close_over_copies(&mut awaiter_locals);
        plan.awaiter_locals.extend(awaiter_locals.iter().copied());
        let mut facts = AwaitFacts {
            awaiter_locals,
            awaiter_type,
            payloads,
            awaitable_type: None,
        };

        let resume_chain: Vec<i32> = match resume {
            Some(target) => self.resume_chain(target),
            None => Vec::new(),
        };
        let Some(region) = self.grow_test_region(suspend.id, &resume_chain, &facts) else {
            return Err("multiple-test-entries".to_string());
        };

        let mut head = suspend.id;
        let mut anchor = suspend.statements[state_index].clone();
        let mut continuation: Option<i32> = resume_chain.last().copied();
        let mut exceptions: HashSet<i32> = suspend.exception_successors.iter().copied().collect();
        let mut tests: Vec<SemanticExpression> = Vec::new();
        if region.head != suspend.id {
            if let Some(test_stmt) = self.blocks[&region.head].statements.last() {
                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &test_stmt.kind
                {
                    let condition = condition.clone();
                    let (true_block, false_block) = (*true_block, *false_block);
                    head = region.head;
                    anchor = test_stmt.clone();
                    continuation = if !region.blocks.contains(&true_block) {
                        Some(true_block)
                    } else if !region.blocks.contains(&false_block) {
                        Some(false_block)
                    } else {
                        continuation
                    };
                    let mut definitions: HashSet<SemanticStatement> = HashSet::new();
                    let head_len = self.blocks[&head].statements.len();
                    self.is_derived(
                        &condition,
                        &self.blocks[&head].clone(),
                        head_len - 1,
                        &facts,
                        &mut definitions,
                        0,
                    );
                    plan.excised.extend(definitions);
                    for &id in &region.blocks {
                        self.protocol_edges.insert(id);
                        exceptions.extend(self.blocks[&id].exception_successors.iter().copied());
                        if let Some(SemanticStatementKind::ConditionalBranch {
                            condition: branch_condition,
                            true_block: bt,
                            false_block: bf,
                        }) = self.blocks[&id].statements.last().map(|stmt| &stmt.kind)
                        {
                            tests.push((**branch_condition).clone());
                            for edge in [*bt, *bf] {
                                if !region.blocks.contains(&edge) {
                                    self.protocol_edges.extend(self.chain(edge));
                                }
                            }
                        }
                    }
                    // 倒着找 awaitable：入口的测试优先。
                    tests.retain(|item| *item != *condition);
                    tests.push((*condition).clone());
                }
            }
        } else if continuation.is_none() {
            if let (Some(resumed_alone), Some(dispatch)) = (resume, dispatched_from) {
                let prefix = Self::take_resume_prefix(&self.blocks[&resumed_alone].statements);
                if !prefix.is_empty() {
                    // 挂起是无条件的：完成测试被内联消除；续点就是恢复块，前缀摘掉。
                    plan.excised.extend(prefix.iter().cloned());
                    self.slice_blocks.insert(resumed_alone);
                    self.protocol_entries.insert((dispatch, resumed_alone));
                    continuation = Some(resumed_alone);
                }
            }
        }

        let Some(next) = continuation else {
            return Err("no-completion-edge".to_string());
        };

        let mut synth_local = self.next_synth_local;
        let awaitable = self.find_awaitable(
            head,
            &anchor,
            &tests,
            &facts,
            &mut exceptions,
            plan,
            &mut synth_local,
        );
        self.next_synth_local = synth_local;
        let Some(awaitable) = awaitable else {
            return Err(format!("awaitable-not-found state={state} head=B{head}"));
        };
        facts.awaitable_type = AsyncStateMachineGraph::type_of_expr(&awaitable);

        // 切片从恢复路径与完成路径的汇合点开始：两边各自的 φ 拷贝块不算。
        let completed_chain = self.chain(next);
        let start = completed_chain
            .iter()
            .copied()
            .find(|id| resume_chain.contains(id))
            .unwrap_or_else(|| *completed_chain.last().expect("chain non-empty"));
        let mut defined: HashSet<i32> = HashSet::new();
        self.try_slice(start, &facts, &mut defined, &mut exceptions, plan)?;

        self.protocol_edges.extend(resume_blocks.iter().copied());
        let head_chain_prefix: Vec<i32> = resume_chain
            .iter()
            .copied()
            .take_while(|id| *id != start)
            .collect();
        self.protocol_edges.extend(head_chain_prefix);
        if let Some(res_id) = resume {
            self.protocol_entries.insert((res_id, start));
            for chain_id in &resume_chain {
                if *chain_id != start {
                    self.protocol_entries.insert((*chain_id, start));
                }
            }
        }

        self.protocol_edges.insert(head);
        plan.anchors.insert(anchor.clone(), plan.sites.len());
        let mut exceptions_sorted: Vec<i32> = exceptions.into_iter().collect();
        exceptions_sorted.sort_unstable();
        plan.sites.push(Site {
            state,
            head,
            anchor,
            continuation: next,
            awaitable,
            defined,
            exceptions: Arc::from(exceptions_sorted),
        });
        Ok(())
    }

    /// 切片有语句被摘时，它所在的块只能从协议边进来；否则别的路径也走这段代码，不能摘。
    fn finish(&self, plan: &AsyncAwaitPlan) -> Result<(), String> {
        let mut completion_edges = self.protocol_edges.clone();
        for site in &plan.sites {
            completion_edges.extend(self.chain(site.continuation));
        }

        for &id in &self.slice_blocks {
            let Some(block) = self.blocks.get(&id) else {
                continue;
            };
            if !block
                .statements
                .iter()
                .any(|stmt| plan.excised.contains(stmt))
            {
                continue;
            }
            if let Some(outsider) = self.predecessors.get(&id).and_then(|preds| {
                preds.iter().copied().find(|predecessor| {
                    !self.slice_blocks.contains(predecessor)
                        && !completion_edges.contains(predecessor)
                        && !self.protocol_entries.contains(&(*predecessor, id))
                })
            }) {
                return Err(format!("slice-shared-with-user-path B{id}<-B{outsider}"));
            }
        }
        Ok(())
    }

    // ---------------------------------------------------------------- 恢复

    /// 把分发按 `state = k` 求值，走到恢复前缀；返回整段恢复块序列与分发进首块的那一块。
    fn find_resume(&self, state: i32) -> (Vec<i32>, Option<i32>) {
        let mut state_locals: HashSet<i32> = HashSet::new();
        let mut current = self.move_next.entry_block_id;
        let mut previous: Option<i32> = None;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) {
            let Some(block) = self.blocks.get(&current) else {
                return (Vec::new(), None);
            };
            let block = block.clone();
            let mut next: Option<i32> = None;
            for statement in block.statements.iter() {
                if AsyncStateMachineGraph::state_written(statement) == Some(-1)
                    || Self::is_awaiter_resume_transfer(statement, None)
                {
                    let chain = self.collect_resume_block_chain(current, &mut seen);
                    return (chain, previous);
                }

                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    // 派发副本：`stateCopy = state`。
                    if AsyncStateMachineGraph::reads_state(value, &state_locals) {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            state_locals.insert(*id);
                            continue;
                        }
                    }
                    // 派发比较之后的常量传播：`x = 0` 且正是被求值的 state 时 x 也是状态副本。
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        if let Some(bits) = SemanticConstants::try_int64(value) {
                            if bits as i32 == state {
                                state_locals.insert(*id);
                            } else {
                                state_locals.remove(id);
                            }
                            continue;
                        }
                    }
                }

                match &statement.kind {
                    SemanticStatementKind::Branch { target_block } => {
                        next = Some(*target_block);
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } => {
                        if !AsyncStateMachineGraph::reads_state(condition, &state_locals) {
                            return (Vec::new(), None);
                        }
                        match AsyncStateMachineGraph::evaluate(condition, &state_locals, state) {
                            Some(taken) => {
                                next = Some(if taken { *true_block } else { *false_block })
                            }
                            None => return (Vec::new(), None),
                        }
                    }
                    SemanticStatementKind::IndirectBranch { .. } => {
                        match AsyncStateMachineGraph::table_target(
                            self.move_next,
                            &block,
                            self.switches,
                            &state_locals,
                            state,
                        ) {
                            Some(target) => next = Some(target),
                            None => return (Vec::new(), None),
                        }
                    }
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. } => {
                        return (Vec::new(), None);
                    }
                    _ => {}
                }
            }
            let Some(target) = next else {
                return (Vec::new(), None);
            };
            previous = Some(current);
            current = target;
        }
        (Vec::new(), None)
    }

    /// 从首个恢复块沿无条件跳转吸收后续纯恢复块，写完 `state = -1` 即止。
    fn collect_resume_block_chain(&self, first: i32, visited: &mut HashSet<i32>) -> Vec<i32> {
        let mut chain = vec![first];
        let mut current = first;
        let mut resume_locals: HashSet<i32> = HashSet::new();
        while chain.len() < MAXIMUM_DEPTH {
            let Some(block) = self.blocks.get(&current) else {
                break;
            };
            if block
                .statements
                .iter()
                .any(|stmt| AsyncStateMachineGraph::state_written(stmt) == Some(-1))
            {
                break;
            }
            if !Self::is_resume_prefix_block(block, &mut resume_locals) {
                break;
            }
            let SemanticStatementKind::Branch { target_block } =
                &block.statements.last().expect("non-empty").kind
            else {
                break;
            };
            let Some(next) = self.blocks.get(target_block) else {
                break;
            };
            let next_is_resume = next.statements.iter().any(|stmt| {
                AsyncStateMachineGraph::state_written(stmt) == Some(-1)
                    || Self::is_awaiter_resume_transfer(stmt, Some(&mut resume_locals))
            });
            if !next_is_resume || !visited.insert(*target_block) {
                break;
            }
            chain.push(*target_block);
            current = *target_block;
        }
        chain
    }

    fn is_resume_prefix_block(block: &SemanticBlock, resume_locals: &mut HashSet<i32>) -> bool {
        if block.statements.len() < 1 {
            return true;
        }
        block.statements[..block.statements.len() - 1]
            .iter()
            .all(|stmt| Self::is_resume_prefix(stmt, Some(resume_locals)))
    }

    fn take_resume_prefix(statements: &[SemanticStatement]) -> Vec<SemanticStatement> {
        let mut prefix = Vec::new();
        let mut resume_locals: HashSet<i32> = HashSet::new();
        for statement in statements {
            if !Self::is_resume_prefix(statement, Some(&mut resume_locals)) {
                break;
            }
            prefix.push(statement.clone());
        }
        prefix
    }

    /// Clang 常死存储消除恢复块中的 `this.<>1__state = -1`，仅留下从 `this.<>u__N` 取回 awaiter
    /// 或清零 `this.<>u__N` 的无副作用赋值；分发路径上首次出现这种协议迁移的块同样是恢复块。
    fn is_awaiter_resume_transfer(
        statement: &SemanticStatement,
        mut resume_locals: Option<&mut HashSet<i32>>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !Self::is_side_effect_free_or_value_copy(value) {
            return false;
        }
        if let SemanticExpressionKind::Field {
            key,
            is_static,
            receiver,
            ..
        } = &target.kind
        {
            if is_awaiter_field_kind(key, *is_static, receiver.as_deref()) {
                return true;
            }
        }
        let Some(written) = Self::local_storage_written(statement) else {
            return false;
        };
        if SemanticExpressionWalk::all(Some(value)).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
        }) {
            if let Some(locals) = resume_locals.as_deref_mut() {
                locals.insert(written);
            }
            return true;
        }
        if let Some(locals) = resume_locals.as_deref_mut() {
            if !locals.is_empty() {
                let locals_read: Vec<i32> = SemanticExpressionWalk::all(Some(value))
                    .iter()
                    .filter_map(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect();
                if !locals_read.is_empty() && locals_read.iter().all(|id| locals.contains(id)) {
                    locals.insert(written);
                    return true;
                }
            }
        }
        false
    }

    fn is_side_effect_free_or_value_copy(expression: &SemanticExpression) -> bool {
        AsyncStateMachineGraph::is_side_effect_free(expression)
            || matches!(&expression.kind, SemanticExpressionKind::NewObject { arguments, .. }
                if matches!(expression.ty, khymics_core::ir::TypeConstraint::ManagedValue { .. })
                    && arguments.iter().all(AsyncStateMachineGraph::is_side_effect_free))
    }

    /// 恢复块之后穿过 φ 拷贝块依次到达的块：完成路径要汇到其中一个。
    fn resume_chain(&self, resume: i32) -> Vec<i32> {
        match self.blocks[&resume]
            .statements
            .last()
            .map(|stmt| &stmt.kind)
        {
            Some(SemanticStatementKind::Branch { target_block }) => self.chain(*target_block),
            _ => Vec::new(),
        }
    }

    /// 恢复块开头的协议簿记：写状态机的协议存储（清 `<>u__N`、写 state=-1）把 `<>u__N` 读进局部。
    fn is_resume_prefix(
        statement: &SemanticStatement,
        resume_locals: Option<&mut HashSet<i32>>,
    ) -> bool {
        if AsyncStateMachineFolding::is_protocol_storage_write(statement) {
            if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                return AsyncStateMachineGraph::is_side_effect_free(value);
            }
        }
        Self::is_awaiter_resume_transfer(statement, resume_locals)
    }

    /// 恢复块（及其 φ 拷贝块）写的局部装的是 awaiter：只收集确实从 `<>u__N` 或已知 awaiter 局部读出的局部。
    fn collect_resume_facts(
        &self,
        resume: i32,
        awaiter_locals: &mut HashSet<i32>,
        awaiter_type: &mut Option<TypeKey>,
    ) {
        for statement in self.blocks[&resume].statements.iter() {
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Field {
                    key,
                    is_static,
                    receiver,
                    ..
                } = &node.kind
                {
                    if is_awaiter_field_kind(key, *is_static, receiver.as_deref())
                        && awaiter_type.is_none()
                    {
                        *awaiter_type = AsyncStateMachineGraph::type_of_expr(&node);
                    }
                }
            }
        }

        loop {
            let mut grown = false;
            for statement in self.blocks[&resume].statements.iter() {
                let Some(written) = Self::local_storage_written(statement) else {
                    continue;
                };
                if awaiter_locals.contains(&written) {
                    continue;
                }
                let rhs: Option<&SemanticExpression> = match &statement.kind {
                    SemanticStatementKind::Assign { value, .. } => Some(value),
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments.first(),
                    _ => None,
                };
                let Some(rhs) = rhs else {
                    continue;
                };
                let reads_awaiter = SemanticExpressionWalk::all(Some(&Arc::new(rhs.clone())))
                    .iter()
                    .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                        if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
                        || matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if awaiter_locals.contains(id))
                });
                if reads_awaiter {
                    grown |= awaiter_locals.insert(written);
                }
            }
            if !grown {
                break;
            }
        }
    }

    // ---------------------------------------------------------------- 挂起

    fn collect_suspend_facts(
        &self,
        suspend: &SemanticBlock,
        state_index: usize,
        awaiter_locals: &mut HashSet<i32>,
    ) -> (Option<TypeKey>, Vec<SemanticExpression>) {
        let mut awaiter_type: Option<TypeKey> = None;
        let mut payloads: Vec<SemanticExpression> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(SemanticBlock, usize)> = vec![(suspend.clone(), 0)];
        let _ = state_index;
        while let Some((block, from)) = pending.pop() {
            if !seen.insert(block.id) || seen.len() > MAXIMUM_DEPTH {
                continue;
            }
            for statement in block.statements.iter().skip(from) {
                if AsyncStateMachineGraph::is_builder_await(statement) {
                    if let SemanticStatementKind::Expression { value } = &statement.kind {
                        if let SemanticExpressionKind::Call { arguments, .. } = &value.kind {
                            if let Some(SemanticExpressionKind::Local { id, .. }) =
                                arguments.first().map(|arg| &arg.kind)
                            {
                                awaiter_locals.insert(*id);
                            }
                        }
                    }
                }

                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    // 存进 `<>u__N`（或它的子字段）的值：awaiter 的载荷，往往就是 awaitable 本身。
                    let mut field: Option<&SemanticExpression> = Some(target);
                    while let Some(SemanticExpressionKind::Field {
                        key,
                        is_static,
                        receiver,
                        ..
                    }) = field.map(|item| &item.kind)
                    {
                        if is_awaiter_field_kind(key, *is_static, receiver.as_deref()) {
                            if awaiter_type.is_none() {
                                awaiter_type = AsyncStateMachineGraph::type_of_expr(target);
                            }
                            payloads.push((**value).clone());
                            break;
                        }
                        field = receiver.as_deref();
                    }
                }
            }

            for successor in statement_successors(&block) {
                if let Some(next) = self.blocks.get(&successor) {
                    pending.push((next.clone(), 0));
                }
            }
        }
        (awaiter_type, payloads)
    }

    // ---------------------------------------------------------------- 完成测试

    /// 完成测试区：从挂起块往回收。区域只能有一个入口。
    fn grow_test_region(
        &self,
        suspend: i32,
        resume_chain: &[i32],
        facts: &AwaitFacts,
    ) -> Option<TestRegion> {
        let mut region: HashSet<i32> = HashSet::from([suspend]);
        let mut best_single_entry: HashSet<i32> = HashSet::from([suspend]);
        let mut closed: HashSet<i32> = HashSet::new();
        loop {
            let mut changed = false;
            for member in region.clone() {
                if closed.contains(&member) {
                    continue;
                }
                let Some(preds) = self.predecessors.get(&member).cloned() else {
                    continue;
                };
                for predecessor in preds {
                    if region.contains(&predecessor) {
                        continue;
                    }
                    let Some(block) = self.blocks.get(&predecessor).cloned() else {
                        continue;
                    };
                    if !self.is_test_block(&block, &region, resume_chain, facts) {
                        continue;
                    }
                    region.insert(predecessor);
                    changed = true;
                    if !self.only_test_statements(&block, facts) {
                        closed.insert(predecessor);
                    }
                    let entry_count = region
                        .iter()
                        .filter(|id| {
                            self.predecessors
                                .get(*id)
                                .is_some_and(|preds| preds.iter().any(|p| !region.contains(p)))
                                || **id == self.move_next.entry_block_id
                        })
                        .count();
                    if entry_count == 1 {
                        best_single_entry = region.clone();
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let entries: Vec<i32> = region
            .iter()
            .copied()
            .filter(|id| {
                self.predecessors
                    .get(id)
                    .is_some_and(|preds| preds.iter().any(|p| !region.contains(p)))
                    || *id == self.move_next.entry_block_id
            })
            .collect();
        if entries.is_empty() {
            return Some(TestRegion {
                head: suspend,
                blocks: region,
            });
        }
        if entries.len() > 1 {
            // 收多了：优先退回扩张过程中记录到的最大单入口测试区。
            if best_single_entry.len() > 1 {
                region = best_single_entry;
            } else if region.len() == 1 {
                return None;
            } else {
                return Some(TestRegion {
                    head: suspend,
                    blocks: HashSet::from([suspend]),
                });
            }
        }
        let entries_after: Vec<i32> = region
            .iter()
            .copied()
            .filter(|id| {
                self.predecessors
                    .get(id)
                    .is_some_and(|preds| preds.iter().any(|p| !region.contains(p)))
                    || *id == self.move_next.entry_block_id
            })
            .collect();
        if entries_after.len() != 1 {
            return if region.len() == 1 {
                None
            } else {
                Some(TestRegion {
                    head: suspend,
                    blocks: HashSet::from([suspend]),
                })
            };
        }

        let mut head = entries_after[0];
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(head) {
            let Some(block) = self.blocks.get(&head) else {
                break;
            };
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block })
                    if region.contains(target_block) =>
                {
                    region.remove(&head);
                    head = *target_block;
                }
                _ => break,
            }
        }
        Some(TestRegion {
            head,
            blocks: region,
        })
    }

    fn is_test_block(
        &self,
        block: &SemanticBlock,
        region: &HashSet<i32>,
        resume_chain: &[i32],
        facts: &AwaitFacts,
    ) -> bool {
        match block.statements.last().map(|stmt| &stmt.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => {
                region.contains(target_block) && self.only_test_statements(block, facts)
            }
            Some(SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            }) => {
                let true_in = region.contains(true_block);
                let false_in = region.contains(false_block);
                if (!true_in && !false_in) || true_block == false_block {
                    return false;
                }
                for edge in [*true_block, *false_block] {
                    if !region.contains(&edge)
                        && !resume_chain.is_empty()
                        && !self.chain(edge).iter().any(|id| resume_chain.contains(id))
                    {
                        return false;
                    }
                }
                let last_index = block.statements.len() - 1;
                let mut sink: HashSet<SemanticStatement> = HashSet::new();
                self.is_derived(condition, block, last_index, facts, &mut sink, 0)
            }
            _ => false,
        }
    }

    /// 条件的每个叶子都是 awaiter 存储 / awaitable，或由它们在本块算出来的局部。
    fn is_derived(
        &self,
        expression: &SemanticExpression,
        block: &SemanticBlock,
        before: usize,
        facts: &AwaitFacts,
        definitions: &mut HashSet<SemanticStatement>,
        depth: usize,
    ) -> bool {
        if depth > MAXIMUM_DEPTH {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Local { .. } => {
                if self.is_await_root(expression, facts) {
                    return true;
                }
                let local_id = match &expression.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                // 定义在本块之前，或沿唯一前驱往上。
                let mut from = block.clone();
                let mut from_before = before;
                let mut seen: HashSet<i32> = HashSet::new();
                loop {
                    if !seen.insert(from.id) || seen.len() > MAXIMUM_DEPTH {
                        break;
                    }
                    let mut found: Option<(SemanticStatement, SemanticExpression, usize)> = None;
                    for index in (0..from_before.min(from.statements.len())).rev() {
                        if let SemanticStatementKind::Assign { target, value } =
                            &from.statements[index].kind
                        {
                            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                            {
                                found = Some((
                                    from.statements[index].clone(),
                                    (**value).clone(),
                                    index,
                                ));
                                break;
                            }
                        }
                    }
                    if let Some((statement, value, index)) = found {
                        definitions.insert(statement);
                        return self.is_derived(
                            &value,
                            &from,
                            index,
                            facts,
                            definitions,
                            depth + 1,
                        );
                    }
                    let preds = self.predecessors.get(&from.id);
                    let Some([above]) = preds.map(|list| list.as_slice()) else {
                        break;
                    };
                    let Some(upper) = self.blocks.get(above) else {
                        break;
                    };
                    if !matches!(
                        upper.statements.last().map(|stmt| &stmt.kind),
                        Some(SemanticStatementKind::Branch { .. })
                    ) {
                        break;
                    }
                    from = upper.clone();
                    from_before = from.statements.len();
                }

                // 再往上隔着分支：这个局部的每个定义都得能推出来。
                if !self.following.borrow_mut().insert(local_id) {
                    return true;
                }
                let result = self.definitions.get(&local_id).is_some_and(|values| {
                    values.iter().all(|value| {
                        self.is_derived(value, block, 0, facts, definitions, depth + 1)
                    })
                });
                self.following.borrow_mut().remove(&local_id);
                result
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                self.is_await_related(
                    AsyncStateMachineGraph::type_of_expr(expression),
                    facts.awaiter_type.clone(),
                    facts.awaitable_type.clone(),
                ) || receiver.as_ref().is_some_and(|item| {
                    self.is_derived(item, block, before, facts, definitions, depth + 1)
                })
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                self.is_derived(left, block, before, facts, definitions, depth + 1)
                    && self.is_derived(right, block, before, facts, definitions, depth + 1)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                self.is_derived(operand, block, before, facts, definitions, depth + 1)
            }
            SemanticExpressionKind::Call {
                receiver: Some(instance),
                ..
            } => self.is_derived(instance, block, before, facts, definitions, depth + 1),
            SemanticExpressionKind::Call { arguments, .. } => match arguments.first() {
                Some(first) if !matches!(first.kind, SemanticExpressionKind::Constant { .. }) => {
                    self.is_derived(first, block, before, facts, definitions, depth + 1)
                }
                _ => false,
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                if name.starts_with("load.") {
                    arguments.iter().all(|argument| {
                        self.is_derived(argument, block, before, facts, definitions, depth + 1)
                    })
                } else if name.as_ref() == "call.unknown" {
                    match arguments.first() {
                        Some(first)
                            if !matches!(first.kind, SemanticExpressionKind::Constant { .. }) =>
                        {
                            self.is_derived(first, block, before, facts, definitions, depth + 1)
                        }
                        _ => false,
                    }
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn is_await_root(&self, local: &SemanticExpression, facts: &AwaitFacts) -> bool {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return false;
        };
        facts.awaiter_locals.contains(id)
            || self.is_await_related(
                AsyncStateMachineGraph::type_of_expr(local),
                facts.awaiter_type.clone(),
                facts.awaitable_type.clone(),
            )
            || facts
                .payloads
                .iter()
                .any(|payload| root_local(payload).is_some_and(|root| root == *id))
    }

    /// 这个类型是 awaiter 本身，或按元数据声明了返回这个 awaiter 的 `GetAwaiter()`。
    fn is_await_related(
        &self,
        ty: Option<TypeKey>,
        awaiter: Option<TypeKey>,
        awaitable: Option<TypeKey>,
    ) -> bool {
        let Some(key) = ty else {
            return false;
        };
        (awaiter.as_ref().is_some_and(|expected| {
            TypeKey::same_definition(&key, expected) || self.declares_awaiter(&key, expected)
        })) || awaitable
            .as_ref()
            .is_some_and(|source| TypeKey::same_definition(&key, source))
    }

    fn declares_awaiter(&self, awaitable: &TypeKey, awaiter: &TypeKey) -> bool {
        // NOTE(port): C# 向下转型 IMethodReturnTypeLookup 取 MethodReturnTypeDefinition；
        // Rust 用 IInstanceFieldLookup::method_return_type（见文件头）。
        self.fields.is_some_and(|fields| {
            let key = MethodKey::new(awaitable.definition(), "GetAwaiter");
            fields
                .method_return_type(&key)
                .and_then(|declared| AsyncStateMachineGraph::type_of(&declared))
                .is_some_and(|declared| TypeKey::same_definition(&declared, awaiter))
        })
    }

    /// 块里除终结符外只算测试值（无副作用取值，或能由 awaitable 推出的调用）。
    fn only_test_statements(&self, block: &SemanticBlock, facts: &AwaitFacts) -> bool {
        if block.statements.is_empty() {
            return true;
        }
        block.statements[..block.statements.len() - 1]
            .iter()
            .all(|statement| {
                matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && (AsyncStateMachineGraph::is_side_effect_free(value)
                        || self.is_derived(value, block, 0, facts, &mut HashSet::new(), 0)))
            })
    }

    // ---------------------------------------------------------------- 被 await 的值

    fn find_awaitable(
        &self,
        head: i32,
        anchor: &SemanticStatement,
        tests: &[SemanticExpression],
        facts: &AwaitFacts,
        exceptions: &mut HashSet<i32>,
        plan: &mut AsyncAwaitPlan,
        next_synth_local: &mut i32,
    ) -> Option<SemanticExpression> {
        if let Some(named) =
            self.find_get_awaiter(head, anchor, facts, exceptions, plan, next_synth_local)
        {
            return Some(named);
        }

        // 测试读到的 awaitable；挂起链存进 `<>u__N` 的载荷；写进 awaiter 局部的值。
        let mut sources: Vec<SemanticExpression> = tests.iter().rev().cloned().collect();
        let mut followed: HashSet<i32> = HashSet::new();
        let mut position = 0usize;
        while position < sources.len() && position < 64 {
            let source = sources[position].clone();
            for node in SemanticExpressionWalk::all(Some(&Arc::new(source))) {
                if let Some(value) = self.awaitable_value(&node, facts) {
                    return Some(value);
                }
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    if followed.insert(*id) {
                        for statement in self.backwards_from(head, anchor) {
                            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                            {
                                if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == *id)
                                {
                                    sources.push((**value).clone());
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            position += 1;
        }

        for candidate in facts
            .payloads
            .iter()
            .flat_map(|payload| SemanticExpressionWalk::all(Some(&Arc::new(payload.clone()))))
        {
            if let Some(value) = self.awaitable_value(&candidate, facts) {
                return Some(value);
            }
        }

        for statement in self.backwards_from(head, anchor) {
            let written_value: Option<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
                SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                    arguments.first().map(|first| Arc::new(first.clone()))
                }
                _ => None,
            };
            if let (Some(written_value), Some(written)) =
                (written_value, Self::local_storage_written(&statement))
            {
                if facts.awaiter_locals.contains(&written) {
                    for node in SemanticExpressionWalk::all(Some(&written_value)) {
                        if let Some(payload) = self.awaitable_value(&node, facts) {
                            return Some(payload);
                        }
                    }
                }
            }
        }
        None
    }

    /// 局部或字段读，类型按元数据声明了返回这个 awaiter 的 `GetAwaiter()`，而且不是 awaiter 存储本身。
    fn awaitable_value(
        &self,
        candidate: &SemanticExpression,
        facts: &AwaitFacts,
    ) -> Option<SemanticExpression> {
        if !matches!(
            candidate.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Field { .. }
        ) {
            return None;
        }
        let awaiter = facts.awaiter_type.as_ref()?;
        let ty = AsyncStateMachineGraph::type_of_expr(candidate)?;
        if TypeKey::same_definition(&ty, awaiter) || !self.declares_awaiter(&ty, awaiter) {
            return None;
        }
        // awaiter 自己肚子里的那颗 awaitable（UniTask.Awaiter 的 task）是搬进去的副本，不是被 await 的值。
        if let SemanticExpressionKind::Field { .. } = &candidate.kind {
            if AsyncStateMachineFolding::is_protocol_storage_read(candidate)
                || storage_root(candidate).is_some_and(|root| facts.awaiter_locals.contains(&root))
            {
                return None;
            }
        }
        Some(candidate.clone())
    }

    /// 只由 awaiter 局部的拷贝或 `<>u__N` 的读定义的局部也是 awaiter。
    fn close_over_copies(&self, awaiter_locals: &mut HashSet<i32>) {
        if awaiter_locals.is_empty() {
            return;
        }
        loop {
            let mut grown = false;
            for (local, values) in &self.definitions {
                if awaiter_locals.contains(local) || values.is_empty() {
                    continue;
                }
                let all_from_awaiter = values.iter().all(|value| {
                    matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if awaiter_locals.contains(id))
                        || (AsyncStateMachineGraph::is_side_effect_free(value)
                            && SemanticExpressionWalk::all(Some(&Arc::new(value.clone()))).iter().any(|node| {
                                matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                                    if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
                            }))
                });
                if all_from_awaiter {
                    grown |= awaiter_locals.insert(*local);
                }
            }
            if !grown {
                break;
            }
        }
    }

    /// 从 await 往回找 `awaiter = e.GetAwaiter()` 或 ARM64 x8 间接返回（穿过局部拷贝）。
    fn find_get_awaiter(
        &self,
        head: i32,
        anchor: &SemanticStatement,
        facts: &AwaitFacts,
        exceptions: &mut HashSet<i32>,
        plan: &mut AsyncAwaitPlan,
        next_synth_local: &mut i32,
    ) -> Option<SemanticExpression> {
        let mut aliases: HashSet<i32> = facts.awaiter_locals.clone();
        let mut copy_statements: Vec<SemanticStatement> = Vec::new();
        let mut saw_side_effect = false;
        let mut written_locals: HashSet<i32> = HashSet::new();
        let mut writes_memory = false;
        for (block_id, statement) in self.backwards_with_blocks_from(head, anchor) {
            if let Some(source) = AsyncStateMachineFolding::try_awaiter_source(&statement) {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        if !aliases.contains(id) {
                            self.record_intervening_effects(
                                &statement,
                                plan,
                                &aliases,
                                &mut saw_side_effect,
                                &mut written_locals,
                                &mut writes_memory,
                            );
                            continue;
                        }
                    }
                }
                if let Some(source_block) = self.blocks.get(&block_id) {
                    exceptions.extend(source_block.exception_successors.iter().copied());
                }
                plan.has_excised_get_awaiter = true;
                // 若 GetAwaiter() 与挂起点之间存在副作用或后续覆写了 source 依赖，原地落成临时快照。
                let source_has_side_effect = !AsyncStateMachineGraph::is_side_effect_free(&source);
                let clobbered = Self::clobbers_expression(&source, &written_locals, writes_memory);
                if (saw_side_effect && source_has_side_effect) || clobbered {
                    let synth = SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: *next_synth_local,
                            preferred_name: Some(Arc::from("task")),
                            ssa_identity: 0,
                        },
                        ty: source.ty.clone(),
                        evidence: source.evidence.clone(),
                    };
                    *next_synth_local += 1;
                    plan.statement_replacements.insert(
                        statement.clone(),
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(synth.clone()),
                                value: source.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        },
                    );
                    return Some(synth);
                }
                plan.excised.insert(statement.clone());
                return Some((*source).clone());
            }

            // ARM64 x8 间接返回（>16B 值类型 awaitable）：被调方直接把返回值写进 awaiter 帧槽。
            if let SemanticStatementKind::Expression { value } = &statement.kind {
                if let SemanticExpressionKind::Call {
                    structure_return: Some(sret),
                    ..
                } = &value.kind
                {
                    if let SemanticExpressionKind::Local { id: sret_id, .. } = &sret.kind {
                        if aliases.contains(sret_id) {
                            if let (Some(expected_awaiter), Some(returned_awaitable)) = (
                                facts.awaiter_type.as_ref(),
                                AsyncStateMachineGraph::type_of_expr(value),
                            ) {
                                if self.declares_awaiter(&returned_awaitable, expected_awaiter) {
                                    if let Some(sret_block) = self.blocks.get(&block_id) {
                                        exceptions.extend(
                                            sret_block.exception_successors.iter().copied(),
                                        );
                                    }
                                    let mut clean = (**value).clone();
                                    if let SemanticExpressionKind::Call {
                                        structure_return: slot,
                                        ..
                                    } = &mut clean.kind
                                    {
                                        *slot = None;
                                    }
                                    let clean = Arc::new(clean);
                                    plan.awaiter_locals.extend(aliases.iter().copied());
                                    if !saw_side_effect
                                        && !Self::clobbers_expression(
                                            &clean,
                                            &written_locals,
                                            writes_memory,
                                        )
                                    {
                                        plan.excised.insert(statement.clone());
                                        for copy in &copy_statements {
                                            plan.excised.insert(copy.clone());
                                        }
                                        return Some((*clean).clone());
                                    }
                                    let synth = SemanticExpression {
                                        kind: SemanticExpressionKind::Local {
                                            id: *next_synth_local,
                                            preferred_name: Some(Arc::from("task")),
                                            ssa_identity: 0,
                                        },
                                        ty: value.ty.clone(),
                                        evidence: value.evidence.clone(),
                                    };
                                    *next_synth_local += 1;
                                    plan.statement_replacements.insert(
                                        statement.clone(),
                                        SemanticStatement {
                                            kind: SemanticStatementKind::Assign {
                                                target: Arc::new(synth.clone()),
                                                value: clean,
                                            },
                                            evidence: statement.evidence.clone(),
                                        },
                                    );
                                    for copy in &copy_statements {
                                        plan.excised.insert(copy.clone());
                                    }
                                    return Some(synth);
                                }
                            }
                        }
                    }
                }
            }

            // 拷贝、按字段搬进 awaiter 局部或值类型 awaiter 构造包装：来源也是这个 awaiter 的值。
            if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                if let SemanticExpressionKind::Local { id: from_id, .. } = &value.kind {
                    if let Some(written) = Self::local_storage_written(&statement) {
                        if aliases.contains(&written) {
                            aliases.insert(*from_id);
                            copy_statements.push(statement.clone());
                            continue;
                        }
                    }
                }
                if let SemanticExpressionKind::NewObject { arguments, .. } = &value.kind {
                    if matches!(
                        value.ty,
                        khymics_core::ir::TypeConstraint::ManagedValue { .. }
                    ) && arguments.len() == 1
                    {
                        if let SemanticExpressionKind::Local {
                            id: wrapped_from, ..
                        } = &arguments[0].kind
                        {
                            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                                if let SemanticExpressionKind::Local {
                                    id: wrapper_target, ..
                                } = &target.kind
                                {
                                    if aliases.contains(wrapper_target) {
                                        aliases.insert(*wrapped_from);
                                        copy_statements.push(statement.clone());
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            self.record_intervening_effects(
                &statement,
                plan,
                &aliases,
                &mut saw_side_effect,
                &mut written_locals,
                &mut writes_memory,
            );
        }
        None
    }

    fn record_intervening_effects(
        &self,
        statement: &SemanticStatement,
        plan: &AsyncAwaitPlan,
        aliases: &HashSet<i32>,
        saw_side_effect: &mut bool,
        written_locals: &mut HashSet<i32>,
        writes_memory: &mut bool,
    ) {
        if plan.excised.contains(statement)
            || AsyncStateMachineFolding::is_bookkeeping(statement)
            || AsyncStateMachineFolding::is_protocol_storage_write(statement)
            || matches!(
                statement.kind,
                SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::IndirectBranch { .. }
            )
        {
            return;
        }

        let writes = SemanticVariableWrites::of(statement);
        written_locals.extend(writes.locals.iter().copied());
        if matches!(
            statement.kind,
            SemanticStatementKind::StoreIntrinsic { .. }
                | SemanticStatementKind::MemoryFence { .. }
        ) || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
            if matches!(target.kind,
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Dereference { .. }))
        {
            *writes_memory = true;
        }

        let is_pure_local_protocol_assign = match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                Self::is_side_effect_free_or_value_copy(value)
                    || Self::is_completed_query(value, aliases)
            }
            _ => false,
        };
        if !is_pure_local_protocol_assign {
            *saw_side_effect = true;
            *writes_memory = true;
        }
    }

    fn is_completed_query(value: &SemanticExpression, aliases: &HashSet<i32>) -> bool {
        if let SemanticExpressionKind::Call {
            display_name,
            receiver: Some(recv),
            ..
        } = &value.kind
        {
            if matches!(
                display_name.as_ref(),
                "get_IsCompleted" | "IsCompleted" | "GetStatus" | "UnsafeGetStatus"
            ) {
                if let Some(root) = storage_root(recv) {
                    return aliases.contains(&root);
                }
            }
        }
        false
    }

    fn clobbers_expression(
        expression: &SemanticExpression,
        written_locals: &HashSet<i32>,
        writes_memory: bool,
    ) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => written_locals.contains(id),
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Dereference { .. } => writes_memory,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    writes_memory
                        && matches!(
                            name.as_ref(),
                            "load.unknown" | "load.compound" | "load.compound_part"
                        )
                }
                _ => false,
            })
    }

    /// head 里 await 之前的语句（倒序），再沿唯一前驱往上。
    fn backwards_from(
        &self,
        head: i32,
        anchor: &SemanticStatement,
    ) -> impl Iterator<Item = SemanticStatement> + '_ {
        self.backwards_with_blocks_from(head, anchor)
            .into_iter()
            .map(|(_, statement)| statement)
    }

    fn backwards_with_blocks_from(
        &self,
        head: i32,
        anchor: &SemanticStatement,
    ) -> Vec<(i32, SemanticStatement)> {
        let mut result = Vec::new();
        let mut current = head;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut first = true;
        while seen.insert(current) && seen.len() <= MAXIMUM_DEPTH {
            let Some(block) = self.blocks.get(&current) else {
                break;
            };
            let end = if first {
                block
                    .statements
                    .iter()
                    .position(|stmt| stmt == anchor)
                    .unwrap_or(block.statements.len())
            } else {
                block.statements.len()
            };
            first = false;
            for index in (0..end).rev() {
                result.push((current, block.statements[index].clone()));
            }
            match self.predecessors.get(&current).map(|list| list.as_slice()) {
                Some([predecessor]) => current = *predecessor,
                _ => break,
            }
        }
        result
    }

    // ---------------------------------------------------------------- 结果切片

    /// 从 J 起的内联 GetResult：读 awaiter 存储的取值、经 awaiter 发起的调用、按 awaiter 分叉的菱形。
    fn try_slice(
        &mut self,
        start: i32,
        facts: &AwaitFacts,
        defined: &mut HashSet<i32>,
        exceptions: &mut HashSet<i32>,
        plan: &mut AsyncAwaitPlan,
    ) -> Result<(), String> {
        let mut taint: HashSet<i32> = facts.awaiter_locals.clone();
        let result_type = self.result_type_of(facts);
        let mut current = start;
        let mut visited: HashSet<i32> = HashSet::new();
        while visited.insert(current) {
            let Some(block) = self.blocks.get(&current).cloned() else {
                return Ok(());
            };
            let mut stopped = false;
            let mut terminator: Option<SemanticStatement> = None;
            for (statement_index, statement) in block.statements.iter().enumerate() {
                terminator = Some(statement.clone());
                if matches!(
                    statement.kind,
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                        | SemanticStatementKind::IndirectBranch { .. }
                        | SemanticStatementKind::Return { .. }
                        | SemanticStatementKind::Throw { .. }
                ) {
                    break;
                }
                // 续在恢复块上时它的协议前缀已经摘了。
                if plan.excised.contains(statement) {
                    continue;
                }
                if !self.try_take_slice_statement(
                    statement,
                    &mut taint,
                    defined,
                    result_type.as_ref(),
                    facts,
                ) {
                    // 汇合块开头常带一条纯局部拷贝/常量溢出，紧跟其后才是 GetResult：保留它继续扫描。
                    let is_spill = matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !taint.contains(id))
                            && matches!(value.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. }));
                    if is_spill
                        && Self::has_later_tainted_statement(
                            &block.statements,
                            statement_index + 1,
                            &taint,
                        )
                    {
                        continue;
                    }
                    stopped = true;
                    break;
                }
                plan.excised.insert(statement.clone());
                self.slice_blocks.insert(current);
                exceptions.extend(block.exception_successors.iter().copied());
            }

            if stopped {
                return Ok(());
            }

            match terminator.as_ref().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    // 下一块还有别的入口（循环头、用户汇合点）：切片到此为止。
                    match self.predecessors.get(target_block).map(|list| list.len()) {
                        Some(1) => {
                            current = *target_block;
                            continue;
                        }
                        _ => return Ok(()),
                    }
                }
                Some(SemanticStatementKind::ConditionalBranch { condition, .. }) => {
                    let condition_reads_taint = SemanticExpressionWalk::all(Some(condition)).iter().any(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if taint.contains(id))
                            || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                                if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
                    });
                    if !condition_reads_taint {
                        return Ok(());
                    }
                    let branch_statement = terminator.clone().expect("conditional terminator");
                    if self.try_substitute_direct_get_result_in_branch(
                        current,
                        &branch_statement,
                        &taint,
                        defined,
                        plan,
                    ) {
                        return Ok(());
                    }
                    if let Some(threaded) = self.try_threaded_user_test(
                        &branch_statement,
                        &taint,
                        defined,
                        exceptions,
                        facts,
                        plan,
                    ) {
                        plan.slice_jumps.insert(branch_statement.clone(), threaded);
                        self.slice_blocks.insert(current);
                        return Ok(());
                    }
                    if let Some(joined) = self.post_dominators.get(&current).copied() {
                        if self.take_arms(
                            current,
                            joined,
                            &mut taint,
                            defined,
                            exceptions,
                            result_type.as_ref(),
                            facts,
                            plan,
                        ) {
                            plan.slice_jumps.insert(branch_statement.clone(), joined);
                            self.slice_blocks.insert(current);
                            current = joined;
                            continue;
                        }
                    }
                    if self.try_collapse_inlined_get_result_split(
                        current,
                        &branch_statement,
                        &taint,
                        defined,
                        exceptions,
                        result_type.as_ref(),
                        facts,
                        plan,
                    ) {
                        return Ok(());
                    }
                    return Err(format!("slice-arm-has-user-effect B{current}"));
                }
                _ => return Ok(()),
            }
        }
        Ok(())
    }

    fn has_later_tainted_statement(
        statements: &[SemanticStatement],
        from_index: usize,
        taint: &HashSet<i32>,
    ) -> bool {
        for candidate in statements.iter().skip(from_index) {
            if matches!(
                candidate.kind,
                SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::IndirectBranch { .. }
                    | SemanticStatementKind::Return { .. }
                    | SemanticStatementKind::Throw { .. }
            ) {
                break;
            }
            if SemanticExpressionWalk::all_statement(candidate).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if taint.contains(id))
                    || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                        if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
            }) {
                return true;
            }
        }
        false
    }

    /// 直线部分的一条语句归不归切片。
    fn try_take_slice_statement(
        &self,
        statement: &SemanticStatement,
        taint: &mut HashSet<i32>,
        defined: &mut HashSet<i32>,
        result_type: Option<&TypeKey>,
        facts: &AwaitFacts,
    ) -> bool {
        let is_tainted = |expression: &SemanticExpression| -> bool {
            SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if taint.contains(id))
                    || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                        if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
            })
        };
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && is_tainted(value) =>
            {
                let target_id = match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                defined.insert(target_id);
                if AsyncStateMachineGraph::is_side_effect_free(value) {
                    let result_shaped = result_type.is_some_and(|expected| {
                        AsyncStateMachineGraph::type_of_expr(value)
                            .is_some_and(|actual| TypeKey::same_definition(expected, &actual))
                    });
                    if !result_shaped {
                        taint.insert(target_id);
                    }
                    return true;
                }
                self.is_awaiter_operation(value, &is_tainted, facts)
            }
            // 往 awaiter 存储里搬字节：只认纯值。
            SemanticStatementKind::Assign { value, .. }
                if Self::local_storage_written(statement)
                    .is_some_and(|written| taint.contains(&written))
                    && AsyncStateMachineGraph::is_side_effect_free(value) =>
            {
                true
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. }
                if Self::local_storage_written(statement)
                    .is_some_and(|written| taint.contains(&written))
                    && arguments
                        .iter()
                        .all(AsyncStateMachineGraph::is_side_effect_free) =>
            {
                true
            }
            SemanticStatementKind::Expression { value } if is_tainted(value) => {
                AsyncStateMachineGraph::is_side_effect_free(value)
                    || self.is_awaiter_operation(value, &is_tainted, facts)
            }
            _ => false,
        }
    }

    fn is_awaiter_operation(
        &self,
        value: &SemanticExpression,
        tainted: &dyn Fn(&SemanticExpression) -> bool,
        facts: &AwaitFacts,
    ) -> bool {
        match &value.kind {
            SemanticExpressionKind::Call {
                receiver: Some(receiver),
                method,
                display_name,
                ..
            } => {
                tainted(receiver)
                    && (method.as_ref().is_some_and(|key| {
                        self.is_await_related(
                            Some(key.declaring_type.clone()),
                            facts.awaiter_type.clone(),
                            facts.awaitable_type.clone(),
                        )
                    }) || matches!(
                        method
                            .as_ref()
                            .map(|key| key.name.as_ref())
                            .unwrap_or(display_name.as_ref()),
                        "GetResult"
                            | "get_IsCompleted"
                            | "OnCompleted"
                            | "UnsafeOnCompleted"
                            | "GetAwaiter"
                            | "ConfigureAwait"
                    ))
            }
            SemanticExpressionKind::Call {
                method: Some(key),
                arguments,
                ..
            } => arguments.first().is_some_and(|first| {
                tainted(first)
                    && self.is_await_related(
                        Some(key.declaring_type.clone()),
                        facts.awaiter_type.clone(),
                        facts.awaitable_type.clone(),
                    )
            }),
            // 降层把接口上的 GetResult 错解成构造时，仅当目标类型本身是 await 相关才视作协议操作。
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                ..
            } => {
                arguments.iter().any(|argument| tainted(argument))
                    && self.is_await_related(
                        Some(object_type.clone()),
                        facts.awaiter_type.clone(),
                        facts.awaitable_type.clone(),
                    )
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().any(|argument| tainted(argument))
            }
            _ => false,
        }
    }

    /// 单用前向代换把 `bool r = awaiter.GetResult(); if (r) …` 内联成 `if (awaiter.GetResult()) …` 时，
    /// 用合成结果局部替换条件里的 GetResult 调用，在当前块干净结束切片。
    fn try_substitute_direct_get_result_in_branch(
        &mut self,
        block_id: i32,
        branch: &SemanticStatement,
        taint: &HashSet<i32>,
        defined: &mut HashSet<i32>,
        plan: &mut AsyncAwaitPlan,
    ) -> bool {
        let SemanticStatementKind::ConditionalBranch { condition, .. } = &branch.kind else {
            return false;
        };
        let mut get_result_call: Option<Arc<SemanticExpression>> = None;
        for expr in SemanticExpressionWalk::all(Some(condition)) {
            if let SemanticExpressionKind::Call {
                receiver: Some(receiver),
                ..
            } = &expr.kind
            {
                if !super::async_state_machine_folding::is_method_name(&expr, &["GetResult"]) {
                    continue;
                }
                let receiver_tainted = SemanticExpressionWalk::all(Some(receiver)).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if taint.contains(id))
                        || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver: recv2, .. }
                            if is_awaiter_field_kind(key, *is_static, recv2.as_deref()))
                });
                if !receiver_tainted {
                    continue;
                }
                match &get_result_call {
                    None => get_result_call = Some(expr.clone()),
                    Some(existing) => {
                        if !AsyncAwaitPlan::same_get_result_call(existing, &expr) {
                            return false;
                        }
                    }
                }
            }
        }
        let Some(get_result_call) = get_result_call else {
            return false;
        };

        let synth = SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: self.next_synth_local,
                preferred_name: None,
                ssa_identity: 0,
            },
            ty: get_result_call.ty.clone(),
            evidence: get_result_call.evidence.clone(),
        };
        self.next_synth_local += 1;
        let synth_arc = Arc::new(synth.clone());
        let target = get_result_call.clone();
        let replaced_condition = SemanticExpressionMap::map(condition.clone(), &|node| {
            if AsyncAwaitPlan::same_get_result_call(&node, &target) {
                synth_arc.clone()
            } else {
                node
            }
        });
        let still_tainted = SemanticExpressionWalk::all(Some(&replaced_condition)).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if taint.contains(id))
                || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                    if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
        });
        if still_tainted {
            return false;
        }
        plan.result_substitutions
            .insert(block_id, ((*get_result_call).clone(), synth));
        defined.insert(self.next_synth_local - 1);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn try_threaded_user_test(
        &mut self,
        split: &SemanticStatement,
        taint: &HashSet<i32>,
        defined: &mut HashSet<i32>,
        exceptions: &mut HashSet<i32>,
        facts: &AwaitFacts,
        plan: &mut AsyncAwaitPlan,
    ) -> Option<i32> {
        let SemanticStatementKind::ConditionalBranch {
            true_block,
            false_block,
            ..
        } = &split.kind
        else {
            return None;
        };
        let first = self.blocks.get(true_block)?;
        let second = self.blocks.get(false_block)?;
        let first_test = extract_test(first)?;
        let second_test = extract_test(second)?;
        if first_test.compare_const != second_test.compare_const {
            return None;
        }
        let same_sense = first_test.negated == second_test.negated;
        let targets_match = if same_sense {
            first_test.true_block == second_test.true_block
                && first_test.false_block == second_test.false_block
        } else {
            first_test.true_block == second_test.false_block
                && first_test.false_block == second_test.true_block
        };
        if !targets_match {
            return None;
        }

        let (first_arm, first_defined) = self.arm_taint_and_defined(first, taint, facts)?;
        let (second_arm, second_defined) = self.arm_taint_and_defined(second, taint, facts)?;
        if !is_valid_subject(&first_test.subject, &first_arm, &first_defined)
            || !is_valid_subject(&second_test.subject, &second_arm, &second_defined)
        {
            return None;
        }

        // 优先续在测试操作数是臂内局部（可由 BindAwaitResults 直接代换为 await 结果）的那一臂。
        let kept_id = if matches!(&first_test.subject.kind, SemanticExpressionKind::Local { id, .. } if first_defined.contains(id))
        {
            first.id
        } else if matches!(&second_test.subject.kind, SemanticExpressionKind::Local { id, .. } if second_defined.contains(id))
        {
            second.id
        } else {
            return None;
        };

        plan.excised.extend(
            first.statements[..first.statements.len() - 1]
                .iter()
                .cloned(),
        );
        plan.excised.extend(
            second.statements[..second.statements.len() - 1]
                .iter()
                .cloned(),
        );
        defined.extend(first_defined);
        defined.extend(second_defined);
        exceptions.extend(first.exception_successors.iter().copied());
        exceptions.extend(second.exception_successors.iter().copied());
        self.slice_blocks.insert(first.id);
        self.slice_blocks.insert(second.id);
        Some(kept_id)
    }

    fn arm_taint_and_defined(
        &self,
        block: &SemanticBlock,
        taint: &HashSet<i32>,
        facts: &AwaitFacts,
    ) -> Option<(HashSet<i32>, HashSet<i32>)> {
        let mut arm = taint.clone();
        let mut defined: HashSet<i32> = HashSet::new();
        for statement in &block.statements[..block.statements.len() - 1] {
            if !self.is_arm_statement(statement, &arm, facts) {
                return None;
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    defined.insert(*id);
                    arm.insert(*id);
                }
            }
        }
        Some((arm, defined))
    }

    /// 按 awaiter 分叉的两臂到汇合点之前都是内联 GetResult：只写局部、只调经 awaiter 或臂内值发起的调用。
    #[allow(clippy::too_many_arguments)]
    fn take_arms(
        &mut self,
        split: i32,
        joined: i32,
        taint: &mut HashSet<i32>,
        defined: &mut HashSet<i32>,
        exceptions: &mut HashSet<i32>,
        result_type: Option<&TypeKey>,
        facts: &AwaitFacts,
        plan: &mut AsyncAwaitPlan,
    ) -> bool {
        let mut arm: HashSet<i32> = taint.clone();
        let mut region: Vec<SemanticBlock> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::from([split, joined]);
        let mut pending: Vec<i32> = statement_successors(&self.blocks[&split]);
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = self.blocks.get(&id).cloned() else {
                continue;
            };
            region.push(block.clone());
            pending.extend(statement_successors(&block));
            if region.len() > 64 {
                return false;
            }
        }

        // 两轮：循环里后面定义的局部前面就读。
        for _ in 0..2 {
            for statement in region.iter().flat_map(|block| block.statements.iter()) {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        arm.insert(*id);
                    }
                }
            }
        }

        // 菱形内的块只能由本次分叉或其内部块进入。
        let mut region_block_ids: HashSet<i32> = region.iter().map(|block| block.id).collect();
        region_block_ids.insert(split);
        for block in &region {
            if let Some(preds) = self.predecessors.get(&block.id) {
                if preds.iter().any(|pred| !region_block_ids.contains(pred)) {
                    return false;
                }
            }
        }

        let mut taken: Vec<SemanticStatement> = Vec::new();
        let mut arm_defined: HashSet<i32> = HashSet::new();
        for statement in region.iter().flat_map(|block| block.statements.iter()) {
            if matches!(
                statement.kind,
                SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::Throw { .. }
            ) {
                continue;
            }
            if !self.is_arm_statement(statement, &arm, facts) {
                return false;
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    arm_defined.insert(*id);
                }
            }
            taken.push(statement.clone());
        }

        // 菱形内定义且在菱形外仍有读取的局部超过 1 个时整段切除会丢结果，放弃整段切除。
        if !arm_defined.is_empty() {
            let mut region_ids: HashSet<i32> = region.iter().map(|block| block.id).collect();
            region_ids.insert(split);
            let mut live_out: HashSet<i32> = HashSet::new();
            for block in &self.move_next.blocks {
                if region_ids.contains(&block.id) {
                    continue;
                }
                for stmt in block.statements.iter() {
                    if plan.excised.contains(stmt) {
                        continue;
                    }
                    for node in value_reads_of(stmt) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            if arm_defined.contains(id) {
                                live_out.insert(*id);
                                if live_out.len() > 1 {
                                    return false;
                                }
                            }
                        }
                    }
                }
            }

            // void await 不产出结果值：菱形内若仍有外泄局部定义，那是紧随 await 之后的用户语句。
            if !live_out.is_empty()
                && result_type.is_some_and(|ty| {
                    ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void"
                })
            {
                return false;
            }

            if live_out.len() == 1 {
                if let (Some(expected_result), Some(out_id)) =
                    (result_type, live_out.iter().next().copied())
                {
                    if !(expected_result.namespace.as_ref() == "System"
                        && expected_result.name.as_ref() == "Void")
                    {
                        let mut arm_assigns: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
                        for stmt in &taken {
                            if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                    arm_assigns.entry(*id).or_default().push((**value).clone());
                                }
                            }
                        }
                        if is_projected_or_computed_from_result(
                            out_id,
                            &arm_assigns,
                            expected_result,
                            0,
                        ) {
                            return false;
                        }
                    }
                }
            }
        }

        plan.excised.extend(taken);
        defined.extend(arm_defined);
        for block in &region {
            self.slice_blocks.insert(block.id);
            exceptions.extend(block.exception_successors.iter().copied());
        }
        true
    }

    /// 内联 GetResult 的快/慢分叉：在证明分支条件是 awaiter 源的空值判别后，选最干净的一臂仅切除该臂前缀。
    #[allow(clippy::too_many_arguments)]
    fn try_collapse_inlined_get_result_split(
        &mut self,
        split_block_id: i32,
        branch: &SemanticStatement,
        taint: &HashSet<i32>,
        defined: &mut HashSet<i32>,
        exceptions: &mut HashSet<i32>,
        result_type: Option<&TypeKey>,
        facts: &AwaitFacts,
        plan: &mut AsyncAwaitPlan,
    ) -> bool {
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &branch.kind
        else {
            return false;
        };
        let Some((null_arm_id, non_null_arm_id)) =
            Self::try_extract_null_check(condition, *true_block, *false_block, taint)
        else {
            return false;
        };

        let is_void_result = result_type
            .is_none_or(|ty| ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void");
        let join_id = self.post_dominators.get(&split_block_id).copied();

        let mut next_synth = self.next_synth_local;
        let attempts = [
            ArmAttempt::FastNoSubstitution,
            ArmAttempt::SlowCall,
            ArmAttempt::FastWithSubstitution,
        ];
        for attempt in attempts {
            let outcome = match attempt {
                ArmAttempt::FastNoSubstitution => self.try_keep_fast_null_arm(
                    split_block_id,
                    null_arm_id,
                    taint,
                    result_type,
                    is_void_result,
                    facts,
                    join_id,
                    false,
                    plan,
                    &mut next_synth,
                ),
                ArmAttempt::FastWithSubstitution => self.try_keep_fast_null_arm(
                    split_block_id,
                    null_arm_id,
                    taint,
                    result_type,
                    is_void_result,
                    facts,
                    join_id,
                    true,
                    plan,
                    &mut next_synth,
                ),
                ArmAttempt::SlowCall => self.try_keep_slow_call_arm(
                    split_block_id,
                    non_null_arm_id,
                    taint,
                    result_type,
                    is_void_result,
                    facts,
                    join_id,
                    plan,
                ),
            };
            if let Some(outcome) = outcome {
                plan.excised.extend(outcome.excised);
                for touched in &outcome.touched_blocks {
                    self.slice_blocks.insert(*touched);
                }
                if let Some((sub_block, sub_target, sub_replacement)) = outcome.substitution {
                    plan.result_substitutions
                        .insert(sub_block, (sub_target, sub_replacement));
                }
                if let Some(id) = outcome.result_local {
                    defined.insert(id);
                }
                exceptions.extend(outcome.arm_exceptions);
                self.collect_arm_prefix_exceptions(non_null_arm_id, join_id, exceptions);
                self.collect_arm_prefix_exceptions(null_arm_id, join_id, exceptions);
                plan.slice_jumps
                    .insert(branch.clone(), outcome.entry_block_id);
                self.next_synth_local = next_synth;
                return true;
            }
        }
        false
    }

    fn try_extract_null_check(
        condition: &SemanticExpression,
        true_block: i32,
        false_block: i32,
        taint: &HashSet<i32>,
    ) -> Option<(i32, i32)> {
        let (subject, negated, compare_const) = Self::extract_branch_test(condition)?;
        if compare_const.is_some() {
            return None;
        }
        let is_tainted = SemanticExpressionWalk::all(Some(&Arc::new(subject.clone()))).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if taint.contains(id))
                || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                    if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
        });
        if !is_tainted || !AsyncStateMachineGraph::is_side_effect_free(&subject) {
            return None;
        }
        // negated 表示条件是 `subject == 0` / `!subject`，故 TrueBlock 是 nullArm。
        Some(if negated {
            (true_block, false_block)
        } else {
            (false_block, true_block)
        })
    }

    /// 把条件分支拆成统一形态：被测值、比较常数（布尔真假测试为 None）、是否取反。
    fn extract_branch_test(
        condition: &SemanticExpression,
    ) -> Option<(SemanticExpression, bool, Option<i64>)> {
        let mut subject = condition.clone();
        let mut negated = false;
        loop {
            match &subject.kind {
                SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
                    negated = !negated;
                    subject = (**operand).clone();
                }
                _ => break,
            }
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &subject.kind
        {
            if matches!(operator.as_ref(), "==" | "!=") {
                let (operand, value) = if let Some(value) = SemanticConstants::try_int64(right) {
                    ((**left).clone(), value)
                } else if let Some(value) = SemanticConstants::try_int64(left) {
                    ((**right).clone(), value)
                } else {
                    return None;
                };
                if value == 0 {
                    // `x == 0` 等价于 `!x`，`x != 0` 等价于 `x`。
                    if operator.as_ref() == "==" {
                        negated = !negated;
                    }
                    return subject_is_local_or_field(&operand).then_some((operand, negated, None));
                }
                let negated = if operator.as_ref() == "!=" {
                    !negated
                } else {
                    negated
                };
                return subject_is_local_or_field(&operand).then_some((
                    operand,
                    negated,
                    Some(value),
                ));
            }
        }

        subject_is_local_or_field(&subject).then_some((subject, negated, None))
    }

    fn try_keep_fast_null_arm(
        &self,
        split_block_id: i32,
        arm_id: i32,
        taint: &HashSet<i32>,
        result_type: Option<&TypeKey>,
        is_void_result: bool,
        _facts: &AwaitFacts,
        join_id: Option<i32>,
        allow_substitution: bool,
        plan: &AsyncAwaitPlan,
        next_synth_local: &mut i32,
    ) -> Option<ArmOutcome> {
        let _ = join_id;
        let arm_block = self.blocks.get(&arm_id)?.clone();

        let contains_taint = |expr: &SemanticExpression, active_taint: &HashSet<i32>| -> bool {
            SemanticExpressionWalk::all(Some(&Arc::new(expr.clone()))).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if active_taint.contains(id))
                    || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                        if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
            })
        };
        let remaining_has_taint = |block: &SemanticBlock,
                                   from_index: usize,
                                   active_taint: &HashSet<i32>,
                                   ignored: Option<&SemanticExpression>|
         -> bool {
            for stmt in block.statements.iter().skip(from_index) {
                if plan.excised.contains(stmt) {
                    continue;
                }
                let mapped_stmt;
                let effective: &SemanticStatement = match ignored {
                    Some(ignored_expr) => {
                        mapped_stmt = SemanticExpressionMap::map_statement(stmt, &|node| {
                            if super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                &node,
                                &Arc::new(ignored_expr.clone()),
                            ) {
                                Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: khymics_core::ir::ConstValue::I64(0),
                                        written_to_register: false,
                                    },
                                    ty: node.ty.clone(),
                                    evidence: node.evidence.clone(),
                                })
                            } else {
                                node
                            }
                        });
                        &mapped_stmt
                    }
                    None => stmt,
                };
                if value_reads_of(effective).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if active_taint.contains(id))
                        || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                            if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
                }) {
                    return true;
                }
            }
            false
        };

        // 情况 1：void await（或允许代换时）的纯不读臂。
        let mut pure_no_read_arm = (is_void_result || allow_substitution)
            && !remaining_has_taint(&arm_block, 0, taint, None);
        if pure_no_read_arm
            && arm_block
                .statements
                .iter()
                .filter(|stmt| !plan.excised.contains(stmt))
                .count()
                == 1
        {
            if let SemanticStatementKind::Branch { target_block } =
                &arm_block.statements.last().expect("1 stmt").kind
            {
                if let Some(jump_target) = self.blocks.get(target_block) {
                    if remaining_has_taint(jump_target, 0, taint, None) {
                        pure_no_read_arm = false;
                    }
                }
            }
        }
        if pure_no_read_arm {
            return Some(ArmOutcome {
                entry_block_id: arm_id,
                excised: Vec::new(),
                touched_blocks: HashSet::new(),
                result_local: None,
                substitution: None,
                arm_exceptions: HashSet::new(),
            });
        }

        // 需要切除或代换臂内语句时，该臂必须仅由当前分叉块进入。
        match self.predecessors.get(&arm_id).map(|list| list.as_slice()) {
            Some([sole_pred]) if *sole_pred == split_block_id => {}
            _ => return None,
        }

        // 情况 2：臂开头有取 awaiter.task.result 的纯前缀，恰好定义 1 颗整颗结果局部。
        let mut arm_taint: HashSet<i32> = taint.clone();
        let mut prefix_excised: Vec<SemanticStatement> = Vec::new();
        let mut defined_result: Option<i32> = None;
        let mut stop_index = 0usize;
        for (i, stmt) in arm_block.statements.iter().enumerate() {
            if matches!(
                stmt.kind,
                SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. }
                    | SemanticStatementKind::IndirectBranch { .. }
                    | SemanticStatementKind::Return { .. }
                    | SemanticStatementKind::Throw { .. }
            ) {
                stop_index = i;
                break;
            }
            if plan.excised.contains(stmt) {
                stop_index = i + 1;
                continue;
            }
            let is_pure_take = matches!(&stmt.kind, SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && contains_taint(value, &arm_taint)
                    && AsyncStateMachineGraph::is_side_effect_free(value));
            if !is_pure_take {
                stop_index = i;
                break;
            }
            let (target_id, value) = match &stmt.kind {
                SemanticStatementKind::Assign { target, value } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => (*id, (**value).clone()),
                    _ => unreachable!(),
                },
                _ => unreachable!(),
            };
            let value_type = AsyncStateMachineGraph::type_of_expr(&value);
            let is_whole_result = (result_type.is_some()
                && value_type.as_ref().is_some_and(|actual| {
                    TypeKey::same_definition(result_type.expect("checked"), actual)
                }))
                || (!is_void_result
                    && value_type.is_none()
                    && matches!(&value.kind, SemanticExpressionKind::Field { key, .. } if key.name.as_ref() == "result"));
            if is_whole_result {
                if defined_result.is_some_and(|existing| existing != target_id) {
                    defined_result = None;
                    break;
                }
                defined_result = Some(target_id);
                prefix_excised.push(stmt.clone());
                stop_index = i + 1;
                // 取到整颗结果后立刻停下：紧随其后的拆解与用户条件留在续体里。
                break;
            }
            if result_type.is_none() && !is_void_result && defined_result.is_none() {
                defined_result = Some(target_id);
                prefix_excised.push(stmt.clone());
                stop_index = i + 1;
                break;
            }
            prefix_excised.push(stmt.clone());
            arm_taint.insert(target_id);
            stop_index = i + 1;
        }

        if let Some(found_result) = defined_result {
            if !remaining_has_taint(&arm_block, stop_index, &arm_taint, None) {
                return Some(ArmOutcome {
                    entry_block_id: arm_id,
                    excised: prefix_excised,
                    touched_blocks: HashSet::from([arm_id]),
                    result_local: Some(found_result),
                    substitution: None,
                    arm_exceptions: arm_block.exception_successors.iter().copied().collect(),
                });
            }
        }

        // 情况 3：臂内所有对 awaiter 的读取都包含在唯一一个与 resultType 同定义的字段读下时，用合成局部代换。
        if allow_substitution {
            if let Some(expected_result) = result_type {
                let mut unique_result_expr: Option<SemanticExpression> = None;
                let mut consistent = true;
                for stmt in arm_block.statements.iter() {
                    if plan.excised.contains(stmt) {
                        continue;
                    }
                    for node in SemanticExpressionWalk::all_statement(stmt) {
                        let is_result_field =
                            matches!(&node.kind, SemanticExpressionKind::Field { .. })
                                && AsyncStateMachineGraph::is_side_effect_free(&node)
                                && AsyncStateMachineGraph::type_of_expr(&node).is_some_and(
                                    |field_type| {
                                        TypeKey::same_definition(expected_result, &field_type)
                                    },
                                )
                                && contains_taint(&node, taint);
                        if is_result_field {
                            match &unique_result_expr {
                                None => unique_result_expr = Some((*node).clone()),
                                Some(existing) => {
                                    if !super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                        &Arc::new(existing.clone()),
                                        &node,
                                    ) {
                                        consistent = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if !consistent {
                        break;
                    }
                }
                if consistent {
                    if let Some(unique) = unique_result_expr {
                        if !remaining_has_taint(&arm_block, 0, taint, Some(&unique)) {
                            let synth = SemanticExpression {
                                kind: SemanticExpressionKind::Local {
                                    id: *next_synth_local,
                                    preferred_name: None,
                                    ssa_identity: 0,
                                },
                                ty: unique.ty.clone(),
                                evidence: unique.evidence.clone(),
                            };
                            *next_synth_local += 1;
                            return Some(ArmOutcome {
                                entry_block_id: arm_id,
                                excised: Vec::new(),
                                touched_blocks: HashSet::from([arm_id]),
                                result_local: Some(synth_id(&synth)),
                                substitution: Some((arm_id, unique, synth)),
                                arm_exceptions: arm_block
                                    .exception_successors
                                    .iter()
                                    .copied()
                                    .collect(),
                            });
                        }
                    }
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn try_keep_slow_call_arm(
        &self,
        split_block_id: i32,
        arm_id: i32,
        taint: &HashSet<i32>,
        result_type: Option<&TypeKey>,
        is_void_result: bool,
        facts: &AwaitFacts,
        join_id: Option<i32>,
        plan: &AsyncAwaitPlan,
    ) -> Option<ArmOutcome> {
        let _ = (is_void_result, facts);
        let mut arm_taint: HashSet<i32> = taint.clone();
        let mut setup_locals: HashSet<i32> = HashSet::new();
        let mut current_id = arm_id;
        let mut expected_pred = split_block_id;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut saw_awaiter_call = false;
        let mut defined_result: Option<i32> = None;
        let mut excised: Vec<SemanticStatement> = Vec::new();
        let mut touched_blocks: HashSet<i32> = HashSet::new();
        let mut arm_exceptions: HashSet<i32> = HashSet::new();

        let contains_taint = |expr: &SemanticExpression, active: &HashSet<i32>| -> bool {
            SemanticExpressionWalk::all(Some(&Arc::new(expr.clone()))).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if active.contains(id))
                    || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                        if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
            })
        };

        for _hop in 0..4 {
            if !seen.insert(current_id) {
                return None;
            }
            let block = self.blocks.get(&current_id)?.clone();
            match self
                .predecessors
                .get(&current_id)
                .map(|list| list.as_slice())
            {
                Some([sole_pred]) if *sole_pred == expected_pred => {}
                _ => return None,
            }

            let mut stop_index: i64 = -1;
            for (i, stmt) in block.statements.iter().enumerate() {
                if matches!(
                    stmt.kind,
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                        | SemanticStatementKind::IndirectBranch { .. }
                        | SemanticStatementKind::Return { .. }
                        | SemanticStatementKind::Throw { .. }
                ) {
                    stop_index = i as i64;
                    break;
                }
                if plan.excised.contains(stmt) {
                    continue;
                }

                let is_call_stmt = match &stmt.kind {
                    SemanticStatementKind::Assign { value, .. }
                    | SemanticStatementKind::Expression { value } => {
                        !AsyncStateMachineGraph::is_side_effect_free(value)
                            && self.is_awaiter_operation(
                                value,
                                &|expr| contains_taint(expr, &arm_taint),
                                facts,
                            )
                    }
                    _ => false,
                };

                if is_call_stmt {
                    if saw_awaiter_call {
                        stop_index = i as i64;
                        break;
                    }
                    saw_awaiter_call = true;
                    excised.push(stmt.clone());
                    touched_blocks.insert(current_id);
                    arm_exceptions.extend(block.exception_successors.iter().copied());
                    if let SemanticStatementKind::Assign { target, .. } = &stmt.kind {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            defined_result = Some(*id);
                        }
                    }
                    stop_index = (i + 1) as i64;
                    break;
                }

                if !saw_awaiter_call {
                    let mut dummy_defined: HashSet<i32> = HashSet::new();
                    if self.try_take_slice_statement(
                        stmt,
                        &mut arm_taint,
                        &mut dummy_defined,
                        result_type,
                        facts,
                    ) {
                        excised.push(stmt.clone());
                        touched_blocks.insert(current_id);
                        arm_exceptions.extend(block.exception_successors.iter().copied());
                        continue;
                    }
                    // GetResult 调用前的纯实参准备：无副作用写进单用局部，随调用一起切除。
                    if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                        if let SemanticExpressionKind::Local { id: setup_id, .. } = &target.kind {
                            if AsyncStateMachineGraph::is_side_effect_free(value) {
                                setup_locals.insert(*setup_id);
                                excised.push(stmt.clone());
                                touched_blocks.insert(current_id);
                                arm_exceptions.extend(block.exception_successors.iter().copied());
                                continue;
                            }
                        }
                    }
                }

                stop_index = i as i64;
                break;
            }

            if !saw_awaiter_call {
                if stop_index >= 0 {
                    if let SemanticStatementKind::Branch { target_block } =
                        &block.statements[stop_index as usize].kind
                    {
                        if Some(*target_block) != join_id {
                            expected_pred = current_id;
                            current_id = *target_block;
                            continue;
                        }
                    }
                }
                return None;
            }

            // 切除的准备局部在切除块之外没有读者。
            if !setup_locals.is_empty() {
                for other in self.move_next.blocks.iter() {
                    if touched_blocks.contains(&other.id) {
                        continue;
                    }
                    for other_stmt in other.statements.iter() {
                        if !plan.excised.contains(other_stmt)
                            && SemanticExpressionWalk::all_statement(other_stmt).iter().any(|node| {
                                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if setup_locals.contains(id))
                            })
                        {
                            return None;
                        }
                    }
                }
            }

            let contains_arm_ref = |expr: &SemanticExpression| -> bool {
                SemanticExpressionWalk::all(Some(&Arc::new(expr.clone()))).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. }
                        if arm_taint.contains(id) || setup_locals.contains(id))
                        || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                            if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
                })
            };

            if (stop_index as usize) < block.statements.len() {
                if let SemanticStatementKind::Branch { target_block } =
                    &block.statements[stop_index as usize].kind
                {
                    let entry_block_id = *target_block;
                    if let Some(next_block) = self.blocks.get(&entry_block_id) {
                        if next_block.statements.iter().any(|stmt| {
                            !plan.excised.contains(stmt)
                                && SemanticExpressionWalk::all_statement(stmt)
                                    .iter()
                                    .any(|node| contains_arm_ref(&node))
                        }) {
                            return None;
                        }
                    }
                    return Some(ArmOutcome {
                        entry_block_id,
                        excised,
                        touched_blocks,
                        result_local: defined_result,
                        substitution: None,
                        arm_exceptions,
                    });
                }
            }

            for rest in block.statements.iter().skip(stop_index.max(0) as usize) {
                if !plan.excised.contains(rest)
                    && SemanticExpressionWalk::all_statement(rest)
                        .iter()
                        .any(|node| contains_arm_ref(&node))
                {
                    return None;
                }
            }
            return Some(ArmOutcome {
                entry_block_id: current_id,
                excised,
                touched_blocks,
                result_local: defined_result,
                substitution: None,
                arm_exceptions,
            });
        }
        None
    }

    fn collect_arm_prefix_exceptions(
        &self,
        start_id: i32,
        join_id: Option<i32>,
        exceptions: &mut HashSet<i32>,
    ) {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start_id];
        while let Some(id) = pending.pop() {
            if Some(id) == join_id || !seen.insert(id) || seen.len() >= 8 {
                continue;
            }
            let Some(block) = self.blocks.get(&id) else {
                continue;
            };
            exceptions.extend(block.exception_successors.iter().copied());
            if let Some(SemanticStatementKind::Branch { target_block }) =
                block.statements.last().map(|stmt| &stmt.kind)
            {
                pending.push(*target_block);
            }
        }
    }

    /// 臂里的一条语句：无副作用取值写局部 / 帧内存储；调用接收者读到 awaiter 或臂内值。
    fn is_arm_statement(
        &self,
        statement: &SemanticStatement,
        arm: &HashSet<i32>,
        facts: &AwaitFacts,
    ) -> bool {
        let reads = |expression: &SemanticExpression| -> bool {
            SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))).iter().any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. }
                    if arm.contains(id) || self.is_await_root(&node, facts))
                    || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                        if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
            })
        };
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                AsyncStateMachineGraph::is_side_effect_free(value)
                    || self.is_awaiter_operation(value, &reads, facts)
            }
            SemanticStatementKind::Expression { value } => {
                AsyncStateMachineGraph::is_side_effect_free(value)
                    || self.is_awaiter_operation(value, &reads, facts)
            }
            SemanticStatementKind::Assign { value, .. }
                if Self::local_storage_written(statement)
                    .is_some_and(|written| arm.contains(&written)) =>
            {
                AsyncStateMachineGraph::is_side_effect_free(value)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. }
                if Self::local_storage_written(statement)
                    .is_some_and(|written| arm.contains(&written)) =>
            {
                arguments
                    .iter()
                    .all(AsyncStateMachineGraph::is_side_effect_free)
            }
            _ => false,
        }
    }

    /// 按 await 模式从元数据推出的结果类型；推不出（void、未解析）时为空。
    fn result_type_of(&self, facts: &AwaitFacts) -> Option<TypeKey> {
        let awaiter = facts.awaiter_type.as_ref()?;
        let result = self.fields.and_then(|fields| {
            fields.method_return_type(&MethodKey::new(awaiter.clone(), "GetResult"))
        })?;
        match &result {
            TypeConstraint::Unknown { .. } => None,
            TypeConstraint::ManagedReference { ty: None, .. } => None,
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void" =>
            {
                None
            }
            _ => AsyncStateMachineGraph::type_of(&result),
        }
    }

    // ---------------------------------------------------------------- 图

    /// 穿过只写帧内存储的块（φ 拷贝、awaiter 的逐字段搬运）依次到达的块。
    fn chain(&self, start: i32) -> Vec<i32> {
        let mut chain = Vec::new();
        let mut current = start;
        let mut seen: HashSet<i32> = HashSet::new();
        while seen.insert(current) {
            let Some(block) = self.blocks.get(&current) else {
                break;
            };
            chain.push(current);
            let Some(last) = block.statements.last() else {
                break;
            };
            let SemanticStatementKind::Branch { target_block } = &last.kind else {
                break;
            };
            let prefix_ok =
                block.statements[..block.statements.len() - 1]
                    .iter()
                    .all(|statement| {
                        matches!(&statement.kind, SemanticStatementKind::Assign { value, .. }
                    if Self::local_storage_written(statement).is_some()
                        && AsyncStateMachineGraph::is_side_effect_free(value))
                    });
            if !prefix_ok {
                break;
            }
            current = *target_block;
        }
        chain
    }

    fn predecessors(
        method: &SemanticMethod,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> HashMap<i32, Vec<i32>> {
        let reachable = Self::reachable(method, switches);
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in method
            .blocks
            .iter()
            .filter(|block| reachable.contains(&block.id))
        {
            for successor in Self::normal_successors(method, block, switches) {
                let list = predecessors.entry(successor).or_default();
                if !list.contains(&block.id) {
                    list.push(block.id);
                }
            }
        }
        predecessors
    }

    fn reachable(
        method: &SemanticMethod,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> HashSet<i32> {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![method.entry_block_id];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            pending.extend(Self::normal_successors(method, block, switches));
            pending.extend(block.exception_successors.iter().copied());
        }
        seen
    }

    fn normal_successors(
        method: &SemanticMethod,
        block: &SemanticBlock,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> Vec<i32> {
        if matches!(
            block.statements.last().map(|stmt| &stmt.kind),
            Some(SemanticStatementKind::IndirectBranch { .. })
        ) {
            if let Some(table) = switches.and_then(|provider| provider.get_switch(method, block)) {
                let mut targets: Vec<i32> =
                    table.cases.iter().map(|case| case.target_block).collect();
                targets.push(table.default_block);
                return targets;
            }
        }
        SemanticReachability::statement_successors(block)
    }

    /// 每块的直接后支配块（只看 return 出口）。
    fn post_dominators(
        method: &SemanticMethod,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> HashMap<i32, i32> {
        const EXIT: i32 = i32::MIN;
        let successors: HashMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| {
                let targets = if matches!(
                    block.statements.last().map(|stmt| &stmt.kind),
                    Some(SemanticStatementKind::Return { .. })
                ) {
                    vec![EXIT]
                } else {
                    let mut targets = Self::normal_successors(method, block, switches);
                    targets.dedup();
                    targets
                };
                (block.id, targets)
            })
            .collect();

        let mut sets: HashMap<i32, HashSet<i32>> = HashMap::new();
        loop {
            let mut changed = false;
            for block in method.blocks.iter().rev() {
                let mut meet: Option<HashSet<i32>> = None;
                for successor in &successors[&block.id] {
                    if *successor == EXIT {
                        meet = Some(HashSet::new());
                        continue;
                    }
                    let Some(next) = sets.get(successor) else {
                        continue;
                    };
                    match &mut meet {
                        None => meet = Some(next.clone()),
                        Some(current) => current.retain(|id| next.contains(id)),
                    }
                }
                let Some(mut meet) = meet else {
                    continue;
                };
                meet.insert(block.id);
                match sets.get(&block.id) {
                    Some(old) if *old == meet => {}
                    _ => {
                        sets.insert(block.id, meet);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let mut result: HashMap<i32, i32> = HashMap::new();
        for (id, set) in &sets {
            // 严格后支配者里集合最大的那个离得最近。
            let nearest = set
                .iter()
                .copied()
                .filter(|other| other != id)
                .max_by_key(|other| sets[other].len());
            if let Some(found) = nearest {
                result.insert(*id, found);
            }
        }
        result
    }

    fn all_definitions(method: &SemanticMethod) -> HashMap<i32, Vec<SemanticExpression>> {
        let mut definitions: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    definitions.entry(*id).or_default().push((**value).clone());
                }
            }
        }
        definitions
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1
    }

    /// 这条语句只写帧内存储时写到的局部。
    fn local_storage_written(statement: &SemanticStatement) -> Option<i32> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => storage_root(target),
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } => store_destination(name, arguments),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ArmAttempt {
    FastNoSubstitution,
    SlowCall,
    FastWithSubstitution,
}

struct ArmOutcome {
    entry_block_id: i32,
    excised: Vec<SemanticStatement>,
    touched_blocks: HashSet<i32>,
    result_local: Option<i32>,
    substitution: Option<(i32, SemanticExpression, SemanticExpression)>,
    arm_exceptions: HashSet<i32>,
}

struct BranchTest {
    subject: SemanticExpression,
    negated: bool,
    compare_const: Option<i64>,
    true_block: i32,
    false_block: i32,
}

fn extract_test(block: &SemanticBlock) -> Option<BranchTest> {
    let SemanticStatementKind::ConditionalBranch {
        condition,
        true_block,
        false_block,
    } = &block.statements.last()?.kind
    else {
        return None;
    };
    let (subject, negated, compare_const) = Builder::extract_branch_test(condition)?;
    Some(BranchTest {
        subject,
        negated,
        compare_const,
        true_block: *true_block,
        false_block: *false_block,
    })
}

fn subject_is_local_or_field(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Field { .. }
    )
}

fn is_valid_subject(
    subject: &SemanticExpression,
    arm_taint: &HashSet<i32>,
    arm_defined: &HashSet<i32>,
) -> bool {
    match &subject.kind {
        SemanticExpressionKind::Local { id, .. } => arm_defined.contains(id),
        _ => {
            AsyncStateMachineGraph::is_side_effect_free(subject)
                && SemanticExpressionWalk::all(Some(&Arc::new(subject.clone()))).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if arm_taint.contains(id))
                        || matches!(&node.kind, SemanticExpressionKind::Field { key, is_static, receiver, .. }
                            if is_awaiter_field_kind(key, *is_static, receiver.as_deref()))
                })
        }
    }
}

fn is_projected_or_computed_from_result(
    local_id: i32,
    assigns: &HashMap<i32, Vec<SemanticExpression>>,
    expected_result: &TypeKey,
    depth: usize,
) -> bool {
    if depth > 4 {
        return false;
    }
    let Some(values) = assigns.get(&local_id) else {
        return false;
    };
    for value in values {
        if let SemanticExpressionKind::Local { id: rhs_id, .. } = &value.kind {
            if *rhs_id != local_id
                && is_projected_or_computed_from_result(
                    *rhs_id,
                    assigns,
                    expected_result,
                    depth + 1,
                )
            {
                return true;
            }
        }
        if matches!(value.kind, SemanticExpressionKind::Binary { .. })
            || matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. }
                if matches!(operator.as_ref(), "!" | "-" | "~"))
        {
            return true;
        }
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &value.kind
        {
            if contains_result_receiver(receiver, expected_result) {
                return true;
            }
        }
    }
    false
}

fn contains_result_receiver(receiver: &SemanticExpression, expected_result: &TypeKey) -> bool {
    matches!(&receiver.ty, TypeConstraint::ManagedValue { ty, .. } if TypeKey::same_definition(ty, expected_result))
        || matches!(&receiver.kind, SemanticExpressionKind::Field { receiver: Some(outer), .. }
            if contains_result_receiver(outer, expected_result))
}

fn synth_id(expression: &SemanticExpression) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

/// `<>u__N` awaiter 字段（非静态、接收者是 this、状态机字段且含 `u__`）。
fn is_awaiter_field_kind(
    key: &khymics_core::model::FieldKey,
    is_static: bool,
    receiver: Option<&SemanticExpression>,
) -> bool {
    !is_static
        && matches!(
            receiver.map(|item| &item.kind),
            Some(SemanticExpressionKind::Parameter { index: -1, .. })
        )
        && super::compiler_generated_names::CompilerGeneratedNames::is_state_machine_field(Some(
            &key.name,
        ))
        && super::compiler_generated_names::CompilerGeneratedNames::contains_normalized(
            &key.name, "u__",
        )
}

fn root_local(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } => root_local(receiver),
        _ => None,
    }
}

fn storage_root(target: &SemanticExpression) -> Option<i32> {
    match &target.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        SemanticExpressionKind::Field {
            is_static: false,
            receiver: Some(receiver),
            ..
        } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => storage_root(receiver),
        _ => None,
    }
}

/// 规划外也要用：这条语句只写帧内存储时写到的局部。
pub(crate) fn written_local(statement: &SemanticStatement) -> Option<i32> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, .. } => storage_root(target),
        SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } => store_destination(name, arguments),
        _ => None,
    }
}

/// `store.unknown(v, 基址, 位移?)` / `store.compound(v, v2?, 基址, 位移?)` 的基址是局部时给出它。
pub(crate) fn store_destination(name: &str, arguments: &[SemanticExpression]) -> Option<i32> {
    if !name.starts_with("store.") {
        return None;
    }
    let index = store_destination_index(arguments)?;
    match &arguments[index].kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// 基址实参的下标：最后一个是常数位移时是它前面那个，否则是最后一个。
pub(crate) fn store_destination_index(arguments: &[SemanticExpression]) -> Option<usize> {
    match arguments.len() {
        0 | 1 => None,
        2 => Some(1),
        length => {
            if SemanticConstants::try_int64(&arguments[length - 1]).is_some() {
                Some(length - 2)
            } else {
                Some(length - 1)
            }
        }
    }
}

/// 语句读到的值：写局部（含值类型局部的字段、帧上 store 的地址）不算读那个局部。
pub(crate) fn value_reads_of(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } if written_local(statement).is_some() => {
            SemanticExpressionWalk::all(Some(value))
        }
        SemanticStatementKind::StoreIntrinsic { arguments, .. }
            if written_local(statement).is_some() =>
        {
            let destination = stored_destination_index_of(statement);
            arguments
                .iter()
                .enumerate()
                .filter(|(position, _)| Some(*position) != destination)
                .flat_map(|(_, argument)| {
                    SemanticExpressionWalk::all(Some(&Arc::new(argument.clone())))
                })
                .collect()
        }
        _ => SemanticExpressionWalk::all_statement(statement),
    }
}

fn stored_destination_index_of(statement: &SemanticStatement) -> Option<usize> {
    match &statement.kind {
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            store_destination_index(arguments)
        }
        _ => None,
    }
}
