//! Port of `Khymics.Decompiler/Semantics/AsyncStateMachineGraph.cs`.
//!
//! 在 async 状态机 `MoveNext` 的 CFG 上摘掉编译器簿记、保留用户控制流，得到 `async` 方法体的块图。
//!
//! Roslyn 的形状与 Unity 版本无关：入口按 `<>1__state` 分发到各 resume 标签（初值 -1 走 begin）；
//! 每个 await 是 `awaiter = e.GetAwaiter(); if (!awaiter.IsCompleted) { state = k; <>u__k = awaiter;
//! builder.AwaitUnsafeOnCompleted(ref awaiter, ref this); return; }`，完成路径落到 `awaiter.GetResult()`；
//! resume_k 是 `awaiter = <>u__k; <>u__k = default; state = -1` 再落到同一个 GetResult；整段裹在
//! `catch (Exception ex) { state = -2; builder.SetException(ex); return; }` 里；正常结束是
//! `state = -2; builder.SetResult(r); return`。
//!
//! 改写：从 begin 起沿正常边走；IsCompleted 测试直接落到完成路径（挂起块与 resume 块因此不可达，不复制）；
//! `GetResult()` 换成 `await e`；`SetResult(r)` 换成 `return r`；指向编译器 catch-all
//! 的异常边摘掉（用户自己的 try/catch 是嵌套区域，照抄）；状态机字段换回 this / 形参 / 提升的局部。
//! 认不出分发（比如跳转表）或体里没有一个 await 就放弃，启动方法保持诚实的状态机形态。
//!
//! NOTE(port): Trace 输出（IL2CPP_TRACE_ASYNC 的 Reject 原因打印与
//! `[async-hoist]` 跟踪）省略。`JumpTableSwitchProvider.LastRejectReason`
//! （Structuring 波次）在 indirect-branch 拒绝原因中以 `None` 代替。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    SyntheticNoreturn, TypeConstraint,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::async_await_plan::{AsyncAwaitPlan, store_destination_index, written_local};
use super::async_state_machine_folding::{AsyncStateMachineFolding, KickoffDisplayInit};
use super::compiler_generated_names::CompilerGeneratedNames;
use super::cxx_landing_pad_folding::CxxLandingPadFolding;
use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::loop_counter_sinking::try_int64;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::{IClosureMethodResolver, IInstanceFieldLookup};
use super::straight_line_merge::statement_successors;

/// C# `Structuring.SwitchStructure` / `ISwitchStructureProvider`：唯一定义在
/// 结构化层（Arc 形）；本文件先行给出的同名 owned 定义已删除，统一复用一份
/// （passes 内双定义合并，语义层折叠与结构化层共用同一 trait 面）。
pub use crate::structuring::structuring_options::{
    ISwitchStructureProvider, SwitchCaseStructure, SwitchStructure,
};

pub const INITIAL_STATE: i32 = -1;
pub const COMPLETED_STATE: i32 = -2;

#[derive(Clone)]
struct BlockFlowState {
    state_locals: HashSet<i32>,
    dispose_mode_locals: HashSet<i32>,
    builder_locals: HashSet<i32>,
    has_pending_yield_value: bool,
    pending_yield_state: Option<i32>,
}

impl BlockFlowState {
    fn new(
        state_locals: HashSet<i32>,
        dispose_mode_locals: HashSet<i32>,
        builder_locals: HashSet<i32>,
        has_pending_yield_value: bool,
        pending_yield_state: Option<i32>,
    ) -> Self {
        Self {
            state_locals,
            dispose_mode_locals,
            builder_locals,
            has_pending_yield_value,
            pending_yield_state,
        }
    }

    fn merge_from(&mut self, incoming: &BlockFlowState) -> bool {
        let mut changed = false;
        let before = self.state_locals.len();
        self.state_locals
            .retain(|id| incoming.state_locals.contains(id));
        changed |= self.state_locals.len() != before;

        let before = self.dispose_mode_locals.len();
        self.dispose_mode_locals
            .retain(|id| incoming.dispose_mode_locals.contains(id));
        changed |= self.dispose_mode_locals.len() != before;

        let before = self.builder_locals.len();
        self.builder_locals
            .retain(|id| incoming.builder_locals.contains(id));
        changed |= self.builder_locals.len() != before;

        if self.has_pending_yield_value && !incoming.has_pending_yield_value {
            self.has_pending_yield_value = false;
            changed = true;
        }

        if self.pending_yield_state != incoming.pending_yield_state
            && self.pending_yield_state.is_some()
        {
            self.pending_yield_state = None;
            changed = true;
        }

        changed
    }
}

pub struct AsyncStateMachineGraph;

impl AsyncStateMachineGraph {
    fn reject(_reason: &str) -> Vec<SemanticBlock> {
        Vec::new()
    }

    /// 在 MoveNext 的 CFG 上摘掉编译器簿记、保留用户控制流，得到 async 方法体的块图。
    #[allow(clippy::too_many_arguments)]
    pub fn reconstruct(
        move_next: &SemanticMethod,
        captures: &HashMap<String, SemanticExpression>,
        enclosing_this: Option<&SemanticExpression>,
        enclosing: &MethodKey,
        fields: Option<&dyn IInstanceFieldLookup>,
        switches: Option<&dyn ISwitchStructureProvider>,
        kickoff_displays: &HashMap<String, KickoffDisplayInit>,
        is_async_iterator: bool,
        closures: Option<&dyn IClosureMethodResolver>,
    ) -> Vec<SemanticBlock> {
        let blocks: HashMap<i32, SemanticBlock> = move_next
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        if blocks.is_empty() || !blocks.contains_key(&move_next.entry_block_id) {
            return Self::reject("empty-graph");
        }

        let _scope = AsyncStateMachineFolding::push_active_builder_type(
            AsyncStateMachineFolding::resolve_state_machine_builder_type(move_next, fields),
        );

        let (Some(plan), _) = AsyncAwaitPlan::build(move_next, &blocks, fields, switches) else {
            return Self::reject("unplanned");
        };

        // 若 MoveNext 仍包含未规划进任何 await 站点的 Await*OnCompleted 挂起调用，绝不输出半折残体。
        if plan.sites().is_empty()
            && blocks
                .values()
                .any(|block| block.statements.iter().any(Self::is_builder_await))
        {
            return Self::reject("unplanned-builder-await");
        }

        let base_wrapper_cache: std::cell::RefCell<HashMap<String, Option<MethodKey>>> =
            std::cell::RefCell::new(HashMap::new());
        let resolve_base_wrapper = |wrapper_expr: &SemanticExpression,
                                    cache: &mut HashMap<String, Option<MethodKey>>|
         -> Option<MethodKey> {
            let closures = closures?;
            let wrapper_name = super::async_state_machine_folding::method_name(wrapper_expr)?;
            if wrapper_name.is_empty() {
                return None;
            }
            let owner = match &wrapper_expr.kind {
                SemanticExpressionKind::Call {
                    method: Some(key), ..
                } => key.declaring_type.clone(),
                _ => enclosing.declaring_type.clone(),
            };
            let cache_key = format!("{}::{}", owner.full_name(), wrapper_name);
            if let Some(cached) = cache.get(&cache_key) {
                return cached.clone();
            }
            let ty = owner.name.replace('+', ".").replace('/', ".");
            let full_name = if owner.namespace.is_empty() {
                ty.clone()
            } else {
                format!("{}.{}", owner.namespace, ty)
            };
            let usage = if owner.assembly.is_empty() {
                format!("metadata.method::{full_name}::{wrapper_name}")
            } else {
                format!(
                    "metadata.method:{}:{}::{}",
                    owner.assembly, full_name, wrapper_name
                )
            };
            let mut target: Option<MethodKey> = None;
            if let Some(wrapper_body) = closures.resolve_closure(&usage, &enclosing.declaring_type)
            {
                // 从 `<>n__k` 包装体里提取它实际转发的基类方法调用。
                let mut calls: Vec<MethodKey> = Vec::new();
                for node in wrapper_body
                    .blocks
                    .iter()
                    .flat_map(|block| block.statements.iter())
                    .flat_map(SemanticExpressionWalk::all_statement)
                {
                    if let SemanticExpressionKind::Call {
                        method: Some(key), ..
                    } = &node.kind
                    {
                        if !DisplayClassLambdaFolding::is_async_wrapper_method(Some(&key.name))
                            && !calls.contains(key)
                        {
                            calls.push(key.clone());
                        }
                    }
                }
                if calls.len() == 1 {
                    target = Some(calls.into_iter().next().expect("one call"));
                }
            }
            cache.insert(cache_key, target.clone());
            target
        };

        let initial_state = if is_async_iterator {
            Self::infer_async_iterator_initial_state(move_next)
        } else {
            INITIAL_STATE
        };
        let await_states: HashSet<i32> = plan.sites().iter().map(|site| site.state).collect();
        let yield_resumes: HashMap<i32, i32> = if is_async_iterator {
            Self::build_async_iterator_yield_resumes(
                move_next,
                &blocks,
                switches,
                initial_state,
                &await_states,
            )
        } else {
            HashMap::new()
        };

        let catch_all_pads = Self::find_compiler_catch_all_pads(&blocks);
        let mut hoisted =
            HoistedLocals::new(move_next, captures.clone(), plan.max_synthesized_local_id());
        let initial_builder_locals = Self::collect_builder_locals(move_next, fields);
        let block_predecessors = Self::build_block_predecessors(&move_next.blocks);

        let mut order: Vec<i32> = Vec::new();
        let mut order_set: HashSet<i32> = HashSet::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        let mut queued: HashSet<i32> = HashSet::from([move_next.entry_block_id]);
        // 流敏感逐块入口状态：汇合点严格取交集。
        let mut entry_states: HashMap<i32, BlockFlowState> = HashMap::from([(
            move_next.entry_block_id,
            BlockFlowState::new(
                HashSet::new(),
                HashSet::new(),
                initial_builder_locals.clone(),
                false,
                None,
            ),
        )]);
        pending.push_back(move_next.entry_block_id);

        fn enqueue(
            target: i32,
            outgoing: BlockFlowState,
            entry_states: &mut HashMap<i32, BlockFlowState>,
            queued: &mut HashSet<i32>,
            pending: &mut VecDeque<i32>,
        ) {
            match entry_states.get_mut(&target) {
                None => {
                    entry_states.insert(target, outgoing);
                    if queued.insert(target) {
                        pending.push_back(target);
                    }
                }
                Some(existing) => {
                    if existing.merge_from(&outgoing) && queued.insert(target) {
                        pending.push_back(target);
                    }
                }
            }
        }

        let mut rewritten: HashMap<i32, Vec<SemanticStatement>> = HashMap::new();
        let mut exception_edges: HashMap<i32, Vec<i32>> = HashMap::new();
        let mut awaits: HashMap<SemanticStatement, usize> = HashMap::new();
        let mut block_await_blocks: HashMap<i32, i32> = HashMap::new();
        let mut next_block: i32 = blocks.keys().max().copied().unwrap_or(0) + 1;
        let mut cross_block_yield_local: Option<SemanticExpression> = None;
        let mut flow_iterations: usize = 0;
        let flow_limit = std::cmp::max(256, blocks.len() * 16);

        while let Some(id) = pending.pop_front() {
            queued.remove(&id);
            flow_iterations += 1;
            if flow_iterations > flow_limit {
                return Self::reject("flow-iteration-limit");
            }
            let Some(block) = blocks.get(&id).cloned() else {
                return Self::reject("missing-block");
            };
            if order_set.insert(id) {
                order.push(id);
            }
            // 重访块时清掉上次写出的 await 登记。
            if let Some(previous_statements) = rewritten.get(&id).cloned() {
                for old_stmt in &previous_statements {
                    awaits.remove(old_stmt);
                }
            }

            let mut flow = entry_states[&id].clone();
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut terminated = false;
            let kept: Vec<i32> = block
                .exception_successors
                .iter()
                .copied()
                .filter(|target| !catch_all_pads.contains(target))
                .collect();
            let mut pending_yield_value: Option<SemanticExpression> = None;
            let mut pending_yield_ev: EvidenceSet = EvidenceSet::empty();
            let mut pending_yield_state: Option<i32> = flow.pending_yield_state;

            for index in 0..block.statements.len() {
                if terminated {
                    break;
                }
                let statement = block.statements[index].clone();

                if let Some(site) = plan.site_at(&statement).cloned() {
                    let awaited_expr = hoisted.substitute_expr(&site.awaitable, enclosing_this);
                    let awaited = AsyncStateMachineFolding::rewrite_wrapper(
                        Arc::new(awaited_expr),
                        enclosing,
                        enclosing_this,
                        Some(&|expr| {
                            resolve_base_wrapper(expr, &mut base_wrapper_cache.borrow_mut())
                        }),
                    );
                    let emitted = SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Await {
                                    expression: awaited.clone(),
                                },
                                ty: Self::await_result_type(&awaited, fields).unwrap_or_else(
                                    || TypeConstraint::Unknown {
                                        evidence: statement.evidence.clone(),
                                    },
                                ),
                                evidence: statement.evidence.clone(),
                            }),
                        },
                        evidence: statement.evidence.clone(),
                    };
                    let site_index = plan
                        .sites()
                        .iter()
                        .position(|candidate| core::ptr::eq(candidate, &site))
                        .unwrap_or(usize::MAX);
                    let site_index = if site_index == usize::MAX {
                        plan.sites()
                            .iter()
                            .position(|candidate| candidate.anchor == site.anchor)
                            .unwrap_or(0)
                    } else {
                        site_index
                    };
                    awaits.insert(emitted.clone(), site_index);

                    let mut continuation_flow = flow.clone();
                    Self::propagate_bypassed_state_copies(
                        site.head,
                        site.continuation,
                        &blocks,
                        &block_predecessors,
                        &mut continuation_flow.state_locals,
                        initial_state,
                    );
                    let thrown: Vec<i32> = site
                        .exceptions
                        .iter()
                        .copied()
                        .filter(|target| !catch_all_pads.contains(target))
                        .collect();
                    let thrown_set: HashSet<i32> = thrown.iter().copied().collect();
                    let kept_set: HashSet<i32> = kept.iter().copied().collect();
                    if thrown_set == kept_set {
                        statements.push(emitted);
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: site.continuation,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        for &target in &thrown {
                            Self::propagate_bypassed_state_copies(
                                site.head,
                                target,
                                &blocks,
                                &block_predecessors,
                                &mut continuation_flow.state_locals,
                                initial_state,
                            );
                        }
                        for state_id in continuation_flow.state_locals.clone() {
                            flow.state_locals.insert(state_id);
                        }
                    } else {
                        // await 抛出的落地点比这一块多：单独成块。
                        let await_block = match block_await_blocks.get(&id) {
                            Some(existing) => *existing,
                            None => {
                                let assigned = next_block;
                                next_block += 1;
                                block_await_blocks.insert(id, assigned);
                                assigned
                            }
                        };
                        if let Some(prev_await_stmts) = rewritten.get(&await_block).cloned() {
                            for old_stmt in &prev_await_stmts {
                                awaits.remove(old_stmt);
                            }
                        }
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: await_block,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        rewritten.insert(
                            await_block,
                            vec![
                                emitted.clone(),
                                SemanticStatement {
                                    kind: SemanticStatementKind::Branch {
                                        target_block: site.continuation,
                                    },
                                    evidence: statement.evidence.clone(),
                                },
                            ],
                        );
                        exception_edges.insert(await_block, thrown.clone());
                        if order_set.insert(await_block) {
                            order.push(await_block);
                        }
                        for &target in &thrown {
                            let mut thrown_flow = continuation_flow.clone();
                            Self::propagate_bypassed_state_copies(
                                site.head,
                                target,
                                &blocks,
                                &block_predecessors,
                                &mut thrown_flow.state_locals,
                                initial_state,
                            );
                            enqueue(
                                target,
                                thrown_flow,
                                &mut entry_states,
                                &mut queued,
                                &mut pending,
                            );
                        }
                    }

                    enqueue(
                        site.continuation,
                        continuation_flow,
                        &mut entry_states,
                        &mut queued,
                        &mut pending,
                    );
                    terminated = true;
                    continue;
                }

                if plan.excised.contains(&statement) {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                        let excised_target = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => Some(*id),
                            _ => None,
                        };
                        if let Some(excised_target_id) = excised_target {
                            if Self::reads_state(value, &flow.state_locals)
                                || (flow.state_locals.contains(&excised_target_id)
                                    && Self::is_state_constant(value, initial_state))
                            {
                                flow.state_locals.insert(excised_target_id);
                            }
                        }
                    }
                    continue;
                }

                let statement = plan
                    .statement_replacements
                    .get(&statement)
                    .cloned()
                    .unwrap_or(statement);

                if let Some(joined) = plan.slice_jumps.get(&statement).copied() {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: joined,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    enqueue(
                        joined,
                        flow.clone(),
                        &mut entry_states,
                        &mut queued,
                        &mut pending,
                    );
                    terminated = true;
                    continue;
                }

                let statement = if let Some((sub_target, sub_replacement)) =
                    plan.result_substitutions.get(&id).cloned()
                {
                    SemanticExpressionMap::map_statement(&statement, &|node| {
                        if AsyncAwaitPlan::same_get_result_call(&node, &sub_target) {
                            Arc::new(sub_replacement.clone())
                        } else {
                            node
                        }
                    })
                } else {
                    statement
                };

                // async IAsyncEnumerable<T>：yield 折叠与 disposeMode 折叠。
                if is_async_iterator {
                    if let Some(current_val) = Self::try_current_write(&statement) {
                        if let Some(ps) = pending_yield_state {
                            if let Some(resume_target) = yield_resumes.get(&ps).copied() {
                                if Self::is_async_iterator_yield_tail(&blocks, id, index + 1) {
                                    let yielded = AsyncStateMachineFolding::rewrite_wrapper(
                                        Arc::new(
                                            hoisted.substitute_expr(&current_val, enclosing_this),
                                        ),
                                        enclosing,
                                        enclosing_this,
                                        Some(&|expr| {
                                            resolve_base_wrapper(
                                                expr,
                                                &mut base_wrapper_cache.borrow_mut(),
                                            )
                                        }),
                                    );
                                    statements.push(Self::yield_return_statement(
                                        &yielded,
                                        &statement.evidence,
                                    ));
                                    statements.push(SemanticStatement {
                                        kind: SemanticStatementKind::Branch {
                                            target_block: resume_target,
                                        },
                                        evidence: statement.evidence.clone(),
                                    });
                                    flow.has_pending_yield_value = false;
                                    flow.pending_yield_state = None;
                                    enqueue(
                                        resume_target,
                                        flow.clone(),
                                        &mut entry_states,
                                        &mut queued,
                                        &mut pending,
                                    );
                                    pending_yield_value = None;
                                    pending_yield_state = None;
                                    terminated = true;
                                    continue;
                                }
                            }
                        }

                        // 若本块剩余语句里有同块的 state=k + yield 尾，留在块内直接转发；否则落入合成局部。
                        let mut has_same_block_state_tail = false;
                        for look in (index + 1)..block.statements.len() {
                            if let Some(st) = Self::state_written(&block.statements[look]) {
                                if st != initial_state
                                    && st != COMPLETED_STATE
                                    && yield_resumes.contains_key(&st)
                                    && Self::is_async_iterator_yield_tail(&blocks, id, look + 1)
                                {
                                    has_same_block_state_tail = true;
                                    break;
                                }
                            }
                        }
                        if has_same_block_state_tail {
                            pending_yield_value = Some(current_val);
                            pending_yield_ev = statement.evidence.clone();
                        } else {
                            let substituted_val = AsyncStateMachineFolding::rewrite_wrapper(
                                Arc::new(hoisted.substitute_expr(&current_val, enclosing_this)),
                                enclosing,
                                enclosing_this,
                                Some(&|expr| {
                                    resolve_base_wrapper(expr, &mut base_wrapper_cache.borrow_mut())
                                }),
                            );
                            if cross_block_yield_local.is_none() {
                                cross_block_yield_local = Some(hoisted.allocate_synthetic(
                                    "yieldCurrent",
                                    substituted_val.ty.clone(),
                                    &statement.evidence,
                                ));
                            }
                            let local_expr =
                                cross_block_yield_local.clone().expect("allocated above");
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(local_expr),
                                    value: substituted_val,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            flow.has_pending_yield_value = true;
                            pending_yield_value = None;
                        }
                        continue;
                    }

                    if let Some(yield_state) = Self::state_written(&statement) {
                        if yield_state != initial_state
                            && yield_state != COMPLETED_STATE
                            && yield_resumes.contains_key(&yield_state)
                        {
                            let yield_resume = yield_resumes[&yield_state];
                            if let Some(pending_value) = &pending_yield_value {
                                if Self::is_async_iterator_yield_tail(&blocks, id, index + 1) {
                                    let yielded = AsyncStateMachineFolding::rewrite_wrapper(
                                        Arc::new(
                                            hoisted.substitute_expr(pending_value, enclosing_this),
                                        ),
                                        enclosing,
                                        enclosing_this,
                                        Some(&|expr| {
                                            resolve_base_wrapper(
                                                expr,
                                                &mut base_wrapper_cache.borrow_mut(),
                                            )
                                        }),
                                    );
                                    statements.push(Self::yield_return_statement(
                                        &yielded,
                                        &pending_yield_ev,
                                    ));
                                    statements.push(SemanticStatement {
                                        kind: SemanticStatementKind::Branch {
                                            target_block: yield_resume,
                                        },
                                        evidence: statement.evidence.clone(),
                                    });
                                    flow.has_pending_yield_value = false;
                                    flow.pending_yield_state = None;
                                    enqueue(
                                        yield_resume,
                                        flow.clone(),
                                        &mut entry_states,
                                        &mut queued,
                                        &mut pending,
                                    );
                                    pending_yield_value = None;
                                    pending_yield_state = None;
                                    terminated = true;
                                    continue;
                                }
                            }
                            if flow.has_pending_yield_value
                                && cross_block_yield_local.is_some()
                                && Self::is_async_iterator_yield_tail(&blocks, id, index + 1)
                            {
                                statements.push(Self::yield_return_statement(
                                    cross_block_yield_local.as_ref().expect("checked above"),
                                    &statement.evidence,
                                ));
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Branch {
                                        target_block: yield_resume,
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                                flow.has_pending_yield_value = false;
                                flow.pending_yield_state = None;
                                enqueue(
                                    yield_resume,
                                    flow.clone(),
                                    &mut entry_states,
                                    &mut queued,
                                    &mut pending,
                                );
                                pending_yield_state = None;
                                terminated = true;
                                continue;
                            }
                            pending_yield_state = Some(yield_state);
                            flow.pending_yield_state = Some(yield_state);
                            continue;
                        }
                    }

                    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                        if let SemanticExpressionKind::Field { key, .. } = &value.kind {
                            if key.name.contains("w__disposeMode") {
                                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                    flow.dispose_mode_locals.insert(*id);
                                    continue;
                                }
                            }
                        }
                    }

                    if let SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } = &statement.kind
                    {
                        if Self::reads_dispose_mode(condition, &flow.dispose_mode_locals) {
                            if let Some(dm_taken) =
                                Self::evaluate_dispose_mode(condition, &flow.dispose_mode_locals)
                            {
                                let next_block_id =
                                    if dm_taken { *true_block } else { *false_block };
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Branch {
                                        target_block: next_block_id,
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                                enqueue(
                                    next_block_id,
                                    flow.clone(),
                                    &mut entry_states,
                                    &mut queued,
                                    &mut pending,
                                );
                                terminated = true;
                                continue;
                            }
                        }
                    }
                }

                // state = -2 之后到 return 全是 builder 协议：只取完成值。
                if Self::state_written(&statement) == Some(COMPLETED_STATE) {
                    if !Self::is_pure_completion_region(
                        &blocks,
                        id,
                        index + 1,
                        &flow.builder_locals,
                    ) {
                        continue;
                    }
                    match Self::try_completion(&blocks, id, index, Some(&flow.builder_locals)) {
                        Some(returned_opt) => {
                            if is_async_iterator {
                                Self::trim_dead_hoisted_zero_cleanups(
                                    &mut statements,
                                    &hoisted,
                                    None,
                                );
                                statements.push(Self::yield_break_statement(&statement.evidence));
                                terminated = true;
                                continue;
                            }
                            let return_value = returned_opt.map(|value| {
                                Arc::new(hoisted.substitute_expr(&value, enclosing_this))
                            });
                            Self::trim_dead_hoisted_zero_cleanups(
                                &mut statements,
                                &hoisted,
                                return_value.as_deref(),
                            );
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Return {
                                    value: return_value,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            terminated = true;
                            continue;
                        }
                        None => {
                            // finally 走完还有未决异常时，il2cpp 不重抛、直接跳进外层的 catch。
                            let Some(escaping) = Self::builder_exception(&blocks, id, index) else {
                                return Self::reject("setexception-on-user-path");
                            };
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Throw {
                                    value: Arc::new(
                                        hoisted.substitute_expr(&escaping, enclosing_this),
                                    ),
                                    runtime_raised: false,
                                    is_rethrow: false,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            terminated = true;
                            continue;
                        }
                    }
                }

                // Clang 死存储消除 `state = -2` 后直接 SetResult 的路径。
                if let Some((direct_returned, _)) =
                    AsyncStateMachineFolding::try_completion(&statement)
                {
                    if Self::is_pure_return_tail(&blocks, id, index + 1) {
                        if is_async_iterator {
                            if Self::is_true_constant(direct_returned.as_deref())
                                && pending_yield_state.is_some()
                                && yield_resumes
                                    .contains_key(&pending_yield_state.expect("checked"))
                                && (pending_yield_value.is_some()
                                    || (flow.has_pending_yield_value
                                        && cross_block_yield_local.is_some()))
                            {
                                let cross_resume =
                                    yield_resumes[&pending_yield_state.expect("checked")];
                                let yielded_expr = match &pending_yield_value {
                                    Some(pending_value) => {
                                        AsyncStateMachineFolding::rewrite_wrapper(
                                            Arc::new(
                                                hoisted
                                                    .substitute_expr(pending_value, enclosing_this),
                                            ),
                                            enclosing,
                                            enclosing_this,
                                            Some(&|expr| {
                                                resolve_base_wrapper(
                                                    expr,
                                                    &mut base_wrapper_cache.borrow_mut(),
                                                )
                                            }),
                                        )
                                    }
                                    None => Arc::new(
                                        cross_block_yield_local.clone().expect("checked above"),
                                    ),
                                };
                                statements.push(Self::yield_return_statement(
                                    &yielded_expr,
                                    &statement.evidence,
                                ));
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Branch {
                                        target_block: cross_resume,
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                                flow.has_pending_yield_value = false;
                                flow.pending_yield_state = None;
                                enqueue(
                                    cross_resume,
                                    flow.clone(),
                                    &mut entry_states,
                                    &mut queued,
                                    &mut pending,
                                );
                                terminated = true;
                                continue;
                            }
                            Self::trim_dead_hoisted_zero_cleanups(&mut statements, &hoisted, None);
                            statements.push(Self::yield_break_statement(&statement.evidence));
                            terminated = true;
                            continue;
                        }
                        let return_value = direct_returned
                            .map(|value| Arc::new(hoisted.substitute_expr(&value, enclosing_this)));
                        Self::trim_dead_hoisted_zero_cleanups(
                            &mut statements,
                            &hoisted,
                            return_value.as_deref(),
                        );
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: return_value,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        terminated = true;
                        continue;
                    }
                }

                if let SemanticStatementKind::ConditionalBranch { condition, .. } = &statement.kind
                {
                    if Self::reads_any_local(condition, &flow.builder_locals)
                        && Self::is_pure_builder_completion_tail(
                            &blocks,
                            id,
                            index,
                            &flow.builder_locals,
                        )
                    {
                        if let Some(returned_opt) =
                            Self::try_completion(&blocks, id, index, Some(&flow.builder_locals))
                        {
                            if is_async_iterator {
                                Self::trim_dead_hoisted_zero_cleanups(
                                    &mut statements,
                                    &hoisted,
                                    None,
                                );
                                statements.push(Self::yield_break_statement(&statement.evidence));
                                terminated = true;
                                continue;
                            }
                            let return_value = returned_opt.map(|value| {
                                Arc::new(hoisted.substitute_expr(&value, enclosing_this))
                            });
                            Self::trim_dead_hoisted_zero_cleanups(
                                &mut statements,
                                &hoisted,
                                return_value.as_deref(),
                            );
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Return {
                                    value: return_value,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            terminated = true;
                            continue;
                        }
                    }
                }

                // 入口分发：`num = state; if (num != k) …` 按初值求值直接落到 begin。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if let SemanticExpressionKind::Local {
                        id: state_copy_id, ..
                    } = &target.kind
                    {
                        if Self::reads_state(value, &flow.state_locals)
                            || (flow.state_locals.contains(state_copy_id)
                                && Self::is_state_constant(value, initial_state))
                        {
                            flow.state_locals.insert(*state_copy_id);
                            continue;
                        }
                    }
                }

                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &statement.kind
                {
                    if Self::reads_state(condition, &flow.state_locals) {
                        let Some(taken) =
                            Self::evaluate(condition, &flow.state_locals, initial_state)
                        else {
                            return Self::reject("dispatch-not-evaluable");
                        };
                        let dispatched = if taken { *true_block } else { *false_block };
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: dispatched,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        enqueue(
                            dispatched,
                            flow.clone(),
                            &mut entry_states,
                            &mut queued,
                            &mut pending,
                        );
                        terminated = true;
                        continue;
                    }
                }

                // 沿正常路径走到了 builder 的 Await*OnCompleted：规划没有认出这个挂起点。
                if Self::is_builder_await(&statement) {
                    return Self::reject("unrecognized-suspension");
                }

                // 已证不返回的调用之后合成的 throw 是这一块的终结符。
                if let SemanticStatementKind::Throw {
                    value: noreturn, ..
                } = &statement.kind
                {
                    if SyntheticNoreturn::is_throw_value(noreturn) {
                        statements.push(statement.clone());
                        terminated = true;
                        continue;
                    }
                }

                if AsyncStateMachineFolding::is_bookkeeping(&statement)
                    || AsyncStateMachineFolding::is_suspend(&statement)
                    || Self::is_protocol_field_copy(&statement)
                {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                        if let SemanticExpressionKind::Local {
                            id: builder_copy_id,
                            ..
                        } = &target.kind
                        {
                            if let SemanticExpressionKind::Field { .. } = &value.kind {
                                if Self::reads_builder_storage(value) {
                                    flow.builder_locals.insert(*builder_copy_id);
                                }
                            }
                        }
                    }
                    continue;
                }

                match &statement.kind {
                    SemanticStatementKind::Branch { .. } => {
                        statements.push(statement.clone());
                        if let SemanticStatementKind::Branch { target_block } = &statement.kind {
                            enqueue(
                                *target_block,
                                flow.clone(),
                                &mut entry_states,
                                &mut queued,
                                &mut pending,
                            );
                        }
                        terminated = true;
                    }
                    SemanticStatementKind::ConditionalBranch {
                        true_block,
                        false_block,
                        ..
                    } => {
                        statements.push(hoisted.substitute_statement(&statement, enclosing_this));
                        enqueue(
                            *true_block,
                            flow.clone(),
                            &mut entry_states,
                            &mut queued,
                            &mut pending,
                        );
                        enqueue(
                            *false_block,
                            flow.clone(),
                            &mut entry_states,
                            &mut queued,
                            &mut pending,
                        );
                        terminated = true;
                    }
                    SemanticStatementKind::IndirectBranch { .. } => {
                        let Some(table) =
                            switches.and_then(|provider| provider.get_switch(move_next, &block))
                        else {
                            // NOTE(port): C# 拒绝原因带 `JumpTableSwitchProvider.LastRejectReason`（Structuring 波次未移植）。
                            return Self::reject("indirect-branch");
                        };
                        // 按状态分发的表：state 初值落到表外或某一格。用户的 switch：语句留着，每格都走。
                        if Self::reads_state(&table.selector, &flow.state_locals) {
                            let Some(begin) = Self::table_target(
                                move_next,
                                &block,
                                switches,
                                &flow.state_locals,
                                initial_state,
                            ) else {
                                return Self::reject("dispatch-not-evaluable");
                            };
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Branch {
                                    target_block: begin,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            enqueue(
                                begin,
                                flow.clone(),
                                &mut entry_states,
                                &mut queued,
                                &mut pending,
                            );
                        } else {
                            statements.push(statement.clone());
                            for target in table
                                .cases
                                .iter()
                                .map(|case| case.target_block)
                                .chain([table.default_block])
                            {
                                enqueue(
                                    target,
                                    flow.clone(),
                                    &mut entry_states,
                                    &mut queued,
                                    &mut pending,
                                );
                            }
                        }
                        terminated = true;
                    }
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. } => {
                        statements.push(hoisted.substitute_statement(&statement, enclosing_this));
                        terminated = true;
                    }
                    _ => {
                        // 非状态/disposeMode/builder 赋值覆写了对应寄存器局部时立即移出追踪集。
                        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                flow.state_locals.remove(id);
                                flow.dispose_mode_locals.remove(id);
                                flow.builder_locals.remove(id);
                            }
                        }
                        // 仅作状态机 `this` 别名的簿记局部赋值：直接跳过。
                        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                            if let SemanticExpressionKind::Local {
                                id: alias_target_id,
                                ..
                            } = &target.kind
                            {
                                if hoisted.is_pure_self_alias(*alias_target_id)
                                    && Self::is_side_effect_free(value)
                                {
                                    continue;
                                }
                            }
                        }
                        // `<>n__0()` 非虚基类调用包装：源码里是 base.X()。
                        let substituted = hoisted.substitute_statement(&statement, enclosing_this);
                        let mapped = SemanticExpressionMap::map_statement(&substituted, &|node| {
                            AsyncStateMachineFolding::rewrite_wrapper(
                                node,
                                enclosing,
                                enclosing_this,
                                Some(&|expr| {
                                    resolve_base_wrapper(expr, &mut base_wrapper_cache.borrow_mut())
                                }),
                            )
                        });
                        statements.push(mapped);
                    }
                }
            }

            rewritten.insert(id, statements);
            exception_edges.insert(id, kept.clone());
            for target in kept {
                enqueue(
                    target,
                    flow.clone(),
                    &mut entry_states,
                    &mut queued,
                    &mut pending,
                );
            }
        }

        if let Err(rejected) =
            Self::bind_await_results(&mut rewritten, &exception_edges, &awaits, &plan)
        {
            return Self::reject(&rejected);
        }

        // 启动方法里已经 new 好并写进状态机 `<>8__N` 字段的显示类：前置到入口块开头。
        if !kickoff_displays.is_empty() && !order.is_empty() {
            let defined_ids: HashSet<i32> = rewritten
                .values()
                .flat_map(|statements| statements.iter())
                .filter_map(|stmt| match &stmt.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();

            let mut preamble: Vec<SemanticStatement> = Vec::new();
            for (field_name, hoisted_local) in hoisted.locals() {
                if defined_ids.contains(&hoisted_local_id(hoisted_local)) {
                    continue;
                }
                let Some(init) = kickoff_displays.get(field_name).or_else(|| {
                    kickoff_displays.get(&CompilerGeneratedNames::normalize(field_name))
                }) else {
                    continue;
                };
                preamble.push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(hoisted_local.clone()),
                        value: Arc::new(init.allocation.clone()),
                    },
                    evidence: hoisted_local.evidence.clone(),
                });
                for (field, value) in &init.field_writes {
                    let mut new_field = field.clone();
                    if let SemanticExpressionKind::Field { receiver: slot, .. } =
                        &mut new_field.kind
                    {
                        *slot = Some(Arc::new(hoisted_local.clone()));
                    }
                    preamble.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_field),
                            value: Arc::new(value.clone()),
                        },
                        evidence: hoisted_local.evidence.clone(),
                    });
                }
            }

            if !preamble.is_empty() {
                let entry_id = order[0];
                let mut merged = preamble;
                merged.extend(rewritten[&entry_id].iter().cloned());
                rewritten.insert(entry_id, merged);
            }
        }

        let mut result: Vec<SemanticBlock> = Vec::with_capacity(order.len());
        for &id in &order {
            let mut edges: Vec<i32> = exception_edges[&id]
                .iter()
                .copied()
                .filter(|target| rewritten.contains_key(target))
                .collect();
            edges.sort_unstable();
            edges.dedup();
            result.push(SemanticBlock {
                id,
                statements: Arc::from(rewritten[&id].clone()),
                exception_successors: Arc::from(edges),
            });
        }
        result
    }

    // ---------------------------------------------------------------- 辅助（块图/状态）

    fn build_block_predecessors(blocks: &[SemanticBlock]) -> HashMap<i32, Vec<i32>> {
        let mut preds: HashMap<i32, Vec<i32>> = HashMap::new();
        let add_edge = |from: i32, to: i32, preds: &mut HashMap<i32, Vec<i32>>| {
            let list = preds.entry(to).or_default();
            if !list.contains(&from) {
                list.push(from);
            }
        };
        for block in blocks {
            for stmt in block.statements.iter() {
                match &stmt.kind {
                    SemanticStatementKind::Branch { target_block } => {
                        add_edge(block.id, *target_block, &mut preds)
                    }
                    SemanticStatementKind::ConditionalBranch {
                        true_block,
                        false_block,
                        ..
                    } => {
                        add_edge(block.id, *true_block, &mut preds);
                        add_edge(block.id, *false_block, &mut preds);
                    }
                    _ => {}
                }
            }
            for ex in block.exception_successors.iter() {
                add_edge(block.id, *ex, &mut preds);
            }
        }
        preds
    }

    fn is_state_constant(expression: &SemanticExpression, initial_state: i32) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { .. })
            && try_int64(expression).is_some_and(|value| value as i32 == initial_state)
    }

    /// 跨过 await 切片直接跳到 continuation 时被绕过的状态副本传播到 stateLocals。
    fn propagate_bypassed_state_copies(
        head: i32,
        continuation: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, Vec<i32>>,
        state_locals: &mut HashSet<i32>,
        initial_state: i32,
    ) {
        let mut slice_blocks: HashSet<i32> = HashSet::new();
        let mut walk: VecDeque<(i32, usize)> = VecDeque::new();
        if let Some(direct_preds) = predecessors.get(&continuation) {
            for &p in direct_preds {
                if p != head && p != continuation && slice_blocks.insert(p) {
                    walk.push_back((p, 1));
                }
            }
        }
        while !walk.is_empty() && slice_blocks.len() < 48 {
            let Some((cur, depth)) = walk.pop_front() else {
                break;
            };
            if depth >= 8 {
                continue;
            }
            let Some(cur_preds) = predecessors.get(&cur).cloned() else {
                continue;
            };
            for p in cur_preds {
                if p != head && p != continuation && slice_blocks.insert(p) {
                    walk.push_back((p, depth + 1));
                }
            }
        }
        if slice_blocks.is_empty() {
            return;
        }

        loop {
            let mut changed = false;
            let mut saw_state_copy: HashSet<i32> = HashSet::new();
            let mut disqualified: HashSet<i32> = HashSet::new();
            for pred_id in &slice_blocks {
                let Some(pred_block) = blocks.get(pred_id) else {
                    continue;
                };
                for stmt in pred_block.statements.iter() {
                    let SemanticStatementKind::Assign { target, value } = &stmt.kind else {
                        continue;
                    };
                    let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                        continue;
                    };
                    if Self::reads_state(value, state_locals) {
                        saw_state_copy.insert(*target_id);
                    } else if !Self::is_state_constant(value, initial_state) {
                        disqualified.insert(*target_id);
                    }
                }
            }
            for id in saw_state_copy {
                if !disqualified.contains(&id) && state_locals.insert(id) {
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn is_true_constant(expression: Option<&SemanticExpression>) -> bool {
        match expression {
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Constant { value, .. },
                ..
            }) => {
                matches!(value, khymics_core::ir::ConstValue::Bool(true))
                    || try_int64_value_of(value) == Some(1)
            }
            _ => false,
        }
    }

    /// 重建之后才知道谁还在读：切片里定义、切片外还被读的局部就是 await 的结果。
    /// 返回 Err(reject) 对应 C# 的 `out string? rejected`。
    fn bind_await_results(
        rewritten: &mut HashMap<i32, Vec<SemanticStatement>>,
        exception_edges: &HashMap<i32, Vec<i32>>,
        awaits: &HashMap<SemanticStatement, usize>,
        plan: &AsyncAwaitPlan,
    ) -> Result<(), String> {
        let mut reads: HashMap<i32, i32> = HashMap::new();
        let mut locals: HashMap<i32, SemanticExpression> = HashMap::new();
        for statement in rewritten.values().flat_map(|statements| statements.iter()) {
            for node in value_reads(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    *reads.entry(*id).or_insert(0) += 1;
                    locals.entry(*id).or_insert_with(|| (*node).clone());
                }
            }
        }

        Self::remove_dead_pure_reads(rewritten, &mut reads);

        let mut retyped: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut bound: HashMap<SemanticStatement, SemanticStatement> = HashMap::new();
        for (statement, site_index) in awaits {
            let site = &plan.sites()[*site_index];
            let results: Vec<i32> = site
                .defined
                .iter()
                .copied()
                .filter(|id| reads.contains_key(id))
                .collect();
            if results.len() > 1 {
                return Err("multiple-await-results".to_string());
            }
            let Some(&id) = results.first() else {
                continue;
            };
            let SemanticStatementKind::Expression { value: await_value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Await { .. } = &await_value.kind else {
                continue;
            };
            let target = locals[&id].clone();
            let mut new_value = (**await_value).clone();
            if matches!(new_value.ty, TypeConstraint::Unknown { .. }) {
                new_value.ty = target.ty.clone();
            } else {
                retyped.insert(id, new_value.ty.clone());
            }
            bound.insert(
                statement.clone(),
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(target),
                        value: Arc::new(new_value),
                    },
                    evidence: statement.evidence.clone(),
                },
            );
        }

        for id in rewritten.keys().copied().collect::<Vec<i32>>() {
            let original = rewritten[&id].clone();
            let kept: Vec<SemanticStatement> = original
                .into_iter()
                .filter(|statement| {
                    // 裸帧写或已无读取的值类型 awaiter 构造：无读即摘。
                    let written = written_local(statement);
                    !(written.is_some_and(|written_id| {
                        plan.awaiter_locals.contains(&written_id)
                            || matches!(
                                statement.kind,
                                SemanticStatementKind::StoreIntrinsic { .. }
                            )
                    }) && Self::is_pure_write(
                        statement,
                        written.is_some_and(|written_id| plan.awaiter_locals.contains(&written_id)),
                    ) && written_is_none_or_unread(
                        rewritten,
                        exception_edges,
                        id,
                        statement,
                        written,
                    ))
                })
                .map(|statement| bound.get(&statement).cloned().unwrap_or(statement))
                .map(|statement| {
                    if retyped.is_empty() {
                        statement
                    } else {
                        SemanticExpressionMap::map_statement(&statement, &|node| {
                            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                                if let Some(ty) = retyped.get(id) {
                                    let mut rebuilt = (*node).clone();
                                    rebuilt.ty = ty.clone();
                                    return Arc::new(rebuilt);
                                }
                            }
                            node
                        })
                    }
                })
                .collect();
            rewritten.insert(id, kept);
        }

        // 数据流不变量：切除 GetAwaiter() 后，存活图里不得仍有未定义 awaiter 局部的读取。
        if plan.has_excised_get_awaiter && !plan.awaiter_locals.is_empty() {
            let surviving_definitions: HashSet<i32> = rewritten
                .values()
                .flat_map(|statements| statements.iter())
                .filter_map(written_local)
                .collect();
            let dangling = rewritten
                .values()
                .flat_map(|statements| statements.iter())
                .flat_map(value_reads)
                .any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. }
                        if plan.awaiter_locals.contains(id) && !surviving_definitions.contains(id))
                });
            if dangling {
                return Err("dangling-awaiter-use".to_string());
            }
        }

        Ok(())
    }

    /// 协议切除后没人读的纯取值（内联 IsCompleted 的取字段）：先删掉，它们读 awaiter 存储不算真读。
    fn remove_dead_pure_reads(
        rewritten: &mut HashMap<i32, Vec<SemanticStatement>>,
        reads: &mut HashMap<i32, i32>,
    ) {
        loop {
            let mut changed = false;
            for id in rewritten.keys().copied().collect::<Vec<i32>>() {
                let original = rewritten[&id].clone();
                let mut kept: Vec<SemanticStatement> = Vec::new();
                for statement in original {
                    let dead = matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if !reads.contains_key(target_id))
                            && Self::is_side_effect_free(value));
                    if dead {
                        changed = true;
                        if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                            for node in SemanticExpressionWalk::all(Some(value)) {
                                if let SemanticExpressionKind::Local { id: read_id, .. } =
                                    &node.kind
                                {
                                    match reads.get_mut(read_id) {
                                        Some(count) if *count <= 1 => {
                                            reads.remove(read_id);
                                        }
                                        Some(count) => *count -= 1,
                                        None => {}
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    kept.push(statement);
                }
                rewritten.insert(id, kept);
            }
            if !changed {
                break;
            }
        }
    }

    /// 这次写之后沿正常边与异常边，还没被整颗重写之前有没有读到这个局部。
    pub(crate) fn reaches_read(
        rewritten: &HashMap<i32, Vec<SemanticStatement>>,
        exception_edges: &HashMap<i32, Vec<i32>>,
        block: i32,
        write: &SemanticStatement,
        local: i32,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(
            block,
            rewritten[&block]
                .iter()
                .position(|stmt| stmt == write)
                .unwrap_or(usize::MAX),
        )];
        while let Some((block_id, from)) = pending.pop() {
            if from == 0 && !seen.insert(block_id) {
                continue;
            }
            let Some(statements) = rewritten.get(&block_id) else {
                continue;
            };
            // 这段里任何一处抛出都可能带着这次写进入落地点。
            if let Some(pads) = exception_edges.get(&block_id) {
                for &pad in pads {
                    pending.push((pad, 0));
                }
            }
            let mut killed = false;
            for statement in statements.iter().skip(from) {
                if value_reads(statement).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                }) {
                    return true;
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    {
                        killed = true;
                        break;
                    }
                }
                match &statement.kind {
                    SemanticStatementKind::Branch { target_block } => {
                        pending.push((*target_block, 0))
                    }
                    SemanticStatementKind::ConditionalBranch {
                        true_block,
                        false_block,
                        ..
                    } => {
                        pending.push((*true_block, 0));
                        pending.push((*false_block, 0));
                    }
                    SemanticStatementKind::IndirectBranch { .. } => return true,
                    _ => {}
                }
            }
            if killed {
                continue;
            }
        }
        false
    }

    fn is_pure_write(statement: &SemanticStatement, allow_value_awaiter_ctor: bool) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => {
                Self::is_side_effect_free(value)
                    || (allow_value_awaiter_ctor
                        && matches!(&value.kind, SemanticExpressionKind::NewObject { arguments, .. }
                            if matches!(value.ty, TypeConstraint::ManagedValue { .. })
                                && arguments.iter().all(Self::is_side_effect_free)))
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                arguments.iter().all(Self::is_side_effect_free)
            }
            _ => false,
        }
    }

    /// 从 `state = -2` 往下走到 `SetException(e)` 或内联的 `builder.ex = e` 时的异常表达式 e。
    fn builder_exception(
        blocks: &HashMap<i32, SemanticBlock>,
        start: i32,
        index: usize,
    ) -> Option<SemanticExpression> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(start, index + 1)];
        let mut from_call: Option<SemanticExpression> = None;
        let mut from_field: Option<SemanticExpression> = None;
        let mut from_indirect: Option<SemanticExpression> = None;
        let mut saw_inlined_set_exception = false;
        while let Some((block_id, from)) = pending.pop() {
            if !seen.insert(block_id) || seen.len() >= 16 {
                continue;
            }
            let Some(current) = blocks.get(&block_id) else {
                continue;
            };
            for statement in current.statements.iter().skip(from) {
                if Self::is_inlined_builder_dispatch(statement, "::SetException") {
                    saw_inlined_set_exception = true;
                }
                if AsyncStateMachineFolding::is_set_exception(statement) {
                    if let SemanticStatementKind::Expression { value } = &statement.kind {
                        if let SemanticExpressionKind::Call { arguments, .. } = &value.kind {
                            if let Some(thrown) = arguments.first() {
                                from_call.get_or_insert_with(|| thrown.clone());
                            }
                        }
                    }
                } else if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if matches!(target.kind, SemanticExpressionKind::Field { .. })
                        && AsyncStateMachineFolding::is_protocol_storage_write(statement)
                        && Self::is_direct_builder_member(target, None)
                        && Self::type_of_expr(target).is_some_and(|owner| {
                            owner.namespace.as_ref() == "System"
                                && owner.name.as_ref() == "Exception"
                        })
                    {
                        from_field.get_or_insert_with(|| (**value).clone());
                    }
                } else if let Some(indirect_thrown) = Self::try_indirect_promise_argument(statement)
                {
                    from_indirect.get_or_insert_with(|| indirect_thrown.clone());
                }
            }
            pending.extend(
                statement_successors(current)
                    .into_iter()
                    .map(|target| (target, 0)),
            );
        }
        from_call.or(from_field).or_else(|| {
            if saw_inlined_set_exception {
                from_indirect
            } else {
                None
            }
        })
    }

    /// `state = -2` 之后沿正常边走到 return：完成值取 SetResult 实参或写进 builder 的值，
    /// 这段里定义的局部代回去。返回 Some(value) 表示是正常完成；None 表示不是纯完成区。
    /// （C# 的 `out value` + `bool` 返回值合成：外层用 returns 的 Option 区分。）
    fn try_completion(
        blocks: &HashMap<i32, SemanticBlock>,
        start: i32,
        index: usize,
        builder_locals: Option<&HashSet<i32>>,
    ) -> Option<Option<SemanticExpression>> {
        let mut definitions: HashMap<i32, SemanticExpression> = HashMap::new();
        // 定义之后又按字段就地写过的局部。
        let mut field_writes: HashMap<i32, Vec<(SemanticExpression, SemanticExpression)>> =
            HashMap::new();
        let mut written_in_place: HashSet<i32> = HashSet::new();
        // 内联的 `builder.result.SubField = v` 逐字段写入。
        let mut builder_result_field: Option<SemanticExpression> = None;
        let mut builder_subfield_writes: Vec<(SemanticExpression, SemanticExpression)> = Vec::new();
        let mut builder_subfield_aborted = false;
        let mut written: Option<SemanticExpression> = None;
        let mut argument: Option<SemanticExpression> = None;
        let mut indirect_argument: Option<SemanticExpression> = None;
        let mut saw_inlined_set_result = false;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(start, index + 1)];
        while let Some((block_id, from)) = pending.pop() {
            if !seen.insert(block_id) {
                continue;
            }
            let Some(block) = blocks.get(&block_id) else {
                continue;
            };
            for statement in block.statements.iter().skip(from) {
                if AsyncStateMachineFolding::is_set_exception(statement)
                    || Self::is_inlined_builder_dispatch(statement, "::SetException")
                {
                    return None;
                }
                if Self::is_inlined_builder_dispatch(statement, "::SetResult") {
                    saw_inlined_set_result = true;
                }

                if let Some((Some(returned), _)) =
                    AsyncStateMachineFolding::try_completion(statement)
                {
                    argument.get_or_insert_with(|| (*returned).clone());
                } else if let Some(indirect_returned) =
                    Self::try_indirect_promise_argument(statement)
                {
                    indirect_argument.get_or_insert_with(|| indirect_returned.clone());
                } else if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if let SemanticExpressionKind::Field { .. } = &target.kind {
                        let is_protocol_write =
                            AsyncStateMachineFolding::is_protocol_storage_write(statement)
                                && Self::state_written(statement).is_none()
                                && !Self::is_builder_root_field(target);
                        let is_builder_local =
                            Self::is_builder_local_member(target, builder_locals);
                        if is_protocol_write || is_builder_local {
                            if Self::is_direct_builder_member(target, builder_locals) {
                                written.get_or_insert_with(|| (**value).clone());
                            } else if let SemanticExpressionKind::Field {
                                receiver: Some(parent),
                                ..
                            } = &target.kind
                            {
                                if Self::is_direct_builder_member(parent, builder_locals)
                                    && matches!(parent.ty, TypeConstraint::ManagedValue { .. })
                                {
                                    match &builder_result_field {
                                        None => builder_result_field = Some((**parent).clone()),
                                        Some(existing) => {
                                            if field_key_of(existing) != field_key_of(parent) {
                                                builder_subfield_aborted = true;
                                            }
                                        }
                                    }
                                    let target_key = field_key_of(target);
                                    if !builder_subfield_aborted
                                        && !builder_subfield_writes.iter().any(
                                            |(written_target, _)| {
                                                field_key_of(written_target) == target_key
                                            },
                                        )
                                    {
                                        builder_subfield_writes
                                            .push(((**target).clone(), (**value).clone()));
                                    }
                                }
                            }
                            continue;
                        }
                    }
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        definitions.insert(*id, (**value).clone());
                        field_writes.remove(id);
                        written_in_place.remove(id);
                        continue;
                    }
                    if let SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(receiver),
                        ..
                    } = &target.kind
                    {
                        if let SemanticExpressionKind::Local { id: owner_id, .. } = &receiver.kind {
                            field_writes
                                .entry(*owner_id)
                                .or_default()
                                .push(((**target).clone(), (**value).clone()));
                            continue;
                        }
                    }
                    if let Some(root) = Self::local_root(target) {
                        written_in_place.insert(root);
                    }
                }
            }
            pending.extend(
                statement_successors(block)
                    .into_iter()
                    .map(|target| (target, 0)),
            );
        }

        // 就地写过的局部按「定义 + 那几次字段写」代回（从零开始的值类型或直接逐字段写满的协议局部）。
        for (id, writes) in &field_writes {
            let duplicate_keys = {
                let mut keys: Vec<khymics_core::model::FieldKey> = writes
                    .iter()
                    .map(|(target, _)| field_key_of(target))
                    .collect();
                // FieldKey 无 Ord：用去重比较数。
                let mut distinct: Vec<khymics_core::model::FieldKey> = Vec::new();
                for key in keys.drain(..) {
                    if !distinct.contains(&key) {
                        distinct.push(key);
                    }
                }
                distinct.len() != writes.len()
            };
            if written_in_place.contains(id) || duplicate_keys {
                if definitions.contains_key(id) {
                    return None;
                }
                continue;
            }
            if let Some(initial) = definitions.get(id).cloned() {
                let created = match &initial.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "Default" | "Uninitialized")
                        && arguments.is_empty() =>
                    {
                        match &initial.ty {
                            TypeConstraint::ManagedValue { ty: created_ty, .. } => {
                                Some(created_ty.clone())
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                };
                let Some(created_ty) = created else {
                    return None;
                };
                definitions.insert(
                    *id,
                    new_object_initializer(
                        created_ty,
                        writes.iter().map(|(_, value)| value.clone()).collect(),
                        writes
                            .iter()
                            .map(|(target, _)| field_key_of(target))
                            .collect(),
                        writes.iter().map(|(target, _)| target.ty.clone()).collect(),
                        &initial.evidence,
                    ),
                );
            } else if let Some(SemanticExpression {
                kind: SemanticExpressionKind::Local { id: arg_id, .. },
                ty: arg_ty,
                evidence: arg_evidence,
            }) = argument.clone()
            {
                if arg_id == *id {
                    if let TypeConstraint::ManagedValue { ty: arg_struct, .. } = &arg_ty {
                        definitions.insert(
                            *id,
                            new_object_initializer(
                                arg_struct.clone(),
                                writes.iter().map(|(_, value)| value.clone()).collect(),
                                writes
                                    .iter()
                                    .map(|(target, _)| field_key_of(target))
                                    .collect(),
                                writes.iter().map(|(target, _)| target.ty.clone()).collect(),
                                &arg_evidence,
                            ),
                        );
                    }
                }
            }
        }

        if written_in_place
            .iter()
            .any(|id| definitions.contains_key(id))
        {
            return None;
        }

        let mut reconstructed_builder_result: Option<SemanticExpression> = None;
        if written.is_none()
            && !builder_subfield_aborted
            && builder_result_field
                .as_ref()
                .is_some_and(|field| matches!(field.ty, TypeConstraint::ManagedValue { .. }))
            && !builder_subfield_writes.is_empty()
        {
            let field = builder_result_field.expect("checked above");
            let TypeConstraint::ManagedValue {
                ty: result_struct, ..
            } = &field.ty
            else {
                unreachable!()
            };
            reconstructed_builder_result = Some(new_object_initializer(
                result_struct.clone(),
                builder_subfield_writes
                    .iter()
                    .map(|(_, value)| value.clone())
                    .collect(),
                builder_subfield_writes
                    .iter()
                    .map(|(target, _)| field_key_of(target))
                    .collect(),
                builder_subfield_writes
                    .iter()
                    .map(|(target, _)| target.ty.clone())
                    .collect(),
                &field.evidence,
            ));
        }

        // 写进 builder 结果字段的值优先。
        let mut value = written
            .or(argument)
            .or_else(|| {
                if saw_inlined_set_result {
                    indirect_argument
                } else {
                    None
                }
            })
            .or(reconstructed_builder_result);

        if let Some(mut found) = value.take() {
            for _ in 0..8 {
                let substituted = SemanticExpressionMap::map(Arc::new(found.clone()), &|node| {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        if let Some(defined) = definitions.get(id) {
                            return Arc::new(defined.clone());
                        }
                    }
                    node
                });
                if *substituted == found {
                    break;
                }
                found = (*substituted).clone();
            }

            // 完成值读的局部在这段里又就地写过：整段随协议删掉时那几次写也没了。
            let mut modified: HashSet<i32> = field_writes.keys().copied().collect();
            modified.extend(written_in_place.iter().copied());
            modified.retain(|id| !definitions.contains_key(id));
            if !modified.is_empty()
                && SemanticExpressionWalk::all(Some(&Arc::new(found.clone()))).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if modified.contains(id))
                })
            {
                return None;
            }

            // 若对象初始化器的成员值都是同一颗结构体 `s` 的对应同名字段，直接收为 `s`。
            if let SemanticExpressionKind::NewObject {
                object_type: _init_object_type,
                members,
                arguments,
                ..
            } = &found.kind
            {
                if let TypeConstraint::ManagedValue { ty: init_type, .. } = &found.ty {
                    if !members.is_empty() && members.len() == arguments.len() {
                        let mut common_source: Option<SemanticExpression> = None;
                        let mut all_same_struct = true;
                        for (i, argument) in arguments.iter().enumerate() {
                            let matched = match &argument.kind {
                                SemanticExpressionKind::Field {
                                    key,
                                    is_static: false,
                                    receiver: Some(recv),
                                    ..
                                } if key.name == members[i].name => Self::type_of_expr(recv)
                                    .is_some_and(|rec_type| {
                                        TypeKey::same_definition(&rec_type, init_type)
                                    }),
                                _ => false,
                            };
                            if matched {
                                let recv = match &argument.kind {
                                    SemanticExpressionKind::Field {
                                        receiver: Some(recv),
                                        ..
                                    } => (**recv).clone(),
                                    _ => unreachable!(),
                                };
                                match &common_source {
                                    None => common_source = Some(recv),
                                    Some(existing) => {
                                        if !SemanticDefinitions::structurally_equal(
                                            &Arc::new(existing.clone()),
                                            &Arc::new(recv.clone()),
                                        ) {
                                            all_same_struct = false;
                                            break;
                                        }
                                    }
                                }
                            } else {
                                all_same_struct = false;
                                break;
                            }
                        }
                        if all_same_struct {
                            if let Some(source) = common_source {
                                found = source;
                            }
                        }
                    }
                }
            }
            value = Some(found);
        }

        Some(value)
    }

    /// 赋值目标是某个局部里面的一处（`t.a.b`、`t[i]`）时那个局部。
    fn local_root(target: &SemanticExpression) -> Option<i32> {
        let mut current = target;
        for _ in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => {
                    current = receiver;
                }
                SemanticExpressionKind::ArrayElement { array, .. }
                    if matches!(array.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    current = array;
                }
                SemanticExpressionKind::Local { id, .. } if !std::ptr::eq(current, target) => {
                    return Some(*id);
                }
                _ => return None,
            }
        }
        None
    }

    /// 写的是 builder 字段本身（`this.<>t__builder = …`）而不是它里面的结果字段。
    fn is_builder_root_field(field: &SemanticExpression) -> bool {
        matches!(&field.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. }
            if matches!(&receiver.kind, SemanticExpressionKind::Parameter { index: -1, .. }))
    }

    /// 写的是 `this.<>t__builder` 或 builder 局部的直接成员，而非更深的子字段。
    pub fn is_direct_builder_member(
        field: &SemanticExpression,
        builder_locals: Option<&HashSet<i32>>,
    ) -> bool {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            ..
        } = &field.kind
        else {
            return false;
        };
        let via_root_field = matches!(&receiver.kind, SemanticExpressionKind::Field { key: root_key, .. }
            if root_key.name.contains("t__builder"))
            && Self::is_builder_root_field(receiver);
        let via_local = builder_locals.is_some_and(|locals| {
            !locals.is_empty()
                && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if locals.contains(id))
        });
        let _ = key;
        via_root_field || via_local
    }

    fn is_builder_local_member(
        field: &SemanticExpression,
        builder_locals: Option<&HashSet<i32>>,
    ) -> bool {
        let Some(locals) = builder_locals.filter(|locals| !locals.is_empty()) else {
            return false;
        };
        let mut current: Option<&SemanticExpression> = match &field.kind {
            SemanticExpressionKind::Field { receiver, .. } => receiver.as_deref(),
            _ => None,
        };
        while let Some(expr) = current {
            match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => return locals.contains(id),
                SemanticExpressionKind::Field { receiver, .. } => current = receiver.as_deref(),
                _ => return false,
            }
        }
        false
    }

    /// 收集承载状态机 `<>t__builder` 的局部编号。
    fn collect_builder_locals(
        move_next: &SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        let mut builder_type: Option<TypeKey> = None;
        if let Some(fields) = fields {
            for name in ["<>t__builder", "t__builder", "_t__builder", "__t__builder"] {
                if let Some(binding) = fields.find_instance_field_by_name(
                    &move_next.method.declaring_type,
                    name,
                    Some(&move_next.method.declaring_type),
                ) {
                    if let Some(found) = Self::type_of(&binding.ty) {
                        builder_type = Some(found);
                        break;
                    }
                }
            }
        }

        for node in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if builder_type.is_none() {
                if let SemanticExpressionKind::Field { key, .. } = &node.kind {
                    if Self::is_builder_root_field(&node) && key.name.contains("t__builder") {
                        builder_type = Self::type_of_expr(&node);
                    }
                }
            }
        }

        let Some(expected) = builder_type else {
            return result;
        };
        for node in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                if Self::type_of_expr(&node)
                    .is_some_and(|local_type| TypeKey::same_definition(&local_type, &expected))
                {
                    result.insert(*id);
                }
            }
        }
        result
    }

    /// 这条语句写 `<>1__state` 时写进去的常量（32 位补码）。
    pub fn state_written(statement: &SemanticStatement) -> Option<i32> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Field { key, .. } = &target.kind else {
            return None;
        };
        if !key.name.contains("1__state") {
            return None;
        }
        try_int64(value).map(|constant| constant as i32)
    }

    /// 以间接分支收尾的块按 state 求值的落点：表内取那一格，表外取 default。
    pub fn table_target(
        method: &SemanticMethod,
        block: &SemanticBlock,
        switches: Option<&dyn ISwitchStructureProvider>,
        state_locals: &HashSet<i32>,
        state: i32,
    ) -> Option<i32> {
        let table = switches?.get_switch(method, block)?;
        let selected = Self::at_state(&table.selector, state_locals, state)?;
        match table
            .cases
            .iter()
            .find(|item| try_int64(&item.matched) == Some(selected))
        {
            Some(case) => Some(case.target_block),
            None => Some(table.default_block),
        }
    }

    pub fn reaches_builder_await(blocks: &HashMap<i32, SemanticBlock>, start: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) || seen.len() > 16 {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if block.statements.iter().any(Self::is_builder_await) {
                return true;
            }
            pending.extend(statement_successors(block));
        }
        false
    }

    /// `builder.Await[Unsafe]OnCompleted(ref awaiter, ref this)`：最后一个实参是状态机自身。
    pub fn is_builder_await(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } = &value.kind
        else {
            return false;
        };
        let Some(machine_arg) = arguments.last() else {
            return false;
        };
        Self::is_builder_await_machine_arg(machine_arg)
            && super::async_state_machine_folding::is_method_name(
                value,
                &["AwaitUnsafeOnCompleted", "AwaitOnCompleted"],
            )
            && arguments.iter().all(Self::is_side_effect_free)
            && receiver
                .as_ref()
                .is_none_or(|recv| Self::is_side_effect_free(recv))
    }

    fn is_builder_await_machine_arg(arg: &SemanticExpression) -> bool {
        matches!(
            &arg.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) || matches!(&arg.kind, SemanticExpressionKind::Local { .. }
        if Self::type_of_expr(arg).is_some_and(|ty| {
            DisplayClassLambdaFolding::is_state_machine_name(Some(&ty.name))
                || DisplayClassLambdaFolding::is_state_machine_name(Some(&ty.full_name()))
        }))
    }

    /// return 之前做了、return 之后也观察不到的语句。
    fn is_unobservable_after_return(
        statement: &SemanticStatement,
        frame_addresses: Option<&HashSet<i32>>,
    ) -> bool {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value, .. } => {
                Self::is_side_effect_free_or_value_copy(value)
                    && (AsyncStateMachineFolding::is_protocol_storage_write(statement)
                        || Self::is_frame_storage(target))
            }
            SemanticStatementKind::Expression { value } => {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                {
                    if matches!(
                        name.as_ref(),
                        "il2cpp.write_barrier" | "il2cpp.memory_barrier"
                    ) {
                        return true;
                    }
                    if name.as_ref() == "call.memcpy" && arguments.len() == 3 {
                        let dest_frame = Self::is_frame_storage(&arguments[0])
                            || frame_addresses.is_some_and(|frames| {
                                matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if frames.contains(id))
                            });
                        return dest_frame
                            && Self::is_side_effect_free(&arguments[1])
                            && Self::is_side_effect_free(&arguments[2]);
                    }
                }
                Self::is_side_effect_free(value)
            }
            _ => false,
        }
    }

    fn is_side_effect_free_or_value_copy(expression: &SemanticExpression) -> bool {
        Self::is_side_effect_free(expression)
            || matches!(&expression.kind, SemanticExpressionKind::NewObject { arguments, .. }
                if matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                    && arguments.iter().all(Self::is_side_effect_free_or_value_copy))
    }

    /// 局部本身，或值类型局部里的字段：存储在本帧里。
    fn is_frame_storage(target: &SemanticExpression) -> bool {
        match &target.kind {
            SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } => {
                matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                    && Self::is_frame_storage(receiver)
            }
            _ => false,
        }
    }

    pub fn type_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::Enum { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    pub fn type_of_expr(expression: &SemanticExpression) -> Option<TypeKey> {
        Self::type_of(&expression.ty)
    }

    /// 挂起链里允许出现的无副作用取值。
    pub fn is_side_effect_free(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Unknown { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver: None, .. } => true,
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::is_side_effect_free(receiver),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.")
                || matches!(name.as_ref(), "Default" | "Uninitialized") =>
            {
                arguments.iter().all(Self::is_side_effect_free)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if arguments.is_empty() && name.starts_with("metadata.") => true,
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } if Self::is_metadata_address(array)
                && Self::is_side_effect_free(index)
                && second
                    .as_ref()
                    .is_none_or(|item| Self::is_side_effect_free(item)) =>
            {
                true
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_side_effect_free(left) && Self::is_side_effect_free(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_side_effect_free(operand),
            // 值类型的对象初始化器不调构造器，从零开始写这几个字段，求值没有副作用。
            SemanticExpressionKind::NewObject {
                members,
                collection_items,
                arguments,
                ..
            } if matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                && !members.is_empty()
                && collection_items.is_empty()
                && members.len() == arguments.len() =>
            {
                arguments.iter().all(Self::is_side_effect_free)
            }
            _ => false,
        }
    }

    fn is_metadata_address(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if arguments.is_empty() && name.starts_with("metadata.") => true,
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "sign_extend" | "truncate"
            ) =>
            {
                Self::is_metadata_address(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "+" | "-") => {
                (matches!(right.kind, SemanticExpressionKind::Constant { .. })
                    && Self::is_metadata_address(left))
                    || (operator.as_ref() == "+"
                        && matches!(left.kind, SemanticExpressionKind::Constant { .. })
                        && Self::is_metadata_address(right))
            }
            _ => false,
        }
    }

    /// await 的结果类型按 await 模式从元数据推；推不出时为空。
    fn await_result_type(
        awaited: &SemanticExpression,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<TypeConstraint> {
        let fields = fields?;
        let awaitable = Self::type_of_expr(awaited)?;
        if !awaitable.is_constructed() {
            return None;
        }
        let awaiter = fields.method_return_type(&MethodKey::new(awaitable, "GetAwaiter"))?;
        let awaiter_type = Self::type_of(&awaiter)?;
        let result = fields.method_return_type(&MethodKey::new(awaiter_type, "GetResult"))?;
        match &result {
            TypeConstraint::Unknown { .. } => None,
            TypeConstraint::ManagedReference { ty: None, .. } => None,
            TypeConstraint::ManagedValue { ty, .. }
                if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void" =>
            {
                None
            }
            _ => Some(result),
        }
    }

    pub fn reads_state(expression: &SemanticExpression, state_locals: &HashSet<i32>) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Field { key, .. } => key.name.contains("1__state"),
                SemanticExpressionKind::Local { id, .. } => state_locals.contains(id),
                _ => false,
            })
    }

    /// 按 state 的值（默认进入时的 -1）求条件的真假；认 `state ⋈ 常量`（两侧可换）与其上的 `!`。
    pub fn evaluate(
        condition: &SemanticExpression,
        state_locals: &HashSet<i32>,
        state: i32,
    ) -> Option<bool> {
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind {
            if operator.as_ref() == "!" {
                return Self::evaluate(operand, state_locals, state).map(|inner| !inner);
            }
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        let left_value = Self::at_state(left, state_locals, state)?;
        let right_value = Self::at_state(right, state_locals, state)?;
        // 比较按两侧的整数宽度与符号做。
        let width = Self::width_of(&left.ty)
            .or_else(|| Self::width_of(&right.ty))
            .unwrap_or(32);
        let unsigned =
            operator.ends_with('u') || Self::is_unsigned(&left.ty) || Self::is_unsigned(&right.ty);
        let mask: u64 = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let a = (left_value as u64) & mask;
        let b = (right_value as u64) & mask;
        let shift = 64 - std::cmp::min(width, 64);
        let x = ((a << shift) as i64) >> shift;
        let y = ((b << shift) as i64) >> shift;
        match operator.trim_end_matches('u') {
            "==" | "eq" => Some(a == b),
            "!=" | "ne" => Some(a != b),
            "<" => Some(if unsigned { a < b } else { x < y }),
            "<=" => Some(if unsigned { a <= b } else { x <= y }),
            ">" => Some(if unsigned { a > b } else { x > y }),
            ">=" => Some(if unsigned { a >= b } else { x >= y }),
            _ => None,
        }
    }

    /// state 取给定值时这个表达式的值：状态本身、常量，以及它们的加减。
    fn at_state(
        expression: &SemanticExpression,
        state_locals: &HashSet<i32>,
        state: i32,
    ) -> Option<i64> {
        let peeled = Self::peel(expression);
        if Self::is_state(&peeled, state_locals) {
            return Some(state as i64);
        }
        if let Some(constant) = try_int64(&peeled) {
            return Some(constant);
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        {
            if matches!(operator.as_ref(), "+" | "-") {
                let left_value = Self::at_state(left, state_locals, state)?;
                let right_value = Self::at_state(right, state_locals, state)?;
                return Some(if operator.as_ref() == "+" {
                    left_value.wrapping_add(right_value)
                } else {
                    left_value.wrapping_sub(right_value)
                });
            }
        }
        None
    }

    fn width_of(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 1 => Some(*width),
            _ => None,
        }
    }

    fn is_unsigned(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        )
    }

    fn is_state(expression: &SemanticExpression, state_locals: &HashSet<i32>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Field { key, .. } => key.name.contains("1__state"),
            SemanticExpressionKind::Local { id, .. } => state_locals.contains(id),
            _ => false,
        }
    }

    fn peel(expression: &SemanticExpression) -> SemanticExpression {
        match &expression.kind {
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "sign_extend"
                    | "zero_extend"
                    | "truncate"
                    | "copy"
                    | "int_convert"
                    | "uint_convert"
                    | "cast"
            ) =>
            {
                Self::peel(operand)
            }
            _ => expression.clone(),
        }
    }

    /// 挂起区：从完成测试为假的那条边起，每条路径都只做协议簿记，恰好经过一次 Await*OnCompleted，然后 return。
    pub fn is_proven_suspend_chain(
        blocks: &HashMap<i32, SemanticBlock>,
        start: i32,
        start_index: usize,
        suspended_state: Option<i32>,
    ) -> bool {
        let mut initial_state_locals: HashSet<i32> = HashSet::new();
        let mut initial_constants: HashMap<i32, i64> = HashMap::new();
        let frame_addresses = Self::collect_frame_address_locals(blocks);

        // 先沿唯一无条件前驱往上回溯（最多 4 跳），再扫描 start 块里位于 `state = k` 之前的纯局部常量赋值。
        let mut setup_chain: Vec<(SemanticBlock, usize)> = Vec::new();
        if let Some(start_block) = blocks.get(&start).cloned() {
            if start_index > 0 {
                setup_chain.push((
                    start_block.clone(),
                    std::cmp::min(start_index, start_block.statements.len()),
                ));
            }
            let mut current_pred_target = start;
            let mut walked_preds: HashSet<i32> = HashSet::from([start]);
            for _ in 0..4 {
                let mut sole_pred: Option<SemanticBlock> = None;
                let mut pred_count = 0usize;
                for candidate in blocks.values() {
                    if statement_successors(candidate).contains(&current_pred_target) {
                        pred_count += 1;
                        sole_pred = Some(candidate.clone());
                        if pred_count > 1 {
                            break;
                        }
                    }
                }
                let Some(sole_pred) = sole_pred else {
                    break;
                };
                if pred_count != 1
                    || !walked_preds.insert(sole_pred.id)
                    || !matches!(
                        sole_pred.statements.last().map(|stmt| &stmt.kind),
                        Some(SemanticStatementKind::Branch { .. })
                    )
                {
                    break;
                }
                setup_chain.push((sole_pred.clone(), sole_pred.statements.len()));
                current_pred_target = sole_pred.id;
            }
            setup_chain.reverse();
            for (setup_block, limit) in &setup_chain {
                for statement in setup_block.statements.iter().take(*limit) {
                    Self::track_suspend_constants(
                        statement,
                        suspended_state,
                        &mut initial_state_locals,
                        &mut initial_constants,
                    );
                }
            }
        }

        // 块 → 进入时是否已挂起。同一块以两种状态进入就不认。
        let mut entered: HashMap<i32, bool> = HashMap::new();
        let mut pending: Vec<(i32, bool, HashSet<i32>, HashMap<i32, i64>)> =
            vec![(start, false, initial_state_locals, initial_constants)];
        while let Some((block_id, suspended_in, state_locals_in, constants_in)) = pending.pop() {
            if let Some(before) = entered.get(&block_id) {
                if *before != suspended_in {
                    return false;
                }
                continue;
            }
            if entered.len() >= 16 {
                return false;
            }
            let Some(block) = blocks.get(&block_id).cloned() else {
                return false;
            };
            entered.insert(block_id, suspended_in);
            let mut suspended = suspended_in;
            let mut state_locals = state_locals_in;
            let mut constants = constants_in;
            let mut terminated = false;
            let statements: Vec<SemanticStatement> = if block_id == start {
                block.statements.iter().skip(start_index).cloned().collect()
            } else {
                block.statements.to_vec()
            };
            for statement in &statements {
                if Self::is_builder_await(statement) {
                    if suspended {
                        return false;
                    }
                    suspended = true;
                    continue;
                }

                Self::track_suspend_constants(
                    statement,
                    suspended_state,
                    &mut state_locals,
                    &mut constants,
                );

                match &statement.kind {
                    SemanticStatementKind::Return { value: None } if suspended => {}
                    SemanticStatementKind::Branch { target_block } => {
                        pending.push((
                            *target_block,
                            suspended,
                            state_locals.clone(),
                            constants.clone(),
                        ));
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } => {
                        if !Self::is_side_effect_free(condition) {
                            if !Self::is_unobservable_after_return(
                                statement,
                                Some(&frame_addresses),
                            ) {
                                return false;
                            }
                            continue;
                        }
                        match Self::evaluate_with_constants(
                            condition,
                            &state_locals,
                            suspended_state,
                            &constants,
                        ) {
                            Some(taken) => {
                                pending.push((
                                    if taken { *true_block } else { *false_block },
                                    suspended,
                                    state_locals.clone(),
                                    constants.clone(),
                                ));
                            }
                            None => {
                                pending.push((
                                    *true_block,
                                    suspended,
                                    state_locals.clone(),
                                    constants.clone(),
                                ));
                                pending.push((
                                    *false_block,
                                    suspended,
                                    state_locals.clone(),
                                    constants.clone(),
                                ));
                            }
                        }
                    }
                    _ => {
                        if !Self::is_unobservable_after_return(statement, Some(&frame_addresses)) {
                            return false;
                        }
                        continue;
                    }
                }
                terminated = true;
                break;
            }
            if !terminated {
                return false;
            }
        }
        true
    }

    fn collect_frame_address_locals(blocks: &HashMap<i32, SemanticBlock>) -> HashSet<i32> {
        let mut frame_locals: HashSet<i32> = HashSet::new();
        let mut assigns: Vec<(i32, SemanticExpression)> = Vec::new();
        for block in blocks.values() {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if let SemanticExpressionKind::Local {
                        id, preferred_name, ..
                    } = &target.kind
                    {
                        assigns.push((*id, (**value).clone()));
                        let is_sp = preferred_name.as_ref().is_some_and(|name| {
                            name.as_ref() == "sp"
                                || name.as_ref() == "fp"
                                || (name.len() > 2 && name.starts_with("sp#"))
                        });
                        if is_sp {
                            frame_locals.insert(*id);
                        }
                    }
                }
            }
        }

        loop {
            let mut changed = false;
            for (target_id, value) in &assigns {
                if frame_locals.contains(target_id) {
                    continue;
                }
                let derives = match &value.kind {
                    SemanticExpressionKind::Local { id, .. } => frame_locals.contains(id),
                    SemanticExpressionKind::Binary { operator, left, right, .. }
                        if matches!(operator.as_ref(), "+" | "-") =>
                    {
                        matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if frame_locals.contains(id))
                            || matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if frame_locals.contains(id))
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if matches!(name.as_ref(), "ptr.add" | "ptr.subtract" | "arm64.add") =>
                    {
                        arguments.first().is_some_and(|first| {
                            matches!(&first.kind, SemanticExpressionKind::Local { id, .. } if frame_locals.contains(id))
                        })
                    }
                    _ => false,
                };
                if derives {
                    changed |= frame_locals.insert(*target_id);
                }
            }
            if !changed {
                break;
            }
        }
        frame_locals
    }

    fn track_suspend_constants(
        statement: &SemanticStatement,
        suspended_state: Option<i32>,
        state_locals: &mut HashSet<i32>,
        constants: &mut HashMap<i32, i64>,
    ) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let SemanticExpressionKind::Local {
            id: assigned_id, ..
        } = &target.kind
        else {
            return;
        };
        if let Some(known) = suspended_state {
            if Self::reads_state(value, state_locals)
                || try_int64(value).is_some_and(|bits| bits as i32 == known)
            {
                state_locals.insert(*assigned_id);
            } else {
                state_locals.remove(assigned_id);
            }
        }
        match Self::at_known_value(value, state_locals, suspended_state, constants) {
            Some(evaluated) => {
                constants.insert(*assigned_id, evaluated);
            }
            None => {
                constants.remove(assigned_id);
            }
        }
    }

    fn evaluate_with_constants(
        condition: &SemanticExpression,
        state_locals: &HashSet<i32>,
        suspended_state: Option<i32>,
        constants: &HashMap<i32, i64>,
    ) -> Option<bool> {
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind {
            if operator.as_ref() == "!" {
                return Self::evaluate_with_constants(
                    operand,
                    state_locals,
                    suspended_state,
                    constants,
                )
                .map(|inner| !inner);
            }
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        let left_value = Self::at_known_value(left, state_locals, suspended_state, constants)?;
        let right_value = Self::at_known_value(right, state_locals, suspended_state, constants)?;
        let width = Self::width_of(&left.ty)
            .or_else(|| Self::width_of(&right.ty))
            .unwrap_or(32);
        let unsigned =
            operator.ends_with('u') || Self::is_unsigned(&left.ty) || Self::is_unsigned(&right.ty);
        let mask: u64 = if width >= 64 {
            u64::MAX
        } else {
            (1u64 << width) - 1
        };
        let a = (left_value as u64) & mask;
        let b = (right_value as u64) & mask;
        let shift = 64 - std::cmp::min(width, 64);
        let x = ((a << shift) as i64) >> shift;
        let y = ((b << shift) as i64) >> shift;
        match operator.trim_end_matches('u') {
            "==" | "eq" => Some(a == b),
            "!=" | "ne" => Some(a != b),
            "<" => Some(if unsigned { a < b } else { x < y }),
            "<=" => Some(if unsigned { a <= b } else { x <= y }),
            ">" => Some(if unsigned { a > b } else { x > y }),
            ">=" => Some(if unsigned { a >= b } else { x >= y }),
            _ => None,
        }
    }

    fn at_known_value(
        expression: &SemanticExpression,
        state_locals: &HashSet<i32>,
        suspended_state: Option<i32>,
        constants: &HashMap<i32, i64>,
    ) -> Option<i64> {
        let peeled = Self::peel(expression);
        if let Some(known) = suspended_state {
            if Self::is_state(&peeled, state_locals) {
                return Some(known as i64);
            }
        }
        if let Some(constant) = try_int64(&peeled) {
            return Some(constant);
        }
        if let SemanticExpressionKind::Local { id, .. } = &peeled.kind {
            if let Some(value) = constants.get(id) {
                return Some(*value);
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        {
            if matches!(
                operator.as_ref(),
                "+" | "-" | "|" | "&" | "^" | "<<" | ">>" | ">>u" | ">>>"
            ) {
                let left_value =
                    Self::at_known_value(left, state_locals, suspended_state, constants)?;
                let right_value =
                    Self::at_known_value(right, state_locals, suspended_state, constants)?;
                let width = Self::width_of(&peeled.ty)
                    .or_else(|| Self::width_of(&left.ty))
                    .unwrap_or(64);
                let mask: u64 = if width >= 64 {
                    u64::MAX
                } else {
                    (1u64 << width) - 1
                };
                let shift_amount = (right_value as i32) & (if width <= 32 { 31 } else { 63 });
                let u_left = (left_value as u64) & mask;
                let u_right = (right_value as u64) & mask;
                let raw: i64 = match operator.as_ref() {
                    "+" => (u_left.wrapping_add(u_right)) as i64,
                    "-" => (u_left.wrapping_sub(u_right)) as i64,
                    "|" => (u_left | u_right) as i64,
                    "&" => (u_left & u_right) as i64,
                    "^" => (u_left ^ u_right) as i64,
                    "<<" => (u_left << shift_amount) as i64,
                    ">>" => {
                        if width < 64 {
                            (((u_left << (64 - width)) as i64) >> (64 - width)) >> shift_amount
                        } else {
                            left_value >> shift_amount
                        }
                    }
                    ">>u" | ">>>" => (u_left >> shift_amount) as i64,
                    _ => return None,
                };
                if width < 64 {
                    let u_value = (raw as u64) & mask;
                    return Some(if Self::is_unsigned(&peeled.ty) {
                        u_value as i64
                    } else {
                        ((u_value << (64 - width)) as i64) >> (64 - width)
                    });
                }
                return Some(raw);
            }
        }
        None
    }

    fn trim_dead_hoisted_zero_cleanups(
        statements: &mut Vec<SemanticStatement>,
        hoisted: &HoistedLocals,
        return_value: Option<&SemanticExpression>,
    ) {
        // Roslyn 在 SetResult 之前把引用类型的提升局部清成 null：之后只剩 return，这些写是死的。
        while let Some(last) = statements.last() {
            let SemanticStatementKind::Assign { target, value } = &last.kind else {
                break;
            };
            let SemanticExpressionKind::Local { id: cleared_id, .. } = &target.kind else {
                break;
            };
            if !hoisted.is_hoisted(*cleared_id) {
                break;
            }
            if try_int64(value) != Some(0) {
                break;
            }
            let read_in_return = return_value.is_some_and(|value| {
                SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
                    .iter()
                    .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == *cleared_id))
            });
            if read_in_return {
                break;
            }
            statements.pop();
        }
    }

    fn reads_builder_storage(field: &SemanticExpression) -> bool {
        let mut current: Option<&SemanticExpression> = Some(field);
        while let Some(SemanticExpressionKind::Field { key, receiver, .. }) =
            current.map(|item| &item.kind)
        {
            if key.name.contains("t__builder") {
                return true;
            }
            current = receiver.as_deref();
        }
        false
    }

    fn reads_any_local(expression: &SemanticExpression, locals: &HashSet<i32>) -> bool {
        !locals.is_empty()
            && SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
                .iter()
                .any(|node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if locals.contains(id)))
    }

    /// 检查从 `state = -2` 之后到达方法返回前是否存在用户副作用。
    fn is_pure_completion_region(
        blocks: &HashMap<i32, SemanticBlock>,
        start_block: i32,
        from_index: usize,
        builder_locals: &HashSet<i32>,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(start_block, from_index)];
        while let Some((block_id, from)) = pending.pop() {
            if from == 0 && !seen.insert(block_id) {
                continue;
            }
            if seen.len() > 32 {
                return false;
            }
            let Some(block) = blocks.get(&block_id) else {
                return false;
            };
            for stmt in block.statements.iter().skip(from) {
                if AsyncStateMachineFolding::is_set_exception(stmt)
                    || Self::is_inlined_builder_dispatch(stmt, "::SetException")
                    || AsyncStateMachineFolding::try_completion(stmt).is_some()
                    || Self::is_inlined_builder_dispatch(stmt, "::SetResult")
                    || AsyncStateMachineFolding::is_bookkeeping(stmt)
                    || AsyncStateMachineFolding::is_protocol_storage_write(stmt)
                    || Self::is_protocol_field_copy(stmt)
                    || Self::try_indirect_promise_argument(stmt).is_some()
                {
                    continue;
                }
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                    if Self::is_builder_local_member(target, Some(builder_locals))
                        && Self::is_side_effect_free(value)
                    {
                        continue;
                    }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && Self::is_side_effect_free(value)
                    {
                        continue;
                    }
                    if matches!(&target.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), .. }
                        if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }))
                        && Self::is_side_effect_free(value)
                    {
                        continue;
                    }
                }
                if matches!(
                    stmt.kind,
                    SemanticStatementKind::Return { .. }
                        | SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                ) {
                    continue;
                }
                if Self::is_unobservable_after_return(stmt, None) {
                    continue;
                }
                // 用户调用、用户堆字段写、数组写、Throw、MemoryFence 等：state = -2 被提前调度了。
                return false;
            }
            pending.extend(
                statement_successors(block)
                    .into_iter()
                    .map(|target| (target, 0)),
            );
        }
        true
    }

    /// 某条 `SetResult` 之后的路径只做纯跳转并返回，无其他用户副作用。
    fn is_pure_return_tail(
        blocks: &HashMap<i32, SemanticBlock>,
        start_block: i32,
        from_index: usize,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(start_block, from_index)];
        while let Some((block_id, from)) = pending.pop() {
            if from == 0 && !seen.insert(block_id) {
                continue;
            }
            if seen.len() > 16 {
                return false;
            }
            let Some(block) = blocks.get(&block_id) else {
                return false;
            };
            let mut terminated = false;
            for stmt in block.statements.iter().skip(from) {
                match &stmt.kind {
                    SemanticStatementKind::Return { value: None } => {
                        terminated = true;
                        break;
                    }
                    SemanticStatementKind::Branch { target_block } => {
                        pending.push((*target_block, 0));
                        terminated = true;
                        break;
                    }
                    _ => {
                        if !Self::is_unobservable_after_return(stmt, None) {
                            return false;
                        }
                    }
                }
            }
            if !terminated {
                return false;
            }
        }
        true
    }

    /// 从 `if (builder.runnerPromise == null)` 分叉往下的所有路径仅含 builder 完成协议并以 return 结束。
    fn is_pure_builder_completion_tail(
        blocks: &HashMap<i32, SemanticBlock>,
        branch_block: i32,
        branch_index: usize,
        builder_locals: &HashSet<i32>,
    ) -> bool {
        let Some(head) = blocks.get(&branch_block) else {
            return false;
        };
        if branch_index >= head.statements.len() {
            return false;
        }
        let SemanticStatementKind::ConditionalBranch {
            true_block,
            false_block,
            ..
        } = &head.statements[branch_index].kind
        else {
            return false;
        };
        let (true_block, false_block) = (*true_block, *false_block);

        let mut saw_completion = false;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![true_block, false_block];
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            if seen.len() > 16 {
                return false;
            }
            let Some(block) = blocks.get(&id) else {
                return false;
            };
            let mut terminated = false;
            for stmt in block.statements.iter() {
                if AsyncStateMachineFolding::is_set_exception(stmt) {
                    return false;
                }
                if AsyncStateMachineFolding::try_completion(stmt).is_some() {
                    saw_completion = true;
                    continue;
                }
                let is_builder_field_write = matches!(&stmt.kind, SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Field { .. })
                        && ((AsyncStateMachineFolding::is_protocol_storage_write(stmt)
                            && !Self::is_builder_root_field(target))
                            || Self::is_builder_local_member(target, Some(builder_locals)))
                        && Self::is_side_effect_free(value));
                if is_builder_field_write {
                    saw_completion = true;
                    continue;
                }
                match &stmt.kind {
                    SemanticStatementKind::Return { value: None } => {
                        terminated = true;
                        break;
                    }
                    SemanticStatementKind::Branch { target_block } => {
                        pending.push(*target_block);
                        terminated = true;
                        break;
                    }
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block: tb,
                        false_block: fb,
                    } if Self::is_side_effect_free(condition) => {
                        pending.push(*tb);
                        pending.push(*fb);
                        terminated = true;
                        break;
                    }
                    _ => {
                        if !Self::is_unobservable_after_return(stmt, None) {
                            return false;
                        }
                    }
                }
            }
            if !terminated {
                return false;
            }
        }
        saw_completion
    }

    /// 把协议字段读进局部：只给挂起 / resume / 完成用，源码里没有。
    fn is_protocol_field_copy(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(&value.kind, SemanticExpressionKind::Field { .. })
                && AsyncStateMachineFolding::is_protocol_storage_read(value))
    }

    fn try_indirect_promise_argument(statement: &SemanticStatement) -> Option<SemanticExpression> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if name.as_ref() != "call.indirect" || arguments.len() < 2 {
            return None;
        }
        let receiver = &arguments[0];
        let is_runnerpromise_field = matches!(&receiver.kind, SemanticExpressionKind::Field { key, .. }
            if key.name.as_ref() == "runnerPromise");
        let is_promise_iface = matches!(&receiver.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if key.name.starts_with("IStateMachineRunnerPromise"));
        (is_runnerpromise_field || is_promise_iface).then(|| arguments[1].clone())
    }

    /// `state = -2` 之后沿正常边走到 return 用的内联 builder 派发识别（metadata 名后缀）。
    pub fn is_inlined_builder_dispatch(statement: &SemanticStatement, method_suffix: &str) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.starts_with("metadata.method:") && name.contains(method_suffix))
            })
    }

    // ------------------------------------------------------------------ async iterator (IAsyncEnumerable<T>)

    fn infer_async_iterator_initial_state(move_next: &SemanticMethod) -> i32 {
        for statement in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if Self::state_written(statement).is_some_and(|state| state <= -3) {
                return -3;
            }
            if let SemanticStatementKind::ConditionalBranch { condition, .. } = &statement.kind {
                if let SemanticExpressionKind::Binary { left, right, .. } = &condition.kind {
                    if try_int64(&Self::peel(left)).is_some_and(|value| value <= -3)
                        || try_int64(&Self::peel(right)).is_some_and(|value| value <= -3)
                    {
                        return -3;
                    }
                }
            }
        }
        INITIAL_STATE
    }

    fn build_async_iterator_yield_resumes(
        move_next: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        switches: Option<&dyn ISwitchStructureProvider>,
        initial_state: i32,
        await_states: &HashSet<i32>,
    ) -> HashMap<i32, i32> {
        let mut candidate_states: HashSet<i32> = HashSet::new();
        for statement in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let Some(state) = Self::state_written(statement) {
                if state != INITIAL_STATE
                    && state != COMPLETED_STATE
                    && state != initial_state
                    && !await_states.contains(&state)
                {
                    candidate_states.insert(state);
                }
            }
        }
        let mut resumes: HashMap<i32, i32> = HashMap::new();
        for state in candidate_states {
            if let Some(target) =
                Self::resolve_state_dispatch_target(move_next, blocks, switches, state)
            {
                resumes.insert(state, target);
            }
        }
        resumes
    }

    fn resolve_state_dispatch_target(
        move_next: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        switches: Option<&dyn ISwitchStructureProvider>,
        state: i32,
    ) -> Option<i32> {
        let mut state_locals: HashSet<i32> = HashSet::new();
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = move_next.entry_block_id;
        for _ in 0..16 {
            if !visited.insert(current) {
                return None;
            }
            let block = blocks.get(&current)?;
            let mut dispatched = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if Self::reads_state(value, &state_locals) {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            state_locals.insert(*id);
                            continue;
                        }
                    }
                }
                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &statement.kind
                {
                    if Self::reads_state(condition, &state_locals) {
                        let taken = Self::evaluate(condition, &state_locals, state)?;
                        current = if taken { *true_block } else { *false_block };
                        dispatched = true;
                        break;
                    }
                }
                if matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. }) {
                    if let Some(table) =
                        switches.and_then(|provider| provider.get_switch(move_next, block))
                    {
                        if Self::reads_state(&table.selector, &state_locals) {
                            current = Self::table_target(
                                move_next,
                                block,
                                switches,
                                &state_locals,
                                state,
                            )?;
                            dispatched = true;
                            break;
                        }
                    }
                }
            }
            if !dispatched {
                return if current == move_next.entry_block_id {
                    None
                } else {
                    Some(current)
                };
            }
        }
        None
    }

    fn try_current_write(statement: &SemanticStatement) -> Option<SemanticExpression> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Field {
            key,
            is_static,
            receiver,
        } = &target.kind
        else {
            return None;
        };
        if *is_static || !key.name.contains("2__current") {
            return None;
        }
        if !matches!(
            receiver.as_ref().map(|item| &item.kind),
            Some(SemanticExpressionKind::Parameter { index: -1, .. })
        ) {
            return None;
        }
        Some((**value).clone())
    }

    fn is_async_iterator_yield_tail(
        blocks: &HashMap<i32, SemanticBlock>,
        start_block: i32,
        from_index: usize,
    ) -> bool {
        let mut saw_true_set_result = false;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(start_block, from_index)];
        while let Some((block_id, from)) = pending.pop() {
            if from == 0 && !seen.insert(block_id) {
                continue;
            }
            if seen.len() > 16 {
                return false;
            }
            let Some(block) = blocks.get(&block_id) else {
                return false;
            };
            let mut terminated = false;
            for stmt in block.statements.iter().skip(from) {
                if let Some((Some(arg), _)) = AsyncStateMachineFolding::try_completion(stmt) {
                    if try_int64(&Self::peel(&arg)).is_some_and(|bits| bits != 0) {
                        saw_true_set_result = true;
                        continue;
                    }
                }
                match &stmt.kind {
                    SemanticStatementKind::Return { value: None } => {
                        terminated = true;
                        break;
                    }
                    SemanticStatementKind::Branch { target_block } => {
                        pending.push((*target_block, 0));
                        terminated = true;
                        break;
                    }
                    _ => {
                        if !Self::is_unobservable_after_return(stmt, None)
                            && !AsyncStateMachineFolding::is_bookkeeping(stmt)
                        {
                            return false;
                        }
                    }
                }
            }
            if !terminated {
                return false;
            }
        }
        saw_true_set_result
    }

    fn yield_return_statement(
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> SemanticStatement {
        SemanticStatement {
            kind: SemanticStatementKind::Expression {
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("yield.return"),
                        arguments: Arc::from(vec![value.clone()]),
                        access: None,
                        is_slot_address: false,
                        access_width: 0,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::new()),
                        argument_registers: Arc::from(Vec::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: TypeConstraint::ManagedValue {
                        ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                }),
            },
            evidence: evidence.clone(),
        }
    }

    fn yield_break_statement(evidence: &EvidenceSet) -> SemanticStatement {
        SemanticStatement {
            kind: SemanticStatementKind::Return {
                value: Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from("yield.break"),
                        arguments: Arc::from(Vec::new()),
                        access: None,
                        is_slot_address: false,
                        access_width: 0,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::new()),
                        argument_registers: Arc::from(Vec::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: TypeConstraint::ManagedValue {
                        ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                })),
            },
            evidence: evidence.clone(),
        }
    }

    fn reads_dispose_mode(expression: &SemanticExpression, dispose_locals: &HashSet<i32>) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| Self::is_dispose_mode_expr(node, dispose_locals))
    }

    fn evaluate_dispose_mode(
        condition: &SemanticExpression,
        dispose_locals: &HashSet<i32>,
    ) -> Option<bool> {
        let peeled = Self::peel(condition);
        if Self::is_dispose_mode_expr(&peeled, dispose_locals) {
            return Some(false);
        }
        if let SemanticExpressionKind::Unary { operator, operand } = &peeled.kind {
            if operator.as_ref() == "!" {
                return Self::evaluate_dispose_mode(operand, dispose_locals).map(|value| !value);
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &peeled.kind
        {
            if matches!(operator.as_ref(), "==" | "!=") {
                if Self::is_dispose_mode_expr(&Self::peel(left), dispose_locals) {
                    if let Some(rv) = try_int64(&Self::peel(right)) {
                        return Some(if operator.as_ref() == "==" {
                            rv == 0
                        } else {
                            rv != 0
                        });
                    }
                }
                if Self::is_dispose_mode_expr(&Self::peel(right), dispose_locals) {
                    if let Some(lv) = try_int64(&Self::peel(left)) {
                        return Some(if operator.as_ref() == "==" {
                            lv == 0
                        } else {
                            lv != 0
                        });
                    }
                }
            }
        }
        None
    }

    fn is_dispose_mode_expr(
        expression: &SemanticExpression,
        dispose_locals: &HashSet<i32>,
    ) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Field { key, .. } if key.name.contains("w__disposeMode"))
            || matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if dispose_locals.contains(id))
    }

    // ------------------------------------------------------------------ catch-all

    /// 编译器包在整个体外面的 catch-all：落地点沿正常边走到 `state = -2`，
    /// 之后把异常交给 builder（`SetException`，或内联成写 builder 的异常字段）。
    pub fn find_compiler_catch_all_pads(blocks: &HashMap<i32, SemanticBlock>) -> HashSet<i32> {
        let mut pads: HashSet<i32> = HashSet::new();
        for block in blocks.values() {
            for &pad in block.exception_successors.iter() {
                if !pads.contains(&pad) && Self::completes_with_exception(pad, blocks) {
                    pads.insert(pad);
                }
            }
        }
        pads
    }

    fn completes_with_exception(start: i32, blocks: &HashMap<i32, SemanticBlock>) -> bool {
        // 在无异常边的正常控制流上跟踪局部整型常量，同时一旦发现正常完成路径即不是 catch-all。
        fn enqueue(
            target: i32,
            outgoing: &HashMap<i32, i64>,
            states: &mut HashMap<i32, HashMap<i32, i64>>,
            pending: &mut VecDeque<(i32, HashMap<i32, i64>)>,
        ) {
            match states.get_mut(&target) {
                None => {
                    let copy = outgoing.clone();
                    states.insert(target, copy.clone());
                    pending.push_back((target, copy));
                }
                Some(existing) => {
                    // 汇合点按交集合并常量表。
                    let mut changed = false;
                    let keys: Vec<i32> = existing.keys().copied().collect();
                    for key in keys {
                        if outgoing.get(&key) != existing.get(&key) {
                            existing.remove(&key);
                            changed = true;
                        }
                    }
                    if changed {
                        let snapshot = existing.clone();
                        pending.push_back((target, snapshot));
                    }
                }
            }
        }

        let mut states: HashMap<i32, HashMap<i32, i64>> = HashMap::new();
        let mut pending: VecDeque<(i32, HashMap<i32, i64>)> = VecDeque::new();
        let entry: HashMap<i32, i64> = HashMap::new();
        states.insert(start, entry.clone());
        pending.push_back((start, entry));
        let mut saw_set_exception = false;
        let mut visited_steps = 0usize;

        while let Some((id, incoming)) = pending.pop_front() {
            if visited_steps >= 128 {
                break;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            visited_steps += 1;

            let mut constants = incoming;
            let mut completes: Option<usize> = None;
            let mut direct_set_exception = false;
            for (index, statement) in block.statements.iter().enumerate() {
                if completes.is_none() && Self::state_written(statement) == Some(COMPLETED_STATE) {
                    completes = Some(index);
                }

                // Clang 对无后续状态读取的 catch-all（例如 UniTaskVoid）会死存储消除
                // `this.<>1__state = -2`，直接调用 `builder.SetException(e)` 或写 `builder.ex = e` 后返回。
                if completes.is_none()
                    && (AsyncStateMachineFolding::is_set_exception(statement)
                        || Self::is_inlined_builder_dispatch(statement, "::SetException")
                        || Self::is_builder_exception_field_write(statement))
                {
                    direct_set_exception = true;
                }

                if completes.is_none()
                    && (AsyncStateMachineFolding::try_completion(statement).is_some()
                        || Self::is_inlined_builder_dispatch(statement, "::SetResult"))
                {
                    return false;
                }

                // 在到达编译器 `state = -2` / `SetException` 之前若执行了用户副作用，则不是 catch-all 壳。
                if completes.is_none()
                    && !direct_set_exception
                    && Self::has_user_effect_in_catch_all_candidate(statement)
                {
                    return false;
                }

                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                        match Self::try_eval_constant(value, &constants) {
                            Some(resolved) => {
                                constants.insert(*target_id, resolved);
                            }
                            None => {
                                constants.remove(target_id);
                            }
                        }
                    }
                }
            }

            if let Some(completes_index) = completes {
                if Self::region_sets_exception(blocks, id, completes_index) {
                    saw_set_exception = true;
                } else {
                    // 正常完成（SetResult）：是用户 catch，绝非编译器的 catch-all。
                    return false;
                }
                continue;
            }

            if direct_set_exception {
                saw_set_exception = true;
                continue;
            }

            // 只沿正常流走；落地点入口的 personality 选择子只走托管异常那臂。
            if let Some(last) = block.statements.last() {
                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &last.kind
                {
                    if let Some(managed) = CxxLandingPadFolding::managed_catch_arm(
                        *true_block,
                        *false_block,
                        condition,
                        blocks,
                    ) {
                        enqueue(managed, &constants, &mut states, &mut pending);
                        continue;
                    }
                    if let Some(taken) = Self::try_eval_condition(condition, &constants) {
                        enqueue(
                            if taken { *true_block } else { *false_block },
                            &constants,
                            &mut states,
                            &mut pending,
                        );
                        continue;
                    }
                }
            }

            let successors = statement_successors(block);
            if successors.is_empty() {
                let terminator = block.statements.last();
                let continues_unwind = terminator.is_some_and(|stmt| {
                    SyntheticNoreturn::is_terminator(stmt)
                        || matches!(
                            &stmt.kind,
                            SemanticStatementKind::Throw {
                                runtime_raised: true,
                                ..
                            }
                        )
                });
                if continues_unwind {
                    continue;
                }
                return false;
            }

            for successor in successors {
                enqueue(successor, &constants, &mut states, &mut pending);
            }
        }

        // 若因达到步数上限而仍有未探索路径，保守判为 false。
        saw_set_exception && pending.is_empty()
    }

    fn is_builder_exception_field_write(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
            return false;
        };
        matches!(&target.kind, SemanticExpressionKind::Field { .. })
            && AsyncStateMachineFolding::is_protocol_storage_write(statement)
            && Self::is_direct_builder_member(target, None)
            && Self::type_of_expr(target).is_some_and(|owner| {
                owner.namespace.as_ref() == "System" && owner.name.as_ref() == "Exception"
            })
    }

    fn has_user_effect_in_catch_all_candidate(statement: &SemanticStatement) -> bool {
        if AsyncStateMachineFolding::is_bookkeeping(statement)
            || AsyncStateMachineFolding::is_protocol_storage_write(statement)
            || Self::is_protocol_field_copy(statement)
            || SyntheticNoreturn::is_terminator(statement)
        {
            return false;
        }

        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            // 未折叠的 store.unknown 很可能是用户 catch 里的字段写，保守判为有副作用。
            return true;
        }

        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if matches!(target.kind, SemanticExpressionKind::Field { .. })
                && !Self::is_direct_builder_member(target, None)
            {
                return true;
            }
            if matches!(
                target.kind,
                SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Dereference { .. }
            ) {
                return true;
            }
        }

        for expr in SemanticExpressionWalk::all_statement(statement) {
            match &expr.kind {
                SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Lambda { .. }
                | SemanticExpressionKind::ArrayElement { .. } => return true,
                SemanticExpressionKind::Field { .. } => {
                    if !Self::is_catch_all_protocol_field_read(&expr) {
                        return true;
                    }
                }
                SemanticExpressionKind::Call {
                    display_name,
                    method,
                    ..
                } => {
                    let name = method
                        .as_ref()
                        .map(|key| key.name.as_ref())
                        .unwrap_or(display_name.as_ref());
                    let owner_name = method
                        .as_ref()
                        .map(|key| key.declaring_type.name.as_ref())
                        .unwrap_or("");
                    let is_helper = name.contains("__cxa_")
                        || name.contains("_Unwind_")
                        || name.contains("il2cpp_codegen_")
                        || AsyncStateMachineFolding::is_builder_call(Some(&expr))
                        || owner_name.contains("ExceptionDispatchInfo");
                    if !is_helper {
                        return true;
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "call.unknown" | "call.indirect") =>
                {
                    if !Self::is_personality_or_builder_helper_intrinsic(&expr) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn is_catch_all_protocol_field_read(field: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Field { key, is_static, .. } = &field.kind else {
            return false;
        };
        if Self::is_direct_builder_member(field, None)
            || AsyncStateMachineFolding::is_protocol_storage_read(field)
        {
            return true;
        }
        let owner = &key.declaring_type;
        if AsyncStateMachineFolding::is_compiler_async_builder_type(owner)
            || DisplayClassLambdaFolding::is_state_machine_name(Some(&owner.name))
            || owner.name.contains("RunnerPromise")
            || owner.name.contains("TaskSource")
            || owner.name.contains("Exception")
        {
            return true;
        }
        // 异常包装体 `Il2CppExceptionWrapper.ex`（或协议字段）。
        !*is_static
            && (matches!(
                key.name.as_ref(),
                "ex" | "m_exception" | "runnerPromise" | "core" | "promise"
            ) || CompilerGeneratedNames::is_state_machine_field(Some(&key.name)))
    }

    fn is_personality_or_builder_helper_intrinsic(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return false;
        };
        if matches!(
            name.as_ref(),
            "il2cpp.write_barrier"
                | "il2cpp.metadata_init"
                | "il2cpp.class_init"
                | "il2cpp.type_init"
                | "il2cpp.null_check"
                | "il2cpp.unwind_resume"
                | "il2cpp.terminate"
        ) || matches!(
            expression.runtime_operation(),
            Some(
                super::runtime_operations::RuntimeOperation::WriteBarrier
                    | super::runtime_operations::RuntimeOperation::MetadataInit
                    | super::runtime_operations::RuntimeOperation::ClassInit
                    | super::runtime_operations::RuntimeOperation::TypeInit
                    | super::runtime_operations::RuntimeOperation::NullCheck
                    | super::runtime_operations::RuntimeOperation::UnwindResume
                    | super::runtime_operations::RuntimeOperation::Terminate
            )
        ) {
            return true;
        }
        if AsyncStateMachineFolding::is_builder_call(Some(expression)) {
            return true;
        }
        let target_name =
            super::async_state_machine_folding::method_name(expression).unwrap_or_default();
        target_name.contains("__cxa_")
            || target_name.contains("_Unwind_")
            || target_name.contains("il2cpp_codegen_")
    }

    fn region_sets_exception(
        blocks: &HashMap<i32, SemanticBlock>,
        start: i32,
        index: usize,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, usize)> = vec![(start, index + 1)];
        while let Some((block_id, from)) = pending.pop() {
            if !seen.insert(block_id) {
                continue;
            }
            let Some(block) = blocks.get(&block_id) else {
                continue;
            };
            for statement in block.statements.iter().skip(from) {
                if AsyncStateMachineFolding::is_set_exception(statement)
                    || Self::is_inlined_builder_dispatch(statement, "::SetException")
                    || Self::is_builder_exception_field_write(statement)
                {
                    return true;
                }
            }
            pending.extend(
                statement_successors(block)
                    .into_iter()
                    .map(|target| (target, 0)),
            );
        }
        false
    }

    fn try_eval_constant(
        expression: &SemanticExpression,
        constants: &HashMap<i32, i64>,
    ) -> Option<i64> {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => try_int64(expression),
            SemanticExpressionKind::Local { id, .. } => constants.get(id).copied(),
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "copy" | "cast" | "zero_extend" | "sign_extend" | "truncate"
            ) =>
            {
                Self::try_eval_constant(operand, constants)
            }
            _ => None,
        }
    }

    fn try_eval_condition(
        condition: &SemanticExpression,
        constants: &HashMap<i32, i64>,
    ) -> Option<bool> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=") {
            return None;
        }
        let lv = Self::try_eval_constant(left, constants)?;
        let rv = Self::try_eval_constant(right, constants)?;
        Some(match operator.as_ref() {
            "==" => lv == rv,
            "!=" => lv != rv,
            "<" => lv < rv,
            "<=" => lv <= rv,
            ">" => lv > rv,
            ">=" => lv >= rv,
            _ => return None,
        })
    }
}

fn written_is_none_or_unread(
    rewritten: &HashMap<i32, Vec<SemanticStatement>>,
    exception_edges: &HashMap<i32, Vec<i32>>,
    id: i32,
    statement: &SemanticStatement,
    written: Option<i32>,
) -> bool {
    // C# 的过滤条件：`WrittenLocal is { } written && (...) && !ReachesRead(...)`；
    // written 为 None 时整项为假（不摘）。此处保持该真值表。
    match written {
        Some(written_id) => !AsyncStateMachineGraph::reaches_read(
            rewritten,
            exception_edges,
            id,
            statement,
            written_id,
        ),
        None => false,
    }
}

fn try_int64_value_of(value: &khymics_core::ir::ConstValue) -> Option<i64> {
    SemanticConstants::try_int64_value(value)
}

fn field_key_of(expression: &SemanticExpression) -> khymics_core::model::FieldKey {
    match &expression.kind {
        SemanticExpressionKind::Field { key, .. } => key.clone(),
        _ => khymics_core::model::FieldKey::new(TypeKey::new("", "", ""), ""),
    }
}

fn hoisted_local_id(expression: &SemanticExpression) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

/// 值类型对象初始化器（`new T { f = v }` 形状；C# 用 Members 一并设置）。
fn new_object_initializer(
    created: TypeKey,
    values: Vec<SemanticExpression>,
    members: Vec<khymics_core::model::FieldKey>,
    parameter_types: Vec<TypeConstraint>,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::NewObject {
            object_type: created.clone(),
            arguments: Arc::from(values),
            parameter_types: Arc::from(parameter_types),
            members: Arc::from(members),
            collection_items: Arc::from(Vec::new()),
        },
        ty: TypeConstraint::ManagedValue {
            ty: created,
            evidence: evidence.clone(),
        },
        evidence: evidence.clone(),
    }
}

/// 语句读到的值：写局部不算读那个局部。
fn value_reads(statement: &SemanticStatement) -> Vec<Arc<SemanticExpression>> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } if written_local(statement).is_some() => {
            SemanticExpressionWalk::all(Some(value))
        }
        SemanticStatementKind::StoreIntrinsic { arguments, .. }
            if written_local(statement).is_some() =>
        {
            let destination = store_destination_index(arguments);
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

// ------------------------------------------------------------------ 字段 → 局部

/// 状态机上的非协议字段：形参在 captures 里；其余是编译器提升的局部，每个字段对应一个新局部。
struct HoistedLocals {
    state_machine: TypeKey,
    captures: HashMap<String, SemanticExpression>,
    locals: HashMap<String, SemanticExpression>,
    self_aliases: HashSet<i32>,
    pure_self_aliases: HashSet<i32>,
    next_id: i32,
}

impl HoistedLocals {
    fn new(
        move_next: &SemanticMethod,
        captures: HashMap<String, SemanticExpression>,
        min_excluded_id: i32,
    ) -> Self {
        let state_machine = move_next.method.declaring_type.clone();
        let mut max = min_excluded_id;
        for expression in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                max = max.max(*id);
            }
        }
        for capture in captures.values() {
            if let SemanticExpressionKind::Local { id, .. } = &capture.kind {
                max = max.max(*id);
            }
        }
        let (self_aliases, pure_self_aliases) =
            Self::collect_self_aliases(move_next, &state_machine);
        Self {
            state_machine,
            captures,
            locals: HashMap::new(),
            self_aliases,
            pure_self_aliases,
            next_id: max + 1,
        }
    }

    fn allocate_synthetic(
        &mut self,
        name: &str,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let local = SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: self.next_id,
                preferred_name: Some(Arc::from(name)),
                ssa_identity: 0,
            },
            ty,
            evidence: evidence.clone(),
        };
        self.next_id += 1;
        local
    }

    /// 这个局部是某个提升字段抬出来的。
    fn is_hoisted(&self, id: i32) -> bool {
        self.locals
            .values()
            .any(|local| hoisted_local_id(local) == id)
    }

    /// 这个局部仅作为状态机 `this` 的别名。
    fn is_pure_self_alias(&self, id: i32) -> bool {
        self.pure_self_aliases.contains(&id)
    }

    fn locals(&self) -> impl Iterator<Item = (&String, &SemanticExpression)> {
        self.locals.iter()
    }

    fn collect_self_aliases(
        move_next: &SemanticMethod,
        state_machine: &TypeKey,
    ) -> (HashSet<i32>, HashSet<i32>) {
        let mut definitions: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for statement in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                    if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if *id == *target_id)
                    {
                        continue;
                    }
                    definitions
                        .entry(*target_id)
                        .or_default()
                        .push((**value).clone());
                }
            }
        }

        let mut aliases: HashSet<i32> = HashSet::new();
        for node in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                if !definitions.contains_key(id) {
                    if let Some(loc_type) = AsyncStateMachineGraph::type_of_expr(&node) {
                        if TypeKey::same_definition(&loc_type, state_machine)
                            || CompilerGeneratedNames::same_type_name(
                                &loc_type.name,
                                &state_machine.name,
                            )
                        {
                            aliases.insert(*id);
                        }
                    }
                }
            }
        }

        loop {
            let mut changed = false;
            for (id, rhs_list) in &definitions {
                if aliases.contains(id) || rhs_list.is_empty() {
                    continue;
                }
                let mut all_valid = true;
                let mut reaches_this = false;
                for rhs in rhs_list {
                    let mut reached = reaches_this;
                    if !Self::is_self_alias_expression(rhs, &aliases, *id, &mut reached) {
                        all_valid = false;
                        break;
                    }
                    reaches_this = reached;
                }
                if all_valid && reaches_this {
                    aliases.insert(*id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        if aliases.is_empty() {
            return (aliases, HashSet::new());
        }

        // 仅当别名除了赋值与作本状态机字段接收者外没有任何其他读取时，才是纯别名。
        let mut escaped: HashSet<i32> = HashSet::new();
        for statement in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let is_alias_assign = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if aliases.contains(id)));
            if is_alias_assign {
                if let SemanticStatementKind::Assign { value, .. } = &statement.kind {
                    Self::scan_escapes(value, &aliases, state_machine, &mut escaped, true);
                }
                continue;
            }
            for root in SemanticExpressionWalk::roots(statement) {
                Self::scan_escapes(&root, &aliases, state_machine, &mut escaped, false);
            }
        }

        let mut pure = aliases.clone();
        pure.retain(|id| !escaped.contains(id));
        (aliases, pure)
    }

    fn is_self_alias_expression(
        expression: &SemanticExpression,
        aliases: &HashSet<i32>,
        self_id: i32,
        reaches_this: &mut bool,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Parameter { index: -1, .. } => {
                *reaches_this = true;
                true
            }
            SemanticExpressionKind::Local { id, .. } if *id == self_id || aliases.contains(id) => {
                if aliases.contains(id) {
                    *reaches_this = true;
                }
                true
            }
            SemanticExpressionKind::Constant { .. } => try_int64(expression) == Some(0),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "arm64.csel" | "cselect")
                && arguments.len() == 3
                && AsyncStateMachineGraph::is_side_effect_free(&arguments[0]) =>
            {
                Self::is_self_alias_expression(&arguments[1], aliases, self_id, reaches_this)
                    && Self::is_self_alias_expression(&arguments[2], aliases, self_id, reaches_this)
            }
            _ => false,
        }
    }

    fn scan_escapes(
        expression: &SemanticExpression,
        aliases: &HashSet<i32>,
        state_machine: &TypeKey,
        escaped: &mut HashSet<i32>,
        allow_self_alias_operand: bool,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } if aliases.contains(id) => {
                if !allow_self_alias_operand {
                    escaped.insert(*id);
                }
                return;
            }
            SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                ..
            } if matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if aliases.contains(id))
                && AsyncStateMachineFolding::is_own_machine_field(
                    match &expression.kind {
                        SemanticExpressionKind::Field { key, .. } => key,
                        _ => unreachable!(),
                    },
                    None,
                    state_machine,
                ) =>
            {
                return;
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if allow_self_alias_operand
                && matches!(name.as_ref(), "ssa.select" | "arm64.csel" | "cselect")
                && arguments.len() == 3 =>
            {
                Self::scan_escapes(&arguments[0], aliases, state_machine, escaped, false);
                Self::scan_escapes(&arguments[1], aliases, state_machine, escaped, true);
                Self::scan_escapes(&arguments[2], aliases, state_machine, escaped, true);
                return;
            }
            _ => {}
        }
        for child in SemanticExpressionWalk::children(expression) {
            Self::scan_escapes(&child, aliases, state_machine, escaped, false);
        }
    }

    fn substitute_statement(
        &mut self,
        statement: &SemanticStatement,
        enclosing_this: Option<&SemanticExpression>,
    ) -> SemanticStatement {
        let captured = AsyncStateMachineFolding::substitute_captures_statement(
            statement,
            &self.captures,
            enclosing_this,
            Some(&self.self_aliases),
        );
        match &captured.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(self.substitute_expr(target, enclosing_this)),
                    value: Arc::new(self.substitute_expr(value, enclosing_this)),
                },
                evidence: captured.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Arc::new(self.substitute_expr(value, enclosing_this)),
                },
                evidence: captured.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Arc::new(self.substitute_expr(value, enclosing_this))),
                },
                evidence: captured.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Arc::new(self.substitute_expr(value, enclosing_this)),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: captured.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: Arc::new(self.substitute_expr(condition, enclosing_this)),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: captured.evidence.clone(),
            },
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(
                        arguments
                            .iter()
                            .map(|argument| self.substitute_expr(argument, enclosing_this))
                            .collect::<Vec<_>>(),
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: captured.evidence.clone(),
            },
            _ => captured,
        }
    }

    fn substitute_expr(
        &mut self,
        expression: &SemanticExpression,
        enclosing_this: Option<&SemanticExpression>,
    ) -> SemanticExpression {
        let captured = AsyncStateMachineFolding::substitute_captures_expression(
            Arc::new(expression.clone()),
            &self.captures,
            enclosing_this,
            Some(&self.self_aliases),
        );
        self.rewrite(&captured)
    }

    fn rewrite(&mut self, expression: &SemanticExpression) -> SemanticExpression {
        // 只认状态机自己声明的字段（接收者是 this 或 self 别名局部、声明类型是状态机名、字段是本机字段）。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
        {
            let receiver_is_this = matches!(
                &receiver.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            );
            let receiver_is_alias = matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. }
                if self.self_aliases.contains(id));
            let declaring_is_machine =
                DisplayClassLambdaFolding::is_state_machine_name(Some(&key.declaring_type.name))
                    || DisplayClassLambdaFolding::is_state_machine_name(Some(
                        &key.declaring_type.full_name(),
                    ));
            if (receiver_is_this || receiver_is_alias)
                && declaring_is_machine
                && AsyncStateMachineFolding::is_own_machine_field(key, None, &self.state_machine)
                && !CompilerGeneratedNames::is_state_machine_field(Some(&key.name))
            {
                let user_name =
                    CompilerGeneratedNames::user_capture_name(Some(&key.name)).or_else(|| {
                        CompilerGeneratedNames::is_wrap_field(Some(&key.name)).then(String::new)
                    });
                if let Some(user_name) = user_name {
                    // `<>7__wrapN` 没有用户名：留空，发射时按类型起名。
                    if !self.locals.contains_key(key.name.as_ref()) {
                        let local = SemanticExpression {
                            kind: SemanticExpressionKind::Local {
                                id: self.next_id,
                                preferred_name: if user_name.is_empty() {
                                    None
                                } else {
                                    Some(Arc::from(user_name.as_str()))
                                },
                                ssa_identity: 0,
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        };
                        self.next_id += 1;
                        self.locals.insert(key.name.to_string(), local);
                    }
                    return self.locals[key.name.as_ref()].clone();
                }
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut rebuilt = expression.clone();
                if let SemanticExpressionKind::Call {
                    receiver: slot,
                    arguments: args,
                    ..
                } = &mut rebuilt.kind
                {
                    *slot = receiver.as_ref().map(|item| Arc::new(self.rewrite(item)));
                    *args = Arc::from(
                        arguments
                            .iter()
                            .map(|argument| self.rewrite(argument))
                            .collect::<Vec<_>>(),
                    );
                }
                rebuilt
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let mut rebuilt = expression.clone();
                if let SemanticExpressionKind::Field { receiver: slot, .. } = &mut rebuilt.kind {
                    *slot = receiver.as_ref().map(|item| Arc::new(self.rewrite(item)));
                }
                rebuilt
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let mut rebuilt = expression.clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut rebuilt.kind
                {
                    *l = Arc::new(self.rewrite(left));
                    *r = Arc::new(self.rewrite(right));
                }
                rebuilt
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let mut rebuilt = expression.clone();
                if let SemanticExpressionKind::Unary { operand: slot, .. } = &mut rebuilt.kind {
                    *slot = Arc::new(self.rewrite(operand));
                }
                rebuilt
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut rebuilt = expression.clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Arc::from(
                        arguments
                            .iter()
                            .map(|argument| self.rewrite(argument))
                            .collect::<Vec<_>>(),
                    );
                }
                rebuilt
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut rebuilt = expression.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: args, ..
                } = &mut rebuilt.kind
                {
                    *args = Arc::from(
                        arguments
                            .iter()
                            .map(|argument| self.rewrite(argument))
                            .collect::<Vec<_>>(),
                    );
                }
                rebuilt
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let mut rebuilt = expression.clone();
                if let SemanticExpressionKind::ArrayElement {
                    array: a,
                    index: i,
                    second: s,
                    ..
                } = &mut rebuilt.kind
                {
                    *a = Arc::new(self.rewrite(array));
                    *i = Arc::new(self.rewrite(index));
                    *s = second.as_ref().map(|item| Arc::new(self.rewrite(item)));
                }
                rebuilt
            }
            SemanticExpressionKind::Await { expression: inner } => {
                let mut rebuilt = expression.clone();
                if let SemanticExpressionKind::Await { expression: slot } = &mut rebuilt.kind {
                    *slot = Arc::new(self.rewrite(inner));
                }
                rebuilt
            }
            _ => expression.clone(),
        }
    }
}
