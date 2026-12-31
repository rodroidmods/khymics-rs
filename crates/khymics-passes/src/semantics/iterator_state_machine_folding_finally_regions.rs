//! Port of `Khymics.Decompiler/Semantics/IteratorStateMachineFolding.FinallyRegions.cs`.
//!
//! `IteratorStateMachineFolding`（partial）的第二个文件：中央类型与
//! Apply / Refine 在 iterator_state_machine_folding.rs，本文件是其又一个
//! `impl` 块，放 finally 区域还原。
//!
//! 迭代器里带 yield 的 `try { … } finally { F }`（`foreach` / `using` / `lock` 都是它）在 MoveNext 里不是 IL 的 try。
//! Roslyn 给每个这样的 try 一个负的 finalize 状态（-3、-4 …，嵌套的各有一个）：进 try 写 `state = 那个状态`，
//! try 里的 yield 恢复之后再写一次；finally 体搬进 `<>m__FinallyN()`（先 `state = 外层的状态`，再是 F），
//! 正常离开 try 的每个出口各调一次。异常路在 MoveNext 最外面那层 `try / fault { Dispose(); }` 上，`Dispose()` 按当时的
//! state 挑要跑的 finally。一句语句在哪层 try 里，就看执行到它时 state 是几。
//!
//! 折回 yield 时状态写全删；这里在折之前把它们还原成 il2cpp 给
//! 普通方法的 try/finally 编出来的形状，后面认 finally / foreach / using / lock 的各趟照常工作：
//! - 正常路：调用点换成 `<>m__FinallyN` 的体（每个出口一份 F，和 clang 把 finally 抄到各出口一样）；
//! - 沿控制流传播 state 得到每句所在的 try（下面叫帧）；yield 不换帧，恢复点接着 yield 时的帧走；
//! - 每个帧一个处理器 `begin_catch; e = 异常; end_catch; F; throw e`，帧里的块把它挂成异常后继；
//!   处理器里的 F 与再抛属于外层帧。
//!
//! 对不上（F 的体取不到、帧的父子关系不唯一、离开帧的写不在 finally 体里）时只做第一步，按原样折。
//!
//! NOTE(port): Trace 输出（IL2CPP_TRACE_ITERATOR）省略；本文件不涉及
//! lambda 的 `structured_body`。`IsCaughtException`/`IsBeginCatch`
//! 按 `StructuredCxxPersonality` 的名字定义内联（`caught.exception` 与
//! `__cxa_begin_catch` 后缀；精确签名见文件尾内联注）。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticLocalRenumbering, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, SyntheticNoreturn, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::async_state_machine_graph::ISwitchStructureProvider;
use super::compiler_generated_names::CompilerGeneratedNames;
use super::iterator_state_machine_folding::IteratorStateMachineFolding;
use super::loop_counter_sinking::try_int64;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IClosureMethodResolver;
use super::straight_line_merge::{statement_successors, with_blocks};

/// 不在任何带 yield 的 try 里（state 是 -1 / 0）。
pub const ROOT_FRAME: i32 = -1;

#[derive(Clone, Debug)]
pub struct FinallyFrames {
    pub parent: HashMap<i32, i32>,
    pub finally_method: HashMap<i32, String>,
    /// 块号 → 每句执行前的帧（per-statement 帧数组）。
    pub statements: HashMap<i32, Vec<i32>>,
}

impl IteratorStateMachineFolding {
    pub(crate) fn restore_finally_regions(
        move_next: &SemanticMethod,
        closures: &dyn IClosureMethodResolver,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> SemanticMethod {
        let machine = move_next.method.declaring_type.clone();
        let mut bodies: HashMap<String, Option<SemanticMethod>> = HashMap::new();
        let mut body_of = |name: &str,
                           cache: &mut HashMap<String, Option<SemanticMethod>>|
         -> Option<SemanticMethod> {
            if !cache.contains_key(name) {
                let resolved =
                    closures.resolve_closure(&Self::finally_usage(&machine, name), &machine);
                let kept = resolved.filter(|body| Self::is_inlinable_finally(body, switches));
                cache.insert(name.to_string(), kept);
            }
            cache.get(name).cloned().flatten()
        };

        let mut copies: HashMap<i32, String> = HashMap::new();
        let inlined =
            Self::inline_finally_calls(move_next, &mut body_of, &mut bodies, switches, &mut copies);
        let has_frame_write = inlined
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| {
                Self::try_frame_state_write(statement).is_some_and(|state| state <= -3)
            });
        if !has_frame_write {
            return inlined;
        }

        // 还有没换进来的 finally 调用（体取不到）：哪里离开帧说不全，不凭剩下的那些拼 try。
        if inlined
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(Self::is_finally_call)
        {
            return inlined;
        }

        let yield_states = Self::map_yield_states(&inlined);
        let state_locals = Self::state_locals(&inlined);
        let resumes = Self::map_state_resumes(&inlined, &state_locals, &yield_states, switches);
        let dispose_map = Self::extract_dispose_finally_map(
            &machine,
            &inlined,
            &yield_states,
            closures,
            switches,
        );
        let Some(frames) = Self::analyze_finally_frames(
            &inlined,
            &yield_states,
            &resumes,
            &copies,
            &mut body_of,
            &mut bodies,
            &dispose_map,
        ) else {
            return inlined;
        };

        Self::guard_finally_frames(&inlined, &frames, &mut body_of, &mut bodies, switches)
    }

    pub(crate) fn finally_usage(machine: &TypeKey, name: &str) -> String {
        let ty = machine.name.replace('+', ".").replace('/', ".");
        let full_name = if machine.namespace.is_empty() {
            ty
        } else {
            format!("{}.{}", machine.namespace, ty)
        };
        if machine.assembly.is_empty() {
            format!("metadata.method::{full_name}::{name}")
        } else {
            format!(
                "metadata.method:{}:{}::{}",
                machine.assembly, full_name, name
            )
        }
    }

    /// finally 体抄进 MoveNext 的块图：放宽上限至 2048 块；体含 IndirectBranch 时 switches 能解析即可在克隆时降层。
    pub(crate) fn is_inlinable_finally(
        body: &SemanticMethod,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> bool {
        if body.blocks.is_empty()
            || body.blocks.len() > 2048
            || !body
                .blocks
                .iter()
                .any(|block| block.id == body.entry_block_id)
        {
            return false;
        }

        for block in &body.blocks {
            for statement in block.statements.iter() {
                if matches!(
                    &statement.kind,
                    SemanticStatementKind::Return { value: Some(_) }
                ) || Self::is_yield(statement)
                {
                    return false;
                }
                if matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
                    && switches
                        .and_then(|provider| provider.get_switch(body, block))
                        .is_none()
                {
                    return false;
                }
            }
        }
        true
    }

    /// 只认字段写的形态、接收者是 MoveNext 的 this。
    pub(crate) fn try_frame_state_write(statement: &SemanticStatement) -> Option<i32> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Field { key, receiver, .. } = &target.kind else {
            return None;
        };
        if !key.name.contains("1__state") {
            return None;
        }
        if !matches!(
            receiver.as_ref().map(|item| &item.kind),
            Some(SemanticExpressionKind::Parameter { index: -1, .. })
        ) {
            return None;
        }
        try_int64(value).map(|state| state as i32)
    }

    pub(crate) fn outer_local_base(method: &SemanticMethod) -> i32 {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. }
                    if *id < SemanticLocalRenumbering::NESTED_BASE =>
                {
                    Some(*id)
                }
                _ => None,
            })
            .max()
            .unwrap_or(-1)
            + 1
    }

    fn inline_finally_calls(
        move_next: &SemanticMethod,
        body_of: &mut dyn FnMut(
            &str,
            &mut HashMap<String, Option<SemanticMethod>>,
        ) -> Option<SemanticMethod>,
        bodies: &mut HashMap<String, Option<SemanticMethod>>,
        switches: Option<&dyn ISwitchStructureProvider>,
        copies: &mut HashMap<i32, String>,
    ) -> SemanticMethod {
        let mut current = move_next.clone();
        // 每抄一份重新找：块被拆开了，下标都变了。封顶只防意外。
        for _round in 0..512 {
            let Some((site_id, index, name)) =
                Self::try_find_finally_call(&current, body_of, bodies)
            else {
                break;
            };
            let site = current
                .blocks
                .iter()
                .find(|block| block.id == site_id)
                .expect("site block")
                .clone();
            let body = body_of(&name, bodies).expect("body checked by try_find");
            let mut next_block = current
                .blocks
                .iter()
                .map(|block| block.id)
                .max()
                .unwrap_or(0)
                + 1;
            let mut next_local = Self::outer_local_base(&current);
            let continuation = next_block;
            next_block += 1;
            let (copied, entry) = Self::copy_finally_body(
                &body,
                continuation,
                &[],
                switches,
                &mut next_block,
                &mut next_local,
            );
            for block in &copied {
                copies.insert(block.id, name.clone());
            }

            let evidence = site.statements[index].evidence.clone();
            let head = SemanticBlock {
                id: site.id,
                statements: Arc::from({
                    let mut kept: Vec<SemanticStatement> = site.statements[..index].to_vec();
                    kept.push(SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: entry,
                        },
                        evidence: evidence.clone(),
                    });
                    kept
                }),
                exception_successors: site.exception_successors.clone(),
            };
            let tail = SemanticBlock {
                id: continuation,
                statements: Arc::from(site.statements[index + 1..].to_vec()),
                exception_successors: site.exception_successors.clone(),
            };
            // 调用点本身若在一份抄进来的体里，只为记账一致。
            if let Some(owner) = copies.get(&site.id).cloned() {
                copies.insert(continuation, owner);
            }

            let mut new_blocks: Vec<SemanticBlock> = current
                .blocks
                .iter()
                .map(|block| {
                    if block.id == site.id {
                        head.clone()
                    } else {
                        block.clone()
                    }
                })
                .collect();
            new_blocks.push(tail);
            new_blocks.extend(copied);
            current = with_blocks(&current, new_blocks);
        }
        current
    }

    fn try_find_finally_call(
        method: &SemanticMethod,
        body_of: &mut dyn FnMut(
            &str,
            &mut HashMap<String, Option<SemanticMethod>>,
        ) -> Option<SemanticMethod>,
        bodies: &mut HashMap<String, Option<SemanticMethod>>,
    ) -> Option<(i32, usize, String)> {
        // 接收者不用另证：`<>m__FinallyN` 是这台状态机自己的私有方法。按被调方法的声明类型认。
        let machine = &method.method.declaring_type;
        for block in &method.blocks {
            for (position, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Expression { value } = &statement.kind {
                    if let SemanticExpressionKind::Call {
                        method: Some(callee),
                        arguments,
                        ..
                    } = &value.kind
                    {
                        if arguments.is_empty()
                            && CompilerGeneratedNames::is_iterator_finally_method(Some(
                                &callee.name,
                            ))
                            && TypeKey::same_definition(&callee.declaring_type, machine)
                            && body_of(&callee.name, bodies).is_some()
                        {
                            return Some((block.id, position, callee.name.to_string()));
                        }
                    }
                }
            }
        }
        None
    }

    /// finally 方法体的一份拷贝：块和局部都换新号，`return` 改成跳到 exit。没有的块挂 guard。
    fn copy_finally_body(
        body: &SemanticMethod,
        exit: i32,
        guard: &[i32],
        switches: Option<&dyn ISwitchStructureProvider>,
        next_block: &mut i32,
        next_local: &mut i32,
        // 返回 (copied blocks, entry block id)
    ) -> (Vec<SemanticBlock>, i32) {
        let mut block_map: HashMap<i32, i32> = HashMap::new();
        for block in &body.blocks {
            block_map.insert(block.id, *next_block);
            *next_block += 1;
        }

        let local_base = *next_local;
        *next_local += Self::outer_local_base(body);
        let renumber = |expression: SemanticExpression| -> SemanticExpression {
            match &expression.kind {
                SemanticExpressionKind::Local {
                    id,
                    preferred_name,
                    ssa_identity,
                } => {
                    if *id < SemanticLocalRenumbering::NESTED_BASE {
                        SemanticExpression {
                            kind: SemanticExpressionKind::Local {
                                id: id + local_base,
                                preferred_name: preferred_name.clone(),
                                ssa_identity: *ssa_identity,
                            },
                            ty: expression.ty.clone(),
                            evidence: expression.evidence.clone(),
                        }
                    } else {
                        expression
                    }
                }
                _ => expression,
            }
        };
        let renumber_statement = |statement: &SemanticStatement| -> SemanticStatement {
            SemanticExpressionMap::map_statement(statement, &|node| {
                Arc::new(renumber((*node).clone()))
            })
        };

        let mut copied: Vec<SemanticBlock> = Vec::with_capacity(body.blocks.len());
        for block in &body.blocks {
            let own: Vec<i32> = block
                .exception_successors
                .iter()
                .filter_map(|handler| block_map.get(handler).copied())
                .collect();
            let block_guard: Arc<[i32]> = if own.is_empty() {
                Arc::from(guard.to_vec())
            } else {
                Arc::from(own)
            };

            // 把 jump-table IndirectBranch 展开为自包含的 ConditionalBranch 链。
            if matches!(
                block.statements.last().map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            ) {
                if let Some(switch_info) =
                    switches.and_then(|provider| provider.get_switch(body, block))
                {
                    let indirect_evidence = block
                        .statements
                        .last()
                        .map(|statement| statement.evidence.clone())
                        .unwrap_or_default();
                    let mut prefix: Vec<SemanticStatement> = block.statements
                        [..block.statements.len() - 1]
                        .iter()
                        .map(|statement| renumber_statement(statement))
                        .collect();
                    let selector = renumber((*switch_info.selector).clone());
                    let default_target = block_map
                        .get(&switch_info.default_block)
                        .copied()
                        .unwrap_or(exit);
                    let bool_ty = TypeConstraint::Integer {
                        width: 1,
                        signedness: Signedness::Unsigned,
                        evidence: indirect_evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    };
                    if switch_info.cases.is_empty() {
                        prefix.push(SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: default_target,
                            },
                            evidence: indirect_evidence,
                        });
                        copied.push(SemanticBlock {
                            id: block_map[&block.id],
                            statements: Arc::from(prefix),
                            exception_successors: block_guard,
                        });
                    } else {
                        let mut current_id = block_map[&block.id];
                        for (c, case) in switch_info.cases.iter().enumerate() {
                            let case_target =
                                block_map.get(&case.target_block).copied().unwrap_or(exit);
                            let next_test = if c + 1 < switch_info.cases.len() {
                                let allocated = *next_block;
                                *next_block += 1;
                                allocated
                            } else {
                                default_target
                            };
                            let match_expr = renumber((*case.matched).clone());
                            let cmp = SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from("=="),
                                    left: Arc::new(selector.clone()),
                                    right: Arc::new(match_expr),
                                },
                                ty: bool_ty.clone(),
                                evidence: case.evidence.clone(),
                            };
                            let branch_stmt = SemanticStatement {
                                kind: SemanticStatementKind::ConditionalBranch {
                                    condition: Arc::new(cmp),
                                    true_block: case_target,
                                    false_block: next_test,
                                },
                                evidence: case.evidence.clone(),
                            };
                            if c == 0 {
                                prefix.push(branch_stmt);
                                copied.push(SemanticBlock {
                                    id: current_id,
                                    statements: Arc::from(prefix.clone()),
                                    exception_successors: block_guard.clone(),
                                });
                            } else {
                                copied.push(SemanticBlock {
                                    id: current_id,
                                    statements: Arc::from(vec![branch_stmt]),
                                    exception_successors: block_guard.clone(),
                                });
                            }
                            current_id = next_test;
                        }
                    }
                    continue;
                }
            }

            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| match &statement.kind {
                    SemanticStatementKind::Return { .. } => SemanticStatement {
                        kind: SemanticStatementKind::Branch { target_block: exit },
                        evidence: statement.evidence.clone(),
                    },
                    SemanticStatementKind::Branch { target_block } => SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: block_map.get(target_block).copied().unwrap_or(exit),
                        },
                        evidence: statement.evidence.clone(),
                    },
                    SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } => SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: renumber_statement_condition(condition, &renumber),
                            true_block: block_map.get(true_block).copied().unwrap_or(exit),
                            false_block: block_map.get(false_block).copied().unwrap_or(exit),
                        },
                        evidence: statement.evidence.clone(),
                    },
                    _ => renumber_statement(statement),
                })
                .collect();
            copied.push(SemanticBlock {
                id: block_map[&block.id],
                statements: Arc::from(statements),
                exception_successors: block_guard,
            });
        }

        (copied, block_map[&body.entry_block_id])
    }

    /// 解析状态机的 `IDisposable.Dispose()`，提取状态 → finally 调用链映射。
    fn extract_dispose_finally_map(
        machine: &TypeKey,
        move_next: &SemanticMethod,
        yield_states: &HashMap<i32, i32>,
        closures: &dyn IClosureMethodResolver,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> HashMap<i32, Vec<String>> {
        let mut map: HashMap<i32, Vec<String>> = HashMap::new();
        let dispose_method = closures
            .resolve_closure(
                &Self::finally_usage(machine, "System.IDisposable.Dispose"),
                machine,
            )
            .or_else(|| {
                closures.resolve_closure(&Self::finally_usage(machine, "Dispose"), machine)
            });
        let Some(dispose_method) = dispose_method else {
            return map;
        };
        if dispose_method.blocks.is_empty() {
            return map;
        }

        let mut candidate_states: HashSet<i32> = yield_states
            .values()
            .copied()
            .filter(|state| *state >= 1)
            .collect();
        for statement in move_next
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let Some(st) = Self::try_frame_state_write(statement) {
                if st <= -3 {
                    candidate_states.insert(st);
                }
            }
        }
        if candidate_states.is_empty() {
            return map;
        }

        let dispose_blocks: HashMap<i32, SemanticBlock> = dispose_method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        for state in candidate_states {
            if let Some(chain) = Self::trace_dispose_finallies_for_state(
                &dispose_method,
                &dispose_blocks,
                switches,
                state,
            ) {
                if !chain.is_empty() {
                    map.insert(state, chain);
                }
            }
        }
        map
    }

    fn trace_dispose_finallies_for_state(
        dispose_method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        switches: Option<&dyn ISwitchStructureProvider>,
        state: i32,
    ) -> Option<Vec<String>> {
        let mut state_locals: HashSet<i32> = HashSet::new();
        let mut current = dispose_method.entry_block_id;
        let mut visited: HashSet<i32> = HashSet::new();
        let mut finallies: Vec<String> = Vec::new();
        let mut current_state = state;
        while visited.insert(current) {
            let block = blocks.get(&current)?;
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        if Self::reads_dispose_state(value, &state_locals) {
                            state_locals.insert(*id);
                        } else {
                            state_locals.remove(id);
                        }
                    }
                } else if let Some(written) = Self::try_frame_state_write(stmt) {
                    current_state = written;
                }

                for expr in SemanticExpressionWalk::all_statement(stmt) {
                    if let SemanticExpressionKind::Call {
                        method: Some(callee),
                        ..
                    } = &expr.kind
                    {
                        if CompilerGeneratedNames::is_iterator_finally_method(Some(&callee.name))
                            && !finallies
                                .iter()
                                .any(|existing| existing == callee.name.as_ref())
                        {
                            finallies.push(callee.name.to_string());
                        }
                    }
                }
            }

            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    current = *target_block;
                }
                Some(SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                }) => {
                    match Self::evaluate_dispose_state_condition(
                        condition,
                        &state_locals,
                        current_state,
                    ) {
                        Some(taken) => current = if taken { *true_block } else { *false_block },
                        None => return None,
                    }
                }
                Some(SemanticStatementKind::IndirectBranch { .. }) => {
                    let table =
                        switches.and_then(|provider| provider.get_switch(dispose_method, block));
                    match table {
                        Some(table)
                            if Self::reads_dispose_state(&table.selector, &state_locals) =>
                        {
                            current = table
                                .cases
                                .iter()
                                .find(|case| {
                                    try_int64(&case.matched)
                                        .is_some_and(|value| value as i32 == current_state)
                                })
                                .map(|case| case.target_block)
                                .unwrap_or(table.default_block);
                        }
                        _ => return None,
                    }
                }
                Some(
                    SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. },
                ) => {
                    return Some(finallies);
                }
                _ => return Some(finallies),
            }
        }
        Some(finallies)
    }

    fn reads_dispose_state(expression: &SemanticExpression, state_locals: &HashSet<i32>) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Field { key, .. } => key.name.contains("1__state"),
                SemanticExpressionKind::Local { id, .. } => state_locals.contains(id),
                _ => false,
            })
    }

    fn evaluate_dispose_state_condition(
        condition: &SemanticExpression,
        state_locals: &HashSet<i32>,
        state: i32,
    ) -> Option<bool> {
        if let SemanticExpressionKind::Unary { operator, operand } = &condition.kind {
            if operator.as_ref() == "!" {
                return Self::evaluate_dispose_state_condition(operand, state_locals, state)
                    .map(|value| !value);
            }
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        {
            if operator.as_ref() == "&&" {
                let lv = Self::evaluate_dispose_state_condition(left, state_locals, state)?;
                let rv = Self::evaluate_dispose_state_condition(right, state_locals, state)?;
                return Some(lv && rv);
            }
            if operator.as_ref() == "||" {
                let lv = Self::evaluate_dispose_state_condition(left, state_locals, state)?;
                let rv = Self::evaluate_dispose_state_condition(right, state_locals, state)?;
                return Some(lv || rv);
            }
            if matches!(
                operator.as_ref(),
                "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u"
            ) {
                let lv = Self::try_eval_dispose_state_expr(left, state_locals, state)?;
                let rv = Self::try_eval_dispose_state_expr(right, state_locals, state)?;
                return Some(match operator.as_ref() {
                    "==" => lv == rv,
                    "!=" => lv != rv,
                    "<" => lv < rv,
                    "<=" => lv <= rv,
                    ">" => lv > rv,
                    ">=" => lv >= rv,
                    "<u" => (lv as u32) < (rv as u32),
                    "<=u" => (lv as u32) <= (rv as u32),
                    ">u" => (lv as u32) > (rv as u32),
                    _ => (lv as u32) >= (rv as u32),
                });
            }
        }
        Self::try_eval_dispose_state_expr(condition, state_locals, state).map(|single| single != 0)
    }

    fn try_eval_dispose_state_expr(
        expression: &SemanticExpression,
        state_locals: &HashSet<i32>,
        state: i32,
    ) -> Option<i64> {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. } => try_int64(expression),
            SemanticExpressionKind::Field { key, .. } if key.name.contains("1__state") => {
                Some(state as i64)
            }
            SemanticExpressionKind::Local { id, .. } if state_locals.contains(id) => {
                Some(state as i64)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "copy" | "cast" | "sign_extend" | "zero_extend" | "truncate"
            ) =>
            {
                Self::try_eval_dispose_state_expr(operand, state_locals, state)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } => {
                let lv = Self::try_eval_dispose_state_expr(left, state_locals, state)?;
                let rv = Self::try_eval_dispose_state_expr(right, state_locals, state)?;
                match operator.as_ref() {
                    "+" | "add" => Some(((lv + rv) as i32) as i64),
                    "-" | "sub" => Some(((lv - rv) as i32) as i64),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// 每句执行前 state 可能是哪几个帧。失败时返回 None（reason 在 C# 里只用于 trace）。
    fn analyze_finally_frames(
        method: &SemanticMethod,
        yield_states: &HashMap<i32, i32>,
        resumes: &HashMap<i32, i32>,
        copies: &HashMap<i32, String>,
        body_of: &mut dyn FnMut(
            &str,
            &mut HashMap<String, Option<SemanticMethod>>,
        ) -> Option<SemanticMethod>,
        bodies: &mut HashMap<String, Option<SemanticMethod>>,
        dispose_map: &HashMap<i32, Vec<String>>,
    ) -> Option<FinallyFrames> {
        let start = *resumes.get(&0)?;
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let method_this_copies = Self::method_this_copies(method);
        let indirect = SemanticReachability::indirect_targets(method);

        let mut entering: HashMap<i32, HashSet<i32>> = HashMap::new();
        let mut pending: VecDeque<i32> = VecDeque::new();
        fn flow(
            target: i32,
            frames: &HashSet<i32>,
            blocks: &HashMap<i32, SemanticBlock>,
            entering: &mut HashMap<i32, HashSet<i32>>,
            pending: &mut VecDeque<i32>,
        ) {
            if !blocks.contains_key(&target) {
                return;
            }
            let known = entering.contains_key(&target);
            let set = entering.entry(target).or_default();
            let before = set.len();
            set.extend(frames.iter().copied());
            if !known || set.len() != before {
                pending.push_back(target);
            }
        }

        // 一句的帧流：visit(下标, 语句, 这句之前的帧集合, 这句写的状态)。
        fn walk<F: FnMut(usize, &SemanticStatement, &HashSet<i32>, Option<i32>)>(
            block: &SemanticBlock,
            frames: &HashSet<i32>,
            method_this_copies: &HashMap<i32, SemanticExpression>,
            visit: &mut F,
        ) -> HashSet<i32> {
            let mut current = frames.clone();
            let mut this_copies: HashMap<i32, SemanticExpression> = method_this_copies.clone();
            for (index, original) in block.statements.iter().enumerate() {
                let statement = if this_copies.is_empty() {
                    original.clone()
                } else {
                    IteratorStateMachineFolding::through_this_copies(original, &this_copies)
                };
                IteratorStateMachineFolding::track_this_copy(original, &mut this_copies);
                let written = IteratorStateMachineFolding::try_frame_state_write(&statement);
                visit(index, &statement, &current, written);
                if let Some(value) = written {
                    if value < 1 {
                        current = HashSet::from([if value <= -3 { value } else { ROOT_FRAME }]);
                    }
                }
            }
            current
        }

        // 先从 Dispose() 的权威映射给每个已知帧与 yield 恢复点补充帧信息。
        let mut frame_by_chain: HashMap<String, i32> = HashMap::new();
        for (st, chain) in dispose_map {
            if *st <= -3 && !chain.is_empty() {
                frame_by_chain.entry(chain.join("->")).or_insert(*st);
            }
        }

        flow(
            start,
            &HashSet::from([ROOT_FRAME]),
            &blocks,
            &mut entering,
            &mut pending,
        );
        for (yield_state, resume_block) in resumes {
            if *yield_state >= 1 {
                if let Some(yield_chain) = dispose_map.get(yield_state) {
                    if !yield_chain.is_empty() {
                        if let Some(authoritative) = frame_by_chain.get(&yield_chain.join("->")) {
                            flow(
                                *resume_block,
                                &HashSet::from([*authoritative]),
                                &blocks,
                                &mut entering,
                                &mut pending,
                            );
                        }
                    }
                }
            }
        }

        while let Some(id) = pending.pop_front() {
            khymics_core::model::activity::check_cancelled();
            let block = blocks[&id].clone();
            let mut yields = false;
            let leaving = walk(
                &block,
                &entering[&id].clone(),
                &method_this_copies,
                &mut |_, statement, current, _| {
                    if let Some((yielded, _)) =
                        IteratorStateMachineFolding::is_compiler_bookkeeping(statement)
                    {
                        if yielded.is_some() {
                            if let (Some(yield_state), Some(resume)) = (
                                yield_states.get(&id).copied(),
                                yield_states
                                    .get(&id)
                                    .and_then(|state| resumes.get(state).copied()),
                            ) {
                                let _ = yield_state;
                                flow(resume, current, &blocks, &mut entering, &mut pending);
                                yields = true;
                            }
                        }
                    }
                },
            );
            // yield 块后面是协议尾巴：帧不往那边流。
            if yields {
                continue;
            }

            let mut successors = statement_successors(&block);
            if !indirect.is_empty()
                && block
                    .statements
                    .iter()
                    .any(|stmt| matches!(stmt.kind, SemanticStatementKind::IndirectBranch { .. }))
            {
                successors.extend(indirect.iter().copied());
            }
            for successor in successors {
                flow(successor, &leaving, &blocks, &mut entering, &mut pending);
            }

            // 留下来的异常边是用户的 try/catch：从块头与块尾两个帧出发。
            for handler in block.exception_successors.iter() {
                let mut union = entering[&id].clone();
                union.extend(leaving.iter().copied());
                flow(*handler, &union, &blocks, &mut entering, &mut pending);
            }
        }

        let mut sets: HashMap<i32, Vec<HashSet<i32>>> = HashMap::new();
        let mut candidates: HashMap<i32, HashSet<i32>> = HashMap::new();
        let candidate = |frame: i32, parent: i32, candidates: &mut HashMap<i32, HashSet<i32>>| {
            candidates.entry(frame).or_default().insert(parent);
        };
        let mut finally_of: HashMap<i32, String> = HashMap::new();
        let mut broken: Option<String> = None;

        for (id, frames) in &entering {
            let block = &blocks[id];
            let mut per_statement: Vec<HashSet<i32>> = vec![HashSet::new(); block.statements.len()];
            walk(
                block,
                frames,
                &method_this_copies,
                &mut |index, _statement, current, written| {
                    per_statement[index] = current.clone();
                    let Some(value) = written else {
                        return;
                    };
                    if value >= 1 {
                        return;
                    }
                    let target = if value <= -3 { value } else { ROOT_FRAME };
                    if let Some(name) = copies.get(id) {
                        // finally 体里的写：离开当前帧，回到外层。
                        let left = if current.len() == 1 {
                            *current.iter().next().expect("one frame")
                        } else {
                            ROOT_FRAME
                        };
                        if left == ROOT_FRAME {
                            broken
                                .get_or_insert_with(|| format!("B{id} 的 {name} 体不在唯一的帧里"));
                        } else if let Some(other) = finally_of.get(&left) {
                            if other != name {
                                broken.get_or_insert_with(|| {
                                    format!("帧 {left} 有两个 finally：{other}、{name}")
                                });
                            }
                        } else {
                            finally_of.insert(left, name.clone());
                            candidate(left, target, &mut candidates);
                        }
                    } else if current.len() == 1 {
                        let inlined_left = *current.iter().next().expect("one frame");
                        if inlined_left <= -3
                        && target != inlined_left
                        && Self::try_match_inlined_finally_leave(inlined_left, target, body_of, bodies)
                            .is_some_and(|name| {
                                match finally_of.get(&inlined_left) {
                                    Some(existing) if *existing != name => {
                                        broken.get_or_insert_with(|| {
                                            format!("帧 {inlined_left} 有两个 finally：{existing}、{name}")
                                        });
                                        false
                                    }
                                    _ => {
                                        finally_of.insert(inlined_left, name);
                                        candidate(inlined_left, target, &mut candidates);
                                        true
                                    }
                                }
                            })
                    {
                        // 已由内联 finally 核实分支处理。
                    } else if target != ROOT_FRAME {
                        // 进入帧（或帧里的 yield 恢复后重写一次）。
                        for from in current.iter().copied() {
                            if from != target {
                                candidate(target, from, &mut candidates);
                            }
                        }
                    } else if current.iter().any(|frame| *frame != ROOT_FRAME) {
                        broken.get_or_insert_with(|| {
                            format!("B{id} 在帧 {:?} 里不经 finally 把 state 写成 {value}", current)
                        });
                    }
                    } else if target != ROOT_FRAME {
                        for from in current.iter().copied() {
                            if from != target {
                                candidate(target, from, &mut candidates);
                            }
                        }
                    } else if current.iter().any(|frame| *frame != ROOT_FRAME) {
                        broken.get_or_insert_with(|| {
                            format!(
                                "B{id} 在帧 {:?} 里不经 finally 把 state 写成 {value}",
                                current
                            )
                        });
                    }
                },
            );
            sets.insert(*id, per_statement);
        }

        let mut seen: HashSet<i32> = sets
            .values()
            .flat_map(|per| per.iter())
            .flat_map(|set| set.iter().copied())
            .filter(|frame| *frame != ROOT_FRAME)
            .collect();
        seen.extend(candidates.keys().copied());
        if broken.is_none() && seen.is_empty() {
            broken = Some("没有走得到的帧".to_string());
        }

        let mut parent: HashMap<i32, i32> = HashMap::new();
        for frame in &seen {
            if broken.is_some() {
                break;
            }
            if let Some(parents) = candidates.get(frame) {
                if parents.len() == 1 {
                    parent.insert(*frame, *parents.iter().next().expect("one parent"));
                    continue;
                }
            }
            // 回退至 Dispose() 提取的权威嵌套栈。
            if let Some(chain) = dispose_map.get(frame) {
                if !chain.is_empty() {
                    if chain.len() == 1 {
                        parent.insert(*frame, ROOT_FRAME);
                        continue;
                    }
                    let parent_key = chain[1..].join("->");
                    if let Some(dispose_parent) = frame_by_chain.get(&parent_key) {
                        parent.insert(*frame, *dispose_parent);
                        continue;
                    }
                }
            }
            broken = Some(format!("帧 {frame} 的外层不唯一"));
            break;
        }

        // 外层链必须收在根上（不成环、不指向没见过的帧）。
        fn chain_of(frame: i32, parent: &HashMap<i32, i32>) -> Option<Vec<i32>> {
            let mut chain: Vec<i32> = Vec::new();
            let mut current = frame;
            while current != ROOT_FRAME {
                if chain.contains(&current) || !parent.contains_key(&current) {
                    return None;
                }
                chain.push(current);
                current = parent[&current];
            }
            chain.push(ROOT_FRAME);
            Some(chain)
        }
        for frame in parent.keys().copied().collect::<Vec<i32>>() {
            if broken.is_none() && chain_of(frame, &parent).is_none() {
                broken = Some(format!("帧 {frame} 的外层链不收在根上"));
            }
        }

        // 没有正常出口或被内联的 try：优先 Dispose() 权威名称，再按编号核实。
        for frame in parent.keys().copied().collect::<Vec<i32>>() {
            if broken.is_some() || finally_of.contains_key(&frame) {
                continue;
            }
            let mut resolved: Option<String> = None;
            if let Some(dispose_chain) = dispose_map.get(&frame) {
                if !dispose_chain.is_empty() {
                    if let Some(from_dispose) = body_of(&dispose_chain[0], bodies) {
                        if Self::finally_leave_target(&from_dispose) == Some(parent[&frame]) {
                            resolved = Some(dispose_chain[0].clone());
                        }
                    }
                }
            }
            if resolved.is_none() {
                let name = format!("<>m__Finally{}", -frame - 2);
                if let Some(source) = body_of(&name, bodies) {
                    if Self::finally_leave_target(&source) == Some(parent[&frame]) {
                        resolved = Some(name);
                    }
                }
            }
            match resolved {
                Some(name) => {
                    finally_of.insert(frame, name);
                }
                None => {
                    broken = Some(format!("帧 {frame} 没有 finally 调用点"));
                }
            }
        }

        if broken.is_some() {
            return None;
        }

        fn frame_of(frames: &HashSet<i32>, parent: &HashMap<i32, i32>) -> i32 {
            if frames.len() <= 1 {
                return frames.iter().next().copied().unwrap_or(ROOT_FRAME);
            }
            // 都在一条外层链上：算最里面那个帧的。
            for candidate in frames {
                if let Some(_candidate_chain) = chain_of(*candidate, parent) {
                    if frames.iter().all(|frame| {
                        chain_of(*frame, parent).is_some_and(|chain| chain.contains(candidate))
                    }) {
                        return *candidate;
                    }
                }
            }
            // 不在一条链上：最近的公共外层。
            let mut common =
                chain_of(*frames.iter().next().expect("non-empty"), parent).expect("chain");
            for frame in frames.iter().skip(1) {
                let chain = chain_of(*frame, parent).expect("chain");
                common.retain(|item| chain.contains(item));
            }
            *common.first().expect("root is common")
        }

        let statements: HashMap<i32, Vec<i32>> = sets
            .iter()
            .map(|(id, per)| {
                (
                    *id,
                    per.iter().map(|frames| frame_of(frames, &parent)).collect(),
                )
            })
            .collect();

        Some(FinallyFrames {
            parent,
            finally_method: finally_of,
            statements,
        })
    }

    fn try_match_inlined_finally_leave(
        frame: i32,
        target: i32,
        body_of: &mut dyn FnMut(
            &str,
            &mut HashMap<String, Option<SemanticMethod>>,
        ) -> Option<SemanticMethod>,
        bodies: &mut HashMap<String, Option<SemanticMethod>>,
    ) -> Option<String> {
        let name = format!("<>m__Finally{}", -frame - 2);
        let source = body_of(&name, bodies)?;
        (Self::finally_leave_target(&source) == Some(target)).then_some(name)
    }

    /// finally 方法体开头那句 `state = 外层` 写回的帧；找不到是 null。
    fn finally_leave_target(body: &SemanticMethod) -> Option<i32> {
        let blocks: HashMap<i32, SemanticBlock> = body
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let method_this_copies = Self::method_this_copies(body);
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = body.entry_block_id;
        // 状态写在入口那条直线上（前面最多是几句寄存器拷贝）。
        while visited.insert(current) {
            let block = blocks.get(&current)?;
            let mut this_copies: HashMap<i32, SemanticExpression> = method_this_copies.clone();
            for original in block.statements.iter() {
                let statement = if this_copies.is_empty() {
                    original.clone()
                } else {
                    Self::through_this_copies(original, &this_copies)
                };
                Self::track_this_copy(original, &mut this_copies);
                if let Some(state) = Self::try_frame_state_write(&statement) {
                    return Some(if state <= -3 {
                        state
                    } else if state < 1 {
                        ROOT_FRAME
                    } else {
                        return None;
                    });
                }
            }
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => current = *target_block,
                _ => return None,
            }
        }
        None
    }

    /// 按帧挂异常后继。一个块里跨着两个帧时在换帧的那句写后面拆开。
    fn guard_finally_frames(
        method: &SemanticMethod,
        frames: &FinallyFrames,
        body_of: &mut dyn FnMut(
            &str,
            &mut HashMap<String, Option<SemanticMethod>>,
        ) -> Option<SemanticMethod>,
        bodies: &mut HashMap<String, Option<SemanticMethod>>,
        switches: Option<&dyn ISwitchStructureProvider>,
    ) -> SemanticMethod {
        let mut next_block = method
            .blocks
            .iter()
            .map(|block| block.id)
            .max()
            .unwrap_or(0)
            + 1;
        let mut next_local = Self::outer_local_base(method);
        let mut handlers: HashMap<i32, i32> = HashMap::new();
        let mut frames_sorted: Vec<i32> = frames.parent.keys().copied().collect();
        frames_sorted.sort_unstable_by(|a, b| b.cmp(a));
        for frame in &frames_sorted {
            handlers.insert(*frame, next_block);
            next_block += 1;
        }

        let guard_of = |frame: i32, handlers: &HashMap<i32, i32>| -> Vec<i32> {
            if frame == ROOT_FRAME {
                Vec::new()
            } else {
                vec![handlers[&frame]]
            }
        };
        let guarded =
            |block: &SemanticBlock, frame: i32, handlers: &HashMap<i32, i32>| -> Arc<[i32]> {
                if block.exception_successors.is_empty() {
                    Arc::from(guard_of(frame, handlers))
                } else {
                    block.exception_successors.clone()
                }
            };

        let mut result: Vec<SemanticBlock> = Vec::new();
        for block in &method.blocks {
            let Some(per_statement) = frames.statements.get(&block.id) else {
                result.push(block.clone());
                continue;
            };
            if per_statement.is_empty() {
                result.push(block.clone());
                continue;
            }
            let mut id = block.id;
            let mut from = 0usize;
            for index in 1..=per_statement.len() {
                if index < per_statement.len() && per_statement[index] == per_statement[from] {
                    continue;
                }
                let slice: Vec<SemanticStatement> = block.statements[from..index].to_vec();
                if index < per_statement.len() {
                    let next = next_block;
                    next_block += 1;
                    let mut with_branch = slice;
                    with_branch.push(SemanticStatement {
                        kind: SemanticStatementKind::Branch { target_block: next },
                        evidence: block.statements[index - 1].evidence.clone(),
                    });
                    result.push(SemanticBlock {
                        id,
                        statements: Arc::from(with_branch),
                        exception_successors: guarded(block, per_statement[from], &handlers),
                    });
                    id = next;
                } else {
                    result.push(SemanticBlock {
                        id,
                        statements: Arc::from(slice),
                        exception_successors: guarded(block, per_statement[from], &handlers),
                    });
                }
                from = index;
            }
        }

        for frame in &frames_sorted {
            let entry = handlers[frame];
            let source = body_of(&frames.finally_method[frame], bodies)
                .expect("finally body resolved earlier");
            let outer = guard_of(frames.parent[frame], &handlers);
            let evidence: EvidenceSet = source
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
                .map(|statement| statement.evidence.clone())
                .next()
                .unwrap_or_default();
            // 和 clang 给普通方法的 finally 编出来的落地点一个样：接住、取出托管异常、end_catch，跑 F，再抛。
            let wrapper = make_local_expr(
                next_local,
                None,
                TypeConstraint::Unknown {
                    evidence: evidence.clone(),
                },
                &evidence,
            );
            next_local += 1;
            let caught = make_local_expr(
                next_local,
                None,
                TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Unknown,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                &evidence,
            );
            next_local += 1;
            let rethrow = next_block;
            next_block += 1;
            let extract = next_block;
            next_block += 1;
            let release = next_block;
            next_block += 1;
            let (copied, first) = Self::copy_finally_body(
                &source,
                rethrow,
                &outer,
                switches,
                &mut next_block,
                &mut next_local,
            );

            result.push(SemanticBlock {
                id: entry,
                statements: Arc::from(vec![
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(wrapper.clone()),
                            value: Arc::new(intrinsic_expr(
                                "call.__cxa_begin_catch",
                                Vec::new(),
                                wrapper.ty.clone(),
                                &evidence,
                            )),
                        },
                        evidence: evidence.clone(),
                    },
                    branch_stmt(extract, &evidence),
                ]),
                exception_successors: Arc::from(Vec::new()),
            });
            result.push(SemanticBlock {
                id: extract,
                statements: Arc::from(vec![
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(caught.clone()),
                            value: Arc::new(intrinsic_expr(
                                "load.unknown",
                                vec![wrapper.clone()],
                                caught.ty.clone(),
                                &evidence,
                            )),
                        },
                        evidence: evidence.clone(),
                    },
                    branch_stmt(release, &evidence),
                ]),
                exception_successors: Arc::from(Vec::new()),
            });
            result.push(SemanticBlock {
                id: release,
                statements: Arc::from(vec![
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: Arc::new(intrinsic_expr(
                                "call.__cxa_end_catch",
                                vec![wrapper],
                                TypeConstraint::Unknown {
                                    evidence: evidence.clone(),
                                },
                                &evidence,
                            )),
                        },
                        evidence: evidence.clone(),
                    },
                    branch_stmt(first, &evidence),
                ]),
                exception_successors: Arc::from(Vec::new()),
            });
            result.extend(copied);
            result.push(SemanticBlock {
                id: rethrow,
                statements: Arc::from(vec![SemanticStatement {
                    kind: SemanticStatementKind::Throw {
                        value: Arc::new(caught),
                        runtime_raised: false,
                        is_rethrow: false,
                    },
                    evidence: evidence.clone(),
                }]),
                exception_successors: Arc::from(outer),
            });
        }

        with_blocks(method, result)
    }

    /// 还没折过的 MoveNext 上的异常边：编译器的 try/fault 摘掉；源码里的普通 try/catch 留着。
    pub(crate) fn drop_fault_edges(move_next: &SemanticMethod) -> SemanticMethod {
        let mut handlers: Vec<i32> = Vec::new();
        for block in &move_next.blocks {
            for target in block.exception_successors.iter() {
                if !handlers.contains(target) {
                    handlers.push(*target);
                }
            }
        }
        if handlers.is_empty() {
            return move_next.clone();
        }

        let blocks: HashMap<i32, SemanticBlock> = move_next
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let normal: HashSet<i32> = SemanticReachability::statement_reachable(move_next)
            .into_iter()
            .collect();
        let mut cookies: HashSet<i32> = HashSet::new();
        let user: HashSet<i32> = handlers
            .iter()
            .copied()
            .filter(|handler| Self::is_user_handler(*handler, &blocks, &normal, &mut cookies))
            .collect();

        let dropped_blocks: Vec<SemanticBlock> = move_next
            .blocks
            .iter()
            .map(|block| {
                if block.exception_successors.is_empty()
                    || block
                        .exception_successors
                        .iter()
                        .all(|target| user.contains(target))
                {
                    block.clone()
                } else {
                    SemanticBlock {
                        id: block.id,
                        statements: block.statements.clone(),
                        exception_successors: Arc::from(
                            block
                                .exception_successors
                                .iter()
                                .copied()
                                .filter(|target| user.contains(target))
                                .collect::<Vec<i32>>(),
                        ),
                    }
                }
            })
            .collect();
        let dropped = with_blocks(move_next, dropped_blocks);
        Self::clear_fault_cookies(&dropped, &cookies)
    }

    /// 摘掉的处理器把接住的异常存进一颗局部：处理器没了，读它的地方换成 null。
    fn clear_fault_cookies(method: &SemanticMethod, cookies: &HashSet<i32>) -> SemanticMethod {
        if cookies.is_empty() {
            return method.clone();
        }

        // 摘掉异常边之后还走得到的块（留下的用户处理器也算）。
        let all: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut reachable: HashSet<i32> = SemanticReachability::statement_reachable(method)
            .into_iter()
            .collect();
        let mut pending: Vec<i32> = reachable.iter().copied().collect();
        while let Some(id) = pending.pop() {
            if let Some(block) = all.get(&id) {
                for next in SemanticReachability::successors(block) {
                    if reachable.insert(next) {
                        pending.push(next);
                    }
                }
            }
        }

        let reachable_blocks: Vec<&SemanticBlock> = method
            .blocks
            .iter()
            .filter(|block| reachable.contains(&block.id))
            .collect();
        let cleared: HashSet<i32> = cookies
            .iter()
            .copied()
            .filter(|cookie| {
                reachable_blocks
                    .iter()
                    .flat_map(|block| block.statements.iter())
                    .filter_map(|stmt| match &stmt.kind {
                        SemanticStatementKind::Assign { target, value }
                            if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == *cookie) =>
                        {
                            Some(value)
                        }
                        _ => None,
                    })
                    .all(|value| try_int64(value) == Some(0))
            })
            .collect();
        if cleared.is_empty() {
            return method.clone();
        }

        let new_blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                if !reachable.contains(&block.id) {
                    return block.clone();
                }
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(
                        block
                            .statements
                            .iter()
                            .map(|statement| {
                                let read =
                                    |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                                        if let SemanticExpressionKind::Local { id, .. } = &node.kind
                                        {
                                            if cleared.contains(id) {
                                                return Arc::new(SemanticExpression {
                                                    kind: SemanticExpressionKind::Constant {
                                                        value: khymics_core::ir::ConstValue::I64(0),
                                                        written_to_register: false,
                                                    },
                                                    ty: node.ty.clone(),
                                                    evidence: node.evidence.clone(),
                                                });
                                            }
                                        }
                                        node
                                    };
                                match &statement.kind {
                                    SemanticStatementKind::Assign { target, value }
                                        if matches!(
                                            target.kind,
                                            SemanticExpressionKind::Local { .. }
                                        ) =>
                                    {
                                        SemanticStatement {
                                            kind: SemanticStatementKind::Assign {
                                                target: target.clone(),
                                                value: SemanticExpressionMap::map(
                                                    value.clone(),
                                                    &read,
                                                ),
                                            },
                                            evidence: statement.evidence.clone(),
                                        }
                                    }
                                    _ => SemanticExpressionMap::map_statement(statement, &read),
                                }
                            })
                            .collect::<Vec<_>>(),
                    ),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        with_blocks(method, new_blocks)
    }

    /// 处理器那一臂里有用户代码——调用、构造、对局部以外的写——又不碰状态机协议。
    fn is_user_handler(
        handler: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        normal: &HashSet<i32>,
        cookies: &mut HashSet<i32>,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![handler];
        let mut substantive = false;
        let mut spilled: Vec<i32> = Vec::new();
        // 接住的异常对象和它的拷贝。
        let mut caught: HashSet<i32> = HashSet::new();
        let is_caught = |mut value: SemanticExpression, caught: &HashSet<i32>| -> bool {
            loop {
                match &value.kind {
                    SemanticExpressionKind::Unary {
                        operator, operand, ..
                    } if matches!(operator.as_ref(), "copy" | "cast") => {
                        value = (**operand).clone();
                    }
                    _ => break,
                }
            }
            is_caught_exception(&value)
                || is_begin_catch(&value)
                || matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if caught.contains(id))
                || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "load.unknown"
                    && arguments.first().is_some_and(|arg| {
                        match &arg.kind {
                            SemanticExpressionKind::Local { id, .. } => caught.contains(id),
                            _ => false,
                        }
                    }))
        };

        let mut normal_read_locals: HashSet<i32> = HashSet::new();
        for normal_id in normal {
            if let Some(normal_block) = blocks.get(normal_id) {
                for stmt in normal_block.statements.iter() {
                    for expr in SemanticExpressionWalk::all_statement(stmt) {
                        if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                            normal_read_locals.insert(*id);
                        }
                    }
                }
            }
        }

        let mut saw_rethrow_or_unwind = false;
        let mut reaches_normal_or_return = false;
        let mut reads_state_field = false;
        while let Some(id) = pending.pop() {
            if normal.contains(&id) {
                // Clang 常把编译器外层 fault 的异常尾汇进某块：形态检查通过时不算落回正常流。
                if !caught.is_empty() {
                    if let Some(epilogue_reads_state) =
                        Self::is_shared_fault_epilogue(id, &caught, blocks)
                    {
                        saw_rethrow_or_unwind = true;
                        reads_state_field |= epilogue_reads_state;
                        continue;
                    }
                }
                // 处理器跳回正常流：必然是吞并异常的用户 catch。
                reaches_normal_or_return = true;
                continue;
            }

            if !seen.insert(id) {
                continue;
            }
            // 臂太大：保守当作用户处理器，绝不可静默删掉大型用户 catch/finally！
            if seen.len() > 1024 {
                return true;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };

            for statement in block.statements.iter() {
                if SyntheticNoreturn::is_terminator(statement)
                    || matches!(
                        &statement.kind,
                        SemanticStatementKind::Throw {
                            runtime_raised: true,
                            ..
                        }
                    )
                {
                    saw_rethrow_or_unwind = true;
                    continue;
                }

                if let SemanticStatementKind::Throw { value: thrown, .. } = &statement.kind {
                    if is_caught((**thrown).clone(), &caught) {
                        saw_rethrow_or_unwind = true;
                        continue;
                    }
                }

                if let SemanticStatementKind::Assign {
                    target,
                    value: stored,
                } = &statement.kind
                {
                    if is_caught((**stored).clone(), &caught) {
                        if let SemanticExpressionKind::Local { id: holder_id, .. } = &target.kind {
                            caught.insert(*holder_id);
                            spilled.push(*holder_id);
                        }
                        continue;
                    }
                }

                if matches!(statement.kind, SemanticStatementKind::Return { .. }) {
                    reaches_normal_or_return = true;
                    if matches!(
                        &statement.kind,
                        SemanticStatementKind::Return { value: Some(_), .. }
                    ) {
                        substantive = true;
                    }
                    continue;
                }

                let is_state_field_write = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Field { key, .. } if key.name.contains("1__state")));

                // 用户代码只能通过 `yield break` 写 `<>1__state`，绝不可能读取它。
                let read_exprs: Vec<Arc<SemanticExpression>> = if is_state_field_write {
                    match &statement.kind {
                        SemanticStatementKind::Assign { value, .. } => {
                            SemanticExpressionWalk::all(Some(value))
                        }
                        _ => Vec::new(),
                    }
                } else {
                    SemanticExpressionWalk::all_statement(statement)
                };
                for expr in &read_exprs {
                    if matches!(&expr.kind, SemanticExpressionKind::Field { key, .. }
                        if key.name.contains("1__state"))
                    {
                        reads_state_field = true;
                    }
                }

                for expression in SemanticExpressionWalk::all_statement(statement) {
                    match &expression.kind {
                        SemanticExpressionKind::Call {
                            method: Some(callee),
                            receiver,
                            ..
                        } if (callee.name.ends_with("IDisposable.Dispose")
                            && Self::is_move_next_receiver(receiver.as_deref()))
                            || CompilerGeneratedNames::is_iterator_finally_method(Some(
                                &callee.name,
                            )) =>
                        {
                            // 协议清理调用本身不是用户副作用。
                        }
                        SemanticExpressionKind::Call { display_name, .. }
                            if display_name.contains("__cxa_")
                                || display_name.contains("_Unwind_")
                                || display_name.contains("il2cpp_codegen_rethrow") =>
                        {
                            if display_name.contains("rethrow") || display_name.contains("_Unwind_")
                            {
                                saw_rethrow_or_unwind = true;
                            }
                        }
                        SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Lambda { .. }
                        | SemanticExpressionKind::Await { .. } => {
                            substantive = true;
                        }
                        _ => {}
                    }
                }

                substantive |= (matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) && !is_state_field_write))
                    || (matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if normal_read_locals.contains(id))))
                    || matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    || matches!(statement.kind, SemanticStatementKind::Throw { .. })
                    || Self::is_yield(statement);
            }

            // 判空臂仅无副作用返回时只沿非空臂继续分析。
            if !caught.is_empty() {
                if let Some(last_cond) = block.statements.last() {
                    if let SemanticStatementKind::ConditionalBranch {
                        condition,
                        true_block,
                        false_block,
                    } = &last_cond.kind
                    {
                        if let Some(non_null_successor) =
                            try_caught_null_check(condition, *true_block, *false_block, &caught)
                        {
                            let null_successor = if non_null_successor == *true_block {
                                *false_block
                            } else {
                                *true_block
                            };
                            if Self::is_trivial_return_arm(null_successor, blocks) {
                                pending.push(non_null_successor);
                                continue;
                            }
                        }
                    }
                }
            }

            pending.extend(statement_successors(block));
        }

        // 仅当处理器不落回正常流/return、以重抛/展开结束，且（无用户副作用，或属于内联 Dispose 的状态分派清理）时，
        // 才是编译器的 `try/fault { Dispose(); }`！
        let is_compiler_fault = !reaches_normal_or_return
            && saw_rethrow_or_unwind
            && (!substantive || reads_state_field);
        if is_compiler_fault {
            cookies.extend(spilled);
            return false;
        }
        true
    }

    fn is_trivial_return_arm(start_id: i32, blocks: &HashMap<i32, SemanticBlock>) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = start_id;
        for _hop in 0..8 {
            if !seen.insert(current) {
                return false;
            }
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            let mut jumped: Option<i32> = None;
            for stmt in block.statements.iter() {
                match &stmt.kind {
                    SemanticStatementKind::Return { .. } => return true,
                    SemanticStatementKind::Branch { target_block } => {
                        jumped = Some(*target_block);
                        break;
                    }
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. })
                            && matches!(
                                value.kind,
                                SemanticExpressionKind::Constant { .. }
                                    | SemanticExpressionKind::Local { .. }
                            ) => {}
                    _ => return false,
                }
            }
            match jumped {
                Some(target) => current = target,
                None => return false,
            }
        }
        false
    }

    fn is_shared_fault_epilogue(
        start_id: i32,
        caught_ids: &HashSet<i32>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<bool> {
        // 形态 A：沿 `if (caught == null) goto normalExit else goto rethrowArm` 走进非空臂；
        // 形态 B：本身就是无返回、全路径以重抛结束且仅含状态分派清理的共享 fault 尾。
        let mut visited: HashSet<i32> = HashSet::new();
        let mut current = start_id;
        let mut arm_start = start_id;
        for _hop in 0..8 {
            if !visited.insert(current) {
                return None;
            }
            let block = blocks.get(&current)?;
            if block.statements.len() == 1 {
                if let SemanticStatementKind::Branch { target_block } = &block.statements[0].kind {
                    current = *target_block;
                    continue;
                }
            }
            if let Some(SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            }) = block.statements.last().map(|stmt| &stmt.kind)
            {
                if let Some(non_null_arm) =
                    try_caught_null_check(condition, *true_block, *false_block, caught_ids)
                {
                    arm_start = non_null_arm;
                    break;
                }
            }
            arm_start = current;
            break;
        }

        let mut arm_seen: HashSet<i32> = HashSet::new();
        let mut arm_work: Vec<i32> = vec![arm_start];
        let mut saw_throw = false;
        let mut arm_substantive = false;
        let mut arm_reads_state = false;
        while let Some(bid) = arm_work.pop() {
            if !arm_seen.insert(bid) {
                continue;
            }
            if arm_seen.len() > 64 {
                return None;
            }
            let Some(arm_block) = blocks.get(&bid) else {
                return None;
            };
            let mut has_exit = false;
            for stmt in arm_block.statements.iter() {
                if matches!(stmt.kind, SemanticStatementKind::Return { .. }) {
                    return None;
                }
                if SyntheticNoreturn::is_terminator(stmt)
                    || matches!(
                        &stmt.kind,
                        SemanticStatementKind::Throw {
                            runtime_raised: true,
                            ..
                        }
                    )
                {
                    saw_throw = true;
                    has_exit = true;
                    continue;
                }
                if let SemanticStatementKind::Throw { value: thrown, .. } = &stmt.kind {
                    let is_caught_throw = matches!(&thrown.kind, SemanticExpressionKind::Local { id, .. } if caught_ids.contains(id))
                        || is_caught_exception(thrown);
                    if is_caught_throw {
                        saw_throw = true;
                        has_exit = true;
                        continue;
                    }
                    // 抛出非 caught 的全新异常是用户逻辑，不是 fault 重抛。
                    return None;
                }

                let is_state_write = matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Field { key, .. } if key.name.contains("1__state")));
                let read_exprs: Vec<Arc<SemanticExpression>> = if is_state_write {
                    match &stmt.kind {
                        SemanticStatementKind::Assign { value, .. } => {
                            SemanticExpressionWalk::all(Some(value))
                        }
                        _ => Vec::new(),
                    }
                } else {
                    SemanticExpressionWalk::all_statement(stmt)
                };
                for expr in &read_exprs {
                    if matches!(&expr.kind, SemanticExpressionKind::Field { key, .. }
                        if key.name.contains("1__state"))
                    {
                        arm_reads_state = true;
                    }
                }

                for expression in SemanticExpressionWalk::all_statement(stmt) {
                    match &expression.kind {
                        SemanticExpressionKind::Call {
                            method: Some(callee),
                            receiver,
                            ..
                        } if (callee.name.ends_with("IDisposable.Dispose")
                            && Self::is_move_next_receiver(receiver.as_deref()))
                            || CompilerGeneratedNames::is_iterator_finally_method(Some(
                                &callee.name,
                            )) => {}
                        SemanticExpressionKind::Call { display_name, .. }
                            if display_name.contains("__cxa_")
                                || display_name.contains("_Unwind_")
                                || display_name.contains("il2cpp_codegen_rethrow") =>
                        {
                            if display_name.contains("rethrow") || display_name.contains("_Unwind_")
                            {
                                saw_throw = true;
                            }
                        }
                        SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Lambda { .. }
                        | SemanticExpressionKind::Await { .. } => {
                            arm_substantive = true;
                        }
                        _ => {}
                    }
                }

                if (matches!(&stmt.kind, SemanticStatementKind::Assign { target, .. }
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. }) && !is_state_write))
                    || matches!(stmt.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    || Self::is_yield(stmt)
                {
                    arm_substantive = true;
                }
            }

            let successors = statement_successors(arm_block);
            if successors.is_empty() && !has_exit {
                return None;
            }
            arm_work.extend(successors);
        }

        (saw_throw && (!arm_substantive || arm_reads_state)).then_some(arm_reads_state)
    }
}

fn renumber_statement_condition(
    condition: &Arc<SemanticExpression>,
    renumber: &dyn Fn(SemanticExpression) -> SemanticExpression,
) -> Arc<SemanticExpression> {
    SemanticExpressionMap::map(condition.clone(), &|node| {
        Arc::new(renumber((*node).clone()))
    })
}

fn make_local_expr(
    id: i32,
    preferred_name: Option<&str>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id,
            preferred_name: preferred_name.map(Arc::from),
            ssa_identity: 0,
        },
        ty,
        evidence: evidence.clone(),
    }
}

fn intrinsic_expr(
    name: &str,
    arguments: Vec<SemanticExpression>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(name),
            arguments: Arc::from(arguments),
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
        ty,
        evidence: evidence.clone(),
    }
}

fn branch_stmt(target: i32, evidence: &EvidenceSet) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Branch {
            target_block: target,
        },
        evidence: evidence.clone(),
    }
}

/// NOTE(port): `StructuredCxxPersonality.Is{CaughtException,BeginCatch}`
/// （Structuring 波次，`pub fn is_caught_exception(expr: &SemanticExpression)
/// -> bool` / `pub fn is_begin_catch(expr: &SemanticExpression) -> bool`，
/// 经 `IsCxa(expr, "begin_catch")`）尚未移植；此处按其名字定义内联
/// （`caught.exception` 精确名；`__cxa_begin_catch` 的
/// 等值 / `call.` 前缀 / `.` 后缀三形与 C# `IsCxa` 逐字一致）。
fn is_caught_exception(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref() == "caught.exception")
}

fn is_begin_catch(expression: &SemanticExpression) -> bool {
    let name: &str = match &expression.kind {
        SemanticExpressionKind::Call { display_name, .. } => display_name.as_ref(),
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.as_ref(),
        _ => return false,
    };
    name == "__cxa_begin_catch"
        || name == "call.__cxa_begin_catch"
        || name.ends_with(".__cxa_begin_catch")
}

/// `if (caught == null)` 形态：返回非空臂的块号。
fn try_caught_null_check(
    condition: &SemanticExpression,
    true_block: i32,
    false_block: i32,
    caught_ids: &HashSet<i32>,
) -> Option<i32> {
    fn peel_copies(mut expression: &SemanticExpression) -> &SemanticExpression {
        loop {
            match &expression.kind {
                SemanticExpressionKind::Unary {
                    operator, operand, ..
                } if matches!(operator.as_ref(), "copy" | "cast") => {
                    expression = operand;
                }
                _ => return expression,
            }
        }
    }

    let c = peel_copies(condition);
    if let SemanticExpressionKind::Local { id, .. } = &c.kind {
        if caught_ids.contains(id) {
            return Some(true_block);
        }
    }
    if let SemanticExpressionKind::Unary { operator, operand } = &c.kind {
        if operator.as_ref() == "!" {
            let neg = peel_copies(operand);
            if let SemanticExpressionKind::Local { id, .. } = &neg.kind {
                if caught_ids.contains(id) {
                    return Some(false_block);
                }
            }
        }
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &c.kind
    {
        if matches!(operator.as_ref(), "==" | "!=") {
            let left_caught = matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if caught_ids.contains(id));
            let right_caught = matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if caught_ids.contains(id));
            let left_null = matches!(
                &left.kind,
                SemanticExpressionKind::Constant {
                    value: khymics_core::ir::ConstValue::Null,
                    ..
                }
            ) || try_int64(left) == Some(0);
            let right_null = matches!(
                &right.kind,
                SemanticExpressionKind::Constant {
                    value: khymics_core::ir::ConstValue::Null,
                    ..
                }
            ) || try_int64(right) == Some(0);
            if (left_caught && right_null) || (right_caught && left_null) {
                return Some(if operator.as_ref() == "==" {
                    false_block
                } else {
                    true_block
                });
            }
        }
    }
    None
}
