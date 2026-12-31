//! Port of `Khymics.Decompiler/Semantics/CxxLandingPadFolding.cs`.
//!
//! Itanium personality 落地点在没有 LSDA 异常边时也会留下调用：
//! `x = __cxa_begin_catch; y = *x; store(y, fp, off); call.unknown(fp+off)`。
//!
//! `FinallyHandlerFolding` 只走 `ExceptionSuccessors`，Outline /
//! 大方法里 clang 常把 personality 编成普通调用。这一趟不依赖异常边，只认
//! 2020–6000 各版本同一套 `__cxa_*` ABI：wrapper 在偏移 0，异常对象溢出
//! 到帧槽，随后的 `call.unknown(帧槽)` 是 resume / 再抛，不是用户代码。
//!
//! 另外三件跨版本确定的事：
//! - 落地点选择子 `if (sel != 1)`：`== 1` 那臂以 `begin_catch` 开头，
//!   另一臂是外来 C++ 异常，托管代码走不到；
//! - 参数全是破坏寄存器 / Default 的 `call.unknown` 是 `_Unwind_Resume`；
//! - `x = load(fp, off); if (x == null) 续流 else throw x` 是
//!   `RETHROW_IF_UNHANDLED`。正常路槽里是 0，异常路再抛。混汇时克隆 F。
//!
//! 不改写 `begin_catch` 本身——结构化还靠它认 catch 入口。只删帧溢出和
//! 对着那些槽的 personality 调用。落地点只剩 personality 残渣时，把指过去的
//! 异常边摘掉，归约才不会被每条 invoke 上的 `exc B*` 拖成 Goto。
//!
//! NOTE(port): 本文件的 `FoldActiveExceptionStacks`（嵌套 catch 活动异常栈的
//! 符号栈数据流，约 1600 行）依赖 F2 的 `FrameAddresses` /
//! `FramePointerAddressFolding` 完整面，尚未移植，见
//! `fold_active_exception_stacks` 的标记。其余各趟按 C# 原样移植；
//! `StructuredCxxPersonality.*`（Structuring 波次）按其名字定义内联。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticAbi, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    SyntheticNoreturn, TypeConstraint,
};

use super::correlated_branch_threading::{collect_definitions, is_cxa};
use super::finally_handler_folding::flatten_simple;
use super::loop_counter_sinking::try_int64;
use super::semantic_reachability::SemanticReachability;
use super::straight_line_merge::{
    keep_reachable, statement_reachable_from, statement_successors, successors, with_blocks,
};

#[derive(Clone, Debug)]
pub struct CxxLandingPadFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// (frame_id, offset)
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct FrameSlot(pub i32, pub i64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PathKind {
    Unknown,
    Normal,
    Landing,
    Mixed,
}

pub struct CxxLandingPadFolding;

impl CxxLandingPadFolding {
    pub fn apply(mut method: SemanticMethod) -> CxxLandingPadFoldingResult {
        if !super::pass_relevance::has(&method, super::pass_relevance::CXX) {
            return CxxLandingPadFoldingResult {
                method,
                folded: 0,
            };
        }
        let mut definitions = collect_definitions(&method);
        let landings = Self::landing_blocks(&method);
        let _slots = Self::personality_slots(&method, &definitions, &landings);
        let has_begin = Self::has_begin_catch(&method);
        let active_stacks = Self::fold_active_exception_stacks(method.clone());
        if active_stacks.folded > 0 {
            method = active_stacks.method.clone();
            definitions = collect_definitions(&method);
        }
        let landings = Self::landing_blocks(&method);
        let slots = Self::personality_slots(&method, &definitions, &landings);
        let has_begin = has_begin || Self::has_begin_catch(&method);

        if slots.is_empty()
            && !has_begin
            && !Self::has_rethrow_shape(&method, &definitions)
            && !Self::has_personality_exception_edges(&method)
        {
            return active_stacks;
        }

        let mut current = method;
        let mut folded = active_stacks.folded;

        let spills =
            Self::drop_spills_and_slot_calls(current.clone(), &definitions, &slots, &landings);
        folded += spills.folded;
        current = spills.method;

        let selectors = Self::fold_selector_checks(current.clone());
        folded += selectors.folded;
        current = selectors.method;

        definitions = collect_definitions(&current);
        let calls = Self::drop_personality_only_calls(
            current.clone(),
            &definitions,
            has_begin || Self::has_begin_catch(&current),
        );
        folded += calls.folded;
        current = calls.method;

        let rethrows = Self::fold_rethrow_if_unhandled(current.clone());
        folded += rethrows.folded;
        current = rethrows.method;

        let edges = Self::strip_personality_exception_edges(current.clone());
        folded += edges.folded;
        current = edges.method;

        CxxLandingPadFoldingResult {
            method: current,
            folded,
        }
    }

    /// IL2CPP 的嵌套 catch 活动异常栈（`ExceptionSupportStack<Exception*, N> __active_exceptions`）：
    /// 栈上连续数组 `m_Storage[N]`（8 字节指针元素，起始帧槽 `S`）与计数变量 `m_count`（局部 `C`）；
    /// 进入 catch 时 `IL2CPP_PUSH_ACTIVE_EXCEPTION(ex)`：`store.unknown(ex, S, C << 3); C = C + 1;`；
    /// catch 内 `IL2CPP_GET_ACTIVE_EXCEPTION`：`load.unknown(S, (C - 1) << 3)`；
    /// 离开 catch 时 `IL2CPP_POP_ACTIVE_EXCEPTION()`：`C = C - 1`。
    /// 按控制流（含异常边）做相对 `C` 的符号栈前向数据流：跟踪栈顶若干个压入的异常值（多处赋值的局部在压栈处落一次快照局部）。
    /// 当 `S` 从未逃逸且每一次 `load.unknown(S, idx << 3)` 都唯一解到确定的异常值时，全部读换成该值、删除压栈写，
    /// 计数变量 `C` 随之由死局部消除自动清空。支持任意嵌套层数与循环内 catch。
    ///
    /// NOTE(port): 帧地址解析仍走本文件简化版 `try_frame_address`（F2 的
    /// `FrameAddresses.TryFlatten` 全面尚未接入），解析不出的槽保守跳过。
    pub fn fold_active_exception_stacks(method: SemanticMethod) -> CxxLandingPadFoldingResult {
        let definitions = collect_definitions(&method);
        let mut assign_counts: HashMap<i32, i32> = HashMap::new();
        let mut max_local: i32 = -1;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    *assign_counts.entry(*id).or_insert(0) += 1;
                }
            }
            for local in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                    max_local = max_local.max(*id);
                }
            }
        }

        // 0. 收集只读栈指针表（同一帧槽仅写入唯一帧地址且未逃逸）。
        let pointer_table = Self::collect_read_only_frame_pointer_table(&method, &definitions);

        // 1. 收集所有按 `idx << 3`（8 字节 __active_exceptions）或 `idx << 2`（4 字节 __leave_targets）索引的帧写。
        let mut stores_by_slot: HashMap<(FrameSlot, i32), Vec<ActivePush>> = HashMap::new();
        for block in &method.blocks {
            for (statement_index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                {
                    if name.as_ref() != "store.unknown" {
                        continue;
                    }
                    let store_view = StoreView {
                        arguments: arguments.clone(),
                        access_width: *access_width,
                    };
                    if let Some((slot, stride, value, index_expr)) = Self::try_indexed_frame_store(
                        &store_view,
                        &definitions,
                        Some(&pointer_table),
                    ) {
                        stores_by_slot
                            .entry((slot, stride))
                            .or_default()
                            .push(ActivePush {
                                block_id: block.id,
                                index: statement_index,
                                store: statement.clone(),
                                value,
                                index_expr,
                            });
                    }
                }
            }
        }

        // 同时补收被 clang 常量折叠掉下标 0 的压栈写（`store.unknown(caught, S, 0)`），只要同槽存在读栈或常量异常写。
        for block in &method.blocks {
            for (statement_index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                else {
                    continue;
                };
                if name.as_ref() != "store.unknown" {
                    continue;
                }
                let store_view = StoreView {
                    arguments: arguments.clone(),
                    access_width: *access_width,
                };
                if Self::try_indexed_frame_store(&store_view, &definitions, Some(&pointer_table))
                    .is_some()
                {
                    continue;
                }
                if let Some((direct_slot, direct_val)) =
                    Self::try_direct_frame_store(&store_view, &definitions, Some(&pointer_table))
                {
                    let zero_index = SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: statement.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: statement.evidence.clone(),
                    };
                    if let Some(exc_list) = stores_by_slot.get_mut(&(direct_slot, 8)) {
                        if Self::is_caught_value(&direct_val, &definitions)
                            || Self::is_exception_typed(&direct_val)
                        {
                            exc_list.push(ActivePush {
                                block_id: block.id,
                                index: statement_index,
                                store: statement.clone(),
                                value: direct_val.clone(),
                                index_expr: zero_index.clone(),
                            });
                            continue;
                        }
                    }
                    if let Some(leave_list) = stores_by_slot.get_mut(&(direct_slot, 4)) {
                        if try_int64(&direct_val).is_some() {
                            leave_list.push(ActivePush {
                                block_id: block.id,
                                index: statement_index,
                                store: statement.clone(),
                                value: direct_val,
                                index_expr: zero_index,
                            });
                        }
                    }
                }
            }
        }

        if stores_by_slot.is_empty() {
            return CxxLandingPadFoldingResult { method, folded: 0 };
        }

        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut next_local = max_local + 1;
        let mut expression_replacements: HashMap<SemanticExpression, SemanticExpression> =
            HashMap::new();
        let mut statement_replacements: HashMap<SemanticStatement, Option<SemanticStatement>> =
            HashMap::new();
        let mut folded: i32 = 0;

        for ((slot, stride), pushes) in &stores_by_slot {
            let (slot, stride) = (*slot, *stride);
            if stride == 8 {
                // 8 字节栈：至少有一次压入的是捕到的异常值（排除普通帧数组）。
                if !pushes.iter().any(|push| {
                    Self::is_caught_value(&push.value, &definitions)
                        || Self::is_exception_typed(&push.value)
                }) {
                    continue;
                }
            } else if stride == 4 {
                // 4 字节栈（IL2CPP __leave_targets）：所有压入值均为整型常量目标编号。
                if !pushes.iter().all(|push| try_int64(&push.value).is_some()) {
                    continue;
                }
            } else {
                continue;
            }

            // 先收集该槽位上的读栈，再识别计数器以便确定精确的 m_Storage 字节范围。
            let loads_on_slot =
                Self::collect_loads_on_slot(&method, slot, stride, &definitions, &pointer_table);

            // 4 字节 __leave_targets 必须有对应读栈。
            if stride == 4 && loads_on_slot.is_empty() {
                continue;
            }

            // 识别计数局部 C；叶子 catch 无嵌套 try 时压栈和读栈同用局部 C；
            // 计数 m_count 尚未提成局部时临时提升为局部再复用同一套符号栈求解。
            let indexed_pushes: Vec<ActivePush> = pushes
                .iter()
                .filter(|push| {
                    !matches!(
                        push.index_expr.kind,
                        SemanticExpressionKind::Constant { .. }
                    )
                })
                .cloned()
                .collect();
            let candidate_pushes: &[ActivePush] = if indexed_pushes.is_empty() {
                pushes
            } else {
                &indexed_pushes
            };
            let mut counter_local: Option<i32> = Self::find_counter_local(
                candidate_pushes,
                &blocks,
                &loads_on_slot,
                &definitions,
                stride,
                &pointer_table,
            );
            let mut promoted_counter_slot: Option<FrameSlot> = None;
            let mut working_method = method.clone();
            let mut working_blocks = blocks.clone();
            let mut working_definitions = definitions.clone();
            if counter_local.is_none() {
                let Some(counter_slot) =
                    Self::find_counter_frame_slot(candidate_pushes, &method, &blocks, &definitions)
                else {
                    continue;
                };
                if !Self::verify_counter_slot_unescaped(&method, counter_slot, &definitions) {
                    continue;
                }
                promoted_counter_slot = Some(counter_slot);
                let synthetic_counter = make_local_expr_active(
                    next_local,
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: pushes[0].store.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    &pushes[0].store.evidence,
                );
                next_local += 1;
                counter_local = Some(local_id_of_active(&synthetic_counter));
                working_method = Self::promote_counter_slot(
                    &method,
                    counter_slot,
                    &synthetic_counter,
                    &definitions,
                );
                working_blocks = working_method
                    .blocks
                    .iter()
                    .map(|block| (block.id, block.clone()))
                    .collect();
                working_definitions = collect_definitions(&working_method);
            }
            let counter_local = counter_local.expect("counter resolved above");

            // 精确计算 m_Storage 区间。
            let stack_span_bytes: i64 = match promoted_counter_slot {
                Some(cs)
                    if cs.0 == slot.0 && cs.1 > slot.1 && cs.1 - slot.1 <= stride as i64 * 32 =>
                {
                    cs.1 - slot.1
                }
                _ => (std::cmp::max(1, std::cmp::min(pushes.len(), 8)) as i64) * stride as i64,
            };
            if !Self::verify_slot_unescaped(
                &method,
                slot,
                stride,
                stack_span_bytes,
                &definitions,
                &pointer_table,
                &loads_on_slot,
            ) {
                continue;
            }

            // 仅写不读：整张异常栈纯属死记账，直接删压栈写即可。
            if loads_on_slot.is_empty() {
                if let Some(dead_counter_slot) = promoted_counter_slot {
                    let dead_counter_local = make_local_expr_active(
                        counter_local,
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: pushes[0].store.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        &pushes[0].store.evidence,
                    );
                    Self::record_counter_slot_promotion(
                        &method,
                        dead_counter_slot,
                        &dead_counter_local,
                        &definitions,
                        &mut statement_replacements,
                        &mut expression_replacements,
                        &mut folded,
                    );
                }
                for push in pushes {
                    statement_replacements.insert(push.store.clone(), None);
                    folded += 1;
                }
                continue;
            }

            // 某些压入的值不是单赋值局部时，在压栈处创建只赋值一次的快照局部（整数常量直接透传）。
            let mut push_values: HashMap<
                SemanticStatement,
                (SemanticExpression, Option<SemanticStatement>),
            > = HashMap::new();
            for push in pushes {
                let single_assign_local = match &push.value.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        assign_counts.get(id).copied().unwrap_or(0) == 1
                    }
                    _ => false,
                };
                if matches!(push.value.kind, SemanticExpressionKind::Constant { .. })
                    || single_assign_local
                {
                    push_values.insert(push.store.clone(), (push.value.clone(), None));
                } else {
                    let snap = make_local_expr_active(
                        next_local,
                        push.value.ty.clone(),
                        &push.store.evidence,
                    );
                    next_local += 1;
                    push_values.insert(
                        push.store.clone(),
                        (
                            snap.clone(),
                            Some(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(snap),
                                    value: Arc::new(push.value.clone()),
                                },
                                evidence: push.store.evidence.clone(),
                            }),
                        ),
                    );
                }
            }

            // 在 CFG（含异常边）上运行相对 counterLocal 的符号栈前向数据流。
            let loads_exprs: Vec<SemanticExpression> = loads_on_slot.clone();
            let (all_resolved, resolved_loads) = Self::solve_active_exception_stack(
                &working_method,
                &working_blocks,
                slot,
                stride,
                counter_local,
                &working_definitions,
                &pointer_table,
                &push_values,
                &loads_exprs,
            );
            if resolved_loads.is_empty() {
                continue;
            }

            if all_resolved {
                if let Some(live_counter_slot) = promoted_counter_slot {
                    let live_counter_local = make_local_expr_active(
                        counter_local,
                        TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: pushes[0].store.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        &pushes[0].store.evidence,
                    );
                    Self::record_counter_slot_promotion(
                        &method,
                        live_counter_slot,
                        &live_counter_local,
                        &definitions,
                        &mut statement_replacements,
                        &mut expression_replacements,
                        &mut folded,
                    );
                }

                for (load, replacement) in &resolved_loads {
                    expression_replacements.insert(load.clone(), replacement.clone());
                    folded += 1;
                }
                for push in pushes {
                    statement_replacements
                        .insert(push.store.clone(), push_values[&push.store].1.clone());
                    folded += 1;
                }
            } else {
                // 部分替换时压栈写必须保留，只替换解析结果直接引用现成单赋值局部的读。
                let synthetic_snaps: HashSet<i32> = push_values
                    .values()
                    .filter(|(_, replacement)| replacement.is_some())
                    .filter_map(|(value, _)| match &value.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect();
                for (load, replacement) in &resolved_loads {
                    let skip = matches!(&replacement.kind, SemanticExpressionKind::Local { id, .. }
                        if synthetic_snaps.contains(id));
                    if !skip {
                        expression_replacements.insert(load.clone(), replacement.clone());
                        folded += 1;
                    }
                }
            }
        }

        if folded == 0 {
            return CxxLandingPadFoldingResult { method, folded: 0 };
        }

        let mut rewritten_blocks: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let Some(replacement) = statement_replacements.get(statement) {
                    changed = true;
                    if let Some(replacement_stmt) = replacement {
                        statements.push(replacement_stmt.clone());
                    }
                    continue;
                }
                let mapped = khymics_core::ir::SemanticExpressionRewrite::statement(
                    statement,
                    &|expr| {
                        expression_replacements
                            .get(&expr)
                            .map(|target| Arc::new(target.clone()))
                            .unwrap_or(expr)
                    },
                    true,
                );
                changed |= mapped != *statement;
                statements.push(mapped);
            }
            if changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        CxxLandingPadFoldingResult {
            method: keep_reachable(&method, &rewritten_blocks),
            folded,
        }
    }

    fn drop_spills_and_slot_calls(
        method: SemanticMethod,
        definitions: &HashMap<i32, SemanticExpression>,
        slots: &HashSet<FrameSlot>,
        landings: &HashSet<i32>,
    ) -> CxxLandingPadFoldingResult {
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut folded: i32 = 0;
        for block in &method.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if Self::is_personality_spill_store(
                    statement,
                    definitions,
                    slots,
                    landings.contains(&block.id),
                ) || Self::is_personality_slot_call(statement, definitions, slots)
                {
                    folded += 1;
                    changed = true;
                    continue;
                }
                kept.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(kept),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            CxxLandingPadFoldingResult { method, folded }
        } else {
            CxxLandingPadFoldingResult {
                method: keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn personality_slots(
        method: &SemanticMethod,
        definitions: &HashMap<i32, SemanticExpression>,
        landings: &HashSet<i32>,
    ) -> HashSet<FrameSlot> {
        let mut slots: HashSet<FrameSlot> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } = &statement.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "store.unknown" | "store.compound")
                    || arguments.len() < 2
                {
                    continue;
                }
                if !(Self::is_caught_value(&arguments[0], definitions)
                    || landings.contains(&block.id) && Self::is_unwinder_register(&arguments[0]))
                {
                    continue;
                }
                if let Some(slot) = Self::try_frame_destination(arguments, definitions) {
                    slots.insert(slot);
                }
            }
        }
        slots
    }

    /// 展开器把控制交到的块：某个块的异常后继，以及只从这些块走得到的块（几个落地点先各自 goto 到一处汇合，再存异常指针、调 begin_catch）。
    fn landing_blocks(method: &SemanticMethod) -> HashSet<i32> {
        let mut landings: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            landings.extend(block.exception_successors.iter().copied());
        }
        // SemanticFlow.Predecessors 的内联版（含异常边的全部前驱）。
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            let mut seen: HashSet<i32> = HashSet::new();
            for successor in successors(block) {
                if seen.insert(successor) {
                    predecessors.entry(successor).or_default().push(block.id);
                }
            }
        }
        loop {
            let mut changed = false;
            for block in &method.blocks {
                if !landings.contains(&block.id) {
                    if let Some(from) = predecessors.get(&block.id) {
                        if !from.is_empty() && from.iter().all(|id| landings.contains(id)) {
                            landings.insert(block.id);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        landings
    }

    /// 展开器交给落地点的两个寄存器（Itanium ABI 的 `__builtin_eh_return_data_regno(0/1)`，AArch64 上是 x0 / x1：异常对象指针、类型选择子）。
    fn is_unwinder_register(value: &SemanticExpression) -> bool {
        matches!(&value.kind, SemanticExpressionKind::Unknown { reason, .. }
            if reason.starts_with("未绑定的 SSA live-in x0#")
                || reason.starts_with("未绑定的 SSA live-in x1#")
                || reason.starts_with("未绑定的 SSA live-in w1#"))
    }

    fn has_begin_catch(method: &SemanticMethod) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(contains_begin_catch)
    }

    fn has_personality_exception_edges(method: &SemanticMethod) -> bool {
        method.blocks.iter().any(|block| {
            !block.exception_successors.is_empty()
                && block
                    .exception_successors
                    .iter()
                    .any(|target| Self::is_personality_landing(method, *target))
        })
    }

    fn has_rethrow_shape(
        method: &SemanticMethod,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let assigned = Self::assignments(method);
        method.blocks.iter().any(|block| {
            Self::try_recognize_rethrow(block, &blocks, definitions, &assigned).is_some()
        })
    }

    fn assignments(method: &SemanticMethod) -> HashMap<i32, Vec<SemanticExpression>> {
        let mut result: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    result.entry(*id).or_default().push((**value).clone());
                }
            }
        }
        result
    }

    fn is_personality_spill_store(
        statement: &SemanticStatement,
        definitions: &HashMap<i32, SemanticExpression>,
        slots: &HashSet<FrameSlot>,
        landing: bool,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 2 {
            return false;
        }
        (Self::is_caught_value(&arguments[0], definitions)
            || landing && Self::is_unwinder_register(&arguments[0]))
            && Self::try_frame_destination(arguments, definitions)
                .is_some_and(|slot| slots.is_empty() || slots.contains(&slot))
    }

    fn is_personality_slot_call(
        statement: &SemanticStatement,
        definitions: &HashMap<i32, SemanticExpression>,
        slots: &HashSet<FrameSlot>,
    ) -> bool {
        if slots.is_empty() {
            return false;
        }
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return false;
        };
        if !Self::is_unknown_call(value) {
            return false;
        }
        Self::call_arguments(value).iter().any(|argument| {
            Self::try_frame_address(argument, definitions).is_some_and(|slot| slots.contains(&slot))
        })
    }

    /// `if (sel != 1) 清理 else begin_catch`：`== 1` 是托管落地点，
    /// 另一臂是外来 C++ 异常。认臂，不认寄存器名——φ 之后选择子常常不叫 x1。
    fn fold_selector_checks(method: SemanticMethod) -> CxxLandingPadFoldingResult {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut folded: i32 = 0;
        let mut proven_one_selectors: HashSet<i32> = HashSet::new();

        // 预先收集所有只接收落地点选择子（未绑定的 SSA live-in x1#...）并直接流向 __cxa_begin_catch 的局部
        let mut writes_by_local: HashMap<i32, Vec<(i32, SemanticExpression)>> = HashMap::new();
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &stmt.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        writes_by_local
                            .entry(*id)
                            .or_default()
                            .push((block.id, (**value).clone()));
                    }
                }
            }
        }
        for (local_id, writes) in &writes_by_local {
            if !writes.is_empty()
                && writes.iter().all(|(block_id, value)| {
                    Self::is_selector_live_in(value)
                        && Self::block_reaches_begin_catch_directly(*block_id, &blocks)
                })
            {
                proven_one_selectors.insert(*local_id);
            }
        }

        // 第 1 趟：显式 `sel == 1` / `sel != 1` 的托管捕获检查，记录已证 == 1 的选择子局部。
        for block in &method.blocks {
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            let Some(catch_path) =
                Self::managed_catch_arm(*true_block, *false_block, condition, &blocks)
            else {
                continue;
            };
            if let Some(sel_local) = Self::try_compared_selector_local(condition) {
                proven_one_selectors.insert(sel_local);
            }
            rewritten.insert(
                block.id,
                Self::replace_terminator(
                    block,
                    SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: catch_path,
                        },
                        evidence: last.evidence.clone(),
                    },
                ),
            );
            folded += 1;
        }

        // 第 2 趟（不动点）：嵌套 catch 的 `innerSel == outerProvenOneSel`。
        let mut progress = true;
        while progress && !proven_one_selectors.is_empty() {
            progress = false;
            for block in &method.blocks {
                if rewritten.contains_key(&block.id) {
                    continue;
                }
                let Some(last) = block.statements.last() else {
                    continue;
                };
                let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &last.kind
                else {
                    continue;
                };
                let Some((not_equal, other_selector)) =
                    Self::try_compare_to_proven_one(condition, &proven_one_selectors)
                else {
                    continue;
                };
                let arm = if not_equal { *false_block } else { *true_block };
                if !Self::block_starts_with_begin_catch(arm, &blocks) {
                    continue;
                }
                if let Some(inner_local) = other_selector {
                    proven_one_selectors.insert(inner_local);
                }
                rewritten.insert(
                    block.id,
                    Self::replace_terminator(
                        block,
                        SemanticStatement {
                            kind: SemanticStatementKind::Branch { target_block: arm },
                            evidence: last.evidence.clone(),
                        },
                    ),
                );
                folded += 1;
                progress = true;
            }
        }

        if rewritten.is_empty() {
            CxxLandingPadFoldingResult { method, folded }
        } else {
            CxxLandingPadFoldingResult {
                method: keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    fn is_selector_live_in(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Unknown { reason, .. }
            if reason.contains("live-in x1#"))
    }

    fn block_reaches_begin_catch_directly(
        block_id: i32,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> bool {
        let Some(block) = blocks.get(&block_id) else {
            return false;
        };
        match block.statements.last().map(|stmt| &stmt.kind) {
            Some(SemanticStatementKind::Branch { target_block }) => {
                Self::block_starts_with_begin_catch(*target_block, blocks)
            }
            _ => false,
        }
    }

    fn try_compared_selector_local(condition: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        if try_int64(right) == Some(1) {
            if let Some(local) = Self::peel_selector_local(left) {
                return Some(local);
            }
        }
        if try_int64(left) == Some(1) {
            if let Some(local) = Self::peel_selector_local(right) {
                return Some(local);
            }
        }
        None
    }

    fn try_compare_to_proven_one(
        condition: &SemanticExpression,
        proven_one_selectors: &HashSet<i32>,
    ) -> Option<(bool, Option<i32>)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let left_local = Self::peel_selector_local(left);
        let right_local = Self::peel_selector_local(right);
        if let (Some(l), Some(r)) = (left_local, right_local) {
            if proven_one_selectors.contains(&l) && !proven_one_selectors.contains(&r) {
                return Some((operator.as_ref() == "!=", Some(r)));
            }
            if proven_one_selectors.contains(&r) && !proven_one_selectors.contains(&l) {
                return Some((operator.as_ref() == "!=", Some(l)));
            }
        }
        None
    }

    fn peel_selector_local(expression: &SemanticExpression) -> Option<i32> {
        let mut current = expression;
        for _ in 0..4 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => return Some(*id),
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "truncate" | "zext" | "sext" | "cast") =>
                {
                    current = operand;
                }
                _ => break,
            }
        }
        None
    }

    /// 落地点里的 `call.unknown(破坏的 v0 / Default)` 是 resume，不是用户调用。
    fn drop_personality_only_calls(
        method: SemanticMethod,
        definitions: &HashMap<i32, SemanticExpression>,
        has_begin_catch: bool,
    ) -> CxxLandingPadFoldingResult {
        if !has_begin_catch {
            return CxxLandingPadFoldingResult { method, folded: 0 };
        }

        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut folded: i32 = 0;
        for block in &method.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Expression { value } = &statement.kind {
                    if Self::is_unknown_call(value)
                        && Self::call_arguments(value).iter().all(|argument| {
                            Self::is_personality_only_argument(argument, definitions)
                        })
                    {
                        folded += 1;
                        changed = true;
                        continue;
                    }
                }
                kept.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(kept),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            CxxLandingPadFoldingResult { method, folded }
        } else {
            CxxLandingPadFoldingResult {
                method: keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// il2cpp 的 `RETHROW_IF_UNHANDLED`：从帧上读待抛字，空则续流，非空再抛。
    /// 正常路与异常路共用 F 时克隆一份：异常路直接再抛，正常路直接续流。
    fn fold_rethrow_if_unhandled(method: SemanticMethod) -> CxxLandingPadFoldingResult {
        let definitions = collect_definitions(&method);
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let assigned = Self::assignments(&method);
        let shapes: Vec<RethrowShape> = method
            .blocks
            .iter()
            .filter_map(|block| {
                Self::try_recognize_rethrow(block, &blocks, &definitions, &assigned)
            })
            .collect();
        if shapes.is_empty() {
            return CxxLandingPadFoldingResult { method, folded: 0 };
        }

        let predecessors = Self::all_predecessors(&method);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut added: Vec<SemanticBlock> = Vec::new();
        let mut next_block_id: i32 = blocks.keys().max().copied().unwrap_or(0) + 1;
        let mut folded: i32 = 0;
        let mut consumed: HashSet<i32> = HashSet::new();
        for shape in &shapes {
            if !consumed.insert(shape.check) {
                continue;
            }
            let kinds = Self::classify_paths_for_check(&method, &blocks, shape);
            let check_kind = kinds
                .get(&shape.check)
                .copied()
                .unwrap_or(PathKind::Unknown);
            if check_kind == PathKind::Normal {
                Self::rewrite_check(shape, &blocks, &mut rewritten, true);
                folded += 1;
                continue;
            }
            if check_kind == PathKind::Landing {
                Self::rewrite_check(shape, &blocks, &mut rewritten, false);
                folded += 1;
                continue;
            }
            if check_kind != PathKind::Mixed {
                continue;
            }

            let Some(join) =
                Self::try_join(shape.check, method.entry_block_id, &predecessors, &kinds)
            else {
                // 多入口或不可约混合区：保守保留运行时检查。
                continue;
            };
            let landing = Self::immediate(join, &predecessors, &kinds, PathKind::Landing);
            let normal = Self::immediate(join, &predecessors, &kinds, PathKind::Normal);
            let mixed_preds = Self::immediate(join, &predecessors, &kinds, PathKind::Mixed);
            // 仅当 join 处明确区分纯异常前驱与纯正常前驱且无外部混合前驱时才克隆拆分
            if !landing.is_empty()
                && (!normal.is_empty() || join == method.entry_block_id)
                && mixed_preds.is_empty()
            {
                folded += Self::clone_rethrow_region(
                    shape,
                    join,
                    &landing,
                    &blocks,
                    &mut rewritten,
                    &mut added,
                    &mut next_block_id,
                );
            }
        }

        if rewritten.is_empty() && added.is_empty() {
            return CxxLandingPadFoldingResult { method, folded };
        }

        let base = with_blocks(&method, {
            let mut all = method.blocks.clone();
            all.extend(added);
            all
        });
        CxxLandingPadFoldingResult {
            method: keep_reachable(&base, &rewritten),
            folded,
        }
    }

    /// 落地点只剩 personality 残渣：接住异常、托管上看得见的事一件不做、再原样抛出。
    /// 异常边改指到再抛块自己的异常后继；再抛之后本方法里没有处理器才摘掉。
    fn strip_personality_exception_edges(method: SemanticMethod) -> CxxLandingPadFoldingResult {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut folded: i32 = 0;
        // C# 的 `normal ??= StatementReachable(method)` 懒计算；Rust 复刻为提前算一次。
        let normal: HashSet<i32> = SemanticReachability::statement_reachable(&method)
            .into_iter()
            .collect();
        let mut forwarded_cache: HashMap<i32, Option<Vec<i32>>> = HashMap::new();

        fn forwarded(
            landing: i32,
            resolving: &mut HashSet<i32>,
            method: &SemanticMethod,
            blocks: &HashMap<i32, SemanticBlock>,
            normal: &HashSet<i32>,
            cache: &mut HashMap<i32, Option<Vec<i32>>>,
        ) -> Option<Vec<i32>> {
            if let Some(known) = cache.get(&landing) {
                return known.clone();
            }
            // 再抛一路绕回自己：不转。
            if resolving.contains(&landing) {
                return None;
            }
            if !CxxLandingPadFolding::is_personality_landing(method, landing) {
                cache.insert(landing, None);
                return None;
            }
            resolving.insert(landing);
            let result =
                CxxLandingPadFolding::forwarded_handlers(landing, blocks, normal, &mut |outer| {
                    forwarded(outer, resolving, method, blocks, normal, cache)
                });
            resolving.remove(&landing);
            cache.insert(landing, result.clone());
            result
        }

        for block in &method.blocks {
            if block.exception_successors.is_empty() {
                continue;
            }
            let mut next: Vec<i32> = Vec::new();
            let mut changed = false;
            for &target in block.exception_successors.iter() {
                let mut resolving: HashSet<i32> = HashSet::new();
                let Some(outer) = forwarded(
                    target,
                    &mut resolving,
                    &method,
                    &blocks,
                    &normal,
                    &mut forwarded_cache,
                ) else {
                    next.push(target);
                    continue;
                };
                changed = true;
                folded += 1;
                for handler in outer {
                    if !next.contains(&handler) {
                        next.push(handler);
                    }
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: block.statements.clone(),
                        exception_successors: Arc::from(next),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            CxxLandingPadFoldingResult { method, folded }
        } else {
            CxxLandingPadFoldingResult {
                method: keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// 残渣落地点把异常转给谁：从它出发、只走处理器这一侧的块（入口沿正常流到不了的），
    /// 每个以 throw 收尾的块的异常后继；后继自己也是残渣落地点的接着转。
    /// 这一段里赋过值的局部在转给的处理器那边还有人读时不转（null）。
    fn forwarded_handlers(
        landing: i32,
        blocks: &HashMap<i32, SemanticBlock>,
        normal: &HashSet<i32>,
        forwarded: &mut dyn FnMut(i32) -> Option<Vec<i32>>,
    ) -> Option<Vec<i32>> {
        let mut region: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![landing];
        let mut handlers: Vec<i32> = Vec::new();
        let mut saw_throw_or_unwind = false;
        while let Some(id) = pending.pop() {
            if normal.contains(&id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if !region.insert(id) {
                continue;
            }
            if matches!(block.statements.last().map(|stmt| &stmt.kind), Some(SemanticStatementKind::Throw { .. })) {
                saw_throw_or_unwind = true;
                for &outer in block.exception_successors.iter() {
                    for handler in forwarded(outer).unwrap_or_else(|| vec![outer]) {
                        if !handlers.contains(&handler) {
                            handlers.push(handler);
                        }
                    }
                }
            } else if block.statements.iter().any(|stmt| {
                (is_personality_residue(stmt)
                    && matches!(&stmt.kind, SemanticStatementKind::Expression { value } if !is_cxa(value, "end_catch")))
                    || (matches!(&stmt.kind, SemanticStatementKind::Expression { value } if Self::is_unknown_call(value)))
                    || Self::is_dispose_statement(stmt)
            }) {
                saw_throw_or_unwind = true;
            }
            pending.extend(statement_successors(block));
        }

        if handlers.is_empty() {
            return if saw_throw_or_unwind {
                Some(Vec::new())
            } else {
                None
            };
        }

        let mut assigned: Vec<i32> = Vec::new();
        for id in &region {
            for statement in blocks[id].statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    if let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind {
                        if !assigned.contains(local_id) {
                            assigned.push(*local_id);
                        }
                    }
                }
            }
        }
        if assigned
            .iter()
            .any(|local| Self::is_read_from(&handlers, *local, &region, blocks))
        {
            None
        } else {
            Some(handlers)
        }
    }

    /// 从 entries 往下（不进 excluded）有没有一条路在重新赋值之前读到 local。
    fn is_read_from(
        entries: &[i32],
        local: i32,
        excluded: &HashSet<i32>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = entries.to_vec();
        while let Some(id) = pending.pop() {
            if excluded.contains(&id) || !seen.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            let mut written = false;
            for statement in block.statements.iter() {
                let target = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => Some(target),
                    _ => None,
                };
                let read_before_write = SemanticExpressionWalk::all_statement(statement).iter().any(|expr| {
                    matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                        && !matches!(target, Some(t) if Arc::ptr_eq(expr, t) || *expr == *t)
                });
                if read_before_write {
                    return true;
                }
                if matches!(target, Some(t) if matches!(&t.kind, SemanticExpressionKind::Local { id, .. } if *id == local))
                {
                    written = true;
                    break;
                }
            }
            let onward: Vec<i32> = if !written {
                successors(block)
            } else {
                block.exception_successors.to_vec()
            };
            pending.extend(onward);
        }
        false
    }

    fn try_recognize_rethrow(
        block: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        definitions: &HashMap<i32, SemanticExpression>,
        assigned: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> Option<RethrowShape> {
        let last = block.statements.last()?;
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &last.kind
        else {
            return None;
        };
        let (local, null_when_true) = Self::try_null_test(condition)?;
        Self::loaded_frame_local(block, local, definitions, assigned)?;
        let resume = if null_when_true {
            *true_block
        } else {
            *false_block
        };
        let thrown = if null_when_true {
            *false_block
        } else {
            *true_block
        };
        if !Self::throws_local(thrown, local, blocks) {
            return None;
        }
        Some(RethrowShape {
            check: block.id,
            resume,
            thrown,
            loaded_local: local,
            evidence: last.evidence.clone(),
        })
    }

    fn loaded_frame_local(
        block: &SemanticBlock,
        local_id: i32,
        definitions: &HashMap<i32, SemanticExpression>,
        assigned: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> Option<i32> {
        // m_Exception 那一格恢复成帧局部之后：落地点写的是刚接住的异常，正常路读出来的是那个局部的拷贝。
        if let Some(values) = assigned.get(&local_id) {
            if values
                .iter()
                .any(|value| Self::is_caught_value(value, definitions))
                && values.iter().any(|value| {
                    matches!(
                        &value.kind,
                        SemanticExpressionKind::Local {
                            preferred_name: None,
                            ..
                        }
                    )
                })
                && values.iter().all(|value| {
                    Self::is_caught_value(value, definitions)
                        || matches!(
                            &value.kind,
                            SemanticExpressionKind::Local {
                                preferred_name: None,
                                ..
                            }
                        )
                })
            {
                return Some(local_id);
            }
        }

        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    && Self::is_frame_load(value, definitions)
                {
                    return Some(local_id);
                }
            }
        }

        match definitions.get(&local_id) {
            Some(defined) if Self::is_frame_load(defined, definitions) => Some(local_id),
            _ => None,
        }
    }

    fn is_frame_load(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return false;
        }
        Self::try_frame_address(&arguments[0], definitions).is_some()
            || arguments.len() >= 2
                && Self::try_frame_address(&arguments[0], definitions).is_some()
                && try_int64(&arguments[1]).is_some()
    }

    fn try_join(
        check: i32,
        entry: i32,
        predecessors: &HashMap<i32, HashSet<i32>>,
        kinds: &HashMap<i32, PathKind>,
    ) -> Option<i32> {
        if kinds.get(&check).copied().unwrap_or(PathKind::Unknown) != PathKind::Mixed {
            return Some(check);
        }

        // 沿混合块反向搜索整片共享 Mixed 区域，找出所有从外部进入该区域的入口边界；
        // 仅当整个 Mixed 区域的外部入口唯一时才返回该唯一入口。
        let mut mixed_closure: HashSet<i32> = HashSet::from([check]);
        let mut queue: VecDeque<i32> = VecDeque::from([check]);
        let max_mixed = std::cmp::max(64, predecessors.len() + 1);
        while let Some(current) = queue.pop_front() {
            if mixed_closure.len() > max_mixed {
                return None;
            }
            let Some(incoming) = predecessors.get(&current) else {
                continue;
            };
            for &pred in incoming.iter() {
                if kinds.get(&pred).copied().unwrap_or(PathKind::Unknown) == PathKind::Mixed
                    && mixed_closure.insert(pred)
                {
                    queue.push_back(pred);
                }
            }
        }

        let mut frontier: Vec<i32> = Vec::new();
        for &node in &mixed_closure {
            let has_non_mixed_pred = node == entry
                || predecessors.get(&node).is_some_and(|incoming| {
                    incoming.iter().any(|pred| !mixed_closure.contains(pred))
                });
            if has_non_mixed_pred {
                frontier.push(node);
            }
        }
        if frontier.len() != 1 {
            return None;
        }

        let candidate = frontier[0];
        if let Some(candidate_preds) = predecessors.get(&candidate) {
            if candidate_preds.iter().any(|pred| {
                !mixed_closure.contains(pred)
                    && kinds.get(pred).copied().unwrap_or(PathKind::Unknown) == PathKind::Mixed
            }) {
                return None;
            }
        }
        Some(candidate)
    }

    fn immediate(
        join: i32,
        predecessors: &HashMap<i32, HashSet<i32>>,
        kinds: &HashMap<i32, PathKind>,
        wanted: PathKind,
    ) -> Vec<i32> {
        match predecessors.get(&join) {
            Some(incoming) => incoming
                .iter()
                .copied()
                .filter(|id| kinds.get(id).copied().unwrap_or(PathKind::Unknown) == wanted)
                .collect(),
            None => Vec::new(),
        }
    }

    /// 相对单个 RethrowShape 分类正常路与异常路。
    fn classify_paths_for_check(
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        shape: &RethrowShape,
    ) -> HashMap<i32, PathKind> {
        // 所有落地点候选：含 __cxa_begin_catch 的块，以及异常边的目标块。
        let mut all_landing_entries: HashSet<i32> = HashSet::new();
        let mut protected_by_landing: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            if block.statements.iter().any(contains_begin_catch) {
                all_landing_entries.insert(block.id);
            }
            for &target in block.exception_successors.iter() {
                all_landing_entries.insert(target);
                protected_by_landing
                    .entry(target)
                    .or_default()
                    .push(block.id);
            }
        }

        // 仅保留沿正常语句边能到达 shape.Check 的落地点。
        let mut reaching_check: HashSet<i32> = HashSet::new();
        let mut reachable_from: HashMap<i32, HashSet<i32>> = HashMap::new();
        for &lp in &all_landing_entries {
            let reach = statement_reachable_from(&[lp], blocks, None);
            if reach.contains(&shape.check) {
                reaching_check.insert(lp);
                reachable_from.insert(lp, reach);
            }
        }

        // 剥离外层嵌套处理器。
        let mut own_landing_entries: HashSet<i32> = HashSet::new();
        for &lp in &reaching_check {
            let reach = &reachable_from[&lp];
            let encloses_inner = reaching_check.iter().any(|&inner| {
                inner != lp
                    && protected_by_landing
                        .get(&inner)
                        .is_some_and(|inner_protected| {
                            inner_protected
                                .iter()
                                .any(|p| *p != lp && reach.contains(p))
                        })
            });
            if !encloses_inner {
                own_landing_entries.insert(lp);
            }
        }
        if own_landing_entries.is_empty() {
            for block in &method.blocks {
                if block.statements.iter().any(contains_begin_catch) {
                    own_landing_entries.insert(block.id);
                }
            }
        }

        let mut normal_seeds: HashSet<i32> = HashSet::from([method.entry_block_id]);
        for &lp in &own_landing_entries {
            if let Some(protected_blocks) = protected_by_landing.get(&lp) {
                for &p in protected_blocks {
                    if !own_landing_entries.contains(&p) {
                        normal_seeds.insert(p);
                    }
                }
            }
        }
        normal_seeds.retain(|seed| !own_landing_entries.contains(seed));
        let normal = statement_reachable_from(
            &normal_seeds.iter().copied().collect::<Vec<_>>(),
            blocks,
            Some(&own_landing_entries),
        );
        let landing = statement_reachable_from(
            &own_landing_entries.iter().copied().collect::<Vec<_>>(),
            blocks,
            None,
        );

        let mut kinds: HashMap<i32, PathKind> = HashMap::new();
        for block in &method.blocks {
            let from_landing = landing.contains(&block.id);
            let from_normal = normal.contains(&block.id);
            kinds.insert(
                block.id,
                match (from_landing, from_normal) {
                    (true, true) => PathKind::Mixed,
                    (true, false) => PathKind::Landing,
                    (false, true) => PathKind::Normal,
                    _ => PathKind::Unknown,
                },
            );
        }
        kinds
    }

    fn clone_rethrow_region(
        shape: &RethrowShape,
        join: i32,
        landing_preds: &[i32],
        blocks: &HashMap<i32, SemanticBlock>,
        rewritten: &mut HashMap<i32, SemanticBlock>,
        added: &mut Vec<SemanticBlock>,
        next_block_id: &mut i32,
    ) -> i32 {
        let region = Self::collect_region(join, shape, blocks);
        // 绝不在超限或空区域时退化成 resume（那会静默吞掉异常）：保守放弃拆分。
        if region.is_empty() || region.len() > 256 || !region.contains(&shape.check) {
            return 0;
        }

        let mut ordered: Vec<i32> = region.iter().copied().collect();
        ordered.sort_unstable();
        let mut map: HashMap<i32, i32> = HashMap::new();
        for id in &ordered {
            map.insert(*id, *next_block_id);
            *next_block_id += 1;
        }
        for &id in &ordered {
            let block = rewritten
                .get(&id)
                .cloned()
                .unwrap_or_else(|| blocks[&id].clone());
            let mut statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|stmt| Self::remap(stmt, &map))
                .collect();
            if id == shape.check {
                let last_index = statements.len() - 1;
                statements[last_index] = SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: shape.thrown,
                    },
                    evidence: shape.evidence.clone(),
                };
                Self::rewrite_check(shape, blocks, rewritten, true);
            }
            added.push(SemanticBlock {
                id: map[&id],
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }

        for &pred in landing_preds {
            let source = rewritten
                .get(&pred)
                .cloned()
                .unwrap_or_else(|| blocks[&pred].clone());
            rewritten.insert(pred, Self::remap_terminator(&source, join, map[&join]));
        }

        (region.len() + landing_preds.len()) as i32
    }

    fn collect_region(
        join: i32,
        shape: &RethrowShape,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> HashSet<i32> {
        let mut region: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![join];
        while let Some(id) = pending.pop() {
            if id == shape.resume || id == shape.thrown || !region.insert(id) {
                continue;
            }
            let Some(block) = blocks.get(&id) else {
                continue;
            };
            if id == shape.check {
                continue;
            }
            pending.extend(statement_successors(block));
        }
        region
    }

    fn rewrite_check(
        shape: &RethrowShape,
        blocks: &HashMap<i32, SemanticBlock>,
        rewritten: &mut HashMap<i32, SemanticBlock>,
        resume: bool,
    ) {
        let Some(block) = blocks.get(&shape.check) else {
            return;
        };
        let current = rewritten
            .get(&shape.check)
            .cloned()
            .unwrap_or_else(|| block.clone());
        let target = if resume { shape.resume } else { shape.thrown };
        let statements = if resume {
            Self::drop_load_then(
                &current.statements,
                shape.loaded_local,
                SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: target,
                    },
                    evidence: shape.evidence.clone(),
                },
            )
        } else {
            let mut replaced = current.statements.to_vec();
            let last = replaced.len() - 1;
            replaced[last] = SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: target,
                },
                evidence: shape.evidence.clone(),
            };
            Arc::from(replaced)
        };
        rewritten.insert(
            shape.check,
            SemanticBlock {
                id: current.id,
                statements,
                exception_successors: current.exception_successors.clone(),
            },
        );
    }

    fn drop_load_then(
        statements: &[SemanticStatement],
        loaded_local: i32,
        terminator: SemanticStatement,
    ) -> Arc<[SemanticStatement]> {
        let mut kept: Vec<SemanticStatement> = statements[..statements.len() - 1]
            .iter()
            .filter(|statement| {
                !matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == loaded_local))
            })
            .cloned()
            .collect();
        kept.push(terminator);
        Arc::from(kept)
    }

    fn remap_terminator(block: &SemanticBlock, from: i32, to: i32) -> SemanticBlock {
        let Some(last) = block.statements.last() else {
            return block.clone();
        };
        let replaced = match &last.kind {
            SemanticStatementKind::Branch { target_block } if *target_block == from => {
                SemanticStatement {
                    kind: SemanticStatementKind::Branch { target_block: to },
                    evidence: last.evidence.clone(),
                }
            }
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
                evidence: last.evidence.clone(),
            },
            _ => return block.clone(),
        };
        if replaced == *last {
            block.clone()
        } else {
            Self::replace_terminator(block, replaced)
        }
    }

    fn remap(statement: &SemanticStatement, map: &HashMap<i32, i32>) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Branch { target_block } => SemanticStatement {
                kind: SemanticStatementKind::Branch {
                    target_block: map.get(target_block).copied().unwrap_or(*target_block),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: condition.clone(),
                    true_block: map.get(true_block).copied().unwrap_or(*true_block),
                    false_block: map.get(false_block).copied().unwrap_or(*false_block),
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn is_personality_landing(method: &SemanticMethod, target: i32) -> bool {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        if !blocks.contains_key(&target) {
            return false;
        }

        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![target];
        let mut saw_personality = false;
        let mut saw_dispose = false;
        let mut saw_begin_catch = false;
        let mut saw_terminal_throw_or_unwind = false;
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            // 超过遍历上限说明落地点后继图复杂，无法证明全是 personality 残渣，必须保守返回 false。
            if seen.len() > 24 {
                return false;
            }
            let Some(block) = blocks.get(&id) else {
                return false;
            };

            for statement in block.statements.iter() {
                if Self::is_dispose_statement(statement) {
                    // 进了托管 catch（begin_catch）再 Dispose 的是 using / foreach 的 finally 处理器，不是残渣
                    if saw_begin_catch {
                        return false;
                    }
                    saw_dispose = true;
                    continue;
                }

                saw_begin_catch |= contains_begin_catch(statement);
                if matches!(statement.kind, SemanticStatementKind::Throw { .. })
                    || (is_personality_residue(statement)
                        && !contains_begin_catch(statement)
                        && !statement_value(statement)
                            .is_some_and(|value| is_cxa(value, "end_catch")))
                    || matches!(&statement.kind, SemanticStatementKind::Expression { value } if Self::is_unknown_call(value))
                {
                    saw_terminal_throw_or_unwind = true;
                }

                if is_personality_residue_statement(statement)
                    || Self::is_exception_phi_copy(statement)
                {
                    saw_personality |= contains_begin_catch(statement)
                        || statement_value(statement)
                            .is_some_and(|value| is_cxa(value, "end_catch"))
                        || matches!(&statement.kind, SemanticStatementKind::Expression { value } if Self::is_unknown_call(value))
                        || Self::is_selector_statement(statement);
                    continue;
                }

                if matches!(statement.kind, SemanticStatementKind::Return { .. }) && saw_dispose {
                    continue;
                }

                if matches!(
                    statement.kind,
                    SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                ) {
                    continue;
                }

                return false;
            }

            let terminator_is_branch = matches!(
                block.statements.last().map(|stmt| &stmt.kind),
                Some(SemanticStatementKind::Branch { .. })
            );
            for successor in statement_successors(block) {
                let Some(next) = blocks.get(&successor) else {
                    continue;
                };
                // 入口也能走到的后继是正常续流块：说明它在吞掉异常，绝不是纯再抛的残渣。
                if saw_personality
                    && !Self::is_cleanup_block(next)
                    && reachable_from_entry_avoiding(method, successor, target)
                {
                    if saw_begin_catch && terminator_is_branch {
                        return false;
                    }
                    continue;
                }
                pending.push(successor);
            }
        }

        // 真正只做清理/再抛的 personality 残渣必须以 throw / _Unwind_Resume / 非 catch cleanup Dispose 收尾
        if saw_begin_catch && !saw_terminal_throw_or_unwind {
            return false;
        }

        let is_lsda_cleanup = method
            .landing_pads
            .get(&target)
            .is_some_and(|meta| meta.is_cleanup_only);
        saw_personality && (saw_terminal_throw_or_unwind || saw_dispose || is_lsda_cleanup)
    }

    /// 异常边上的 φ 拷贝：只搬局部 / 字段 / 常量，没有用户调用。
    fn is_exception_phi_copy(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        matches!(
            value.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Unknown { .. }
        ) || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized"))
    }

    /// foreach finally 在 RETHROW 折成续流之后：Dispose、空检查、return / throw。
    fn is_cleanup_block(block: &SemanticBlock) -> bool {
        block.statements.iter().all(|statement| {
            is_personality_residue_statement(statement)
                || Self::is_exception_phi_copy(statement)
                || Self::is_dispose_statement(statement)
                || matches!(
                    statement.kind,
                    SemanticStatementKind::Return { .. }
                        | SemanticStatementKind::Throw { .. }
                        | SemanticStatementKind::Branch { .. }
                        | SemanticStatementKind::ConditionalBranch { .. }
                )
        })
    }

    fn is_dispose_statement(statement: &SemanticStatement) -> bool {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => Self::is_dispose_call(value),
            SemanticStatementKind::Assign { value, .. } => Self::is_dispose_call(value),
            _ => false,
        }
    }

    fn is_dispose_call(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Call { display_name, .. }
            if display_name.as_ref() == "Dispose" || display_name.ends_with(".Dispose"))
    }

    fn is_selector_statement(statement: &SemanticStatement) -> bool {
        matches!(&statement.kind, SemanticStatementKind::ConditionalBranch { condition, .. }
            if Self::try_compare_to_one(condition).is_some())
    }

    /// 落地点入口的选择子检查（`if (sel != 1) 清理 else begin_catch`）：
    /// 与 1 比、等于 1 的那一臂以 `__cxa_begin_catch` 起头——那是托管异常的处理器。
    /// 给出托管那一臂；不是这种检查为空。认臂，不认寄存器名。
    /// （签名按 Rust 习惯把 ConditionalBranch 拆成三元组入参。）
    pub fn managed_catch_arm(
        true_block: i32,
        false_block: i32,
        condition: &SemanticExpression,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<i32> {
        let (not_equal, _) = Self::try_compare_to_one(condition)?;
        let arm = if not_equal { false_block } else { true_block };
        Self::block_starts_with_begin_catch(arm, blocks).then_some(arm)
    }

    fn block_starts_with_begin_catch(start: i32, blocks: &HashMap<i32, SemanticBlock>) -> bool {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = start;
        for _ in 0..8 {
            if !seen.insert(current) {
                return false;
            }
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            let mut jumped: Option<i32> = None;
            for statement in block.statements.iter() {
                if contains_begin_catch(statement) {
                    return true;
                }
                if SemanticAbi::is_placeholder_statement(statement)
                    || matches!(&statement.kind, SemanticStatementKind::Assign { value, .. } if matches!(value.kind, SemanticExpressionKind::Local { .. }))
                {
                    continue;
                }
                if let SemanticStatementKind::Branch { target_block } = &statement.kind {
                    jumped = Some(*target_block);
                    break;
                }
                return false;
            }
            if let Some(target) = jumped {
                // 与 C# 一致：循环体内的 Branch 已处理，这里处理末尾语句的情形。
                if let Some(last) = block.statements.last() {
                    if contains_begin_catch(last) {
                        return true;
                    }
                }
                current = target;
                continue;
            }
            return block.statements.iter().any(contains_begin_catch);
        }
        false
    }

    fn try_compare_to_one(condition: &SemanticExpression) -> Option<(bool, ())> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }

        // 外层落地点做完 `cmp w1, #1; b.ne cleanup` 后，嵌套落地点常直接写 `cmp w1_inner, w1_outer`。
        let constant_one = try_int64(right) == Some(1) || try_int64(left) == Some(1);
        let selector_reuse = !constant_one
            && ((Self::is_selector_register_operand(left)
                && Self::is_non_constant_selector_candidate(right))
                || (Self::is_selector_register_operand(right)
                    && Self::is_non_constant_selector_candidate(left)));
        if !constant_one && !selector_reuse {
            return None;
        }
        Some((operator.as_ref() == "!=", ()))
    }

    fn peel_selector_conversions(expression: &SemanticExpression) -> &SemanticExpression {
        let mut current = expression;
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "truncate" | "cast" | "zero_extend" | "sign_extend"
                    ) =>
                {
                    current = operand;
                }
                _ => return current,
            }
        }
    }

    fn is_selector_register_operand(expression: &SemanticExpression) -> bool {
        matches!(&Self::peel_selector_conversions(expression).kind, SemanticExpressionKind::Unknown { reason, .. }
            if reason.starts_with("未绑定的 SSA live-in x1#") || reason.starts_with("未绑定的 SSA live-in w1#"))
    }

    fn is_non_constant_selector_candidate(expression: &SemanticExpression) -> bool {
        matches!(
            Self::peel_selector_conversions(expression).kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Unknown { .. }
        ) && try_int64(expression).is_none()
    }

    fn try_null_test(condition: &SemanticExpression) -> Option<(i32, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let (subject, other) = if is_zero(right) {
            (left, right)
        } else {
            (right, left)
        };
        if !is_zero(other) {
            return None;
        }
        let SemanticExpressionKind::Local { id, .. } = &subject.kind else {
            return None;
        };
        Some((*id, operator.as_ref() == "=="))
    }

    fn throws_local(
        block_id: i32,
        exception_local: i32,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> bool {
        let mut copies: HashSet<i32> = HashSet::from([exception_local]);
        let mut current_id = block_id;
        for _ in 0..4 {
            let Some(block) = blocks.get(&current_id) else {
                return false;
            };
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Throw { value, .. } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if copies.contains(id)) =>
                    {
                        return true;
                    }
                    SemanticStatementKind::Assign { target, value } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if copies.contains(id)) => {
                        if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                            copies.insert(*target_id);
                        }
                    }
                    _ => {}
                }
            }
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => current_id = *target_block,
                _ => return false,
            }
        }
        false
    }

    fn all_predecessors(method: &SemanticMethod) -> HashMap<i32, HashSet<i32>> {
        let mut predecessors: HashMap<i32, HashSet<i32>> = HashMap::new();
        for block in &method.blocks {
            for successor in successors(block) {
                predecessors.entry(successor).or_default().insert(block.id);
            }
        }
        predecessors
    }

    fn is_unknown_call(expression: &SemanticExpression) -> bool {
        // NOTE(port): C# 还认挂在 RuntimeIntrinsic.Operation 上的
        // UnwindResume/Terminate（核心 IR 无 Operation 字段）；按规范名补认。
        match &expression.kind {
            SemanticExpressionKind::Call { display_name, .. } => {
                display_name.starts_with("call.unknown")
                    || matches!(
                        display_name.as_ref(),
                        "_Unwind_Resume"
                            | "call._Unwind_Resume"
                            | "__clang_call_terminate"
                            | "call.__clang_call_terminate"
                            | "_ZSt9terminatev"
                            | "call._ZSt9terminatev"
                            | "il2cpp.unwind_resume"
                            | "il2cpp.terminate"
                    )
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("call.unknown")
                    || matches!(
                        name.as_ref(),
                        "call._Unwind_Resume"
                            | "call.__clang_call_terminate"
                            | "call._ZSt9terminatev"
                    )
                    || matches!(
                        expression.runtime_operation(),
                        Some(
                            super::runtime_operations::RuntimeOperation::UnwindResume
                                | super::runtime_operations::RuntimeOperation::Terminate
                        )
                    )
            }
            _ => false,
        }
    }

    fn call_arguments(expression: &SemanticExpression) -> Vec<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Call { arguments, .. } => arguments.to_vec(),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments.to_vec(),
            _ => Vec::new(),
        }
    }

    fn is_personality_only_argument(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        let mut current = expression.clone();
        let mut visited: HashSet<i32> = HashSet::new();
        for _ in 0..6 {
            if SemanticAbi::is_placeholder(&current) {
                return true;
            }
            if matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "Default" | "Uninitialized"))
            {
                return true;
            }
            if matches!(current.kind, SemanticExpressionKind::Unknown { .. }) {
                return true;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                if !visited.insert(*id) {
                    return matches!(current.ty, khymics_core::ir::TypeConstraint::Float { .. });
                }
                match definitions.get(id) {
                    Some(defined) => {
                        current = defined.clone();
                        continue;
                    }
                    None => {
                        return matches!(
                            current.ty,
                            khymics_core::ir::TypeConstraint::Float { .. }
                        );
                    }
                }
            }
            return false;
        }
        false
    }

    fn is_caught_value(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        let mut current = expression.clone();
        let mut visited: HashSet<i32> = HashSet::new();
        for _ in 0..6 {
            if is_cxa(&current, "begin_catch")
                || is_caught_wrapper(&current)
                || is_caught_exception(&current)
            {
                return true;
            }

            if let Some(source) = try_offset_zero_load(&current) {
                if is_cxa(&source, "begin_catch")
                    || is_caught_wrapper(&source)
                    || is_caught_exception(&source)
                {
                    return true;
                }
                if let SemanticExpressionKind::Local { id, .. } = &source.kind {
                    if let Some(defined) = definitions.get(id) {
                        if Self::is_caught_value(defined, definitions) {
                            return true;
                        }
                    }
                }
            }

            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return false;
            };
            if !visited.insert(*id) {
                return false;
            }
            match definitions.get(id) {
                Some(defined) => current = defined.clone(),
                None => return false,
            }
        }
        false
    }

    fn try_frame_destination(
        arguments: &[SemanticExpression],
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> Option<FrameSlot> {
        let (destination, extra): (&SemanticExpression, i64) = match arguments.len() {
            2 => (&arguments[1], 0),
            3 => (&arguments[1], try_int64(&arguments[2])?),
            4 => (&arguments[2], try_int64(&arguments[3])?),
            _ => return None,
        };
        let basis = Self::try_frame_address(destination, definitions)?;
        Some(FrameSlot(basis.0, basis.1 + extra))
    }

    /// NOTE(port): 跑道走 F2 的 `FrameAddresses.TryFlatten` +
    /// `FramePointerAddressFolding.*`（未移植），这里用 finally_handler_folding 的
    /// 简化 flatten（命名帧根 / 定义链常量偏移）；解析不出时返回 None（保守不删）。
    fn try_frame_address(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> Option<FrameSlot> {
        let (root, offset) = flatten_simple(expression, 0, definitions)?;
        match &root.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if is_named_frame(&root)
                    || definitions
                        .get(id)
                        .is_some_and(|defined| is_named_frame(defined))
                {
                    let frame_id = canonical_frame_id(*id, definitions);
                    Some(FrameSlot(frame_id, offset))
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "Default" && arguments.is_empty() && offset < 0 => {
                Some(FrameSlot(-1, offset))
            }
            _ => None,
        }
    }

    fn replace_terminator(block: &SemanticBlock, terminator: SemanticStatement) -> SemanticBlock {
        let mut statements = block.statements.to_vec();
        let last = statements.len() - 1;
        statements[last] = terminator;
        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        }
    }
}

struct RethrowShape {
    check: i32,
    resume: i32,
    thrown: i32,
    loaded_local: i32,
    evidence: khymics_core::evidence::EvidenceSet,
}

fn is_zero(expression: &SemanticExpression) -> bool {
    matches!(
        expression.kind,
        SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::I64(0),
            ..
        }
    ) || matches!(
        expression.kind,
        SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::I32(0),
            ..
        }
    ) || matches!(
        expression.kind,
        SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::U64(0),
            ..
        }
    ) || matches!(
        expression.kind,
        SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::U32(0),
            ..
        }
    ) || matches!(
        expression.kind,
        SemanticExpressionKind::Constant {
            value: khymics_core::ir::ConstValue::Null,
            ..
        }
    )
}

/// NOTE(port): `StructuredCxxPersonality.ContainsBeginCatch`（Structuring 波次）内联版：
/// 只看语句自己执行到的表达式（不进 lambda 体）。
fn contains_begin_catch(statement: &SemanticStatement) -> bool {
    SemanticExpressionWalk::evaluated_statement(statement)
        .iter()
        .any(|expr| is_cxa(expr, "begin_catch"))
}

fn is_caught_wrapper(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "caught.wrapper")
}

fn is_caught_exception(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "caught.exception")
}

/// `StructuredCxxPersonality.TryOffsetZeroLoad` 内联版：wrapper 在偏移 0 的单格读。
fn try_offset_zero_load(expression: &SemanticExpression) -> Option<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
        return None;
    }
    if arguments.len() >= 2 && try_int64(&arguments[1]) != Some(0) {
        return None;
    }
    Some(arguments[0].clone())
}

fn is_named_frame(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. }
        if name.eq_ignore_ascii_case("sp")
            || name.eq_ignore_ascii_case("wsp")
            || name.eq_ignore_ascii_case("fp")
            || name.eq_ignore_ascii_case("x29"))
}

fn canonical_frame_id(local_id: i32, definitions: &HashMap<i32, SemanticExpression>) -> i32 {
    let mut current = local_id;
    let mut visited: HashSet<i32> = HashSet::new();
    while visited.insert(current) {
        match definitions.get(&current) {
            Some(SemanticExpression {
                kind: SemanticExpressionKind::Local { id, .. },
                ..
            }) => current = *id,
            _ => break,
        }
    }
    current
}

fn statement_value(statement: &SemanticStatement) -> Option<&SemanticExpression> {
    match &statement.kind {
        SemanticStatementKind::Expression { value } => Some(value),
        SemanticStatementKind::Assign { value, .. } => Some(value),
        _ => None,
    }
}

fn reachable_from_entry_avoiding(method: &SemanticMethod, node: i32, avoid: i32) -> bool {
    let blocks: HashMap<i32, SemanticBlock> = method
        .blocks
        .iter()
        .map(|block| (block.id, block.clone()))
        .collect();
    let mut seen: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = vec![method.entry_block_id];
    while let Some(id) = pending.pop() {
        if !seen.insert(id) || seen.len() > 256 {
            continue;
        }
        if id == avoid {
            continue;
        }
        if id == node {
            return true;
        }
        if let Some(block) = blocks.get(&id) {
            pending.extend(statement_successors(block));
        }
    }
    false
}

/// NOTE(port): `StructuredCxxPersonality.IsPersonalityResidue`（Structuring 波次）内联版。
fn is_personality_residue(statement: &SemanticStatement) -> bool {
    if contains_begin_catch(statement) {
        return false;
    }
    if SyntheticNoreturn::is_terminator(statement) {
        return true;
    }
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => {
            is_personality_value(value) || is_personality_copy(value)
        }
        SemanticStatementKind::Expression { value } => is_personality_value(value),
        SemanticStatementKind::Throw {
            value,
            runtime_raised,
            ..
        } => {
            if *runtime_raised {
                if let SemanticExpressionKind::NewObject { arguments, .. } = &value.kind {
                    if arguments.is_empty() {
                        return true;
                    }
                }
            }
            is_personality_value(value) || SyntheticNoreturn::is_throw_value(value)
        }
        _ => false,
    }
}

fn is_personality_residue_statement(statement: &SemanticStatement) -> bool {
    if is_personality_residue(statement)
        || contains_begin_catch(statement)
        || SemanticAbi::is_placeholder_statement(statement)
        || CxxLandingPadFolding::is_selector_statement_pub(statement)
        || CxxLandingPadFolding::is_dispose_statement_pub(statement)
    {
        return true;
    }
    let empty: HashMap<i32, SemanticExpression> = HashMap::new();
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => {
            CxxLandingPadFolding::is_personality_only_argument_pub(value, &empty)
                || CxxLandingPadFolding::is_frame_load_pub(value, &empty)
                || CxxLandingPadFolding::is_caught_value_pub(value, &empty)
                || matches!(&value.kind, SemanticExpressionKind::Call { display_name, .. }
                    if display_name.as_ref() == "Dispose" || display_name.ends_with(".Dispose"))
        }
        SemanticStatementKind::Expression { value } => {
            CxxLandingPadFolding::is_unknown_call_pub(value)
                || is_cxa(value, "end_catch")
                || matches!(&value.kind, SemanticExpressionKind::Call { display_name, .. }
                    if display_name.as_ref() == "Dispose" || display_name.ends_with(".Dispose"))
        }
        SemanticStatementKind::Throw { .. } => true,
        _ => false,
    }
}

/// `StructuredCxxPersonality.IsPersonalityValue` 内联版。
fn is_personality_value(expression: &SemanticExpression) -> bool {
    is_cxa(expression, "end_catch")
        || is_cxa_throw(expression)
        || is_resume(expression)
        || SemanticAbi::is_placeholder(expression)
        || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized" | "load.unknown"))
}

fn is_cxa_throw(expression: &SemanticExpression) -> bool {
    is_cxa(expression, "throw")
        || is_cxa(expression, "rethrow")
        || is_cxa(expression, "allocate_exception")
}

fn is_resume(expression: &SemanticExpression) -> bool {
    matches!(expression.kind, SemanticExpressionKind::Unknown { .. })
        || CxxLandingPadFolding::is_unknown_call_pub(expression)
}

fn is_personality_copy(value: &SemanticExpression) -> bool {
    matches!(value.kind, SemanticExpressionKind::Unknown { .. })
        || SemanticAbi::is_placeholder(value)
        || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized"))
}

/// `StoreIntrinsic` 的窄视图（活动异常栈识别用）。
#[derive(Clone, Debug)]
struct StoreView {
    arguments: Arc<[SemanticExpression]>,
    access_width: i32,
}

fn make_local_expr_active(
    id: i32,
    ty: TypeConstraint,
    evidence: &khymics_core::evidence::EvidenceSet,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id,
            preferred_name: None,
            ssa_identity: 0,
        },
        ty,
        evidence: evidence.clone(),
    }
}

fn local_id_of_active(expression: &SemanticExpression) -> i32 {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

/// 符号异常栈状态（C# `ActiveStackState`）。
#[derive(Clone, Debug, Default)]
struct ActiveStackState {
    slots: HashMap<i32, Option<SemanticExpression>>,
    local_rel: HashMap<i32, i32>,
    counter_value: Option<i32>,
}

impl ActiveStackState {
    fn merge_from(&mut self, incoming: &ActiveStackState) -> bool {
        let mut changed = false;
        if self.counter_value != incoming.counter_value && self.counter_value.is_some() {
            self.counter_value = None;
            changed = true;
        }
        let keys: Vec<i32> = self.slots.keys().copied().collect();
        for key in keys {
            match incoming.slots.get(&key) {
                None => {
                    self.slots.remove(&key);
                    changed = true;
                }
                Some(other) => {
                    let conflict = match (&self.slots[&key], other) {
                        (Some(current), Some(other_value)) => {
                            !super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                &Arc::new(current.clone()),
                                &Arc::new(other_value.clone()),
                            )
                        }
                        (Some(_), None) => true,
                        (None, _) => false,
                    };
                    if conflict {
                        self.slots.insert(key, None);
                        changed = true;
                    }
                }
            }
        }
        let keys: Vec<i32> = self.local_rel.keys().copied().collect();
        for key in keys {
            match incoming.local_rel.get(&key) {
                Some(other) if *other == self.local_rel[&key] => {}
                _ => {
                    self.local_rel.remove(&key);
                    changed = true;
                }
            }
        }
        changed
    }

    fn shift_counter(&mut self, delta: i32) {
        if delta == 0 {
            return;
        }
        if let Some(cv) = self.counter_value {
            self.counter_value = Some(cv + delta);
        }
        let mut next_slots: HashMap<i32, Option<SemanticExpression>> = HashMap::new();
        for (k, v) in self.slots.drain() {
            let shifted = k - delta;
            if (-32..=16).contains(&shifted) {
                next_slots.insert(shifted, v);
            }
        }
        self.slots = next_slots;
        let mut next_locals: HashMap<i32, i32> = HashMap::new();
        for (k, v) in self.local_rel.drain() {
            next_locals.insert(k, v - delta);
        }
        self.local_rel = next_locals;
    }
}

impl CxxLandingPadFolding {
    /// 收集只读栈指针表：同一帧槽仅写入唯一帧地址且自身从未被取地址交出。
    fn collect_read_only_frame_pointer_table(
        method: &SemanticMethod,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> HashMap<FrameSlot, FrameSlot> {
        let mut table: HashMap<FrameSlot, Option<FrameSlot>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
            else {
                continue;
            };
            let view = StoreView {
                arguments: arguments.clone(),
                access_width: *access_width,
            };
            let _ = name;
            if let Some((ptr_slot, stored_val)) =
                Self::try_direct_frame_store(&view, definitions, None)
            {
                if let Some(target_slot) = Self::try_frame_address(&stored_val, definitions) {
                    match table.get(&ptr_slot) {
                        None => {
                            table.insert(ptr_slot, Some(target_slot));
                        }
                        Some(existing) if *existing != Some(target_slot) => {
                            table.insert(ptr_slot, None);
                        }
                        _ => {}
                    }
                } else if table.contains_key(&ptr_slot) {
                    table.insert(ptr_slot, None);
                }
            }
        }

        if table.is_empty() {
            return HashMap::new();
        }

        // 若某指针槽本身被传给调用，不作为只读指针表。
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for node in SemanticExpressionWalk::all_statement(statement) {
                let args: Vec<&SemanticExpression> = match &node.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        ..
                    } => {
                        let mut all: Vec<&SemanticExpression> = Vec::new();
                        if let Some(receiver) = receiver {
                            all.push(receiver);
                        }
                        all.extend(arguments.iter().map(|argument| argument));
                        all
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.starts_with("call.") => arguments.iter().collect(),
                    _ => Vec::new(),
                };
                for arg in args {
                    if let Some(passed) = Self::try_frame_address(arg, definitions) {
                        if table.contains_key(&passed) {
                            table.insert(passed, None);
                        }
                    }
                }
            }
        }

        table
            .into_iter()
            .filter_map(|(k, v)| v.map(|target| (k, target)))
            .collect()
    }

    /// 识别 `store.unknown(val, frameBase, idx << 2|3)` 或 `store.unknown(val, frameBase + (idx << 2|3))`。
    fn try_indexed_frame_store(
        store: &StoreView,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: Option<&HashMap<FrameSlot, FrameSlot>>,
    ) -> Option<(FrameSlot, i32, SemanticExpression, SemanticExpression)> {
        if store.arguments.len() == 3 {
            if let Some(slot) =
                Self::try_frame_address_pt(&store.arguments[1], definitions, pointer_table)
            {
                if let Some((index_expr, stride)) =
                    Self::try_scaled_index(&store.arguments[2], definitions)
                {
                    return Some((slot, stride, store.arguments[0].clone(), index_expr));
                }
            }
        }
        if store.arguments.len() == 2 {
            if let Some((slot, index_expr, stride)) =
                Self::try_frame_plus_scaled_index(&store.arguments[1], definitions, pointer_table)
            {
                return Some((slot, stride, store.arguments[0].clone(), index_expr));
            }
        }
        None
    }

    fn try_indexed_frame_load(
        load: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: Option<&HashMap<FrameSlot, FrameSlot>>,
    ) -> Option<(FrameSlot, i32, SemanticExpression)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &load.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" {
            return None;
        }
        if arguments.len() == 2 {
            if let Some(slot) =
                Self::try_frame_address_pt(&arguments[0], definitions, pointer_table)
            {
                if let Some((index_expr, stride)) =
                    Self::try_scaled_index(&arguments[1], definitions)
                {
                    return Some((slot, stride, index_expr));
                }
            }
        }
        if arguments.len() == 1 {
            return Self::try_frame_plus_scaled_index(&arguments[0], definitions, pointer_table)
                .map(|(slot, index_expr, stride)| (slot, stride, index_expr));
        }
        None
    }

    fn try_frame_plus_scaled_index(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: Option<&HashMap<FrameSlot, FrameSlot>>,
    ) -> Option<(FrameSlot, SemanticExpression, i32)> {
        let current = Self::peel_single_def(expression, definitions);
        let (left, right) = match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "+" | "add") => ((**left).clone(), (**right).clone()),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                (arguments[0].clone(), arguments[1].clone())
            }
            _ => return None,
        };
        if let Some(slot) = Self::try_frame_address_pt(&left, definitions, pointer_table) {
            if let Some((index_expr, stride)) = Self::try_scaled_index(&right, definitions) {
                return Some((slot, index_expr, stride));
            }
        }
        if let Some(slot) = Self::try_frame_address_pt(&right, definitions, pointer_table) {
            if let Some((index_expr, stride)) = Self::try_scaled_index(&left, definitions) {
                return Some((slot, index_expr, stride));
            }
        }
        None
    }

    fn try_scaled_index(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> Option<(SemanticExpression, i32)> {
        let mut current = Self::peel_single_def(expression, definitions);
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary {
                    operator, operand, ..
                } if matches!(
                    operator.as_ref(),
                    "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
                ) =>
                {
                    current = Self::peel_single_def(operand, definitions);
                }
                _ => break,
            }
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        {
            if operator.as_ref() == "<<" {
                if let Some(shift) = try_int64(right) {
                    if matches!(shift, 2 | 3) {
                        return Some((strip_index_cast(left), 1 << shift));
                    }
                }
            }
            if operator.as_ref() == "*" {
                if let Some(scale) = try_int64(right) {
                    if matches!(scale, 4 | 8) {
                        return Some((strip_index_cast(left), scale as i32));
                    }
                }
                if let Some(scale) = try_int64(left) {
                    if matches!(scale, 4 | 8) {
                        return Some((strip_index_cast(right), scale as i32));
                    }
                }
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        {
            if matches!(name.as_ref(), "arm64.sbfiz" | "arm64.ubfiz") && arguments.len() == 3 {
                if let (Some(lsb), Some(width)) =
                    (try_int64(&arguments[1]), try_int64(&arguments[2]))
                {
                    if matches!(lsb, 2 | 3) && width == 32 {
                        return Some((strip_index_cast(&arguments[0]), 1 << lsb));
                    }
                }
            }
        }
        None
    }

    fn peel_single_def(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> SemanticExpression {
        let mut current = expression.clone();
        for _ in 0..6 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            match definitions.get(id) {
                Some(defined) => current = defined.clone(),
                None => break,
            }
        }
        current
    }

    fn find_counter_local(
        pushes: &[ActivePush],
        blocks: &HashMap<i32, SemanticBlock>,
        loads_on_slot: &[SemanticExpression],
        definitions: &HashMap<i32, SemanticExpression>,
        stride: i32,
        pointer_table: &HashMap<FrameSlot, FrameSlot>,
    ) -> Option<i32> {
        let mut common: Option<i32> = None;
        let mut common_index_source: Option<i32> = None;
        let mut all_same_index_source = true;
        for push in pushes {
            let block = blocks.get(&push.block_id)?;
            let mut counter: Option<i32> = None;
            if let SemanticExpressionKind::Local { id: index_id, .. } = &push.index_expr.kind {
                // 回溯同块里 `indexLocal = C` 的定义。
                let mut source_id = *index_id;
                for i in (0..push.index).rev() {
                    if let SemanticStatementKind::Assign { target, value } =
                        &block.statements[i].kind
                    {
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: assigned_id, .. } if *assigned_id == source_id)
                            && matches!(
                                &value.kind,
                                SemanticExpressionKind::Local { id: _rhs_id, .. }
                            )
                        {
                            source_id = match &value.kind {
                                SemanticExpressionKind::Local { id, .. } => *id,
                                _ => unreachable!(),
                            };
                            break;
                        }
                    }
                }
                match common_index_source {
                    None => common_index_source = Some(source_id),
                    Some(existing) if existing != source_id => all_same_index_source = false,
                    _ => {}
                }

                // 在整块内查找 `C = indexLocal + 1`（或经临时局部）。
                let mut plus_one_locals: HashSet<i32> = HashSet::new();
                for statement in block.statements.iter() {
                    let SemanticStatementKind::Assign { target, value: rhs } = &statement.kind
                    else {
                        continue;
                    };
                    let SemanticExpressionKind::Local {
                        id: assigned_id, ..
                    } = &target.kind
                    else {
                        continue;
                    };
                    let is_plus_one = Self::try_add_constant(rhs, *index_id)
                        .is_some_and(|delta| delta == 1)
                        || Self::try_add_constant(rhs, source_id).is_some_and(|delta| delta == 1);
                    if is_plus_one {
                        if *assigned_id == source_id {
                            counter = Some(source_id);
                            break;
                        }
                        plus_one_locals.insert(*assigned_id);
                    } else if matches!(&rhs.kind, SemanticExpressionKind::Local { id: rhs_id, .. } if plus_one_locals.contains(rhs_id))
                        && *assigned_id == source_id
                    {
                        counter = Some(source_id);
                        break;
                    }
                }
            } else {
                all_same_index_source = false;
            }

            match (common, counter) {
                (None, Some(found)) => common = Some(found),
                (Some(existing), Some(found)) => {
                    if existing != found {
                        common = Some(-1);
                    }
                }
                _ => common = Some(-1),
            }
        }

        if let Some(found) = common {
            if found >= 0 {
                return Some(found);
            }
        }

        // 叶子 catch 无嵌套 try 时压栈与读栈同用局部 C（或 C ± 常数）。
        if all_same_index_source {
            if let Some(candidate) = common_index_source {
                if !loads_on_slot.is_empty() {
                    let all_match = loads_on_slot.iter().all(|load| {
                        let indexed_ok =
                            Self::try_indexed_frame_load(load, definitions, Some(pointer_table))
                                .is_some_and(|(_, load_stride, load_idx)| {
                                    load_stride == stride
                                        && Self::is_local_plus_const(
                                            &load_idx,
                                            candidate,
                                            definitions,
                                            0,
                                        )
                                });
                        indexed_ok
                            || Self::try_direct_frame_load(load, definitions, Some(pointer_table))
                                .is_some()
                    });
                    if all_match {
                        return Some(candidate);
                    }
                }
            }
        }
        None
    }

    fn is_local_plus_const(
        expression: &SemanticExpression,
        local_id: i32,
        definitions: &HashMap<i32, SemanticExpression>,
        depth: usize,
    ) -> bool {
        if depth > 8 {
            return false;
        }
        let current = strip_index_cast(expression);
        match &current.kind {
            SemanticExpressionKind::Local { id, .. } => {
                *id == local_id
                    || definitions.get(id).is_some_and(|defined| {
                        Self::is_local_plus_const(defined, local_id, definitions, depth + 1)
                    })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "+" | "add") => {
                (Self::is_local_plus_const(left, local_id, definitions, depth + 1)
                    && try_int64(right).is_some())
                    || (Self::is_local_plus_const(right, local_id, definitions, depth + 1)
                        && try_int64(left).is_some())
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "-" | "sub") => {
                Self::is_local_plus_const(left, local_id, definitions, depth + 1)
                    && try_int64(right).is_some()
            }
            _ => false,
        }
    }

    fn try_direct_frame_load(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: Option<&HashMap<FrameSlot, FrameSlot>>,
    ) -> Option<FrameSlot> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "load.unknown" || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        if arguments.len() == 1 {
            return Self::try_frame_address_pt(&arguments[0], definitions, pointer_table);
        }
        let basis = Self::try_frame_address_pt(&arguments[0], definitions, pointer_table)?;
        let offset = try_int64(&arguments[1])?;
        Some(FrameSlot(basis.0, basis.1 + offset))
    }

    fn try_direct_frame_store(
        store: &StoreView,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: Option<&HashMap<FrameSlot, FrameSlot>>,
    ) -> Option<(FrameSlot, SemanticExpression)> {
        if store.arguments.len() < 2 || store.arguments.len() > 3 {
            return None;
        }
        let value = store.arguments[0].clone();
        if store.arguments.len() == 2 {
            return Self::try_frame_address_pt(&store.arguments[1], definitions, pointer_table)
                .map(|slot| (slot, value));
        }
        let basis = Self::try_frame_address_pt(&store.arguments[1], definitions, pointer_table)?;
        let offset = try_int64(&store.arguments[2])?;
        Some((FrameSlot(basis.0, basis.1 + offset), value))
    }

    /// 识别仍留在帧槽上的 `m_count`。
    fn find_counter_frame_slot(
        pushes: &[ActivePush],
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> Option<FrameSlot> {
        let mut all_assigns: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    all_assigns.entry(*id).or_default().push((**value).clone());
                }
            }
        }

        let mut common: Option<FrameSlot> = None;
        for push in pushes {
            let block = blocks.get(&push.block_id)?;
            let candidate = Self::try_resolve_counter_slot(
                &push.index_expr,
                Some(block),
                push.index,
                &all_assigns,
                definitions,
                &mut HashSet::new(),
            )?;
            match common {
                None => common = Some(candidate),
                Some(existing) if existing != candidate => return None,
                _ => {}
            }
        }
        let counter_slot = common?;

        // 验证方法内确实存在将 counterSlot 加 1 写回的压栈计数更新。
        for block in &method.blocks {
            for (i, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::StoreIntrinsic {
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                {
                    let view = StoreView {
                        arguments: arguments.clone(),
                        access_width: *access_width,
                    };
                    if let Some((store_slot, stored_value)) =
                        Self::try_direct_frame_store(&view, definitions, None)
                    {
                        if store_slot == counter_slot
                            && Self::is_counter_increment(
                                &stored_value,
                                counter_slot,
                                Some(block),
                                i,
                                &all_assigns,
                                definitions,
                                &mut HashSet::new(),
                            )
                        {
                            return Some(counter_slot);
                        }
                    }
                }
            }
        }
        None
    }

    fn peel_counter_cast(expression: &SemanticExpression) -> SemanticExpression {
        let mut current = expression.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Unary {
                    operator, operand, ..
                } if matches!(
                    operator.as_ref(),
                    "sign_extend"
                        | "zero_extend"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                        | "truncate"
                ) =>
                {
                    current = (**operand).clone();
                }
                _ => return current,
            }
        }
    }

    fn try_resolve_counter_slot(
        expression: &SemanticExpression,
        block: Option<&SemanticBlock>,
        before_index: usize,
        all_assigns: &HashMap<i32, Vec<SemanticExpression>>,
        definitions: &HashMap<i32, SemanticExpression>,
        visited: &mut HashSet<i32>,
    ) -> Option<FrameSlot> {
        let current = Self::peel_counter_cast(expression);
        if let Some(slot) = Self::try_direct_frame_load(&current, definitions, None) {
            return Some(slot);
        }
        let SemanticExpressionKind::Local { id: local_id, .. } = &current.kind else {
            return None;
        };
        if !visited.insert(*local_id) {
            return None;
        }
        if let Some(block) = block {
            for i in (0..before_index.min(block.statements.len())).rev() {
                if let SemanticStatementKind::Assign { target, value } = &block.statements[i].kind {
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: assigned_id, .. } if *assigned_id == *local_id)
                    {
                        return Self::try_resolve_counter_slot(
                            value,
                            Some(block),
                            i,
                            all_assigns,
                            definitions,
                            visited,
                        );
                    }
                }
            }
        }
        let assigns = all_assigns.get(local_id)?;
        if assigns.is_empty() {
            return None;
        }
        let mut found: Option<FrameSlot> = None;
        for rhs in assigns {
            let mut branch_visited = visited.clone();
            let branch_slot = Self::try_resolve_counter_slot(
                rhs,
                None,
                0,
                all_assigns,
                definitions,
                &mut branch_visited,
            )?;
            match found {
                None => found = Some(branch_slot),
                Some(existing) if existing != branch_slot => return None,
                _ => {}
            }
        }
        found
    }

    fn is_counter_increment(
        expression: &SemanticExpression,
        counter_slot: FrameSlot,
        block: Option<&SemanticBlock>,
        before_index: usize,
        all_assigns: &HashMap<i32, Vec<SemanticExpression>>,
        definitions: &HashMap<i32, SemanticExpression>,
        visited: &mut HashSet<i32>,
    ) -> bool {
        let current = Self::peel_counter_cast(expression);
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        {
            if matches!(operator.as_ref(), "+" | "add") {
                if try_int64(right) == Some(1)
                    && Self::try_resolve_counter_slot(
                        left,
                        block,
                        before_index,
                        all_assigns,
                        definitions,
                        &mut HashSet::new(),
                    )
                    .is_some_and(|slot| slot == counter_slot)
                {
                    return true;
                }
                if try_int64(left) == Some(1)
                    && Self::try_resolve_counter_slot(
                        right,
                        block,
                        before_index,
                        all_assigns,
                        definitions,
                        &mut HashSet::new(),
                    )
                    .is_some_and(|slot| slot == counter_slot)
                {
                    return true;
                }
            }
        }
        if let SemanticExpressionKind::Local { id: local_id, .. } = &current.kind {
            if visited.insert(*local_id) {
                if let Some(block) = block {
                    for i in (0..before_index.min(block.statements.len())).rev() {
                        if let SemanticStatementKind::Assign { target, value } =
                            &block.statements[i].kind
                        {
                            if matches!(&target.kind, SemanticExpressionKind::Local { id: assigned_id, .. } if *assigned_id == *local_id)
                            {
                                return Self::is_counter_increment(
                                    value,
                                    counter_slot,
                                    Some(block),
                                    i,
                                    all_assigns,
                                    definitions,
                                    visited,
                                );
                            }
                        }
                    }
                }
                if let Some(assigns) = all_assigns.get(local_id) {
                    for rhs in assigns {
                        let mut branch_visited = visited.clone();
                        if Self::is_counter_increment(
                            rhs,
                            counter_slot,
                            None,
                            0,
                            all_assigns,
                            definitions,
                            &mut branch_visited,
                        ) {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    fn verify_counter_slot_unescaped(
        method: &SemanticMethod,
        counter_slot: FrameSlot,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::StoreIntrinsic {
                arguments,
                access_width,
                ..
            } = &statement.kind
            {
                let view = StoreView {
                    arguments: arguments.clone(),
                    access_width: *access_width,
                };
                let is_own_store = Self::try_direct_frame_store(&view, definitions, None)
                    .is_some_and(|(store_slot, _)| store_slot == counter_slot);
                if !is_own_store {
                    for arg in arguments.iter() {
                        if Self::try_frame_address(arg, definitions) == Some(counter_slot) {
                            return false;
                        }
                    }
                }
            }

            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        structure_return,
                        ..
                    } => {
                        let mut args: Vec<&SemanticExpression> = Vec::new();
                        if let Some(receiver) = receiver {
                            args.push(receiver);
                        }
                        args.extend(arguments.iter());
                        if args.iter().any(|arg| {
                            Self::try_frame_address(arg, definitions) == Some(counter_slot)
                        }) {
                            return false;
                        }
                        if let Some(sret) = structure_return {
                            if Self::try_frame_address(sret, definitions) == Some(counter_slot) {
                                return false;
                            }
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.starts_with("call.") => {
                        if arguments.iter().any(|arg| {
                            Self::try_frame_address(arg, definitions) == Some(counter_slot)
                        }) {
                            return false;
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.as_ref() == "load.compound" => {
                        if arguments.first().is_some_and(|arg| {
                            Self::try_frame_address(arg, definitions) == Some(counter_slot)
                        }) {
                            return false;
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.as_ref() == "load.unknown" => {
                        let is_direct = Self::try_direct_frame_load(&node, definitions, None)
                            .is_some_and(|slot| slot == counter_slot);
                        if !is_direct {
                            if arguments.first().is_some_and(|arg| {
                                Self::try_frame_address(arg, definitions) == Some(counter_slot)
                            }) {
                                return false;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    fn promote_counter_slot(
        method: &SemanticMethod,
        counter_slot: FrameSlot,
        counter_local: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> SemanticMethod {
        let mut rewritten_blocks: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                {
                    let view = StoreView {
                        arguments: arguments.clone(),
                        access_width: *access_width,
                    };
                    if let Some((store_slot, value)) =
                        Self::try_direct_frame_store(&view, definitions, None)
                    {
                        if store_slot == counter_slot {
                            let mapped_value =
                                khymics_core::ir::SemanticExpressionRewrite::expression(
                                    Arc::new(value),
                                    &|expr| {
                                        if Self::try_direct_frame_load(&expr, definitions, None)
                                            .is_some_and(|slot| slot == counter_slot)
                                        {
                                            Arc::new(counter_local.clone())
                                        } else {
                                            expr
                                        }
                                    },
                                    true,
                                );
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(counter_local.clone()),
                                    value: mapped_value,
                                },
                                evidence: statement.evidence.clone(),
                            });
                            changed = true;
                            continue;
                        }
                    }
                }
                let mapped = khymics_core::ir::SemanticExpressionRewrite::statement(
                    statement,
                    &|expr| {
                        if Self::try_direct_frame_load(&expr, definitions, None)
                            .is_some_and(|slot| slot == counter_slot)
                        {
                            Arc::new(counter_local.clone())
                        } else {
                            expr
                        }
                    },
                    true,
                );
                changed |= mapped != *statement;
                statements.push(mapped);
            }
            if changed {
                rewritten_blocks.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        if rewritten_blocks.is_empty() {
            method.clone()
        } else {
            keep_reachable(method, &rewritten_blocks)
        }
    }

    fn record_counter_slot_promotion(
        method: &SemanticMethod,
        counter_slot: FrameSlot,
        counter_local: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
        statement_replacements: &mut HashMap<SemanticStatement, Option<SemanticStatement>>,
        expression_replacements: &mut HashMap<SemanticExpression, SemanticExpression>,
        folded: &mut i32,
    ) {
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::StoreIntrinsic {
                arguments,
                access_width,
                ..
            } = &statement.kind
            {
                let view = StoreView {
                    arguments: arguments.clone(),
                    access_width: *access_width,
                };
                if let Some((store_slot, value)) =
                    Self::try_direct_frame_store(&view, definitions, None)
                {
                    if store_slot == counter_slot {
                        let mapped_value = khymics_core::ir::SemanticExpressionRewrite::expression(
                            Arc::new(value),
                            &|expr| {
                                if Self::try_direct_frame_load(&expr, definitions, None)
                                    .is_some_and(|slot| slot == counter_slot)
                                {
                                    Arc::new(counter_local.clone())
                                } else {
                                    expr
                                }
                            },
                            true,
                        );
                        statement_replacements.insert(
                            statement.clone(),
                            Some(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: Arc::new(counter_local.clone()),
                                    value: mapped_value,
                                },
                                evidence: statement.evidence.clone(),
                            }),
                        );
                        *folded += 1;
                        continue;
                    }
                }
            }
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if Self::try_direct_frame_load(&expr, definitions, None)
                    .is_some_and(|slot| slot == counter_slot)
                {
                    expression_replacements.insert((*expr).clone(), counter_local.clone());
                    *folded += 1;
                }
            }
        }
    }

    fn try_add_constant(expression: &SemanticExpression, local_id: i32) -> Option<i64> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        {
            if matches!(operator.as_ref(), "+" | "add") {
                if matches!(&strip_index_cast(left).kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                {
                    return try_int64(right);
                }
                if matches!(&strip_index_cast(right).kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                {
                    return try_int64(left);
                }
            } else if matches!(operator.as_ref(), "-" | "sub") {
                if matches!(&strip_index_cast(left).kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                {
                    if let Some(sub) = try_int64(right) {
                        return Some(-sub);
                    }
                }
            }
        }
        None
    }

    fn overlaps_stack_range(
        candidate: FrameSlot,
        stack_base: FrameSlot,
        span_bytes: i64,
        stride: i32,
        access_bytes: i32,
    ) -> bool {
        if candidate.0 != stack_base.0 {
            return false;
        }
        let width = if access_bytes > 0 {
            access_bytes as i64
        } else {
            stride as i64
        };
        candidate.1 < stack_base.1 + span_bytes && candidate.1 + width > stack_base.1
    }

    fn is_valid_stack_value(
        value: &SemanticExpression,
        stride: i32,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        if stride == 8 {
            Self::is_caught_value(value, definitions) || Self::is_exception_typed(value)
        } else {
            try_int64(value).is_some()
        }
    }

    fn is_exception_typed(expression: &SemanticExpression) -> bool {
        matches!(&expression.ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if key.name.ends_with("Exception") || key.name.as_ref() == "Exception")
    }

    fn collect_loads_on_slot(
        method: &SemanticMethod,
        slot: FrameSlot,
        stride: i32,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: &HashMap<FrameSlot, FrameSlot>,
    ) -> Vec<SemanticExpression> {
        let mut loads: Vec<SemanticExpression> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expr in SemanticExpressionWalk::all_statement(statement) {
                if !matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
                {
                    continue;
                }
                let indexed = Self::try_indexed_frame_load(&expr, definitions, Some(pointer_table))
                    .is_some_and(|(load_slot, load_stride, _)| {
                        load_slot == slot && load_stride == stride
                    });
                let direct = Self::try_direct_frame_load(&expr, definitions, Some(pointer_table))
                    .is_some_and(|direct_slot| direct_slot == slot);
                if indexed || direct {
                    loads.push((*expr).clone());
                }
            }
        }
        loads
    }

    fn verify_slot_unescaped(
        method: &SemanticMethod,
        slot: FrameSlot,
        stride: i32,
        span_bytes: i64,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: &HashMap<FrameSlot, FrameSlot>,
        loads: &[SemanticExpression],
    ) -> bool {
        let tracked_loads: HashSet<SemanticExpression> = loads.iter().cloned().collect();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::StoreIntrinsic {
                arguments,
                access_width,
                ..
            } = &statement.kind
            {
                let view = StoreView {
                    arguments: arguments.clone(),
                    access_width: *access_width,
                };
                if let Some((store_slot, store_stride, _, _)) =
                    Self::try_indexed_frame_store(&view, definitions, Some(pointer_table))
                {
                    if store_slot == slot && store_stride == stride {
                        // 本栈压栈，继续检查其余语句。
                    } else {
                        // fallthrough 到逃逸检查。
                        if Self::store_escapes_slot(
                            statement,
                            &view,
                            slot,
                            stride,
                            span_bytes,
                            definitions,
                            pointer_table,
                        ) {
                            return false;
                        }
                    }
                } else if let Some((direct_slot, direct_val)) =
                    Self::try_direct_frame_store(&view, definitions, Some(pointer_table))
                {
                    if direct_slot == slot
                        && Self::is_valid_stack_value(&direct_val, stride, definitions)
                    {
                        // 0 号压栈，不是逃逸。
                    } else if Self::store_escapes_slot(
                        statement,
                        &view,
                        slot,
                        stride,
                        span_bytes,
                        definitions,
                        pointer_table,
                    ) {
                        return false;
                    }
                } else if Self::store_escapes_slot(
                    statement,
                    &view,
                    slot,
                    stride,
                    span_bytes,
                    definitions,
                    pointer_table,
                ) {
                    return false;
                }
            }

            for node in SemanticExpressionWalk::all_statement(statement) {
                match &node.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        structure_return,
                        ..
                    } => {
                        let mut args: Vec<&SemanticExpression> = Vec::new();
                        if let Some(receiver) = receiver {
                            args.push(receiver);
                        }
                        args.extend(arguments.iter());
                        if args.iter().any(|arg| {
                            Self::try_frame_address_pt(arg, definitions, Some(pointer_table))
                                .is_some_and(|passed| {
                                    Self::overlaps_stack_range(
                                        passed, slot, span_bytes, stride, stride,
                                    )
                                })
                        }) {
                            return false;
                        }
                        if let Some(sret) = structure_return {
                            if Self::try_frame_address_pt(sret, definitions, Some(pointer_table))
                                .is_some_and(|sret_slot| {
                                    Self::overlaps_stack_range(
                                        sret_slot, slot, span_bytes, stride, stride,
                                    )
                                })
                            {
                                return false;
                            }
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.starts_with("call.") => {
                        if arguments.iter().any(|arg| {
                            Self::try_frame_address_pt(arg, definitions, Some(pointer_table))
                                .is_some_and(|passed| {
                                    Self::overlaps_stack_range(
                                        passed, slot, span_bytes, stride, stride,
                                    )
                                })
                        }) {
                            return false;
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && !tracked_loads.contains(&node) =>
                    {
                        if Self::try_direct_frame_load(&node, definitions, Some(pointer_table))
                            .is_some_and(|other_slot| {
                                Self::overlaps_stack_range(
                                    other_slot,
                                    slot,
                                    span_bytes,
                                    stride,
                                    *access_width,
                                )
                            })
                        {
                            return false;
                        }
                        if arguments.first().is_some_and(|arg| {
                            Self::try_frame_address_pt(arg, definitions, Some(pointer_table))
                                .is_some_and(|base| {
                                    Self::overlaps_stack_range(
                                        base,
                                        slot,
                                        span_bytes,
                                        stride,
                                        *access_width,
                                    )
                                })
                        }) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    fn store_escapes_slot(
        statement: &SemanticStatement,
        view: &StoreView,
        slot: FrameSlot,
        stride: i32,
        span_bytes: i64,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: &HashMap<FrameSlot, FrameSlot>,
    ) -> bool {
        // 只读帧指针表把 S 写入 ptrSlot（ptrSlot 自身未逃逸且只用于间接定位 S）：允许。
        if let Some((ptr_dest, ptr_val)) = Self::try_direct_frame_store(view, definitions, None) {
            if pointer_table
                .get(&ptr_dest)
                .is_some_and(|mapped| *mapped == slot)
                && Self::try_frame_address(&ptr_val, definitions) == Some(slot)
            {
                return false;
            }
        }
        // 任意其它写到槽区间（或把 S 区间内地址当值存走）均视作逃逸/重叠别名。
        if let Some((other_dest, _)) =
            Self::try_direct_frame_store(view, definitions, Some(pointer_table))
        {
            if Self::overlaps_stack_range(other_dest, slot, span_bytes, stride, view.access_width) {
                return true;
            }
        }
        let _ = statement;
        view.arguments.iter().any(|arg| {
            Self::try_frame_address_pt(arg, definitions, Some(pointer_table)).is_some_and(|other| {
                Self::overlaps_stack_range(other, slot, span_bytes, stride, stride)
            })
        })
    }

    fn solve_active_exception_stack(
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        slot: FrameSlot,
        stride: i32,
        counter_local: i32,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: &HashMap<FrameSlot, FrameSlot>,
        push_values: &HashMap<SemanticStatement, (SemanticExpression, Option<SemanticStatement>)>,
        loads_on_slot: &[SemanticExpression],
    ) -> (bool, HashMap<SemanticExpression, SemanticExpression>) {
        let mut resolved_loads: HashMap<SemanticExpression, SemanticExpression> = HashMap::new();
        let mut entry_states: HashMap<i32, ActiveStackState> = HashMap::new();
        let mut entry = ActiveStackState::default();
        entry.counter_value = Some(0);
        entry.local_rel.insert(counter_local, 0);
        entry_states.insert(method.entry_block_id, entry);

        let mut worklist: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
        let mut queued: HashSet<i32> = HashSet::from([method.entry_block_id]);
        worklist.push_back(method.entry_block_id);

        let mut load_results: HashMap<SemanticExpression, (bool, Option<SemanticExpression>)> =
            HashMap::new();
        let mut iterations = 0usize;
        let limit = std::cmp::max(256, method.blocks.len() * 16);

        fn propagate(
            target: i32,
            outgoing: &ActiveStackState,
            entry_states: &mut HashMap<i32, ActiveStackState>,
            queued: &mut HashSet<i32>,
            worklist: &mut std::collections::VecDeque<i32>,
        ) {
            match entry_states.get_mut(&target) {
                None => {
                    entry_states.insert(target, outgoing.clone());
                    if queued.insert(target) {
                        worklist.push_back(target);
                    }
                }
                Some(existing) => {
                    if existing.merge_from(outgoing) && queued.insert(target) {
                        worklist.push_back(target);
                    }
                }
            }
        }

        while !worklist.is_empty() && iterations < limit {
            iterations += 1;
            let block_id = worklist.pop_front().expect("non-empty checked");
            queued.remove(&block_id);
            let Some(block) = blocks.get(&block_id).cloned() else {
                continue;
            };
            let mut state = entry_states[&block_id].clone();
            state.local_rel.insert(counter_local, 0);

            for statement in block.statements.iter() {
                // 异常边可能在语句执行过程中触发：将当前状态传播给异常后继。
                for exc in block.exception_successors.iter() {
                    propagate(*exc, &state, &mut entry_states, &mut queued, &mut worklist);
                }

                // 先求值语句里的读。
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if !matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
                    {
                        continue;
                    }
                    let rel: Option<i32> = if let Some((load_slot, load_stride, load_index)) =
                        Self::try_indexed_frame_load(&node, definitions, Some(pointer_table))
                    {
                        if load_slot == slot && load_stride == stride {
                            Self::try_eval_relative(&load_index, &state)
                        } else {
                            None
                        }
                    } else if Self::try_direct_frame_load(&node, definitions, Some(pointer_table))
                        .is_some_and(|direct_slot| direct_slot == slot)
                    {
                        state.counter_value.map(|cv| -cv)
                    } else {
                        None
                    };
                    let is_tracked = load_results.contains_key(&node)
                        || (Self::try_indexed_frame_load(&node, definitions, Some(pointer_table))
                            .is_some_and(|(load_slot, load_stride, _)| {
                                load_slot == slot && load_stride == stride
                            }))
                        || Self::try_direct_frame_load(&node, definitions, Some(pointer_table))
                            .is_some_and(|direct_slot| direct_slot == slot);
                    if is_tracked {
                        let found: Option<SemanticExpression> =
                            rel.and_then(|r| state.slots.get(&r).cloned().flatten());
                        match load_results.get(&node) {
                            None => {
                                load_results.insert((*node).clone(), (found.is_none(), found));
                            }
                            Some((prev_conflict, prev_value)) => {
                                let conflict = found.is_none()
                                    || *prev_conflict
                                    || prev_value.is_none()
                                    || !super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                        &Arc::new(
                                            prev_value
                                                .as_ref()
                                                .expect("previous value when not conflict")
                                                .clone(),
                                        ),
                                        &Arc::new(found.as_ref().expect("found checked above").clone()),
                                    );
                                if conflict {
                                    load_results.insert((*node).clone(), (true, None));
                                }
                            }
                        }
                    }
                }

                // 再应用语句对栈或计数器的更新。
                let mut applied_push = false;
                if let SemanticStatementKind::StoreIntrinsic {
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                {
                    let view = StoreView {
                        arguments: arguments.clone(),
                        access_width: *access_width,
                    };
                    if let Some(pushed) = push_values.get(statement) {
                        applied_push = true;
                        if let Some((store_slot, store_stride, _, store_index)) =
                            Self::try_indexed_frame_store_full(
                                &view,
                                definitions,
                                Some(pointer_table),
                            )
                        {
                            if store_slot == slot && store_stride == stride {
                                match Self::try_eval_relative(&store_index, &state) {
                                    Some(rel) => {
                                        state.slots.insert(rel, Some(pushed.0.clone()));
                                    }
                                    None => {
                                        state.slots.clear();
                                    }
                                }
                            }
                        } else if let Some((direct_slot, _)) =
                            Self::try_direct_frame_store(&view, definitions, Some(pointer_table))
                        {
                            if direct_slot == slot {
                                // 常量折叠的下标 0 压栈。
                                match state.counter_value {
                                    Some(cv) => {
                                        state.slots.insert(-cv, Some(pushed.0.clone()));
                                    }
                                    None => {
                                        state.slots.clear();
                                    }
                                }
                            }
                        }
                    } else if let Some((other_slot, _)) =
                        Self::try_direct_frame_store(&view, definitions, Some(pointer_table))
                    {
                        if Self::overlaps_stack_range(
                            other_slot,
                            slot,
                            stride as i64,
                            stride,
                            view.access_width,
                        ) {
                            state.slots.clear();
                        }
                    }
                }
                let _ = applied_push;

                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                        if *target_id == counter_local {
                            if let Some(delta) = Self::try_eval_relative(value, &state) {
                                state.shift_counter(delta);
                                state.local_rel.insert(counter_local, 0);
                            } else if let Some(const_counter) = try_int64(value) {
                                if (i32::MIN as i64..=i32::MAX as i64).contains(&const_counter) {
                                    let next_cv = const_counter as i32;
                                    match state.counter_value {
                                        Some(prev_cv) => {
                                            let shift_delta = next_cv.wrapping_sub(prev_cv);
                                            state.shift_counter(shift_delta);
                                        }
                                        None => {
                                            state.slots.clear();
                                            state.local_rel.clear();
                                        }
                                    }
                                    state.counter_value = Some(next_cv);
                                    state.local_rel.insert(counter_local, 0);
                                } else {
                                    state.slots.clear();
                                    state.local_rel.clear();
                                    state.counter_value = None;
                                    state.local_rel.insert(counter_local, 0);
                                }
                            } else {
                                state.slots.clear();
                                state.local_rel.clear();
                                state.counter_value = None;
                                state.local_rel.insert(counter_local, 0);
                            }
                        } else if let Some(rel) = Self::try_eval_relative(value, &state) {
                            state.local_rel.insert(*target_id, rel);
                        } else {
                            state.local_rel.remove(target_id);
                        }
                    }
                }
            }

            for successor in statement_successors(&block) {
                propagate(
                    successor,
                    &state,
                    &mut entry_states,
                    &mut queued,
                    &mut worklist,
                );
            }
        }

        if iterations >= limit {
            return (false, resolved_loads);
        }

        for load in loads_on_slot {
            if let Some((false, Some(value))) = load_results.get(load) {
                resolved_loads.insert(load.clone(), value.clone());
            }
        }
        let all_resolved = resolved_loads.len() == loads_on_slot.len();
        (all_resolved, resolved_loads)
    }

    fn try_eval_relative(expression: &SemanticExpression, state: &ActiveStackState) -> Option<i32> {
        try_eval_relative_state(expression, state, 0)
    }

    fn try_indexed_frame_store_full(
        store: &StoreView,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: Option<&HashMap<FrameSlot, FrameSlot>>,
    ) -> Option<(FrameSlot, i32, SemanticExpression, SemanticExpression)> {
        Self::try_indexed_frame_store(store, definitions, pointer_table)
    }

    fn try_frame_address_pt(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: Option<&HashMap<FrameSlot, FrameSlot>>,
    ) -> Option<FrameSlot> {
        if let Some(table) = pointer_table {
            if !table.is_empty() {
                if let Some(slot) =
                    Self::try_resolve_via_pointer_table(expression, definitions, table)
                {
                    return Some(slot);
                }
            }
        }
        Self::try_frame_address(expression, definitions)
    }

    fn try_resolve_via_pointer_table(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
        pointer_table: &HashMap<FrameSlot, FrameSlot>,
    ) -> Option<FrameSlot> {
        let mut current = expression.clone();
        let mut extra: i64 = 0;
        for _ in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => match definitions.get(id) {
                    Some(defined) => {
                        current = defined.clone();
                        continue;
                    }
                    None => break,
                },
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                    ..
                } if matches!(operator.as_ref(), "+" | "add") => {
                    if let Some(r_const) = try_int64(right) {
                        extra += r_const;
                        current = (**left).clone();
                        continue;
                    }
                    if let Some(l_const) = try_int64(left) {
                        extra += l_const;
                        current = (**right).clone();
                        continue;
                    }
                    break;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                    ..
                } if matches!(operator.as_ref(), "-" | "sub") => {
                    if let Some(sub_const) = try_int64(right) {
                        extra -= sub_const;
                        current = (**left).clone();
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
        let ptr_slot = Self::try_direct_frame_load(&current, definitions, None)?;
        let target_slot = pointer_table.get(&ptr_slot)?;
        Some(FrameSlot(target_slot.0, target_slot.1 + extra))
    }
}

/// C# 的 `(slots, stride)` 键中的单个压栈记录（活动异常栈用）。
#[derive(Clone, Debug)]
struct ActivePush {
    block_id: i32,
    index: usize,
    store: SemanticStatement,
    value: SemanticExpression,
    index_expr: SemanticExpression,
}

fn strip_index_cast(expression: &SemanticExpression) -> SemanticExpression {
    let mut current = expression.clone();
    loop {
        match &current.kind {
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "sign_extend" | "zero_extend" | "int_convert" | "uint_convert"
            ) =>
            {
                current = (**operand).clone();
            }
            _ => return current,
        }
    }
}

fn try_eval_relative_state(
    expression: &SemanticExpression,
    state: &ActiveStackState,
    depth: usize,
) -> Option<i32> {
    if depth >= 32 {
        return None;
    }
    let current = strip_index_cast(expression);
    match &current.kind {
        SemanticExpressionKind::Local { id, .. } => state.local_rel.get(id).copied(),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if matches!(operator.as_ref(), "+" | "add") => {
            if let Some(left_rel) = try_eval_relative_state(left, state, depth + 1) {
                if let Some(right_const) = try_int64(right) {
                    if (i32::MIN as i64..=i32::MAX as i64).contains(&right_const) {
                        return left_rel.checked_add(right_const as i32);
                    }
                }
            }
            if let Some(right_rel) = try_eval_relative_state(right, state, depth + 1) {
                if let Some(left_const) = try_int64(left) {
                    if (i32::MIN as i64..=i32::MAX as i64).contains(&left_const) {
                        return right_rel.checked_add(left_const as i32);
                    }
                }
            }
            None
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } if matches!(operator.as_ref(), "-" | "sub") => {
            let sub_rel = try_eval_relative_state(left, state, depth + 1)?;
            let sub_const = try_int64(right)?;
            if (i32::MIN as i64..=i32::MAX as i64).contains(&sub_const) {
                sub_rel.checked_sub(sub_const as i32)
            } else {
                None
            }
        }
        _ => None,
    }
}

// C# 里这些是 CxxLandingPadFolding 的私有静态；Rust 版为文件内自由函数复用而
// 在 impl 上另开 pub 包装（仅本 crate 内可见）。
impl CxxLandingPadFolding {
    pub(crate) fn is_selector_statement_pub(statement: &SemanticStatement) -> bool {
        Self::is_selector_statement(statement)
    }
    pub(crate) fn is_dispose_statement_pub(statement: &SemanticStatement) -> bool {
        Self::is_dispose_statement(statement)
    }
    pub(crate) fn is_personality_only_argument_pub(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        Self::is_personality_only_argument(expression, definitions)
    }
    pub(crate) fn is_frame_load_pub(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        Self::is_frame_load(expression, definitions)
    }
    pub(crate) fn is_caught_value_pub(
        expression: &SemanticExpression,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        Self::is_caught_value(expression, definitions)
    }
    pub(crate) fn is_unknown_call_pub(expression: &SemanticExpression) -> bool {
        Self::is_unknown_call(expression)
    }
}
