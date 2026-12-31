//! Port of `Khymics.Decompiler/Structuring/ForLoopResugaringPass.cs` (4164 lines):
//! 把 `while` / `do-while`（含各种旋转 / LLVM 形状）收成 `for` 的 resugaring 趟。
//!
//! C# 类声明为 `public sealed class ForLoopResugaringPass : IStructuredResugaringPass`
//! （line 7），不带 `IControlFlowRewrite` 标记，故 Rust 只实现
//! `IStructuredResugaringPass`。C# 的实例字段（tryDepth / bodyCounts / nextLocal /
//! liveness）挂在 `Rewrite` 里新建的「run」实例上；Rust 侧对应私有 `Runner`
//! （`try_depth` 以普通字段在 `&mut self` 递归里增减）。
//!
//! 移植范围（按 C# 顺序）：`Rewrite`、`RewriteBlock`、`TryCallBoundFor`、
//! `UndoTripCount`、`TripBound`、`RewriteNested`、`RewriteUsing`、`RewriteTry`、
//! `RewriteWhile`、`RewriteDoWhile`、`RewriteJoinIncrement` / `TryJoinIncrement`、
//! `TempOnlyUsedAsJoin`、`NestedLoopWrites`、`JoinReach` 一族、`RewriteJoinStatement`、
//! `IsLocal` / `IsPlaceholder` / `TryUnitAdd` / `IsOne` / `IsConstantInteger`、
//! `Peel` / `ConstantFits`、`RewriteTrailingBreak`（至 C# line 1098）。
//! 其后：`TryCreateFor`（1100）起至类尾的成员已全部按 C# 1:1 移植（含
//! `TryCountdownFor` / `TryShadowCountdownFor` / `TryCreateAffineDerivedFor`、
//! 两处 `SinkInduction`、`RefineFor`、`TryUnwrapGuardedFor`、`EntryHolds`、
//! `FactsProveEntry`，以及 `IntegerIntervals` 的私有移植）。桩区成员之后附已移植段依赖的下层小helper
//! 的忠实实现（C# 中位于 1800 行后）：`IsTrailingBoundReload`、`IsInvariantCount`、
//! `TryAsBoundAtLeast` 一族、`IsDroppableInit`、`IsArithmetic`、`WrittenLocals`、
//! `AssignedLocals`、`IsPureBound` / `IsPure`、`HeadLabels`、`JumpsToAny`、
//! `ContainsContinue`、`UsesLocal`、`Writes`、`Substitute`、`TryInteger` 对应面。
//!
//! NOTE(port): `StructuredLiveness<'a>` 按引用索引原树；C# 的 origins 表按引用
//! 相等记「摊平后单句」的来源，Rust 语句是值类型，此处按值相等回退查找来源
//! （`StructuredLiveness::positions_of` 本身即按值相等回退、偏保守），重复句
//! 取首次命中。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionRewrite, SemanticExpressionWalk, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::known_pure_calls::KnownPureCalls;
use crate::semantics::semantic_constants::SemanticConstants;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_blocks::StructuredBlocks;
use super::structured_continuation::StructuredContinuation;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_labels::StructuredLabels;
use super::structured_liveness::StructuredLiveness;
use super::structured_local_numbering::StructuredLocalNumbering;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `ForLoopResugaringPass`（public sealed，`IStructuredResugaringPass`）。
pub struct ForLoopResugaringPass;

/// C# 私有 record `EntryGuard(Condition, Preceding, Outer)`（line 26）。
#[derive(Clone, Debug)]
#[allow(dead_code)] // 字段在桩区成员落地前未读（续作波次）
struct EntryGuard {
    condition: Arc<SemanticExpression>,
    preceding: Vec<StructuredStatement>,
    outer: Option<Box<EntryGuard>>,
}

/// C# `Rewrite` 里新建的 run 实例：tryDepth / bodyCounts / nextLocal / liveness。
struct Runner<'a> {
    /// 正在改写的语句外面套着几层 try（剥 continue 前的步进拷贝时用）。
    try_depth: i32,
    /// 整个方法体（改写之前）里每个局部出现的次数。
    body_counts: IndexMap<i32, i32>,
    /// 新造局部（倒数循环收回 for 时的计数）的下一个编号。
    next_local: i32,
    /// 整个方法体（改写之前）上的活跃性。
    liveness: Option<StructuredLiveness<'a>>,
}

impl IStructuredResugaringPass for ForLoopResugaringPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let counts = StructuredExpressionWalk::count_locals(&body);
        let next_local = StructuredLocalNumbering::next_outer_id(counts.keys().copied());
        let liveness = StructuredLiveness::new(&body);
        let mut run = Runner {
            try_depth: 0,
            body_counts: counts,
            next_local,
            liveness: Some(liveness),
        };
        Box::new(run.rewrite_block(&body, None))
    }
}

impl<'a> Runner<'a> {
    /// C# `RewriteBlock`（lines 45-229）。
    fn rewrite_block(
        &mut self,
        block: &StructuredStatement,
        guard: Option<&EntryGuard>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            // C# 形参恒为 Block；非 Block 按原样返回。
            return block.clone();
        };
        let statements: Vec<StructuredStatement> = statements.iter().cloned().collect();

        // 改写、摊平后的语句 → 树里原来那条语句（活跃性按原树的位置问）。
        let mut origins: Vec<(StructuredStatement, StructuredStatement)> = Vec::new();
        let mut flattened: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for at in 0..statements.len() {
            let rewritten = self.rewrite_nested(&statements[at], &statements, at, guard);
            let pieces_block =
                StructuredBlocks::flatten(&StructuredStatementFactory::block([rewritten]));
            let pieces: Vec<StructuredStatement> =
                block_statements(&pieces_block).iter().cloned().collect();
            if pieces.len() == 1 {
                origins.push((pieces[0].clone(), statements[at].clone()));
            }
            flattened.extend(pieces);
        }

        let mut nested = flattened;
        let mut result: Vec<StructuredStatement> = Vec::new();
        for index in 0..nested.len() {
            // 循环紧前面的标签被体里的 goto 跳回：体末尾那条就是 while 的回边（与落到体尾等价），删掉；
            // 体中间还有跳回去的，那是跳过步进 / 重新初始化的转移，收成 for 会改掉它的语义，这条循环不动。
            let heads = head_labels(&result);
            if !heads.is_empty()
                && matches!(
                    nested[index],
                    StructuredStatement::While { .. } | StructuredStatement::DoWhile { .. }
                )
            {
                if let StructuredStatement::While {
                    condition,
                    body,
                    evidence,
                } = &nested[index]
                    && let Some(StructuredStatement::Goto { target_label, .. }) =
                        block_statements(body).last()
                    && heads.contains(&**target_label)
                {
                    let headed_body_len = block_statements(body).len();
                    let headed = StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(StructuredStatementFactory::block(
                            block_statements(body)[..headed_body_len - 1]
                                .iter()
                                .cloned(),
                        )),
                        evidence: evidence.clone(),
                    };
                    // 去掉回边之后再按 while 重整一次（步进下沉之前被那条 goto 挡着）。
                    nested[index] = self.rewrite_while(headed, None);
                }

                if jumps_to_any(&nested[index], &heads) {
                    result.push(nested[index].clone());
                    continue;
                }

                // 标签只能从它所在的块（及其内层）跳进来：整块里再没人跳它，就是个空标签，删掉免得挡住初值。
                for head in &heads {
                    let single: HashSet<String> = HashSet::from([head.clone()]);
                    if !result.iter().any(|s| jumps_to_any(s, &single))
                        && !nested.iter().any(|s| jumps_to_any(s, &single))
                    {
                        result.retain(|s| {
                            !matches!(s, StructuredStatement::Label { name, .. } if &**name == head.as_str())
                        });
                    }
                }
            }

            // NOTE(port): following 在头部块改写 nested[index] 之后才借用（原 C# 为普通切片引用）。
            let following: &[StructuredStatement] = &nested[index + 1..];

            // ARM64 il2cpp (Unity 2020–6000) sometimes keeps the native
            // induction value in a wide register and materialises the actual
            // array index at the top of a ``while (true)``:
            //
            //     i = base - C;
            //     if ((int)i >= bound) break;
            //     ...;
            //     base++;
            //
            // This is the same counted loop as ``for (i = 0; i < bound;
            // i++)`` when the reaching definition of base is C.  Recognise
            // the shape before the ordinary loop matcher (which quite
            // correctly refuses it because the condition mentions the
            // derived local rather than base).  The proof below is deliberately
            // conservative: base must be a constant reaching definition and
            // the body may not observe or mutate it anywhere else.
            if let Some((
                affine,
                affine_initializer_index,
                affine_base_initializer_index,
                affine_keep_initializer,
            )) = try_create_affine_derived_for(&result, &nested[index], following)
            {
                // Remove the native bias assignment independently of the
                // source index declaration.  The latter may need to remain
                // visible after the loop; base is proven dead once the
                // affine lowering is folded.
                let mut removals: Vec<i32> =
                    vec![affine_initializer_index, affine_base_initializer_index];
                removals.retain(|v| *v >= 0);
                removals.sort_unstable();
                removals.dedup();
                removals.reverse();
                for remove in removals {
                    if remove == affine_initializer_index && affine_keep_initializer {
                        continue;
                    }
                    result.remove(remove as usize);
                }
                let refined = self.refine_for(affine, &result, following, None);
                result.push(refined);
                continue;
            }

            // 计数在体里用不到的倒数（c = 4; do { 体; c--; } while (c != 0)）先认：一般的收法会写成 for (c = 4; c != 0; c--)，
            // 体里用不到计数时源码的写法是 for (int i = 0; i < 4; i++)（TrackTerrainLine 给四个顶点各加一条法线）。
            if let Some((countdown, counter_index)) =
                self.try_countdown_for(&result, &nested[index], following, guard)
            {
                result.remove(counter_index);
                result.push(countdown);
                continue;
            }

            if let Some((loop_stmt, initializer_index, keep_initializer)) =
                self.try_create_for(&result, &nested[index], following)
            {
                let mut preceding = result.clone();
                if !keep_initializer && initializer_index >= 0 {
                    preceding.remove(initializer_index as usize);
                }
                let origin: Option<StructuredStatement> = origins
                    .iter()
                    .find(|(piece, _)| piece == &nested[index])
                    .map(|(_, original)| original.clone());
                let refined = match (&origin, &self.liveness) {
                    (Some(site), Some(live)) => {
                        let live_after = |id: i32| live.live_after(site, id);
                        self.refine_for(loop_stmt, &preceding, following, Some(&live_after))
                    }
                    _ => self.refine_for(loop_stmt, &preceding, following, None),
                };
                // do-while 至少跑一轮，for 先测条件：首轮条件证得出成立（初值代进去就是真，或外面的守卫就是它）才换。
                if !matches!(nested[index], StructuredStatement::DoWhile { .. })
                    || entry_holds(&refined)
                    || facts_prove_entry(guard, &result, &refined)
                {
                    result.clear();
                    result.extend(preceding);
                    let undone = self.undo_trip_count(&mut result, refined);
                    result.push(undone);
                    continue;
                }
            }

            if let Some(reversed) = self.try_shadow_countdown_for(&result, &nested[index], guard) {
                result.push(reversed);
                continue;
            }

            if let Some(call_bound) = self.try_call_bound_for(&nested[index]) {
                result.extend(call_bound);
                continue;
            }

            if let Some((unwrapped, lifted_prefix, dead_bound_index)) =
                self.try_unwrap_guarded_for(&result, &nested[index], following, guard)
            {
                if dead_bound_index >= 0 {
                    result.remove(dead_bound_index as usize);
                }
                result.extend(lifted_prefix);
                let refined = self.refine_for(unwrapped, &result, following, None);
                result.push(refined);
                continue;
            }

            if let StructuredStatement::For { .. } = nested[index] {
                let existing = nested[index].clone();
                let refined = self.refine_for(existing, &result, following, None);
                let undone = self.undo_trip_count(&mut result, refined);
                result.push(undone);
            } else {
                result.push(nested[index].clone());
            }
        }

        StructuredStatementFactory::block(result)
    }

    /// C# `TryCallBoundFor`（lines 239-353）：上界是一次调用的计数循环
    /// （<c>for (int i = 0; i &lt; tm.childCount; i++)</c>）。
    fn try_call_bound_for(
        &self,
        statement: &StructuredStatement,
    ) -> Option<Vec<StructuredStatement>> {
        let StructuredStatement::If {
            condition: guard_condition,
            then,
            otherwise,
            evidence: guard_evidence,
        } = statement
        else {
            return None;
        };
        if otherwise.is_some() {
            return None;
        }
        let then_stmts: Vec<StructuredStatement> = block_statements(then).iter().cloned().collect();
        if then_stmts.is_empty() {
            return None;
        }
        let StructuredStatement::DoWhile {
            body: loop_body,
            condition: loop_condition,
            evidence: loop_evidence,
        } = then_stmts.last().unwrap()
        else {
            return None;
        };
        let SemanticExpressionKind::Binary {
            operator: exit_op,
            left: exit_left,
            right: exit_right,
        } = &loop_condition.kind
        else {
            return None;
        };
        if exit_op.as_ref() != "<" {
            return None;
        }
        let counter_id = local_id(exit_left.as_ref())?;
        let bound_id = local_id(exit_right.as_ref())?;
        if is_unsigned(loop_condition.as_ref()) {
            return None;
        }
        if self.body_counts.get(&bound_id).copied().unwrap_or(0) != 2 {
            return None;
        }

        let body_stmts: Vec<StructuredStatement> =
            block_statements(loop_body).iter().cloned().collect();
        let last = StructuredContinuation::previous_visible(&body_stmts, body_stmts.len() as i32);
        let before = if last <= 0 {
            -1
        } else {
            StructuredContinuation::previous_visible(&body_stmts, last)
        };
        if before < 0 {
            return None;
        }

        let mut reload: Option<Arc<SemanticExpression>> = None;
        let mut step: Option<SemanticStatement> = None;
        for at in [before, last] {
            let Some((assign_stmt, target, value)) = semantic_assign(&body_stmts[at as usize])
            else {
                return None;
            };
            let Some(target_id) = local_id(target.as_ref()) else {
                return None;
            };
            if target_id == bound_id {
                reload = Some(value.clone());
            } else if target_id == counter_id
                && let Some(increment) = peel_binary(&peel(value.as_ref()), "+")
            {
                let left_ok = local_id(&peel(increment.0.as_ref()))
                    .is_some_and(|left| left == counter_id)
                    && is_integer(&peel(increment.1.as_ref()), 1);
                let right_ok = local_id(&peel(increment.1.as_ref()))
                    .is_some_and(|right| right == counter_id)
                    && is_integer(&peel(increment.0.as_ref()), 1);
                if left_ok || right_ok {
                    step = Some(assign_stmt.clone());
                }
            }
            let _ = assign_stmt;
        }

        let remaining: Vec<StructuredStatement> = body_stmts
            .iter()
            .enumerate()
            .filter(|(at, _)| *at as i32 != before && *at as i32 != last)
            .map(|(_, item)| item.clone())
            .collect();
        let reload = reload?;
        let step = step?;
        if contains_continue(&remaining)
            || remaining
                .iter()
                .any(|item| writes_stmt(item, counter_id) || uses_local_stmt(item, bound_id))
        {
            return None;
        }

        // 守卫与循环之间：只有寄存器赋值，其中有 i 的常数初值，都不写那个式子读的局部。
        let mut prefix: Vec<StructuredStatement> =
            then_stmts[..then_stmts.len() - 1].iter().cloned().collect();
        let init_index = prefix.iter().rposition(|item| {
            matches!(semantic_assign(item), Some((_, target, value))
                if local_id(target.as_ref()) == Some(counter_id)
                    && matches!(value.kind, SemanticExpressionKind::Constant { .. }))
        });
        let read_by_reload: HashSet<i32> = SemanticExpressionWalk::all(Some(&reload))
            .iter()
            .filter_map(|node| local_id(node.as_ref()))
            .collect();
        let init_index = init_index?;
        let initializer_stmt = {
            let (_, _, value) = semantic_assign(&prefix[init_index]).unwrap();
            match &value.kind {
                SemanticExpressionKind::Constant { value: raw, .. } => {
                    let start = try_integer_value(raw)?;
                    if start == i64::MAX {
                        return None;
                    }
                    start
                }
                _ => return None,
            }
        };
        let start = initializer_stmt;
        let initializer = semantic_assign(&prefix[init_index]).unwrap().0.clone();
        if prefix.iter().any(|item| {
            !matches!(semantic_assign(item), Some((_, target, value))
                if local_id(target.as_ref()).is_some()
                    && is_arithmetic(value.as_ref()))
                || read_by_reload.iter().any(|id| writes_stmt(item, *id))
        }) {
            return None;
        }

        // 守卫的最后一项（短路求值里紧挨着进循环的那一项）就是首轮测试。
        let (rest, test): (Option<Arc<SemanticExpression>>, Arc<SemanticExpression>) =
            match &guard_condition.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "&&" => (Some(left.clone()), right.clone()),
                _ => (None, guard_condition.clone()),
            };
        let SemanticExpressionKind::Binary { .. } = &test.kind else {
            return None;
        };
        if is_unsigned(test.as_ref()) {
            return None;
        }
        let (tested, at_least) = try_as_bound_at_least(test.as_ref())?;
        if at_least != start.checked_add(1).unwrap_or(i64::MAX)
            || !StructuralEquality::equal_expression(&peel(&tested), &peel(reload.as_ref()))
        {
            return None;
        }

        prefix.remove(init_index);
        let mut condition = (**loop_condition).clone();
        if let SemanticExpressionKind::Binary { right, .. } = &mut condition.kind {
            *right = reload.clone();
        }
        let counted = StructuredStatement::For {
            initializer,
            condition: Arc::new(condition),
            iterator: step,
            body: Box::new(StructuredStatementFactory::block(remaining)),
            evidence: loop_evidence.clone(),
            extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
            extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
        };
        if let Some(rest) = rest {
            return Some(vec![StructuredStatement::If {
                condition: rest,
                then: Box::new(StructuredStatementFactory::block(
                    prefix.into_iter().chain([counted]),
                )),
                otherwise: None,
                evidence: guard_evidence.clone(),
            }]);
        }

        // 守卫整个拆掉：i 只在这条 if 里出现，初值都能抬出去。
        if self.body_counts.get(&counter_id).copied().unwrap_or(0)
            != StructuredExpressionWalk::count_locals(statement)
                .get(&counter_id)
                .copied()
                .unwrap_or(0)
            || !prefix
                .iter()
                .all(|item| self.is_droppable_init(item, &counted))
        {
            return None;
        }

        prefix.push(counted);
        Some(prefix)
    }

    /// C# `UndoTripCount`（lines 362-416）：LLVM 的出口改写（LFTR）把
    /// <c>for (i = c0; i &lt; B; i++)</c> 的出口换成与行程数比时写回 <c>i &lt; B</c>。
    fn undo_trip_count(
        &self,
        preceding: &mut Vec<StructuredStatement>,
        loop_stmt: StructuredStatement,
    ) -> StructuredStatement {
        if !matches!(loop_stmt, StructuredStatement::For { .. }) {
            return loop_stmt;
        }
        let StructuredStatement::For {
            initializer,
            condition,
            iterator,
            ..
        } = &loop_stmt
        else {
            unreachable!("matches 已确认 For")
        };
        let Some((_, iterator_target, initial)) = semantic_assign_stmt(initializer) else {
            return loop_stmt;
        };
        let iterator_id = match local_id(iterator_target.as_ref()) {
            Some(id) => id,
            None => return loop_stmt,
        };
        let peeled_initial = peel(initial.as_ref());
        let SemanticExpressionKind::Constant {
            value: start_value, ..
        } = &peeled_initial.kind
        else {
            return loop_stmt;
        };
        let Some(start) = try_integer_value(start_value) else {
            return loop_stmt;
        };
        let peeled_condition = peel(condition.as_ref());
        let SemanticExpressionKind::Binary {
            operator: exit_op,
            left: exit_left,
            right: exit_right,
        } = &peeled_condition.kind
        else {
            return loop_stmt;
        };
        if exit_op.as_ref() != "!=" {
            return loop_stmt;
        }
        let exit_ty = peeled_condition.ty.clone();
        let exit_evidence = peeled_condition.evidence.clone();
        let Some((_, _, iterator_value)) = semantic_assign_stmt(iterator) else {
            return loop_stmt;
        };
        let Some(step) = peel_binary(&peel(iterator_value.as_ref()), "+") else {
            return loop_stmt;
        };
        let unit = (local_id(&peel(step.0.as_ref())) == Some(iterator_id)
            && is_integer(&peel(step.1.as_ref()), 1))
            || (local_id(&peel(step.1.as_ref())) == Some(iterator_id)
                && is_integer(&peel(step.0.as_ref()), 1));
        if !unit || writes_stmt(loop_body_of(&loop_stmt), iterator_id) {
            return loop_stmt;
        }

        let (counter, trip_count) = if local_id(&peel(exit_left.as_ref())) == Some(iterator_id) {
            (exit_left.clone(), exit_right.clone())
        } else {
            (exit_right.clone(), exit_left.clone())
        };
        if local_id(&peel(counter.as_ref())) != Some(iterator_id) {
            return loop_stmt;
        }

        if let Some(inlined) = trip_bound(&peel(trip_count.as_ref()), start, &loop_stmt) {
            return with_for_condition(
                &loop_stmt,
                binary_expr("<", counter, inlined, exit_ty, exit_evidence),
            );
        }

        // 上界是常数（`for (i = 0; i != 3; i++)`）：从不大于它的起点每次 +1，走到它就停，与 `i < 3` 一样。
        let peeled_trip = peel(trip_count.as_ref());
        if let SemanticExpressionKind::Constant {
            value: limit_value, ..
        } = &peeled_trip.kind
            && let Some(limit) = try_integer_value(limit_value)
            && start <= limit
        {
            return with_for_condition(
                &loop_stmt,
                binary_expr("<", counter, trip_count, exit_ty, exit_evidence),
            );
        }

        let Some(trip_id) = local_id(&peeled_trip) else {
            return loop_stmt;
        };
        if self.body_counts.get(&trip_id).copied().unwrap_or(0) != 2 {
            return loop_stmt;
        }

        let Some(at) = preceding.iter().rposition(|statement| {
            matches!(semantic_assign(statement), Some((_, target, _))
                if local_id(target.as_ref()) == Some(trip_id))
        }) else {
            return loop_stmt;
        };
        let Some((_, _, count)) = semantic_assign(&preceding[at]) else {
            return loop_stmt;
        };
        let Some(bound) = trip_bound(&peel(count.as_ref()), start, &loop_stmt) else {
            return loop_stmt;
        };
        let bound_locals: Vec<i32> = SemanticExpressionWalk::all(Some(&bound))
            .iter()
            .filter_map(|node| local_id(node.as_ref()))
            .collect();
        if bound_locals.iter().any(|id| {
            preceding[at + 1..]
                .iter()
                .any(|statement| writes_stmt(statement, *id))
        }) {
            return loop_stmt;
        }

        preceding.remove(at);
        with_for_condition(
            &loop_stmt,
            binary_expr("<", counter, bound, exit_ty, exit_evidence),
        )
    }

    /// C# `IsDroppableInit`（line 2947）。
    fn is_droppable_init(
        &self,
        statement: &StructuredStatement,
        guarded: &StructuredStatement,
    ) -> bool {
        let Some((_, target, value)) = semantic_assign(statement) else {
            return false;
        };
        let Some(target_id) = local_id(target.as_ref()) else {
            return false;
        };
        matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || is_placeholder(value.as_ref())
            // 值只做寄存器 / 地址算术、整个方法里除了这句只在被守卫的这条 for 里出现（或根本没人读）的局部：抬到守卫外面多算一次不可观察
            || self.body_counts.get(&target_id).copied().unwrap_or(0)
                == 1 + StructuredExpressionWalk::count_locals(guarded)
                    .get(&target_id)
                    .copied()
                    .unwrap_or(0)
                && is_arithmetic(value.as_ref())
    }

    // ---- C# line 1100 起的成员（TryCreateFor 一族） ----

    /// C# `TryCreateFor`（lines 1100-1148）。
    fn try_create_for(
        &self,
        preceding: &[StructuredStatement],
        loop_statement: &StructuredStatement,
        following: &[StructuredStatement],
    ) -> Option<(StructuredStatement, i32, bool)> {
        if let StructuredStatement::While {
            condition,
            body,
            evidence,
        } = loop_statement
            && let Some((while_iterator, while_step, while_body)) =
                try_loop_step(block_statements(body), condition)
            && let Some(while_stripped) =
                self.try_strip_continue_steps(&while_body, &while_step, &while_iterator)
            && uses_local_arc(condition, local_id(while_iterator.as_ref())?)
            && is_induction(&while_step, local_id(while_iterator.as_ref())?)
        {
            return try_finish_for(
                preceding,
                following,
                local_id(while_iterator.as_ref())?,
                condition,
                &while_step,
                while_stripped,
                evidence,
            );
        }

        if let StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } = loop_statement
            && let Some((do_iterator, do_step, do_body)) =
                try_loop_step(block_statements(body), condition)
            && let Some(do_stripped) =
                self.try_strip_continue_steps(&do_body, &do_step, &do_iterator)
            && uses_local_arc(condition, local_id(do_iterator.as_ref())?)
            && is_induction(&do_step, local_id(do_iterator.as_ref())?)
        {
            return try_finish_for(
                preceding,
                following,
                local_id(do_iterator.as_ref())?,
                condition,
                &do_step,
                do_stripped,
                evidence,
            );
        }

        None
    }

    /// C# `TryStripContinueSteps`（lines 3803-3857）的实例面：剥 continue 前的步进拷贝。
    fn try_strip_continue_steps(
        &self,
        body: &[StructuredStatement],
        step: &SemanticStatement,
        iterator: &Arc<SemanticExpression>,
    ) -> Option<Vec<StructuredStatement>> {
        let iterator_id = local_id(iterator.as_ref())?;
        let mut complete = true;
        let stripped =
            strip_continue_steps_seq(body, self.try_depth, step, iterator_id, &mut complete);
        if complete { Some(stripped) } else { None }
    }

    /// C# `TryCountdownFor`（lines 1169-1260）：`c = n; do { 体; c--; } while (c != 0)`
    /// 收回源码的 `for (int i = 0; i < n; i++)`。C# 在此递增 `nextLocal`
    /// 字段，故接收者须 `&mut self`（桩原为 `&self`）。
    fn try_countdown_for(
        &mut self,
        preceding: &[StructuredStatement],
        statement: &StructuredStatement,
        following: &[StructuredStatement],
        guard: Option<&EntryGuard>,
    ) -> Option<(StructuredStatement, usize)> {
        let StructuredStatement::DoWhile {
            body: loop_body,
            condition: loop_condition,
            evidence: loop_evidence,
        } = statement
        else {
            return None;
        };
        let peeled_condition = peel(loop_condition.as_ref());
        let SemanticExpressionKind::Binary {
            operator: test_op,
            left: test_left,
            right: test_right,
        } = &peeled_condition.kind
        else {
            return None;
        };
        if test_op.as_ref() != "!=" {
            return None;
        }
        let counter_id = match (
            local_id(&peel(test_left.as_ref())),
            &peel(test_right.as_ref()).kind,
        ) {
            (Some(id), SemanticExpressionKind::Constant { value, .. })
                if try_integer_value(value) == Some(0) =>
            {
                id
            }
            _ => match (
                local_id(&peel(test_right.as_ref())),
                &peel(test_left.as_ref()).kind,
            ) {
                (Some(id), SemanticExpressionKind::Constant { value, .. })
                    if try_integer_value(value) == Some(0) =>
                {
                    id
                }
                _ => return None,
            },
        };

        let mut statements: Vec<StructuredStatement> =
            block_statements(loop_body).iter().cloned().collect();
        let last = StructuredContinuation::previous_visible(&statements, statements.len() as i32);
        if last < 0 || step_delta(&statements[last as usize], counter_id) != Some(-1) {
            return None;
        }
        statements.remove(last as usize);
        let body = StructuredStatementFactory::block(statements);
        if StructuredExpressionWalk::count_locals(&body).contains_key(&counter_id)
            || following
                .iter()
                .any(|item| StructuredExpressionWalk::count_locals(item).contains_key(&counter_id))
            || continues_this_loop(&body)
        {
            return None;
        }

        let mut counter_index: Option<usize> = None;
        for index in (0..preceding.len()).rev() {
            if let Some((_, target, _)) = semantic_assign(&preceding[index])
                && local_id(target.as_ref()) == Some(counter_id)
            {
                counter_index = Some(index);
                break;
            }
            if StructuredExpressionWalk::count_locals(&preceding[index]).contains_key(&counter_id) {
                return None;
            }
        }
        let counter_index = counter_index?;
        let (_, _, initial) = semantic_assign(&preceding[counter_index])?;
        let bound = peel(initial.as_ref());
        if !matches!(
            bound.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
        ) {
            return None;
        }
        let TypeConstraint::Integer { .. } = &bound.ty else {
            return None;
        };
        let integer = bound.ty.clone();

        // c 在整个方法里只出现在初始化与这条循环里（循环外更深或更外层再读它，读的是倒数完的 0）。
        let mentions = StructuredExpressionWalk::count_locals(&preceding[counter_index])
            .get(&counter_id)
            .copied()
            .unwrap_or(0)
            + StructuredExpressionWalk::count_locals(statement)
                .get(&counter_id)
                .copied()
                .unwrap_or(0);
        if self.body_counts.get(&counter_id).copied().unwrap_or(0) != mentions {
            return None;
        }

        // 行程数在循环里（以及计数初始化之后、循环之前）不能被改。
        let between =
            StructuredStatementFactory::block(preceding[counter_index + 1..].iter().cloned());
        if let SemanticExpressionKind::Local { id: bound_id, .. } = &bound.kind {
            if written_locals(&body).contains(bound_id)
                || written_locals(&between).contains(bound_id)
            {
                return None;
            }
        } else if let SemanticExpressionKind::Parameter {
            index: bound_index, ..
        } = &bound.kind
            && (countdown_writes_parameter(&body, *bound_index)
                || countdown_writes_parameter(&between, *bound_index))
        {
            return None;
        }

        let evidence = loop_evidence.clone();
        let iterator = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Local {
                id: self.next_local,
                preferred_name: Some(Arc::from("i")),
                ssa_identity: 0,
            },
            ty: integer.clone(),
            evidence: evidence.clone(),
        });
        let candidate = StructuredStatement::For {
            initializer: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: iterator.clone(),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(0),
                            written_to_register: false,
                        },
                        ty: integer.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                evidence: evidence.clone(),
            },
            condition: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("<"),
                    left: iterator.clone(),
                    right: bound.clone(),
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: evidence.clone(),
            }),
            iterator: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: iterator.clone(),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("+"),
                            left: iterator.clone(),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(1),
                                    written_to_register: false,
                                },
                                ty: integer.clone(),
                                evidence: evidence.clone(),
                            }),
                        },
                        ty: integer.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                evidence: evidence.clone(),
            },
            body: Box::new(body),
            evidence: evidence.clone(),
            extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
            extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
        };
        let before: Vec<StructuredStatement> = preceding
            .iter()
            .enumerate()
            .filter(|(at, _)| *at != counter_index)
            .map(|(_, item)| item.clone())
            .collect();
        if !entry_holds(&candidate) && !facts_prove_entry(guard, &before, &candidate) {
            return None;
        }

        self.next_local += 1;
        Some((candidate, counter_index))
    }

    /// C# `TryShadowCountdownFor`（lines 1322-1424）。
    fn try_shadow_countdown_for(
        &self,
        preceding: &[StructuredStatement],
        statement: &StructuredStatement,
        guard: Option<&EntryGuard>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::DoWhile {
            body: loop_body,
            condition: loop_condition,
            evidence: loop_evidence,
        } = statement
        else {
            return None;
        };
        let statements: Vec<StructuredStatement> =
            block_statements(loop_body).iter().cloned().collect();
        let first = statements
            .iter()
            .position(|item| !StructuredContinuation::is_invisible(item));
        let last = StructuredContinuation::previous_visible(&statements, statements.len() as i32);
        let first = first?;
        if last <= first as i32 {
            return None;
        }
        let last = last as usize;
        let (definition, index_target, derived) = semantic_assign(&statements[first])?;
        let definition = definition.clone();
        let index_id = local_id(index_target.as_ref())?;
        let index_expr = index_target.clone();
        let peeled_derived = peel(derived.as_ref());
        let SemanticExpressionKind::Binary {
            operator: minus_op,
            left: minus_left,
            right: minus_right,
        } = &peeled_derived.kind
        else {
            return None;
        };
        if minus_op.as_ref() != "-" {
            return None;
        }
        let shadow_expr = peel(minus_left.as_ref());
        let shadow_id = local_id(shadow_expr.as_ref())?;
        if !is_integer(&peel(minus_right.as_ref()), 1) || shadow_id == index_id {
            return None;
        }
        let (_, copied_target, copied_value) = semantic_assign(&statements[last])?;
        let copied_id = local_id(copied_target.as_ref())?;
        if copied_id != shadow_id {
            return None;
        }
        let copied_ok = {
            let peeled_copied = peel(copied_value.as_ref());
            (local_id(peeled_copied.as_ref()) == Some(index_id))
                || (matches!(&peeled_copied.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "-")
                    && {
                        let SemanticExpressionKind::Binary {
                            left: decremented,
                            right: unit,
                            ..
                        } = &peeled_copied.kind
                        else {
                            unreachable!("已确认 Binary")
                        };
                        local_id(&peel(decremented.as_ref())) == Some(shadow_id)
                            && is_integer(&peel(unit.as_ref()), 1)
                    })
        };
        if !copied_ok {
            return None;
        }
        let (tested, lowest) = try_as_bound_at_least(loop_condition.as_ref())?;
        let tested_peeled = peel(tested.as_ref());
        let tested_id = local_id(tested_peeled.as_ref())?;
        if tested_id != index_id
            || is_unsigned_integer_expr(index_expr.as_ref())
            || is_unsigned_integer_expr(shadow_expr.as_ref())
            || is_unsigned_integer_expr(tested_peeled.as_ref())
            || lowest <= i32::MIN as i64 + 1
            || lowest > i32::MAX as i64
        {
            return None;
        }

        let body = StructuredStatementFactory::block(
            statements
                .iter()
                .enumerate()
                .filter(|(at, _)| *at != first && *at != last)
                .map(|(_, item)| item.clone()),
        );
        if uses_local_stmt(&body, shadow_id)
            || writes_stmt(&body, index_id)
            || contains_continue(block_statements(&body))
        {
            return None;
        }

        // c、i 在整个方法里的出现只在循环前的同块语句、守卫（条件与它之前的语句）和这条循环里。
        let mentions = |items: &[StructuredStatement], id: i32| -> i32 {
            items
                .iter()
                .map(|item| {
                    StructuredExpressionWalk::count_locals(item)
                        .get(&id)
                        .copied()
                        .unwrap_or(0)
                })
                .sum()
        };
        let in_guard = |id: i32| -> i32 {
            match guard {
                None => 0,
                Some(guard) => {
                    mentions(&guard.preceding, id)
                        + SemanticExpressionWalk::all(Some(&guard.condition))
                            .iter()
                            .filter(|node| local_id(node.as_ref()) == Some(id))
                            .count() as i32
                }
            }
        };
        for id in [shadow_id, index_id] {
            if self.body_counts.get(&id).copied().unwrap_or(0)
                != mentions(preceding, id) + in_guard(id) + mentions(&[statement.clone()], id)
            {
                return None;
            }
        }

        // 首轮 c - 1 >= m - 1，即 c >= m：外面守卫的某一项，或循环前同块的退出 if (c < m) { 离开 }。
        let entry = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(">="),
                left: shadow_expr.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(lowest),
                        written_to_register: false,
                    },
                    ty: shadow_expr.ty.clone(),
                    evidence: shadow_expr.evidence.clone(),
                }),
            },
            ty: loop_condition.ty.clone(),
            evidence: loop_condition.evidence.clone(),
        });
        if !entry_implied(entry.as_ref(), guard, preceding) {
            return None;
        }

        let evidence = loop_evidence.clone();
        Some(StructuredStatement::For {
            initializer: definition,
            condition: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(">="),
                    left: index_expr.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(lowest.wrapping_sub(1)),
                            written_to_register: false,
                        },
                        ty: index_expr.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                ty: loop_condition.ty.clone(),
                evidence: evidence.clone(),
            }),
            iterator: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: index_expr.clone(),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("-"),
                            left: index_expr.clone(),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(1),
                                    written_to_register: false,
                                },
                                ty: index_expr.ty.clone(),
                                evidence: evidence.clone(),
                            }),
                        },
                        ty: index_expr.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                },
                evidence: evidence.clone(),
            },
            body: Box::new(body),
            evidence,
            extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
            extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
        })
    }

    /// C# `TryUnwrapGuardedFor`（lines 2508-2575）。
    fn try_unwrap_guarded_for(
        &self,
        preceding: &[StructuredStatement],
        statement: &StructuredStatement,
        following: &[StructuredStatement],
        enclosing: Option<&EntryGuard>,
    ) -> Option<(StructuredStatement, Vec<StructuredStatement>, i32)> {
        let StructuredStatement::If {
            condition: guard_condition,
            then,
            otherwise,
            ..
        } = statement
        else {
            return None;
        };
        if otherwise.is_some() {
            return None;
        }
        let then_stmts: Vec<StructuredStatement> = block_statements(then).iter().cloned().collect();
        if then_stmts.is_empty() {
            return None;
        }
        let candidate = then_stmts.last().unwrap().clone();
        let StructuredStatement::For {
            initializer: cand_initializer,
            ..
        } = &candidate
        else {
            return None;
        };
        if !then_stmts[..then_stmts.len() - 1]
            .iter()
            .all(|item| self.is_droppable_init(item, &candidate))
        {
            return None;
        }
        let (_, init_target, initial) = semantic_assign_stmt(cand_initializer)?;
        let iterator_id = local_id(init_target.as_ref())?;
        let initial = initial.clone();
        let initial_ok = (matches!(&initial.kind, SemanticExpressionKind::Constant { value, .. }
            if try_integer_value(value).is_some()))
            || is_arithmetic(initial.as_ref());
        if !initial_ok {
            return None;
        }
        if following
            .iter()
            .any(|item| uses_local_stmt(item, iterator_id))
        {
            return None;
        }

        let prefix: Vec<StructuredStatement> =
            then_stmts[..then_stmts.len() - 1].iter().cloned().collect();
        let mut candidate = candidate;
        if let Some(less) = not_equal_exit_as_less(guard_condition, &candidate, iterator_id) {
            candidate = with_for_condition(&candidate, less);
        }
        let StructuredStatement::For {
            condition: cand_condition,
            ..
        } = &candidate
        else {
            unreachable!("已确认 For")
        };
        let cand_condition = cand_condition.clone();
        let mut straight: Vec<StructuredStatement> = outer_line(enclosing);
        straight.extend(preceding.iter().cloned());
        if !is_redundant_entry_guard(
            guard_condition,
            &cand_condition,
            iterator_id,
            &initial,
            &straight,
            &prefix,
        ) || prefix.iter().any(|item| {
            assigned_locals(item)
                .iter()
                .any(|id| following.iter().any(|next| uses_local_stmt(next, *id)))
        }) {
            return None;
        }

        let mut dead_bound_index: i32 = -1;
        if let Some(bound) = try_as_bound_at_least(guard_condition.as_ref()).map(|(b, _)| b)
            && let Some(bound_id) = local_id(bound.as_ref())
            && !uses_local_stmt(&candidate, bound_id)
            && !following.iter().any(|item| uses_local_stmt(item, bound_id))
            && !prefix.iter().any(|item| uses_local_stmt(item, bound_id))
            && let Some(index) = try_find_bound_assign(preceding, bound_id)
            && !preceding[index + 1..]
                .iter()
                .any(|item| uses_local_stmt(item, bound_id))
        {
            dead_bound_index = index as i32;
        }
        Some((candidate, prefix, dead_bound_index))
    }

    /// C# `RefineFor`（lines 2043-2048）：
    /// `ReusePrecedingBoundLocal(DropInvariantTrailingReloads(FoldBoundLocal(...), preceding), preceding)`。
    fn refine_for(
        &self,
        loop_stmt: StructuredStatement,
        preceding: &[StructuredStatement],
        following: &[StructuredStatement],
        live_after: Option<&dyn Fn(i32) -> bool>,
    ) -> StructuredStatement {
        let folded = self.fold_bound_local(loop_stmt, preceding, following, live_after);
        let dropped = drop_invariant_trailing_reloads(&folded, preceding);
        reuse_preceding_bound_local(&dropped, preceding)
    }

    /// C# `FoldBoundLocal`（lines 2060-2145）。
    fn fold_bound_local(
        &self,
        loop_stmt: StructuredStatement,
        preceding: &[StructuredStatement],
        following: &[StructuredStatement],
        live_after: Option<&dyn Fn(i32) -> bool>,
    ) -> StructuredStatement {
        let StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            ..
        } = &loop_stmt
        else {
            return loop_stmt;
        };
        let Some((_, init_target, _)) = semantic_assign_stmt(initializer) else {
            return loop_stmt;
        };
        let Some(iterator_id) = local_id(init_target.as_ref()) else {
            return loop_stmt;
        };
        let Some(bound_id) = try_bound_local(condition.as_ref(), iterator_id) else {
            return loop_stmt;
        };
        if following.iter().any(|item| uses_local_stmt(item, bound_id)) {
            return loop_stmt;
        }
        let live = match live_after {
            Some(f) => f(bound_id),
            None => {
                self.body_counts.get(&bound_id).copied().unwrap_or(0)
                    > StructuredExpressionWalk::count_locals(&loop_stmt)
                        .get(&bound_id)
                        .copied()
                        .unwrap_or(0)
                        + preceding
                            .iter()
                            .map(|item| {
                                StructuredExpressionWalk::count_locals(item)
                                    .get(&bound_id)
                                    .copied()
                                    .unwrap_or(0)
                            })
                            .sum::<i32>()
            }
        };
        if live {
            return loop_stmt;
        }

        if let Some(reloaded) = fold_reloads_before_each_test(&loop_stmt, bound_id) {
            return reloaded;
        }

        let condition_arc = condition.clone();
        let body_stmts: Vec<StructuredStatement> = block_statements(body).iter().cloned().collect();
        let mut write: Option<usize> = None;
        let mut bound: Option<Arc<SemanticExpression>> = None;
        for (index, item) in body_stmts.iter().enumerate() {
            let Some((_, target, value)) = semantic_assign(item) else {
                continue;
            };
            if local_id(target.as_ref()) != Some(bound_id) {
                continue;
            }
            if write.is_some() || !is_pure_bound(value.as_ref()) {
                return loop_stmt;
            }
            write = Some(index);
            bound = Some(value.clone());
        }

        let Some(write) = write else {
            return loop_stmt;
        };
        let Some(bound) = bound else {
            return loop_stmt;
        };
        let iterator_stmt_wrapped = StructuredStatement::Semantic {
            statement: iterator.clone(),
            evidence: iterator.evidence.clone(),
        };
        let stale_read = SemanticExpressionWalk::all(Some(&bound))
            .iter()
            .filter_map(|node| local_id(node.as_ref()))
            .any(|read| {
                read == iterator_id
                    || read == bound_id
                    || body_stmts[write + 1..]
                        .iter()
                        .any(|item| writes_stmt(item, read))
                    || writes_stmt(&iterator_stmt_wrapped, read)
            });
        if body_stmts[write + 1..]
            .iter()
            .any(|item| uses_local_stmt(item, bound_id))
            || body_stmts
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != write)
                .any(|(_, item)| writes_stmt(item, bound_id))
            || stale_read
        {
            return loop_stmt;
        }

        // 写之前体里还读这个上界（越界检查 `if (i >= n) throw`）：那里的 n 是上一圈末尾重读、紧接着测过条件的那份。
        let fresh: HashMap<i32, Arc<SemanticExpression>> =
            HashMap::from([(bound_id, bound.clone())]);
        let last_use = body_stmts[..write]
            .iter()
            .enumerate()
            .filter(|(_, item)| uses_local_stmt(item, bound_id))
            .map(|(index, _)| index as i32)
            .max()
            .unwrap_or(-1);
        if last_use >= 0
            && reads_field(bound.as_ref())
            && body_stmts[..(last_use as usize) + 1]
                .iter()
                .any(may_mutate_fields)
        {
            return loop_stmt;
        }

        let new_body: Vec<StructuredStatement> = body_stmts
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != write)
            .map(|(index, item)| {
                if index < write && uses_local_stmt(item, bound_id) {
                    let bound_clone = bound.clone();
                    StructuredExpressionMap::map(
                        item,
                        &|node: Arc<SemanticExpression>| {
                            if local_id(node.as_ref()) == Some(bound_id) {
                                bound_clone.clone()
                            } else {
                                node
                            }
                        },
                        None::<&fn(&SemanticStatement) -> SemanticStatement>,
                    )
                } else {
                    item.clone()
                }
            })
            .collect();
        with_for_condition_and_body(
            &loop_stmt,
            substitute(&condition_arc, &fresh),
            StructuredStatementFactory::block(new_body),
        )
    }

    /// C# `RewriteNested`（lines 436-468）。
    fn rewrite_nested(
        &mut self,
        statement: &StructuredStatement,
        siblings: &[StructuredStatement],
        index: usize,
        enclosing: Option<&EntryGuard>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.rewrite_block(statement, None),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let preceding: Vec<StructuredStatement> =
                    siblings[..index].iter().cloned().collect();
                let then_guard = EntryGuard {
                    condition: condition.clone(),
                    preceding: preceding.clone(),
                    outer: enclosing.cloned().map(Box::new),
                };
                let rewritten_then = self.rewrite_block(then, Some(&then_guard));
                let rewritten_else = otherwise.as_ref().map(|otherwise| {
                    let else_guard = EntryGuard {
                        condition: StructuredStatementFactory::negate(condition),
                        preceding: preceding.clone(),
                        outer: enclosing.cloned().map(Box::new),
                    };
                    // Box::new(改写结果)；else_guard 在此块内活着。
                    Box::new(self.rewrite_block(otherwise, Some(&else_guard)))
                });
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(rewritten_then),
                    otherwise: rewritten_else,
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let original_counts = StructuredExpressionWalk::count_locals(statement);
                let rewritten_body = self.rewrite_block(body, None);
                self.rewrite_while(
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(rewritten_body),
                        evidence: evidence.clone(),
                    },
                    Some(&original_counts),
                )
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let rewritten_body = self.rewrite_block(body, None);
                rewrite_do_while(StructuredStatement::DoWhile {
                    body: Box::new(rewritten_body),
                    condition: condition.clone(),
                    evidence: evidence.clone(),
                })
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => {
                let rewritten_body = self.rewrite_block(body, None);
                StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(rewritten_body),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let rewritten_cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } = item
                        else {
                            return item.clone();
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(self_ref_rewrite_block(self, body)),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect();
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(rewritten_cases),
                    default: Box::new(self.rewrite_block(default, None)),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Try { .. } => self.rewrite_try(statement),
            StructuredStatement::Using { .. } => self.rewrite_using(statement),
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let rewritten_body = self.rewrite_block(body, None);
                StructuredStatement::ForEach {
                    item: item.clone(),
                    collection: collection.clone(),
                    body: Box::new(rewritten_body),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }
            }
            _ => statement.clone(),
        }
    }

    /// C# `RewriteUsing`（lines 470-481）。
    fn rewrite_using(&mut self, scope: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } = scope
        else {
            return scope.clone();
        };
        self.try_depth += 1;
        let rewritten_body = self.rewrite_block(body, None);
        self.try_depth -= 1;
        StructuredStatement::Using {
            resource: resource.clone(),
            initializer: initializer.clone(),
            body: Box::new(rewritten_body),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        }
    }

    /// C# `RewriteTry`（lines 483-505）。
    fn rewrite_try(&mut self, guarded: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } = guarded
        else {
            return guarded.clone();
        };
        self.try_depth += 1;
        let rewritten_body = self.rewrite_block(body, None);
        self.try_depth -= 1;
        let rewritten_handler = self.rewrite_block(handler, None);
        // C# `Catches.IsDefault ? Catches : ...`：Rust 空弧即默认面（见 structured_ast 口径）。
        let rewritten_catches: Arc<[super::structured_ast::CatchClause]> = if catches.is_empty() {
            catches.clone()
        } else {
            Arc::from(
                catches
                    .iter()
                    .map(|clause| super::structured_ast::CatchClause {
                        body: Box::new(self.rewrite_block(&clause.body, None)),
                        evidence: clause.evidence.clone(),
                        exception: clause.exception.clone(),
                        catch_type: clause.catch_type.clone(),
                        filter: clause.filter.clone(),
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let rewritten_finally = finally
            .as_ref()
            .map(|fin| Box::new(self.rewrite_block(fin, None)));
        StructuredStatement::Try {
            body: Box::new(rewritten_body),
            handler: Box::new(rewritten_handler),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: rewritten_catches,
            finally: rewritten_finally,
            is_fault: *is_fault,
        }
    }

    /// C# `RewriteWhile`（lines 507-629）。
    fn rewrite_while(
        &mut self,
        loop_stmt: StructuredStatement,
        original_counts: Option<&IndexMap<i32, i32>>,
    ) -> StructuredStatement {
        if !matches!(loop_stmt, StructuredStatement::While { .. }) {
            return loop_stmt;
        }
        let (condition, body, evidence) = match &loop_stmt {
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => (condition.clone(), body.clone(), evidence.clone()),
            _ => unreachable!("matches 已确认 While"),
        };
        let loop_stmt = sink_induction_while(StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(rewrite_join_increment(&condition, &body)),
            evidence: evidence.clone(),
        });
        if !matches!(loop_stmt, StructuredStatement::While { .. }) {
            return loop_stmt;
        }
        let (condition, body, evidence) = match &loop_stmt {
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => (condition.clone(), body.clone(), evidence.clone()),
            _ => unreachable!("matches 已确认 While（SinkInduction 桩保形）"),
        };
        if !matches!(
            &condition.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(true),
                ..
            }
        ) {
            return rewrite_trailing_break(loop_stmt);
        }

        let mut substitutions: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        let mut prefix_length = 0usize;
        let statements: Vec<StructuredStatement> =
            block_statements(&body).iter().cloned().collect();
        // 前缀的值代进条件。前缀只在循环前执行一次时（下面的外提），值里读的局部在循环里被写过（`n = n - 1` 读自己、
        // 读别的步进量）就不是不变量——提出去循环体就空了，条件也不再变化（variant）。
        let written = written_locals(body.as_ref());
        let mut targets: Vec<i32> = Vec::new();
        let mut variant = false;
        let mut carried = false;
        while prefix_length < statements.len() {
            if StructuredContinuation::is_invisible(&statements[prefix_length]) {
                prefix_length += 1;
                continue;
            }
            if let Some((_, target, value)) = semantic_assign(&statements[prefix_length])
                && let Some(local_id_value) = local_id(target.as_ref())
                && is_pure_bound(value.as_ref())
            {
                let reads: HashSet<i32> = SemanticExpressionWalk::all(Some(value))
                    .iter()
                    .filter_map(|node| local_id(node.as_ref()))
                    .collect();
                variant |= reads.iter().any(|id| written.contains(id))
                    || (reads_field(value.as_ref())
                        && statements[prefix_length + 1..]
                            .iter()
                            .any(may_mutate_fields));
                // 读自己（或之后才赋的前缀目标）：读到的是上一圈的值，代进条件表达不了。
                carried |= reads.contains(&local_id_value);
                targets.push(local_id_value);
                substitutions.insert(local_id_value, substitute(value, &substitutions));
                prefix_length += 1;
                continue;
            }
            break;
        }

        carried |= (0..prefix_length).any(|at| {
            matches!(semantic_assign(&statements[at]), Some((_, _, value))
            if SemanticExpressionWalk::all(Some(value)).iter().any(|read| {
                let Some(read_id) = local_id(read.as_ref()) else {
                    return false;
                };
                statements[at + 1..prefix_length]
                    .iter()
                    .any(|later| assigned_locals(later).contains(&read_id))
            }))
        });

        if prefix_length >= statements.len() {
            return rewrite_trailing_break(loop_stmt);
        }
        let StructuredStatement::If {
            condition: guard_condition,
            then: guard_then,
            otherwise: guard_else,
            ..
        } = &statements[prefix_length]
        else {
            return rewrite_trailing_break(loop_stmt);
        };
        if guard_else.is_some()
            || !(block_statements(guard_then).len() == 1
                && matches!(
                    block_statements(guard_then)[0],
                    StructuredStatement::Break { .. }
                ))
        {
            return rewrite_trailing_break(loop_stmt);
        }
        let guard_condition = guard_condition.clone();

        let mut remainder: Vec<StructuredStatement> =
            statements[prefix_length + 1..].iter().cloned().collect();
        // 体末 continue 等于进入下一轮，迭代器 yield 常留下这一句。
        while matches!(remainder.last(), Some(StructuredStatement::Continue { .. })) {
            remainder.pop();
        }

        let prefix: Vec<StructuredStatement> = statements[..prefix_length]
            .iter()
            .filter(|statement| !StructuredContinuation::is_invisible(statement))
            .cloned()
            .collect();
        // 前缀目标在循环外有没有人读（按改写前的整体与本循环的出现次数之差；数不出就当有）。
        let used_outside = targets.iter().any(|id| {
            original_counts.is_none()
                || self.body_counts.get(id).copied().unwrap_or(0)
                    > original_counts
                        .and_then(|counts| counts.get(id).copied())
                        .unwrap_or(0)
        });
        let (body_block, kept_prefix): (StructuredStatement, Vec<StructuredStatement>) =
            if substitutions.keys().any(|id| {
                remainder
                    .iter()
                    .any(|statement| uses_local_stmt(statement, *id))
            }) {
                // 体里还用前缀算出的值：条件里代入，体首照旧每圈执行前缀。
                if used_outside {
                    return rewrite_trailing_break(loop_stmt);
                }
                (
                    StructuredStatementFactory::block(
                        prefix.iter().cloned().chain(remainder.iter().cloned()),
                    ),
                    Vec::new(),
                )
            } else {
                // 体里不用：前缀只为条件服务。循环外还有人读时提到循环前（只执行一次，所以值必须与循环无关）；没人读就不必留。
                if carried || (variant && used_outside) {
                    return rewrite_trailing_break(loop_stmt);
                }
                let kept = if used_outside {
                    prefix.clone()
                } else if variant {
                    Vec::new()
                } else {
                    prefix.clone()
                };
                (StructuredStatementFactory::block(remainder), kept)
            };

        let lifted = sink_induction_while(StructuredStatement::While {
            condition: substitute(
                &StructuredStatementFactory::negate(&guard_condition),
                &substitutions,
            ),
            body: Box::new(body_block),
            evidence: evidence.clone(),
        });
        // 上界局部可能在循环之后还要用来判断「没找到 / 越界」。
        if kept_prefix.is_empty() {
            lifted
        } else {
            let mut items = kept_prefix;
            items.push(lifted);
            StructuredStatementFactory::block(items)
        }
    }
}

/// 小写桥：`Switch` 各臂的体在 `rewrite_nested` 里以 `&mut self` 改写。
fn self_ref_rewrite_block(runner: &mut Runner, body: &StructuredStatement) -> StructuredStatement {
    runner.rewrite_block(body, None)
}

/// C# `TryCreateAffineDerivedFor`（lines 1448-1596）。
fn try_create_affine_derived_for(
    preceding: &[StructuredStatement],
    statement: &StructuredStatement,
    following: &[StructuredStatement],
) -> Option<(StructuredStatement, i32, i32, bool)> {
    let StructuredStatement::While {
        condition,
        body,
        evidence: loop_evidence,
    } = statement
    else {
        return None;
    };
    if !matches!(
        &condition.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    ) {
        return None;
    }
    let statements: Vec<StructuredStatement> = block_statements(body).iter().cloned().collect();
    if statements.len() < 4 {
        return None;
    }
    let (index_assign, index_target, affine) = semantic_assign(&statements[0])?;
    let index_assign = index_assign.clone();
    let index_id = local_id(index_target.as_ref())?;
    let index_expr = index_target.clone();
    let (base_expr, bias) = try_affine_base_minus_constant(affine.as_ref())?;
    let base_id = local_id(base_expr.as_ref())?;
    if base_id == index_id {
        return None;
    }
    let StructuredStatement::If {
        condition: guard,
        then: guard_then,
        otherwise: guard_else,
        ..
    } = &statements[1]
    else {
        return None;
    };
    if guard_else.is_some()
        || !(block_statements(guard_then).len() == 1
            && matches!(
                block_statements(guard_then)[0],
                StructuredStatement::Break { .. }
            ))
        || !is_affine_bound_guard(guard.as_ref(), index_id)
        || uses_local_arc(guard, base_id)
    {
        return None;
    }
    let guard = guard.clone();
    let base_initializer_index = try_find_constant_initializer(preceding, base_id, bias)?;

    let tail: Vec<StructuredStatement> = statements[2..].iter().cloned().collect();
    let mut step_index: Option<usize> = None;
    for (index_in_tail, item) in tail.iter().enumerate() {
        if let Some((assign_stmt, target, _)) = semantic_assign(item)
            && local_id(target.as_ref()) == Some(base_id)
            && is_unit_increment(assign_stmt, base_id)
        {
            if step_index.is_some() {
                return None;
            }
            step_index = Some(index_in_tail);
        }
    }
    let step_index = step_index?;

    // Base 是实现细节。任何其他读写都会让去掉 base++ 可观察，尤其是当体里的调用别名了它的时候。
    for (index_in_tail, item) in tail.iter().enumerate() {
        if index_in_tail == step_index {
            continue;
        }
        if uses_local_stmt(item, base_id)
            || writes_stmt(item, base_id)
            || writes_stmt(item, index_id)
            || contains_break(&[item.clone()])
            || contains_continue(&[item.clone()])
        {
            return None;
        }
    }
    if following.iter().any(|item| uses_local_stmt(item, base_id)) {
        return None;
    }

    let index_initializer = SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: index_expr.clone(),
            value: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(0),
                    written_to_register: false,
                },
                ty: index_expr.ty.clone(),
                evidence: index_expr.evidence.clone(),
            }),
        },
        evidence: index_assign.evidence.clone(),
    };
    let iterator = SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: index_expr.clone(),
            value: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: index_expr.clone(),
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(1),
                            written_to_register: false,
                        },
                        ty: index_expr.ty.clone(),
                        evidence: index_expr.evidence.clone(),
                    }),
                },
                ty: index_expr.ty.clone(),
                evidence: index_expr.evidence.clone(),
            }),
        },
        evidence: index_assign.evidence.clone(),
    };
    let new_body: Vec<StructuredStatement> = tail
        .into_iter()
        .enumerate()
        .filter(|(index_in_tail, _)| *index_in_tail != step_index)
        .map(|(_, item)| item)
        .collect();
    let result = StructuredStatement::For {
        initializer: index_initializer,
        condition: StructuredStatementFactory::negate(&guard),
        iterator,
        body: Box::new(StructuredStatementFactory::block(new_body)),
        evidence: loop_evidence
            .union(&index_assign.evidence)
            .union(statements[1].evidence()),
        extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
        extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
    };

    // 已有的 index 初值可挪进 for 头；只有它本身就是证得的零常数时才删。
    let mut initializer_index: i32 = -1;
    if let Some(prior_index) = try_find_initializer(preceding, index_id) {
        let (_, _, prior_value) = semantic_assign(&preceding[prior_index])?;
        if is_constant_integer(prior_value.as_ref()) != Some(0) {
            return None;
        }
        initializer_index = prior_index as i32;
    }
    let keep_initializer = following.iter().any(|item| uses_local_stmt(item, index_id));
    Some((
        result,
        initializer_index,
        base_initializer_index as i32,
        keep_initializer,
    ))
}

/// C# `SinkInduction(DoWhile)`（lines 1875-1878）。
fn sink_induction_do_while(loop_stmt: StructuredStatement) -> StructuredStatement {
    let StructuredStatement::DoWhile {
        body,
        condition,
        evidence,
    } = &loop_stmt
    else {
        return loop_stmt;
    };
    match try_sink_induction(condition, block_statements(body)) {
        Some(statements) => StructuredStatement::DoWhile {
            body: Box::new(StructuredStatementFactory::block(statements)),
            condition: condition.clone(),
            evidence: evidence.clone(),
        },
        None => loop_stmt,
    }
}

/// C# `SinkInduction(While)`（lines 1880-1883）。
fn sink_induction_while(loop_stmt: StructuredStatement) -> StructuredStatement {
    let StructuredStatement::While {
        condition,
        body,
        evidence,
    } = &loop_stmt
    else {
        return loop_stmt;
    };
    match try_sink_induction(condition, block_statements(body)) {
        Some(statements) => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(StructuredStatementFactory::block(statements)),
            evidence: evidence.clone(),
        },
        None => loop_stmt,
    }
}

/// C# `EntryHolds`（lines 3868-3895）。
fn entry_holds(loop_stmt: &StructuredStatement) -> bool {
    let StructuredStatement::For {
        initializer,
        condition,
        ..
    } = loop_stmt
    else {
        return false;
    };
    let Some((_, target, initial)) = semantic_assign_stmt(initializer) else {
        return false;
    };
    let Some(iterator_id) = local_id(target.as_ref()) else {
        return false;
    };
    if !matches!(initial.kind, SemanticExpressionKind::Constant { .. }) {
        return false;
    }
    let substitutions: HashMap<i32, Arc<SemanticExpression>> =
        HashMap::from([(iterator_id, initial.clone())]);
    let at_entry = peel(substitute(condition, &substitutions).as_ref());
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &at_entry.kind
    else {
        return false;
    };
    let peeled_left = peel(left.as_ref());
    let peeled_right = peel(right.as_ref());
    let SemanticExpressionKind::Constant {
        value: left_value, ..
    } = &peeled_left.kind
    else {
        return false;
    };
    let SemanticExpressionKind::Constant {
        value: right_value, ..
    } = &peeled_right.kind
    else {
        return false;
    };
    let (Some(a), Some(b)) = (
        try_integer_value(left_value),
        try_integer_value(right_value),
    ) else {
        return false;
    };
    match operator.as_ref() {
        "<" => a < b,
        "<=" => a <= b,
        ">" => a > b,
        ">=" => a >= b,
        "==" => a == b,
        "!=" => a != b,
        _ => false,
    }
}

/// C# `FactsProveEntry`（lines 3908-3914）：先按原来的办法证；不成、守卫链上又有带调用的守卫时，越过它再证一遍。
fn facts_prove_entry(
    guard: Option<&EntryGuard>,
    before: &[StructuredStatement],
    loop_stmt: &StructuredStatement,
) -> bool {
    facts_prove_entry_inner(guard, before, loop_stmt, false)
        || (has_calling_guard(guard) && facts_prove_entry_inner(guard, before, loop_stmt, true))
}

/// C# `TripBound`（lines 419-434）：<c>Math.Max(B, c0)</c> 里循环中不变的 B。
fn trip_bound(
    count: &SemanticExpression,
    start: i64,
    loop_stmt: &StructuredStatement,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Call {
        receiver,
        method,
        display_name,
        arguments,
        ..
    } = &count.kind
    else {
        return None;
    };
    if receiver.is_some() || display_name.as_ref() != "Max" || arguments.len() != 2 {
        return None;
    }
    let method = method.as_ref()?;
    if method.declaring_type.namespace.as_ref() != "System"
        || method.declaring_type.name.as_ref() != "Math"
    {
        return None;
    }
    let first = &arguments[0];
    let second = &arguments[1];
    let bound: &SemanticExpression = if is_integer(&peel(second), start) {
        first
    } else if is_integer(&peel(first), start) {
        second
    } else {
        return None;
    };
    if is_invariant_count(&peel(bound), loop_stmt) {
        Some(Arc::new(bound.clone()))
    } else {
        None
    }
}

/// C# `IsInvariantCount`（lines 2633-2650）。
fn is_invariant_count(bound: &SemanticExpression, loop_stmt: &StructuredStatement) -> bool {
    // 数组长度的字段键有两种写法：System.Array 上的 Length，或语义层合成在数组类型（T[]）上的那个。
    let root_arc: Arc<SemanticExpression> = if let SemanticExpressionKind::Field {
        key,
        receiver: Some(array),
        ..
    } = &bound.kind
        && key.name.as_ref() == "Length"
        && (key.declaring_type.namespace.as_ref() == "System"
            && key.declaring_type.name.as_ref() == "Array"
            || ManagedArrayType::rank_of_name(key.declaring_type.name.as_ref()) >= 1)
    {
        peel(array.as_ref())
    } else {
        Arc::new(bound.clone())
    };
    let StructuredStatement::For { iterator, body, .. } = loop_stmt else {
        return false;
    };
    match &root_arc.kind {
        SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Parameter { index, .. } => {
            !writes_parameter(body.as_ref(), *index)
                && !StructuredLocalWrites::writes_statement_same(
                    iterator,
                    &|expr| matches!(&expr.kind, SemanticExpressionKind::Parameter { index: idx, .. } if *idx == *index),
                )
        }
        SemanticExpressionKind::Local { id, .. } => {
            !writes_stmt(body.as_ref(), *id)
                && !(matches!(semantic_assign_stmt(iterator), Some((_, target, _))
                    if local_id(target.as_ref()) == Some(*id)))
        }
        _ => false,
    }
}

/// C# `RewriteDoWhile`（line 636）：`SinkInduction` 在本文件为桩，保留调用形状。
fn rewrite_do_while(loop_stmt: StructuredStatement) -> StructuredStatement {
    if !matches!(loop_stmt, StructuredStatement::DoWhile { .. }) {
        return loop_stmt;
    }
    let StructuredStatement::DoWhile {
        body,
        condition,
        evidence,
    } = &loop_stmt
    else {
        unreachable!("matches 已确认 DoWhile")
    };
    sink_induction_do_while(StructuredStatement::DoWhile {
        body: Box::new(rewrite_join_increment(condition, body)),
        condition: condition.clone(),
        evidence: evidence.clone(),
    })
}

/// C# `RewriteJoinIncrement`（lines 645-693）。
fn rewrite_join_increment(
    condition: &Arc<SemanticExpression>,
    body: &StructuredStatement,
) -> StructuredStatement {
    let Some((iterator, temp_id, step_index)) =
        try_join_increment(condition, block_statements(body))
    else {
        return body.clone();
    };
    let statements = block_statements(body);
    let mut rewritten: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for index in 0..statements.len() {
        if index == step_index {
            let StructuredStatement::Semantic {
                statement,
                evidence,
            } = &statements[index]
            else {
                rewritten.push(statements[index].clone());
                continue;
            };
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                rewritten.push(statements[index].clone());
                continue;
            };
            let constant_one = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I64(1),
                    written_to_register: false,
                },
                ty: iterator.ty.clone(),
                evidence: statement.evidence.clone(),
            });
            let new_value = binary_expr(
                "+",
                iterator.clone(),
                constant_one,
                value.ty.clone(),
                statement.evidence.clone(),
            );
            rewritten.push(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: new_value,
                    },
                    evidence: statement.evidence.clone(),
                },
                evidence: evidence.clone(),
            });
            continue;
        }
        if let Some(next) = rewrite_join_statement(&statements[index], &iterator, temp_id) {
            rewritten.push(next);
        }
    }
    StructuredStatementFactory::block(rewritten)
}

/// C# `TryJoinIncrement`（lines 695-741）。返回 (iterator 表达式, tempId, stepIndex)。
fn try_join_increment(
    condition: &Arc<SemanticExpression>,
    statements: &[StructuredStatement],
) -> Option<(Arc<SemanticExpression>, i32, usize)> {
    let mut end = statements.len();
    while end > 0 && is_trailing_bound_reload(statements, end - 1, condition, end) {
        end -= 1;
    }
    if end < 1 {
        return None;
    }
    let (_, target, value) = semantic_assign(&statements[end - 1])?;
    let local_id_value = local_id(target.as_ref())?;
    let temp = try_unit_add(value.as_ref())?;
    let temp_id = local_id(&temp)?;
    if temp_id == local_id_value
        || !uses_local_arc(condition, local_id_value)
        || uses_local_arc(condition, temp_id)
    {
        return None;
    }
    let prefix = &statements[..end - 1];
    if prefix.iter().any(|item| writes_stmt(item, local_id_value))
        || !temp_only_used_as_join_seq(prefix, temp_id, local_id_value)
        || nested_loop_writes_seq(prefix, temp_id)
        || nested_loop_writes_seq(prefix, local_id_value)
        || sequence_assign(prefix, temp_id) != JoinReach::Assigned
    {
        return None;
    }
    Some((target.clone(), temp_id, end - 1))
}

/// C# `TempOnlyUsedAsJoin`（seq 版，lines 743-747）。
fn temp_only_used_as_join_seq(
    statements: &[StructuredStatement],
    temp_id: i32,
    iterator_id: i32,
) -> bool {
    statements
        .iter()
        .all(|item| temp_only_used_as_join(item, temp_id, iterator_id))
}

/// C# `TempOnlyUsedAsJoin`（单句版，lines 749-782）。
fn temp_only_used_as_join(statement: &StructuredStatement, temp_id: i32, iterator_id: i32) -> bool {
    if let Some((_, target, value)) = semantic_assign(statement)
        && local_id(target.as_ref()) == Some(temp_id)
    {
        return !uses_local_arc(value, temp_id) || is_placeholder(value.as_ref());
    }
    match statement {
        StructuredStatement::Block { .. } => {
            temp_only_used_as_join_seq(block_statements(statement), temp_id, iterator_id)
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            !uses_local_arc(condition, temp_id)
                && temp_only_used_as_join_seq(block_statements(then), temp_id, iterator_id)
                && otherwise.as_ref().is_none_or(|otherwise| {
                    temp_only_used_as_join_seq(block_statements(otherwise), temp_id, iterator_id)
                })
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            !uses_local_arc(selector, temp_id)
                && cases.iter().all(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        return false;
                    };
                    temp_only_used_as_join_seq(block_statements(body), temp_id, iterator_id)
                })
                && temp_only_used_as_join_seq(block_statements(default), temp_id, iterator_id)
        }
        _ => !uses_local_stmt(statement, temp_id),
    }
}

/// C# `NestedLoopWrites`（seq 版，lines 784-787）。
fn nested_loop_writes_seq(statements: &[StructuredStatement], local_id_value: i32) -> bool {
    statements
        .iter()
        .any(|statement| nested_loop_writes(statement, local_id_value))
}

/// C# `NestedLoopWrites`（单句版，lines 789-809）。
fn nested_loop_writes(statement: &StructuredStatement, local_id_value: i32) -> bool {
    match statement {
        StructuredStatement::Block { .. } => {
            nested_loop_writes_seq(block_statements(statement), local_id_value)
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            nested_loop_writes_seq(block_statements(then), local_id_value)
                || otherwise.as_ref().is_some_and(|otherwise| {
                    nested_loop_writes_seq(block_statements(otherwise), local_id_value)
                })
        }
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                nested_loop_writes_seq(block_statements(body), local_id_value)
            }) || nested_loop_writes_seq(block_statements(default), local_id_value)
        }
        StructuredStatement::While { condition, .. } => {
            writes_stmt(statement, local_id_value) || uses_local_arc(condition, local_id_value)
        }
        StructuredStatement::DoWhile { condition, .. } => {
            writes_stmt(statement, local_id_value) || uses_local_arc(condition, local_id_value)
        }
        StructuredStatement::For {
            condition,
            iterator,
            extra_iterators,
            ..
        } => {
            writes_stmt(statement, local_id_value)
                || uses_local_arc(condition, local_id_value)
                || matches!(semantic_assign_stmt(iterator), Some((_, _, value))
                    if uses_local_arc(value, local_id_value))
                || (!extra_iterators.is_empty()
                    && extra_iterators.iter().any(|extra| {
                        matches!(semantic_assign_stmt(extra), Some((_, _, value))
                            if uses_local_arc(value, local_id_value))
                    }))
        }
        StructuredStatement::ForEach { collection, .. } => {
            writes_stmt(statement, local_id_value)
                || uses_local_arc(collection, local_id_value)
        }
        StructuredStatement::Using { initializer, .. } => {
            writes_stmt(statement, local_id_value)
                || uses_local_arc(initializer, local_id_value)
        }
        StructuredStatement::Try { .. } => try_all_blocks(statement)
            .iter()
            .any(|block| nested_loop_writes_seq(block_statements(block), local_id_value)),
        _ => false,
    }
}

/// C# `JoinReach` 枚举（lines 811-816）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JoinReach {
    Unassigned,
    Assigned,
    Exits,
}

/// C# `SequenceAssign`（lines 818-833）。
fn sequence_assign(statements: &[StructuredStatement], temp_id: i32) -> JoinReach {
    let mut state = JoinReach::Unassigned;
    for statement in statements {
        state = apply_assign(state, statement, temp_id);
        if state == JoinReach::Exits {
            break;
        }
    }
    state
}

/// C# `ApplyAssign`（lines 835-881）。
fn apply_assign(state: JoinReach, statement: &StructuredStatement, temp_id: i32) -> JoinReach {
    if state == JoinReach::Exits {
        return JoinReach::Exits;
    }
    if let Some((_, target, value)) = semantic_assign(statement) {
        if local_id(target.as_ref()) == Some(temp_id) {
            return if is_placeholder(value.as_ref()) {
                state
            } else {
                JoinReach::Assigned
            };
        }
    }
    if let StructuredStatement::Semantic {
        statement: plain, ..
    } = statement
        && matches!(
            plain.kind,
            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
        )
    {
        return JoinReach::Exits;
    }
    match statement {
        StructuredStatement::Break { .. } | StructuredStatement::Continue { .. } => {
            JoinReach::Exits
        }
        StructuredStatement::Block { .. } => block_statements(statement)
            .iter()
            .fold(state, |current, child| {
                apply_assign(current, child, temp_id)
            }),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let then_state = join_then(state, sequence_assign(block_statements(then), temp_id));
            let else_state = match otherwise {
                Some(otherwise) => {
                    join_then(state, sequence_assign(block_statements(otherwise), temp_id))
                }
                None => state,
            };
            join_reach_join(then_state, else_state)
        }
        StructuredStatement::Switch { cases, default, .. } => {
            let mut arms = cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        return join_then(state, JoinReach::Unassigned);
                    };
                    join_then(state, sequence_assign(block_statements(body), temp_id))
                })
                .chain(std::iter::once(join_then(
                    state,
                    sequence_assign(block_statements(default), temp_id),
                )));
            let first = arms.next().expect("default 臂恒在");
            arms.fold(first, join_reach_join)
        }
        _ => state,
    }
}

/// C# `JoinThen`（lines 883-886）。
fn join_then(before: JoinReach, next: JoinReach) -> JoinReach {
    match next {
        JoinReach::Exits => JoinReach::Exits,
        JoinReach::Assigned => JoinReach::Assigned,
        JoinReach::Unassigned => before,
    }
}

/// C# `JoinReachJoin`（lines 888-893）。
fn join_reach_join(left: JoinReach, right: JoinReach) -> JoinReach {
    match (left, right) {
        (JoinReach::Exits, _) => right,
        (_, JoinReach::Exits) => left,
        (JoinReach::Assigned, JoinReach::Assigned) => JoinReach::Assigned,
        _ => JoinReach::Unassigned,
    }
}

/// C# `RewriteJoinStatement`（lines 895-945）。
fn rewrite_join_statement(
    statement: &StructuredStatement,
    iterator: &Arc<SemanticExpression>,
    temp_id: i32,
) -> Option<StructuredStatement> {
    let iterator_id = local_id(iterator.as_ref()).unwrap_or(-1);
    if let Some((_, target, value)) = semantic_assign(statement) {
        if local_id(target.as_ref()) == Some(temp_id) {
            if is_placeholder(value.as_ref()) || is_local(&peel(value.as_ref()), iterator_id) {
                return None;
            }
            let StructuredStatement::Semantic {
                statement: plain,
                evidence,
            } = statement
            else {
                unreachable!("semantic_assign 已确认 Semantic")
            };
            let _ = plain;
            let (plain_stmt, _, _) = semantic_assign(statement).unwrap();
            return Some(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: iterator.clone(),
                        value: plain_stmt_value(plain_stmt),
                    },
                    evidence: plain_stmt.evidence.clone(),
                },
                evidence: evidence.clone(),
            });
        }
        return Some(statement.clone());
    }
    match statement {
        StructuredStatement::Block { .. } => Some(rewrite_join_block(statement, iterator, temp_id)),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => {
            let rewritten_then = rewrite_join_block(then, iterator, temp_id);
            let rewritten_else = otherwise
                .as_ref()
                .map(|otherwise| rewrite_join_block(otherwise, iterator, temp_id));
            let else_field = match &rewritten_else {
                Some(else_stmt) if block_statements(else_stmt).is_empty() => None,
                Some(else_stmt) => Some(Box::new(else_stmt.clone())),
                None => None,
            };
            Some(StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(rewritten_then),
                otherwise: else_field,
                evidence: evidence.clone(),
            })
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => {
            let rewritten_cases: Vec<StructuredStatement> = cases
                .iter()
                .map(|item| {
                    let StructuredStatement::SwitchCase {
                        matches,
                        body,
                        evidence,
                        includes_default,
                    } = item
                    else {
                        return item.clone();
                    };
                    StructuredStatement::SwitchCase {
                        matches: matches.clone(),
                        body: Box::new(rewrite_join_block(body, iterator, temp_id)),
                        evidence: evidence.clone(),
                        includes_default: *includes_default,
                    }
                })
                .collect();
            Some(StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(rewritten_cases),
                default: Box::new(rewrite_join_block(default, iterator, temp_id)),
                evidence: evidence.clone(),
            })
        }
        _ => Some(statement.clone()),
    }
}

fn plain_stmt_value(statement: &SemanticStatement) -> Arc<SemanticExpression> {
    match &statement.kind {
        SemanticStatementKind::Assign { value, .. } => value.clone(),
        _ => unreachable!("Assign 已确认"),
    }
}

/// C# `RewriteJoinBlock`（lines 947-954）。
fn rewrite_join_block(
    block: &StructuredStatement,
    iterator: &Arc<SemanticExpression>,
    temp_id: i32,
) -> StructuredStatement {
    StructuredStatementFactory::block(
        block_statements(block)
            .iter()
            .filter_map(|item| rewrite_join_statement(item, iterator, temp_id)),
    )
}

/// C# `IsLocal`（line 956）。
fn is_local(expression: &SemanticExpression, id: i32) -> bool {
    local_id(expression) == Some(id)
}

/// C# `IsPlaceholder`（lines 959-963）。
fn is_placeholder(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref() == "Default" || name.as_ref() == "Uninitialized")
}

/// C# `TryUnitAdd`（lines 965-990）：返回被加 1 的那个局部表达式。
fn try_unit_add(value: &SemanticExpression) -> Option<Arc<SemanticExpression>> {
    let binary = peel_binary(&peel(value), "+")?;
    let left = peel(binary.0.as_ref());
    let right = peel(binary.1.as_ref());
    if local_id(&left).is_some() && is_one(&right) {
        return Some(left);
    }
    if local_id(&right).is_some() && is_one(&left) {
        return Some(right);
    }
    None
}

/// C# `IsOne`（line 992）。
fn is_one(expression: &SemanticExpression) -> bool {
    is_constant_integer(expression) == Some(1)
}

/// C# `IsConstantInteger`（lines 995-1029）。
fn is_constant_integer(expression: &SemanticExpression) -> Option<i64> {
    let peeled = peel(expression);
    if let SemanticExpressionKind::Constant { value: raw, .. } = &peeled.kind {
        return try_integer_value(raw);
    }
    // 常数之间的加减乘（代入初值之后的 `4 - 4`，偏置计数的首轮条件）：64 位上算，溢出或出了表达式的位宽就不算常数。
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "-" | "*") {
        return None;
    }
    let TypeConstraint::Integer { width, .. } = peeled.ty else {
        return None;
    };
    if !(width > 1 && width <= 64) {
        return None;
    }
    let left_value = is_constant_integer(left.as_ref())?;
    let right_value = is_constant_integer(right.as_ref())?;
    let result = match operator.as_ref() {
        "+" => left_value.checked_add(right_value)?,
        "-" => left_value.checked_sub(right_value)?,
        _ => left_value.checked_mul(right_value)?,
    };
    if width == 64 || (result >= -(1i64 << (width - 1)) && result < 1i64 << (width - 1)) {
        Some(result)
    } else {
        None
    }
}

/// C# `Peel`（lines 1031-1060）：仅剥离无损转换。
pub(crate) fn peel(expression: &SemanticExpression) -> Arc<SemanticExpression> {
    // 仅剥离无损转换，绝不剥离对变量的截断（如 (byte)n / (int)longBound）或可能改变值的显式用户转换，
    // 否则倒数循环 `byte c = (byte)n; do { Work(); c--; } while (c != 0);` 在 n=257 时会被改错为 257 次迭代！
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && matches!(
            operator.as_ref(),
            "zero_extend" | "sign_extend" | "int_convert" | "uint_convert"
        )
    {
        let narrowing = matches!(&expression.ty, TypeConstraint::Integer { width: dst, .. } if *dst > 0)
            && matches!(&operand.ty, TypeConstraint::Integer { width: src, .. } if *src > 0)
            && matches!((&expression.ty, &operand.ty),
                (TypeConstraint::Integer { width: dst, .. }, TypeConstraint::Integer { width: src, .. }) if *dst < *src);
        if !narrowing {
            return peel(operand.as_ref());
        }
    }

    // 对已经落入目标位宽范围内的常量截断（如首轮代入 `(int)0L`），截断前后值完全相同，可安全剥离。
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && matches!(operator.as_ref(), "truncate" | "cast")
        && matches!(operand.kind, SemanticExpressionKind::Constant { .. })
        && let TypeConstraint::Integer {
            width: target_width,
            signedness: target_sign,
            ..
        } = &expression.ty
        && *target_width > 0
        && *target_width <= 64
        && let Some(value) = SemanticConstants::try_int64(operand.as_ref())
        && constant_fits(value, *target_width, *target_sign)
    {
        return operand.clone();
    }

    Arc::new(expression.clone())
}

/// C# `ConstantFits`（lines 1062-1072）。
fn constant_fits(value: i64, width: i32, signedness: Signedness) -> bool {
    if width >= 64 {
        return signedness != Signedness::Unsigned || value >= 0;
    }
    if signedness == Signedness::Unsigned {
        value >= 0 && value < 1i64 << width
    } else {
        value >= -(1i64 << (width - 1)) && value < 1i64 << (width - 1)
    }
}

/// C# `RewriteTrailingBreak`（lines 1074-1098）。
fn rewrite_trailing_break(loop_stmt: StructuredStatement) -> StructuredStatement {
    if !matches!(loop_stmt, StructuredStatement::While { .. }) {
        return loop_stmt;
    }
    let StructuredStatement::While {
        condition,
        body,
        evidence,
    } = &loop_stmt
    else {
        unreachable!("matches 已确认 While")
    };
    if !matches!(
        &condition.kind,
        SemanticExpressionKind::Constant {
            value: ConstValue::Bool(true),
            ..
        }
    ) {
        return loop_stmt;
    }
    let statements = block_statements(body);
    if statements.is_empty() {
        return loop_stmt;
    }
    if !matches!(
        &statements[statements.len() - 1],
        StructuredStatement::If { .. }
    ) {
        return loop_stmt;
    }
    let StructuredStatement::If {
        condition: guard_condition,
        then: guard_then,
        otherwise: guard_else,
        evidence: guard_evidence,
    } = &statements[statements.len() - 1]
    else {
        unreachable!("matches 已确认 If")
    };
    if guard_else.is_some()
        || !(block_statements(guard_then).len() == 1
            && matches!(
                block_statements(guard_then)[0],
                StructuredStatement::Break { .. }
            ))
        || contains_continue(&statements[..statements.len() - 1])
    {
        return loop_stmt;
    }
    // 体中间别的 break 照样离开循环，continue 不行（见 C# 注释）。
    sink_induction_do_while(StructuredStatement::DoWhile {
        body: Box::new(StructuredStatementFactory::block(
            statements[..statements.len() - 1].iter().cloned(),
        )),
        condition: StructuredStatementFactory::negate(guard_condition),
        evidence: evidence.union(guard_evidence),
    })
}

// ---- 下层 helper（移植段依赖；C# 中位于 line 1800 之后，按 C# 行序实现） ----

/// C# `IsTrailingBoundReload`（lines 1800-1827）。
fn is_trailing_bound_reload(
    statements: &[StructuredStatement],
    index: usize,
    condition: &Arc<SemanticExpression>,
    end: usize,
) -> bool {
    let Some((_, target, value)) = semantic_assign(&statements[index]) else {
        return false;
    };
    let Some(bound_id) = local_id(target.as_ref()) else {
        return false;
    };
    if !is_pure_bound(value.as_ref())
        || !uses_local_arc(condition, bound_id)
        // 重读不依赖上界的旧值；`i = 1 + i` 是递推。
        || uses_local_arc(value, bound_id)
    {
        return false;
    }
    !statements[..index]
        .iter()
        .any(|item| uses_local_stmt(item, bound_id))
        && !statements[index + 1..end]
            .iter()
            .any(|item| uses_local_stmt(item, bound_id))
}

/// C# `TryAsBoundAtLeast`（lines 2801-2829）：整数比较收成 `bound >= threshold`。
pub(crate) fn try_as_bound_at_least(
    condition: &SemanticExpression,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let peeled = peel(condition);
    let SemanticExpressionKind::Binary { operator, .. } = &peeled.kind else {
        return None;
    };
    if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
        return None;
    }
    let (non_const, toward_bound, rhs) = try_const_side(&peeled)?;
    let (bound, offset) = try_split_offset(&non_const);
    let shifted = rhs.checked_sub(offset)?;
    let at_least = try_lower_bound(&toward_bound, shifted)?;
    Some((bound, at_least))
}

/// C# `TryConstSide`（lines 2831-2855）。
fn try_const_side(compare: &SemanticExpression) -> Option<(Arc<SemanticExpression>, String, i64)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &compare.kind
    else {
        return None;
    };
    if let Some(rhs) = is_constant_integer(right.as_ref()) {
        return Some((left.clone(), operator.to_string(), rhs));
    }
    if let Some(rhs) = is_constant_integer(left.as_ref()) {
        return Some((right.clone(), flip_compare(operator.as_ref()), rhs));
    }
    None
}

/// C# `TrySplitOffset`（lines 2857-2896）。
fn try_split_offset(expression: &Arc<SemanticExpression>) -> (Arc<SemanticExpression>, i64) {
    let peeled = peel(expression.as_ref());
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
        && operator.as_ref() == "-"
        && let Some(subtracted) = is_constant_integer(right.as_ref())
    {
        return (left.clone(), subtracted.wrapping_neg());
    }
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
        && operator.as_ref() == "+"
    {
        if let Some(added) = is_constant_integer(right.as_ref()) {
            return (left.clone(), added);
        }
        if let Some(leading) = is_constant_integer(left.as_ref()) {
            return (right.clone(), leading);
        }
    }
    (peeled, 0)
}

/// C# `TryLowerBound`（lines 2898-2917）。
fn try_lower_bound(op: &str, rhs: i64) -> Option<i64> {
    match op {
        ">=" => Some(rhs),
        ">" => {
            if rhs == i64::MAX {
                None
            } else {
                Some(rhs + 1)
            }
        }
        _ => None,
    }
}

/// C# `FlipCompare`（line 2919）。
fn flip_compare(op: &str) -> String {
    match op {
        "<" => ">".to_string(),
        "<=" => ">=".to_string(),
        ">" => "<".to_string(),
        ">=" => "<=".to_string(),
        _ => op.to_string(),
    }
}

/// C# `IsArithmetic`（lines 2966-2971）：不访存、不调用、不会抛（没有整数除法）的算式。
fn is_arithmetic(expression: &SemanticExpression) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .all(|item| {
            (match &item.kind {
                SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. } => {
                    !matches!(&item.ty, TypeConstraint::ManagedByRef { .. })
                }
                _ => false,
            }) || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "ptr.add" | "ptr.sub" | "ptr.subtract"))
                || matches!(&item.kind, SemanticExpressionKind::Binary { operator, .. }
                    if if matches!(
                        operator.as_ref(),
                        "/" | "%"
                            | "/u"
                            | "%u"
                            | "div"
                            | "rem"
                            | "udiv"
                            | "urem"
                            | "sdiv"
                            | "srem"
                            | "div.un"
                            | "rem.un"
                    ) {
                        matches!(operator.as_ref(), "/" | "%" | "div" | "rem")
                            && matches!(item.ty, TypeConstraint::Float { .. })
                    } else {
                        true
                    })
                || matches!(&item.kind, SemanticExpressionKind::Unary { operator, .. }
                    if matches!(operator.as_ref(), "truncate" | "sign_extend" | "zero_extend" | "-" | "~" | "!"))
        })
}

/// C# `WrittenLocals`（lines 2976-3072）。
fn written_locals(block: &StructuredStatement) -> HashSet<i32> {
    let mut written: HashSet<i32> = HashSet::new();
    visit_written(block, &mut written);
    written
}

fn note_written(statement: &SemanticStatement, written: &mut HashSet<i32>) {
    // `x = x`（出 SSA 留下的自拷贝）不改值，不算写。
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let Some(id) = local_id(target.as_ref())
        && !(matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if *source == id))
    {
        written.insert(id);
    }
    for call in SemanticExpressionWalk::all_statement(statement) {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            continue;
        };
        for (argument, ty) in arguments.iter().zip(parameter_types.iter()) {
            if matches!(ty, TypeConstraint::ManagedByRef { .. })
                && let Some(id) = local_id(argument)
            {
                written.insert(id);
            }
        }
    }
}

fn visit_written(statement: &StructuredStatement, written: &mut HashSet<i32>) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            note_written(statement, written);
        }
        StructuredStatement::Block { .. } => {
            for child in block_statements(statement) {
                visit_written(child, written);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            visit_written(then, written);
            if let Some(otherwise) = otherwise {
                visit_written(otherwise, written);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            visit_written(body, written);
        }
        StructuredStatement::For {
            initializer,
            extra_initializers,
            iterator,
            extra_iterators,
            body,
            ..
        } => {
            note_written(initializer, written);
            for extra in extra_initializers.iter() {
                note_written(extra, written);
            }
            note_written(iterator, written);
            for extra in extra_iterators.iter() {
                note_written(extra, written);
            }
            visit_written(body, written);
        }
        StructuredStatement::ForEach { item, body, .. } => {
            if let Some(item) = item
                && let Some(id) = local_id(item.as_ref())
            {
                written.insert(id);
            }
            visit_written(body, written);
        }
        StructuredStatement::Using { resource, body, .. } => {
            if let Some(id) = local_id(resource.as_ref()) {
                written.insert(id);
            }
            visit_written(body, written);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for arm in cases.iter() {
                let StructuredStatement::SwitchCase { body, .. } = arm else {
                    continue;
                };
                visit_written(body, written);
            }
            visit_written(default, written);
        }
        StructuredStatement::Try {
            body,
            handler,
            exception,
            catches,
            ..
        } => {
            visit_written(body, written);
            if let Some(caught) = exception
                && let Some(id) = local_id(caught.as_ref())
            {
                written.insert(id);
            }
            if !catches.is_empty() {
                for clause in statement.try_all_catches().iter() {
                    if let Some(caught) = &clause.exception
                        && let Some(id) = local_id(caught.as_ref())
                    {
                        written.insert(id);
                    }
                    visit_written(&clause.body, written);
                }
            } else {
                visit_written(handler, written);
            }
            if let Some(finally) = statement.try_effective_finally()
                && finally.as_ref() != handler.as_ref()
            {
                visit_written(&finally, written);
            }
        }
        _ => {}
    }
}

/// C# `AssignedLocals`（lines 3074-3083）。
fn assigned_locals(statement: &StructuredStatement) -> Vec<i32> {
    match semantic_assign(statement) {
        Some((_, target, _)) => local_id(target.as_ref()).into_iter().collect(),
        None => Vec::new(),
    }
}

/// C# `IsBoundExpression`（lines 3204-3208）在 `IsPureBound` 路径上未被移植段直接调用；
/// `IsPureBound` 本体见下（lines 3214-3232）。
pub(crate) fn is_pure_bound(expression: &SemanticExpression) -> bool {
    if is_pure(expression) {
        return true;
    }
    match &expression.kind {
        // 循环上界的重读：`list.Count` 在 IR 里是 `get_Count`，不是字段，但没有副作用，可以折进 for 条件。
        SemanticExpressionKind::Call {
            display_name,
            receiver,
            arguments,
            ..
        } if matches!(
            display_name.as_ref(),
            "get_Count" | "get_Length" | "Count" | "Length"
        ) && arguments.is_empty() =>
        {
            receiver.is_none()
                || receiver
                    .as_ref()
                    .is_some_and(|receiver| is_pure_bound(receiver.as_ref()))
        }
        SemanticExpressionKind::Call {
            display_name: name,
            receiver,
            arguments,
            ..
        } if name.as_ref() == "GetValues" => {
            (receiver.is_none()
                || receiver
                    .as_ref()
                    .is_some_and(|receiver| is_pure(receiver.as_ref())))
                && arguments.iter().all(|argument| is_pure(argument))
        }
        SemanticExpressionKind::Field { key, receiver, .. }
            if matches!(key.name.as_ref(), "Length" | "Count" | "_size") =>
        {
            receiver.is_none()
                || receiver
                    .as_ref()
                    .is_some_and(|receiver| is_pure_bound(receiver.as_ref()))
        }
        _ => false,
    }
}

/// C# `IsPure`（lines 3718-3739）。
fn is_pure(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } => true,
        SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Local { .. } => {
            !matches!(&expression.ty, TypeConstraint::ManagedByRef { .. })
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            let division_ok = if matches!(
                operator.as_ref(),
                "/" | "%"
                    | "/u"
                    | "%u"
                    | "div"
                    | "rem"
                    | "udiv"
                    | "urem"
                    | "sdiv"
                    | "srem"
                    | "div.un"
                    | "rem.un"
            ) {
                matches!(operator.as_ref(), "/" | "%" | "div" | "rem")
                    && matches!(expression.ty, TypeConstraint::Float { .. })
            } else {
                true
            };
            division_ok && is_pure(left.as_ref()) && is_pure(right.as_ref())
        }
        SemanticExpressionKind::Unary { operator, operand } => {
            !matches!(
                operator.as_ref(),
                "++" | "--"
                    | "post++"
                    | "post--"
                    | "pre_inc"
                    | "post_inc"
                    | "pre_dec"
                    | "post_dec"
                    | "&"
                    | "ref"
                    | "out"
                    | "byref"
                    | "cast"
                    | "unbox"
                    | "unbox_any"
                    | "box"
                    | "deref"
                    | "*"
                    | "checked_cast"
            ) && !operator.to_ascii_lowercase().contains("addr")
                && is_pure(operand.as_ref())
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } => {
            (name.starts_with("arm64.") || name.starts_with("ssa."))
                && arguments.iter().all(is_pure)
        }
        // 读字段与取元素没有副作用，而且它们要挪去的地方（循环条件）与原位置在每轮里是同一个时刻。
        SemanticExpressionKind::Field { receiver, .. } => {
            receiver.is_none() || receiver.as_ref().is_some_and(|r| is_pure(r.as_ref()))
        }
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            is_pure(array.as_ref())
                && is_pure(index.as_ref())
                && second
                    .as_ref()
                    .is_none_or(|second| is_pure(second.as_ref()))
                && extra_indices.iter().all(is_pure)
        }
        _ => false,
    }
}

/// C# `IsInteger`（lines 3237-3240）。
fn is_integer(expression: &SemanticExpression, expected: i64) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
        if try_integer_value(value) == Some(expected))
}

/// C# `TryInteger`（lines 3242-3262）在 `ConstValue` 面上的等价实现。
pub(crate) fn try_integer_value(value: &ConstValue) -> Option<i64> {
    match value {
        ConstValue::I8(v) => Some(*v as i64),
        ConstValue::I16(v) => Some(*v as i64),
        ConstValue::I32(v) => Some(*v as i64),
        ConstValue::I64(v) => Some(*v),
        ConstValue::U8(v) => Some(*v as i64),
        ConstValue::U16(v) => Some(*v as i64),
        ConstValue::U32(v) => Some(*v as i64),
        ConstValue::U64(v) if *v <= i64::MAX as u64 => Some(*v as i64),
        _ => None,
    }
}

/// C# `Writes`（lines 3382-3383）。
fn writes_stmt(statement: &StructuredStatement, local_id_value: i32) -> bool {
    StructuredLocalWrites::writes(statement, local_id_value)
}

/// C# `WritesParameter`（line 4162）。
fn writes_parameter(statement: &StructuredStatement, parameter_index: i32) -> bool {
    StructuredLocalWrites::writes_same(
        statement,
        &|expr| matches!(&expr.kind, SemanticExpressionKind::Parameter { index, .. } if *index == parameter_index),
    )
}

/// C# `HeadLabels`（lines 3559-3568）：语句表末尾连续的那几个标签。
fn head_labels(preceding: &[StructuredStatement]) -> HashSet<String> {
    let mut labels: HashSet<String> = HashSet::new();
    for statement in preceding.iter().rev() {
        let StructuredStatement::Label { name, .. } = statement else {
            break;
        };
        labels.insert(name.to_string());
    }
    labels
}

/// C# `JumpsToAny`（lines 3570-3586）。
fn jumps_to_any(statement: &StructuredStatement, labels: &HashSet<String>) -> bool {
    match statement {
        StructuredStatement::Goto { target_label, .. } => labels.contains(&**target_label),
        StructuredStatement::Block { .. } => block_statements(statement)
            .iter()
            .any(|item| jumps_to_any(item, labels)),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            jumps_to_any(then, labels)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| jumps_to_any(otherwise, labels))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => jumps_to_any(body, labels),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                jumps_to_any(body, labels)
            }) || jumps_to_any(default, labels)
        }
        StructuredStatement::Try { body, handler, .. } => {
            jumps_to_any(body, labels) || jumps_to_any(handler, labels)
        }
        _ => false,
    }
}

/// C# `ContainsContinue`（lines 3588-3619）。
fn contains_continue(statements: &[StructuredStatement]) -> bool {
    for statement in statements {
        if matches!(statement, StructuredStatement::Continue { .. }) {
            return true;
        }
        let hit = match statement {
            StructuredStatement::Block { .. } => contains_continue(block_statements(statement)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                contains_continue(block_statements(then))
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| contains_continue(block_statements(otherwise)))
            }
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| {
                    let StructuredStatement::SwitchCase { body, .. } = item else {
                        return false;
                    };
                    contains_continue(block_statements(body))
                }) || contains_continue(block_statements(default))
            }
            // try / catch / using 体里的 continue 同样作用于外面这层循环（finally / fault 里除外）。
            StructuredStatement::Try { .. } => {
                let StructuredStatement::Try { body, is_fault, .. } = statement else {
                    unreachable!("matched Try")
                };
                contains_continue(block_statements(body))
                    || (!*is_fault
                        && statement
                            .try_all_catches()
                            .iter()
                            .any(|clause| contains_continue(block_statements(&clause.body))))
            }
            StructuredStatement::Using { body, .. } => contains_continue(block_statements(body)),
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

/// C# `UsesLocal(SemanticExpression, int)`（lines 3712-3713）。
fn uses_local_arc(expression: &Arc<SemanticExpression>, local_id_value: i32) -> bool {
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .any(|node| local_id(node.as_ref()) == Some(local_id_value))
}

/// C# `UsesLocal(StructuredStatement, int)`（lines 3715-3716）。
fn uses_local_stmt(statement: &StructuredStatement, local_id_value: i32) -> bool {
    StructuredExpressionWalk::all(statement)
        .iter()
        .any(|node| local_id(node.as_ref()) == Some(local_id_value))
}

/// C# `Substitute`（lines 3758-3765）。
pub(crate) fn substitute(
    expression: &Arc<SemanticExpression>,
    substitutions: &HashMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    SemanticExpressionMap::map(expression.clone(), &|node| {
        if let Some(id) = local_id(node.as_ref())
            && let Some(replacement) = substitutions.get(&id)
        {
            replacement.clone()
        } else {
            node
        }
    })
}

// ---- TryCreateFor 一族（C# lines 1670-1873、3803-3857） ----

/// C# `TryLoopStep`（lines 1685-1725）。
fn try_loop_step(
    statements: &[StructuredStatement],
    condition: &Arc<SemanticExpression>,
) -> Option<(
    Arc<SemanticExpression>,
    SemanticStatement,
    Vec<StructuredStatement>,
)> {
    let length = statements.len();
    let trailing_continue =
        length >= 1 && matches!(statements[length - 1], StructuredStatement::Continue { .. });
    let mut end = if trailing_continue {
        length - 1
    } else {
        length
    };
    let reload_end = end;
    while end > 0 && is_trailing_bound_reload(statements, end - 1, condition, end) {
        end -= 1;
    }
    if end < 1 {
        return None;
    }
    let (assign_stmt, target, _) = semantic_assign(&statements[end - 1])?;
    let local_id_value = local_id(target.as_ref())?;
    let mut assign = assign_stmt.clone();
    let iterator = target.clone();
    if !is_induction(&assign, local_id_value)
        && let Some(normalized) = copy_induction(statements, end - 1, &assign, local_id_value)
    {
        assign = normalized;
    }
    if !is_induction(&assign, local_id_value)
        || !uses_local_arc(condition, local_id_value)
        || statements[end..reload_end]
            .iter()
            .any(|item| uses_local_stmt(item, local_id_value))
    {
        return None;
    }
    let step_index = end - 1;
    let continue_index: Option<usize> = if trailing_continue {
        Some(length - 1)
    } else {
        None
    };
    let body: Vec<StructuredStatement> = statements
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != step_index && Some(*index) != continue_index)
        .map(|(_, item)| item.clone())
        .collect();
    Some((iterator, assign, body))
}

/// C# `CopyInduction`（lines 1727-1767）。
fn copy_induction(
    statements: &[StructuredStatement],
    step_index: usize,
    step: &SemanticStatement,
    local_id_value: i32,
) -> Option<SemanticStatement> {
    let (_, step_target, step_value) = semantic_assign_stmt(step)?;
    let peeled = peel(step_value.as_ref());
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "-") {
        return None;
    }
    let peeled_left = peel(left.as_ref());
    let peeled_right = peel(right.as_ref());
    let (copy_expr, replace_left) = match (&peeled_left.kind, &peeled_right.kind, operator.as_ref())
    {
        (SemanticExpressionKind::Local { .. }, SemanticExpressionKind::Constant { .. }, _) => {
            (peeled_left.clone(), true)
        }
        (SemanticExpressionKind::Constant { .. }, SemanticExpressionKind::Local { .. }, "+") => {
            (peeled_right.clone(), false)
        }
        _ => return None,
    };
    let copy_id = local_id(copy_expr.as_ref())?;
    if copy_id == local_id_value {
        return None;
    }
    let mut replaced_owned = (*peeled).clone();
    if let SemanticExpressionKind::Binary {
        left: slot_left,
        right: slot_right,
        ..
    } = &mut replaced_owned.kind
    {
        if replace_left {
            *slot_left = step_target.clone();
        } else {
            *slot_right = step_target.clone();
        }
    }
    let replaced = Arc::new(replaced_owned);
    for index in (0..step_index).rev() {
        if let Some((_, target, value)) = semantic_assign(&statements[index])
            && local_id(target.as_ref()) == Some(copy_id)
        {
            return if is_copy_of(value.as_ref(), local_id_value) {
                Some(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: step_target.clone(),
                        value: replaced,
                    },
                    evidence: step.evidence.clone(),
                })
            } else {
                None
            };
        }
        if writes_stmt(&statements[index], copy_id)
            || writes_stmt(&statements[index], local_id_value)
        {
            return None;
        }
    }
    None
}

/// C# `CopyInduction.IsCopyOf`（lines 1760-1765）。
fn is_copy_of(value: &SemanticExpression, id: i32) -> bool {
    match &value.kind {
        SemanticExpressionKind::Local { id: copied, .. } => *copied == id,
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "sign_extend" | "zero_extend") =>
        {
            local_id(operand.as_ref()) == Some(id)
        }
        _ => false,
    }
}

/// C# `TryFinishFor`（lines 1775-1808）。
fn try_finish_for(
    preceding: &[StructuredStatement],
    following: &[StructuredStatement],
    local_id_value: i32,
    condition: &Arc<SemanticExpression>,
    iterator_step: &SemanticStatement,
    body: Vec<StructuredStatement>,
    loop_evidence: &EvidenceSet,
) -> Option<(StructuredStatement, i32, bool)> {
    let initializer_index = try_find_initializer(preceding, local_id_value)?;
    let (initializer, _, _) = semantic_assign(&preceding[initializer_index])?;
    let initializer = initializer.clone();
    // 查找循环在 break 之后还要用下标（switch / 越界判断）。
    let keep_initializer = following
        .iter()
        .any(|item| uses_local_stmt(item, local_id_value));
    let (_, _, init_value) = semantic_assign_stmt(&initializer)?;
    if keep_initializer && !is_pure(init_value.as_ref()) {
        return None;
    }
    Some((
        StructuredStatement::For {
            initializer: initializer.clone(),
            condition: condition.clone(),
            iterator: iterator_step.clone(),
            body: Box::new(StructuredStatementFactory::block(body)),
            evidence: initializer
                .evidence
                .union(loop_evidence)
                .union(&iterator_step.evidence),
            extra_initializers: Arc::from(Vec::<SemanticStatement>::new()),
            extra_iterators: Arc::from(Vec::<SemanticStatement>::new()),
        },
        initializer_index as i32,
        keep_initializer,
    ))
}

/// C# `TryFindInitializer`（lines 3279-3316）。
fn try_find_initializer(preceding: &[StructuredStatement], local_id_value: i32) -> Option<usize> {
    for index in (0..preceding.len()).rev() {
        // 标签是别处的落点：初值挪过它，从那里进来就会多执行（或漏执行）一次初始化。
        if matches!(preceding[index], StructuredStatement::Label { .. }) {
            break;
        }
        let Some((_, target, value)) = semantic_assign(&preceding[index]) else {
            if uses_local_stmt(&preceding[index], local_id_value) {
                break;
            }
            continue;
        };
        let between = &preceding[index + 1..];
        if local_id(target.as_ref()) == Some(local_id_value) {
            let ok = if is_pure(value.as_ref()) {
                can_move_down(value.as_ref(), between)
            } else {
                between.is_empty()
            };
            return if ok { Some(index) } else { None };
        }
        if uses_local_stmt(&preceding[index], local_id_value) {
            break;
        }
    }
    None
}

/// C# `CanMoveDown`（lines 3323-3345）。
fn can_move_down(value: &SemanticExpression, between: &[StructuredStatement]) -> bool {
    if between.is_empty() {
        return true;
    }
    let all = expressions_of(value);
    if all.iter().any(|item| {
        matches!(
            item.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        )
    }) {
        return false;
    }
    let read: HashSet<i32> = all
        .iter()
        .filter_map(|item| local_id(item.as_ref()))
        .collect();
    read.is_empty()
        || !between
            .iter()
            .any(|statement| read.iter().any(|id| writes_stmt(statement, *id)))
}

/// C# `Expressions`（lines 3398-3422）：表达式及其子表达式（按 C# 的子项表）。
fn expressions_of(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    let mut output: Vec<Arc<SemanticExpression>> = Vec::new();
    collect_expressions(&Arc::new(expression.clone()), &mut output);
    output
}

fn collect_expressions(
    expression: &Arc<SemanticExpression>,
    output: &mut Vec<Arc<SemanticExpression>>,
) {
    output.push(expression.clone());
    for child in expression_children(expression.as_ref()) {
        collect_expressions(&child, output);
    }
}

fn expression_children(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Binary { left, right, .. } => {
            vec![left.clone(), right.clone()]
        }
        SemanticExpressionKind::Unary { operand, .. } => vec![operand.clone()],
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => vec![receiver.clone()],
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            let mut children = vec![array.clone(), index.clone()];
            if extra_indices.is_empty() {
                if let Some(trailing) = second {
                    children.push(trailing.clone());
                }
            } else {
                if let Some(trailing) = second {
                    children.push(trailing.clone());
                }
                children.extend(extra_indices.iter().map(|item| Arc::new(item.clone())));
            }
            children
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            let mut children: Vec<Arc<SemanticExpression>> = Vec::new();
            if let Some(target) = receiver {
                children.push(target.clone());
            }
            children.extend(arguments.iter().map(|arg| Arc::new(arg.clone())));
            children
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
            arguments.iter().map(|arg| Arc::new(arg.clone())).collect()
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            arguments.iter().map(|arg| Arc::new(arg.clone())).collect()
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            let mut children = vec![length.clone()];
            children.extend(extra_lengths.iter().map(|arg| Arc::new(arg.clone())));
            children.extend(elements.iter().map(|arg| Arc::new(arg.clone())));
            children
        }
        _ => Vec::new(),
    }
}

/// C# `IsInduction`（lines 3429-3453）。
fn is_induction(iterator_step: &SemanticStatement, local_id_value: i32) -> bool {
    let Some((_, _, value)) = semantic_assign_stmt(iterator_step) else {
        return false;
    };
    let peeled = peel(value.as_ref());
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return false;
    };
    let peeled_left = peel(left.as_ref());
    let peeled_right = peel(right.as_ref());
    let left_is_const = matches!(peeled_left.kind, SemanticExpressionKind::Constant { .. });
    let right_is_const = matches!(peeled_right.kind, SemanticExpressionKind::Constant { .. });
    (operator.as_ref() == "+"
        && ((local_id(&peeled_left) == Some(local_id_value) && right_is_const)
            || (local_id(&peeled_right) == Some(local_id_value) && left_is_const)))
        || (operator.as_ref() == "-"
            && local_id(&peeled_left) == Some(local_id_value)
            && right_is_const)
}

/// C# `IsUnitIncrement`（lines 3455-3466）。
fn is_unit_increment(iterator_step: &SemanticStatement, local_id_value: i32) -> bool {
    let Some((_, _, value)) = semantic_assign_stmt(iterator_step) else {
        return false;
    };
    let peeled = peel(value.as_ref());
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return false;
    };
    if operator.as_ref() != "+" {
        return false;
    }
    let peeled_left = peel(left.as_ref());
    let peeled_right = peel(right.as_ref());
    (local_id(&peeled_left) == Some(local_id_value) && is_integer(&peeled_right, 1))
        || (local_id(&peeled_right) == Some(local_id_value) && is_integer(&peeled_left, 1))
}

/// C# `TryStripContinueSteps` 的 `Strip`（lines 3813-3841）。
fn strip_continue_steps_seq(
    statements: &[StructuredStatement],
    current_try_depth: i32,
    step: &SemanticStatement,
    iterator_id: i32,
    complete: &mut bool,
) -> Vec<StructuredStatement> {
    let mut output: Vec<StructuredStatement> = Vec::new();
    for statement in statements {
        if !matches!(statement, StructuredStatement::Continue { .. }) {
            output.push(strip_continue_nested(
                statement,
                current_try_depth,
                step,
                iterator_id,
                complete,
            ));
            continue;
        }
        let mut at: i32 = output.len() as i32 - 1;
        let mut may_throw = false;
        while at >= 0
            && matches!(
                &output[at as usize],
                StructuredStatement::Semantic { statement, .. }
                    if matches!(
                        statement.kind,
                        SemanticStatementKind::Assign { .. }
                            | SemanticStatementKind::Expression { .. }
                    )
            )
            && !uses_local_stmt(&output[at as usize], iterator_id)
        {
            may_throw |= !is_register_only(&output[at as usize]);
            at -= 1;
        }
        if at >= 0
            && is_step_copy(&output[at as usize], step)
            && !(may_throw && current_try_depth > 0)
        {
            output.remove(at as usize);
        } else {
            *complete = false;
        }
        output.push(statement.clone());
    }
    output
}

/// C# `TryStripContinueSteps` 的 `Nested`（lines 3843-3870）。
fn strip_continue_nested(
    statement: &StructuredStatement,
    current_try_depth: i32,
    step: &SemanticStatement,
    iterator_id: i32,
    complete: &mut bool,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => {
            StructuredStatementFactory::block(strip_continue_steps_seq(
                block_statements(statement),
                current_try_depth,
                step,
                iterator_id,
                complete,
            ))
        }
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(StructuredStatementFactory::block(strip_continue_steps_seq(
                block_statements(then),
                current_try_depth,
                step,
                iterator_id,
                complete,
            ))),
            otherwise: otherwise.as_ref().map(|otherwise| {
                Box::new(StructuredStatementFactory::block(strip_continue_steps_seq(
                    block_statements(otherwise),
                    current_try_depth,
                    step,
                    iterator_id,
                    complete,
                )))
            }),
            evidence: evidence.clone(),
        },
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(
                cases
                    .iter()
                    .map(|item| {
                        let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } = item
                        else {
                            return item.clone();
                        };
                        StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(StructuredStatementFactory::block(
                                strip_continue_steps_seq(
                                    block_statements(body),
                                    current_try_depth,
                                    step,
                                    iterator_id,
                                    complete,
                                ),
                            )),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(StructuredStatementFactory::block(strip_continue_steps_seq(
                block_statements(default),
                current_try_depth,
                step,
                iterator_id,
                complete,
            ))),
            evidence: evidence.clone(),
        },
        StructuredStatement::Try {
            catches, finally, ..
        } => {
            let StructuredStatement::Try {
                body,
                handler,
                evidence,
                exception,
                catch_type,
                is_finally,
                catches: catches_field,
                finally: finally_field,
                is_fault,
            } = statement
            else {
                unreachable!("matched Try")
            };
            let _ = (catches, finally);
            StructuredStatement::Try {
                body: Box::new(StructuredStatementFactory::block(strip_continue_steps_seq(
                    block_statements(body),
                    current_try_depth + 1,
                    step,
                    iterator_id,
                    complete,
                ))),
                handler: if *is_finally || *is_fault {
                    handler.clone()
                } else {
                    Box::new(StructuredStatementFactory::block(strip_continue_steps_seq(
                        block_statements(handler),
                        current_try_depth,
                        step,
                        iterator_id,
                        complete,
                    )))
                },
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches_field.is_empty() {
                    catches_field.clone()
                } else {
                    Arc::from(
                        catches_field
                            .iter()
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Box::new(StructuredStatementFactory::block(
                                    strip_continue_steps_seq(
                                        block_statements(&clause.body),
                                        current_try_depth,
                                        step,
                                        iterator_id,
                                        complete,
                                    ),
                                )),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally_field.clone(),
                is_fault: *is_fault,
            }
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => StructuredStatement::Using {
            resource: resource.clone(),
            initializer: initializer.clone(),
            body: Box::new(StructuredStatementFactory::block(strip_continue_steps_seq(
                block_statements(body),
                current_try_depth + 1,
                step,
                iterator_id,
                complete,
            ))),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        },
        _ => statement.clone(),
    }
}

/// C# `IsStepCopy`（lines 3872-3875）。
fn is_step_copy(statement: &StructuredStatement, step: &SemanticStatement) -> bool {
    let Some((_, target, value)) = semantic_assign(statement) else {
        return false;
    };
    let Some((_, step_target, step_value)) = semantic_assign_stmt(step) else {
        return false;
    };
    StructuralEquality::equal_expression(target, step_target)
        && StructuralEquality::equal_expression(value, step_value)
}

/// C# `IsRegisterOnly`（lines 3881-3891）。
fn is_register_only(statement: &StructuredStatement) -> bool {
    let StructuredStatement::Semantic {
        statement: plain, ..
    } = statement
    else {
        return false;
    };
    if !matches!(
        plain.kind,
        SemanticStatementKind::Assign { .. } | SemanticStatementKind::Expression { .. }
    ) {
        return false;
    }
    StructuredExpressionWalk::all(statement)
        .iter()
        .all(|expression| match &expression.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => {
                !matches!(&expression.ty, TypeConstraint::ManagedByRef { .. })
            }
            SemanticExpressionKind::Binary { operator, .. } => {
                if matches!(
                    operator.as_ref(),
                    "/" | "%"
                        | "/u"
                        | "%u"
                        | "div"
                        | "rem"
                        | "udiv"
                        | "urem"
                        | "sdiv"
                        | "srem"
                        | "div.un"
                        | "rem.un"
                ) {
                    matches!(operator.as_ref(), "/" | "%" | "div" | "rem")
                        && matches!(expression.ty, TypeConstraint::Float { .. })
                } else {
                    true
                }
            }
            SemanticExpressionKind::Unary { operator, .. } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                        | "&"
                        | "ref"
                        | "out"
                        | "byref"
                        | "cast"
                        | "unbox"
                        | "unbox_any"
                        | "box"
                        | "deref"
                        | "*"
                        | "checked_cast"
                ) && !operator.to_ascii_lowercase().contains("addr")
            }
            _ => false,
        })
}

// ---- TryCountdownFor / TryShadowCountdownFor 一族（C# lines 1243-1260、1400-1424） ----

/// C# `TryCountdownFor.ContinuesThisLoop`（lines 1243-1258）。
fn continues_this_loop(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Continue { .. } => true,
        StructuredStatement::Block { .. } => {
            block_statements(statement).iter().any(continues_this_loop)
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            continues_this_loop(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| continues_this_loop(otherwise))
        }
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                continues_this_loop(body)
            }) || continues_this_loop(default)
        }
        StructuredStatement::Try { body, is_fault, .. } => {
            continues_this_loop(body)
                || (!*is_fault
                    && statement
                        .try_all_catches()
                        .iter()
                        .any(|clause| continues_this_loop(&clause.body)))
        }
        StructuredStatement::Using { body, .. } => continues_this_loop(body),
        // 嵌套循环里的 continue 属于那层循环；goto / 标签可能跳回循环头，一律不收。
        StructuredStatement::Goto { .. } | StructuredStatement::Label { .. } => true,
        _ => false,
    }
}

/// C# `TryCountdownFor.WritesParameter`（lines 1260-1285，本地静态面）。
fn countdown_writes_parameter(statement: &StructuredStatement, index: i32) -> bool {
    match statement {
        StructuredStatement::Semantic {
            statement: plain, ..
        } => {
            if let Some((_, target, _)) = semantic_assign_stmt(plain)
                && parameter_index(target.as_ref()) == Some(index)
            {
                return true;
            }
            SemanticExpressionWalk::all_statement(plain)
                .iter()
                .any(|item| {
                    matches!(&item.kind, SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "&" | "ref" | "out")
                        && parameter_index(operand.as_ref()) == Some(index))
                })
        }
        StructuredStatement::Block { .. } => block_statements(statement)
            .iter()
            .any(|item| countdown_writes_parameter(item, index)),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            countdown_writes_parameter(then, index)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| countdown_writes_parameter(otherwise, index))
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            countdown_writes_parameter(body, index)
        }
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            ..
        } => {
            countdown_writes_parameter(body, index)
                || matches!(semantic_assign_stmt(initializer), Some((_, target, _))
                    if parameter_index(target.as_ref()) == Some(index))
                || matches!(semantic_assign_stmt(iterator), Some((_, target, _))
                    if parameter_index(target.as_ref()) == Some(index))
        }
        StructuredStatement::ForEach { body, .. } => countdown_writes_parameter(body, index),
        StructuredStatement::Using { body, .. } => countdown_writes_parameter(body, index),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                countdown_writes_parameter(body, index)
            }) || countdown_writes_parameter(default, index)
        }
        StructuredStatement::Try { body, handler, .. } => {
            countdown_writes_parameter(body, index) || countdown_writes_parameter(handler, index)
        }
        _ => false,
    }
}

fn parameter_index(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Parameter { index, .. } => Some(*index),
        _ => None,
    }
}

/// C# `TryShadowCountdownFor.EntryImplied`（lines 1400-1420）。
fn entry_implied(
    needed: &SemanticExpression,
    guard: Option<&EntryGuard>,
    before: &[StructuredStatement],
) -> bool {
    let Some((needed_bound, needed_at_least)) = try_as_bound_at_least(needed) else {
        return false;
    };
    let Some(needed_id) = local_id(needed_bound.as_ref()) else {
        return false;
    };
    let mut facts: Vec<Arc<SemanticExpression>> = Vec::new();
    if let Some(guard) = guard
        && !before.iter().any(|item| writes_stmt(item, needed_id))
    {
        facts.extend(split_condition(&guard.condition));
    }
    for index in 0..before.len() {
        if let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = &before[index]
            && otherwise.is_none()
            && StructuredContinuation::ends_with_transfer(then)
            && !before[index + 1..]
                .iter()
                .any(|item| writes_stmt(item, needed_id))
        {
            facts.extend(split_condition(&StructuredStatementFactory::negate(
                condition,
            )));
        }
    }
    facts.iter().any(|fact| {
        matches!(try_as_bound_at_least(fact.as_ref()), Some((known, known_at_least))
            if known_at_least >= needed_at_least && same_bound(&known, &needed_bound))
    })
}

/// C# `TryShadowCountdownFor.Split`（line 1422-1424）／`FactsProveEntry.Conjuncts` 同形。
fn split_condition(condition: &Arc<SemanticExpression>) -> Vec<Arc<SemanticExpression>> {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
        && operator.as_ref() == "&&"
    {
        let mut parts = split_condition(left);
        parts.extend(split_condition(right));
        parts
    } else {
        vec![condition.clone()]
    }
}

/// C# `Type is TypeConstraint.Integer { Signedness: Signedness.Unsigned }` 面。
fn is_unsigned_integer_expr(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    )
}

/// C# `IsUnsigned` 在比较两侧类型上的面（既有面只认 Binary；此处供守卫检查）。
fn is_unsigned_integer_ty(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    )
}

// ---- TryCreateAffineDerivedFor 一族（C# lines 1598-1670） ----

/// C# `TryAffineBaseMinusConstant`（lines 1598-1617）。
fn try_affine_base_minus_constant(
    expression: &SemanticExpression,
) -> Option<(Arc<SemanticExpression>, i64)> {
    let peeled = peel(expression);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return None;
    };
    if operator.as_ref() != "-" {
        return None;
    }
    let base = peel(left.as_ref());
    if local_id(base.as_ref()).is_none() {
        return None;
    }
    let bias = is_constant_integer(right.as_ref())?;
    Some((base, bias))
}

/// C# `IsAffineBoundGuard`（lines 1619-1639）。
fn is_affine_bound_guard(expression: &SemanticExpression, index_id: i32) -> bool {
    let peeled = peel(expression);
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return false;
    };
    if !matches!(operator.as_ref(), ">=" | ">" | "<=" | "<") {
        return false;
    }
    let peeled_left = peel(left.as_ref());
    let peeled_right = peel(right.as_ref());
    if local_id(&peeled_left) == Some(index_id) {
        !uses_local_arc(&peeled_right, index_id)
    } else {
        local_id(&peeled_right) == Some(index_id) && !uses_local_arc(&peeled_left, index_id)
    }
}

/// C# `TryFindConstantInitializer`（lines 1641-1670）。
fn try_find_constant_initializer(
    preceding: &[StructuredStatement],
    local_id_value: i32,
    expected: i64,
) -> Option<usize> {
    for index in (0..preceding.len()).rev() {
        if let Some((_, target, value)) = semantic_assign(&preceding[index])
            && local_id(target.as_ref()) == Some(local_id_value)
        {
            return if is_constant_integer(value.as_ref()) == Some(expected) {
                Some(index)
            } else {
                None
            };
        }
        if uses_local_stmt(&preceding[index], local_id_value)
            || writes_stmt(&preceding[index], local_id_value)
        {
            break;
        }
    }
    None
}

// ---- SinkInduction 一族（C# lines 1885-2041、3436-3560） ----

/// C# `TrySinkInduction`（lines 1885-1924）。
fn try_sink_induction(
    condition: &Arc<SemanticExpression>,
    body: &[StructuredStatement],
) -> Option<Vec<StructuredStatement>> {
    let (iterator_id, step_index) = try_find_induction_step(condition, body)?;
    if step_index + 1 == body.len() {
        return None;
    }
    let suffix = &body[step_index + 1..];
    let prefix = &body[..step_index];
    if suffix.iter().any(|item| {
        writes_stmt(item, iterator_id)
            || contains_break(&[item.clone()])
            || contains_continue(&[item.clone()])
            || leaves_body(item)
            || has_non_array_index_use_stmt(item, iterator_id)
    }) {
        return None;
    }
    if suffix
        .iter()
        .any(|item| has_array_index_use_stmt(item, iterator_id))
        && !prefix
            .iter()
            .any(|item| has_array_index_use_stmt(item, iterator_id))
    {
        return None;
    }
    let mut statements: Vec<StructuredStatement> = body.iter().cloned().collect();
    let delta = step_delta(&statements[step_index], iterator_id)?;
    let step = statements.remove(step_index);
    // 后缀原来在步进之后执行，读到的 i 是步进后的值：挪到步进之前，那些读换成 i + d（d 为步进量）。
    for index in step_index..statements.len() {
        let advanced = advance(&statements[index], iterator_id, delta);
        statements[index] = advanced;
    }
    statements.push(step);
    Some(statements)
}

/// C# `StepDelta`（lines 1926-1943）。
fn step_delta(step: &StructuredStatement, local_id_value: i32) -> Option<i64> {
    let (_, _, value) = semantic_assign(step)?;
    let peeled = peel(value.as_ref());
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "-") {
        return None;
    }
    let peeled_left = peel(left.as_ref());
    let peeled_right = peel(right.as_ref());
    let const_value = |expr: &SemanticExpression| -> Option<i64> {
        match &expr.kind {
            SemanticExpressionKind::Constant { value, .. } => try_integer_value(value),
            _ => None,
        }
    };
    match operator.as_ref() {
        "+" if local_id(&peeled_left) == Some(local_id_value) => const_value(&peeled_right),
        "+" if local_id(&peeled_right) == Some(local_id_value) => const_value(&peeled_left),
        "-" if local_id(&peeled_left) == Some(local_id_value) => {
            let subtracted = const_value(&peeled_right)?;
            if subtracted == i64::MIN {
                None
            } else {
                Some(-subtracted)
            }
        }
        _ => None,
    }
}

/// C# `Advance`（lines 1945-1983）：语句里对 i 的读换成 `i + delta`，紧挨着的 `(i + delta) ± c` 折成一个常数偏移。
fn advance(
    statement: &StructuredStatement,
    local_id_value: i32,
    delta: i64,
) -> StructuredStatement {
    let state: RefCell<(
        Option<Arc<SemanticExpression>>,
        Option<Arc<SemanticExpression>>,
    )> = RefCell::new((None, None));
    StructuredExpressionMap::map(
        statement,
        &|node: Arc<SemanticExpression>| {
            if local_id(node.as_ref()) == Some(local_id_value) {
                let mut state = state.borrow_mut();
                if state.0.is_none() {
                    state.1 = Some(node.clone());
                    state.0 = Some(Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("+"),
                            left: node.clone(),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: ConstValue::I64(delta),
                                    written_to_register: false,
                                },
                                ty: node.ty.clone(),
                                evidence: node.evidence.clone(),
                            }),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    }));
                }
                return state.0.clone().expect("shifted 已置");
            }
            let (shifted, original) = {
                let state = state.borrow();
                (state.0.clone(), state.1.clone())
            };
            if let (Some(shifted), Some(original)) = (shifted, original)
                && let SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } = &node.kind
                && matches!(operator.as_ref(), "+" | "-")
                && Arc::ptr_eq(left, &shifted)
                && let SemanticExpressionKind::Constant { value, .. } = &right.kind
                && let Some(offset) = try_integer_value(value)
            {
                let total = if operator.as_ref() == "+" {
                    delta.checked_add(offset)
                } else {
                    delta.checked_sub(offset)
                };
                let Some(total) = total else {
                    return node;
                };
                if total == 0 {
                    return original;
                }
                let mut folded = (*node).clone();
                if let SemanticExpressionKind::Binary {
                    operator: folded_op,
                    left: folded_left,
                    right: folded_right,
                } = &mut folded.kind
                {
                    *folded_op = Arc::from("+");
                    *folded_left = original;
                    *folded_right = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(total),
                            written_to_register: false,
                        },
                        ty: right.ty.clone(),
                        evidence: right.evidence.clone(),
                    });
                }
                return Arc::new(folded);
            }
            node
        },
        None::<&fn(&SemanticStatement) -> SemanticStatement>,
    )
}

/// C# `TryFindInductionStep`（lines 1985-2011）。
fn try_find_induction_step(
    condition: &Arc<SemanticExpression>,
    body: &[StructuredStatement],
) -> Option<(i32, usize)> {
    let mut found: Option<(i32, usize)> = None;
    let mut count = 0;
    for (index, item) in body.iter().enumerate() {
        let Some((assign_stmt, target, _)) = semantic_assign(item) else {
            continue;
        };
        let Some(id) = local_id(target.as_ref()) else {
            continue;
        };
        if !is_induction(assign_stmt, id) || !uses_local_arc(condition, id) {
            continue;
        }
        found = Some((id, index));
        count += 1;
    }
    if count == 1 { found } else { None }
}

/// C# `ContainsBreak`（lines 3468-3496）。
fn contains_break(statements: &[StructuredStatement]) -> bool {
    for statement in statements {
        if matches!(statement, StructuredStatement::Break { .. }) {
            return true;
        }
        let hit = match statement {
            StructuredStatement::Block { .. } => contains_break(block_statements(statement)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                contains_break(block_statements(then))
                    || otherwise
                        .as_ref()
                        .is_some_and(|otherwise| contains_break(block_statements(otherwise)))
            }
            StructuredStatement::Try { .. } => {
                let StructuredStatement::Try { body, .. } = statement else {
                    unreachable!("matched Try")
                };
                contains_break(block_statements(body))
                    || statement
                        .try_all_catches()
                        .iter()
                        .any(|clause| contains_break(block_statements(&clause.body)))
                    || statement
                        .try_effective_finally()
                        .as_ref()
                        .is_some_and(|fin| contains_break(block_statements(fin)))
            }
            StructuredStatement::Using { body, .. } => contains_break(block_statements(body)),
            _ => false,
        };
        if hit {
            return true;
        }
    }
    false
}

/// C# `LeavesBody`（lines 3498-3514）。
fn leaves_body(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Goto { .. } => true,
        StructuredStatement::Semantic {
            statement: plain, ..
        } => matches!(
            plain.kind,
            SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
        ),
        StructuredStatement::Block { .. } => block_statements(statement).iter().any(leaves_body),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            block_statements(then).iter().any(leaves_body)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| block_statements(otherwise).iter().any(leaves_body))
        }
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                block_statements(body).iter().any(leaves_body)
            }) || block_statements(default).iter().any(leaves_body)
        }
        StructuredStatement::Using { body, .. } => block_statements(body).iter().any(leaves_body),
        StructuredStatement::Try { .. } => try_all_blocks(statement)
            .iter()
            .any(|block| block_statements(block).iter().any(leaves_body)),
        StructuredStatement::While { .. }
        | StructuredStatement::DoWhile { .. }
        | StructuredStatement::For { .. }
        | StructuredStatement::ForEach { .. } => {
            jumps_to_any(statement, &all_labels_targeted(statement))
        }
        _ => false,
    }
}

/// C# `AllLabelsTargeted`（lines 3516-3557）。
fn all_labels_targeted(statement: &StructuredStatement) -> HashSet<String> {
    let mut labels: HashSet<String> = HashSet::new();
    fn visit(item: &StructuredStatement, labels: &mut HashSet<String>) {
        match item {
            StructuredStatement::Goto { target_label, .. } => {
                labels.insert(target_label.to_string());
            }
            StructuredStatement::Block { .. } => {
                for child in block_statements(item) {
                    visit(child, labels);
                }
            }
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                visit(then, labels);
                if let Some(otherwise) = otherwise {
                    visit(otherwise, labels);
                }
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. } => visit(body, labels),
            StructuredStatement::Switch { cases, default, .. } => {
                for arm in cases.iter() {
                    let StructuredStatement::SwitchCase { body, .. } = arm else {
                        continue;
                    };
                    visit(body, labels);
                }
                visit(default, labels);
            }
            StructuredStatement::Try { body, handler, .. } => {
                visit(body, labels);
                visit(handler, labels);
            }
            _ => {}
        }
    }
    visit(statement, &mut labels);
    labels
}

/// C# `HasArrayIndexUse(StructuredStatement, int)`（lines 3621-3640）。
fn has_array_index_use_stmt(statement: &StructuredStatement, local_id_value: i32) -> bool {
    match statement {
        StructuredStatement::Semantic {
            statement: plain, ..
        } => match &plain.kind {
            SemanticStatementKind::Assign { target, value } => {
                has_array_index_use_expr(target.as_ref(), local_id_value)
                    || has_array_index_use_expr(value.as_ref(), local_id_value)
            }
            SemanticStatementKind::Expression { value } => {
                has_array_index_use_expr(value.as_ref(), local_id_value)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|arg| has_array_index_use_expr(arg, local_id_value)),
            _ => false,
        },
        StructuredStatement::Block { .. } => block_statements(statement)
            .iter()
            .any(|child| has_array_index_use_stmt(child, local_id_value)),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            has_array_index_use_expr(condition.as_ref(), local_id_value)
                || block_statements(then)
                    .iter()
                    .any(|child| has_array_index_use_stmt(child, local_id_value))
                || otherwise.as_ref().is_some_and(|otherwise| {
                    block_statements(otherwise)
                        .iter()
                        .any(|child| has_array_index_use_stmt(child, local_id_value))
                })
        }
        StructuredStatement::While { condition, body, .. }
        | StructuredStatement::DoWhile { condition, body, .. } => {
            has_array_index_use_expr(condition.as_ref(), local_id_value)
                || block_statements(body)
                    .iter()
                    .any(|child| has_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::For {
            initializer,
            extra_initializers,
            condition,
            iterator,
            extra_iterators,
            body,
            ..
        } => {
            let stmt_uses = |statement: &SemanticStatement| {
                has_array_index_use_expr(
                    match &statement.kind {
                        SemanticStatementKind::Assign { target, value } => value.as_ref(),
                        SemanticStatementKind::Expression { value } => value.as_ref(),
                        _ => return false,
                    },
                    local_id_value,
                ) || match &statement.kind {
                    SemanticStatementKind::Assign { target, .. } => {
                        has_array_index_use_expr(target.as_ref(), local_id_value)
                    }
                    _ => false,
                }
            };
            has_array_index_use_expr(condition.as_ref(), local_id_value)
                || stmt_uses(initializer)
                || extra_initializers.iter().any(|item| stmt_uses(item))
                || stmt_uses(iterator)
                || extra_iterators.iter().any(|item| stmt_uses(item))
                || block_statements(body)
                    .iter()
                    .any(|child| has_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::ForEach {
            collection, body, ..
        } => {
            has_array_index_use_expr(collection.as_ref(), local_id_value)
                || block_statements(body)
                    .iter()
                    .any(|child| has_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::Using {
            initializer, body, ..
        } => {
            has_array_index_use_expr(initializer.as_ref(), local_id_value)
                || block_statements(body)
                    .iter()
                    .any(|child| has_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            has_array_index_use_expr(selector.as_ref(), local_id_value)
                || cases.iter().any(|case| {
                    let StructuredStatement::SwitchCase {
                        matches, body, ..
                    } = case
                    else {
                        return false;
                    };
                    matches
                        .iter()
                        .any(|matched| has_array_index_use_expr(matched, local_id_value))
                        || block_statements(body)
                            .iter()
                            .any(|child| has_array_index_use_stmt(child, local_id_value))
                })
                || block_statements(default)
                    .iter()
                    .any(|child| has_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::Try { .. } => {
            try_all_blocks(statement)
                .iter()
                .any(|block| {
                    block_statements(block)
                        .iter()
                        .any(|child| has_array_index_use_stmt(child, local_id_value))
                })
                || statement.try_all_catches().iter().any(|clause| {
                    clause.filter.as_ref().is_some_and(|filter| {
                        has_array_index_use_expr(filter.as_ref(), local_id_value)
                    })
                })
        }
        _ => false,
    }
}

/// C# `HasArrayIndexUse(SemanticExpression, int)`（lines 3642-3660）。
fn has_array_index_use_expr(expression: &SemanticExpression, local_id_value: i32) -> bool {
    match &expression.kind {
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            uses_local_arc(index, local_id_value)
                || second
                    .as_ref()
                    .is_some_and(|trailing| uses_local_arc(trailing, local_id_value))
                || extra_indices
                    .iter()
                    .any(|extra| uses_local_arc(&Arc::new(extra.clone()), local_id_value))
                || has_array_index_use_expr(array.as_ref(), local_id_value)
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => has_array_index_use_expr(receiver.as_ref(), local_id_value),
        SemanticExpressionKind::Binary { left, right, .. } => {
            has_array_index_use_expr(left.as_ref(), local_id_value)
                || has_array_index_use_expr(right.as_ref(), local_id_value)
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            receiver
                .as_ref()
                .is_some_and(|target| has_array_index_use_expr(target.as_ref(), local_id_value))
                || arguments
                    .iter()
                    .any(|arg| has_array_index_use_expr(arg, local_id_value))
        }
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
            .iter()
            .any(|arg| has_array_index_use_expr(arg, local_id_value)),
        _ => false,
    }
}

/// C# `HasNonArrayIndexUse(StructuredStatement, int)`（lines 3662-3681）。
fn has_non_array_index_use_stmt(statement: &StructuredStatement, local_id_value: i32) -> bool {
    match statement {
        StructuredStatement::Semantic {
            statement: plain, ..
        } => match &plain.kind {
            SemanticStatementKind::Assign { target, value } => {
                has_non_array_index_use_expr(target.as_ref(), local_id_value, false)
                    || has_non_array_index_use_expr(value.as_ref(), local_id_value, false)
            }
            SemanticStatementKind::Expression { value } => {
                has_non_array_index_use_expr(value.as_ref(), local_id_value, false)
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments
                .iter()
                .any(|arg| has_non_array_index_use_expr(arg, local_id_value, false)),
            _ => uses_local_stmt(statement, local_id_value),
        },
        StructuredStatement::Block { .. } => block_statements(statement)
            .iter()
            .any(|child| has_non_array_index_use_stmt(child, local_id_value)),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } => {
            has_non_array_index_use_expr(condition.as_ref(), local_id_value, false)
                || block_statements(then)
                    .iter()
                    .any(|child| has_non_array_index_use_stmt(child, local_id_value))
                || otherwise.as_ref().is_some_and(|otherwise| {
                    block_statements(otherwise)
                        .iter()
                        .any(|child| has_non_array_index_use_stmt(child, local_id_value))
                })
        }
        StructuredStatement::While { condition, body, .. }
        | StructuredStatement::DoWhile { condition, body, .. } => {
            has_non_array_index_use_expr(condition.as_ref(), local_id_value, false)
                || block_statements(body)
                    .iter()
                    .any(|child| has_non_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::For {
            initializer,
            extra_initializers,
            condition,
            iterator,
            extra_iterators,
            body,
            ..
        } => {
            let stmt_uses = |statement: &SemanticStatement| match &statement.kind {
                SemanticStatementKind::Assign { target, value } => {
                    has_non_array_index_use_expr(target.as_ref(), local_id_value, false)
                        || has_non_array_index_use_expr(value.as_ref(), local_id_value, false)
                }
                _ => false,
            };
            stmt_uses(initializer)
                || extra_initializers.iter().any(|item| stmt_uses(item))
                || has_non_array_index_use_expr(condition.as_ref(), local_id_value, false)
                || stmt_uses(iterator)
                || extra_iterators.iter().any(|item| stmt_uses(item))
                || block_statements(body)
                    .iter()
                    .any(|child| has_non_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            ..
        } => {
            item.as_ref()
                .and_then(|item| local_id(item.as_ref()))
                .is_some_and(|id| id == local_id_value)
                || has_non_array_index_use_expr(collection.as_ref(), local_id_value, false)
                || block_statements(body)
                    .iter()
                    .any(|child| has_non_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            ..
        } => {
            local_id(resource.as_ref()) == Some(local_id_value)
                || has_non_array_index_use_expr(initializer.as_ref(), local_id_value, false)
                || block_statements(body)
                    .iter()
                    .any(|child| has_non_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            ..
        } => {
            has_non_array_index_use_expr(selector.as_ref(), local_id_value, false)
                || cases.iter().any(|case| {
                    let StructuredStatement::SwitchCase {
                        matches, body, ..
                    } = case
                    else {
                        return false;
                    };
                    matches.iter().any(|matched| {
                        has_non_array_index_use_expr(matched, local_id_value, false)
                    }) || block_statements(body)
                        .iter()
                        .any(|child| has_non_array_index_use_stmt(child, local_id_value))
                })
                || block_statements(default)
                    .iter()
                    .any(|child| has_non_array_index_use_stmt(child, local_id_value))
        }
        StructuredStatement::Try { exception, .. } => {
            try_all_blocks(statement)
                .iter()
                .any(|block| {
                    block_statements(block)
                        .iter()
                        .any(|child| has_non_array_index_use_stmt(child, local_id_value))
                })
                || exception
                    .as_ref()
                    .and_then(|ex| local_id(ex.as_ref()))
                    .is_some_and(|id| id == local_id_value)
                || statement.try_all_catches().iter().any(|clause| {
                    clause
                        .exception
                        .as_ref()
                        .and_then(|ex| local_id(ex.as_ref()))
                        .is_some_and(|id| id == local_id_value)
                        || clause.filter.as_ref().is_some_and(|filter| {
                            has_non_array_index_use_expr(filter.as_ref(), local_id_value, false)
                        })
                })
        }
        _ => uses_local_stmt(statement, local_id_value),
    }
}

/// C# `HasNonArrayIndexUse(SemanticExpression, int, bool)`（lines 3683-3710）。
fn has_non_array_index_use_expr(
    expression: &SemanticExpression,
    local_id_value: i32,
    in_index: bool,
) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id == local_id_value && !in_index,
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
            ..
        } => {
            has_non_array_index_use_expr(array.as_ref(), local_id_value, false)
                || has_non_array_index_use_expr(index.as_ref(), local_id_value, true)
                || second.as_ref().is_some_and(|trailing| {
                    has_non_array_index_use_expr(trailing.as_ref(), local_id_value, true)
                })
                || extra_indices
                    .iter()
                    .any(|extra| has_non_array_index_use_expr(extra, local_id_value, true))
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            has_non_array_index_use_expr(left.as_ref(), local_id_value, in_index)
                || has_non_array_index_use_expr(right.as_ref(), local_id_value, in_index)
        }
        SemanticExpressionKind::Unary { operand, .. } => {
            has_non_array_index_use_expr(operand.as_ref(), local_id_value, in_index)
        }
        SemanticExpressionKind::Call {
            receiver,
            arguments,
            ..
        } => {
            receiver.as_ref().is_some_and(|target| {
                has_non_array_index_use_expr(target.as_ref(), local_id_value, false)
            }) || arguments
                .iter()
                .any(|arg| has_non_array_index_use_expr(arg, local_id_value, false))
        }
        SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } => has_non_array_index_use_expr(receiver.as_ref(), local_id_value, in_index),
        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments
            .iter()
            .any(|arg| has_non_array_index_use_expr(arg, local_id_value, in_index)),
        SemanticExpressionKind::NewObject { arguments, .. } => arguments
            .iter()
            .any(|arg| has_non_array_index_use_expr(arg, local_id_value, false)),
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            has_non_array_index_use_expr(length.as_ref(), local_id_value, false)
                || extra_lengths
                    .iter()
                    .any(|arg| has_non_array_index_use_expr(arg, local_id_value, false))
                || elements
                    .iter()
                    .any(|arg| has_non_array_index_use_expr(arg, local_id_value, false))
        }
        _ => false,
    }
}

// ---- RefineFor 一族（C# lines 2147-2506） ----

/// C# `FoldReloadsBeforeEachTest`（lines 2147-2211）。
fn fold_reloads_before_each_test(
    loop_stmt: &StructuredStatement,
    bound_id: i32,
) -> Option<StructuredStatement> {
    let StructuredStatement::For {
        initializer: _,
        condition,
        iterator,
        body,
        ..
    } = loop_stmt
    else {
        return None;
    };
    let body_stmts: Vec<StructuredStatement> = block_statements(body).iter().cloned().collect();
    let mut valid = true;
    let mut bound: Option<Arc<SemanticExpression>> = None;
    let stripped = strip_reloads_seq(
        &body_stmts,
        true,
        bound_id,
        iterator,
        &mut valid,
        &mut bound,
    );
    let bound = bound?;
    let body_block = StructuredStatementFactory::block(stripped);
    if !valid || uses_local_stmt(&body_block, bound_id) {
        return None;
    }
    let substitutions: HashMap<i32, Arc<SemanticExpression>> = HashMap::from([(bound_id, bound)]);
    Some(with_for_condition_and_body(
        loop_stmt,
        substitute(condition, &substitutions),
        body_block,
    ))
}

/// C# `FoldReloadsBeforeEachTest.Strip`（lines 2165-2208）。
fn strip_reloads_seq(
    items: &[StructuredStatement],
    at_body_end: bool,
    bound_id: i32,
    iterator_stmt: &SemanticStatement,
    valid: &mut bool,
    bound: &mut Option<Arc<SemanticExpression>>,
) -> Vec<StructuredStatement> {
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(items.len());
    for index in 0..items.len() {
        let statement = &items[index];
        if let Some((_, target, value)) = semantic_assign(statement)
            && local_id(target.as_ref()) == Some(bound_id)
        {
            let value = value.clone();
            // 后面只剩寄存器运算，再往后是 continue（或体末）：这次写就是下一次测条件读到的值。
            let mut next = index + 1;
            while next < items.len()
                && is_register_only(&items[next])
                && !uses_local_stmt(&items[next], bound_id)
            {
                next += 1;
            }
            let before_test = if next == items.len() {
                at_body_end
            } else {
                matches!(items[next], StructuredStatement::Continue { .. })
            };
            let iterator_wrapped = StructuredStatement::Semantic {
                statement: iterator_stmt.clone(),
                evidence: iterator_stmt.evidence.clone(),
            };
            let changed_before_test = SemanticExpressionWalk::all(Some(&value))
                .iter()
                .filter_map(|node| local_id(node.as_ref()))
                .any(|read| {
                    items[index + 1..next]
                        .iter()
                        .any(|between| writes_stmt(between, read))
                        || writes_stmt(&iterator_wrapped, read)
                });
            // 读上界自己（`n = n - 1`）是递推，不是重读。
            let recurrence = SemanticExpressionWalk::all(Some(&value))
                .iter()
                .filter_map(|node| local_id(node.as_ref()))
                .any(|read| read == bound_id);
            if !before_test
                || changed_before_test
                || recurrence
                || !is_pure_bound(value.as_ref())
                || bound.as_ref().is_some_and(|known| {
                    !StructuralEquality::equal_expression(known, value.as_ref())
                })
            {
                *valid = false;
            }
            if bound.is_none() {
                *bound = Some(value);
            }
            continue;
        }
        let at_last = index == items.len() - 1;
        output.push(match statement {
            StructuredStatement::Block { .. } => {
                StructuredStatementFactory::block(strip_reloads_seq(
                    block_statements(statement),
                    at_body_end && at_last,
                    bound_id,
                    iterator_stmt,
                    valid,
                    bound,
                ))
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(StructuredStatementFactory::block(strip_reloads_seq(
                    block_statements(then),
                    at_body_end && at_last,
                    bound_id,
                    iterator_stmt,
                    valid,
                    bound,
                ))),
                otherwise: otherwise.as_ref().map(|otherwise| {
                    Box::new(StructuredStatementFactory::block(strip_reloads_seq(
                        block_statements(otherwise),
                        at_body_end && at_last,
                        bound_id,
                        iterator_stmt,
                        valid,
                        bound,
                    )))
                }),
                evidence: evidence.clone(),
            },
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => StructuredStatement::Switch {
                selector: selector.clone(),
                cases: Arc::from(
                    cases
                        .iter()
                        .map(|item| {
                            let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = item
                            else {
                                return item.clone();
                            };
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(StructuredStatementFactory::block(
                                    strip_reloads_seq(
                                        block_statements(body),
                                        false,
                                        bound_id,
                                        iterator_stmt,
                                        valid,
                                        bound,
                                    ),
                                )),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(StructuredStatementFactory::block(strip_reloads_seq(
                    block_statements(default),
                    false,
                    bound_id,
                    iterator_stmt,
                    valid,
                    bound,
                ))),
                evidence: evidence.clone(),
            },
            _ => statement.clone(),
        });
    }
    output
}

/// C# `DropInvariantTrailingReloads`（lines 2225-2248）。
fn drop_invariant_trailing_reloads(
    loop_stmt: &StructuredStatement,
    preceding: &[StructuredStatement],
) -> StructuredStatement {
    let StructuredStatement::For { body, .. } = loop_stmt else {
        return loop_stmt.clone();
    };
    let mut body_stmts: Vec<StructuredStatement> = block_statements(body).iter().cloned().collect();
    let original_len = body_stmts.len();
    loop {
        let Some(last) = body_stmts.last() else {
            break;
        };
        let Some((_, target, value)) = semantic_assign(last) else {
            break;
        };
        let Some(target_id) = local_id(target.as_ref()) else {
            break;
        };
        let value = value.clone();
        if !is_loop_invariant_reload(value.as_ref())
            || body_stmts[..body_stmts.len() - 1]
                .iter()
                .any(|item| uses_local_stmt(item, target_id))
            || !has_same_reaching_def(preceding, target_id, value.as_ref())
        {
            break;
        }
        body_stmts.pop();
    }
    if body_stmts.len() == original_len {
        loop_stmt.clone()
    } else {
        with_for_condition_and_body(
            loop_stmt,
            match loop_stmt {
                StructuredStatement::For { condition, .. } => condition.clone(),
                _ => unreachable!("已确认 For"),
            },
            StructuredStatementFactory::block(body_stmts),
        )
    }
}

/// C# `IsLoopInvariantReload`（line 2250）。
fn is_loop_invariant_reload(expression: &SemanticExpression) -> bool {
    is_pure_bound(expression) || is_type_handle(expression)
}

/// C# `IsTypeHandle`（lines 2252-2255）。
fn is_type_handle(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.starts_with("metadata.type:") || name.starts_with("typeof:"))
}

/// C# `HasSameReachingDef`（lines 2257-2285）。
fn has_same_reaching_def(
    preceding: &[StructuredStatement],
    local_id_value: i32,
    value: &SemanticExpression,
) -> bool {
    for index in (0..preceding.len()).rev() {
        let Some((_, target, assigned)) = semantic_assign(&preceding[index]) else {
            if writes_stmt(&preceding[index], local_id_value) {
                return false;
            }
            continue;
        };
        if local_id(target.as_ref()) != Some(local_id_value) {
            if writes_stmt(&preceding[index], local_id_value) {
                return false;
            }
            continue;
        }
        return same_bound(assigned.as_ref(), value);
    }
    false
}

/// C# `ReusePrecedingBoundLocal`（lines 2297-2323）。
fn reuse_preceding_bound_local(
    loop_stmt: &StructuredStatement,
    preceding: &[StructuredStatement],
) -> StructuredStatement {
    let StructuredStatement::For {
        initializer,
        condition,
        body,
        ..
    } = loop_stmt
    else {
        return loop_stmt.clone();
    };
    let Some((_, init_target, _)) = semantic_assign_stmt(initializer) else {
        return loop_stmt.clone();
    };
    let Some(iterator_id) = local_id(init_target.as_ref()) else {
        return loop_stmt.clone();
    };
    let SemanticExpressionKind::Binary { .. } = &condition.kind else {
        return loop_stmt.clone();
    };
    let Some((bound, iterator_on_left)) = try_bound_expression(condition.as_ref(), iterator_id)
    else {
        return loop_stmt.clone();
    };
    if matches!(
        bound.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Constant { .. }
    ) || !is_pure_bound(bound.as_ref())
    {
        return loop_stmt.clone();
    }
    let Some(stored) = try_find_preceding_same_bound(preceding, bound.as_ref()) else {
        return loop_stmt.clone();
    };
    let stored_id = match local_id(stored.as_ref()) {
        Some(id) => id,
        None => return loop_stmt.clone(),
    };
    if block_statements(body)
        .iter()
        .any(|item| writes_stmt(item, stored_id))
        || (reads_field(bound.as_ref()) && block_statements(body).iter().any(may_mutate_fields))
    {
        return loop_stmt.clone();
    }
    let mut new_condition = (**condition).clone();
    if let SemanticExpressionKind::Binary { left, right, .. } = &mut new_condition.kind {
        if iterator_on_left {
            *right = stored;
        } else {
            *left = stored;
        }
    }
    with_for_condition(loop_stmt, Arc::new(new_condition))
}

/// C# `ReadsField`（lines 2325-2327）。
fn reads_field(expression: &SemanticExpression) -> bool {
    let arc = Arc::new(expression.clone());
    SemanticExpressionWalk::all(Some(&arc)).iter().any(|node| {
        matches!(
            node.kind,
            SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Call { .. }
        )
    })
}

/// C# `MayMutateFields`（lines 2329-2332）。
fn may_mutate_fields(statement: &StructuredStatement) -> bool {
    StructuredExpressionWalk::all(statement)
        .iter()
        .any(|node| matches!(node.kind, SemanticExpressionKind::Call { .. }))
        || assigns_stmt(statement)
}

/// C# `Assigns`（lines 2334-2350）。
fn assigns_stmt(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Semantic {
            statement: plain, ..
        } => match &plain.kind {
            SemanticStatementKind::Assign { target, .. } => matches!(
                target.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            ),
            SemanticStatementKind::StoreIntrinsic { .. } => true,
            _ => false,
        },
        StructuredStatement::Block { .. } => block_statements(statement).iter().any(assigns_stmt),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            assigns_stmt(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| assigns_stmt(otherwise))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. } => assigns_stmt(body),
        StructuredStatement::Using { body, .. } => assigns_stmt(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| {
                let StructuredStatement::SwitchCase { body, .. } = item else {
                    return false;
                };
                assigns_stmt(body)
            }) || assigns_stmt(default)
        }
        StructuredStatement::Try { body, handler, .. } => {
            assigns_stmt(body) || assigns_stmt(handler)
        }
        _ => false,
    }
}

/// C# `TryBoundExpression`（lines 2352-2381）。
fn try_bound_expression(
    condition: &SemanticExpression,
    iterator_id: i32,
) -> Option<(Arc<SemanticExpression>, bool)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "<" | ">" | "<=" | ">=") {
        return None;
    }
    if is_iterator_side(left.as_ref(), iterator_id)
        && !is_iterator_side(right.as_ref(), iterator_id)
    {
        return Some((right.clone(), true));
    }
    if is_iterator_side(right.as_ref(), iterator_id)
        && !is_iterator_side(left.as_ref(), iterator_id)
    {
        return Some((left.clone(), false));
    }
    None
}

/// C# `IsIteratorSide`（lines 2383-2386）。
fn is_iterator_side(expression: &SemanticExpression, iterator_id: i32) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => *id == iterator_id,
        SemanticExpressionKind::Unary { operand, .. } => {
            is_iterator_side(operand.as_ref(), iterator_id)
        }
        _ => false,
    }
}

/// C# `TryFindPrecedingSameBound`（lines 2388-2423）。
fn try_find_preceding_same_bound(
    preceding: &[StructuredStatement],
    bound: &SemanticExpression,
) -> Option<Arc<SemanticExpression>> {
    for index in (0..preceding.len()).rev() {
        let Some((_, target, value)) = semantic_assign(&preceding[index]) else {
            continue;
        };
        let Some(target_id) = local_id(target.as_ref()) else {
            continue;
        };
        if !same_bound(value.as_ref(), bound) || !is_pure_bound(value.as_ref()) {
            continue;
        }
        // 之后又写过（包括按引用交出去）的局部已经不是那份上界了。
        let overwritten = preceding[index + 1..].iter().any(|item| {
            writes_stmt(item, target_id)
                || StructuredExpressionWalk::all(item).iter().any(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Call { arguments, .. }
                        if arguments.iter().any(|arg| local_id(arg) == Some(target_id)))
                })
        });
        if overwritten {
            return None;
        }
        return Some(target.clone());
    }
    None
}

/// C# `TryBoundLocal`（lines 2425-2450）。
fn try_bound_local(condition: &SemanticExpression, iterator_id: i32) -> Option<i32> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "<" | ">" | "<=" | ">=") {
        return None;
    }
    if is_iterator_side(left.as_ref(), iterator_id)
        && !is_iterator_side(right.as_ref(), iterator_id)
    {
        return try_bound_local_id(right.as_ref(), iterator_id);
    }
    if is_iterator_side(right.as_ref(), iterator_id)
        && !is_iterator_side(left.as_ref(), iterator_id)
    {
        return try_bound_local_id(left.as_ref(), iterator_id);
    }
    None
}

/// C# `TryBoundLocalId`（lines 2452-2490）。
fn try_bound_local_id(bound_side: &SemanticExpression, iterator_id: i32) -> Option<i32> {
    let peeled = peel(bound_side);
    if let SemanticExpressionKind::Local { id, .. } = &peeled.kind
        && *id != iterator_id
    {
        return Some(*id);
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &peeled.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "-") {
        return None;
    }
    let peeled_left = peel(left.as_ref());
    let peeled_right = peel(right.as_ref());
    if let SemanticExpressionKind::Local { id, .. } = &peeled_left.kind
        && *id != iterator_id
        && is_constant_integer(&peeled_right).is_some()
    {
        return Some(*id);
    }
    if operator.as_ref() == "+"
        && let SemanticExpressionKind::Local { id, .. } = &peeled_right.kind
        && *id != iterator_id
        && is_constant_integer(&peeled_left).is_some()
    {
        return Some(*id);
    }
    None
}

/// C# `SameBound`（lines 3144-3183）。
pub(crate) fn same_bound(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Constant { value: a, .. },
            SemanticExpressionKind::Constant { value: b, .. },
        ) => match (try_integer_value(a), try_integer_value(b)) {
            (Some(x), Some(y)) => x == y,
            _ => a == b,
        },
        (
            SemanticExpressionKind::Field {
                key: ka,
                receiver: ra,
                is_static: sa,
            },
            SemanticExpressionKind::Field {
                key: kb,
                receiver: rb,
                is_static: sb,
            },
        ) => ka == kb && sa == sb && same_nullable(ra, rb),
        (
            SemanticExpressionKind::Call {
                method: ma,
                display_name: da,
                receiver: ra,
                arguments: aa,
                ..
            },
            SemanticExpressionKind::Call {
                method: mb,
                display_name: db,
                receiver: rb,
                arguments: ab,
                ..
            },
        ) => {
            da == db
                && ma == mb
                && same_nullable(ra, rb)
                && aa.len() == ab.len()
                && aa.iter().zip(ab.iter()).all(|(x, y)| same_bound(x, y))
        }
        (
            SemanticExpressionKind::ArrayElement {
                array: aa,
                index: ia,
                second: sa,
                extra_indices: ea,
                ..
            },
            SemanticExpressionKind::ArrayElement {
                array: ab,
                index: ib,
                second: sb,
                extra_indices: eb,
                ..
            },
        ) => {
            same_bound(aa.as_ref(), ab.as_ref())
                && same_bound(ia.as_ref(), ib.as_ref())
                && same_nullable(sa, sb)
                && (ea.is_empty() && eb.is_empty()
                    || ea.len() == eb.len()
                        && ea.iter().zip(eb.iter()).all(|(x, y)| same_bound(x, y)))
        }
        (
            SemanticExpressionKind::RuntimeIntrinsic {
                name: na,
                arguments: aa,
                ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: nb,
                arguments: ab,
                ..
            },
        ) => {
            na == nb
                && aa.len() == ab.len()
                && aa.iter().zip(ab.iter()).all(|(x, y)| same_bound(x, y))
        }
        _ => StructuralEquality::equal_expression(left, right),
    }
}

/// C# `SameNullable`（lines 3185-3187）。
fn same_nullable(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => same_bound(a.as_ref(), b.as_ref()),
        _ => false,
    }
}

/// C# `SameCountLike`（lines 2763-2769）。
fn same_count_like(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        display_name: da,
        receiver: ra,
        ..
    } = &left.kind
    else {
        return false;
    };
    let SemanticExpressionKind::Call {
        display_name: db,
        receiver: rb,
        ..
    } = &right.kind
    else {
        return false;
    };
    matches!(da.as_ref(), "get_Length" | "get_Count" | "Length" | "Count")
        && da == db
        && same_nullable(ra, rb)
}

/// 同时替换 for 的条件与体（C# `loop with { Condition = …, Body = … }` 面）。
fn with_for_condition_and_body(
    loop_stmt: &StructuredStatement,
    condition: Arc<SemanticExpression>,
    body: StructuredStatement,
) -> StructuredStatement {
    let mut owned = loop_stmt.clone();
    if let StructuredStatement::For {
        condition: slot_condition,
        body: slot_body,
        ..
    } = &mut owned
    {
        *slot_condition = condition;
        *slot_body = Box::new(body);
    }
    owned
}

// ---- TryUnwrapGuardedFor 一族（C# lines 2577-2799） ----

/// C# `NotEqualExitAsLess`（lines 2577-2625）。
fn not_equal_exit_as_less(
    guard: &Arc<SemanticExpression>,
    loop_stmt: &StructuredStatement,
    iterator_id: i32,
) -> Option<Arc<SemanticExpression>> {
    let StructuredStatement::For {
        initializer,
        condition,
        iterator: iterator_stmt,
        body,
        ..
    } = loop_stmt
    else {
        return None;
    };
    let exit = peel(condition.as_ref());
    let SemanticExpressionKind::Binary {
        operator: exit_op,
        left: exit_left,
        right: exit_right,
    } = &exit.kind
    else {
        return None;
    };
    if exit_op.as_ref() != "!=" {
        return None;
    }
    let (_, _, iterator_value) = semantic_assign_stmt(iterator_stmt)?;
    let step = peel(iterator_value.as_ref());
    let SemanticExpressionKind::Binary {
        operator: step_op,
        left: step_left,
        right: step_right,
    } = &step.kind
    else {
        return None;
    };
    if step_op.as_ref() != "+" {
        return None;
    }
    let step_ok = (local_id(&peel(step_left.as_ref())) == Some(iterator_id)
        && is_integer(&peel(step_right.as_ref()), 1))
        || (local_id(&peel(step_right.as_ref())) == Some(iterator_id)
            && is_integer(&peel(step_left.as_ref()), 1));
    if !step_ok {
        return None;
    }
    let (_, _, initial_value) = semantic_assign_stmt(initializer)?;
    let initial_value = initial_value.clone();
    let counted = |expr: &Arc<SemanticExpression>, other: &Arc<SemanticExpression>| {
        is_counted_exit_counter(expr, other, &initial_value, iterator_id)
    };
    let (counter, bound) = if counted(exit_left, exit_right) {
        (exit_left.clone(), exit_right.clone())
    } else {
        (exit_right.clone(), exit_left.clone())
    };
    let guard_unsigned = {
        let peeled_guard = peel(guard.as_ref());
        matches!(&peeled_guard.kind, SemanticExpressionKind::Binary { left, right, .. }
            if is_unsigned_integer_ty(&left.ty) || is_unsigned_integer_ty(&right.ty))
    };
    if !counted(&counter, &bound)
        || uses_local_arc(&bound, iterator_id)
        || writes_stmt(body.as_ref(), iterator_id)
        || !is_invariant_count(&peel(bound.as_ref()), loop_stmt)
        || guard_unsigned
    {
        return None;
    }
    Some(binary_expr(
        "<",
        counter,
        bound,
        exit.ty.clone(),
        exit.evidence.clone(),
    ))
}

/// C# `NotEqualExitAsLess.IsCountedExitCounter`（lines 2595-2613）。
fn is_counted_exit_counter(
    expr: &Arc<SemanticExpression>,
    other_bound: &Arc<SemanticExpression>,
    initial_value: &Arc<SemanticExpression>,
    iterator_id: i32,
) -> bool {
    if local_id(&peel(expr.as_ref())) == Some(iterator_id) {
        return true;
    }
    // 64 位归纳计数器与 32 位有符号上界比 `bound != (int)i`。
    let SemanticExpressionKind::Unary { operator, operand } = &expr.kind else {
        return false;
    };
    if operator.as_ref() != "truncate" || local_id(operand.as_ref()) != Some(iterator_id) {
        return false;
    }
    let expr_is_i32_signed = matches!(
        &expr.ty,
        TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            ..
        }
    );
    let other_is_narrow_signed = matches!(&other_bound.ty, TypeConstraint::Integer {
        width,
        signedness: Signedness::Signed,
        ..
    } if *width <= 32);
    expr_is_i32_signed
        && other_is_narrow_signed
        && matches!(SemanticConstants::try_int64(initial_value.as_ref()), Some(v)
            if (0..=i32::MAX as i64).contains(&v))
}

/// C# `IsRedundantEntryGuard`（lines 2674-2712）。
fn is_redundant_entry_guard(
    guard: &Arc<SemanticExpression>,
    condition: &Arc<SemanticExpression>,
    iterator_id: i32,
    init: &Arc<SemanticExpression>,
    preceding: &[StructuredStatement],
    prefix: &[StructuredStatement],
) -> bool {
    // 首轮测条件时读到的是循环之前的值：体里才赋的上界不能代进来。
    let mut map: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    let mut combined: Vec<StructuredStatement> = preceding.iter().cloned().collect();
    combined.extend(prefix.iter().cloned());
    collect_bound_substitutions(&mut map, &combined);
    map.insert(iterator_id, init.clone());
    // 初值自己读的局部（倒序遍历的 count - 1）也套同一张表。
    if !uses_local_arc(init, iterator_id) {
        let substituted = substitute(init, &map.clone());
        map.insert(iterator_id, substituted);
    }
    if same_test(&substitute(guard, &map), &substitute(condition, &map)) {
        return true;
    }
    let guard_reads: HashSet<i32> = SemanticExpressionWalk::all(Some(guard))
        .iter()
        .filter_map(|node| local_id(node.as_ref()))
        .collect();
    if prefix
        .iter()
        .any(|item| guard_reads.iter().any(|id| writes_stmt(item, *id)))
    {
        return false;
    }
    let mut inner: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    collect_bound_substitutions(&mut inner, prefix);
    inner.insert(iterator_id, init.clone());
    if !uses_local_arc(init, iterator_id) {
        let substituted = substitute(init, &inner.clone());
        inner.insert(iterator_id, substituted);
    }
    same_test(guard, &substitute(condition, &inner))
}

/// C# `IsRedundantEntryGuard.SameTest`（lines 2709-2712）。
fn same_test(guarded: &Arc<SemanticExpression>, at_init: &Arc<SemanticExpression>) -> bool {
    let (Some((guard_bound, guard_min)), Some((cond_bound, cond_min))) = (
        try_as_bound_at_least(guarded.as_ref()),
        try_as_bound_at_least(at_init.as_ref()),
    ) else {
        return false;
    };
    guard_min == cond_min
        && (same_bound(&guard_bound, &cond_bound) || same_count_like(&guard_bound, &cond_bound))
}

/// C# `CollectBoundSubstitutions`（lines 2714-2752）。
fn collect_bound_substitutions(
    map: &mut HashMap<i32, Arc<SemanticExpression>>,
    statements: &[StructuredStatement],
) {
    for index in 0..statements.len() {
        let statement = &statements[index];
        // 标签：别的路径可以从那里汇进来，之前的定义到这里不一定还成立。
        if has_label(statement) {
            map.clear();
            continue;
        }
        let stale: Vec<i32> = map
            .keys()
            .copied()
            .collect::<Vec<_>>()
            .into_iter()
            .filter(|id| {
                if !writes_stmt(statement, *id) {
                    return false;
                }
                let current = match map.get(id) {
                    Some(value) => value.clone(),
                    None => return false,
                };
                writes_stmt(&without_rereads(statement, *id, &current), *id)
            })
            .collect();
        for id in stale {
            map.remove(&id);
        }
        if let Some((_, target, value)) = semantic_assign(statement)
            && let Some(id) = local_id(target.as_ref())
            && is_pure_bound(value.as_ref())
            && !SemanticExpressionWalk::all(Some(value))
                .iter()
                .filter_map(|node| local_id(node.as_ref()))
                .any(|read| {
                    statements[index + 1..]
                        .iter()
                        .any(|later| writes_stmt(later, read))
                })
        {
            map.insert(id, value.clone());
        }
    }
}

/// C# `CollectBoundSubstitutions.WithoutRereads`（lines 2746-2751）。
fn without_rereads(
    statement: &StructuredStatement,
    id: i32,
    value: &Arc<SemanticExpression>,
) -> StructuredStatement {
    StructuredRewrite::map_children(statement, JumpScope::root(None), &|block, _scope| {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let kept: Vec<StructuredStatement> = statements
            .iter()
            .filter(|item| {
                !(matches!(semantic_assign(item), Some((_, target, assigned))
                    if local_id(target.as_ref()) == Some(id)
                        && StructuralEquality::equal_expression(assigned, value)))
            })
            .map(|item| without_rereads(item, id, value))
            .collect();
        StructuredStatement::Block {
            statements: Arc::from(kept),
            evidence: evidence.clone(),
        }
    })
}

/// C# `OuterLine`（lines 2754-2761）。
fn outer_line(guard: Option<&EntryGuard>) -> Vec<StructuredStatement> {
    let mut line: Vec<StructuredStatement> = Vec::new();
    let mut current = guard;
    while let Some(current_guard) = current {
        if !is_pure(current_guard.condition.as_ref()) {
            break;
        }
        let mut preceding = current_guard.preceding.clone();
        preceding.extend(line);
        line = preceding;
        current = current_guard.outer.as_deref();
    }
    line
}

/// C# `HasLabel`（lines 2763-2778）。
fn has_label(statement: &StructuredStatement) -> bool {
    StructuredLabels::contains_label(statement)
}

/// C# `TryFindBoundAssign`（lines 3264-3295）。
fn try_find_bound_assign(preceding: &[StructuredStatement], local_id_value: i32) -> Option<usize> {
    for index in (0..preceding.len()).rev() {
        if let Some((_, target, value)) = semantic_assign(&preceding[index])
            && local_id(target.as_ref()) == Some(local_id_value)
        {
            return if is_pure_bound(value.as_ref()) {
                Some(index)
            } else {
                None
            };
        }
        if uses_local_stmt(&preceding[index], local_id_value) {
            break;
        }
    }
    None
}

// ---- FactsProveEntry 一族（C# lines 3916-4162） ----

/// C# `HasCallingGuard`（lines 3916-3927）。
fn has_calling_guard(guard: Option<&EntryGuard>) -> bool {
    if let Some(current_guard) = guard
        && !is_pure(current_guard.condition.as_ref())
    {
        fn unwrap_not(expression: &Arc<SemanticExpression>) -> &Arc<SemanticExpression> {
            match &expression.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if operator.as_ref() == "!" =>
                {
                    unwrap_not(operand)
                }
                _ => expression,
            }
        }
        let immediate = unwrap_not(&current_guard.condition);
        if matches!(&immediate.kind, SemanticExpressionKind::Call { .. })
            && !KnownPureCalls::cannot_throw(immediate.as_ref())
            && !is_pure_bound(immediate.as_ref())
        {
            return false;
        }
    }
    let mut current = guard;
    while let Some(current_guard) = current {
        if !is_pure(current_guard.condition.as_ref()) {
            return !writes_locals_by_reference(&current_guard.condition);
        }
        current = current_guard.outer.as_deref();
    }
    false
}

/// C# `WritesLocalsByReference`（lines 3929-3936）。
fn writes_locals_by_reference(condition: &Arc<SemanticExpression>) -> bool {
    SemanticExpressionWalk::all(Some(condition))
        .iter()
        .any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Call { parameter_types, arguments, .. }
            if if parameter_types.is_empty() {
                arguments.iter().any(|arg| local_id(arg).is_some())
            } else {
                parameter_types.iter().any(|ty| matches!(ty, TypeConstraint::ManagedByRef { .. }))
            })
        })
}

/// C# `HeapFree`（lines 3938-3950）。
fn heap_free(expression: &SemanticExpression) -> bool {
    let arc = Arc::new(expression.clone());
    SemanticExpressionWalk::all(Some(&arc))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. }
            | SemanticExpressionKind::NewArray { .. } => true,
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                ..
            } if key.name.as_ref() == "Length"
                && matches!(
                    receiver.kind,
                    SemanticExpressionKind::Local { .. }
                        | SemanticExpressionKind::Parameter { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) =>
            {
                (key.declaring_type.namespace.as_ref() == "System"
                    && key.declaring_type.name.as_ref() == "Array")
                    || ManagedArrayType::rank_of_name(key.declaring_type.name.as_ref()) >= 1
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("arm64.") || name.starts_with("ssa.")
            }
            SemanticExpressionKind::Call { arguments, .. }
                if KnownPureCalls::cannot_throw(node) =>
            {
                arguments.iter().all(heap_free)
            }
            _ => false,
        })
}

/// C# `FactsProveEntry(…, acrossCalls)`（lines 3952-4092）。
fn facts_prove_entry_inner(
    guard: Option<&EntryGuard>,
    before: &[StructuredStatement],
    loop_stmt: &StructuredStatement,
    across_calls: bool,
) -> bool {
    let StructuredStatement::For {
        initializer,
        condition: loop_condition,
        ..
    } = loop_stmt
    else {
        return false;
    };
    let Some((_, init_target, initial)) = semantic_assign_stmt(initializer) else {
        return false;
    };
    let Some(iterator_id) = local_id(init_target.as_ref()) else {
        return false;
    };
    if !matches!(initial.kind, SemanticExpressionKind::Constant { .. }) {
        return false;
    }
    let initial = initial.clone();
    let loop_condition = loop_condition.clone();

    // 循环前的直线：外层守卫之前的语句、……、这层守卫之前的语句、循环前这一块里的语句。
    let mut straight: Vec<StructuredStatement> = before.iter().cloned().collect();
    let mut facts: Vec<Arc<SemanticExpression>> = Vec::new();
    let mut current = guard;
    while let Some(current_guard) = current {
        if !written_after(&current_guard.condition, &straight, 0) && !straight.iter().any(has_label)
        {
            facts.extend(split_condition(&current_guard.condition));
        }
        if !is_pure(current_guard.condition.as_ref()) {
            if !across_calls || writes_locals_by_reference(&current_guard.condition) {
                break;
            }
            // 守卫条件本身也在这条直线上求值：作为一句表达式插进去。
            straight.insert(
                0,
                StructuredStatement::Semantic {
                    statement: SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: current_guard.condition.clone(),
                        },
                        evidence: current_guard.condition.evidence.clone(),
                    },
                    evidence: current_guard.condition.evidence.clone(),
                },
            );
        }
        let mut preceding = current_guard.preceding.clone();
        preceding.extend(straight);
        straight = preceding;
        current = current_guard.outer.as_deref();
    }

    for index in 0..straight.len() {
        if let StructuredStatement::If {
            condition,
            then,
            otherwise,
            ..
        } = &straight[index]
            && otherwise.is_none()
            && StructuredContinuation::ends_with_transfer(then)
        {
            let holds = StructuredStatementFactory::negate(condition);
            if !written_after(&holds, &straight, index + 1)
                && !straight[index + 1..].iter().any(has_label)
            {
                facts.extend(split_condition(&holds));
            }
        }
    }

    // 等式事实 `l == E`：别的事实里的 l 换成 E 也成立。
    let equalities: Vec<Arc<SemanticExpression>> = facts
        .iter()
        .filter(|fact| {
            matches!(&fact.kind, SemanticExpressionKind::Binary { operator, .. }
                if operator.as_ref() == "==")
        })
        .cloned()
        .collect();
    for equality in &equalities {
        let SemanticExpressionKind::Binary {
            left: eq_left,
            right: eq_right,
            ..
        } = &equality.kind
        else {
            continue;
        };
        let peeled_left = peel(eq_left.as_ref());
        let peeled_right = peel(eq_right.as_ref());
        let candidate = if let Some(id) = local_id(peeled_left.as_ref())
            && is_pure_bound(peeled_right.as_ref())
            && !uses_local_arc(&peeled_right, id)
        {
            Some((id, peeled_right.clone()))
        } else if let Some(id) = local_id(peeled_right.as_ref())
            && is_pure_bound(peeled_left.as_ref())
            && !uses_local_arc(&peeled_left, id)
        {
            Some((id, peeled_left.clone()))
        } else {
            None
        };
        if let Some((id, value)) = candidate {
            let substitution: HashMap<i32, Arc<SemanticExpression>> = HashMap::from([(id, value)]);
            let additions: Vec<Arc<SemanticExpression>> = facts
                .iter()
                .filter(|fact| !Arc::ptr_eq(fact, equality) && uses_local_arc(fact, id))
                .map(|fact| substitute(fact, &substitution))
                .collect();
            facts.extend(additions);
        }
    }
    // 符号位掩码事实：`((v & signMask) == 0)` ⇒ `v >= 0`、`((v & signMask) != 0)` ⇒ `v < 0`。
    let raw_facts = facts.clone();
    for raw_fact in raw_facts {
        if let Some(mask_bound) = try_sign_mask_bound(&raw_fact) {
            facts.push(mask_bound);
        }
    }

    // `x >= 0` 与 `x != 0` 并存时推得 `x >= 1`。
    let inequalities = facts.clone();
    for neq in inequalities.iter() {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
            ..
        } = &neq.kind
        else {
            continue;
        };
        if operator.as_ref() != "!=" {
            continue;
        }
        let left_peeled = peel(left.as_ref());
        let right_peeled = peel(right.as_ref());
        let non_zero = if is_integer(left_peeled.as_ref(), 0) {
            Some(right_peeled)
        } else if is_integer(right_peeled.as_ref(), 0) {
            Some(left_peeled)
        } else {
            None
        };
        let Some(non_zero) = non_zero else {
            continue;
        };
        let TypeConstraint::Integer {
            signedness: Signedness::Signed,
            ..
        } = &non_zero.ty
        else {
            continue;
        };
        let int_type = non_zero.ty.clone();
        let has_non_negative = facts.iter().any(|fact| {
            matches!(&fact.kind, SemanticExpressionKind::Binary { operator, left, right, .. }
                if operator.as_ref() == ">="
                    && StructuralEquality::equal_expression(
                        &peel(left.as_ref()),
                        &non_zero,
                    )
                    && is_integer(peel(right.as_ref()).as_ref(), 0))
        });
        if has_non_negative {
            facts.push(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(">="),
                    left: non_zero,
                    right: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I32(1),
                            written_to_register: false,
                        },
                        ty: int_type,
                        evidence: neq.evidence.clone(),
                    }),
                },
                ty: TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: neq.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: neq.evidence.clone(),
            }));
        }
    }

    if across_calls {
        facts.retain(|fact| heap_free(fact.as_ref()));
    }

    let mut map: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    collect_bound_substitutions(&mut map, &straight);
    if across_calls {
        let heap_keys: Vec<i32> = map
            .iter()
            .filter(|(_, value)| !heap_free(value.as_ref()))
            .map(|(key, _)| *key)
            .collect();
        for key in heap_keys {
            map.remove(&key);
        }
    }
    map.insert(iterator_id, initial.clone());
    let mut same_block: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    collect_bound_substitutions(&mut same_block, before);
    same_block.insert(iterator_id, initial.clone());

    for fact in facts.iter() {
        let condition_expr = not_equal_exit_as_less(fact, loop_stmt, iterator_id)
            .unwrap_or_else(|| loop_condition.clone());
        {
            let forwarded = forward_stores(substitute(&condition_expr, &map), &straight);
            if let Some((needed, needed_at_least)) = try_as_bound_at_least(forwarded.as_ref())
                && implies_bound(&substitute(fact, &map), &needed, needed_at_least)
            {
                return true;
            }
        }
        if !written_after(fact, before, 0) {
            let forwarded = forward_stores(substitute(&condition_expr, &same_block), &straight);
            if let Some((nearer, nearer_at_least)) = try_as_bound_at_least(forwarded.as_ref())
                && implies_bound(fact, &nearer, nearer_at_least)
            {
                return true;
            }
        }
        {
            let forwarded = forward_stores(substitute_deep(&condition_expr, &map), &straight);
            if let Some((deep, deep_at_least)) = try_as_bound_at_least(forwarded.as_ref())
                && implies_bound(&substitute_deep(fact, &map), &deep, deep_at_least)
            {
                return true;
            }
        }
    }

    let entry = forward_stores(substitute(&loop_condition, &map), &straight);
    let mut entry_locals: Vec<i32> = Vec::new();
    for node in SemanticExpressionWalk::all(Some(&entry)) {
        if let Some(id) = local_id(node.as_ref())
            && !entry_locals.contains(&id)
        {
            entry_locals.push(id);
        }
    }
    let mut values: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
    for local in entry_locals {
        let Some(at) = straight.iter().rposition(|item| writes_stmt(item, local)) else {
            continue;
        };
        let Some((_, target, value)) = semantic_assign(&straight[at]) else {
            continue;
        };
        if local_id(target.as_ref()).is_none() {
            continue;
        }
        let value = value.clone();
        if (!across_calls || heap_free(value.as_ref()))
            && !written_after(&value, &straight, at + 1)
            && (at >= straight.len() - before.len() || !straight[at + 1..].iter().any(has_label))
        {
            values.insert(local, value);
        }
    }
    let substituted_facts: Vec<Arc<SemanticExpression>> =
        facts.iter().map(|fact| substitute(fact, &map)).collect();
    let entry_substituted = substitute(&substitute(&entry, &values), &map);
    // 有符号值一旦被证明非负，`zero_extend(inner)` 与 `sign_extend(inner)` 数值完全相等。
    let goal = SemanticExpressionMap::map(entry_substituted, &|node: Arc<SemanticExpression>| {
        let SemanticExpressionKind::Unary { operator, operand } = &node.kind else {
            return node;
        };
        if operator.as_ref() != "zero_extend" {
            return node;
        }
        let TypeConstraint::Integer {
            width: inner_width,
            signedness: Signedness::Signed,
            ..
        } = &operand.ty
        else {
            return node;
        };
        if !(*inner_width > 1 && *inner_width < 64) {
            return node;
        }
        let zero_expr = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I32(0),
                written_to_register: false,
            },
            ty: operand.ty.clone(),
            evidence: operand.evidence.clone(),
        });
        let non_negative = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(">="),
                left: operand.clone(),
                right: zero_expr,
            },
            ty: TypeConstraint::Integer {
                width: 1,
                signedness: Signedness::Unsigned,
                evidence: operand.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: operand.evidence.clone(),
        });
        if !super::integer_intervals::ii_proves(&non_negative, &substituted_facts) {
            return node;
        }
        let target_width = match &node.ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => *width,
            _ => 64,
        };
        let mut rewritten = (*node).clone();
        rewritten.kind = SemanticExpressionKind::Unary {
            operator: Arc::from("sign_extend"),
            operand: operand.clone(),
        };
        rewritten.ty = TypeConstraint::Integer {
            width: target_width,
            signedness: Signedness::Signed,
            evidence: node.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        Arc::new(rewritten)
    });
    super::integer_intervals::ii_proves(&goal, &substituted_facts)
}

fn try_sign_mask_bound(fact: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
        ..
    } = &fact.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    let masked_expr = if is_integer(right.as_ref(), 0) {
        left.clone()
    } else if is_integer(left.as_ref(), 0) {
        right.clone()
    } else {
        return None;
    };
    let SemanticExpressionKind::Binary {
        operator: bit_op,
        left: bit_left,
        right: bit_right,
        ..
    } = &masked_expr.kind
    else {
        return None;
    };
    if bit_op.as_ref() != "&" {
        return None;
    }
    let (operand, mask_expr) = if matches!(bit_right.kind, SemanticExpressionKind::Constant { .. }) {
        (bit_left.clone(), bit_right.clone())
    } else {
        (bit_right.clone(), bit_left.clone())
    };
    if !matches!(&mask_expr.kind, SemanticExpressionKind::Constant { .. }) {
        return None;
    }
    let mask = SemanticConstants::try_int64(mask_expr.as_ref())?;
    let operand = (*peel(operand.as_ref())).clone();
    let TypeConstraint::Integer {
        width,
        signedness,
        ..
    } = &operand.ty
    else {
        return None;
    };
    if !(*width >= 2 && *width <= 64) || *signedness == Signedness::Unsigned {
        return None;
    }
    let matches_sign_bit = if *width == 64 {
        mask == i64::MIN
    } else {
        (mask as u64) == (1u64 << (*width - 1)) || mask == -(1i64 << (*width - 1))
    };
    if !matches_sign_bit {
        return None;
    }
    let comparison = if operator.as_ref() == "==" {
        ">="
    } else {
        "<"
    };
    let zero = Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: ConstValue::I32(0),
            written_to_register: false,
        },
        ty: operand.ty.clone(),
        evidence: fact.evidence.clone(),
    });
    Some(Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(comparison),
            left: Arc::new(operand),
            right: zero,
        },
        ty: TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: fact.evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence: fact.evidence.clone(),
    }))
}

fn try_all_blocks(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    let mut blocks = Vec::new();
    if let StructuredStatement::Try { body, .. } = statement {
        blocks.push((**body).clone());
    }
    for clause in statement.try_all_catches().iter() {
        blocks.push((*clause.body).clone());
    }
    if let Some(finally_block) = statement.try_effective_finally() {
        blocks.push(*finally_block);
    }
    blocks
}

/// C# `FactsProveEntry.Implies`（lines 4098-4101）。
fn implies_bound(
    fact: &Arc<SemanticExpression>,
    needed: &Arc<SemanticExpression>,
    needed_at_least: i64,
) -> bool {
    matches!(try_as_bound_at_least(fact.as_ref()), Some((known, known_at_least))
        if known_at_least >= needed_at_least
            && (same_bound(&known, needed) || same_count_like(&known, needed)))
}

/// C# `FactsProveEntry.WrittenAfter`（lines 4124-4132）。
fn written_after(
    fact: &Arc<SemanticExpression>,
    statements: &[StructuredStatement],
    from: usize,
) -> bool {
    let read_locals: HashSet<i32> = SemanticExpressionWalk::all(Some(fact))
        .iter()
        .filter_map(|node| local_id(node.as_ref()))
        .collect();
    let read_params: HashSet<i32> = SemanticExpressionWalk::all(Some(fact))
        .iter()
        .filter_map(|node| parameter_index(node.as_ref()))
        .collect();
    statements[from..].iter().any(|statement| {
        read_locals.iter().any(|id| writes_stmt(statement, *id))
            || read_params
                .iter()
                .any(|idx| writes_parameter(statement, *idx))
    })
}

/// C# `FactsProveEntry.ForwardStores`（lines 4103-4122）。
fn forward_stores(
    entry: Arc<SemanticExpression>,
    straight: &[StructuredStatement],
) -> Arc<SemanticExpression> {
    SemanticExpressionRewrite::expression(
        entry,
        &|node: Arc<SemanticExpression>| {
            let SemanticExpressionKind::Field {
                key: field_key,
                receiver: field_receiver,
                ..
            } = &node.kind
            else {
                return node;
            };
            let field_key = field_key.clone();
            let field_receiver = field_receiver.clone();
            for index in (0..straight.len()).rev() {
                if let Some((_, target, value)) = semantic_assign(&straight[index]) {
                    if matches!(target.kind, SemanticExpressionKind::Field { .. })
                        && StructuralEquality::equal_expression(target.as_ref(), node.as_ref())
                    {
                        let after = &straight[index + 1..];
                        let pure_assignments = after.iter().all(|item| {
                            matches!(semantic_assign(item), Some((_, after_target, assigned))
                                if is_pure(assigned.as_ref())
                                    && (local_id(after_target.as_ref()).is_some()
                                        || matches!(&after_target.kind, SemanticExpressionKind::Field { key, .. }
                                            if *key != field_key)))
                        });
                        let forwardable = is_pure(value.as_ref())
                            && pure_assignments
                            && !written_after(value, after, 0)
                            && field_receiver
                                .as_ref()
                                .is_none_or(|receiver| !written_after(receiver, after, 0));
                        return if forwardable { value.clone() } else { node };
                    }
                    continue;
                }
                // 中间不是简单赋值（调用、控制流、标签）：之前的存储看不清，不往前找。
                return node;
            }
            node
        },
        false,
    )
}

/// C# `SubstituteDeep`（lines 3741-3756）。
fn substitute_deep(
    expression: &Arc<SemanticExpression>,
    substitutions: &HashMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let mut current = expression.clone();
    for _round in 0..4 {
        let next = substitute(&current, substitutions);
        if StructuralEquality::equal_expression(&next, &current) {
            return next;
        }
        current = next;
    }
    current
}

// ---- 表达式 / 语句小工具 ----

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

fn is_unsigned(expression: &SemanticExpression) -> bool {
    // C# `IsUnsigned(compare)`：只看比较两侧的类型。
    matches!(&expression.kind, SemanticExpressionKind::Binary { left, right, .. }
        if matches!(&left.ty, TypeConstraint::Integer { signedness: Signedness::Unsigned, .. })
            || matches!(&right.ty, TypeConstraint::Integer { signedness: Signedness::Unsigned, .. }))
}

/// `Semantic` 语句若为 Assign：返回 (语句, target, value)。
fn semantic_assign(
    statement: &StructuredStatement,
) -> Option<(
    &SemanticStatement,
    &Arc<SemanticExpression>,
    &Arc<SemanticExpression>,
)> {
    let StructuredStatement::Semantic {
        statement: plain, ..
    } = statement
    else {
        return None;
    };
    semantic_assign_stmt(plain)
}

/// `SemanticStatement` 若为 Assign：返回 (语句, target, value)。
fn semantic_assign_stmt(
    statement: &SemanticStatement,
) -> Option<(
    &SemanticStatement,
    &Arc<SemanticExpression>,
    &Arc<SemanticExpression>,
)> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => Some((statement, target, value)),
        _ => None,
    }
}

/// 已剥离表达式若为指定运算符的 Binary：返回 (left, right) 的 Arc。
fn peel_binary(
    expression: &Arc<SemanticExpression>,
    operator: &str,
) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator: op,
            left,
            right,
        } if op.as_ref() == operator => Some((left.clone(), right.clone())),
        _ => None,
    }
}

fn binary_expr(
    operator: &str,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
    evidence: EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(operator),
            left,
            right,
        },
        ty,
        evidence,
    })
}

fn block_statements(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn loop_body_of(statement: &StructuredStatement) -> &StructuredStatement {
    match statement {
        StructuredStatement::For { body, .. } => body.as_ref(),
        other => other,
    }
}

fn with_for_condition(
    statement: &StructuredStatement,
    condition: Arc<SemanticExpression>,
) -> StructuredStatement {
    let mut cloned = statement.clone();
    if let StructuredStatement::For {
        condition: slot, ..
    } = &mut cloned
    {
        *slot = condition;
    }
    cloned
}
