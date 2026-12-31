//! Port of `Khymics.Decompiler/Semantics/FinallyHandlerFolding.cs`.
//!
//! il2cpp 把 C# 的 `try { … } finally { F }` 编成（各版本一致，见 il2cpp.exe 的 C++ 写法）：
//! ```text
//! try { … } catch (Il2CppExceptionWrapper& e) { __last_unhandled_exception = e.ex; goto FINALLY; }
//! FINALLY: F;
//! if (__last_unhandled_exception) il2cpp_codegen_raise_exception(__last_unhandled_exception);   // RETHROW_IF_UNHANDLED
//! ```
//! clang 编出来的落地点是：`if (selector != 1) goto C++ 清理; x0 = __cxa_begin_catch(exc); ex = *x0;
//! [ex 溢出到帧]; __cxa_end_catch(); F; if (ex == null) goto 续流副本 else throw ex;`。
//!
//! 这一趟只做机器层面确定的事，不碰结构：
//! - selector 检查：`!= 1` 那条是"不是托管异常"（外来 C++ 异常）的清理路，托管代码里到不了，落地点直接走 catch 路；
//! - 异常路上 `ex` 不可能为 null（它就是刚捕到的异常），`if (ex == null)` 改成直接再抛；被它守住的续流副本随之不可达；
//! - 没人再读的 `__last_unhandled_exception` 溢出写删掉；
//! - F 被正常路与异常路共用（clang 没把 finally 体复制到正常路）时，给异常路克隆一份 F：
//!   克隆里的检查直接再抛，原件里的检查直接续流（正常路上 `__last_unhandled_exception` 恒为 null）。
//!
//! 带类型过滤（`class_is_assignable_from`）的落地点是 C# `catch (T)`，不在此处理。
//! 处理之后处理器就是"F；throw ex"，结构化后由 `TryFinallyPass` 对着正常路上的 F 收成 `finally`。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::correlated_branch_threading::{collect_definitions, is_cxa};
use super::cxx_landing_pad_folding::CxxLandingPadFolding;
use super::loop_counter_sinking::try_int64;
use super::straight_line_merge::{keep_reachable, statement_successors, with_blocks};

#[derive(Clone, Debug)]
pub struct FinallyHandlerFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 共享 finally 体最多允许的块数：F 是 Dispose / 几次赋值加一个检查，再大就不像 finally。
const MAXIMUM_SHARED_REGION_BLOCKS: usize = 32;

struct HandlerShape {
    selector_block: Option<SemanticBlock>,
    catch_path_block: Option<i32>,
    check_block: Option<SemanticBlock>,
    rethrow_block: i32,
    spill_stores: Vec<(SemanticBlock, SemanticStatement)>,
    shared: Option<SharedFinally>,
}

/// 正常路与异常路共用的 finally 体：链上最后一块 `handoff` 跳进 `entry`，
/// 区域 `region` 以检查块 `check` 收尾。
struct SharedFinally {
    handoff: i32,
    entry: i32,
    region: HashSet<i32>,
    check: i32,
    throw_side: i32,
    continue_side: i32,
}

pub struct FinallyHandlerFolding;

impl FinallyHandlerFolding {
    pub fn apply(method: SemanticMethod) -> FinallyHandlerFoldingResult {
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut handlers: Vec<i32> = Vec::new();
        for block in &method.blocks {
            for target in block.exception_successors.iter() {
                if !handlers.contains(target) {
                    handlers.push(*target);
                }
            }
        }
        if handlers.is_empty() {
            return FinallyHandlerFoldingResult { method, folded: 0 };
        }

        let predecessors = Self::normal_predecessors(&method);
        let definitions = collect_definitions(&method);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut added: Vec<SemanticBlock> = Vec::new();
        let mut next_block_id: i32 = blocks.keys().max().copied().unwrap_or(0) + 1;
        let mut folded: i32 = 0;
        for handler in handlers {
            // 按当前落地点计算「非本落地点路径」可达块（从方法入口及本落地点保护的 try 块沿正常边出发，不经本落地点）
            let normal_reachable = Self::reachable_without_handler(&method, &blocks, handler);
            let Some(entry) = blocks.get(&handler) else {
                continue;
            };
            let Some(shape) = Self::recognize(entry, &blocks, &predecessors, &normal_reachable)
            else {
                continue;
            };

            // selector 检查 → 直接走 catch 路。
            if let (Some(selector), Some(catch_path)) =
                (&shape.selector_block, shape.catch_path_block)
            {
                let evidence = selector
                    .statements
                    .last()
                    .map(|statement| statement.evidence.clone())
                    .unwrap_or_default();
                rewritten.insert(
                    selector.id,
                    Self::replace_terminator(
                        selector,
                        SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: catch_path,
                            },
                            evidence,
                        },
                    ),
                );
                folded += 1;
            }

            // `if (ex == null) 续流副本 else throw ex` → 直接 throw ex。
            if let Some(check) = &shape.check_block {
                let evidence = check
                    .statements
                    .last()
                    .map(|statement| statement.evidence.clone())
                    .unwrap_or_default();
                rewritten.insert(
                    check.id,
                    Self::replace_terminator(
                        check,
                        SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: shape.rethrow_block,
                            },
                            evidence,
                        },
                    ),
                );
                folded += 1;
            }

            if let Some(shared) = &shape.shared {
                // 同一段 F 被两个落地点共用时只克隆一次就够
                if shared.region.iter().any(|id| rewritten.contains_key(id)) {
                    continue;
                }
                folded += Self::clone_shared_finally(
                    shared,
                    &blocks,
                    &mut rewritten,
                    &mut added,
                    &mut next_block_id,
                );
            }

            // 溢出写：没有任何块再读那一格才删。
            for (block, statement) in &shape.spill_stores {
                if Self::spill_is_read(&method, statement, &definitions) {
                    continue;
                }
                let current = rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone());
                // C# 的 `Remove(statement)` 按值删第一个相等项（全删可能多删重复语句），只删一次：
                let mut statements: Vec<SemanticStatement> = current.statements.to_vec();
                if let Some(position) = statements.iter().position(|item| item == statement) {
                    statements.remove(position);
                }
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: current.id,
                        statements: Arc::from(statements),
                        exception_successors: current.exception_successors.clone(),
                    },
                );
                folded += 1;
            }
        }

        if rewritten.is_empty() && added.is_empty() {
            return FinallyHandlerFoldingResult { method, folded: 0 };
        }

        let base = with_blocks(&method, {
            let mut all = method.blocks.clone();
            all.extend(added);
            all
        });
        FinallyHandlerFoldingResult {
            method: keep_reachable(&base, &rewritten),
            folded,
        }
    }

    /// 从落地点入口顺着单出口链往下走，认出 begin_catch / ex / end_catch / F / 再抛检查。
    /// 链上出现类型过滤或别的分叉就不是 finally 落地点。
    fn recognize(
        entry: &SemanticBlock,
        blocks: &HashMap<i32, SemanticBlock>,
        predecessors: &HashMap<i32, HashSet<i32>>,
        normal_reachable: &HashSet<i32>,
    ) -> Option<HandlerShape> {
        let mut selector_block: Option<SemanticBlock> = None;
        let mut catch_path: Option<i32> = None;
        let mut current: SemanticBlock = entry.clone();
        let mut visited: HashSet<i32> = HashSet::new();

        let mut begin_result: Option<i32> = None;
        let mut exception_local: Option<i32> = None;
        let mut exception_copies: HashSet<i32> = HashSet::new();
        let mut spills: Vec<(SemanticBlock, SemanticStatement)> = Vec::new();
        let mut saw_end_catch = false;
        let mut check_block: Option<SemanticBlock> = None;
        let mut rethrow_block: Option<i32> = None;
        let mut shared: Option<SharedFinally> = None;
        let mut previous_hop: Option<i32> = None;

        for _ in 0..64 {
            if !visited.insert(current.id) {
                break;
            }
            for statement in current.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && is_cxa(value, "begin_catch") =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            begin_result = Some(*id);
                        }
                    }
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                                if name.as_ref() == "load.unknown" && !arguments.is_empty())
                            && begin_result.is_some() =>
                    {
                        // `ex = wrapper->ex`
                        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                            &value.kind
                        {
                            if let SemanticExpressionKind::Local { id: basis, .. } =
                                &arguments[0].kind
                            {
                                if Some(*basis) == begin_result {
                                    if let SemanticExpressionKind::Local { id: target_id, .. } =
                                        &target.kind
                                    {
                                        exception_local.get_or_insert(*target_id);
                                        exception_copies.insert(*target_id);
                                    }
                                }
                            }
                        }
                    }
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. })
                            && matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if exception_copies.contains(source)) =>
                    {
                        // φ 拷贝：`__last_unhandled_exception = ex`。
                        if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                            exception_copies.insert(*target_id);
                        }
                    }
                    SemanticStatementKind::StoreIntrinsic {
                        name, arguments, ..
                    } if name.as_ref() == "store.unknown" && !arguments.is_empty() => {
                        // ex 溢出到帧
                        if let Some(ex) = exception_local {
                            if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                                if *id == ex && Self::is_frame_store(statement) {
                                    spills.push((current.clone(), statement.clone()));
                                }
                            }
                        }
                    }
                    SemanticStatementKind::Expression { value }
                    | SemanticStatementKind::Assign { value, .. }
                        if is_cxa(value, "end_catch") =>
                    {
                        saw_end_catch = true;
                    }
                    SemanticStatementKind::Throw { value, .. } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if exception_copies.contains(id)) =>
                    {
                        // 直接再抛：没有检查可删，但 selector / 溢出照旧处理。
                        rethrow_block = Some(current.id);
                    }
                    SemanticStatementKind::Expression { value }
                    | SemanticStatementKind::Assign { value, .. }
                        if is_assignable_from_intrinsic(value) =>
                    {
                        // 有类型过滤：这是 catch (T)。
                        return None;
                    }
                    _ => {}
                }
            }

            if rethrow_block.is_some() {
                break;
            }

            let terminator = current.statements.last().cloned();
            if let Some(term) = &terminator {
                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &term.kind
                {
                    if begin_result.is_none() && selector_block.is_none() {
                        if let Some(managed) = CxxLandingPadFolding::managed_catch_arm(
                            *true_block,
                            *false_block,
                            condition,
                            blocks,
                        ) {
                            selector_block = Some(current.clone());
                            // `sel != 1` 为真走清理；`sel == 1` 为真走 catch。
                            catch_path = Some(managed);
                            current = blocks.get(&managed)?.clone();
                            continue;
                        }
                    }
                }
            }

            if let Some(term) = &terminator {
                if let SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                } = &term.kind
                {
                    if exception_local.is_some() {
                        if let Some((ex_id, null_when_true)) =
                            Self::try_null_test(condition, &exception_copies)
                        {
                            let rethrow = if null_when_true {
                                *false_block
                            } else {
                                *true_block
                            };
                            if !Self::throws_local(rethrow, ex_id, blocks) {
                                return None;
                            }
                            check_block = Some(current.clone());
                            rethrow_block = Some(rethrow);
                            break;
                        }

                        // F 自己带分叉：按区域收到再抛检查为止。
                        if !saw_end_catch {
                            return None;
                        }
                        let branched = Self::try_shared_finally(
                            current.id,
                            current.id,
                            &exception_copies,
                            blocks,
                        )?;
                        let branched_check = blocks.get(&branched.check)?.clone();

                        // 这段 F 走到后面并进了正常路也走的块：按共用的 F 克隆一份给异常路。
                        let joins_normal = branched.region.iter().any(|id| {
                            predecessors.get(id).is_some_and(|entering| {
                                entering.iter().any(|source| {
                                    normal_reachable.contains(source)
                                        && !branched.region.contains(source)
                                })
                            })
                        });
                        if joins_normal {
                            let handoff = previous_hop?;
                            let joined = Self::try_shared_finally(
                                handoff,
                                current.id,
                                &exception_copies,
                                blocks,
                            )?;
                            rethrow_block = Some(joined.throw_side);
                            shared = Some(joined);
                            break;
                        }

                        check_block = Some(branched_check);
                        rethrow_block = Some(branched.throw_side);
                        break;
                    }
                }
            }

            if let Some(term) = &terminator {
                if let SemanticStatementKind::Branch { target_block } = &term.kind {
                    if let Some(following) = blocks.get(target_block).cloned() {
                        // end_catch 之后跳进一块正常路也会走的块：F 没有被复制，两条路共用它。
                        if saw_end_catch
                            && exception_local.is_some()
                            && predecessors.get(&following.id).is_some_and(|incoming| {
                                incoming
                                    .iter()
                                    .any(|id| *id != current.id && normal_reachable.contains(id))
                            })
                        {
                            let found = Self::try_shared_finally(
                                current.id,
                                following.id,
                                &exception_copies,
                                blocks,
                            )?;
                            rethrow_block = Some(found.throw_side);
                            shared = Some(found);
                            break;
                        }

                        previous_hop = Some(current.id);
                        current = following;
                        continue;
                    }
                }
            }

            return None;
        }

        if begin_result.is_none()
            || exception_local.is_none()
            || rethrow_block.is_none()
            || !saw_end_catch
        {
            return None;
        }

        Some(HandlerShape {
            selector_block,
            catch_path_block: catch_path,
            check_block,
            rethrow_block: rethrow_block.unwrap(),
            spill_stores: spills,
            shared,
        })
    }

    /// 从共享入口出发沿语句后继收 F：一直收到 `if (ex == null)` 检查块为止；区域封闭、无环、
    /// 不含 return / 间接跳转。检查块的两个后继不算在区域里。
    fn try_shared_finally(
        handoff: i32,
        entry: i32,
        exception_copies: &HashSet<i32>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<SharedFinally> {
        let mut region: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![entry];
        let mut check: Option<i32> = None;
        let mut throw_side: i32 = 0;
        let mut continue_side: i32 = 0;
        while let Some(id) = pending.pop() {
            if !region.insert(id) {
                continue;
            }
            if region.len() > MAXIMUM_SHARED_REGION_BLOCKS {
                return None;
            }
            let block = blocks.get(&id)?;
            let terminator = block.statements.last().cloned();
            match terminator.as_ref().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::ConditionalBranch {
                    condition,
                    true_block,
                    false_block,
                }) if Self::try_null_test(
                    condition,
                    &Self::with_copies_in(block, exception_copies),
                )
                .is_some() =>
                {
                    let (ex_id, null_when_true) = Self::try_null_test(
                        condition,
                        &Self::with_copies_in(block, exception_copies),
                    )?;
                    let rethrow = if null_when_true {
                        *false_block
                    } else {
                        *true_block
                    };
                    let resume = if null_when_true {
                        *true_block
                    } else {
                        *false_block
                    };
                    if !Self::throws_local(rethrow, ex_id, blocks) {
                        return None;
                    }
                    if let Some(other) = check {
                        if other != id {
                            return None;
                        }
                    }
                    check = Some(id);
                    throw_side = rethrow;
                    continue_side = resume;
                }
                Some(
                    SemanticStatementKind::Branch { .. }
                    | SemanticStatementKind::ConditionalBranch { .. },
                ) => {
                    pending.extend(statement_successors(block));
                }
                Some(SemanticStatementKind::Throw { .. }) => {}
                _ => return None,
            }
        }

        let check_id = check?;
        if Self::has_cycle(&region, check_id, blocks) {
            return None;
        }

        Some(SharedFinally {
            handoff,
            entry,
            region,
            check: check_id,
            throw_side,
            continue_side,
        })
    }

    /// 异常局部的拷贝再加上这一块里从它们拷出来的（按语句先后，拷完又被别的值覆盖的不算）
    fn with_copies_in(block: &SemanticBlock, exception_copies: &HashSet<i32>) -> HashSet<i32> {
        let mut extended: Option<HashSet<i32>> = None;
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };
            let current = extended.as_ref().unwrap_or(exception_copies);
            if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if current.contains(id))
            {
                extended
                    .get_or_insert_with(|| exception_copies.clone())
                    .insert(*target_id);
            } else if current.contains(target_id) {
                extended
                    .get_or_insert_with(|| exception_copies.clone())
                    .remove(target_id);
            }
        }
        extended.unwrap_or_else(|| exception_copies.clone())
    }

    fn has_cycle(region: &HashSet<i32>, check: i32, blocks: &HashMap<i32, SemanticBlock>) -> bool {
        fn visit(
            id: i32,
            check: i32,
            region: &HashSet<i32>,
            blocks: &HashMap<i32, SemanticBlock>,
            state: &mut HashMap<i32, i32>,
        ) -> bool {
            match state.get(&id).copied() {
                Some(1) => return true,
                Some(_) => return false,
                None => {}
            }
            state.insert(id, 1);
            if id != check {
                if let Some(block) = blocks.get(&id) {
                    for successor in statement_successors(block) {
                        if region.contains(&successor)
                            && visit(successor, check, region, blocks, state)
                        {
                            return true;
                        }
                    }
                }
            }
            state.insert(id, 2);
            false
        }

        let mut state: HashMap<i32, i32> = HashMap::new();
        region
            .iter()
            .any(|&start| visit(start, check, region, blocks, &mut state))
    }

    /// 给异常路克隆一份 F：链尾改跳克隆入口；克隆里的检查直接再抛，原件里的检查直接续流。
    /// 克隆块保留原来的异常后继（C++ 清理落地点两边共用）。
    fn clone_shared_finally(
        shared: &SharedFinally,
        blocks: &HashMap<i32, SemanticBlock>,
        rewritten: &mut HashMap<i32, SemanticBlock>,
        added: &mut Vec<SemanticBlock>,
        next_block_id: &mut i32,
    ) -> i32 {
        let mut map: HashMap<i32, i32> = HashMap::new();
        let mut ordered: Vec<i32> = shared.region.iter().copied().collect();
        ordered.sort_unstable();
        for id in &ordered {
            map.insert(*id, *next_block_id);
            *next_block_id += 1;
        }

        for &id in &ordered {
            let block = &blocks[&id];
            let mut statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|stmt| Self::remap(stmt, &map))
                .collect();
            if id == shared.check {
                let evidence = block
                    .statements
                    .last()
                    .map(|statement| statement.evidence.clone())
                    .unwrap_or_default();
                if let Some(last_statement) = statements.last_mut() {
                    *last_statement = SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: shared.throw_side,
                        },
                        evidence: evidence.clone(),
                    };
                } else {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Branch {
                            target_block: shared.throw_side,
                        },
                        evidence: evidence.clone(),
                    });
                }
                rewritten.insert(
                    id,
                    Self::replace_terminator(
                        block,
                        SemanticStatement {
                            kind: SemanticStatementKind::Branch {
                                target_block: shared.continue_side,
                            },
                            evidence,
                        },
                    ),
                );
            }
            added.push(SemanticBlock {
                id: map[&id],
                statements: Arc::from(statements),
                exception_successors: block.exception_successors.clone(),
            });
        }

        let handoff = rewritten
            .get(&shared.handoff)
            .cloned()
            .unwrap_or_else(|| blocks[&shared.handoff].clone());
        let evidence = handoff
            .statements
            .last()
            .map(|statement| statement.evidence.clone())
            .unwrap_or_default();
        rewritten.insert(
            shared.handoff,
            Self::replace_terminator(
                &handoff,
                SemanticStatement {
                    kind: SemanticStatementKind::Branch {
                        target_block: map[&shared.entry],
                    },
                    evidence,
                },
            ),
        );
        (shared.region.len() + 1) as i32
    }

    /// 跳转目标落在区域内的改指克隆；其余语句复制一份新实例（后面的趟按引用记账）。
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

    /// 计算「不经过当前落地点 handler」能沿正常语句边到达的块集合：
    /// 种子包含方法入口以及所有把异常边指向 handler 的受保护 try 块。
    fn reachable_without_handler(
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
        handler: i32,
    ) -> HashSet<i32> {
        let mut reachable: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = Vec::new();
        if method.entry_block_id != handler {
            pending.push(method.entry_block_id);
        }
        for block in &method.blocks {
            if block.id != handler && block.exception_successors.contains(&handler) {
                pending.push(block.id);
            }
        }
        while let Some(id) = pending.pop() {
            if id == handler || !reachable.insert(id) {
                continue;
            }
            if let Some(block) = blocks.get(&id) {
                for successor in statement_successors(block) {
                    if successor != handler {
                        pending.push(successor);
                    }
                }
            }
        }
        reachable
    }

    fn normal_predecessors(method: &SemanticMethod) -> HashMap<i32, HashSet<i32>> {
        let mut predecessors: HashMap<i32, HashSet<i32>> = HashMap::new();
        for block in &method.blocks {
            for successor in statement_successors(block) {
                predecessors.entry(successor).or_default().insert(block.id);
            }
        }
        predecessors
    }

    /// 目标块（可经 φ 拷贝块）以 `throw ex` 收尾。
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
                    SemanticStatementKind::Assign { target, value }
                        if matches!(
                            &target.kind,
                            SemanticExpressionKind::Local { id: _target_id, .. }
                        ) && matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if copies.contains(source)) =>
                    {
                        if let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind {
                            copies.insert(*target_id);
                        }
                    }
                    _ => {}
                }
            }
            match block.statements.last().map(|stmt| &stmt.kind) {
                Some(SemanticStatementKind::Branch { target_block }) => {
                    current_id = *target_block;
                }
                _ => return false,
            }
        }
        false
    }

    /// `ex == null` / `ex != null`，ex 是异常局部或它的某个拷贝。
    fn try_null_test(
        condition: &SemanticExpression,
        exception_copies: &HashSet<i32>,
    ) -> Option<(i32, bool)> {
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
        if !exception_copies.contains(id) {
            return None;
        }
        Some((*id, operator.as_ref() == "=="))
    }

    fn is_frame_store(statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return false;
        };
        arguments.len() >= 2
            && (arguments.len() == 2 || try_int64(&arguments[arguments.len() - 1]).is_some())
            && Self::is_frame_pointer(
                &arguments[if arguments.len() == 2 {
                    1
                } else {
                    arguments.len() - 2
                }],
            )
    }

    /// 帧指针在 SSA 里经常已经不叫 `sp`：lost-sp 是 `default - N` 或未绑定 live-in `sp#0 - N`，
    /// ARM64 序言留下的是 `fp` / `x29`。2020–6000 都是这一套。
    // NOTE(port): C# 还问 `FramePointerAddressFolding.IsLostStackAllocation /
    // IsStackPointerLiveIn / IsFrameAddress`（F2，未移植）；这里只认命名帧根，
    // 其余情形 `spill_is_read` 保守返回 true（不删活溢出）。
    fn is_frame_pointer(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } => {
                name.eq_ignore_ascii_case("sp")
                    || name.eq_ignore_ascii_case("wsp")
                    || name.eq_ignore_ascii_case("fp")
                    || name.eq_ignore_ascii_case("x29")
            }
            _ => false,
        }
    }

    /// 那一格帧还有人读（正常路 / 别的落地点也在用 `__last_unhandled_exception`）就不能删；
    /// 无法解析成规范帧槽时保守视作仍被读取，绝不误删活的异常溢出。
    // NOTE(port): 规范帧槽解析走 F2 的 `FrameAddresses.TryFlatten` +
    // `FramePointerAddressFolding.StackAllocationOffset`（未移植）；这里只认
    // 命名帧根（sp/wsp/fp/x29）加常量偏移的负荷，其余一律保守保留。
    fn spill_is_read(
        method: &SemanticMethod,
        store: &SemanticStatement,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            arguments,
            access_width,
            ..
        } = &store.kind
        else {
            return true;
        };
        if arguments.len() < 2 {
            return true;
        }
        let store_base = &arguments[if arguments.len() == 2 {
            1
        } else {
            arguments.len() - 2
        }];
        let store_extra: i64 = if arguments.len() == 2 {
            0
        } else {
            match try_int64(&arguments[arguments.len() - 1]) {
                Some(value) => value,
                None => return true,
            }
        };
        let Some(store_slot) = Self::try_canonical_frame_slot(store_base, store_extra, definitions)
        else {
            return true;
        };

        let write_bytes: i64 = if *access_width > 0 {
            *access_width as i64
        } else {
            8
        };
        let write_end = store_slot.1 + write_bytes;
        for expression in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments: load_args,
                access_width: load_width,
                ..
            } = &expression.kind
            {
                if !matches!(name.as_ref(), "load.unknown" | "load.compound")
                    || load_args.is_empty()
                {
                    continue;
                }
                let load_extra: Option<i64> = if load_args.len() == 1 {
                    Some(0)
                } else {
                    try_int64(&load_args[1])
                };
                match load_extra {
                    None => {
                        if let Some(indexed_base) =
                            Self::try_canonical_frame_slot(&load_args[0], 0, definitions)
                        {
                            if indexed_base.0 == store_slot.0 {
                                return true;
                            }
                        }
                    }
                    Some(extra) => {
                        if let Some(load_slot) =
                            Self::try_canonical_frame_slot(&load_args[0], extra, definitions)
                        {
                            if load_slot.0 == store_slot.0 {
                                let load_bytes: i64 = if *load_width > 0 {
                                    *load_width as i64
                                } else {
                                    8
                                };
                                if load_slot.1 < write_end
                                    && load_slot.1 + load_bytes > store_slot.1
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// (frame_id, offset)；只认命名帧根，定义链经拷贝局部穿透。
    fn try_canonical_frame_slot(
        base: &SemanticExpression,
        extra_offset: i64,
        definitions: &HashMap<i32, SemanticExpression>,
    ) -> Option<(i32, i64)> {
        let (root, offset) = flatten_simple(base, extra_offset, definitions)?;
        match &root.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if Self::is_frame_pointer(&root) {
                    Some((canonical_frame(*id, definitions), offset))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn replace_terminator(block: &SemanticBlock, terminator: SemanticStatement) -> SemanticBlock {
        let mut statements = block.statements.to_vec();
        match statements.len() {
            // Empty blocks have no terminator yet; the replacement becomes the
            // terminator instead of underflowing `len() - 1`.
            0 => statements.push(terminator),
            n => statements[n - 1] = terminator,
        }
        SemanticBlock {
            id: block.id,
            statements: Arc::from(statements),
            exception_successors: block.exception_successors.clone(),
        }
    }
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
            value: khymics_core::ir::ConstValue::Null,
            ..
        }
    )
}

/// C# 的 `RuntimeIntrinsic.Operation == IsAssignableFrom` 检查。
fn is_assignable_from_intrinsic(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
        if name.as_ref() == "il2cpp.is_assignable_from"
            || expression.runtime_operation()
                == Some(super::runtime_operations::RuntimeOperation::IsAssignableFrom))
}

/// 简化版 `FrameAddresses.TryFlatten`：沿定义追局部的 `+/- 常量` 与宽度转换，
/// 返回 (root, offset)。NOTE(port): F2 的完整 TryFlatten（含 ALLOCA 展开等）接线后替换。
pub(crate) fn flatten_simple(
    expression: &SemanticExpression,
    extra_offset: i64,
    definitions: &HashMap<i32, SemanticExpression>,
) -> Option<(SemanticExpression, i64)> {
    let mut current = expression.clone();
    let mut offset = extra_offset;
    let mut visited: HashSet<i32> = HashSet::new();
    for _ in 0..16 {
        match &current.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if !visited.insert(*id) {
                    break;
                }
                match definitions.get(id) {
                    Some(defined) => current = defined.clone(),
                    None => break,
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                if matches!(operator.as_ref(), "+" | "add") {
                    if let Some(value) = try_int64(right) {
                        offset += value;
                        current = (**left).clone();
                        continue;
                    }
                    if let Some(value) = try_int64(left) {
                        offset += value;
                        current = (**right).clone();
                        continue;
                    }
                } else if matches!(operator.as_ref(), "-" | "sub") {
                    if let Some(value) = try_int64(right) {
                        offset -= value;
                        current = (**left).clone();
                        continue;
                    }
                }
                break;
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "truncate"
                        | "cast"
                        | "zero_extend"
                        | "sign_extend"
                        | "zext"
                        | "sext"
                        | "int_convert"
                        | "uint_convert"
                ) =>
            {
                current = (**operand).clone();
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                match try_int64(&arguments[1]) {
                    Some(value) => {
                        offset += value;
                        current = arguments[0].clone();
                    }
                    None => break,
                }
            }
            _ => break,
        }
    }
    Some((current, offset))
}

fn canonical_frame(local_id: i32, definitions: &HashMap<i32, SemanticExpression>) -> i32 {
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
