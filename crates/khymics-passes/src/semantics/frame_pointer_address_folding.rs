//! Port of `Khymics.Decompiler/Semantics/FramePointerAddressFolding.cs` (1486 lines).
//!
//! NOTE(port): 全量移植完成——`Apply` / `FindFramePointer`、`IsUnreadZeroStore` /
//! `ObservedFrameOffsets` / `CollectDerivedFrameOffsetSets` /
//! `CollectDerivedFrameOffsets` / `TryOffsetFromFrame` / `CollectAddressOffsets`
//! ×2 / `TryMemoryOffset` / `TryFrameStoreOffsets` / `TryStoreDestination` /
//! `IsZeroStoreToFrame` / `IsZeroValue` / `SameFrame`、`FrameRewriter`
//! （C# `Rewrite` 1028–1357）、`DestinationIndex` / `LooksLikeAddress` /
//! `IsPointerSide` / `TryFrameOffset` / `IsFloatScalar` 与 `TraceFloatFrame`。
//! 残余精确差异：
//! - Rust 的 `StoreIntrinsic` 没有 `KnownAddressStart` 字段：本文件的目的地推导
//!   按 C# 的 name/arity 回退分支原样落地（无该字段时即回退分支）；宽度核对走
//!   `FrameByteIntervals`，其内部用 `value_count` 派生的 `known_address_start()`
//!   辅助方法，未引入新字段。
//! - C# `FrameRewriter` 按位置（address 与否）递归改写，底向的
//!   `SemanticExpressionRewrite` 表达不了该上下文，故这里按 Arc 递归原样移植，
//!   用 `Arc::ptr_eq` 对应 C# 的 `ReferenceEquals` 未变更判定。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::analysis::origins::origin_scope::OriginScope;

use super::frame_byte_intervals::FrameByteIntervals;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_reachability::SemanticReachability;
use super::stack_argument_binding::StackArgumentBinding;
/// C# `record FramePointerAddressFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FramePointerAddressFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct FramePointerAddressFolding;

impl FramePointerAddressFolding {
    /// C# `Apply` (FramePointerAddressFolding.cs:26)。
    pub fn apply(method: SemanticMethod) -> FramePointerAddressFoldingResult {
        let Some(frame) = Self::find_frame_pointer(&method) else {
            return FramePointerAddressFoldingResult { method, folded: 0 };
        };

        let trace_method = if Self::trace_float_frame() {
            Some(method.method.to_string())
        } else {
            None
        };
        // 清栈的 stp qzr 没有读者；strb wzr, [sp, #off] 再把 sp+off 传去装箱，
        // 那个 0 就是 false。只删没有对应读或取址的零写入。
        let derived_frame_offsets = Self::collect_derived_frame_offsets(&method, &frame);
        let derived_frame_offset_sets =
            Self::collect_derived_frame_offset_sets(&method, &frame, &derived_frame_offsets);
        let observed = Self::observed_frame_offsets(
            &method,
            &frame,
            &derived_frame_offsets,
            &derived_frame_offset_sets,
        );
        let rewriter = FrameRewriter {
            frame: frame.clone(),
            trace_method,
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded: i32 = 0;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = rewriter.rewrite_statement(statement, &mut folded);
                if Self::is_unread_zero_store(
                    &next,
                    &frame,
                    &derived_frame_offsets,
                    &derived_frame_offset_sets,
                    &observed,
                ) {
                    folded += 1;
                    changed = true;
                    continue;
                }

                if next != *statement {
                    changed = true;
                }
                statements.push(next);
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        Arc::from(statements),
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded == 0 {
            FramePointerAddressFoldingResult { method, folded: 0 }
        } else {
            FramePointerAddressFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            }
        }
    }

    /// C# `TraceFloatFrame` (:24)：`IL2CPP_TRACE_FLOATFRAME=1` 时每次把地址位置上的
    /// float 值换成帧指针都打一行（这条规则只凭类型形状，要逐条核对）。
    fn trace_float_frame() -> bool {
        static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_FLOATFRAME") == Some("1"))
    }

    /// C# `FindFramePointer` (:76)。
    fn find_frame_pointer(method: &SemanticMethod) -> Option<Arc<SemanticExpression>> {
        let mut named: Vec<Arc<SemanticExpression>> = Vec::new();
        let mut derived: Option<Arc<SemanticExpression>> = None;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { preferred_name, .. } = &target.kind else {
                continue;
            };
            if matches!(
                preferred_name.as_deref(),
                Some("sp") | Some("wsp") | Some("rsp") | Some("esp")
            ) {
                named.push(target.clone());
            }
            if derived.is_none() && Self::is_frame_derivation(value) {
                derived = Some(target.clone());
            }
        }

        if !named.is_empty() {
            let definitions = SemanticDefinitions::collect(method);
            let mut best: Option<(i64, Arc<SemanticExpression>)> = None;
            for target in &named {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let Some(definition) = definitions.get(id) else {
                    continue;
                };
                if Self::is_synthetic_inlined_subframe(definition, &definitions, 0) {
                    continue;
                }
                let Some(offset) = Self::stack_allocation_offset(definition, &definitions, 0) else {
                    continue;
                };
                if best.as_ref().is_none_or(|(current, _)| offset < *current) {
                    best = Some((offset, target.clone()));
                }
            }
            if let Some((_, chosen)) = best {
                return Some(chosen);
            }
            return named.last().cloned();
        }
        derived
    }

    fn is_synthetic_inlined_subframe(
        expression: &SemanticExpression,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        if expression
            .evidence
            .items()
            .iter()
            .any(|item| item.rule_id.as_ref() == "inline.subframe")
        {
            return true;
        }
        if depth >= 8 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => definitions
                .get(id)
                .is_some_and(|defined| Self::is_synthetic_inlined_subframe(defined, definitions, depth + 1)),
            SemanticExpressionKind::Binary {
                operator, left, right, ..
            } if matches!(operator.as_ref(), "-" | "+") => {
                Self::is_synthetic_inlined_subframe(left, definitions, depth + 1)
                    || Self::is_synthetic_inlined_subframe(right, definitions, depth + 1)
            }
            _ => Self::try_writeback(expression)
                .is_some_and(|(stored, _)| Self::is_synthetic_inlined_subframe(&stored, definitions, depth + 1)),
        }
    }

    /// live-in `sp` 丢失后，帧分配会变成 `placeholder - N`（N 按 16 字节对齐）。
    pub fn is_lost_stack_allocation(expression: &SemanticExpression) -> bool {
        Self::try_lost_stack_pointer(expression).is_some()
    }

    /// 丢失的入口 `sp` 开槽结果相对原 sp 的位移。
    pub fn try_lost_stack_pointer(expression: &SemanticExpression) -> Option<i64> {
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "-"
            && let Some(size) = SemanticConstants::try_int64(right)
            && Self::is_aligned_stack_size(size)
        {
            if Self::is_zero_like_base(left) || Self::is_stack_pointer_live_in(left) {
                return Some(-size);
            }
            if let Some(inner) = Self::try_lost_stack_pointer(left) {
                return Some(inner - size);
            }
        }

        if let Some((stored, displacement)) = Self::try_writeback(expression)
            && displacement < 0
            && Self::is_aligned_stack_size(-displacement)
        {
            if Self::is_zero_like_base(stored) {
                return Some(displacement);
            }
            if let Some(inner) = Self::try_lost_stack_pointer(stored) {
                return Some(inner + displacement);
            }
        }

        None
    }

    fn is_aligned_stack_size(size: i64) -> bool {
        if khymics_frontend::disasm::call_abi::is_arm32() {
            size >= 4 && size % 4 == 0 && size <= 1 << 20
        } else {
            size >= 16 && size % 16 == 0 && size <= 1 << 20
        }
    }

    fn try_writeback(expression: &SemanticExpression) -> Option<(&SemanticExpression, i64)> {
        let arguments: &[SemanticExpression] = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
            ) && arguments.len() >= 2 => arguments,
            SemanticExpressionKind::Call {
                display_name,
                arguments,
                ..
            } if matches!(
                display_name.as_ref(),
                "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
            ) && arguments.len() >= 2 => {
                arguments
            }
            _ => return None,
        };
        Some((&arguments[0], SemanticConstants::try_int64(&arguments[1])?))
    }

    pub fn is_zero_like_base(expression: &SemanticExpression) -> bool {
        (SemanticConstants::try_int64(expression) == Some(0))
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Unknown { reason, .. }
                    if reason.starts_with("调用破坏了 caller-saved")
                        || reason.starts_with("未绑定的 SSA live-in ")
            )
            || matches!(
                &expression.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "Default" | "Uninitialized")
            )
    }

    pub fn is_stack_pointer_live_in(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Unknown { reason, .. }
                if Self::is_stack_pointer_live_in_reason(reason)
        )
    }

    /// 相对丢失入口 `sp` 的位移：开槽本身，或再加/减常量、再一次 writeback。
    /// C# `TryOffsetFromLostFrame` (FramePointerAddressFolding.cs:217)。
    pub fn try_offset_from_lost_frame(
        expression: &SemanticExpression,
        assignments: Option<&indexmap::IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Option<i64> {
        Self::try_offset_from_lost_frame_inner(
            expression,
            assignments,
            &mut std::collections::HashSet::new(),
        )
    }

    fn try_offset_from_lost_frame_inner(
        expression: &SemanticExpression,
        assignments: Option<&indexmap::IndexMap<i32, Arc<SemanticExpression>>>,
        visited: &mut std::collections::HashSet<i32>,
    ) -> Option<i64> {
        let mut current_owned: SemanticExpression = expression.clone();
        for _depth in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current_owned.kind else {
                break;
            };
            let Some(assignments) = assignments else {
                break;
            };
            let Some(definition) = assignments.get(id) else {
                break;
            };
            // writeback / ptr.add 经常把同一号局部写回自己：每次递归都会再剥一遍定义，深度上限挡不住环。
            if !visited.insert(*id) {
                return None;
            }
            current_owned = (**definition).clone();
        }
        let current: &SemanticExpression = &current_owned;

        if let Some(offset) = Self::try_lost_stack_pointer(current) {
            return Some(offset);
        }

        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(addend) = SemanticConstants::try_int64(right)
                    && let Some(offset) =
                        Self::try_offset_from_lost_frame_inner(left, assignments, visited)
                {
                    return Some(offset + addend);
                }
                if let Some(addend) = SemanticConstants::try_int64(left)
                    && let Some(offset) =
                        Self::try_offset_from_lost_frame_inner(right, assignments, visited)
                {
                    return Some(offset + addend);
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub") => {
                let subtrahend = SemanticConstants::try_int64(right)?;
                let offset = Self::try_offset_from_lost_frame_inner(left, assignments, visited)?;
                Some(offset - subtrahend)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                if let Some(delta) = SemanticConstants::try_int64(&arguments[1])
                    && let Some(offset) =
                        Self::try_offset_from_lost_frame_inner(&arguments[0], assignments, visited)
                {
                    return Some(offset + delta);
                }
                if let Some(delta) = SemanticConstants::try_int64(&arguments[0])
                    && let Some(offset) =
                        Self::try_offset_from_lost_frame_inner(&arguments[1], assignments, visited)
                {
                    return Some(offset + delta);
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub") && arguments.len() == 2 => {
                let minus = SemanticConstants::try_int64(&arguments[1])?;
                let offset =
                    Self::try_offset_from_lost_frame_inner(&arguments[0], assignments, visited)?;
                Some(offset - minus)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "|" => {
                if let Some(right_bits) = SemanticConstants::try_int64(right)
                    && (1..16).contains(&right_bits)
                    && let Some(left_aligned) =
                        Self::try_offset_from_lost_frame_inner(left, assignments, visited)
                    && (left_aligned & right_bits) == 0
                {
                    return Some(left_aligned + right_bits);
                }
                if let Some(left_bits) = SemanticConstants::try_int64(left)
                    && (1..16).contains(&left_bits)
                    && let Some(right_aligned) =
                        Self::try_offset_from_lost_frame_inner(right, assignments, visited)
                    && (right_aligned & left_bits) == 0
                {
                    return Some(right_aligned + left_bits);
                }
                None
            }
            _ => {
                let (stored, displacement) = Self::try_writeback(current)?;
                if let Some(offset) =
                    Self::try_offset_from_lost_frame_inner(stored, assignments, visited)
                {
                    return Some(offset + displacement);
                }
                if Self::is_zero_like_base(stored)
                    && displacement < 0
                    && Self::is_aligned_stack_size(-displacement)
                {
                    return Some(displacement);
                }
                None
            }
        }
    }

    /// 表达式是不是从 `sp` 长出来的帧地址。C# `IsFrameAddress` (FramePointerAddressFolding.cs:371)。
    pub fn is_frame_address(expression: &SemanticExpression) -> bool {
        Self::is_frame_derivation(expression)
    }

    fn is_frame_derivation(expression: &SemanticExpression) -> bool {
        if Self::is_lost_stack_allocation(expression) {
            return true;
        }
        match &expression.kind {
            SemanticExpressionKind::Unknown { reason, .. } => {
                Self::is_stack_pointer_live_in_reason(reason)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-") => {
                (Self::is_frame_derivation(left)
                    && matches!(right.kind, SemanticExpressionKind::Constant { .. }))
                    || (Self::is_frame_derivation(right)
                        && matches!(left.kind, SemanticExpressionKind::Constant { .. }))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.add"
                    | "arm64.sub"
                    | "ptr.add"
                    | "ptr.subtract"
                    | "arm64.store_writeback"
                    | "arm64.load_writeback"
                    | "arm64.address_writeback"
            ) =>
            {
                arguments.iter().any(Self::is_frame_derivation)
            }
            _ => false,
        }
    }

    /// 一次开槽（`sub sp, sp, #N` / `[sp, #-N]!`）的结果相对入口 sp 的位移。
    /// C# `StackAllocationOffset` (FramePointerAddressFolding.cs:160)。
    pub fn stack_allocation_offset(
        expression: &SemanticExpression,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> Option<i64> {
        if let Some(direct) = Self::try_lost_stack_pointer(expression) {
            return Some(direct);
        }
        if depth >= 8 {
            return None;
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && operator.as_ref() == "-"
            && let Some(size) = SemanticConstants::try_int64(right)
            && Self::is_aligned_stack_size(size)
        {
            if Self::is_zero_like_base(left) || Self::is_stack_pointer_live_in(left) {
                return Some(-size);
            }
            if let SemanticExpressionKind::Local { id: below, .. } = &left.kind {
                if let Some(previous) = definitions.get(below)
                    && let Some(origin) =
                        Self::stack_allocation_offset(previous, definitions, depth + 1)
                {
                    return Some(origin - size);
                }
            } else if let Some(origin) =
                Self::stack_allocation_offset(left, definitions, depth + 1)
            {
                return Some(origin - size);
            }
        }
        let (stored, displacement) = Self::try_writeback(expression)?;
        if displacement >= 0 || !Self::is_aligned_stack_size(-displacement) {
            return None;
        }
        let root = if Self::is_zero_like_base(stored) || Self::is_stack_pointer_live_in(stored) {
            0
        } else if let SemanticExpressionKind::Local { id: based, .. } = &stored.kind {
            let basis = definitions.get(based)?;
            Self::stack_allocation_offset(basis, definitions, depth + 1)?
        } else {
            Self::stack_allocation_offset(stored, definitions, depth + 1)?
        };
        Some(root + displacement)
    }

    /// 方法体的 sp（相对入口 sp）：最低的那次开槽。C# `BodyStackPointer` (:198)。
    pub fn body_stack_pointer(
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let mut lowest: Option<i64> = None;
        for definition in definitions.values() {
            if let Some(offset) = Self::stack_allocation_offset(definition, definitions, 0)
                && lowest.is_none_or(|current| offset < current)
            {
                lowest = Some(offset);
            }
        }
        lowest
    }

    /// 序言里 <c>stp qzr, qzr, [sp, #N]</c> 清栈，不是 C# 赋值。
    /// 同一位移上还有 load，或者有人算出 <c>sp+N</c> 拿去调用（装箱的字节槽），
    /// 这次 0 就是程序数据，必须留下。C# `IsUnreadZeroStore` (:416)。
    fn is_unread_zero_store(
        statement: &SemanticStatement,
        frame: &SemanticExpression,
        derived_frame_offsets: &HashMap<i32, i64>,
        derived_frame_offset_sets: &HashMap<i32, HashSet<i64>>,
        observed: &HashSet<i64>,
    ) -> bool {
        if !Self::is_zero_store_to_frame(
            statement,
            frame,
            derived_frame_offsets,
            derived_frame_offset_sets,
        ) {
            return false;
        }
        if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            return false;
        }
        let Some(offsets) = Self::try_frame_store_offsets(
            statement,
            frame,
            derived_frame_offsets,
            derived_frame_offset_sets,
        ) else {
            return false;
        };

        // 未知宽度的写绝不退化为 1 字节，保守按 store.compound=32B / store.unknown=16B 核对观测覆盖。
        let width = FrameByteIntervals::conservative_store_width(statement, None, None) as i64;
        for offset in &offsets {
            let mut at = *offset;
            while at < offset + width {
                if observed.contains(&at) {
                    return false;
                }
                at += 1;
            }
        }

        !offsets.is_empty()
    }

    /// 帧上被读过、或被取址的位移。零写入自己不算，否则清栈会把自己保下来。
    /// C# `ObservedFrameOffsets` (:449)。
    fn observed_frame_offsets(
        method: &SemanticMethod,
        frame: &SemanticExpression,
        derived_frame_offsets: &HashMap<i32, i64>,
        derived_frame_offset_sets: &HashMap<i32, HashSet<i64>>,
    ) -> HashSet<i64> {
        // 记录所有派生帧基址局部（`p = frame + baseOff`、`p = ptr.add(baseOff, frame)` 等，最多沿单赋值链追 4 步）：
        // 若后续通过 `load.unknown(p, disp)` 读帧内存，实际读到的是 `baseOff + disp`，绝不能把该处的清零写当死写删掉。
        let mut offsets: HashSet<i64> = HashSet::new();
        // 出参区保护：可能被调方读到的栈传实参（NSAA）偏移记作已观测，避免误删清零栈传实参。
        let defs = SemanticDefinitions::collect(method);
        let outgoing_reads = StackArgumentBinding::outgoing_reads(method, Some(&defs));
        if !outgoing_reads.is_empty() {
            let frame_base_sp0 = Self::body_stack_pointer(&defs);
            for (out_start, out_end) in &outgoing_reads {
                let rel_start = frame_base_sp0.map_or(*out_start, |sp0| out_start - sp0);
                let rel_end = frame_base_sp0.map_or(*out_end, |sp0| out_end - sp0);
                let mut at = rel_start;
                while at < rel_end && at < rel_start.saturating_add(4096) {
                    offsets.insert(at);
                    at += 1;
                }
            }
        }

        // 记录可能向高地址延伸的逃逸帧指针起点（如传给调用的 &struct / 多赋值帧地址 φ），
        // 供后面扩展至最大候选零写边界（不再截断在 1B 或 16B）。
        let mut escaped_floors: Vec<i64> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if Self::is_zero_store_to_frame(
                statement,
                frame,
                derived_frame_offsets,
                derived_frame_offset_sets,
            ) {
                continue;
            }

            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && let Some(stored_offsets) = Self::try_frame_store_offsets(
                    statement,
                    frame,
                    derived_frame_offsets,
                    derived_frame_offset_sets,
                )
            {
                let store_width =
                    FrameByteIntervals::conservative_store_width(statement, None, None) as i64;
                for off in &stored_offsets {
                    let mut at = *off;
                    while at < off + store_width {
                        offsets.insert(at);
                        at += 1;
                    }
                }
            }

            // 对多赋值派生帧指针（如各臂分别为 `sp+48` / `sp+64` 的汇合局部）：定义它自身的语句（`x8 = sp + 48`）不算观测；
            // 只要该局部在任何非零写、读、调用或其它运算中被引用，就保守把其全部可能偏移标为逃逸起点。
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && derived_frame_offset_sets.contains_key(id)
            {
                continue;
            }

            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && let Some(possible_offsets) = derived_frame_offset_sets.get(id)
                {
                    escaped_floors.extend(possible_offsets.iter().copied());
                }
            }

            Self::collect_address_offsets_statement(
                statement,
                frame,
                derived_frame_offsets,
                &mut offsets,
                &mut escaped_floors,
            );
        }

        if !escaped_floors.is_empty() {
            // 按逃逸起点覆盖向上直至最高零写末端（保守上限 1024B 内覆盖大结构体初始化，不截断在 1B/16B）。
            let mut max_zero_end: i64 = 0;
            for statement in method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
            {
                if Self::is_zero_store_to_frame(
                    statement,
                    frame,
                    derived_frame_offsets,
                    derived_frame_offset_sets,
                ) && matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && let Some(zero_offsets) = Self::try_frame_store_offsets(
                        statement,
                        frame,
                        derived_frame_offsets,
                        derived_frame_offset_sets,
                    )
                {
                    let zw =
                        FrameByteIntervals::conservative_store_width(statement, None, None) as i64;
                    for zo in &zero_offsets {
                        if zo + zw > max_zero_end {
                            max_zero_end = zo + zw;
                        }
                    }
                }
            }

            for floor in &escaped_floors {
                let limit = floor
                    .saturating_add(64)
                    .max(max_zero_end.min(floor.saturating_add(4096)));
                let mut at = *floor;
                while at < limit {
                    offsets.insert(at);
                    at += 1;
                }
            }
        }

        offsets
    }

    /// 多赋值（φ 汇合）的纯帧地址局部：每条赋值右值都是 <c>frame + 常量偏移</c>（如 catch/finally 两臂汇合的
    /// <c>x8 = sp + 48</c> 与 <c>x8 = sp + 64</c> 后接死清零 <c>store.unknown(0L, x8)</c>）。
    /// 只要其中任意一条赋值不是常量帧偏移就整体放弃，保证保守安全。
    /// C# `CollectDerivedFrameOffsetSets` (:557)。
    fn collect_derived_frame_offset_sets(
        method: &SemanticMethod,
        frame: &SemanticExpression,
        single_derived: &HashMap<i32, i64>,
    ) -> HashMap<i32, HashSet<i64>> {
        let mut sets: HashMap<i32, HashSet<i64>> = HashMap::new();
        let mut disqualified: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if single_derived.contains_key(id) || disqualified.contains(id) {
                continue;
            }
            if let Some(offset) = Self::try_offset_from_frame(value, frame, single_derived) {
                sets.entry(*id).or_default().insert(offset);
            } else {
                disqualified.insert(*id);
                sets.remove(id);
            }
        }

        sets
    }

    /// C# `CollectDerivedFrameOffsets` (:595)。
    fn collect_derived_frame_offsets(
        method: &SemanticMethod,
        frame: &SemanticExpression,
    ) -> HashMap<i32, i64> {
        let definitions = SemanticDefinitions::collect(method);
        let mut result: HashMap<i32, i64> = HashMap::new();
        for _round in 0..4 {
            let mut added = false;
            for (id, value) in definitions.iter() {
                if result.contains_key(id) {
                    continue;
                }
                if let Some(offset) = Self::try_offset_from_frame(value, frame, &result) {
                    result.insert(*id, offset);
                    added = true;
                }
            }

            if !added {
                break;
            }
        }

        result
    }

    /// C# `TryOffsetFromFrame` (:627)。
    fn try_offset_from_frame(
        expression: &SemanticExpression,
        frame: &SemanticExpression,
        derived: &HashMap<i32, i64>,
    ) -> Option<i64> {
        if Self::same_frame(expression, frame) {
            return Some(0);
        }

        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(offset) = derived.get(id)
        {
            return Some(*offset);
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "+" | "add" | "-" | "sub")
        {
            let is_sub = matches!(operator.as_ref(), "-" | "sub");
            if let Some(left_base) = Self::try_offset_from_frame(left, frame, derived)
                && let Some(right_delta) = SemanticConstants::try_int64(right)
            {
                return Some(if is_sub {
                    left_base - right_delta
                } else {
                    left_base + right_delta
                });
            }

            if !is_sub
                && let Some(right_base) = Self::try_offset_from_frame(right, frame, derived)
                && let Some(left_delta) = SemanticConstants::try_int64(left)
            {
                return Some(right_base + left_delta);
            }
        }

        if let SemanticExpressionKind::Binary {
            operator, left, right,
        } = &expression.kind
            && operator.as_ref() == "|"
        {
            if let Some(left_base) = Self::try_offset_from_frame(left, frame, derived)
                && let Some(right_bits) = SemanticConstants::try_int64(right)
                && (1..16).contains(&right_bits)
                && (left_base & right_bits) == 0
            {
                return Some(left_base + right_bits);
            }
            if let Some(right_base) = Self::try_offset_from_frame(right, frame, derived)
                && let Some(left_bits) = SemanticConstants::try_int64(left)
                && (1..16).contains(&left_bits)
                && (right_base & left_bits) == 0
            {
                return Some(right_base + left_bits);
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "ptr.add"
            && arguments.len() == 2
        {
            if let Some(first_base) = Self::try_offset_from_frame(&arguments[0], frame, derived)
                && let Some(second_delta) = SemanticConstants::try_int64(&arguments[1])
            {
                return Some(first_base + second_delta);
            }

            if let Some(second_base) = Self::try_offset_from_frame(&arguments[1], frame, derived)
                && let Some(first_delta) = SemanticConstants::try_int64(&arguments[0])
            {
                return Some(second_base + first_delta);
            }
        }

        None
    }

    /// C# `CollectAddressOffsets`（语句重载，:682）。
    fn collect_address_offsets_statement(
        statement: &SemanticStatement,
        frame: &SemanticExpression,
        derived_frame_offsets: &HashMap<i32, i64>,
        offsets: &mut HashSet<i64>,
        escaped_floors: &mut Vec<i64>,
    ) {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    Self::collect_address_offsets(
                        target,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        false,
                    );
                }
                Self::collect_address_offsets(
                    value,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    false,
                );
            }
            SemanticStatementKind::Expression { value } => {
                Self::collect_address_offsets(
                    value,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    false,
                );
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                Self::collect_address_offsets(
                    value,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    false,
                );
            }
            SemanticStatementKind::Throw { value, .. } => {
                Self::collect_address_offsets(
                    value,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    false,
                );
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                Self::collect_address_offsets(
                    condition,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    false,
                );
            }
            SemanticStatementKind::IndirectBranch { target } => {
                Self::collect_address_offsets(
                    target,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    false,
                );
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect_address_offsets(
                        argument,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        false,
                    );
                }
            }
            _ => {}
        }
    }

    /// C# `CollectAddressOffsets`（表达式重载，:724）。
    fn collect_address_offsets(
        expression: &SemanticExpression,
        frame: &SemanticExpression,
        derived_frame_offsets: &HashMap<i32, i64>,
        offsets: &mut HashSet<i64>,
        escaped_floors: &mut Vec<i64>,
        inside_escaping_call: bool,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "|" => {
                let mut or_offset = None;
                if let Some(left_base) = Self::try_offset_from_frame(left, frame, derived_frame_offsets)
                    && let Some(right_bits) = SemanticConstants::try_int64(right)
                    && (1..16).contains(&right_bits)
                    && (left_base & right_bits) == 0
                {
                    or_offset = Some(left_base + right_bits);
                } else if let Some(right_base) =
                    Self::try_offset_from_frame(right, frame, derived_frame_offsets)
                    && let Some(left_bits) = SemanticConstants::try_int64(left)
                    && (1..16).contains(&left_bits)
                    && (right_base & left_bits) == 0
                {
                    or_offset = Some(right_base + left_bits);
                }
                if let Some(off) = or_offset {
                    offsets.insert(off);
                    if inside_escaping_call {
                        escaped_floors.push(off);
                    }
                }
                Self::collect_address_offsets(
                    left,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    inside_escaping_call,
                );
                Self::collect_address_offsets(
                    right,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    inside_escaping_call,
                );
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                let is_sub = matches!(operator.as_ref(), "-" | "sub");
                if Self::same_frame(left, frame)
                    && let Some(right_value) = SemanticConstants::try_int64(right)
                {
                    let off = if is_sub { -right_value } else { right_value };
                    offsets.insert(off);
                    if inside_escaping_call {
                        escaped_floors.push(off);
                    }
                } else if !is_sub
                    && Self::same_frame(right, frame)
                    && let Some(left_value) = SemanticConstants::try_int64(left)
                {
                    offsets.insert(left_value);
                    if inside_escaping_call {
                        escaped_floors.push(left_value);
                    }
                }

                Self::collect_address_offsets(
                    left,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    inside_escaping_call,
                );
                Self::collect_address_offsets(
                    right,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    inside_escaping_call,
                );
            }
            SemanticExpressionKind::Local { id, .. }
                if inside_escaping_call && derived_frame_offsets.contains_key(id) =>
            {
                let derived_off = derived_frame_offsets[id];
                offsets.insert(derived_off);
                escaped_floors.push(derived_off);
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                structure_return,
                ..
            } => {
                if name.starts_with("load.")
                    && let Some(loaded) =
                        Self::try_memory_offset(arguments, frame, derived_frame_offsets)
                {
                    // 宽读（ldp / ldr q）盖住的每个字节都算读过；load.compound 保守按 32B（覆盖 ldp q,q）。
                    let width =
                        FrameByteIntervals::conservative_load_width(expression, None, None) as i64;
                    let mut at = loaded;
                    while at < loaded + width {
                        offsets.insert(at);
                        at += 1;
                    }
                }

                let escaping_intrinsic = name.starts_with("call.");
                if let Some(intrinsic_sret) = structure_return {
                    Self::collect_address_offsets(
                        intrinsic_sret,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        true,
                    );
                }

                for argument in arguments.iter() {
                    Self::collect_address_offsets(
                        argument,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        inside_escaping_call || escaping_intrinsic,
                    );
                }
            }
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                arguments,
                ..
            } => {
                if let Some(receiver) = receiver {
                    Self::collect_address_offsets(
                        receiver,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        true,
                    );
                }

                if let Some(sret) = structure_return {
                    Self::collect_address_offsets(
                        sret,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        true,
                    );
                }

                for argument in arguments.iter() {
                    Self::collect_address_offsets(
                        argument,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        true,
                    );
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                for argument in arguments.iter() {
                    Self::collect_address_offsets(
                        argument,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        true,
                    );
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::collect_address_offsets(
                    array,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    inside_escaping_call,
                );
                Self::collect_address_offsets(
                    index,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    inside_escaping_call,
                );
                if let Some(second) = second {
                    Self::collect_address_offsets(
                        second,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        inside_escaping_call,
                    );
                }

                for extra in extra_indices.iter() {
                    Self::collect_address_offsets(
                        extra,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                        inside_escaping_call,
                    );
                }
            }
            SemanticExpressionKind::Dereference { pointer } => {
                Self::collect_address_offsets(
                    pointer,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    true,
                );
            }
            SemanticExpressionKind::AddressOf { target } => {
                Self::collect_address_offsets(
                    target,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    true,
                );
            }
            SemanticExpressionKind::Lambda { .. } => {
                for inner_stmt in expression.body_statements() {
                    Self::collect_address_offsets_statement(
                        inner_stmt,
                        frame,
                        derived_frame_offsets,
                        offsets,
                        escaped_floors,
                    );
                }
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::collect_address_offsets(
                    operand,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    inside_escaping_call,
                );
            }
            SemanticExpressionKind::Field {
                receiver: Some(field_receiver),
                ..
            } => {
                Self::collect_address_offsets(
                    field_receiver,
                    frame,
                    derived_frame_offsets,
                    offsets,
                    escaped_floors,
                    inside_escaping_call,
                );
            }
            _ => {}
        }
    }

    /// C# `TryMemoryOffset` (:850)。
    fn try_memory_offset(
        arguments: &[SemanticExpression],
        frame: &SemanticExpression,
        derived_frame_offsets: &HashMap<i32, i64>,
    ) -> Option<i64> {
        if arguments.is_empty() {
            return None;
        }
        let basis = Self::try_offset_from_frame(&arguments[0], frame, derived_frame_offsets)?;

        if arguments.len() == 1 {
            return Some(basis);
        }

        if arguments.len() >= 2
            && let Some(displacement) = SemanticConstants::try_int64(&arguments[1])
        {
            return Some(basis + displacement);
        }

        None
    }

    /// C# `TryFrameStoreOffsets` (:877)。返回该写在帧上的位移表；不是帧写时为 None。
    fn try_frame_store_offsets(
        store: &SemanticStatement,
        frame: &SemanticExpression,
        derived_frame_offsets: &HashMap<i32, i64>,
        derived_frame_offset_sets: &HashMap<i32, HashSet<i64>>,
    ) -> Option<Vec<i64>> {
        let (destination, displacement_index) = Self::try_store_destination(store)?;
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };

        let mut displacement: i64 = 0;
        if displacement_index >= 0 {
            displacement = SemanticConstants::try_int64(&arguments[displacement_index as usize])?;
        }

        if let Some(basis) = Self::try_offset_from_frame(destination, frame, derived_frame_offsets)
        {
            return Some(vec![basis + displacement]);
        }

        if let SemanticExpressionKind::Local { id, .. } = &destination.kind
            && let Some(multi_bases) = derived_frame_offset_sets.get(id)
            && !multi_bases.is_empty()
        {
            return Some(multi_bases.iter().map(|b| b + displacement).collect());
        }

        None
    }

    /// C# `TryStoreDestination` (:917)。
    /// NOTE(port): C# 先取 `Arguments[0]` 再按 name/arity 回退（空实参时会越界）；
    /// Rust 无 `KnownAddressStart` 字段（见文件头），空实参直接返回 None。
    fn try_store_destination(store: &SemanticStatement) -> Option<(&SemanticExpression, i32)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return None;
        };
        if arguments.is_empty() {
            return None;
        }

        if name.as_ref() == "store.compound" && arguments.len() >= 4 {
            return Some((&arguments[2], 3));
        }

        if name.as_ref() == "store.compound" && arguments.len() == 3 {
            if SemanticConstants::try_int64(&arguments[2]).is_some() {
                return Some((&arguments[1], 2));
            }
            return Some((&arguments[2], -1));
        }

        if arguments.len() >= 2 {
            let displacement_index = if arguments.len() >= 3 { 2 } else { -1 };
            return Some((&arguments[1], displacement_index));
        }

        None
    }

    /// 序言里 <c>stp qzr, qzr, [sp, #N]</c> / <c>str xzr, [sp + N]</c> 清栈，不是 C# 赋值。
    /// C# `IsZeroStoreToFrame` (:960)。
    fn is_zero_store_to_frame(
        statement: &SemanticStatement,
        frame: &SemanticExpression,
        derived_frame_offsets: &HashMap<i32, i64>,
        derived_frame_offset_sets: &HashMap<i32, HashSet<i64>>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "store.compound" | "store.unknown") || arguments.len() < 2 {
            return false;
        }

        let (destination, value_count) =
            if name.as_ref() == "store.compound" && arguments.len() >= 4 {
                (&arguments[2], 2)
            } else if name.as_ref() == "store.compound" && arguments.len() == 3 {
                if SemanticConstants::try_int64(&arguments[2]).is_some() {
                    (&arguments[1], 1)
                } else {
                    (&arguments[2], 2)
                }
            } else {
                (&arguments[1], 1)
            };

        for index in 0..value_count {
            if !Self::is_zero_value(&arguments[index]) {
                return false;
            }
        }

        Self::try_offset_from_frame(destination, frame, derived_frame_offsets).is_some()
            || (matches!(&destination.kind, SemanticExpressionKind::Local { id, .. } if derived_frame_offset_sets.contains_key(id)))
    }

    /// C# `IsZeroValue` (:1011)。
    fn is_zero_value(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Unknown { .. })
            || matches!(
                &expression.kind,
                SemanticExpressionKind::Constant { value, .. }
                    if value.is_zero() || matches!(value, ConstValue::Null)
            )
    }

    /// C# `SameFrame` (:1018)。
    fn same_frame(expression: &SemanticExpression, frame: &SemanticExpression) -> bool {
        match (&expression.kind, &frame.kind) {
            (
                SemanticExpressionKind::Local { id: left, .. },
                SemanticExpressionKind::Local { id: right, .. },
            ) => left == right,
            (
                SemanticExpressionKind::Parameter { index: left, .. },
                SemanticExpressionKind::Parameter { index: right, .. },
            ) => left == right,
            _ => false,
        }
    }

    /// C# `DestinationIndex` (:1358)。
    fn destination_index(store: &SemanticStatement) -> i32 {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return 1;
        };
        if name.as_ref() == "store.compound" && arguments.len() >= 4 {
            return 2;
        }

        if name.as_ref() == "store.compound"
            && arguments.len() == 3
            && SemanticConstants::try_int64(&arguments[2]).is_none()
        {
            return 2;
        }

        1
    }

    /// C# `LooksLikeAddress` (:1375)。
    fn looks_like_address(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            // 真正的浮点算式（如 float 类型的 s0 + 1 或 s0 + s1）绝不能误改写成 sp + 1；
            // 仅当结果本身不是浮点且存在整数常量位移时，才认作地址算术。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-" | "add" | "sub")
                && !matches!(expression.ty, TypeConstraint::Float { .. }) =>
            {
                (Self::is_float_scalar(left) && SemanticConstants::try_int64(right).is_some())
                    || (Self::is_float_scalar(right)
                        && SemanticConstants::try_int64(left).is_some())
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(
                    name.as_ref(),
                    "ptr.add" | "ptr.subtract" | "arm64.add" | "arm64.sub"
                ) =>
            {
                true
            }
            _ => false,
        }
    }

    /// C# `IsPointerSide` (:1390)。
    fn is_pointer_side(side: &SemanticExpression, other: &SemanticExpression) -> bool {
        Self::is_float_scalar(side) || SemanticConstants::try_int64(other).is_some()
    }

    /// 地址若是入口 <c>sp</c> 加减常数，给出相对入口 <c>sp</c> 的位移。
    /// C# `TryFrameOffset` (:1408)。Rust 签名与 address_form / hfa_return_use_folding
    /// 里记录的约定一致：`Option<i64>`（None = 不是帧地址）。
    pub fn try_frame_offset(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let mut current: SemanticExpression = expression.clone();
        let mut offset: i64 = 0;
        let mut seen: HashSet<i32> = HashSet::new();
        for _depth in 0..12 {
            if let Some(allocated) = Self::try_lost_stack_pointer(&current) {
                offset += allocated;
                return Some(offset);
            }

            let arm32 = khymics_frontend::disasm::call_abi::is_arm32();
            let sp_named = matches!(
                &current.kind,
                SemanticExpressionKind::Local { preferred_name: Some(name), .. }
                    if matches!(name.as_ref(), "sp" | "wsp")
            );
            if matches!(current.kind, SemanticExpressionKind::Local { .. })
                && !(arm32 && sp_named)
                && let Some((decided, exact)) = OriginScope::is_frame_address(&current)
            {
                offset += exact;
                if decided {
                    return Some(offset);
                }
                if !arm32 {
                    return None;
                }
            }

            if let SemanticExpressionKind::Local {
                id,
                preferred_name: Some(name),
                ..
            } = &current.kind
                && name.as_ref() == "sp"
                && !definitions.contains_key(id)
            {
                return Some(offset);
            }

            if let SemanticExpressionKind::Unknown { reason, .. } = &current.kind
                && reason.contains("sp#0")
            {
                return Some(offset);
            }

            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && seen.insert(*id)
                && let Some(defined) = definitions.get(id)
            {
                current = (**defined).clone();
                continue;
            }

            if let Some((stored, displacement)) = Self::try_writeback(&current) {
                offset += displacement;
                current = stored.clone();
                continue;
            }

            // 先把下一步算成 (signed delta, next) 再赋值，避免借用 current 时改 current。
            let step: Option<(i64, SemanticExpression)> = match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add") => {
                    if let Some(right_delta) = SemanticConstants::try_int64(right) {
                        Some((right_delta, (**left).clone()))
                    } else if let Some(left_delta) = SemanticConstants::try_int64(left) {
                        Some((left_delta, (**right).clone()))
                    } else {
                        None
                    }
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "-" | "sub") => {
                    SemanticConstants::try_int64(right)
                        .map(|subtracted| (-subtracted, (**left).clone()))
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                    SemanticConstants::try_int64(&arguments[1])
                        .map(|addend| (addend, arguments[0].clone()))
                }
                _ => None,
            };
            match step {
                Some((delta, next)) => {
                    offset += delta;
                    current = next;
                }
                None => return None,
            }
        }

        None
    }

    /// 真正被误当成指针的是 32 位 <c>s</c> 寄存器（形参 <c>s0</c> 与 <c>sp</c> 合流）。
    /// 64/128 位是打包 SIMD 值（<c>ldr d</c> / <c>ldr q</c> 的 xy 对），
    /// <c>load.compound_part</c> 取的是 lane，不能收成帧指针。
    /// C# `IsFloatScalar` (:1481)。
    fn is_float_scalar(expression: &SemanticExpression) -> bool {
        let name_ok = match &expression.kind {
            SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } => {
                name.len() >= 2
                    && matches!(name.as_bytes()[0], b's' | b'v' | b'd' | b'q')
                    && name.as_bytes()[1].is_ascii_digit()
            }
            _ => false,
        };
        name_ok && matches!(&expression.ty, TypeConstraint::Float { width, .. } if *width <= 32)
    }

    fn is_stack_pointer_live_in_reason(reason: &str) -> bool {
        const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";
        let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) else {
            return false;
        };
        let register = match rest.find('#') {
            Some(hash) => &rest[..hash],
            None => rest,
        };
        register == "sp" || register == "wsp"
    }
}

/// C# `FrameRewriter` (FramePointerAddressFolding.cs:1035)、`Rewrite` (:1028)。
/// 按位置（address 与否）递归改写；未变更的子树返回原 Arc（对应 C# `ReferenceEquals`）。
struct FrameRewriter {
    frame: Arc<SemanticExpression>,
    trace_method: Option<String>,
}

fn option_arc_ptr_eq(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

impl FrameRewriter {
    fn rewrite_statement(
        &self,
        statement: &SemanticStatement,
        folded: &mut i32,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_target = self.rewrite_expr(target.clone(), false, folded);
                let new_value = self.rewrite_expr(value.clone(), false, folded);
                if Arc::ptr_eq(&new_target, target) && Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: new_target,
                            value: new_value,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let new_value = self.rewrite_expr(value.clone(), false, folded);
                if Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: new_value },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let new_value = self.rewrite_expr(value.clone(), false, folded);
                if Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Return {
                            value: Some(new_value),
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let new_value = self.rewrite_expr(value.clone(), false, folded);
                if Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: new_value,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let new_condition = self.rewrite_expr(condition.clone(), false, folded);
                if Arc::ptr_eq(&new_condition, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: new_condition,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let new_arguments = self.rewrite_store(statement, folded);
                if Arc::ptr_eq(&new_arguments, arguments) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: new_arguments,
                            access_width: *access_width,
                            value_count: *value_count,
                            zero_from: *zero_from,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => statement.clone(),
        }
    }

    fn rewrite_store(
        &self,
        store: &SemanticStatement,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return Arc::from(Vec::<SemanticExpression>::new());
        };
        if arguments.is_empty() {
            return arguments.clone();
        }

        let dest_index = FramePointerAddressFolding::destination_index(store);
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            let argument_arc = Arc::new(argument.clone());
            let next = self.rewrite_expr(argument_arc.clone(), index as i32 == dest_index, folded);
            if !Arc::ptr_eq(&next, &argument_arc) {
                builder.get_or_insert_with(|| arguments.to_vec())[index] = (*next).clone();
            }
        }

        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn rewrite_expr(
        &self,
        expression: Arc<SemanticExpression>,
        address: bool,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        if address {
            let pointer = self.rewrite_pointer(expression.clone(), folded);
            if !Arc::ptr_eq(&pointer, &expression) {
                return pointer;
            }
        }

        match &expression.kind {
            SemanticExpressionKind::Call { .. } => self.rewrite_call(&expression, folded),
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                self.rewrite_intrinsic(&expression, folded)
            }
            SemanticExpressionKind::NewObject { .. } => {
                self.rewrite_new_object(&expression, folded)
            }
            SemanticExpressionKind::Binary { .. } => self.rewrite_binary(&expression, folded),
            SemanticExpressionKind::Unary { .. } => self.rewrite_unary(&expression, folded),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => self.rewrite_field(&expression, receiver, folded),
            SemanticExpressionKind::ArrayElement { .. } => {
                self.rewrite_element(&expression, folded)
            }
            _ => expression,
        }
    }

    fn rewrite_call(
        &self,
        call: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return,
            inlined_accessor,
            inlined_field,
            hidden_method_info,
            runtime_method_stack_offset,
            generic_arguments_proven,
            instance_value_return,
            usage_instance,
            receiver_read,
            limited_argument,
            is_fully_shared_callee,
            shared_generic_pointer_param_mask,
        } = &call.kind
        else {
            return call.clone();
        };
        let new_receiver = receiver
            .as_ref()
            .map(|value| self.rewrite_expr(value.clone(), false, folded));
        let new_arguments = self.rewrite_call_arguments(call, folded);
        if option_arc_ptr_eq(&new_receiver, receiver) && Arc::ptr_eq(&new_arguments, arguments) {
            return call.clone();
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: new_receiver,
                arguments: new_arguments,
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.clone(),
                inlined_accessor: *inlined_accessor,
                inlined_field: inlined_field.clone(),
                hidden_method_info: hidden_method_info.clone(),
                runtime_method_stack_offset: *runtime_method_stack_offset,
                generic_arguments_proven: *generic_arguments_proven,
                instance_value_return: instance_value_return.clone(),
                usage_instance: usage_instance.clone(),
                receiver_read: *receiver_read,
                limited_argument: *limited_argument,
                is_fully_shared_callee: *is_fully_shared_callee,
                shared_generic_pointer_param_mask: *shared_generic_pointer_param_mask,
            },
            ty: call.ty.clone(),
            evidence: call.evidence.clone(),
        })
    }

    fn rewrite_new_object(
        &self,
        created: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &created.kind
        else {
            return created.clone();
        };
        let new_arguments = self.rewrite_all(arguments, false, false, folded);
        if Arc::ptr_eq(&new_arguments, arguments) {
            return created.clone();
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: object_type.clone(),
                arguments: new_arguments,
                parameter_types: parameter_types.clone(),
                members: members.clone(),
                collection_items: collection_items.clone(),
            },
            ty: created.ty.clone(),
            evidence: created.evidence.clone(),
        })
    }

    fn rewrite_binary(
        &self,
        binary: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &binary.kind
        else {
            return binary.clone();
        };
        let new_left = self.rewrite_expr(left.clone(), false, folded);
        let new_right = self.rewrite_expr(right.clone(), false, folded);
        if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
            return binary.clone();
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: new_left,
                right: new_right,
            },
            ty: binary.ty.clone(),
            evidence: binary.evidence.clone(),
        })
    }

    fn rewrite_unary(
        &self,
        unary: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Unary { operator, operand } = &unary.kind else {
            return unary.clone();
        };
        let new_operand = self.rewrite_expr(operand.clone(), false, folded);
        if Arc::ptr_eq(&new_operand, operand) {
            return unary.clone();
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: operator.clone(),
                operand: new_operand,
            },
            ty: unary.ty.clone(),
            evidence: unary.evidence.clone(),
        })
    }

    fn rewrite_field(
        &self,
        field: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Field { key, is_static, .. } = &field.kind else {
            return field.clone();
        };
        let next = self.rewrite_expr(receiver.clone(), false, folded);
        if Arc::ptr_eq(&next, receiver) {
            return field.clone();
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: key.clone(),
                receiver: Some(next),
                is_static: *is_static,
            },
            ty: field.ty.clone(),
            evidence: field.evidence.clone(),
        })
    }

    fn rewrite_element(
        &self,
        element: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } = &element.kind
        else {
            return element.clone();
        };
        let new_array = self.rewrite_expr(array.clone(), false, folded);
        let new_index = self.rewrite_expr(index.clone(), false, folded);
        let new_second = second
            .as_ref()
            .map(|trailing| self.rewrite_expr(trailing.clone(), false, folded));
        if Arc::ptr_eq(&new_array, array)
            && Arc::ptr_eq(&new_index, index)
            && option_arc_ptr_eq(&new_second, second)
        {
            return element.clone();
        }

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: new_array,
                index: new_index,
                second: new_second,
                extra_indices: extra_indices.clone(),
            },
            ty: element.ty.clone(),
            evidence: element.evidence.clone(),
        })
    }

    fn rewrite_intrinsic(
        &self,
        intrinsic: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return intrinsic.clone();
        };
        let new_arguments =
            if matches!(name.as_ref(), "load.unknown" | "load.compound") && !arguments.is_empty() {
                self.rewrite_load(arguments, folded)
            } else if name.as_ref() == "load.compound_part" {
                self.rewrite_all(arguments, false, false, folded)
            } else if matches!(
                name.as_ref(),
                "ptr.add" | "ptr.subtract" | "arm64.add" | "arm64.sub"
            ) {
                self.rewrite_all(arguments, true, false, folded)
            } else if matches!(name.as_ref(), "call.unknown" | "call.indirect") {
                self.rewrite_unknown_call_args(arguments, folded)
            } else {
                self.rewrite_all(arguments, false, false, folded)
            };

        let rewritten = if Arc::ptr_eq(&new_arguments, arguments) {
            intrinsic.clone()
        } else {
            Self::with_intrinsic_arguments(intrinsic, new_arguments)
        };
        if let Some(offset) = FramePointerAddressFolding::try_lost_stack_pointer(&rewritten)
            && offset < 0
        {
            *folded += 1;
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("-"),
                    left: Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("Default"),
                            arguments: Arc::from(Vec::<SemanticExpression>::new()),
                            access: None,
                            is_slot_address: false,
                            access_width: 0,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        rewritten.ty.clone(),
                        rewritten.evidence.clone(),
                    )),
                    right: Arc::new(SemanticExpression::constant(
                        ConstValue::U64((-offset) as u64),
                        TypeConstraint::Integer {
                            width: if khymics_frontend::disasm::call_abi::is_arm32() {
                                32
                            } else {
                                64
                            },
                            signedness: Signedness::Unsigned,
                            evidence: rewritten.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        rewritten.evidence.clone(),
                    )),
                },
                rewritten.ty.clone(),
                rewritten.evidence.clone(),
            ));
        }

        rewritten
    }

    fn with_intrinsic_arguments(
        expression: &Arc<SemanticExpression>,
        arguments: Arc<[SemanticExpression]>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };

        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments,
                access: access.clone(),
                is_slot_address: *is_slot_address,
                access_width: *access_width,
                structure_return: structure_return.clone(),
                calls_resolved_method: *calls_resolved_method,
                float_registers: float_registers.clone(),
                argument_registers: argument_registers.clone(),
                usage_method: usage_method.clone(),
                usage_field: usage_field.clone(),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn rewrite_load(
        &self,
        arguments: &Arc<[SemanticExpression]>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        let mut builder: Option<Vec<SemanticExpression>> = None;
        let first_arc = Arc::new(arguments[0].clone());
        let first = self.rewrite_pointer(first_arc.clone(), folded);
        if !Arc::ptr_eq(&first, &first_arc) {
            builder.get_or_insert_with(|| arguments.to_vec())[0] = (*first).clone();
        }

        for index in 1..arguments.len() {
            let argument_arc = Arc::new(arguments[index].clone());
            let next = self.rewrite_expr(argument_arc.clone(), false, folded);
            if !Arc::ptr_eq(&next, &argument_arc) {
                builder.get_or_insert_with(|| arguments.to_vec())[index] = (*next).clone();
            }
        }

        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn rewrite_call_arguments(
        &self,
        call: &Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        let SemanticExpressionKind::Call {
            display_name,
            arguments,
            ..
        } = &call.kind
        else {
            return Arc::from(Vec::<SemanticExpression>::new());
        };
        if arguments.is_empty() {
            return arguments.clone();
        }

        let unknown = matches!(display_name.as_ref(), "call.unknown" | "call.indirect");
        self.rewrite_all(arguments, false, unknown, folded)
    }

    fn rewrite_all(
        &self,
        arguments: &Arc<[SemanticExpression]>,
        address: bool,
        pointer_shaped: bool,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }

        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, current) in arguments.iter().enumerate() {
            let current_arc = Arc::new(current.clone());
            let next = if address
                || (pointer_shaped && FramePointerAddressFolding::looks_like_address(current))
            {
                self.rewrite_pointer(current_arc.clone(), folded)
            } else {
                self.rewrite_expr(current_arc.clone(), false, folded)
            };
            if !Arc::ptr_eq(&next, &current_arc) {
                builder.get_or_insert_with(|| arguments.to_vec())[index] = (*next).clone();
            }
        }

        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn rewrite_unknown_call_args(
        &self,
        arguments: &Arc<[SemanticExpression]>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }

        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, current) in arguments.iter().enumerate() {
            let current_arc = Arc::new(current.clone());
            let next = if FramePointerAddressFolding::looks_like_address(current) {
                self.rewrite_pointer(current_arc.clone(), folded)
            } else {
                self.rewrite_expr(current_arc.clone(), false, folded)
            };
            if !Arc::ptr_eq(&next, &current_arc) {
                builder.get_or_insert_with(|| arguments.to_vec())[index] = (*next).clone();
            }
        }

        builder.map(Arc::from).unwrap_or_else(|| arguments.clone())
    }

    fn rewrite_pointer(
        &self,
        expression: Arc<SemanticExpression>,
        folded: &mut i32,
    ) -> Arc<SemanticExpression> {
        if FramePointerAddressFolding::is_float_scalar(&expression) {
            *folded += 1;
            if let Some(trace_method) = &self.trace_method {
                eprintln!(
                    "[floatframe] {} {} → {}",
                    trace_method,
                    SemanticDump::expression(&expression),
                    SemanticDump::expression(&self.frame)
                );
            }

            return self.frame.clone();
        }

        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-" | "add" | "sub") => {
                let new_left = if FramePointerAddressFolding::is_pointer_side(left, right) {
                    self.rewrite_pointer(left.clone(), folded)
                } else {
                    self.rewrite_expr(left.clone(), false, folded)
                };
                let new_right = if FramePointerAddressFolding::is_pointer_side(right, left) {
                    self.rewrite_pointer(right.clone(), folded)
                } else {
                    self.rewrite_expr(right.clone(), false, folded)
                };
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    return expression;
                }

                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: new_left,
                        right: new_right,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "ptr.subtract" | "arm64.add" | "arm64.sub"
            ) =>
            {
                let new_arguments = self.rewrite_all(arguments, true, false, folded);
                if Arc::ptr_eq(&new_arguments, arguments) {
                    expression
                } else {
                    Self::with_intrinsic_arguments(&expression, new_arguments)
                }
            }
            _ => expression,
        }
    }
}
