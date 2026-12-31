//! Port of `Khymics.Decompiler/Semantics/StackArgumentBinding.cs` (2287 lines).
//!
//! 公开成员与 C# `StackArgumentBinding` 同名同逻辑：`StackArgumentBindingResult`、
//! `OutgoingCell`、`Placeholder`、`UnreadDefault`、`IsPlaceholder`、
//! `CallStackPointer`、`HasPendingStackArguments`、`MovedStackPointerCells`、
//! `ValueAt`、`WideReadLane`、`UniquePredecessors`、`CallsIn`、`CellsBefore`、
//! `CellsBeforeFromPredecessor`、`InvalidateMutatedCells`（`OutgoingArea` 全族）。
//! `Apply`/`CollectMergedPredecessors`/`FillMergedPredecessors`/
//! `SafeToMaterializeAtBlockEnd`/`DropHiddenMethodInfoStores`/
//! `DropDeadNegativeOffsetFrameStores`/`BindStackPassedInstances` 已按 C# 原式落地。
//! NOTE(port): 仅 `apply` 尾调用臂的 `StackParameters` 子集见其 NOTE（abi 回退分类）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use indexmap::IndexMap;

use khymics_core::ir::SemanticExpressionMap;
use khymics_core::model::MethodKey;

use super::access_path_folding::AccessPathFolding;
use super::address_form::AddressForm;
use super::frame_byte_intervals::FrameByteIntervals;
use super::frame_copy_propagation::FrameCopyPropagation;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::incoming_stack_argument::IncomingStackArgumentFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_lowering_session::SemanticLoweringSession;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::wide_access_evidence::WideAccessEvidence;

/// 出参区里的一格：调用前最后写进这一格的值和写宽。C# `OutgoingCell`。
#[derive(Clone, Debug)]
pub struct OutgoingCell {
    pub value: SemanticExpression,
    pub width: i32,
}
/// C# `record StackArgumentBindingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct StackArgumentBindingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct StackArgumentBinding;

impl StackArgumentBinding {
    /// C# `PlaceholderName`.
    pub const PLACEHOLDER_NAME: &str = "stack.argument";

    /// 降层按签名把落在栈上的形参放成占位 `stack.argument(偏移, 宽度)`。
    pub fn placeholder(
        offset: i32,
        size: i32,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
        tail_call: bool,
        unread: bool,
    ) -> SemanticExpression {
        let index_ty = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let constant = |value: i64| {
            SemanticExpression::constant(ConstValue::I64(value), index_ty.clone(), evidence.clone())
        };
        let flag = |value: bool| constant(if value { 1 } else { 0 });
        let mut arguments = vec![constant(offset as i64), constant(size as i64)];
        if unread {
            arguments.push(flag(tail_call));
            arguments.push(flag(true));
        } else if tail_call {
            arguments.push(flag(true));
        }
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(Self::PLACEHOLDER_NAME),
                arguments: Arc::from(arguments),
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
            ty,
            evidence.clone(),
        )
    }

    /// 被调方不读的栈实参占位：出参区里找不到写时换成这个类型的零值。
    pub fn unread_default(expression: &SemanticExpression) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != Self::PLACEHOLDER_NAME || arguments.len() != 4 {
            return None;
        }
        let flag = SemanticConstants::try_int64(&arguments[3])?;
        if flag == 0
            || matches!(
                expression.ty,
                TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
            )
        {
            return None;
        }
        Some(SemanticExpression::new(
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
            expression.ty.clone(),
            expression.evidence.clone(),
        ))
    }

    /// C# `IsPlaceholder(expression, out offset, out size, out tailCall)`。
    /// 返回 `(offset, size, tail_call)`；不是占位时为 None。
    pub fn is_placeholder(expression: &SemanticExpression) -> Option<(i32, i32, bool)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != Self::PLACEHOLDER_NAME
            || !(arguments.len() == 2 || arguments.len() == 3 || arguments.len() == 4)
        {
            return None;
        }
        let found = SemanticConstants::try_int64(&arguments[0])?;
        let bytes = SemanticConstants::try_int64(&arguments[1])?;
        let tail_call = arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[2]).is_some_and(|tail| tail != 0);
        Some((found as i32, bytes as i32, tail_call))
    }

    /// 调用时的 sp（相对入口 sp）：尾调用是入口 sp，帧里的调用是方法体的 sp。
    pub fn call_stack_pointer(tail_call: bool, body: Option<i64>) -> Option<i64> {
        if tail_call { Some(0) } else { body }
    }

    /// 调用里还有没填上的栈实参占位。
    pub fn has_pending_stack_arguments(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return false;
        };
        arguments
            .iter()
            .any(|argument| Self::is_placeholder(argument).is_some())
    }

    /// 方法里仍会经被调方的入口 sp 读出参区的字节区间（相对本方法的入口 sp）。
    /// C# `OutgoingReads` (StackArgumentBinding.cs:95)。
    pub fn outgoing_reads(
        method: &SemanticMethod,
        known: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Vec<(i64, i64)> {
        let mut ranges: Vec<(i64, i64)> = Vec::new();
        let owned_definitions;
        let definitions: &IndexMap<i32, Arc<SemanticExpression>> = match known {
            Some(definitions) => definitions,
            None => {
                owned_definitions = SemanticDefinitions::collect(method);
                &owned_definitions
            }
        };
        let body = FramePointerAddressFolding::body_stack_pointer(definitions);
        let lowest_read = FrameCopyPropagation::lowest_frame_read(method, Some(definitions));

        for node in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if matches!(node.kind, SemanticExpressionKind::Call { .. })
                && Self::has_pending_stack_arguments(&node)
            {
                let SemanticExpressionKind::Call { arguments, .. } = &node.kind else {
                    unreachable!()
                };
                for argument in arguments.iter() {
                    if let Some((offset, size, tail_call)) = Self::is_placeholder(argument)
                        && let Some(sp) =
                            Self::call_stack_pointer(tail_call, if tail_call { None } else { body })
                    {
                        ranges.push((
                            sp + offset as i64,
                            sp + offset as i64 + (size.max(1) as i64),
                        ));
                    }
                }
            } else if FrameCopyPropagation::may_read_stack_arguments(&node)
                && let Some(sp) = body
            {
                let end = lowest_read.unwrap_or(i64::MAX);
                if end > sp {
                    ranges.push((sp, end));
                }
            }
        }
        ranges
    }

    /// C# `Apply` (StackArgumentBinding.cs:289-437)。
    ///
    /// NOTE(port): C# 的 `IncomingStackArgumentFolding.StackParameters(method,
    /// lookup as IAbiLayoutClassifier)` 在 Rust 侧无对应实现（`incoming_stack_argument.rs`
    /// 只落了 `stack_locations`/`parameter_locations`）；这里按签名排布的子集实现：
    /// `stack_locations`（abi=None 回退分类）给出位移→形参下标，再按下标取
    /// `method.parameters` 里的形参节点。`TryStackParameters` 的 highWords/HFA lanes
    /// 两路出参在 C# `StackParameters` 里本就被丢弃（`out _, out _, out _`），
    /// `BodyParameter` 在 fields=null 时为恒等，故 slots 子集与 C# 一致（唯一差别：
    /// abi 回退分类对非基础类型形参排不出时整体返回 None，保守不填）。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> StackArgumentBindingResult {
        if !method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| Self::has_placeholder(statement))
        {
            return StackArgumentBindingResult { method, folded: 0 };
        }

        let mut area: Option<OutgoingArea> = None;
        let mut definitions: Option<IndexMap<i32, Arc<SemanticExpression>>> = None;
        let mut previous: Option<HashMap<i32, SemanticBlock>> = None;
        let mut all_predecessors: Option<HashMap<i32, Vec<SemanticBlock>>> = None;
        let mut non_branch_targets: Option<HashSet<i32>> = None;
        let mut incoming: Option<HashMap<i64, SemanticExpression>> = None;
        let mut incoming_known = false;
        let mut next_local_id: i32 = -1;
        let mut folded: i32 = 0;
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();

        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                if !Self::has_placeholder(statement) {
                    continue;
                }

                let frame_cells = OutgoingArea::cells_before(
                    &method,
                    block,
                    index,
                    &mut area,
                    Self::is_tail_call(statement),
                )
                .map(|(cells, _why)| cells);
                let moved = if Self::is_tail_call(statement) || Self::calls_in(statement) != 1 {
                    None
                } else {
                    if definitions.is_none() {
                        definitions = Some(
                            area.as_ref()
                                .map(|area| area.definitions.clone())
                                .unwrap_or_else(|| SemanticDefinitions::collect(&method)),
                        );
                    }
                    Self::moved_stack_pointer_cells(
                        block,
                        index,
                        definitions.as_ref().unwrap(),
                        area.as_ref().and_then(|area| area.body_sp),
                    )
                };

                let count = std::cell::Cell::new(0i32);
                let mut next = statement.clone();
                if let Some(cells) = moved.as_ref().or(frame_cells.as_ref()) {
                    if !incoming_known && Self::is_tail_call(statement) {
                        incoming = Self::stack_parameters(&method);
                        incoming_known = true;
                    }
                    let unchanged_reads = if incoming.is_some() {
                        Self::incoming_reads(&method)
                    } else {
                        HashMap::new()
                    };
                    let unchanged_fn = |cell: &OutgoingCell, offset: i64| match &cell.value.kind {
                        SemanticExpressionKind::Local { id, .. } => unchanged_reads
                            .get(id)
                            .is_some_and(|(at, width)| *at == offset && *width == cell.width),
                        _ => false,
                    };
                    let unchanged: Option<&dyn Fn(&OutgoingCell, i64) -> bool> =
                        if incoming.is_some() {
                            Some(&unchanged_fn)
                        } else {
                            None
                        };
                    if previous.is_none() {
                        previous = Some(Self::unique_predecessors(&method));
                    }
                    let site_definitions = match area.as_ref().map(|area| &area.definitions) {
                        Some(defs) => defs.clone(),
                        None => {
                            if definitions.is_none() {
                                definitions = Some(SemanticDefinitions::collect(&method));
                            }
                            definitions.as_ref().unwrap().clone()
                        }
                    };
                    let site_previous = previous.as_ref().unwrap();
                    next = SemanticExpressionMap::map_statement(statement, &|expression| {
                        match Self::fill(
                            &expression,
                            cells,
                            lookup,
                            incoming.as_ref(),
                            unchanged,
                            block,
                            index,
                            &site_definitions,
                            site_previous,
                        ) {
                            Some(value) => {
                                count.set(count.get() + 1);
                                Arc::new(value)
                            }
                            None => expression,
                        }
                    });
                }

                if Self::has_placeholder(&next)
                    && moved.is_none()
                    && !Self::is_tail_call(statement)
                    && Self::calls_in(statement) == 1
                    && area.is_some()
                    && block.id != method.entry_block_id
                {
                    if all_predecessors.is_none() {
                        let (preds, disqualified) = Self::collect_merged_predecessors(&method);
                        all_predecessors = Some(preds);
                        non_branch_targets = Some(disqualified);
                    }
                    if let (Some(disqualified), Some(preds_map)) =
                        (non_branch_targets.as_ref(), all_predecessors.as_ref())
                        && !disqualified.contains(&block.id)
                        && let Some(preds) = preds_map.get(&block.id)
                        && preds.len() >= 2
                        && preds.iter().all(|pred| pred.id != block.id)
                    {
                        if previous.is_none() {
                            previous = Some(Self::unique_predecessors(&method));
                        }
                        let defs = area.as_ref().unwrap().definitions.clone();
                        let mut merged_count = count.get();
                        next = Self::fill_merged_predecessors(
                            &method,
                            block,
                            index,
                            &next,
                            preds,
                            area.as_mut().unwrap(),
                            &defs,
                            previous.as_ref().unwrap(),
                            lookup,
                            &mut rewritten,
                            &mut next_local_id,
                            &mut merged_count,
                        );
                        count.set(merged_count);
                    }
                }

                if moved.is_none() && frame_cells.is_none() && count.get() == 0 {
                    // 被调方不读的那几个实参不靠出参区：填零值。
                    let unread = std::cell::Cell::new(0i32);
                    let defaulted =
                        SemanticExpressionMap::map_statement(statement, &|expression| {
                            match Self::unread_default(&expression) {
                                Some(zero) => {
                                    unread.set(unread.get() + 1);
                                    Arc::new(zero)
                                }
                                None => expression,
                            }
                        });
                    if unread.get() > 0 {
                        let builder = statements.get_or_insert_with(|| {
                            rewritten
                                .get(&block.id)
                                .unwrap_or(block)
                                .statements
                                .to_vec()
                        });
                        builder[index] = defaulted;
                        folded += unread.get();
                    }
                    continue;
                }

                if count.get() == 0 {
                    continue;
                }
                let builder = statements.get_or_insert_with(|| {
                    rewritten
                        .get(&block.id)
                        .unwrap_or(block)
                        .statements
                        .to_vec()
                });
                builder[index] = next;
                folded += count.get();
            }
            if let Some(statements) = statements {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }

        if folded == 0 {
            StackArgumentBindingResult { method, folded: 0 }
        } else {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            StackArgumentBindingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded,
            }
        }
    }

    /// `IncomingStackArgumentFolding.StackParameters` 的 slots 子集（见 `apply` 的 NOTE）。
    /// 返回位移→形参节点；排不出（重复位移 / 无栈传形参）时为 None。
    fn stack_parameters(method: &SemanticMethod) -> Option<HashMap<i64, SemanticExpression>> {
        let mut declared: Vec<(i32, String, TypeConstraint)> = Vec::new();
        for parameter in method.parameters.iter() {
            match &parameter.kind {
                SemanticExpressionKind::Parameter { index, name } => {
                    declared.push((*index, name.to_string(), parameter.ty.clone()));
                }
                _ => return None,
            }
        }
        let locations = IncomingStackArgumentFolding::stack_locations(
            method.is_static,
            &method.return_type,
            &declared,
            None,
        );
        if locations.is_empty() {
            return None;
        }
        let mut slots: HashMap<i64, SemanticExpression> = HashMap::new();
        for (param_index, offset, _, _) in locations {
            let parameter = method
                .parameters
                .iter()
                .find(|candidate| {
                    matches!(&candidate.kind, SemanticExpressionKind::Parameter { index, .. } if *index == param_index)
                })?;
            if slots.insert(offset, parameter.clone()).is_some() {
                return None;
            }
        }
        Some(slots)
    }

    /// C# `CollectMergedPredecessors` (StackArgumentBinding.cs:439)。
    /// 返回 `(branchPredecessors, disqualified)`。
    fn collect_merged_predecessors(
        method: &SemanticMethod,
    ) -> (HashMap<i32, Vec<SemanticBlock>>, HashSet<i32>) {
        let mut branch_predecessors: HashMap<i32, Vec<SemanticBlock>> = HashMap::new();
        let mut disqualified: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for handler in block.exception_successors.iter() {
                disqualified.insert(*handler);
            }
            if matches!(
                block.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::IndirectBranch { .. })
            ) {
                // 有间接跳转目标不明确时，直接标记全方法无条件不走前驱 φ 补全。
                for target in &method.blocks {
                    disqualified.insert(target.id);
                }
                return (branch_predecessors, disqualified);
            }
            let is_unconditional = matches!(
                block.statements.last().map(|statement| &statement.kind),
                Some(SemanticStatementKind::Branch { .. })
            );
            let mut successors: Vec<i32> = Vec::new();
            for successor in SemanticReachability::statement_successors(block) {
                if !successors.contains(&successor) {
                    successors.push(successor);
                }
            }
            for successor in successors {
                if !is_unconditional {
                    disqualified.insert(successor);
                    continue;
                }
                branch_predecessors
                    .entry(successor)
                    .or_default()
                    .push(block.clone());
            }
        }
        (branch_predecessors, disqualified)
    }

    /// C# `FillMergedPredecessors` (StackArgumentBinding.cs:486)：尾合并调用块的栈实参
    /// 在每个前驱末尾各建一颗 φ 局部（或各臂一致时直接复用）。
    #[allow(clippy::too_many_arguments)]
    fn fill_merged_predecessors(
        method: &SemanticMethod,
        block: &SemanticBlock,
        index: usize,
        statement: &SemanticStatement,
        predecessors: &[SemanticBlock],
        area: &mut OutgoingArea,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        unique_previous: &HashMap<i32, SemanticBlock>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        rewritten: &mut HashMap<i32, SemanticBlock>,
        next_local_id: &mut i32,
        count: &mut i32,
    ) -> SemanticStatement {
        // 每颗前驱的出参区只取决于 (predecessor, block, index)，与占位无关，预先解好。
        let mut pred_cells: Vec<Option<HashMap<i64, OutgoingCell>>> =
            Vec::with_capacity(predecessors.len());
        for predecessor in predecessors {
            pred_cells.push(area.cells_before_from_predecessor(
                method,
                predecessor,
                block,
                index,
                false,
            ));
        }
        let state = std::cell::RefCell::new((*next_local_id, *count));
        let rewritten_ref = std::cell::RefCell::new(rewritten);
        let updated = SemanticExpressionMap::map_statement(statement, &|expression| {
            let Some((offset, size, tail_call)) = Self::is_placeholder(&expression) else {
                return expression;
            };
            if tail_call
                || matches!(
                    expression.ty,
                    TypeConstraint::Unknown { .. } | TypeConstraint::Conflict { .. }
                )
            {
                return expression;
            }
            let mut arm_values: Vec<(&SemanticBlock, SemanticExpression)> =
                Vec::with_capacity(predecessors.len());
            for (position, predecessor) in predecessors.iter().enumerate() {
                let Some(cells) = &pred_cells[position] else {
                    return expression;
                };
                let wide_lane = |cell: &OutgoingCell, delta: i64, element: i32| {
                    Self::wide_read_lane(
                        predecessor,
                        predecessor.statements.len(),
                        definitions,
                        unique_previous,
                        cell,
                        delta,
                        element,
                        &expression.evidence,
                        lookup,
                        (element == size).then_some(&expression.ty),
                    )
                };
                let value = Self::value_at(
                    &expression.ty,
                    offset,
                    size,
                    cells,
                    lookup,
                    &expression.evidence,
                    None,
                )
                .or_else(|| {
                    Self::value_at(
                        &expression.ty,
                        offset,
                        size,
                        cells,
                        lookup,
                        &expression.evidence,
                        Some(
                            &wide_lane
                                as &dyn Fn(&OutgoingCell, i64, i32) -> Option<SemanticExpression>,
                        ),
                    )
                });
                let Some(value) = value else {
                    return expression;
                };
                if !Self::safe_to_materialize_at_block_end(&value, predecessor, definitions) {
                    return expression;
                }
                arm_values.push((predecessor, value));
            }
            // 所有前驱给出的值结构完全一致且不依赖任何前驱块内局部定义时，直接复用。
            let first = arm_values[0].1.clone();
            if arm_values.iter().skip(1).all(|(_, arm)| {
                SemanticDefinitions::structurally_equal(
                    &Arc::new(arm.clone()),
                    &Arc::new(first.clone()),
                )
            }) && !arm_values
                .iter()
                .any(|(predecessor, _)| Self::mentions_block_assigned_local(&first, predecessor))
            {
                state.borrow_mut().1 += 1;
                return Arc::new(first);
            }
            let mut state = state.borrow_mut();
            if state.0 < 0 {
                state.0 = method
                    .blocks
                    .iter()
                    .flat_map(|item| item.statements.iter())
                    .flat_map(SemanticExpressionWalk::all_statement)
                    .filter_map(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .max()
                    .unwrap_or(0)
                    + 1;
            }
            let phi = SemanticExpression::local(
                state.0,
                Some(Arc::from("stackArg")),
                expression.ty.clone(),
                expression.evidence.clone(),
            );
            state.0 += 1;
            state.1 += 1;
            drop(state);
            let mut rewritten = rewritten_ref.borrow_mut();
            for (predecessor, arm_value) in &arm_values {
                let current = rewritten
                    .get(&predecessor.id)
                    .cloned()
                    .unwrap_or_else(|| (*predecessor).clone());
                let insert_at = current.statements.len().saturating_sub(1);
                let mut statements = current.statements.to_vec();
                statements.insert(
                    insert_at,
                    SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(phi.clone()),
                            value: Arc::new(arm_value.clone()),
                        },
                        expression.evidence.clone(),
                    ),
                );
                rewritten.insert(
                    predecessor.id,
                    SemanticBlock::with_exception_successors(
                        current.id,
                        statements,
                        current.exception_successors.clone(),
                    ),
                );
            }
            Arc::new(phi)
        });
        let (local_id, resolved) = state.into_inner();
        *next_local_id = local_id;
        *count = resolved;
        drop(rewritten_ref);
        updated
    }

    /// C# `SafeToMaterializeAtBlockEnd` (StackArgumentBinding.cs:579)。
    fn safe_to_materialize_at_block_end(
        expression: &SemanticExpression,
        predecessor: &SemanticBlock,
        single_definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        for node in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
            match &node.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Parameter { .. } => continue,
                SemanticExpressionKind::Local { id, .. } => {
                    // 单定义 SSA 局部永不被覆写；多定义局部在本前驱块内未被赋值时到块末值不变。
                    if !single_definitions.contains_key(id)
                        && Self::assigned_in_block(predecessor, *id)
                    {
                        return false;
                    }
                }
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => continue,
                SemanticExpressionKind::NewObject { .. }
                    if matches!(node.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    continue;
                }
                SemanticExpressionKind::Unary { .. } | SemanticExpressionKind::Binary { .. } => {
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "Default" && arguments.is_empty() => {
                    continue;
                }
                _ => return false,
            }
        }
        true
    }

    /// C# `AssignedInBlock` (StackArgumentBinding.cs:613)。
    fn assigned_in_block(block: &SemanticBlock, local_id: i32) -> bool {
        block.statements.iter().any(|statement| {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id))
        })
    }

    /// C# `MentionsBlockAssignedLocal` (StackArgumentBinding.cs:616)。
    fn mentions_block_assigned_local(
        expression: &SemanticExpression,
        block: &SemanticBlock,
    ) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|node| {
                matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if Self::assigned_in_block(block, *id))
            })
    }

    /// C# `MovedStackPointerCells` (StackArgumentBinding.cs:160)。
    pub fn moved_stack_pointer_cells(
        block: &SemanticBlock,
        index: usize,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        body_sp: Option<i64>,
    ) -> Option<HashMap<i64, OutgoingCell>> {
        let pointer_size = if khymics_frontend::disasm::call_abi::is_arm32() {
            4
        } else {
            8
        };
        let mut sp: Option<AddressForm> = None;
        let mut sp_direct: Option<AddressForm> = None;
        let mut stores: Vec<SemanticStatement> = Vec::new();
        let mut scan_start: usize = 0;
        let mut at = index;
        while at > 0 {
            at -= 1;
            let earlier = &block.statements[at];
            if let SemanticStatementKind::Assign { target, value } = &earlier.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "sp")
            {
                let pushed = match &value.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.as_ref() == STORE_WRITEBACK && arguments.len() == 2 => Some(
                        AddressForm::of(&Arc::new(arguments[0].clone()), definitions).plus(
                            &AddressForm::of(&Arc::new(arguments[1].clone()), definitions),
                        ),
                    ),
                    _ => None,
                };
                if sp.is_none() {
                    let chosen = pushed.clone().unwrap_or_else(|| {
                        AddressForm::of_with_pointer_size(value, definitions, pointer_size)
                    });
                    if !chosen.terms.contains_key(AddressForm::FRAME_ATOM)
                        || (chosen.is_frame()
                            && body_sp.is_some_and(|body| chosen.constant == body))
                    {
                        return None;
                    }
                    sp = Some(chosen);
                    sp_direct = if pushed.is_none() {
                        Some(AddressForm::of_with_pointer_size(
                            target,
                            definitions,
                            pointer_size,
                        ))
                    } else {
                        None
                    };
                }
                if pushed.is_some() {
                    continue;
                }
                scan_start = at + 1;
                break;
            }
            if matches!(earlier.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                stores.push(earlier.clone());
                continue;
            }
            if Self::calls_in(earlier) > 0 {
                scan_start = at + 1;
                break;
            }
        }

        if sp.is_none() {
            for store in &stores {
                let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
                    continue;
                };
                if arguments.len() < 2 {
                    continue;
                }
                let displacement = &arguments[arguments.len() - 1];
                let based = &arguments[arguments.len() - 2];
                let SemanticExpressionKind::Local { .. } = &based.kind else {
                    continue;
                };
                let Some(below) = SemanticConstants::try_int64(displacement) else {
                    continue;
                };
                if below >= 0 {
                    continue;
                }
                let dynamic = AddressForm::of(&Arc::new(based.clone()), definitions);
                if dynamic.is_frame() || !dynamic.terms.contains_key(AddressForm::FRAME_ATOM) {
                    continue;
                }
                let pushed = dynamic.offset(below);
                let take = match &sp {
                    None => true,
                    Some(current) => pushed
                        .try_distance(current)
                        .is_some_and(|higher| higher > 0),
                };
                if take {
                    sp = Some(pushed);
                }
            }
        }

        let sp = sp?;
        let mut cells: HashMap<i64, OutgoingCell> = HashMap::new();
        for at in scan_start..index.min(block.statements.len()) {
            let stmt = &block.statements[at];
            if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &stmt.kind
                && matches!(name.as_ref(), "store.unknown" | "store.compound")
                && arguments.len() >= 2
            {
                let address_count = if arguments.len() >= 3
                    && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
                {
                    2
                } else {
                    1
                };
                let mut address = AddressForm::zero();
                for part in &arguments[arguments.len() - address_count..] {
                    address = address.plus(&AddressForm::of(&Arc::new(part.clone()), definitions));
                }
                let values = &arguments[..arguments.len() - address_count];
                let lane = if *access_width > 0
                    && !values.is_empty()
                    && *access_width % values.len() as i32 == 0
                {
                    access_width / values.len() as i32
                } else if values.len() == 1 {
                    OutgoingArea::infer_single_outgoing_store_width(
                        &values[0].ty,
                        pointer_size,
                    )
                } else {
                    0
                };
                let start_distance = address
                    .try_distance(&sp)
                    .or_else(|| sp_direct.as_ref().and_then(|direct| address.try_distance(direct)));
                if lane > 0
                    && let Some(start) = start_distance
                    && start >= 0
                {
                    let total_width = lane as i64 * values.len() as i64;
                    let to_remove: Vec<i64> = cells
                        .keys()
                        .copied()
                        .filter(|existing| {
                            *existing < start + total_width
                                && start < existing + cells[existing].width as i64
                        })
                        .collect();
                    for existing in to_remove {
                        cells.remove(&existing);
                    }
                    for (position, value) in values.iter().enumerate() {
                        cells.insert(
                            start + position as i64 * lane as i64,
                            OutgoingCell {
                                value: value.clone(),
                                width: lane,
                            },
                        );
                    }
                    continue;
                }
                if !cells.is_empty() {
                    let is_frame_store = address.is_frame();
                    OutgoingArea::invalidate_mutated_cells(stmt, &mut cells, is_frame_store);
                }
                continue;
            }
            if !cells.is_empty() {
                OutgoingArea::invalidate_mutated_cells(stmt, &mut cells, false);
            }
        }
        if cells.is_empty() { None } else { Some(cells) }
    }

    /// C# `HasPlaceholder` (StackArgumentBinding.cs:1162)。
    pub fn has_placeholder(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| Self::is_placeholder(node).is_some())
    }

    /// C# `IsTailCall` (StackArgumentBinding.cs:1165)。
    pub fn is_tail_call(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| Self::is_placeholder(node).is_some_and(|(_, _, tail_call)| tail_call))
    }

    /// C# `CallsIn` (StackArgumentBinding.cs:1756)。
    pub fn calls_in(statement: &SemanticStatement) -> i32 {
        SemanticExpressionWalk::roots(statement)
            .iter()
            .map(|root| Self::calls_in_expression(root))
            .sum()
    }

    pub(crate) fn calls_in_expression(expression: &SemanticExpression) -> i32 {
        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
            return 0;
        }
        let own = i32::from(Self::is_call(expression));
        own + SemanticExpressionWalk::children(expression)
            .iter()
            .map(|child| Self::calls_in_expression(child))
            .sum::<i32>()
    }

    pub(crate) fn is_call(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Call {
                method: Some(method), ..
            } if method.declaring_type.namespace.as_ref() == "System"
                && method.declaring_type.name.as_ref() == "BitConverter"
                && matches!(
                    method.name.as_ref(),
                    "Int32BitsToSingle"
                        | "Int64BitsToDouble"
                        | "SingleToInt32Bits"
                        | "SingleToUInt32Bits"
                        | "DoubleToInt64Bits"
                        | "DoubleToUInt64Bits"
                ) =>
            {
                false
            }
            SemanticExpressionKind::Call { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("call.")
            }
            _ => false,
        }
    }

    /// C# `ValueAt` (StackArgumentBinding.cs:1285)。
    pub fn value_at(
        declared: &TypeConstraint,
        offset: i32,
        size: i32,
        cells: &HashMap<i64, OutgoingCell>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
        wide_lane: Option<&dyn Fn(&OutgoingCell, i64, i32) -> Option<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let pointer_size = if khymics_frontend::disasm::call_abi::is_arm32() {
            4
        } else {
            8
        };
        Self::value_at_with_pointer_size(
            declared,
            offset,
            size,
            cells,
            lookup,
            evidence,
            wide_lane,
            pointer_size,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn value_at_with_pointer_size(
        declared: &TypeConstraint,
        offset: i32,
        size: i32,
        cells: &HashMap<i64, OutgoingCell>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
        wide_lane: Option<&dyn Fn(&OutgoingCell, i64, i32) -> Option<SemanticExpression>>,
        pointer_size: i32,
    ) -> Option<SemanticExpression> {
        // HFA 整颗落在栈上：逐格取齐后打包。
        if let TypeConstraint::ManagedValue {
            ty: aggregate_type, ..
        } = declared
            && let Some(layout) = lookup.map(|l| l.classify(declared))
            && layout.is_homogeneous_floating_aggregate()
        {
            if Self::covered_by_zeros(cells, offset as i64, size) {
                return Some(Self::default_intrinsic(declared, evidence));
            }
            let element: i32 = match layout.homogeneous_element_kind {
                Some(Aapcs64TypeKind::Float16) => 2,
                Some(Aapcs64TypeKind::Float32) => 4,
                Some(Aapcs64TypeKind::Float64) | Some(Aapcs64TypeKind::Vector64) => 8,
                Some(Aapcs64TypeKind::Vector128) => 16,
                _ => 4,
            };
            if let Some(whole) = cells.get(&(offset as i64))
                && let TypeConstraint::ManagedValue { ty: whole_type, .. } = &whole.value.ty
                && TypeKey::same_definition(whole_type, aggregate_type)
                && !(whole.width == element
                    && cells.contains_key(&(offset as i64 + element as i64)))
            {
                return Some(whole.value.clone());
            }
            let count = layout.homogeneous_element_count.max(0) as usize;
            let mut lanes: Vec<SemanticExpression> = Vec::with_capacity(count);
            for lane in 0..count as i64 {
                let lane_offset = offset as i64 + lane * element as i64;
                if let Some(part) = cells.get(&lane_offset)
                    && part.width == element
                {
                    lanes.push(part.value.clone());
                    continue;
                }
                let inside =
                    Self::constant_lane(cells, lane_offset, element, evidence).or_else(|| {
                        wide_lane.and_then(|lane_fn| {
                            Self::inside_wider_cell(cells, lane_offset, element, lane_fn)
                        })
                    })?;
                lanes.push(inside);
            }
            return super::hfa_value_packing::HfaValuePacking::create(declared, &lanes, evidence)
                .map(|arc| (*arc).clone());
        }

        let Some(cell) = cells.get(&(offset as i64)) else {
            for (start, wide) in cells {
                if *start < offset as i64
                    && offset as i64 + (size.max(1) as i64) <= start + wide.width as i64
                    && matches!(wide.value.kind, SemanticExpressionKind::Constant { .. })
                    && SemanticConstants::try_int64(&wide.value) == Some(0)
                {
                    return Some(Self::typed(wide.value.clone(), declared));
                }
            }
            if size <= 8 {
                let element = size.min(Self::value_bytes(declared, lookup, pointer_size).unwrap_or(size));
                if element > 0 {
                    let inside =
                        Self::wide_field_lane(offset as i64, element, cells, lookup, evidence)
                            .or_else(|| {
                                wide_lane.and_then(|lane_fn| {
                                    Self::inside_wider_cell(cells, offset as i64, element, lane_fn)
                                })
                            });
                    if let Some(inside) = inside {
                        return Some(Self::typed(inside, declared));
                    }
                }
            }
            return None;
        };

        if size <= 8 {
            let element = size.min(Self::value_bytes(declared, lookup, pointer_size).unwrap_or(size));
            if cell.width > 8 && !Self::is_zero(&cell.value) {
                if let Some(direct_low) =
                    Self::wide_field_at(&cell.value, 0, element, lookup, evidence)
                {
                    return Some(Self::typed(direct_low, declared));
                }
                if let Some(lane_fn) = wide_lane {
                    return lane_fn(cell, 0, element).map(|low| Self::typed(low, declared));
                }
                if matches!(&cell.value.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.starts_with('v') && name[1..].chars().next().is_some_and(|c| c.is_ascii_digit()))
                {
                    return None;
                }
            }
            if cell.width >= element {
                return Some(Self::typed(cell.value.clone(), declared));
            }
            if let TypeConstraint::ManagedValue { ty: small_managed, .. } = declared
                && size == pointer_size * 2
                && cell.width == pointer_size
                && let Some(second_word) =
                    cells.get(&(offset as i64 + pointer_size as i64))
                && second_word.width == pointer_size
            {
                return Some(
                    Self::pack_aggregate(
                        declared,
                        size,
                        cell.value.clone(),
                        second_word.value.clone(),
                        lookup,
                        evidence,
                    )
                    .unwrap_or_else(|| {
                        let base = Arc::new(Self::default_intrinsic(declared, evidence));
                        let low_lane = super::register_lanes::RegisterLanes::insert_lane(
                            &base, 0, &cell.value, evidence,
                        );
                        (*super::register_lanes::RegisterLanes::insert_lane(
                            &low_lane,
                            1,
                            &second_word.value,
                            evidence,
                        ))
                        .clone()
                    }),
                );
            }
            return None;
        }

        let TypeConstraint::ManagedValue { ty: value_type, .. } = declared else {
            return None;
        };
        if size > 16 {
            return None;
        }
        if let TypeConstraint::ManagedValue { ty: carried, .. } = &cell.value.ty
            && TypeKey::same_definition(carried, value_type)
        {
            return Some(cell.value.clone());
        }
        if Self::is_zero(&cell.value)
            && (cell.width >= size
                || (cell.width == 8
                    && cells.get(&(offset as i64 + 8)).is_some_and(|upper| {
                        upper.width >= size - 8 && Self::is_zero(&upper.value)
                    })))
        {
            return Some(Self::default_intrinsic(declared, evidence));
        }

        if cell.width == 16 {
            let low_word = wide_lane
                .and_then(|lane_fn| lane_fn(cell, 0, 8))
                .unwrap_or_else(|| Self::compound_part(&cell.value, 0, 8, evidence));
            let high_word = wide_lane
                .and_then(|lane_fn| lane_fn(cell, 8, 8))
                .unwrap_or_else(|| Self::compound_part(&cell.value, 1, 8, evidence));
            return Self::pack_aggregate(declared, size, low_word, high_word, lookup, evidence);
        }

        let low_expr: Option<SemanticExpression> = if cell.width == 8 {
            Some(cell.value.clone())
        } else if cell.width == 4
            && cells
                .get(&(offset as i64 + 4))
                .is_some_and(|low_high| low_high.width == 4)
        {
            Some(Self::pack_two_words(
                &cell.value,
                &cells[&(offset as i64 + 4)].value,
                evidence,
            ))
        } else {
            None
        };
        let mut high_expr: Option<SemanticExpression> = None;
        if let Some(high_cell) = cells.get(&(offset as i64 + 8)) {
            if high_cell.width == 8 {
                high_expr = Some(high_cell.value.clone());
            } else if high_cell.width == 4 {
                if size <= 12 {
                    high_expr = Some(high_cell.value.clone());
                } else if cells
                    .get(&(offset as i64 + 12))
                    .is_some_and(|high_high| high_high.width == 4)
                {
                    high_expr = Some(Self::pack_two_words(
                        &high_cell.value,
                        &cells[&(offset as i64 + 12)].value,
                        evidence,
                    ));
                }
            }
        }
        let (low_expr, high_expr) = (low_expr?, high_expr?);
        Self::pack_aggregate(declared, size, low_expr, high_expr, lookup, evidence)
    }

    fn pack_aggregate(
        declared: &TypeConstraint,
        size: i32,
        low: SemanticExpression,
        high: SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        if let Some(lookup) = lookup
            && let Some(packed) =
                super::integer_aggregate_argument_packing::IntegerAggregateArgumentPacking::try_pack(
                    declared, size, &low, &high, lookup, None, evidence,
                )
        {
            return Some((*packed).clone());
        }
        let base = Arc::new(Self::default_intrinsic(declared, evidence));
        let low_lane = super::register_lanes::RegisterLanes::insert_lane(&base, 0, &low, evidence);
        Some(
            (*super::register_lanes::RegisterLanes::insert_lane(&low_lane, 1, &high, evidence))
                .clone(),
        )
    }

    fn default_intrinsic(ty: &TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
        Self::intrinsic("Default", Vec::new(), ty.clone(), evidence, 0)
    }

    fn intrinsic(
        name: &str,
        arguments: Vec<SemanticExpression>,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
        access_width: i32,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(name),
                arguments: Arc::from(arguments),
                access: None,
                is_slot_address: false,
                access_width,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty,
            evidence.clone(),
        )
    }

    fn compound_part(
        value: &SemanticExpression,
        lane: i64,
        width: i32,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        Self::intrinsic(
            "load.compound_part",
            vec![
                value.clone(),
                SemanticExpression::constant(
                    ConstValue::I64(lane),
                    Self::int_ty(32, Signedness::Signed, evidence),
                    evidence.clone(),
                ),
            ],
            Self::int_ty(64, Signedness::Unsigned, evidence),
            evidence,
            width,
        )
    }

    fn int_ty(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width,
            signedness,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    /// C# `PackTwoWords` (StackArgumentBinding.cs:1470)。
    pub(crate) fn pack_two_words(
        low32: &SemanticExpression,
        high32: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let u32_ty = Self::int_ty(32, Signedness::Unsigned, evidence);
        let u64_ty = Self::int_ty(64, Signedness::Unsigned, evidence);
        let wrap = |value: &SemanticExpression| {
            SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("zero_extend"),
                    operand: Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: Arc::from("cast"),
                            operand: Arc::new(value.clone()),
                        },
                        u32_ty.clone(),
                        evidence.clone(),
                    )),
                },
                u64_ty.clone(),
                evidence.clone(),
            )
        };
        let lo = wrap(low32);
        let hi = wrap(high32);
        let shifted = SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("<<"),
                left: Arc::new(hi),
                right: Arc::new(SemanticExpression::constant(
                    ConstValue::I64(32),
                    Self::int_ty(32, Signedness::Signed, evidence),
                    evidence.clone(),
                )),
            },
            u64_ty.clone(),
            evidence.clone(),
        );
        SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("|"),
                left: Arc::new(lo),
                right: Arc::new(shifted),
            },
            u64_ty,
            evidence.clone(),
        )
    }

    /// C# `IsZero` (StackArgumentBinding.cs:1480)。
    pub(crate) fn is_zero(value: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(value) == Some(0)
    }

    /// C# `ValueBytes` (StackArgumentBinding.cs:1483)。
    pub(crate) fn value_bytes(
        declared: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        pointer_size: i32,
    ) -> Option<i32> {
        match declared {
            TypeConstraint::ManagedValue { ty, .. } => {
                lookup.and_then(|l| l.unboxed_instance_size(ty, None))
            }
            TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some((*width / 8).max(1)),
                _ => None,
            },
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => Some(if pointer_size > 0 {
                pointer_size
            } else if khymics_frontend::disasm::call_abi::is_arm32() {
                4
            } else {
                8
            }),
            _ => None,
        }
    }

    /// C# `CoveredByZeros` (StackArgumentBinding.cs:1495)。
    pub(crate) fn covered_by_zeros(
        cells: &HashMap<i64, OutgoingCell>,
        offset: i64,
        size: i32,
    ) -> bool {
        let target_end = offset + size as i64;
        let mut at = offset;
        while at < target_end {
            let mut reached = at;
            for (start, cell) in cells {
                if *start <= at && at < start + cell.width as i64 && Self::is_zero(&cell.value) {
                    reached = reached.max(start + cell.width as i64);
                }
            }
            if reached == at {
                return false;
            }
            at = reached;
        }
        size > 0
    }

    /// C# `InsideWiderCell` (StackArgumentBinding.cs:1520)。
    pub(crate) fn inside_wider_cell(
        cells: &HashMap<i64, OutgoingCell>,
        lane: i64,
        element: i32,
        wide_lane: &dyn Fn(&OutgoingCell, i64, i32) -> Option<SemanticExpression>,
    ) -> Option<SemanticExpression> {
        for (start, cell) in cells {
            if *start <= lane
                && lane + element as i64 <= start + cell.width as i64
                && cell.width > element
            {
                return wide_lane(cell, lane - start, element);
            }
        }
        None
    }

    /// C# `WideFieldLane` (StackArgumentBinding.cs:1541)。
    pub(crate) fn wide_field_lane(
        offset: i64,
        element: i32,
        cells: &HashMap<i64, OutgoingCell>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        for (start, cell) in cells {
            if *start <= offset
                && offset + element as i64 <= start + cell.width as i64
                && cell.width > element
                && let Some(member) =
                    Self::wide_field_at(&cell.value, offset - start, element, lookup, evidence)
            {
                return Some(member);
            }
        }
        None
    }

    /// C# `WideFieldAt` (StackArgumentBinding.cs:1566)。
    pub(crate) fn wide_field_at(
        source: &SemanticExpression,
        delta: i64,
        element: i32,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
        } = &source.kind
        else {
            return None;
        };
        let (read_width, read_offset) = WideAccessEvidence::read(&source.evidence)?;
        if delta < 0 || delta + element as i64 > read_width as i64 {
            return None;
        }
        if delta == 0 {
            return Some(source.clone());
        }
        if *is_static {
            // NOTE(port): C# `lookup as IStaticFieldLookup` 静态支——Rust 里
            // `IInstanceFieldLookup` trait 对象无 downcast（见
            // adjacent_field_lane_folding.rs 头 NOTE），恒 None；
            // 待会话把同一对象同时以两 trait 传入后接线。
            let _ = lookup?;
            return None;
        }
        let receiver = receiver.as_ref()?;
        let member = lookup?.find_instance_field(&key.declaring_type, read_offset + delta, None)?;
        Some(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: member.key.clone(),
                receiver: Some(receiver.clone()),
                is_static: false,
            },
            member.ty.clone(),
            evidence.clone(),
        ))
    }

    /// C# `ConstantLane` (StackArgumentBinding.cs:1721)。
    pub(crate) fn constant_lane(
        cells: &HashMap<i64, OutgoingCell>,
        lane: i64,
        element: i32,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        for (start, cell) in cells {
            let SemanticExpressionKind::Constant { .. } = &cell.value.kind else {
                continue;
            };
            let Some(bits) = SemanticConstants::try_int64(&cell.value) else {
                continue;
            };
            if *start > lane
                || lane + element as i64 > start + cell.width as i64
                || (cell.width > 8 && bits != 0)
            {
                continue;
            }
            let shift = ((lane - start) * 8) as u32;
            let shifted = (bits as u64) >> shift;
            return Some(if element == 8 {
                SemanticExpression::constant(
                    ConstValue::F64(f64::from_bits(shifted)),
                    TypeConstraint::Float {
                        width: 64,
                        evidence: evidence.clone(),
                    },
                    evidence.clone(),
                )
            } else {
                SemanticExpression::constant(
                    ConstValue::F32(f32::from_bits(shifted as u32)),
                    TypeConstraint::Float {
                        width: 32,
                        evidence: evidence.clone(),
                    },
                    evidence.clone(),
                )
            });
        }
        None
    }

    /// C# `Typed` (StackArgumentBinding.cs:1748)。
    pub(crate) fn typed(
        value: SemanticExpression,
        declared: &TypeConstraint,
    ) -> SemanticExpression {
        let is_int_or_unknown = matches!(
            value.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
        );
        let declared_ok = matches!(
            declared,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::ManagedReference { .. }
                | TypeConstraint::NativePointer { .. }
        );
        if is_int_or_unknown
            && declared_ok
            && (!matches!(declared, TypeConstraint::ManagedReference { .. })
                || SemanticConstants::try_int64(&value) == Some(0))
        {
            let mut converted = value;
            converted.ty = declared.clone();
            converted
        } else {
            value
        }
    }

    /// C# `WideReadLane` (StackArgumentBinding.cs:1600)。
    #[allow(clippy::too_many_arguments)]
    pub fn wide_read_lane(
        block: &SemanticBlock,
        index: usize,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        previous: &HashMap<i32, SemanticBlock>,
        cell: &OutgoingCell,
        delta: i64,
        element: i32,
        evidence: &EvidenceSet,
        lookup: Option<&dyn IInstanceFieldLookup>,
        declared: Option<&TypeConstraint>,
    ) -> Option<SemanticExpression> {
        let source_owned =
            (*SemanticDefinitions::deref(&Arc::new(cell.value.clone()), definitions)).clone();
        if Self::is_zero(&source_owned) {
            return Some(match declared {
                Some(declared_ty) => Self::typed(source_owned, declared_ty),
                None => source_owned,
            });
        }
        if let Some(wide_field) =
            Self::wide_field_at(&source_owned, delta, element, lookup, evidence)
        {
            return Some(wide_field);
        }
        let SemanticExpressionKind::Local {
            id: wide_id,
            preferred_name,
            ..
        } = &cell.value.kind
        else {
            return None;
        };
        let lane_type = declared.cloned().unwrap_or(TypeConstraint::Float {
            width: element * 8,
            evidence: evidence.clone(),
        });
        let lane = || -> Option<SemanticExpression> {
            if delta % element as i64 == 0 {
                Some(Self::intrinsic(
                    "load.compound_part",
                    vec![
                        cell.value.clone(),
                        SemanticExpression::constant(
                            ConstValue::I64(delta / element as i64),
                            Self::int_ty(32, Signedness::Signed, evidence),
                            evidence.clone(),
                        ),
                    ],
                    lane_type.clone(),
                    evidence,
                    element,
                ))
            } else {
                None
            }
        };
        let is_vector_name = preferred_name.as_ref().is_some_and(|name| {
            name.starts_with('v') && name[1..].chars().next().is_some_and(|c| c.is_ascii_digit())
        });
        if is_vector_name {
            return lane();
        }
        Self::read_again(
            block,
            index,
            *wide_id,
            definitions,
            previous,
            delta,
            element,
            evidence,
            &lane_type,
        )
        .or_else(|| (cell.width == 8 && element == 4).then(lane).flatten())
    }

    fn read_again(
        block: &SemanticBlock,
        index: usize,
        wide_id: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        previous: &HashMap<i32, SemanticBlock>,
        delta: i64,
        element: i32,
        evidence: &EvidenceSet,
        lane_type: &TypeConstraint,
    ) -> Option<SemanticExpression> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current: Option<&SemanticBlock> = Some(block);
        while let Some(current_block) = current {
            if !seen.insert(current_block.id) {
                break;
            }
            let start = if std::ptr::eq(current_block, block) {
                index.min(current_block.statements.len())
            } else {
                current_block.statements.len()
            };
            for at in (0..start).rev() {
                let statement = &current_block.statements[at];
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == wide_id) =>
                    {
                        if let SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } =
                            &value.kind
                            && matches!(name.as_ref(), "load.unknown" | "load.compound")
                            && !arguments.is_empty()
                            && arguments.len() <= 2
                        {
                            let position: Option<i64> = if arguments.len() == 2 {
                                SemanticConstants::try_int64(&arguments[1])
                            } else {
                                Some(0)
                            };
                            return position.map(|start_offset| {
                                Self::intrinsic(
                                    "load.unknown",
                                    vec![
                                        arguments[0].clone(),
                                        SemanticExpression::constant(
                                            ConstValue::I64(start_offset + delta),
                                            Self::int_ty(64, Signedness::Unknown, evidence),
                                            evidence.clone(),
                                        ),
                                    ],
                                    lane_type.clone(),
                                    evidence,
                                    element,
                                )
                            });
                        }
                        return None;
                    }
                    SemanticStatementKind::Branch { .. } => continue,
                    SemanticStatementKind::Assign { value, .. }
                        if super::async_state_machine_graph::AsyncStateMachineGraph::is_side_effect_free(value) =>
                    {
                        continue;
                    }
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                        let destination =
                            super::async_await_plan::store_destination_index(arguments);
                        if destination.is_some_and(|dest| {
                            Self::frame_start(
                                std::slice::from_ref(&arguments[dest]),
                                definitions,
                            )
                            .is_some()
                        }) {
                            continue;
                        }
                        return None;
                    }
                    _ => return None,
                }
            }
            current = previous.get(&current_block.id);
        }
        None
    }

    /// C# `UniquePredecessors` (StackArgumentBinding.cs:1696)。
    pub fn unique_predecessors(method: &SemanticMethod) -> HashMap<i32, SemanticBlock> {
        let mut incoming: HashMap<i32, Vec<SemanticBlock>> = HashMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                incoming.entry(successor).or_default().push(block.clone());
            }
        }
        incoming
            .into_iter()
            .filter(|(_, preds)| {
                preds.len() == 1
                    && matches!(
                        &preds[0].statements.last().map(|stmt| &stmt.kind),
                        Some(SemanticStatementKind::Branch { .. })
                    )
            })
            .map(|(successor, mut preds)| (successor, preds.remove(0)))
            .collect()
    }

    /// C# `FrameStart` (StackArgumentBinding.cs:1238)。
    pub(crate) fn frame_start(
        parts: &[SemanticExpression],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let mut address = AddressForm::zero();
        for part in parts {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), definitions));
        }
        address.is_frame().then_some(address.constant)
    }

    /// C# `Fill` (StackArgumentBinding.cs:1168)：一个占位换成出参区里的值。
    #[allow(clippy::too_many_arguments)]
    pub fn fill(
        expression: &SemanticExpression,
        cells: &HashMap<i64, OutgoingCell>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        incoming: Option<&HashMap<i64, SemanticExpression>>,
        unchanged: Option<&dyn Fn(&OutgoingCell, i64) -> bool>,
        site_block: &SemanticBlock,
        site_index: usize,
        site_definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        site_previous: &HashMap<i32, SemanticBlock>,
    ) -> Option<SemanticExpression> {
        let (offset, size, tail_call) = Self::is_placeholder(expression)?;
        let from_cells = Self::value_at(
            &expression.ty,
            offset,
            size,
            cells,
            lookup,
            &expression.evidence,
            None,
        );
        let passed = if tail_call {
            Self::passed_through(&expression.ty, offset, size, cells, incoming, unchanged)
        } else {
            None
        };
        let wide_lane_value = |cell: &OutgoingCell, delta: i64, element: i32| {
            Self::wide_read_lane(
                site_block,
                site_index,
                site_definitions,
                site_previous,
                cell,
                delta,
                element,
                &expression.evidence,
                lookup,
                (element == size).then_some(&expression.ty),
            )
        };
        let from_wide = Self::value_at(
            &expression.ty,
            offset,
            size,
            cells,
            lookup,
            &expression.evidence,
            Some(
                &wide_lane_value as &dyn Fn(&OutgoingCell, i64, i32) -> Option<SemanticExpression>,
            ),
        );
        from_cells
            .or(passed)
            .or(from_wide)
            .or_else(|| Self::unread_default(expression))
    }

    /// C# `PassedThrough` (StackArgumentBinding.cs:1253)。
    pub(crate) fn passed_through(
        declared: &TypeConstraint,
        offset: i32,
        size: i32,
        cells: &HashMap<i64, OutgoingCell>,
        incoming: Option<&HashMap<i64, SemanticExpression>>,
        unchanged: Option<&dyn Fn(&OutgoingCell, i64) -> bool>,
    ) -> Option<SemanticExpression> {
        let incoming = incoming?;
        let parameter = incoming.get(&(offset as i64))?;
        let span_end = offset as i64 + (size.max(1) as i64);
        let blocked = cells.iter().any(|(cell_offset, cell)| {
            *cell_offset < span_end
                && (offset as i64) < cell_offset + cell.width as i64
                && !(unchanged.is_some_and(|unchanged_fn| {
                    *cell_offset >= offset as i64
                        && cell_offset + cell.width as i64 <= offset as i64 + size as i64
                        && unchanged_fn(cell, *cell_offset)
                }))
        });
        if blocked {
            return None;
        }
        match (&parameter.ty, declared) {
            (
                TypeConstraint::ManagedValue { ty: have, .. },
                TypeConstraint::ManagedValue { ty: want, .. },
            ) if TypeKey::same_definition(have, want) => Some(parameter.clone()),
            (TypeConstraint::ManagedReference { .. }, TypeConstraint::ManagedReference { .. }) => {
                Some(parameter.clone())
            }
            (
                TypeConstraint::Integer { width: have, .. },
                TypeConstraint::Integer { width: want, .. },
            ) if have == want => Some(parameter.clone()),
            (
                TypeConstraint::Float { width: have, .. },
                TypeConstraint::Float { width: want, .. },
            ) if have == want => Some(parameter.clone()),
            _ => None,
        }
    }

    /// C# `IncomingReads` (StackArgumentBinding.cs:1203)：本方法入参区同位置原样读回的格。
    pub(crate) fn incoming_reads(method: &SemanticMethod) -> HashMap<i32, (i64, i32)> {
        let definitions = SemanticDefinitions::collect(method);
        let mut reads: HashMap<i32, (i64, i32)> = HashMap::new();
        let Some(entry) = method
            .blocks
            .iter()
            .find(|block| block.id == method.entry_block_id)
        else {
            return reads;
        };
        for statement in entry.statements.iter() {
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
                let parts: &[SemanticExpression] = if arguments.len() >= 3
                    && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
                {
                    &arguments[arguments.len() - 2..]
                } else {
                    &arguments[arguments.len() - 1..]
                };
                if Self::frame_start(parts, &definitions).is_some_and(|at| at >= 0) {
                    break;
                }
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &value.kind
                && matches!(name.as_ref(), "load.unknown" | "load.compound")
                && *access_width > 0
                && let Some(at) = Self::frame_start(arguments, &definitions)
                && at >= 0
            {
                reads.insert(*id, (at, *access_width));
            }
        }
        reads
    }

    /// C# `DropHiddenMethodInfoStores` (StackArgumentBinding.cs:630)：删掉走栈传的
    /// 隐藏 MethodInfo* 那格静态写（值是这次调用的方法的 usage、往运行期栈地址下面写）。
    pub fn drop_hidden_method_info_stores(method: SemanticMethod) -> SemanticMethod {
        let mut definitions: Option<IndexMap<i32, Arc<SemanticExpression>>> = None;
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut dropped: HashSet<usize> = HashSet::new();
            for index in 0..block.statements.len() {
                let Some(called) = Self::called_method(&block.statements[index]) else {
                    continue;
                };
                for at in (0..index).rev() {
                    let earlier = &block.statements[at];
                    if Self::calls_in(earlier) > 0 {
                        break;
                    }
                    let SemanticStatementKind::StoreIntrinsic {
                        name, arguments, ..
                    } = &earlier.kind
                    else {
                        continue;
                    };
                    if name.as_ref() != "store.unknown" || arguments.len() != 3 {
                        continue;
                    }
                    let SemanticExpressionKind::Local { .. } = &arguments[1].kind else {
                        continue;
                    };
                    let Some(below) = SemanticConstants::try_int64(&arguments[2]) else {
                        continue;
                    };
                    if below >= 0 {
                        continue;
                    }
                    if definitions.is_none() {
                        definitions = Some(SemanticDefinitions::collect(&method));
                    }
                    let definitions = definitions.as_ref().unwrap();
                    let dynamic = AddressForm::of(&Arc::new(arguments[1].clone()), definitions);
                    if dynamic.is_frame() || !dynamic.terms.contains_key(AddressForm::FRAME_ATOM) {
                        continue;
                    }
                    let derefed =
                        SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name: usage_name, ..
                    } = &derefed.kind
                    else {
                        continue;
                    };
                    if !Self::is_usage_of(usage_name, &called) {
                        continue;
                    }
                    dropped.insert(at);
                }
            }
            if !dropped.is_empty() {
                let statements: Vec<SemanticStatement> = block
                    .statements
                    .iter()
                    .enumerate()
                    .filter(|(position, _)| !dropped.contains(position))
                    .map(|(_, statement)| statement.clone())
                    .collect();
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            method
        } else {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            AccessPathFolding::with_blocks(&method, blocks)
        }
    }

    /// C# `CalledMethod` (StackArgumentBinding.cs:1114)：语句里唯一一次具名调用的方法键。
    fn called_method(statement: &SemanticStatement) -> Option<MethodKey> {
        if Self::calls_in(statement) != 1 {
            return None;
        }
        SemanticExpressionWalk::evaluated_statement(statement)
            .iter()
            .find_map(|node| match &node.kind {
                SemanticExpressionKind::Call { method, .. } => method.clone(),
                _ => None,
            })
    }

    /// C# `IsUsageOf` (StackArgumentBinding.cs:1132)。
    fn is_usage_of(name: &str, called: &MethodKey) -> bool {
        const PREFIX: &str = "metadata.method:";
        let Some(rest) = name.strip_prefix(PREFIX) else {
            return false;
        };
        let Some(colon) = rest.find(':') else {
            return false;
        };
        if colon == 0 {
            return false;
        }
        let member = &rest[colon + 1..];
        let Some(separator) = member.find("::") else {
            return false;
        };
        if separator == 0 {
            return false;
        }
        let method_part = &member[separator + 2..];
        let end = method_part
            .find(['`', '(', '['])
            .unwrap_or(method_part.len());
        if &method_part[..end] != called.name.as_ref() {
            return false;
        }
        let type_name = &member[..separator];
        let (namespace, simple) = match type_name.rfind('.') {
            Some(dot) => (&type_name[..dot], &type_name[dot + 1..]),
            None => ("", type_name),
        };
        let declared = TypeKey::new(&rest[..colon], namespace, simple);
        TypeKey::same_definition(&declared, &called.declaring_type)
    }

    /// C# `DropDeadNegativeOffsetFrameStores` (StackArgumentBinding.cs:695)：删除写往
    /// 方法入口 sp 下方（offset < 0）、且全方法已无重叠读/取址/未解调用的死帧存储。
    pub fn drop_dead_negative_offset_frame_stores(method: SemanticMethod) -> SemanticMethod {
        let definitions = SemanticDefinitions::collect(&method);
        let mut candidate_bases: HashSet<i32> = HashSet::new();
        let mut candidate_sites: HashMap<(i32, usize), (i32, i64, i64)> = HashMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind else {
                    continue;
                };
                if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
                    continue;
                }
                if let Some((base_id, offset, width)) =
                    Self::try_negative_offset_frame_store(statement, &definitions)
                {
                    candidate_bases.insert(base_id);
                    candidate_sites.insert((block.id, index), (base_id, offset, offset + width));
                }
            }
        }
        if candidate_bases.is_empty() {
            return method;
        }

        let mut base_aliases: HashMap<i32, HashSet<i32>> = HashMap::new();
        for base_id in &candidate_bases {
            let mut group: HashSet<i32> = HashSet::from([*base_id]);
            let mut added = true;
            while added {
                added = false;
                for (id, rhs) in &definitions {
                    if !group.contains(id)
                        && matches!(&rhs.kind, SemanticExpressionKind::Local { id: src, .. } if group.contains(src))
                    {
                        group.insert(*id);
                        added = true;
                    }
                }
            }
            base_aliases.insert(*base_id, group);
        }

        let mut dead_sites: HashSet<(i32, usize)> = HashSet::new();
        for _round in 0..6 {
            let mut live_by_base: HashMap<i32, Vec<(i64, i64)>> =
                candidate_bases.iter().map(|id| (*id, Vec::new())).collect();
            let mut poisoned_bases: HashSet<i32> = HashSet::new();
            for block in &method.blocks {
                for (index, statement) in block.statements.iter().enumerate() {
                    if dead_sites.contains(&(block.id, index)) {
                        continue;
                    }
                    let is_candidate = candidate_sites.contains_key(&(block.id, index));
                    let roots: Vec<SemanticExpression> = if is_candidate
                        && let SemanticStatementKind::StoreIntrinsic { arguments, .. } =
                            &statement.kind
                    {
                        arguments[..arguments.len().saturating_sub(2)].to_vec()
                    } else {
                        SemanticExpressionWalk::roots(statement)
                            .iter()
                            .map(|root| (**root).clone())
                            .collect()
                    };
                    for root in &roots {
                        for expr in SemanticExpressionWalk::all(Some(&Arc::new(root.clone()))) {
                            for (base_id, group) in &base_aliases {
                                if poisoned_bases.contains(base_id) {
                                    continue;
                                }
                                if !Self::record_below_base_uses(
                                    &expr,
                                    group,
                                    live_by_base.get_mut(base_id).unwrap(),
                                ) {
                                    poisoned_bases.insert(*base_id);
                                }
                            }
                        }
                    }
                }
            }
            let mut added_dead = 0;
            for (site, (base_id, start, end)) in &candidate_sites {
                if dead_sites.contains(site) || poisoned_bases.contains(base_id) {
                    continue;
                }
                let overlapped = live_by_base[base_id]
                    .iter()
                    .any(|(live_start, live_end)| start < live_end && *live_start < *end);
                if !overlapped && dead_sites.insert(*site) {
                    added_dead += 1;
                }
            }
            if added_dead == 0 {
                break;
            }
        }

        if dead_sites.is_empty() {
            return method;
        }
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let dropped: HashSet<usize> = dead_sites
                .iter()
                .filter(|(block_id, _)| *block_id == block.id)
                .map(|(_, index)| *index)
                .collect();
            if dropped.is_empty() {
                continue;
            }
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(position, _)| !dropped.contains(position))
                .map(|(_, statement)| statement.clone())
                .collect();
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }
        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                rewritten
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.clone())
            })
            .collect();
        AccessPathFolding::with_blocks(&method, blocks)
    }

    /// C# `TryNegativeOffsetFrameStore` (StackArgumentBinding.cs:831)。
    /// 返回 `(baseLocalId, offset, width)`。
    fn try_negative_offset_frame_store(
        store: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64, i64)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };
        if arguments.len() < 3 {
            return None;
        }
        let SemanticExpressionKind::Local {
            id: base_id,
            preferred_name,
            ..
        } = &arguments[arguments.len() - 2].kind
        else {
            return None;
        };
        let offset = SemanticConstants::try_int64(&arguments[arguments.len() - 1])?;
        if offset >= 0 {
            return None;
        }
        let is_stack_pointer = preferred_name
            .as_ref()
            .is_some_and(|name| name.as_ref() == "sp")
            || AddressForm::of(
                &Arc::new(arguments[arguments.len() - 2].clone()),
                definitions,
            )
            .terms
            .contains_key(AddressForm::FRAME_ATOM);
        if !is_stack_pointer {
            return None;
        }
        let width = FrameByteIntervals::conservative_store_width(store, None, None) as i64;
        Some((*base_id, offset, width))
    }

    /// C# `RecordBelowBaseUses` (StackArgumentBinding.cs:865)。
    /// 返回 false 表示存在无法界定的下方访问（保守放弃该基址的全部删除）。
    fn record_below_base_uses(
        expr: &SemanticExpression,
        base_group: &HashSet<i32>,
        live_ranges: &mut Vec<(i64, i64)>,
    ) -> bool {
        fn is_base(expr: &SemanticExpression, base_group: &HashSet<i32>) -> bool {
            matches!(&expr.kind, SemanticExpressionKind::Local { id, .. } if base_group.contains(id))
        }
        match &expr.kind {
            // 动态 alloca：`sp - K`（常数 K > 0）记下方区间；`sp - dynamicSize` 保守放弃。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub") && is_base(left, base_group) => {
                match SemanticConstants::try_int64(right) {
                    Some(sub_const) if sub_const > 0 => {
                        live_ranges.push((-sub_const, 0));
                        true
                    }
                    _ => false,
                }
            }
            // 外层动态 alloca：`(sp - K) - dynamicSize` 占据 (-∞, -K)。
            SemanticExpressionKind::Binary {
                operator,
                left,
                right: _,
            } if matches!(operator.as_ref(), "-" | "sub") => {
                if let SemanticExpressionKind::Binary {
                    operator: inner_op,
                    left: inner_base,
                    right: inner_k,
                } = &left.kind
                    && matches!(inner_op.as_ref(), "-" | "sub")
                    && is_base(inner_base, base_group)
                {
                    match SemanticConstants::try_int64(inner_k) {
                        Some(k) if k > 0 => {
                            live_ranges.push((i64::MIN, -k));
                            true
                        }
                        _ => false,
                    }
                } else {
                    true
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") && is_base(left, base_group) => {
                match SemanticConstants::try_int64(right) {
                    Some(r_off) => {
                        if r_off < 0 {
                            live_ranges.push((r_off, 0));
                        }
                        true
                    }
                    None => false,
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") && is_base(right, base_group) => {
                match SemanticConstants::try_int64(left) {
                    Some(l_off) => {
                        if l_off < 0 {
                            live_ranges.push((l_off, 0));
                        }
                        true
                    }
                    None => false,
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub")
                && arguments.len() >= 2
                && is_base(&arguments[0], base_group) =>
            {
                match SemanticConstants::try_int64(&arguments[1]) {
                    Some(ptr_sub) if ptr_sub > 0 => {
                        live_ranges.push((-ptr_sub, 0));
                        true
                    }
                    _ => false,
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add")
                && arguments.len() >= 2
                && is_base(&arguments[0], base_group) =>
            {
                match SemanticConstants::try_int64(&arguments[1]) {
                    Some(add_off) => {
                        if add_off < 0 {
                            live_ranges.push((add_off, 0));
                        }
                        true
                    }
                    None => false,
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() >= 2
                && is_base(&arguments[0], base_group) =>
            {
                match SemanticConstants::try_int64(&arguments[1]) {
                    Some(load_off) => {
                        if load_off < 0 {
                            let load_width =
                                FrameByteIntervals::conservative_load_width(expr, None, None)
                                    as i64;
                            live_ranges.push((load_off, load_off + load_width));
                        }
                        true
                    }
                    None => false,
                }
            }
            // 仍有待绑定栈实参的调用或未知/间接调用可能消费 pre-index 压栈参数，必须保守保活。
            SemanticExpressionKind::Call { .. } if Self::has_pending_stack_arguments(expr) => false,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "call.unknown" | "call.indirect") =>
            {
                false
            }
            _ => true,
        }
    }

    /// C# `BindStackPassedInstances` (StackArgumentBinding.cs:998)：隐藏 MethodInfo* 落在
    /// 出参区时按那一格的值认这次调用的实例并记成 `UsageInstance`。
    pub fn bind_stack_passed_instances(
        method: SemanticMethod,
        last: bool,
    ) -> StackArgumentBindingResult {
        if !method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| Self::passes_method_on_stack(statement))
        {
            return StackArgumentBindingResult { method, folded: 0 };
        }
        // C# `DisabledStackPassedInstance`：IL2CPP_NO_STACK_PASSED_METHOD_INSTANCE=1。
        let disabled =
            crate::cached_env!("IL2CPP_NO_STACK_PASSED_METHOD_INSTANCE") == Some("1");
        let definitions = SemanticDefinitions::collect(&method);
        let body_sp = FramePointerAddressFolding::body_stack_pointer(&definitions);
        let mut area: Option<OutgoingArea> = None;
        let mut bound: i32 = 0;
        let mut settled: i32 = 0;
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for index in 0..block.statements.len() {
                let statement = &block.statements[index];
                if !Self::passes_method_on_stack(statement) {
                    continue;
                }
                // 出参区只在语句里恰有一次调用时解（C# 懒解同式，CellsBefore 只写缓存）。
                let cells = if Self::calls_in(statement) != 1 {
                    None
                } else {
                    Self::moved_stack_pointer_cells(block, index, &definitions, body_sp).or_else(
                        || {
                            OutgoingArea::cells_before(&method, block, index, &mut area, false)
                                .map(|(cells, _)| cells)
                        },
                    )
                };
                let bound_cell = std::cell::Cell::new(0i32);
                let settled_cell = std::cell::Cell::new(0i32);
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    let SemanticExpressionKind::Call {
                        method: called,
                        receiver,
                        hidden_method_info,
                        runtime_method_stack_offset: Some(offset),
                        usage_instance,
                        ..
                    } = &expression.kind
                    else {
                        return expression;
                    };
                    let rebuild = |usage: Option<MethodKey>| {
                        let mut kind = expression.kind.clone();
                        if let SemanticExpressionKind::Call {
                            usage_instance: slot_usage,
                            hidden_method_info: slot_hidden,
                            runtime_method_stack_offset: slot_offset,
                            ..
                        } = &mut kind
                        {
                            *slot_usage = usage;
                            *slot_hidden = None;
                            *slot_offset = None;
                        }
                        Arc::new(SemanticExpression::new(
                            kind,
                            expression.ty.clone(),
                            expression.evidence.clone(),
                        ))
                    };
                    if !disabled
                        && let Some(called_key) = called
                        && usage_instance.is_none()
                    {
                        let passed = hidden_method_info
                            .as_ref()
                            .map(|hidden| (**hidden).clone())
                            .or_else(|| {
                                cells.as_ref().and_then(|cells| {
                                    cells
                                        .get(offset)
                                        .filter(|cell| cell.width == 8)
                                        .map(|cell| cell.value.clone())
                                })
                            });
                        if let Some(passed) = passed
                            && let Some(found) = Self::passed_usage(
                                &passed,
                                called_key,
                                receiver.as_deref(),
                                &definitions,
                            )
                        {
                            bound_cell.set(bound_cell.get() + 1);
                            return rebuild(Some(found));
                        }
                    }
                    if !last && called.is_some() && usage_instance.is_none() {
                        return expression;
                    }
                    settled_cell.set(settled_cell.get() + 1);
                    rebuild(None)
                });
                bound += bound_cell.get();
                settled += settled_cell.get();
                if next != *statement {
                    let builder = statements.get_or_insert_with(|| block.statements.to_vec());
                    builder[index] = next;
                }
            }
            if let Some(statements) = statements {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if bound + settled == 0 {
            StackArgumentBindingResult { method, folded: 0 }
        } else {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            StackArgumentBindingResult {
                method: AccessPathFolding::with_blocks(&method, blocks),
                folded: bound,
            }
        }
    }

    /// C# `PassesMethodOnStack` (StackArgumentBinding.cs:1087)。
    fn passes_method_on_stack(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|node| {
                matches!(
                    &node.kind,
                    SemanticExpressionKind::Call {
                        runtime_method_stack_offset: Some(_),
                        ..
                    }
                )
            })
    }

    /// C# `PassedUsage` (StackArgumentBinding.cs:1095)。
    fn passed_usage(
        value: &SemanticExpression,
        called: &MethodKey,
        receiver: Option<&SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<MethodKey> {
        let derefed = SemanticDefinitions::deref(&Arc::new(value.clone()), definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            usage_method: Some(spec),
            ..
        } = &derefed.kind
        else {
            return None;
        };
        if !(spec.is_constructed() || spec.declaring_type.is_constructed())
            || SemanticLoweringSession::shared_canonical(spec)
            || SharedGenericUseFolding::method_definition_name(&spec.name)
                != SharedGenericUseFolding::method_definition_name(&called.name)
            || !TypeKey::same_definition(&spec.declaring_type, &called.declaring_type)
        {
            return None;
        }
        let receiver_ok = match receiver {
            Some(receiver_expr) => match &receiver_expr.ty {
                TypeConstraint::ManagedReference {
                    ty: Some(receiver_type),
                    ..
                } => {
                    !TypeKey::same_definition(receiver_type, &spec.declaring_type)
                        || receiver_type.generic_arguments.is_empty()
                        || SharedGenericUseFolding::is_open_type(&receiver_expr.ty)
                        || receiver_type.generic_arguments == spec.declaring_type.generic_arguments
                }
                _ => true,
            },
            None => true,
        };
        receiver_ok.then(|| spec.clone())
    }
}

const STORE_WRITEBACK: &str = "arm64.store_writeback";

/// 出参区的逐格到达定义。C# `OutgoingArea` (StackArgumentBinding.cs:1776)。
pub struct OutgoingArea {
    pub definitions: IndexMap<i32, Arc<SemanticExpression>>,
    pub body_sp: Option<i64>,
    entry: HashMap<i32, HashMap<i64, OutgoingCell>>,
    diverged: bool,
    block_ids: HashSet<i32>,
    method_identity: usize,
}

impl OutgoingArea {
    pub fn new(method: &SemanticMethod) -> Self {
        let definitions = SemanticDefinitions::collect(method);
        let body_sp = FramePointerAddressFolding::body_stack_pointer(&definitions);
        let mut area = OutgoingArea {
            definitions,
            body_sp,
            entry: HashMap::new(),
            diverged: false,
            block_ids: method.blocks.iter().map(|block| block.id).collect(),
            method_identity: method as *const SemanticMethod as usize,
        };
        area.solve(method);
        area
    }

    pub fn infer_single_outgoing_store_width(ty: &TypeConstraint, pointer_size: i32) -> i32 {
        if Self::is_span_value(ty) {
            return pointer_size * 2;
        }
        match ty {
            TypeConstraint::Integer { width, .. } if *width >= 8 => *width / 8,
            TypeConstraint::Float { width, .. } if *width >= 8 => *width / 8,
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => pointer_size,
            _ => 0,
        }
    }

    fn is_span_value(ty: &TypeConstraint) -> bool {
        let key = match ty {
            TypeConstraint::ManagedValue { ty, .. }
            | TypeConstraint::ManagedReference { ty: Some(ty), .. }
            | TypeConstraint::ManagedByRef { ty: Some(ty), .. } => ty,
            _ => return false,
        };
        key.namespace.as_ref() == "System"
            && (matches!(key.name.as_ref(), "Span`1" | "ReadOnlySpan`1")
                || (matches!(key.name.as_ref(), "Span" | "ReadOnlySpan")
                    && key.generic_arguments.len() == 1))
    }

    /// C# `CellsBefore` (StackArgumentBinding.cs:1803)。
    pub fn cells_before(
        method: &SemanticMethod,
        block: &SemanticBlock,
        index: usize,
        cache: &mut Option<OutgoingArea>,
        tail_call: bool,
    ) -> Option<(HashMap<i64, OutgoingCell>, String)> {
        if index >= block.statements.len()
            || StackArgumentBinding::calls_in(&block.statements[index]) != 1
        {
            return None;
        }
        // C# `ReferenceEquals(cache?.Method, method)`：Rust 侧以方法对象地址比较。
        let stale = cache
            .as_ref()
            .is_none_or(|area| area.method_identity != method as *const SemanticMethod as usize);
        if stale {
            *cache = Some(OutgoingArea::new(method));
        }
        let area = cache.as_mut().unwrap();
        let sp = StackArgumentBinding::call_stack_pointer(tail_call, area.body_sp)?;
        let cells = area.before(block, index);
        let relative: HashMap<i64, OutgoingCell> = cells
            .into_iter()
            .filter(|(offset, _)| *offset >= sp)
            .map(|(offset, cell)| (offset - sp, cell))
            .collect();
        let why = format!(
            "sp={sp}{}，调用前出参区有 {} 格{}",
            if tail_call { "（尾调用）" } else { "" },
            relative.len(),
            if area.entry.contains_key(&block.id) {
                String::new()
            } else if area.diverged {
                format!(
                    "（分析在预算内不收敛（{} 块），只算本块里的写）",
                    method.blocks.len()
                )
            } else {
                format!(
                    "（块 {} 入口没有事实（没有已知前驱 / 异常落地点），只算本块里的写）",
                    block.id
                )
            }
        );
        if relative.is_empty() {
            None
        } else {
            Some((relative, why))
        }
    }

    /// C# `CellsBeforeFromPredecessor` (StackArgumentBinding.cs:1851)。
    pub fn cells_before_from_predecessor(
        &mut self,
        method: &SemanticMethod,
        predecessor: &SemanticBlock,
        block: &SemanticBlock,
        index: usize,
        tail_call: bool,
    ) -> Option<HashMap<i64, OutgoingCell>> {
        let pred_entry = self.entry.get(&predecessor.id)?.clone();
        let sp = StackArgumentBinding::call_stack_pointer(tail_call, self.body_sp)?;
        let blocks: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut state = pred_entry;
        if let Some(pred_block) = blocks.get(&predecessor.id) {
            for statement in pred_block.statements.iter() {
                self.transfer(statement, &mut state);
            }
        }
        for position in 0..index.min(block.statements.len()) {
            self.transfer(&block.statements[position], &mut state);
        }
        let relative: HashMap<i64, OutgoingCell> = state
            .into_iter()
            .filter(|(offset, _)| *offset >= sp)
            .map(|(offset, cell)| (offset - sp, cell))
            .collect();
        if relative.is_empty() {
            None
        } else {
            Some(relative)
        }
    }

    fn before(&self, block: &SemanticBlock, index: usize) -> HashMap<i64, OutgoingCell> {
        // 入口没有事实只说明前驱写的不可信；本块里调用之前的写照样确定。
        let mut state = self.entry.get(&block.id).cloned().unwrap_or_default();
        // transfer 需要 &mut self 的 definitions 借用分离：克隆定义表后在本局部转移。
        let me = OutgoingArea {
            definitions: self.definitions.clone(),
            body_sp: self.body_sp,
            entry: HashMap::new(),
            diverged: self.diverged,
            block_ids: self.block_ids.clone(),
            method_identity: self.method_identity,
        };
        for position in 0..index.min(block.statements.len()) {
            let statement = &block.statements[position];
            me.transfer(statement, &mut state);
        }
        state
    }

    fn solve(&mut self, method: &SemanticMethod) {
        let blocks: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        if !blocks.contains_key(&method.entry_block_id) {
            return;
        }
        let cfg = super::semantic_cfg::SemanticCfg::build(method, None);
        self.entry.insert(method.entry_block_id, HashMap::new());
        let mut pending: std::collections::VecDeque<i32> =
            std::collections::VecDeque::from([method.entry_block_id]);
        let mut queued: HashSet<i32> = HashSet::from([method.entry_block_id]);
        let mut budget = (blocks.len() * 32 + 32) as i32;
        while let Some(id) = pending.pop_front() {
            queued.remove(&id);
            budget -= 1;
            if budget < 0 {
                self.entry.clear();
                self.diverged = true;
                return;
            }
            let mut state = self.entry.get(&id).cloned().unwrap_or_default();
            if let Some(block) = blocks.get(&id) {
                for statement in block.statements.iter() {
                    self.transfer(statement, &mut state);
                }
            }
            for successor in cfg
                .successors_of(id, false)
                .iter()
                .copied()
                .collect::<HashSet<i32>>()
            {
                if !blocks.contains_key(&successor) {
                    continue;
                }
                let meet_changed = if let Some(existing) = self.entry.get_mut(&successor) {
                    Self::meet(existing, &state)
                } else {
                    self.entry.insert(successor, state.clone());
                    true
                };
                if meet_changed && queued.insert(successor) {
                    pending.push_back(successor);
                }
            }
            if let Some(block) = blocks.get(&id) {
                for ex_successor in block
                    .exception_successors
                    .iter()
                    .copied()
                    .collect::<HashSet<i32>>()
                {
                    if !blocks.contains_key(&ex_successor) {
                        continue;
                    }
                    if let Some(existing) = self.entry.get_mut(&ex_successor) {
                        if existing.is_empty() {
                            continue;
                        }
                        existing.clear();
                    } else {
                        self.entry.insert(ex_successor, HashMap::new());
                    }
                    if queued.insert(ex_successor) {
                        pending.push_back(ex_successor);
                    }
                }
            }
        }
    }

    /// C# `Meet` (StackArgumentBinding.cs:1988)：existing ∩= incoming。
    fn meet(
        existing: &mut HashMap<i64, OutgoingCell>,
        incoming: &HashMap<i64, OutgoingCell>,
    ) -> bool {
        let mut changed = false;
        let keys: Vec<i64> = existing.keys().copied().collect();
        for offset in keys {
            let keep = incoming.get(&offset).is_some_and(|other| {
                let cell = &existing[&offset];
                other.width == cell.width
                    && (std::ptr::eq(&other.value, &cell.value)
                        || SemanticDefinitions::structurally_equal(
                            &Arc::new(other.value.clone()),
                            &Arc::new(cell.value.clone()),
                        ))
            });
            if !keep {
                existing.remove(&offset);
                changed = true;
            }
        }
        changed
    }

    fn transfer(&self, statement: &SemanticStatement, state: &mut HashMap<i64, OutgoingCell>) {
        if !state.is_empty()
            && SemanticExpressionWalk::roots(statement)
                .iter()
                .any(|root| self.clobbers_outgoing_area(root))
        {
            state.clear();
        } else if !state.is_empty() {
            let is_frame_store = matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { arguments, .. } if arguments.len() >= 2)
                && self.try_frame_store_address(statement).is_some();
            Self::invalidate_mutated_cells(statement, state, is_frame_store);
        }
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return;
        };
        if arguments.len() < 2 {
            return;
        }
        let address_count = if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            2
        } else {
            1
        };
        let mut address = AddressForm::zero();
        for part in &arguments[arguments.len() - address_count..] {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), &self.definitions));
        }
        if !address.is_frame() {
            if address.terms.contains_key(AddressForm::FRAME_ATOM) {
                state.clear();
            }
            return;
        }
        let values = &arguments[..arguments.len() - address_count];
        let lane = if matches!(name.as_ref(), "store.unknown" | "store.compound")
            && *access_width > 0
            && !values.is_empty()
            && *access_width % values.len() as i32 == 0
        {
            access_width / values.len() as i32
        } else {
            0
        };
        if lane == 0 {
            state.clear();
            return;
        }
        let start = address.constant;
        let to_remove: Vec<i64> = state
            .keys()
            .copied()
            .filter(|offset| {
                *offset < start + *access_width as i64
                    && start < offset + state[offset].width as i64
            })
            .collect();
        for offset in to_remove {
            state.remove(&offset);
        }
        for (position, value) in values.iter().enumerate() {
            state.insert(
                start + position as i64 * lane as i64,
                OutgoingCell {
                    value: value.clone(),
                    width: lane,
                },
            );
        }
    }

    fn try_frame_store_address(&self, statement: &SemanticStatement) -> Option<i64> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        let address_count = if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            2
        } else {
            1
        };
        let mut address = AddressForm::zero();
        for part in &arguments[arguments.len() - address_count..] {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), &self.definitions));
        }
        address.is_frame().then_some(address.constant)
    }

    /// C# `InvalidateMutatedCells` (StackArgumentBinding.cs:2093)。
    pub fn invalidate_mutated_cells(
        statement: &SemanticStatement,
        state: &mut HashMap<i64, OutgoingCell>,
        is_known_frame_store: bool,
    ) {
        let mutates_memory = matches!(statement.kind, SemanticStatementKind::MemoryFence { .. })
            || (matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && !is_known_frame_store)
            || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if !matches!(&target.kind, SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }))
            || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.ty, TypeConstraint::ManagedByRef { .. }))
            || SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
            });
        let written_local = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            },
            _ => None,
        };
        let written_param = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Parameter { index, .. } => Some(*index),
                _ => None,
            },
            _ => None,
        };
        let mut by_ref_locals: HashSet<i32> = HashSet::new();
        let mut by_ref_params: HashSet<i32> = HashSet::new();
        fn value_root(expr: &SemanticExpression) -> &SemanticExpression {
            let mut current = expr;
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &current.kind
            {
                current = receiver;
            }
            current
        }
        fn mark_value_root(
            expr: Option<&SemanticExpression>,
            by_ref_locals: &mut HashSet<i32>,
            by_ref_params: &mut HashSet<i32>,
        ) {
            let Some(expr) = expr else {
                return;
            };
            let root = value_root(expr);
            match &root.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(
                        root.ty,
                        TypeConstraint::ManagedValue { .. } | TypeConstraint::Unknown { .. }
                    ) =>
                {
                    by_ref_locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. }
                    if matches!(
                        root.ty,
                        TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedByRef { .. }
                    ) =>
                {
                    by_ref_params.insert(*index);
                }
                _ => {}
            }
        }
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Field { receiver, .. } = &target.kind
        {
            mark_value_root(receiver.as_deref(), &mut by_ref_locals, &mut by_ref_params);
        }
        for node in SemanticExpressionWalk::all_statement(statement) {
            match &node.kind {
                SemanticExpressionKind::AddressOf { target } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        by_ref_locals.insert(*id);
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        by_ref_params.insert(*index);
                    }
                    SemanticExpressionKind::Field { receiver, .. } => {
                        mark_value_root(
                            receiver.as_deref(),
                            &mut by_ref_locals,
                            &mut by_ref_params,
                        );
                    }
                    _ => {}
                },
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver
                        && matches!(
                            receiver.ty,
                            TypeConstraint::ManagedValue { .. }
                                | TypeConstraint::ManagedByRef { .. }
                        )
                    {
                        mark_value_root(Some(receiver), &mut by_ref_locals, &mut by_ref_params);
                    }
                    if !parameter_types.is_empty() {
                        for (index, param_ty) in parameter_types.iter().enumerate() {
                            if index >= arguments.len()
                                || !matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                            {
                                continue;
                            }
                            match &arguments[index].kind {
                                SemanticExpressionKind::Local { id, .. } => {
                                    by_ref_locals.insert(*id);
                                }
                                SemanticExpressionKind::Parameter {
                                    index: param_index, ..
                                } => {
                                    by_ref_params.insert(*param_index);
                                }
                                SemanticExpressionKind::Field { receiver, .. } => {
                                    mark_value_root(
                                        receiver.as_deref(),
                                        &mut by_ref_locals,
                                        &mut by_ref_params,
                                    );
                                }
                                _ => {}
                            }
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() => {
                    for (index, param_ty) in parameter_types.iter().enumerate() {
                        if index >= arguments.len()
                            || !matches!(param_ty, TypeConstraint::ManagedByRef { .. })
                        {
                            continue;
                        }
                        match &arguments[index].kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                by_ref_locals.insert(*id);
                            }
                            SemanticExpressionKind::Parameter {
                                index: param_index, ..
                            } => {
                                by_ref_params.insert(*param_index);
                            }
                            SemanticExpressionKind::Field { receiver, .. } => {
                                mark_value_root(
                                    receiver.as_deref(),
                                    &mut by_ref_locals,
                                    &mut by_ref_params,
                                );
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }
        if !mutates_memory
            && written_local.is_none()
            && written_param.is_none()
            && by_ref_locals.is_empty()
            && by_ref_params.is_empty()
        {
            return;
        }
        let offsets: Vec<i64> = state.keys().copied().collect();
        for offset in offsets {
            let value = state[&offset].value.clone();
            let invalidated = SemanticExpressionWalk::all(Some(&Arc::new(value.clone())))
                .iter()
                .any(|node| match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        Some(*id) == written_local || by_ref_locals.contains(id)
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        Some(*index) == written_param || by_ref_params.contains(index)
                    }
                    SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Dereference { .. } => mutates_memory,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                        mutates_memory && name.starts_with("load.")
                    }
                    _ => false,
                });
            if invalidated {
                state.remove(&offset);
            }
        }
    }

    /// C# `ClobbersOutgoingArea` (StackArgumentBinding.cs:2240)。
    fn clobbers_outgoing_area(&self, expression: &SemanticExpression) -> bool {
        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
            return false;
        }
        let clobbers = match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
                FrameCopyPropagation::may_read_stack_arguments(expression)
                    || Self::call_may_spill_args_to_stack(expression)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "call.memcpy" | "call.memmove" | "call.memset"
            ) && !arguments.is_empty() =>
            {
                AddressForm::of(&Arc::new(arguments[0].clone()), &self.definitions)
                    .terms
                    .contains_key(AddressForm::FRAME_ATOM)
            }
            _ => FrameCopyPropagation::may_read_stack_arguments(expression),
        };
        clobbers
            || SemanticExpressionWalk::children(expression)
                .iter()
                .any(|child| self.clobbers_outgoing_area(child))
    }

    /// C# `CallMaySpillArgsToStack` (StackArgumentBinding.cs:2258)。
    fn call_may_spill_args_to_stack(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            receiver,
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        let count = if parameter_types.is_empty() {
            arguments.len()
        } else {
            parameter_types.len()
        };
        if khymics_frontend::disasm::call_abi::is_arm32() {
            let mut core: i32 = i32::from(receiver.is_some());
            let mut float_words: i32 = 0;
            for index in 0..count {
                let ty: Option<&TypeConstraint> =
                    if !parameter_types.is_empty() && index < parameter_types.len() {
                        Some(&parameter_types[index])
                    } else {
                        arguments.get(index).map(|arg| &arg.ty)
                    };
                match ty {
                    Some(TypeConstraint::Float { width, .. }) => {
                        float_words += if *width >= 64 { 2 } else { 1 };
                    }
                    Some(TypeConstraint::ManagedValue { .. }) => core += 2,
                    Some(TypeConstraint::Integer { width, .. }) => {
                        core += if *width > 32 { 2 } else { 1 };
                    }
                    _ => core += 1,
                }
            }
            return core > 4 || float_words > 16;
        }
        let mut gp: i32 = i32::from(receiver.is_some()) + 1;
        let mut fp: i32 = 0;
        for index in 0..count {
            let ty: Option<&TypeConstraint> =
                if !parameter_types.is_empty() && index < parameter_types.len() {
                    Some(&parameter_types[index])
                } else {
                    arguments.get(index).map(|arg| &arg.ty)
                };
            match ty {
                Some(TypeConstraint::Float { .. }) => fp += 1,
                Some(TypeConstraint::ManagedValue { .. }) => {
                    gp += 2;
                    fp += 4;
                }
                _ => gp += 1,
            }
        }
        gp > 8 || fp > 8
    }
}
