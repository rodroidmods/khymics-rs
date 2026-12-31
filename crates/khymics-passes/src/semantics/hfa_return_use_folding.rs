//! Port of `Khymics.Decompiler/Semantics/HfaReturnUseFolding.cs` (2318 lines).
//!
//! HFA 返回值接到后续使用：调用返回 HFA / 大值类型时，降层只把 x0、v0 记成结果
//! 寄存器，v1..v3 降成「未绑定的 SSA live-in」。这里按降层记号在唯一后继链上
//! 把那些 live-in 接回具体调用的第 k 条 lane，并把两寄存器返回值的窄读收窄。
//!
//! `TryReplaceAlongPath` 家族（CaptureLanesAhead / RewriteLanes / TryRewriteStatement
//! 等深层路径替换）与 `StillReadFromBuffer` 均已移植；ApplyCore 主干、TryProducer、
//! TryLaneZeroClobber、NarrowPairLowHalves、StripStructureReturn 同。
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::aapcs64_models::Aapcs64TypeKind;

use super::register_lanes::{LANE_BYTES, RegisterLanes};
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    AbiLayoutClassifier, IInstanceFieldLookup, is_two_register_aggregate,
};

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

const CLOBBER_PREFIX: &str = "调用破坏了 caller-saved 寄存器";
const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";

struct LaneRewriteState<'a> {
    captured: Option<&'a std::cell::RefCell<HashSet<String>>>,
    only_reasons: Option<&'a HashSet<String>>,
    assigned_locals: Option<&'a HashSet<i32>>,
    producer_call: Option<Arc<SemanticExpression>>,
}

/// C# `record HfaReturnUseFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct HfaReturnUseFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct HfaReturnUseFolding;

impl HfaReturnUseFolding {
    pub fn apply(
        method: SemanticMethod,
        abi: Option<&dyn AbiLayoutClassifier>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HfaReturnUseFoldingResult {
        let Some(abi) = abi else {
            return HfaReturnUseFoldingResult { method, folded: 0 };
        };
        // 方法里被赋过值的局部：降层记号点名的整值局部若不在其中，编号无从比对。
        let assigned_locals: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|statement| match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                },
                _ => None,
            })
            .collect();
        Self::apply_core(method, abi, lookup, &assigned_locals)
    }

    fn apply_core(
        method: SemanticMethod,
        abi: &dyn AbiLayoutClassifier,
        lookup: Option<&dyn IInstanceFieldLookup>,
        assigned_locals: &HashSet<i32>,
    ) -> HfaReturnUseFoldingResult {
        let next_local = Cell::new(Self::next_local_id(&method));
        let mut assignments = Self::single_assignments(&method);
        let definitions = SemanticDefinitions::collect(&method);
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let predecessors = Self::predecessors(&method);
        let mut builders: HashMap<i32, Vec<SemanticStatement>> = HashMap::new();
        let folded = Cell::new(0i32);
        // 接上了后续使用的 sret 调用：槽地址在所有调用都接完之后再决定摘不摘。
        let mut connected_returns: Vec<Arc<SemanticExpression>> = Vec::new();

        for block in &method.blocks {
            if !builders.contains_key(&block.id) {
                builders.insert(block.id, block.statements.to_vec());
            }
            let mut index = 0usize;
            while index < builders[&block.id].len() {
                let statement = builders[&block.id][index].clone();
                let Some((call, mut local)) = Self::try_producer(&statement, abi) else {
                    index += 1;
                    continue;
                };
                if local.is_none() {
                    // AAPCS64 把 HFA 的第 0 个分量放在 v0；紧跟着的「调用破坏了 caller-saved v0」
                    // 占位就是这次返回，接上它（只读第 0 条 lane 时绑定本身就算一次折叠）。
                    let statements_now = builders[&block.id].clone();
                    if let Some((clobber_at, clobbered)) =
                        Self::try_lane_zero_clobber(&statements_now, index + 1, &call.ty, abi)
                    {
                        local = Some(clobbered.clone());
                        builders
                            .get_mut(&block.id)
                            .expect("builder exists")
                            .remove(clobber_at);
                        assignments.insert(clobbered_id(&clobbered), call.clone());
                        folded.set(folded.get() + 1);
                    } else {
                        let new_local = Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Local {
                                id: next_local.get(),
                                preferred_name: None,
                                ssa_identity: 0,
                            },
                            ty: call.ty.clone(),
                            evidence: call.evidence.clone(),
                        });
                        next_local.set(next_local.get() + 1);
                        local = Some(new_local);
                    }
                    let evidence_now = builders[&block.id][index].evidence.clone();
                    builders.get_mut(&block.id).expect("builder exists")[index] =
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: local.clone().expect("checked above"),
                                value: call.clone(),
                            },
                            evidence: evidence_now,
                        };
                }
                let local = local.expect("checked above");
                let connected = Self::try_replace_along_path(
                    &blocks,
                    &predecessors,
                    &mut builders,
                    block.id,
                    index + 1,
                    &call,
                    &local,
                    &assignments,
                    lookup,
                    abi,
                    assigned_locals,
                );
                if connected {
                    folded.set(folded.get() + 1);
                    if Self::structure_return_of(&call).is_some() {
                        connected_returns.push(call.clone());
                    }
                } else if Self::structure_return_of(&call).is_some() {
                    folded.set(folded.get() + 1);
                }
                index += 1;
            }
        }

        // 没接上后续使用时不要摘槽地址；唯一后继链之外还有从缓冲区读的也不摘。
        for call in &connected_returns {
            let buffer = Self::structure_return_of(call).expect("checked above");
            let all_statements: Vec<SemanticStatement> = method
                .blocks
                .iter()
                .flat_map(|block| {
                    builders
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.statements.to_vec())
                })
                .collect();
            if Self::still_read_from_buffer(
                &all_statements,
                &buffer,
                &call.ty,
                &definitions,
                lookup,
            ) {
                continue;
            }
            Self::strip_structure_return(&method, &mut builders, call);
        }

        folded
            .set(folded.get() + Self::narrow_pair_low_halves(&method, &mut builders, abi, lookup));

        if folded.get() == 0 {
            return HfaReturnUseFoldingResult { method, folded: 0 };
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for (block_id, statements) in &builders {
            if let Some(block) = blocks.get(block_id) {
                rewritten.insert(
                    *block_id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements.clone()),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        HfaReturnUseFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded: folded.get(),
        }
    }

    fn structure_return_of(call: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        match &call.kind {
            SemanticExpressionKind::Call {
                structure_return, ..
            } => structure_return.clone(),
            SemanticExpressionKind::RuntimeIntrinsic {
                structure_return, ..
            } => structure_return.clone(),
            _ => None,
        }
    }

    fn try_producer(
        statement: &SemanticStatement,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<(Arc<SemanticExpression>, Option<Arc<SemanticExpression>>)> {
        let (call, local) = match &statement.kind {
            SemanticStatementKind::Expression { value }
                if matches!(&value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                (value.clone(), None)
            }
            SemanticStatementKind::Assign { target, value }
                if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(&value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                (value.clone(), Some(target.clone()))
            }
            _ => return None,
        };
        Self::is_returned_value_type(&call.ty, abi).then_some((call, local))
    }

    fn try_lane_zero_clobber(
        statements: &[SemanticStatement],
        start: usize,
        return_type: &TypeConstraint,
        abi: &dyn AbiLayoutClassifier,
    ) -> Option<(usize, Arc<SemanticExpression>)> {
        if !abi
            .classify(return_type)
            .is_homogeneous_floating_aggregate()
        {
            return None;
        }
        for index in start..statements.len() {
            let SemanticStatementKind::Assign { target, value } = &statements[index].kind else {
                return None;
            };
            let SemanticExpressionKind::Unknown { reason, .. } = &value.kind else {
                return None;
            };
            if !reason.starts_with(CLOBBER_PREFIX) {
                return None;
            }
            if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                && Self::try_vector_lane(reason[CLOBBER_PREFIX.len()..].trim()) == Some(0)
            {
                return Some((index, target.clone()));
            }
        }
        None
    }

    fn try_vector_lane(name: &str) -> Option<i32> {
        if name.len() < 2 || !matches!(name.as_bytes()[0], b'v' | b's' | b'd' | b'q') {
            return None;
        }
        let mut end = 1;
        while end < name.len() && name.as_bytes()[end].is_ascii_digit() {
            end += 1;
        }
        if end <= 1 {
            return None;
        }
        name[1..end].parse().ok()
    }

    #[allow(clippy::too_many_arguments)]
    fn try_replace_along_path(
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Arc<[i32]>>,
        builders: &mut HashMap<i32, Vec<SemanticStatement>>,
        start_block: i32,
        start_index: usize,
        producer_call: &Arc<SemanticExpression>,
        local: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
        abi: &dyn AbiLayoutClassifier,
        assigned_locals: &HashSet<i32>,
    ) -> bool {
        let return_type = producer_call.ty.clone();
        let structure_return = Self::structure_return_of(producer_call);
        let mut current_id = start_block;
        let mut index = start_index;
        let mut seen: HashSet<i32> = HashSet::new();
        let mut replaced = false;
        let captured_set: std::cell::RefCell<HashSet<String>> =
            std::cell::RefCell::new(HashSet::new());
        let capture = LaneRewriteState {
            captured: Some(&captured_set),
            only_reasons: None,
            assigned_locals: Some(assigned_locals),
            producer_call: Some(producer_call.clone()),
        };
        let two_register = Self::is_two_register_return(&return_type, abi);
        let mut stop = false;
        let mut crossed_producer = false;
        let mut pending_result_buffer: Option<Arc<SemanticExpression>> = None;
        while !stop && seen.insert(current_id) {
            let Some(block) = blocks.get(&current_id).cloned() else {
                break;
            };
            {
                let builder = builders
                    .entry(block.id)
                    .or_insert_with(|| block.statements.to_vec());
                while index < builder.len() {
                    // 结果在 sret 缓冲里时，之后一次调用若经 x8 拿到的结果缓冲与它重叠：停。
                    if let Some(buffer) = &structure_return {
                        if let SemanticStatementKind::Assign { target, value } =
                            &builder[index].kind
                            && matches!(&target.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "x8")
                        {
                            pending_result_buffer = Some(value.clone());
                        } else if Self::contains_call(&builder[index]) {
                            let overlaps = match &pending_result_buffer {
                                Some(pending) => Self::overlaps_result_buffer(
                                    pending,
                                    buffer,
                                    &return_type,
                                    assignments,
                                    abi,
                                    lookup,
                                ),
                                None => Self::writes_frame_through_result_register(&builder[index]),
                            };
                            let bound_overlaps =
                                SemanticExpressionWalk::all_statement(&builder[index])
                                    .iter()
                                    .any(|node| {
                                        matches!(&node.kind, SemanticExpressionKind::Call { structure_return: Some(bound), .. }
                                            if !Arc::ptr_eq(bound, buffer)
                                                && Self::overlaps_result_buffer(bound, buffer, &return_type, assignments, abi, lookup))
                                    });
                            if overlaps || bound_overlaps {
                                stop = true;
                                break;
                            }
                            pending_result_buffer = None;
                        }
                    }

                    if let Some(buffer) = &structure_return
                        && Self::writes_result_buffer(
                            &builder[index],
                            buffer,
                            &return_type,
                            assignments,
                            abi,
                            lookup,
                        )
                    {
                        stop = true;
                        break;
                    }

                    if let Some(next) = Self::try_producer(&builder[index], abi) {
                        let (next_call, _) = next;
                        if Self::overwrites_buffer(
                            &next_call,
                            structure_return.as_ref(),
                            &return_type,
                            assignments,
                            abi,
                            lookup,
                        ) {
                            stop = true;
                            break;
                        }
                        if !crossed_producer {
                            let lanes = Self::rewrite_lanes(
                                &builder[index].clone(),
                                &return_type,
                                local,
                                abi,
                                Some(&capture),
                                lookup,
                            );
                            if lanes != builder[index] {
                                builder[index] = lanes;
                                replaced = true;
                            }
                        }
                        crossed_producer = true;
                        index += 1;
                        continue;
                    }

                    if !crossed_producer {
                        let lanes = Self::rewrite_lanes(
                            &builder[index].clone(),
                            &return_type,
                            local,
                            abi,
                            Some(&capture),
                            lookup,
                        );
                        if lanes != builder[index] {
                            builder[index] = lanes;
                            replaced = true;
                        }
                    }

                    if let Some((rewritten, saw_call)) = Self::try_rewrite_statement(
                        &builder[index],
                        &return_type,
                        local,
                        assignments,
                        lookup,
                        abi,
                        structure_return.as_ref(),
                        crossed_producer,
                    ) {
                        builder[index] = rewritten;
                        replaced = true;
                        if saw_call {
                            stop = true;
                            break;
                        }
                    }

                    // 任何调用都会破坏全部 caller-saved 寄存器：两寄存器返回在此停止扫描；
                    // 其余情形只截断 lane 改写（整颗占位构造仍由 TryRewriteStatement 接）。
                    if Self::contains_call(&builder[index]) {
                        if two_register {
                            stop = true;
                            break;
                        }
                        crossed_producer = true;
                    }
                    index += 1;
                }
            }
            if stop {
                break;
            }
            match Self::try_unique_successor(&block, blocks, predecessors) {
                Some(next_id) => {
                    current_id = next_id;
                    index = 0;
                }
                None => break,
            }
        }

        // 唯一后继走不到的分支臂：按完整理由串全局再抓一遍（版本号属于这一次返回）。
        if captured_set.borrow().is_empty() && !replaced {
            Self::capture_lanes_ahead(
                blocks,
                builders,
                start_block,
                start_index,
                &return_type,
                local,
                abi,
                &capture,
                lookup,
            );
            replaced = !captured_set.borrow().is_empty();
        }

        if !captured_set.borrow().is_empty() {
            let captured_snapshot: HashSet<String> = captured_set.borrow().clone();
            let sweep = LaneRewriteState {
                captured: None,
                only_reasons: Some(&captured_snapshot),
                assigned_locals: Some(assigned_locals),
                producer_call: Some(producer_call.clone()),
            };
            for block in blocks.values() {
                let block_id = block.id;
                let count = builders
                    .entry(block_id)
                    .or_insert_with(|| block.statements.to_vec())
                    .len();
                for i in 0..count {
                    let current = builders[&block_id][i].clone();
                    let lanes = Self::rewrite_lanes(
                        &current,
                        &return_type,
                        local,
                        abi,
                        Some(&sweep),
                        lookup,
                    );
                    if lanes != current {
                        builders.get_mut(&block_id).expect("builder exists")[i] = lanes;
                        replaced = true;
                    }
                }
            }
        }

        replaced
    }

    fn capture_lanes_ahead(
        blocks: &IndexMap<i32, SemanticBlock>,
        builders: &mut HashMap<i32, Vec<SemanticStatement>>,
        start_block: i32,
        start_index: usize,
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        abi: &dyn AbiLayoutClassifier,
        capture: &LaneRewriteState,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) {
        // 两寄存器（x1）lane 只活到下一次调用：x1 是任何调用都会破坏的实参寄存器。
        let count =
            super::hfa_value_packing::HfaValuePacking::homogeneous_count(return_type, Some(abi));
        let two_register = count <= 1 && Self::is_two_register_return(return_type, abi);
        let mut pending: Vec<(i32, usize, bool)> = vec![(start_block, start_index, false)];
        let mut visited: HashSet<(i32, bool)> = HashSet::new();
        while let Some((block_id, index, crossed_in)) = pending.pop() {
            if !visited.insert((block_id, crossed_in)) {
                continue;
            }
            let Some(block) = blocks.get(&block_id).cloned() else {
                continue;
            };
            let mut crossed = crossed_in;
            let builder = builders
                .entry(block_id)
                .or_insert_with(|| block.statements.to_vec());
            let mut i = index;
            while i < builder.len() {
                if Self::try_producer(&builder[i], abi).is_some() {
                    if !crossed {
                        let lanes = Self::rewrite_lanes(
                            &builder[i].clone(),
                            return_type,
                            local,
                            abi,
                            Some(capture),
                            lookup,
                        );
                        if lanes != builder[i] {
                            builder[i] = lanes;
                        }
                    }
                    crossed = true;
                    i += 1;
                    continue;
                }
                if !crossed {
                    let lanes = Self::rewrite_lanes(
                        &builder[i].clone(),
                        return_type,
                        local,
                        abi,
                        Some(capture),
                        lookup,
                    );
                    if lanes != builder[i] {
                        builder[i] = lanes;
                    }
                    if Self::contains_call(&builder[i]) {
                        crossed = true;
                    }
                }
                i += 1;
            }
            if crossed {
                continue;
            }
            let _ = two_register;
            for successor in SemanticReachability::successors(&block) {
                pending.push((successor, 0, false));
            }
        }
    }

    fn contains_call(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement).iter().any(|item| {
            matches!(&item.kind, SemanticExpressionKind::Call { .. })
                || matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
        })
    }

    fn rewrite_lanes(
        statement: &SemanticStatement,
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        abi: &dyn AbiLayoutClassifier,
        state: Option<&LaneRewriteState>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticStatement {
        let mut count =
            super::hfa_value_packing::HfaValuePacking::homogeneous_count(return_type, Some(abi));
        let two_register = count <= 1 && Self::is_two_register_return(return_type, abi);
        if count <= 1 && !two_register {
            return statement.clone();
        }
        if two_register {
            count = 2;
        }
        let element = if two_register {
            TypeConstraint::Integer {
                width: 64,
                signedness: khymics_core::ir::Signedness::Unknown,
                evidence: local.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        } else {
            super::hfa_value_packing::HfaValuePacking::element_type(
                return_type,
                Some(abi),
                &local.evidence,
            )
        };
        let changed = Cell::new(false);
        let rewrite_value = |value: &Arc<SemanticExpression>| {
            Self::rewrite_lane_expression(
                value,
                local,
                count,
                &element,
                false,
                &changed,
                state,
                return_type,
                lookup,
            )
        };
        let rewritten = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: rewrite_value(value),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: rewrite_value(value),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(rewrite_value(value)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: rewrite_value(value),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => SemanticStatement {
                kind: SemanticStatementKind::ConditionalBranch {
                    condition: rewrite_value(condition),
                    true_block: *true_block,
                    false_block: *false_block,
                },
                evidence: statement.evidence.clone(),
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
                    arguments: Self::rewrite_lane_list(
                        arguments,
                        local,
                        count,
                        &element,
                        false,
                        &changed,
                        state,
                        return_type,
                        lookup,
                    ),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
            _ => return statement.clone(),
        };
        if changed.get() {
            rewritten
        } else {
            statement.clone()
        }
    }

    fn rewrite_lane_list(
        expressions: &Arc<[SemanticExpression]>,
        local: &Arc<SemanticExpression>,
        count: i32,
        element: &TypeConstraint,
        float_context: bool,
        changed: &Cell<bool>,
        state: Option<&LaneRewriteState>,
        return_type: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, expression) in expressions.iter().enumerate() {
            let next = Self::rewrite_lane_expression(
                &Arc::new(expression.clone()),
                local,
                count,
                element,
                float_context,
                changed,
                state,
                return_type,
                lookup,
            );
            if *next != *expression {
                let builder = builder.get_or_insert_with(|| expressions.to_vec());
                builder[index] = (*next).clone();
            }
        }
        builder
            .map(Arc::from)
            .unwrap_or_else(|| expressions.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn rewrite_lane_expression(
        expression: &Arc<SemanticExpression>,
        local: &Arc<SemanticExpression>,
        count: i32,
        element: &TypeConstraint,
        float_context: bool,
        changed: &Cell<bool>,
        state: Option<&LaneRewriteState>,
        return_type: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind {
            let lane_opt = if matches!(element, TypeConstraint::Integer { .. }) {
                Self::try_general_live_in_lane(expression, count)
            } else {
                Self::try_hfa_live_in_lane(expression, count, float_context)
            };
            if let Some(lane) = lane_opt
                && state.is_none_or(|state| {
                    state
                        .only_reasons
                        .is_none_or(|reasons| reasons.contains(reason.as_ref()))
                })
                && state.is_none_or(|state| {
                    state.producer_call.as_ref().is_none_or(|producer| {
                        super::call_result_register_binding::CallResultRegisterBinding::same_call(
                            expression, producer,
                        )
                    })
                })
                && (super::late_hfa_return_element_folding::LateHfaReturnElementFolding::producer(
                    reason,
                )
                .is_none_or(|killer| {
                    killer == clobbered_id(local)
                        || state.is_some_and(|state| {
                            state
                                .assigned_locals
                                .is_some_and(|assigned| !assigned.contains(&killer))
                        })
                }))
            {
                if let Some(state) = state
                    && state.only_reasons.is_none()
                    && state.captured.is_some()
                    && lane > 0
                    && reason.starts_with(LIVE_IN_PREFIX)
                    && reason.contains('#')
                {
                    state
                        .captured
                        .expect("checked above")
                        .borrow_mut()
                        .insert(reason.to_string());
                }
                changed.set(true);
                if matches!(element, TypeConstraint::Integer { .. }) {
                    // 一整颗 8 字节 lane 正好是一个字段时，源码是字段读。
                    if let Some(field) = Self::try_exact_register_field(
                        return_type,
                        local,
                        lane,
                        lookup,
                        &expression.evidence,
                    ) {
                        return field;
                    }
                    return RegisterLanes::load_lane(local, lane, &expression.evidence);
                }
                return super::hfa_value_packing::HfaValuePacking::compound_part(
                    local,
                    lane,
                    element,
                    &expression.evidence,
                );
            }
        }

        let nested_float = float_context || Self::is_float_context(expression);
        match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::rewrite_lane_expression(
                    left,
                    local,
                    count,
                    element,
                    nested_float,
                    changed,
                    state,
                    return_type,
                    lookup,
                );
                let new_right = Self::rewrite_lane_expression(
                    right,
                    local,
                    count,
                    element,
                    nested_float,
                    changed,
                    state,
                    return_type,
                    lookup,
                );
                if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression.clone()
                } else {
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
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = Self::rewrite_lane_expression(
                    operand,
                    local,
                    count,
                    element,
                    nested_float,
                    changed,
                    state,
                    return_type,
                    lookup,
                );
                if Arc::ptr_eq(&new_operand, operand) {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: operator.clone(),
                            operand: new_operand,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::Call {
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
            } => {
                let new_receiver = receiver.as_ref().map(|value| {
                    Self::rewrite_lane_expression(
                        value,
                        local,
                        count,
                        element,
                        false,
                        changed,
                        state,
                        return_type,
                        lookup,
                    )
                });
                let new_arguments = Self::rewrite_lane_list(
                    arguments,
                    local,
                    count,
                    element,
                    false,
                    changed,
                    state,
                    return_type,
                    lookup,
                );
                let receiver_same = match (&new_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if receiver_same && new_arguments == *arguments {
                    expression.clone()
                } else {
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
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } => {
                let nested = nested_float || name.starts_with("ssa.select");
                let new_arguments = Self::rewrite_lane_list(
                    arguments,
                    local,
                    count,
                    element,
                    nested,
                    changed,
                    state,
                    return_type,
                    lookup,
                );
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: name.clone(),
                            arguments: new_arguments,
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
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = receiver.as_ref().map(|value| {
                    Self::rewrite_lane_expression(
                        value,
                        local,
                        count,
                        element,
                        false,
                        changed,
                        state,
                        return_type,
                        lookup,
                    )
                });
                let receiver_same = match (&new_receiver, receiver) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if receiver_same {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: key.clone(),
                            receiver: new_receiver,
                            is_static: *is_static,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = Self::rewrite_lane_expression(
                    array,
                    local,
                    count,
                    element,
                    false,
                    changed,
                    state,
                    return_type,
                    lookup,
                );
                let new_index = Self::rewrite_lane_expression(
                    index,
                    local,
                    count,
                    element,
                    false,
                    changed,
                    state,
                    return_type,
                    lookup,
                );
                let new_second = second.as_ref().map(|value| {
                    Self::rewrite_lane_expression(
                        value,
                        local,
                        count,
                        element,
                        false,
                        changed,
                        state,
                        return_type,
                        lookup,
                    )
                });
                let second_same = match (&new_second, second) {
                    (None, None) => true,
                    (Some(next), Some(old)) => Arc::ptr_eq(next, old),
                    _ => false,
                };
                if Arc::ptr_eq(&new_array, array) && Arc::ptr_eq(&new_index, index) && second_same {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: new_array,
                            index: new_index,
                            second: new_second,
                            extra_indices: extra_indices.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                collection_items,
            } => {
                let new_arguments = Self::rewrite_lane_list(
                    arguments,
                    local,
                    count,
                    element,
                    false,
                    changed,
                    state,
                    return_type,
                    lookup,
                );
                if new_arguments == *arguments {
                    expression.clone()
                } else {
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: object_type.clone(),
                            arguments: new_arguments,
                            parameter_types: parameter_types.clone(),
                            members: members.clone(),
                            collection_items: collection_items.clone(),
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
            _ => expression.clone(),
        }
    }

    fn is_float_context(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.ty, TypeConstraint::Float { .. })
            || matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. }
                if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f" | "compare.f"))
    }

    fn try_hfa_live_in_lane(
        unknown: &Arc<SemanticExpression>,
        count: i32,
        float_context: bool,
    ) -> Option<i32> {
        let SemanticExpressionKind::Unknown { reason, .. } = &unknown.kind else {
            return None;
        };
        let name: &str = if let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) {
            rest
        } else if let Some(rest) = reason.strip_prefix(CLOBBER_PREFIX) {
            rest.trim_start()
        } else {
            return None;
        };
        let name = match name.find('#') {
            Some(hash) => &name[..hash],
            None => name,
        }
        .trim();
        let lane = Self::try_vector_lane(name)?;
        if lane < 0 || lane >= count {
            return None;
        }
        (lane > 0 || float_context || matches!(&unknown.ty, TypeConstraint::Float { .. }))
            .then_some(lane)
    }

    fn try_general_live_in_lane(unknown: &Arc<SemanticExpression>, count: i32) -> Option<i32> {
        let SemanticExpressionKind::Unknown { reason, .. } = &unknown.kind else {
            return None;
        };
        let name: &str = if let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) {
            rest
        } else if let Some(rest) = reason.strip_prefix(CLOBBER_PREFIX) {
            rest.trim_start()
        } else {
            return None;
        };
        let name = match name.find('#') {
            Some(hash) => &name[..hash],
            None => name,
        }
        .trim();
        if !matches!(name, "x1" | "w1") {
            return None;
        }
        (1 < count).then_some(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_rewrite_statement(
        statement: &SemanticStatement,
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
        abi: &dyn AbiLayoutClassifier,
        structure_return: Option<&Arc<SemanticExpression>>,
        lanes_overwritten: bool,
    ) -> Option<(SemanticStatement, bool)> {
        let value: Option<Arc<SemanticExpression>> = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => Some(value.clone()),
            SemanticStatementKind::Expression { value } => Some(value.clone()),
            SemanticStatementKind::Return { value: Some(value) } => Some(value.clone()),
            _ => None,
        };
        let value = value?;
        let (next, saw_call) = Self::try_rewrite_expression(
            &value,
            return_type,
            local,
            assignments,
            lookup,
            abi,
            structure_return,
            lanes_overwritten,
        )?;
        let rewritten = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: next,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { .. } => SemanticStatement {
                kind: SemanticStatementKind::Expression { value: next },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { .. } => SemanticStatement {
                kind: SemanticStatementKind::Return { value: Some(next) },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        };
        Some((rewritten, saw_call))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_rewrite_expression(
        expression: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
        abi: &dyn AbiLayoutClassifier,
        structure_return: Option<&Arc<SemanticExpression>>,
        lanes_overwritten: bool,
    ) -> Option<(Arc<SemanticExpression>, bool)> {
        match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
                let next = Self::try_replace_argument(
                    expression,
                    return_type,
                    local,
                    assignments,
                    lookup,
                    abi,
                    structure_return,
                    lanes_overwritten,
                )?;
                Some((next, true))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                if let Some(loaded) = Self::try_rewrite_sret_load(
                    expression,
                    return_type,
                    local,
                    structure_return,
                    assignments,
                    abi,
                    lookup,
                ) {
                    return Some((loaded, false));
                }
                let mut new_arguments: Option<Vec<SemanticExpression>> = None;
                for (index, argument) in arguments.iter().enumerate() {
                    match Self::try_rewrite_expression(
                        &Arc::new(argument.clone()),
                        return_type,
                        local,
                        assignments,
                        lookup,
                        abi,
                        structure_return,
                        lanes_overwritten,
                    ) {
                        Some((argument_rewritten, _nested_saw_call)) => {
                            let builder = new_arguments.get_or_insert_with(|| arguments.to_vec());
                            builder[index] = (*argument_rewritten).clone();
                            // C# 在第一个改成功的实参处即返回（sawCall = true）。
                            let mut kind = expression.kind.clone();
                            if let SemanticExpressionKind::RuntimeIntrinsic {
                                arguments: args,
                                ..
                            } = &mut kind
                            {
                                *args = Arc::from(builder.clone());
                            }
                            return Some((
                                Arc::new(SemanticExpression {
                                    kind,
                                    ty: expression.ty.clone(),
                                    evidence: expression.evidence.clone(),
                                }),
                                true,
                            ));
                        }
                        None => continue,
                    }
                }
                let _ = name;
                None
            }
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_replace_argument(
        call: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
        abi: &dyn AbiLayoutClassifier,
        structure_return: Option<&Arc<SemanticExpression>>,
        lanes_overwritten: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver,
            arguments,
            dispatch,
            parameter_types,
            structure_return: call_structure_return,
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
            return None;
        };
        let declared: &[TypeConstraint] = parameter_types;
        let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
        let mut changed = false;

        if Self::try_replace_field_sequence(
            &mut new_arguments,
            declared,
            return_type,
            local,
            assignments,
            lookup,
            abi,
            structure_return,
        ) {
            changed = true;
        }
        if Self::try_move_returned_value_to_earlier_slot(
            &mut new_arguments,
            declared,
            return_type,
            local,
            assignments,
        ) {
            changed = true;
        }

        for argument_index in 0..new_arguments.len() {
            let parameter: Option<&TypeConstraint> = declared.get(argument_index);
            let argument = new_arguments[argument_index].clone();
            if let Some(field) = Self::try_field_use(
                &Arc::new(argument.clone()),
                parameter,
                return_type,
                local,
                lookup,
            ) {
                new_arguments[argument_index] = (*field).clone();
                changed = true;
                continue;
            }
            // 有一格记着是别的调用返回值的元素：不是这次返回值的占位。
            if let SemanticExpressionKind::NewObject {
                arguments: components,
                ..
            } = &argument.kind
                && Self::same_value_type(&argument.ty, return_type)
                && components.iter().any(|component| {
                    Self::is_lane_of_another_call(&Arc::new(component.clone()), local, assignments)
                })
            {
                continue;
            }
            if let SemanticExpressionKind::NewObject { .. } = &argument.kind
                && Self::same_value_type(&argument.ty, return_type)
                && Self::is_reconstructed_returned_hfa(
                    &Arc::new(argument.clone()),
                    return_type,
                    local,
                    assignments,
                    abi,
                )
            {
                new_arguments[argument_index] = (**local).clone();
                changed = true;
                continue;
            }
            // live-in / clobber 局部不是源码里的分量。整颗占位构造应换成返回值（或插入标量 lane）。
            if !lanes_overwritten
                && let SemanticExpressionKind::NewObject {
                    arguments: components,
                    ..
                } = &argument.kind
                && Self::same_value_type(&argument.ty, return_type)
                && components.iter().any(|component| {
                    !Self::is_placeholder(&Arc::new(component.clone()), assignments)
                })
                && let Some(mixed) =
                    super::hfa_value_packing::HfaValuePacking::try_insert_scalar_lanes(
                        local,
                        components,
                        return_type,
                        Some(abi),
                        &argument.evidence,
                        false,
                    )
            {
                new_arguments[argument_index] = (*mixed).clone();
                changed = true;
                continue;
            }
            if matches!(&argument.kind, SemanticExpressionKind::NewObject { arguments: components, .. }
                if Self::same_value_type(&argument.ty, return_type)
                    && components.iter().any(|component| !Self::is_placeholder(&Arc::new(component.clone()), assignments)))
            {
                continue;
            }
            // ABI 明确说是寄存器返回（≤16 字节）才不是 sret；量不出时照旧按可能是 sret 处理。
            let sret = structure_return.is_some()
                || abi
                    .try_classify_value_type_return(return_type)
                    .is_none_or(|returned| {
                        returned.kind == Aapcs64TypeKind::Aggregate && returned.size > 16
                    });
            if !Self::is_eligible_return_use(
                &Arc::new(argument.clone()),
                parameter,
                return_type,
                assignments,
                structure_return,
                sret,
            ) {
                continue;
            }
            if Self::same_local_already_used(
                &new_arguments,
                argument_index,
                local,
                declared,
                return_type,
            ) {
                continue;
            }
            new_arguments[argument_index] = (**local).clone();
            changed = true;
        }

        if !changed {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.clone(),
                arguments: Arc::from(new_arguments),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: call_structure_return.clone(),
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
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn try_replace_field_sequence(
        arguments: &mut Vec<SemanticExpression>,
        declared: &[TypeConstraint],
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        assignments: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
        abi: &dyn AbiLayoutClassifier,
        structure_return: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        if abi
            .classify(return_type)
            .is_homogeneous_floating_aggregate()
        {
            return false;
        }
        let Some(lookup) = lookup else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = return_type else {
            return false;
        };
        // NOTE(port): C# 经 IValueTypePartLookup 按布局索引取字段；Rust 侧无向下转型，
        // 用 value_type_instance_fields 的布局序等价（同一批字段、同一顺序）。
        let Some(fields) = Self::try_layout_fields(owner, lookup) else {
            return false;
        };
        if fields.is_empty() || arguments.len() < fields.len() {
            return false;
        }
        if !declared.is_empty() {
            if declared.len() < fields.len() {
                return false;
            }
            for (index, field) in fields.iter().enumerate() {
                if !Self::compatible_field_type(&field.ty, &declared[index]) {
                    return false;
                }
            }
        }
        for (index, field) in fields.iter().enumerate() {
            if !Self::is_field_sequence_argument(&arguments[index], assignments, structure_return) {
                return false;
            }
            arguments[index] = SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(local.clone()),
                    is_static: false,
                },
                ty: field.ty.clone(),
                evidence: arguments[index].evidence.clone(),
            };
        }
        true
    }

    fn try_layout_fields(
        owner: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Vec<super::semantic_resolvers::InstanceFieldBinding>> {
        let fields = lookup.value_type_instance_fields(owner, None)?;
        if fields.is_empty() {
            return None;
        }
        Some(
            fields
                .iter()
                .map(|field| super::semantic_resolvers::InstanceFieldBinding {
                    key: field.key.clone(),
                    ty: field.ty.clone(),
                })
                .collect(),
        )
    }

    fn is_field_sequence_argument(
        argument: &SemanticExpression,
        assignments: &Definitions,
        structure_return: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        if matches!(&argument.kind, SemanticExpressionKind::Field { .. }) {
            return false;
        }
        if Self::is_placeholder(&Arc::new(argument.clone()), assignments)
            || Self::is_direct_placeholder(&Arc::new(argument.clone()))
            || matches!(&argument.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
        {
            return true;
        }
        let Some(structure_return) = structure_return else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &argument.kind else {
            return false;
        };
        if arguments.is_empty() {
            return false;
        }
        Self::same_address_root(
            &SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), assignments),
            &SemanticDefinitions::deref(structure_return, assignments),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn try_rewrite_sret_load(
        intrinsic: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        structure_return: Option<&Arc<SemanticExpression>>,
        assignments: &Definitions,
        abi: &dyn AbiLayoutClassifier,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &intrinsic.kind
        else {
            return None;
        };
        let Some(structure_return) = structure_return else {
            return None;
        };
        if !matches!(
            name.as_ref(),
            "load.unknown" | "load.compound" | "load.compound_part"
        ) || arguments.is_empty()
        {
            return None;
        }
        let (slot_root, slot_offset) = Self::try_flatten_address(structure_return, assignments);
        let (mut load_root, mut load_offset, read_width) =
            Self::try_read_location(intrinsic, assignments)?;
        if !Self::same_address_root(&slot_root, &load_root) {
            return None;
        }
        let _ = &mut load_root;
        if name.as_ref() != "load.compound_part" && arguments.len() >= 2 {
            load_offset += super::semantic_constants::SemanticConstants::try_int64(&arguments[1])?;
        }
        let relative = load_offset - slot_offset;
        if relative < 0 || relative >= Self::slot_span(return_type, abi, lookup) {
            return None;
        }
        if name.as_ref() == "load.compound_part" {
            let part = if arguments.len() >= 2 {
                arguments[1].clone()
            } else {
                SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: khymics_core::ir::ConstValue::I64(0),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: khymics_core::ir::Signedness::Signed,
                        evidence: intrinsic.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: intrinsic.evidence.clone(),
                }
            };
            let aggregate: Arc<SemanticExpression> = if relative == 0 {
                local.clone()
            } else {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: Arc::from(super::load_unknown_trace::LoadUnknownTrace::name(
                            "HfaReturnUseFolding",
                        )),
                        arguments: Arc::from(vec![
                            (**local).clone(),
                            SemanticExpression {
                                kind: SemanticExpressionKind::Constant {
                                    value: khymics_core::ir::ConstValue::I64(relative),
                                    written_to_register: false,
                                },
                                ty: TypeConstraint::Integer {
                                    width: 64,
                                    signedness: khymics_core::ir::Signedness::Signed,
                                    evidence: intrinsic.evidence.clone(),
                                    is_character: false,
                                    is_zero_literal: false,
                                },
                                evidence: intrinsic.evidence.clone(),
                            },
                        ]),
                        access: None,
                        is_slot_address: false,
                        access_width: read_width,
                        structure_return: None,
                        calls_resolved_method: false,
                        float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                        argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                        usage_method: None,
                        usage_field: None,
                    },
                    ty: arguments[0].ty.clone(),
                    evidence: intrinsic.evidence.clone(),
                })
            };
            let mut kind = intrinsic.kind.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic {
                arguments: args, ..
            } = &mut kind
            {
                *args = Arc::from(vec![(*aggregate).clone(), part]);
            }
            return Some(Arc::new(SemanticExpression {
                kind,
                ty: intrinsic.ty.clone(),
                evidence: intrinsic.evidence.clone(),
            }));
        }
        if relative == 0
            && name.as_ref() == "load.compound"
            && Self::same_value_type(&intrinsic.ty, return_type)
        {
            return Some(local.clone());
        }
        let mut kind = intrinsic.kind.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments: args,
            access,
            ..
        } = &mut kind
        {
            *args = Arc::from(vec![
                (**local).clone(),
                SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: khymics_core::ir::ConstValue::I64(relative),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 64,
                        signedness: khymics_core::ir::Signedness::Signed,
                        evidence: intrinsic.evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: intrinsic.evidence.clone(),
                },
            ]);
            *access = None;
        }
        let _ = access_width;
        Some(Arc::new(SemanticExpression {
            kind,
            ty: intrinsic.ty.clone(),
            evidence: intrinsic.evidence.clone(),
        }))
    }

    fn try_read_location(
        intrinsic: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Option<(SemanticExpression, i64, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part" {
            let (root, offset) =
                Self::try_flatten_address(&Arc::new(arguments[0].clone()), assignments);
            return Some((root, offset, 0));
        }
        let mut aggregate = Arc::new(arguments[0].clone());
        for _depth in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &aggregate.kind else {
                break;
            };
            let Some(defined) = assignments.get(id) else {
                break;
            };
            aggregate = (*defined).clone();
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: load_name,
            arguments: load_args,
            access_width: load_width,
            ..
        } = &aggregate.kind
            && matches!(load_name.as_ref(), "load.unknown" | "load.compound")
            && !load_args.is_empty()
        {
            let mut displacement: i64 = 0;
            if load_args.len() >= 2 {
                displacement =
                    super::semantic_constants::SemanticConstants::try_int64(&load_args[1])?;
            }
            let (root, offset) =
                Self::try_flatten_address(&Arc::new(load_args[0].clone()), assignments);
            return Some((root, offset + displacement, *load_width));
        }
        let (root, offset) =
            Self::try_flatten_address(&Arc::new(arguments[0].clone()), assignments);
        Some((root, offset, 0))
    }

    fn writes_frame_through_result_register(statement: &SemanticStatement) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expression| {
                (matches!(&expression.kind, SemanticExpressionKind::Call { .. })
                    || matches!(
                        &expression.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { .. }
                    ))
                    && expression
                        .evidence
                        .items()
                        .iter()
                        .any(|note| note.rule_id.as_ref() == "abi.sret-frame")
            })
    }

    fn writes_result_buffer(
        statement: &SemanticStatement,
        structure_return: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
        assignments: &Definitions,
        _abi: &dyn AbiLayoutClassifier,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let (address, displacement): (Option<SemanticExpression>, i64) = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "store.unknown" | "store.compound")
                && arguments.len() >= 3 =>
            {
                match super::semantic_constants::SemanticConstants::try_int64(
                    &arguments[arguments.len() - 1],
                ) {
                    Some(offset) => (Some(arguments[arguments.len() - 2].clone()), offset),
                    None => (None, 0),
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "store.unknown" | "store.compound")
                && arguments.len() >= 2 =>
            {
                (Some(arguments[arguments.len() - 1].clone()), 0)
            }
            SemanticStatementKind::Expression { value }
                if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if matches!(name.as_ref(), "call.memcpy" | "call.memmove") && arguments.len() >= 3) =>
            {
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind {
                    (Some(arguments[0].clone()), 0)
                } else {
                    (None, 0)
                }
            }
            _ => (None, 0),
        };
        let Some(address) = address else {
            return false;
        };
        let Some(lookup) = lookup else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: key, .. } = return_type else {
            return false;
        };
        let Some(size) = lookup.unboxed_instance_size(key, None) else {
            return false;
        };
        let (written_root, written_offset) =
            super::frame_addresses::FrameAddresses::try_flatten(&address, assignments, None, false);
        let (buffer_root, buffer_offset) = super::frame_addresses::FrameAddresses::try_flatten(
            structure_return,
            assignments,
            None,
            false,
        );
        if !super::frame_addresses::FrameAddresses::same_root(&written_root, &buffer_root) {
            return false;
        }
        let at = written_offset + displacement;
        at >= buffer_offset && at < buffer_offset + size as i64
    }

    fn overlaps_result_buffer(
        result_buffer: &Arc<SemanticExpression>,
        structure_return: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
        assignments: &Definitions,
        abi: &dyn AbiLayoutClassifier,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let (root, start) = Self::try_flatten_address(structure_return, assignments);
        let (other_root, other_start) = Self::try_flatten_address(result_buffer, assignments);
        Self::same_address_root(&root, &other_root)
            && other_start < start + Self::slot_span(return_type, abi, lookup)
            && start <= other_start
    }

    fn overwrites_buffer(
        next_call: &Arc<SemanticExpression>,
        structure_return: Option<&Arc<SemanticExpression>>,
        return_type: &TypeConstraint,
        assignments: &Definitions,
        abi: &dyn AbiLayoutClassifier,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let Some(structure_return) = structure_return else {
            return false;
        };
        let Some(other) = Self::structure_return_of(next_call) else {
            return false;
        };
        let (root, start) = Self::try_flatten_address(structure_return, assignments);
        let (other_root, other_start) = Self::try_flatten_address(&other, assignments);
        Self::same_address_root(&root, &other_root)
            && other_start < start + Self::slot_span(return_type, abi, lookup)
            && start < other_start + Self::slot_span(&next_call.ty, abi, lookup)
    }

    fn slot_span(
        ty: &TypeConstraint,
        abi: &dyn AbiLayoutClassifier,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> i64 {
        if let Some(accepted) = abi.try_classify_value_type_return(ty)
            && accepted.kind == Aapcs64TypeKind::Aggregate
            && accepted.size > 16
        {
            return accepted.size as i64;
        }
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && let Some(measured) =
                lookup.and_then(|lookup| lookup.unboxed_instance_size(key, None))
            && measured > 0
        {
            return measured as i64;
        }
        let layout = abi.classify(ty);
        if layout.kind == Aapcs64TypeKind::Aggregate && layout.size > 16 {
            layout.size as i64
        } else {
            256
        }
    }

    fn try_flatten_address(
        expression: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> (SemanticExpression, i64) {
        super::frame_addresses::FrameAddresses::try_flatten(expression, assignments, None, true)
    }

    fn same_address_root(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        super::frame_addresses::FrameAddresses::same_root(left, right)
    }

    fn try_field_use(
        argument: &Arc<SemanticExpression>,
        declared: Option<&TypeConstraint>,
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        let declared = declared?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = return_type else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &argument.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.len() < 2 {
            return None;
        }
        let offset = super::semantic_constants::SemanticConstants::try_int64(&arguments[1])?;
        let binding = Self::unique_field_of_type(owner, declared, lookup, offset)?;
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: binding.key.clone(),
                receiver: Some(local.clone()),
                is_static: false,
            },
            ty: binding.ty.clone(),
            evidence: argument.evidence.clone(),
        }))
    }

    fn unique_field_of_type(
        owner: &TypeKey,
        declared: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        offset: i64,
    ) -> Option<super::semantic_resolvers::InstanceFieldBinding> {
        if let Some(at_offset) = lookup.find_instance_field(owner, offset, None)
            && Self::compatible_field_type(&at_offset.ty, declared)
        {
            return Some(at_offset);
        }
        let mut unique: Option<super::semantic_resolvers::InstanceFieldBinding> = None;
        for index in 0..24 {
            let Some(candidate) =
                lookup.find_instance_field(owner, index * LANE_BYTES as i64, None)
            else {
                break;
            };
            if !Self::compatible_field_type(&candidate.ty, declared) {
                continue;
            }
            if unique.is_some() {
                return None;
            }
            unique = Some(candidate);
        }
        unique
    }

    fn compatible_field_type(field: &TypeConstraint, declared: &TypeConstraint) -> bool {
        Self::same_value_type(field, declared)
            || matches!(&field, TypeConstraint::ManagedReference { ty: Some(left), .. } if matches!(&declared, TypeConstraint::ManagedReference { ty: Some(right), .. } if TypeKey::same_definition(left, right)))
    }

    fn is_eligible_return_use(
        argument: &Arc<SemanticExpression>,
        declared: Option<&TypeConstraint>,
        return_type: &TypeConstraint,
        assignments: &Definitions,
        structure_return: Option<&Arc<SemanticExpression>>,
        sret: bool,
    ) -> bool {
        let Some(declared) = declared else {
            return Self::is_constructed_placeholder(argument, return_type, assignments)
                || (Self::same_value_type(&argument.ty, return_type)
                    && Self::is_placeholder(argument, assignments));
        };
        if !Self::same_value_type(declared, return_type) {
            return false;
        }
        if Self::is_placeholder(argument, assignments)
            || Self::is_constructed_placeholder(argument, return_type, assignments)
        {
            return true;
        }
        sret && !Self::already_typed_as(argument, return_type)
            && Self::is_stale_slot(argument, assignments, structure_return)
    }

    fn is_stale_slot(
        argument: &Arc<SemanticExpression>,
        assignments: &Definitions,
        structure_return: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        if let Some((slot, slot_offset)) = Self::is_frame_slot_address(argument, assignments)
            && let Some(structure_return) = structure_return
        {
            let (buffer_root, buffer_offset) =
                Self::try_flatten_address(structure_return, assignments);
            if Self::is_frame_slot_address(structure_return, assignments).is_some() {
                return Self::same_address_root(&slot, &buffer_root)
                    && slot_offset == buffer_offset;
            }
        }
        let value: Arc<SemanticExpression> =
            if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                assignments
                    .get(id)
                    .cloned()
                    .unwrap_or_else(|| argument.clone())
            } else {
                argument.clone()
            };
        match &value.kind {
            SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Unknown { .. }
            | SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("load.") && !arguments.is_empty() => Self::reads_buffer(
                &Arc::new(arguments[0].clone()),
                assignments,
                structure_return,
            ),
            SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::RuntimeIntrinsic { .. } => false,
            _ => true,
        }
    }

    fn is_frame_slot_address(
        argument: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> Option<(SemanticExpression, i64)> {
        if matches!(
            &argument.ty,
            TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedReference { .. }
        ) {
            return None;
        }
        let (root, offset) = Self::try_flatten_address(argument, assignments);
        let SemanticExpressionKind::Local {
            id, preferred_name, ..
        } = &root.kind
        else {
            return None;
        };
        let is_sp = preferred_name
            .as_ref()
            .is_some_and(|name| name.as_ref() == "sp");
        let is_lost = assignments.get(id).is_some_and(|defined| {
            super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(
                defined,
            )
        });
        (is_sp || is_lost).then_some((root, offset))
    }

    fn reads_buffer(
        address_in: &Arc<SemanticExpression>,
        assignments: &Definitions,
        structure_return: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        let Some(structure_return) = structure_return else {
            return false;
        };
        let mut address = address_in.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &address.kind
            && matches!(name.as_ref(), "load.compound" | "load.unknown")
            && !arguments.is_empty()
        {
            address = Arc::new(arguments[0].clone());
        }
        let (root, _offset) = Self::try_flatten_address(&address, assignments);
        let (buffer, _buffer_offset) = Self::try_flatten_address(structure_return, assignments);
        Self::same_address_root(&root, &buffer)
    }

    fn is_reconstructed_returned_hfa(
        created: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        assignments: &Definitions,
        abi: &dyn AbiLayoutClassifier,
    ) -> bool {
        let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
            return false;
        };
        let count =
            super::hfa_value_packing::HfaValuePacking::homogeneous_count(return_type, Some(abi));
        if count <= 1 || arguments.is_empty() || arguments.len() != count as usize {
            return false;
        }
        let mut saw_own_lane = false;
        for (index, lane) in arguments.iter().enumerate() {
            let lane_arc = Arc::new(lane.clone());
            if Self::is_own_returned_lane(&lane_arc, local, index as i32) {
                saw_own_lane = true;
                continue;
            }
            if Self::is_placeholder(&lane_arc, assignments)
                || Self::is_hfa_lane_clobber(&lane_arc, index as i32)
            {
                continue;
            }
            return false;
        }
        saw_own_lane
    }

    fn is_lane_of_another_call(
        lane: &Arc<SemanticExpression>,
        local: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> bool {
        let defined = if let SemanticExpressionKind::Local { id, .. } = &lane.kind {
            assignments.get(id).cloned().unwrap_or_else(|| lane.clone())
        } else {
            lane.clone()
        };
        let SemanticExpressionKind::Unknown { reason, .. } = &defined.kind else {
            return false;
        };
        super::late_hfa_return_element_folding::LateHfaReturnElementFolding::producer(reason)
            .is_some_and(|producer| producer != clobbered_id(local))
    }

    fn is_own_returned_lane(
        lane: &Arc<SemanticExpression>,
        local: &Arc<SemanticExpression>,
        index: i32,
    ) -> bool {
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &lane.kind
            && matches!(&receiver.kind, SemanticExpressionKind::Local { id, .. } if *id == clobbered_id(local))
        {
            return true;
        }
        matches!(&lane.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.compound_part"
                && arguments.len() >= 2
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == clobbered_id(local))
                && super::semantic_constants::SemanticConstants::try_int64(&arguments[1]) == Some(index as i64))
    }

    fn is_hfa_lane_clobber(lane: &Arc<SemanticExpression>, index: i32) -> bool {
        let SemanticExpressionKind::Unknown { .. } = &lane.kind else {
            return false;
        };
        Self::try_hfa_live_in_lane(lane, index + 1, true) == Some(index)
    }

    fn is_constructed_placeholder(
        argument: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
        assignments: &Definitions,
    ) -> bool {
        matches!(&argument.kind, SemanticExpressionKind::NewObject { arguments, .. }
            if Self::same_value_type(&argument.ty, return_type)
                && !arguments.is_empty()
                && arguments.iter().all(|component| Self::is_placeholder(&Arc::new(component.clone()), assignments)))
    }

    fn already_typed_as(argument: &Arc<SemanticExpression>, return_type: &TypeConstraint) -> bool {
        Self::same_value_type(&argument.ty, return_type)
            && !matches!(&argument.kind, SemanticExpressionKind::Unknown { .. })
            && !matches!(&argument.kind, SemanticExpressionKind::Constant { .. })
            && !matches!(&argument.kind, SemanticExpressionKind::NewObject { .. })
    }

    fn same_value_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        matches!((left, right), (
            TypeConstraint::ManagedValue { ty: left_key, .. },
            TypeConstraint::ManagedValue { ty: right_key, .. },
        ) if TypeKey::same_definition(left_key, right_key))
    }

    fn try_move_returned_value_to_earlier_slot(
        arguments: &mut Vec<SemanticExpression>,
        declared: &[TypeConstraint],
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        assignments: &Definitions,
    ) -> bool {
        let mut later: Option<usize> = None;
        for index in (0..arguments.len()).rev() {
            if Self::is_same_type_slot(&arguments[index], declared.get(index), return_type)
                && Self::is_same_local(&arguments[index], local)
            {
                later = Some(index);
                break;
            }
        }
        let Some(later) = later else {
            return false;
        };
        for index in 0..later {
            if !Self::is_same_type_slot(&arguments[index], declared.get(index), return_type)
                || !Self::is_placeholder_use(
                    &Arc::new(arguments[index].clone()),
                    return_type,
                    assignments,
                )
            {
                continue;
            }
            let displaced = arguments[index].clone();
            arguments[index] = (**local).clone();
            arguments[later] = displaced;
            return true;
        }
        false
    }

    fn same_local_already_used(
        arguments: &[SemanticExpression],
        current: usize,
        local: &Arc<SemanticExpression>,
        declared: &[TypeConstraint],
        return_type: &TypeConstraint,
    ) -> bool {
        arguments.iter().enumerate().any(|(index, argument)| {
            index != current
                && Self::is_same_type_slot(argument, declared.get(index), return_type)
                && Self::is_same_local(argument, local)
        })
    }

    fn is_same_type_slot(
        argument: &SemanticExpression,
        declared: Option<&TypeConstraint>,
        return_type: &TypeConstraint,
    ) -> bool {
        Self::same_value_type(&argument.ty, return_type)
            || declared.is_some_and(|declared| Self::same_value_type(declared, return_type))
    }

    fn is_same_local(expression: &SemanticExpression, local: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if *id == clobbered_id(local))
    }

    fn is_placeholder_use(
        argument: &Arc<SemanticExpression>,
        return_type: &TypeConstraint,
        assignments: &Definitions,
    ) -> bool {
        Self::is_placeholder(argument, assignments)
            || Self::is_constructed_placeholder(argument, return_type, assignments)
    }

    fn is_placeholder(expression: &Arc<SemanticExpression>, assignments: &Definitions) -> bool {
        if Self::is_direct_placeholder(expression) {
            return true;
        }
        let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
            return false;
        };
        if let Some(value) = assignments.get(id) {
            return Self::is_direct_placeholder(value);
        }
        // 没有定义的未知类型局部：SSA live-in / 被杀掉的 SIMD 寄存器，不是源码里的变量。
        matches!(&expression.ty, TypeConstraint::Unknown { .. })
    }

    fn is_direct_placeholder(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { value, .. } => {
                if matches!(&expression.ty, TypeConstraint::Float { .. }) {
                    return false;
                }
                match value {
                    khymics_core::ir::ConstValue::F32(v) => *v == 0.0,
                    khymics_core::ir::ConstValue::F64(v) => *v == 0.0,
                    khymics_core::ir::ConstValue::I32(v) => *v == 0,
                    khymics_core::ir::ConstValue::I64(v) => *v == 0,
                    khymics_core::ir::ConstValue::U32(v) => *v == 0,
                    khymics_core::ir::ConstValue::U64(v) => *v == 0,
                    khymics_core::ir::ConstValue::I16(v) => *v == 0,
                    khymics_core::ir::ConstValue::U16(v) => *v == 0,
                    khymics_core::ir::ConstValue::I8(v) => *v == 0,
                    khymics_core::ir::ConstValue::U8(v) => *v == 0,
                    _ => false,
                }
            }
            SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::NewObject { arguments, .. } => {
                !arguments.is_empty()
                    && !arguments
                        .iter()
                        .any(|component| matches!(&component.ty, TypeConstraint::Float { .. }))
                    && arguments.iter().all(|component| {
                        super::hfa_value_packing::HfaValuePacking::is_placeholder_component(
                            component,
                        )
                    })
            }
            _ => false,
        }
    }

    /// 方法里还有栈上的读从 sret 缓冲区 [缓冲区, 缓冲区 + 返回类型体积) 里开始：
    /// 普通读，或经地址整块交出去的读（memcpy / memmove 的源、按地址交给调用的实参）。
    /// C# `StillReadFromBuffer` (HfaReturnUseFolding.cs:2223-2282)。
    /// 依赖的 `FramePointerAddressFolding.TryFrameOffset` 已由 F2 文件落地（lead 接线）。
    fn still_read_from_buffer(
        statements: &[SemanticStatement],
        buffer: &Arc<SemanticExpression>,
        returned: &TypeConstraint,
        definitions: &Definitions,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let TypeConstraint::ManagedValue { ty: type_key, .. } = returned else {
            return false;
        };
        let Some(size) = lookup.and_then(|l| l.unboxed_instance_size(type_key, None)) else {
            return false;
        };
        if size <= 0 {
            return false;
        }
        let size = i64::from(size);
        let Some(from) =
            super::frame_pointer_address_folding::FramePointerAddressFolding::try_frame_offset(
                buffer,
                definitions,
            )
        else {
            return false;
        };

        let walked: Vec<Arc<SemanticExpression>> = statements
            .iter()
            .flat_map(SemanticExpressionWalk::all_statement)
            .collect();
        for handed in &walked {
            // C# 的 arguments switch：memcpy/memmove 只看源；其余 call.* 看全部实参
            // （memset 除外）；Call 看 receiver（若有）+ 实参。
            let mut arguments: Vec<&SemanticExpression> = Vec::new();
            let mut source_only: Option<&SemanticExpression> = None;
            match &handed.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments: args,
                    ..
                } if matches!(name.as_ref(), "call.memcpy" | "call.memmove") => {
                    source_only = args.get(1);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments: args,
                    ..
                } if name.starts_with("call.") && name.as_ref() != "call.memset" => {
                    arguments = args.iter().collect();
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments: args,
                    ..
                } => {
                    if let Some(receiver) = receiver {
                        arguments.push(receiver);
                    }
                    arguments.extend(args.iter());
                }
                _ => {}
            }
            if let Some(source) = source_only {
                arguments.push(source);
            }
            for argument in arguments {
                if let Some(at) =
                    super::frame_pointer_address_folding::FramePointerAddressFolding::try_frame_offset(
                        argument,
                        definitions,
                    ) && at >= from
                    && at < from + size
                {
                    return true;
                }
            }
        }

        for load in walked
            .iter()
            .filter(|e| matches!(e.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }))
        {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &load.kind
            else {
                continue;
            };
            if !matches!(name.as_ref(), "load.unknown" | "load.compound")
                || !matches!(arguments.len(), 1 | 2)
            {
                continue;
            }
            let Some(start) =
                super::frame_pointer_address_folding::FramePointerAddressFolding::try_frame_offset(
                    &arguments[0],
                    definitions,
                )
            else {
                continue;
            };
            let mut start = start;
            if arguments.len() == 2 {
                let Some(displacement) =
                    super::semantic_constants::SemanticConstants::try_int64(&arguments[1])
                else {
                    continue;
                };
                start += displacement;
            }
            if start >= from && start < from + size {
                return true;
            }
        }

        false
    }

    fn strip_structure_return(
        method: &SemanticMethod,
        builders: &mut HashMap<i32, Vec<SemanticStatement>>,
        call: &Arc<SemanticExpression>,
    ) {
        let stripped = strip_structure_return_field(call);
        for block in &method.blocks {
            let current = builders
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.statements.to_vec());
            for (index, statement) in current.iter().enumerate() {
                let replaced = match &statement.kind {
                    SemanticStatementKind::Assign { target, value } if Arc::ptr_eq(value, call) => {
                        Some(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: stripped.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        })
                    }
                    SemanticStatementKind::Expression { value } if Arc::ptr_eq(value, call) => {
                        Some(SemanticStatement {
                            kind: SemanticStatementKind::Expression {
                                value: stripped.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        })
                    }
                    _ => None,
                };
                if let Some(replaced) = replaced {
                    builders
                        .entry(block.id)
                        .or_insert_with(|| block.statements.to_vec())[index] = replaced;
                    return;
                }
            }
        }
    }

    fn narrow_pair_low_halves(
        method: &SemanticMethod,
        builders: &mut HashMap<i32, Vec<SemanticStatement>>,
        abi: &dyn AbiLayoutClassifier,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> i32 {
        let mut narrowed = 0i32;
        for block in &method.blocks {
            let mut index = 0usize;
            loop {
                let current = builders
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_else(|| block.statements.to_vec());
                if index >= current.len() {
                    break;
                }
                let statement = &current[index];
                let next = SemanticExpressionMap::map_statement(statement, &|expression| {
                    if let SemanticExpressionKind::Call {
                        parameter_types,
                        arguments,
                        ..
                    } = &expression.kind
                        && !parameter_types.is_empty()
                        && parameter_types.len() == arguments.len()
                    {
                        Self::narrow_pair_arguments(&expression, abi, lookup)
                    } else {
                        expression.clone()
                    }
                });
                if next != *statement {
                    builders
                        .entry(block.id)
                        .or_insert_with(|| block.statements.to_vec())[index] = next;
                    narrowed += 1;
                }
                index += 1;
            }
        }
        narrowed
    }

    fn narrow_pair_arguments(
        call: &Arc<SemanticExpression>,
        abi: &dyn AbiLayoutClassifier,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::Call {
            parameter_types,
            arguments,
            ..
        } = &call.kind
        else {
            return call.clone();
        };
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for (index, argument) in arguments.iter().enumerate() {
            if let SemanticExpressionKind::Local { .. } = &argument.kind
                && Self::is_single_register_scalar(&parameter_types[index])
                && Self::is_two_register_return(&argument.ty, abi)
            {
                let local = Arc::new(argument.clone());
                let replacement = Self::try_exact_register_field(
                    &argument.ty,
                    &local,
                    0,
                    lookup,
                    &local.evidence,
                )
                .unwrap_or_else(|| RegisterLanes::load_lane(&local, 0, &local.evidence));
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*replacement).clone();
            }
        }
        match builder {
            None => call.clone(),
            Some(new_arguments) => {
                let mut kind = call.kind.clone();
                if let SemanticExpressionKind::Call {
                    arguments: args, ..
                } = &mut kind
                {
                    *args = Arc::from(new_arguments);
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: call.ty.clone(),
                    evidence: call.evidence.clone(),
                })
            }
        }
    }

    fn is_single_register_scalar(parameter: &TypeConstraint) -> bool {
        match parameter {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                !Self::is_bare_type_parameter(key)
            }
            TypeConstraint::NativePointer { .. } => true,
            TypeConstraint::Integer { width: 64, .. } => true,
            _ => false,
        }
    }

    fn is_bare_type_parameter(key: &TypeKey) -> bool {
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && key.generic_arguments.is_empty()
            && !key.name.is_empty()
            && !key.name.contains('.')
            && !key.name.contains('`')
    }

    fn is_two_register_return(ty: &TypeConstraint, abi: &dyn AbiLayoutClassifier) -> bool {
        matches!(ty, TypeConstraint::ManagedValue { .. })
            && is_two_register_aggregate(abi.try_classify_value_type_return(ty).as_ref())
    }

    fn try_exact_register_field(
        return_type: &TypeConstraint,
        local: &Arc<SemanticExpression>,
        lane: i32,
        lookup: Option<&dyn IInstanceFieldLookup>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let lookup = lookup?;
        let TypeConstraint::ManagedValue { ty: key, .. } = return_type else {
            return None;
        };
        let field = lookup.find_instance_field(key, lane as i64 * LANE_BYTES as i64, None)?;
        if Self::field_bytes(&field.ty, lookup) != Some(8) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(local.clone()),
                is_static: false,
            },
            ty: field.ty.clone(),
            evidence: evidence.clone(),
        }))
    }

    fn field_bytes(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some(width / 8),
                _ => None,
            },
            TypeConstraint::ManagedValue { ty: key, .. } => lookup.unboxed_instance_size(key, None),
            _ => None,
        }
    }

    fn is_returned_value_type(ty: &TypeConstraint, abi: &dyn AbiLayoutClassifier) -> bool {
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return false;
        };
        if key.namespace.as_ref() == "System" {
            return false;
        }
        let layout = abi.classify(ty);
        if layout.is_homogeneous_floating_aggregate() {
            return true;
        }
        // 非 HFA 的托管值类型在 Classify 里常落成 Pointer；>16 的聚合走 sret。
        layout.kind == Aapcs64TypeKind::Pointer
            || (layout.kind == Aapcs64TypeKind::Aggregate && layout.size > 16)
    }

    fn single_assignments(method: &SemanticMethod) -> Definitions {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        let mut values: Definitions = IndexMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
                values.insert(*id, value.clone());
            }
        }
        values.retain(|id, _| counts.get(id).copied().unwrap_or(0) == 1);
        values
    }

    pub fn predecessors(method: &SemanticMethod) -> IndexMap<i32, Arc<[i32]>> {
        let mut predecessors: IndexMap<i32, Vec<i32>> =
            method.blocks.iter().map(|b| (b.id, Vec::new())).collect();
        for block in &method.blocks {
            for successor in SemanticReachability::successors(block) {
                if let Some(list) = predecessors.get_mut(&successor)
                    && !list.contains(&block.id)
                {
                    list.push(block.id);
                }
            }
        }
        predecessors
            .into_iter()
            .map(|(id, list)| (id, Arc::from(list)))
            .collect()
    }

    /// C# `out int nextId` maps to the returned `Option<i32>`.
    pub fn try_unique_successor(
        block: &SemanticBlock,
        blocks: &IndexMap<i32, SemanticBlock>,
        predecessors: &IndexMap<i32, Arc<[i32]>>,
    ) -> Option<i32> {
        let last = block.statements.last()?;
        let target = match &last.kind {
            SemanticStatementKind::Branch { target_block } => *target_block,
            // 调用与用结果的那句之间常夹着编译器插的越界 / 空检查：一条边是已证不返回的
            // 抛出助手。返回寄存器只沿着活下来的那条边继续流，扫描也跟着走。
            SemanticStatementKind::ConditionalBranch {
                true_block,
                false_block,
                ..
            } if Self::is_dead_end(*true_block, blocks)
                != Self::is_dead_end(*false_block, blocks) =>
            {
                if Self::is_dead_end(*true_block, blocks) {
                    *false_block
                } else {
                    *true_block
                }
            }
            _ => return None,
        };

        if !blocks.contains_key(&target) {
            return None;
        }
        let incoming = predecessors.get(&target)?;
        if incoming.len() != 1 || incoming[0] != block.id {
            return None;
        }
        Some(target)
    }

    /// 沿无条件跳转最多走几步就撞上合成 noreturn 终结符 / throw 的死胡同。
    fn is_dead_end(block_id: i32, blocks: &IndexMap<i32, SemanticBlock>) -> bool {
        let mut current = block_id;
        for _hop in 0..4 {
            let Some(block) = blocks.get(&current) else {
                return false;
            };
            if block.statements.is_empty() {
                return false;
            }
            match &block.statements.last().expect("non-empty checked").kind {
                SemanticStatementKind::Throw { .. } => return true,
                SemanticStatementKind::Branch { target_block } => {
                    current = *target_block;
                }
                _ => return false,
            }
        }
        false
    }

    pub fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = -1i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        max = max.max(*id);
                    }
                }
            }
        }
        max + 1
    }
}

fn clobbered_id(local: &Arc<SemanticExpression>) -> i32 {
    match &local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => unreachable!(),
    }
}

fn strip_structure_return_field(call: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut kind = call.kind.clone();
    match &mut kind {
        SemanticExpressionKind::Call {
            structure_return, ..
        } => {
            *structure_return = None;
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            structure_return, ..
        } => {
            *structure_return = None;
        }
        _ => {}
    }
    Arc::new(SemanticExpression {
        kind,
        ty: call.ty.clone(),
        evidence: call.evidence.clone(),
    })
}
