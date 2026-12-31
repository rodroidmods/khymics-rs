//! Port of `Khymics.Decompiler/Semantics/DeadLocalElimination.cs`.
//! C# 是 `partial` 类：流敏感定义加细在 `dead_local_elimination_definitions.rs`。
//! NOTE(port): `DeadStores` 活分析用 HashSet 集合代替 C# 的稠密位集
//! （`LiveBits`），判定语义一致、仅性能不同；`IL2CPP_TRACE_PHASES` 计时省略。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::{EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    SyntheticNoreturn, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::address_form::AddressForm;
use super::dead_local_elimination_definitions::eliminate_dead_definitions;
use super::discarded_call_copies::DiscardedCallCopies;
use super::display_class_lambda_folding::DisplayClassLambdaFolding;
use super::evaluation_effects::EvaluationEffects;
use super::frame_byte_intervals::FrameByteIntervals;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::inlined_accessors::InlinedAccessorPurity;
use super::method_info_call_folding::MethodInfoCallFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_value_stability::SemanticValueStability;

/// C# `{struct}Result`（`SemanticMethod Method, int Removed`）— 内部；公开 `apply` 保持既有签名。
pub struct DeadLocalEliminationResult {
    pub method: SemanticMethod,
    pub removed: i32,
}

/// 删掉"赋了值却从没被读过"的局部（只删可证无副作用的，迭代到不动点）。
pub struct DeadLocalElimination;

impl DeadLocalElimination {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }

    /// 纯 load 没有副作用：值已折掉之后无人读的 load.* 删除。
    pub fn drop_unused_pure_loads(
        method: SemanticMethod,
        outer_read: Option<&IndexSet<i32>>,
    ) -> SemanticMethod {
        drop_unused_pure_loads(method, outer_read)
    }

    /// 异常边安全的抛出判定（C# internal，Definitions partial 与活分析共用）。
    pub fn may_throw_statement(statement: &SemanticStatement) -> bool {
        may_throw_statement(statement)
    }

    pub(crate) fn is_removable_value(value: &SemanticExpression) -> bool {
        is_removable(value)
    }
}

pub fn apply_result(method: SemanticMethod) -> DeadLocalEliminationResult {
    let trace = crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1");
    let mut current = method;
    let mut removed = 0i32;
    for outer in 0..4 {
        for round in 0..16 {
            let started = std::time::Instant::now();
            let (next, dropped) = sweep(current);
            if trace {
                eprintln!(
                    "[dce sweep outer={outer} round={round}] {}ms dropped={dropped}",
                    started.elapsed().as_millis()
                );
            }
            current = next;
            if dropped == 0 {
                break;
            }
            removed += dropped;
        }
        let (swept, mut web_dropped) = eliminate_dead_webs(current);
        let (swept, definitions_dropped) = eliminate_dead_definitions(swept);
        web_dropped += definitions_dropped;
        current = swept;
        if web_dropped == 0 {
            break;
        }
        removed += web_dropped;
    }
    DeadLocalEliminationResult {
        method: current,
        removed,
    }
}

fn eliminate_dead_webs(method: SemanticMethod) -> (SemanticMethod, i32) {
    let mut needed: IndexSet<i32> = IndexSet::new();
    let mut feeds: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                && is_removable(value)
            {
                let sources = feeds.entry(*target_id).or_default();
                SemanticExpressionWalk::for_each(Some(value), &mut |expression| {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                        sources.insert(*id);
                    }
                });
                continue;
            }
            SemanticExpressionWalk::for_each_reads(statement, &mut |expression| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    needed.insert(*id);
                }
            });
        }
    }
    let mut pending: std::collections::VecDeque<i32> = needed.iter().copied().collect();
    while let Some(id) = pending.pop_front() {
        let Some(sources) = feeds.get(&id) else {
            continue;
        };
        for source in sources {
            if needed.insert(*source) {
                pending.push_back(*source);
            }
        }
    }
    let mut dropped = 0i32;
    let mut drop_flags: Vec<Vec<bool>> = Vec::with_capacity(method.blocks.len());
    for block in &method.blocks {
        let mut flags: Vec<bool> = Vec::with_capacity(block.statements.len());
        for statement in block.statements.iter() {
            let drop = if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                && !needed.contains(id)
                && is_removable(value)
            {
                dropped += 1;
                true
            } else {
                false
            };
            flags.push(drop);
        }
        drop_flags.push(flags);
    }
    if dropped == 0 {
        return (method, 0);
    }
    let mut result = SemanticMethod::new(
        method.method.clone(),
        method.is_static,
        method.return_type.clone(),
        method.parameters.clone(),
    );
    result.entry_block_id = method.entry_block_id;
    for (block, flags) in method.blocks.iter().zip(drop_flags.into_iter()) {
        let kept: Vec<SemanticStatement> = block
            .statements
            .iter()
            .zip(flags.into_iter())
            .filter_map(|(statement, drop)| (!drop).then(|| statement.clone()))
            .collect();
        result.add_block(SemanticBlock::with_exception_successors(
            block.id,
            kept,
            block.exception_successors.clone(),
        ));
    }
    result.copy_metadata_from(&method, true);
    (result, dropped)
}

pub(crate) static C_DCE_READ: crate::prof::Counter = crate::prof::Counter::new("dce.read_locals");
pub(crate) static C_DCE_OBSERVED: crate::prof::Counter = crate::prof::Counter::new("dce.observed_reads");
pub(crate) static C_DCE_ASSIGNED: crate::prof::Counter = crate::prof::Counter::new("dce.assigned");
pub(crate) static C_DCE_EPHEMERAL: crate::prof::Counter = crate::prof::Counter::new("dce.ephemeral");
pub(crate) static C_DCE_STACKUSE: crate::prof::Counter = crate::prof::Counter::new("dce.stack_use");
pub(crate) static C_DCE_NORMALLY: crate::prof::Counter = crate::prof::Counter::new("dce.normally_read");
pub(crate) static C_DCE_LIVECALLS: crate::prof::Counter = crate::prof::Counter::new("dce.live_calls");
pub(crate) static C_DCE_SELFONLY: crate::prof::Counter = crate::prof::Counter::new("dce.self_only");
pub(crate) static C_DCE_DEADSTORES: crate::prof::Counter = crate::prof::Counter::new("dce.dead_stores");
pub(crate) static C_DCE_DISCARDED: crate::prof::Counter = crate::prof::Counter::new("dce.discarded");
pub(crate) static C_DCE_LOSTFRAMES: crate::prof::Counter = crate::prof::Counter::new("dce.lost_frames");
pub(crate) static C_DCE_FRAMESKEPT: crate::prof::Counter = crate::prof::Counter::new("dce.frames_of_kept");
pub(crate) static C_DCE_MANAGED: crate::prof::Counter = crate::prof::Counter::new("dce.managed");
pub(crate) static C_DCE_LOOP: crate::prof::Counter = crate::prof::Counter::new("dce.loop");
fn sweep(method: SemanticMethod) -> (SemanticMethod, i32) {
    let method_ref = &method;
    let read = C_DCE_READ.time(|| read_locals(method_ref));
    let observed_reads = C_DCE_OBSERVED.time(|| observed_reads(method_ref));
    let assigned = C_DCE_ASSIGNED.time(|| assigned_locals(method_ref));
    let ephemeral = C_DCE_EPHEMERAL.time(|| ephemeral_compiler_objects(method_ref));
    let has_program_stack_use = C_DCE_STACKUSE.time(|| has_program_stack_pointer_use(method_ref));
    let normally_read = C_DCE_NORMALLY.time(|| normally_read_locals(method_ref));
    let live_calls = C_DCE_LIVECALLS.time(|| live_call_assignments(method_ref, &read));
    let mut live_calls_by_shape: IndexMap<(String, usize), Vec<Arc<SemanticExpression>>> =
        IndexMap::new();
    for live in &live_calls {
        let (name, arity) = call_name_arity(live);
        live_calls_by_shape
            .entry((name, arity))
            .or_default()
            .push(live.clone());
    }
    let self_only = C_DCE_SELFONLY.time(|| self_only_locals(method_ref));
    let dead_stores = C_DCE_DEADSTORES.time(|| dead_stores(method_ref));
    let discarded_copies = C_DCE_DISCARDED.time(|| DiscardedCallCopies::find(method_ref));
    let unread_lost_frames =
        C_DCE_LOSTFRAMES.time(|| lost_stack_frames_unused_except_stores(method_ref));
    let outgoing_arguments = if unread_lost_frames.is_empty() {
        None
    } else {
        OutgoingArguments::of(method_ref)
    };
    let frames_of_kept = C_DCE_FRAMESKEPT.time(|| {
        frames_of_kept_stores(method_ref, &unread_lost_frames, outgoing_arguments.as_ref())
    });
    let managed_locals = C_DCE_MANAGED.time(|| managed_value_assigned_locals(method_ref));
    let mut dropped = 0i32;
    let mut lookup_definitions: Option<IndexMap<i32, Arc<SemanticExpression>>> = None;
    let mut kept_blocks: Vec<Vec<KeptStatement>> = Vec::with_capacity(method_ref.blocks.len());
    for block in &method_ref.blocks {
        let mut statements: Vec<KeptStatement> = Vec::with_capacity(block.statements.len());
        for (index, statement) in block.statements.iter().enumerate() {
            // 只在「自己 = 自己 ± C」这类更新里出现的局部。
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                && self_only.contains(id)
                && is_removable(value)
            {
                dropped += 1;
                continue;
            }
            // 帧分配本身没人读就删。
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                && (FramePointerAddressFolding::is_lost_stack_allocation(value)
                    || FramePointerAddressFolding::is_frame_address(value))
                && !normally_read.contains(id)
                && !frames_of_kept.contains(id)
                && is_removable(value)
            {
                dropped += 1;
                continue;
            }
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id: _, .. } = &target.kind
                && !matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                && dead_stores.contains(&(block.id, index as i32))
            {
                if is_removable(value) {
                    dropped += 1;
                    continue;
                }
                if matches!(value.kind, SemanticExpressionKind::Call { .. })
                    && is_duplicate_of_live_call(value, &live_calls_by_shape)
                {
                    dropped += 1;
                    continue;
                }
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                    && matches!(
                        name.as_ref(),
                        "call.unknown" | "il2cpp.virtual" | "il2cpp.interface"
                    )
                    && arguments.len() >= 2
                    && (matches!(name.as_ref(), "il2cpp.virtual" | "il2cpp.interface")
                        || MethodInfoCallFolding::is_generic_virtual_lookup(value))
                {
                    let _ = &mut lookup_definitions;
                    dropped += 1;
                    continue;
                }
                if matches!(value.kind, SemanticExpressionKind::Call { .. })
                    || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("call."))
                {
                    dropped += 1;
                    statements.push(KeptStatement::Rewritten(SemanticStatement {
                        kind: SemanticStatementKind::Expression {
                            value: value.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    }));
                    continue;
                }
            }
            if let SemanticStatementKind::Expression { value } = &statement.kind
                && matches!(
                    &value.kind,
                    SemanticExpressionKind::Call {
                        structure_return: None,
                        ..
                    }
                )
                && (is_pure_operator(value)
                    || is_unused_pure_load(value)
                    || is_duplicate_of_live_call(value, &live_calls_by_shape)
                    || discarded_copies.contains(&(block.id, index as i32)))
            {
                dropped += 1;
                continue;
            }
            // 结果没人要的纯查询 helper。
            if let SemanticStatementKind::Expression { value } = &statement.kind
                && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if is_bound_helper_name(name))
                && !EvaluationEffects::is_observable(value)
                && !any_side_effect_after_root(value)
            {
                dropped += 1;
                continue;
            }
            if let SemanticStatementKind::Expression { value } = &statement.kind
                && let SemanticExpressionKind::Field { .. } = &value.kind
                && is_non_throwing_field_read(value, &managed_locals)
                && {
                    let receiver_none = match &value.kind {
                        SemanticExpressionKind::Field { receiver: None, .. } => true,
                        SemanticExpressionKind::Field {
                            receiver: Some(r), ..
                        } => !any_side_effect(r),
                        _ => false,
                    };
                    receiver_none
                }
            {
                dropped += 1;
                continue;
            }
            let redundant_after_previous = statements.last().is_some_and(|prev| {
                let prev_ref = match prev {
                    KeptStatement::Original(index) => &block.statements[*index],
                    KeptStatement::Rewritten(rewritten) => rewritten,
                };
                is_redundant_field_store(prev_ref, statement)
            });
            if is_write_only_compiler_object_store(
                statement,
                &observed_reads,
                &assigned,
                &ephemeral,
            ) || redundant_after_previous
            {
                dropped += 1;
                continue;
            }
            if is_register_spill(statement)
                || (!has_program_stack_use && is_uncaptured_sp_zero_store(statement))
                || is_unread_lost_stack_store(
                    statement,
                    &unread_lost_frames,
                    outgoing_arguments.as_ref(),
                )
                || is_default_instance_field_store(statement)
            {
                dropped += 1;
                continue;
            }
            if let Some(without_buffers) =
                without_unread_return_buffers(statement, &unread_lost_frames)
            {
                dropped += 1;
                statements.push(KeptStatement::Rewritten(without_buffers));
                continue;
            }
            statements.push(KeptStatement::Original(index));
        }
        kept_blocks.push(statements);
    }
    if dropped == 0 {
        return (method, 0);
    }
    let mut result = SemanticMethod::new(
        method_ref.method.clone(),
        method_ref.is_static,
        method_ref.return_type.clone(),
        method_ref.parameters.clone(),
    );
    result.entry_block_id = method_ref.entry_block_id;
    for (block, kept) in method_ref.blocks.iter().zip(kept_blocks.into_iter()) {
        let statements: Vec<SemanticStatement> = kept
            .into_iter()
            .map(|statement| match statement {
                KeptStatement::Original(index) => block.statements[index].clone(),
                KeptStatement::Rewritten(rewritten) => rewritten,
            })
            .collect();
        result.add_block(SemanticBlock::with_exception_successors(
            block.id,
            statements,
            block.exception_successors.clone(),
        ));
    }
    result.copy_metadata_from(method_ref, true);
    (result, dropped)
}

enum KeptStatement {
    Original(usize),
    Rewritten(SemanticStatement),
}

fn is_bound_helper_name(name: &str) -> bool {
    // C# `Operation: not null`（helper identity 已绑定）。Rust 无 operation 字段，
    // 以 `il2cpp.` 前缀近似（见 runtime_operations 的 intrinsic_name）。
    name.starts_with("il2cpp.")
}

fn call_name_arity(call: &Arc<SemanticExpression>) -> (String, usize) {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        arguments,
        ..
    } = &call.kind
    else {
        return (String::new(), 0);
    };
    let name = method
        .as_ref()
        .map(|m| m.name.to_string())
        .unwrap_or_else(|| display_name.to_string());
    (name, arguments.len())
}

fn self_only_locals(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assigned: IndexSet<i32> = IndexSet::new();
    let mut outside: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let self_id = match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => Some(*id),
                    _ => None,
                },
                _ => None,
            };
            if let Some(id) = self_id {
                assigned.insert(id);
            }
            SemanticExpressionWalk::for_each_reads(statement, &mut |expression| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                    && Some(*id) != self_id
                {
                    outside.insert(*id);
                }
            });
        }
    }
    assigned.retain(|id| !outside.contains(id));
    assigned
}

fn read_locals(method: &SemanticMethod) -> IndexSet<i32> {
    let mut read: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            SemanticExpressionWalk::for_each_reads(statement, &mut |expression| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    read.insert(*id);
                }
            });
        }
    }
    read
}

fn observed_reads(method: &SemanticMethod) -> IndexSet<i32> {
    let mut read: IndexSet<i32> = IndexSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let mut visit = |expression: &SemanticExpression| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    read.insert(*id);
                }
            };
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Field { .. }) =>
                {
                    SemanticExpressionWalk::for_each(Some(value), &mut visit);
                }
                _ => SemanticExpressionWalk::for_each_reads(statement, &mut visit),
            }
        }
    }
    read
}

fn assigned_locals(method: &SemanticMethod) -> IndexSet<i32> {
    fn collect(statements: &[SemanticStatement], assigned: &mut IndexSet<i32>) {
        for statement in statements {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned.insert(*id);
            }
            SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
                match &expr.kind {
                    SemanticExpressionKind::AddressOf { target }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                            assigned.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Call {
                        structure_return: Some(sret),
                        ..
                    } if matches!(sret.kind, SemanticExpressionKind::Local { .. }) => {
                        if let SemanticExpressionKind::Local { id, .. } = &sret.kind {
                            assigned.insert(*id);
                        }
                    }
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        for (i, argument) in arguments.iter().enumerate() {
                            if matches!(
                                parameter_types.get(i),
                                Some(TypeConstraint::ManagedByRef { .. })
                            ) && matches!(&argument.kind, SemanticExpressionKind::Local { .. })
                                && let SemanticExpressionKind::Local { id, .. } = &argument.kind
                            {
                                assigned.insert(*id);
                            }
                        }
                    }
                    SemanticExpressionKind::Lambda { body, graph, .. } => {
                        collect(body, assigned);
                        if let Some(graph) = graph {
                            for block in graph.blocks.iter() {
                                collect(&block.statements, assigned);
                            }
                        }
                    }
                    _ => {}
                }
            });
        }
    }
    let mut assigned = IndexSet::new();
    for block in method.blocks.iter() {
        collect(&block.statements, &mut assigned);
    }
    assigned
}

fn ephemeral_compiler_objects(method: &SemanticMethod) -> IndexSet<i32> {
    let mut assigned: IndexMap<i32, bool> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                let ephemeral = is_compiler_generated_allocation(value)
                    || matches!(value.kind, SemanticExpressionKind::Unknown { .. })
                    || matches!(
                        &value.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Null,
                            ..
                        }
                    );
                let entry = assigned.entry(*id).or_insert(true);
                *entry = *entry && ephemeral;
            }
        }
    }
    assigned
        .into_iter()
        .filter_map(|(id, ok)| ok.then_some(id))
        .collect()
}

fn is_write_only_compiler_object_store(
    statement: &SemanticStatement,
    observed_reads: &IndexSet<i32>,
    assigned: &IndexSet<i32>,
    ephemeral: &IndexSet<i32>,
) -> bool {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return false;
    };
    let SemanticExpressionKind::Field {
        key,
        receiver: Some(receiver),
        is_static: false,
        ..
    } = &target.kind
    else {
        return false;
    };
    let SemanticExpressionKind::Local { id: local_id, .. } = &receiver.kind else {
        return false;
    };
    if observed_reads.contains(local_id)
        || !is_compiler_generated_type_name(&key.declaring_type.name, &receiver.ty)
    {
        return false;
    }
    let isolated = !assigned.contains(local_id) || ephemeral.contains(local_id);
    isolated && is_removable(value)
}

fn is_compiler_generated_type_name(declaring: &str, ty: &TypeConstraint) -> bool {
    DisplayClassLambdaFolding::is_display_class_name(Some(declaring))
        || DisplayClassLambdaFolding::is_state_machine_name(Some(declaring))
        || matches!(&ty, TypeConstraint::ManagedReference { ty: Some(key), .. }
            if DisplayClassLambdaFolding::is_display_class_name(Some(&key.name))
                || DisplayClassLambdaFolding::is_state_machine_name(Some(&key.name)))
}

fn normally_read_locals(method: &SemanticMethod) -> IndexSet<i32> {
    if method.blocks.iter().any(|b| {
        b.statements
            .iter()
            .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
    }) {
        return read_locals(method);
    }
    let reachable = normally_reachable_blocks(method);
    let mut read: IndexSet<i32> = IndexSet::new();
    for block in method.blocks.iter().filter(|b| reachable.contains(&b.id)) {
        for statement in block.statements.iter() {
            SemanticExpressionWalk::for_each_reads(statement, &mut |expression| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    read.insert(*id);
                }
            });
        }
    }
    read
}

fn normally_reachable_blocks(method: &SemanticMethod) -> HashSet<i32> {
    let blocks: IndexMap<i32, &SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b)).collect();
    let mut reachable: HashSet<i32> = HashSet::new();
    let mut pending: Vec<i32> = vec![method.entry_block_id];
    while let Some(current) = pending.pop() {
        if !reachable.insert(current) {
            continue;
        }
        let Some(block) = blocks.get(&current) else {
            continue;
        };
        for statement in block.statements.iter() {
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => pending.push(*target_block),
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    pending.push(*true_block);
                    pending.push(*false_block);
                }
                _ => {}
            }
        }
        for handler in block.exception_successors.iter() {
            if !reachable.contains(handler) && handler_has_user_code(*handler, &blocks) {
                pending.push(*handler);
            }
        }
    }
    reachable
}

fn handler_has_user_code(start: i32, blocks: &IndexMap<i32, &SemanticBlock>) -> bool {
    let mut visited: HashSet<i32> = HashSet::new();
    let mut work: Vec<i32> = vec![start];
    while let Some(id) = work.pop() {
        if !visited.insert(id) {
            continue;
        }
        let Some(block) = blocks.get(&id) else {
            continue;
        };
        for statement in block.statements.iter() {
            if matches!(statement.kind, SemanticStatementKind::Throw { .. })
                && !SyntheticNoreturn::is_terminator(statement)
            {
                return true;
            }
            if matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind,
                    SemanticExpressionKind::Field { .. }
                        | SemanticExpressionKind::ArrayElement { .. }
                        | SemanticExpressionKind::Dereference { .. }
                        | SemanticExpressionKind::Parameter { .. }))
                || matches!(
                    &statement.kind,
                    SemanticStatementKind::Return { value: Some(_) }
                )
            {
                return true;
            }
            let mut user_code = false;
            SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
                if matches!(
                    expression.kind,
                    SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                        | SemanticExpressionKind::Lambda { .. }
                        | SemanticExpressionKind::Await { .. }
                        | SemanticExpressionKind::Call { .. }
                ) || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.as_ref() == "caught.exception")
                {
                    user_code = true;
                }
            });
            if user_code {
                return true;
            }
            match &statement.kind {
                SemanticStatementKind::Branch { target_block } => work.push(*target_block),
                SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } => {
                    work.push(*true_block);
                    work.push(*false_block);
                }
                _ => {}
            }
        }
    }
    false
}

fn dead_stores(method: &SemanticMethod) -> IndexSet<(i32, i32)> {
    let every_block: Vec<i32> = method.blocks.iter().map(|b| b.id).collect();
    let successors: IndexMap<i32, Vec<i32>> = method
        .blocks
        .iter()
        .map(|block| {
            let outgoing = if block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
            {
                every_block.clone()
            } else {
                let mut succ = SemanticReachability::successors(block);
                succ.sort_unstable();
                succ.dedup();
                succ
            };
            (block.id, outgoing)
        })
        .collect();
    let mut predecessors: IndexMap<i32, Vec<i32>> =
        every_block.iter().map(|id| (*id, Vec::new())).collect();
    for (pred, outs) in &successors {
        for succ in outs {
            predecessors.entry(*succ).or_default().push(*pred);
        }
    }
    // 局部编号 → 稠密位下标：活分析用位集（C# 的 LiveBits），集合运算按字做。
    let mut ids: Vec<i32> = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    ids.push(*id);
                }
            });
        }
    }
    ids.sort_unstable();
    ids.dedup();
    let local_index: rustc_hash::FxHashMap<i32, usize> =
        ids.iter().enumerate().map(|(i, id)| (*id, i)).collect();
    let width = ids.len();
    let block_pos: IndexMap<i32, usize> = every_block
        .iter()
        .enumerate()
        .map(|(i, id)| (*id, i))
        .collect();
    let mut live_in: Vec<fixedbitset::FixedBitSet> = (0..every_block.len())
        .map(|_| fixedbitset::FixedBitSet::with_capacity(width))
        .collect();
    let mut live_out: Vec<fixedbitset::FixedBitSet> = (0..every_block.len())
        .map(|_| fixedbitset::FixedBitSet::with_capacity(width))
        .collect();
    let order = postorder(method.entry_block_id, &successors, &every_block);
    let block_by_id: IndexMap<i32, &SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b)).collect();
    let mut worklist: std::collections::VecDeque<i32> = order.iter().copied().collect();
    let mut queued: HashSet<i32> = order.iter().copied().collect();
    let mut scratch = fixedbitset::FixedBitSet::with_capacity(width);
    while let Some(id) = worklist.pop_front() {
        queued.remove(&id);
        let Some(block) = block_by_id.get(&id).copied() else {
            continue;
        };
        let Some(&pos) = block_pos.get(&id) else {
            continue;
        };
        scratch.clear();
        for succ in &successors[&id] {
            if let Some(&sp) = block_pos.get(succ) {
                scratch.union_with(&live_in[sp]);
            }
        }
        live_out[pos].clear();
        live_out[pos].union_with(&scratch);
        if let Some(eh_live) = collect_eh_live_in(block, &live_in, &block_pos, width) {
            transfer_block(block, &mut scratch, Some(&eh_live), &local_index);
        } else {
            transfer_block(block, &mut scratch, None, &local_index);
        }
        if scratch == live_in[pos] {
            continue;
        }
        live_in[pos].clear();
        live_in[pos].union_with(&scratch);
        if let Some(preds) = predecessors.get(&id) {
            for pred in preds {
                if queued.insert(*pred) {
                    worklist.push_back(*pred);
                }
            }
        }
    }
    let mut captured = fixedbitset::FixedBitSet::with_capacity(width);
    for id in SemanticValueStability::collect_address_taken_locals(method) {
        if let Some(&bit) = local_index.get(&id) {
            captured.insert(bit);
        }
    }
    for block in &method.blocks {
        for statement in block.statements.iter() {
            SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                    SemanticExpressionWalk::for_each_ref(node, &mut |local| {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind
                            && let Some(&bit) = local_index.get(id)
                        {
                            captured.insert(bit);
                        }
                    });
                }
            });
        }
    }
    let mut dead: IndexSet<(i32, i32)> = IndexSet::new();
    let mut scratch = fixedbitset::FixedBitSet::with_capacity(width);
    for block in &method.blocks {
        let Some(&pos) = block_pos.get(&block.id) else {
            continue;
        };
        let eh_live = collect_eh_live_in(block, &live_in, &block_pos, width);
        scratch.clear();
        scratch.union_with(&live_out[pos]);
        for index in (0..block.statements.len()).rev() {
            let statement = &block.statements[index];
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !local_index
                    .get(id)
                    .is_some_and(|&bit| scratch.contains(bit))
                && !local_index
                    .get(id)
                    .is_some_and(|&bit| captured.contains(bit))
            {
                dead.insert((block.id, index as i32));
            }
            transfer_statement(statement, &mut scratch, &local_index);
            if let Some(eh) = &eh_live
                && may_throw_statement(statement)
            {
                scratch.union_with(eh);
            }
        }
    }
    dead
}

fn collect_eh_live_in(
    block: &SemanticBlock,
    live_in: &[fixedbitset::FixedBitSet],
    block_pos: &IndexMap<i32, usize>,
    width: usize,
) -> Option<fixedbitset::FixedBitSet> {
    if block.exception_successors.is_empty() {
        return None;
    }
    let mut target = fixedbitset::FixedBitSet::with_capacity(width);
    let mut any = false;
    for handler in block.exception_successors.iter() {
        if let Some(&hp) = block_pos.get(handler) {
            target.union_with(&live_in[hp]);
            any = true;
        }
    }
    any.then_some(target)
}

fn postorder(entry: i32, successors: &IndexMap<i32, Vec<i32>>, blocks: &[i32]) -> Vec<i32> {
    let mut order: Vec<i32> = Vec::new();
    let mut visited: HashSet<i32> = HashSet::new();
    let mut roots: Vec<i32> = vec![entry];
    roots.extend(blocks.iter().copied());
    for root in roots {
        if !successors.contains_key(&root) || !visited.insert(root) {
            continue;
        }
        let mut stack: Vec<(i32, usize)> = vec![(root, 0)];
        while let Some((block_id, next)) = stack.pop() {
            let outgoing = &successors[&block_id];
            if next < outgoing.len() {
                stack.push((block_id, next + 1));
                let successor = outgoing[next];
                if successors.contains_key(&successor) && visited.insert(successor) {
                    stack.push((successor, 0));
                }
                continue;
            }
            order.push(block_id);
        }
    }
    order
}

fn transfer_block(
    block: &SemanticBlock,
    live: &mut fixedbitset::FixedBitSet,
    eh_live: Option<&fixedbitset::FixedBitSet>,
    local_index: &rustc_hash::FxHashMap<i32, usize>,
) {
    for statement in block.statements.iter().rev() {
        transfer_statement(statement, live, local_index);
        if let Some(eh) = eh_live
            && may_throw_statement(statement)
        {
            live.union_with(eh);
        }
    }
}

fn transfer_statement(
    statement: &SemanticStatement,
    live: &mut fixedbitset::FixedBitSet,
    local_index: &rustc_hash::FxHashMap<i32, usize>,
) {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
    {
        // 对 ref 局部（ManagedByRef）的赋值写穿其指向的内存，不杀死该局部本身。
        if let Some(&bit) = local_index.get(id) {
            if matches!(target.ty, TypeConstraint::ManagedByRef { .. }) {
                live.insert(bit);
            } else {
                live.remove(bit);
            }
        }
        add_reads(value, live, local_index);
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            add_reads_from(target, live, local_index);
        }
        return;
    }
    SemanticExpressionWalk::for_each_statement(statement, &mut |expression| {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(&bit) = local_index.get(id)
        {
            live.insert(bit);
        }
    });
}

fn add_reads(
    expression: &SemanticExpression,
    live: &mut fixedbitset::FixedBitSet,
    local_index: &rustc_hash::FxHashMap<i32, usize>,
) {
    SemanticExpressionWalk::for_each_ref(expression, &mut |node| {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind
            && let Some(&bit) = local_index.get(id)
        {
            live.insert(bit);
        }
    });
}

fn add_reads_from(
    expression: &Arc<SemanticExpression>,
    live: &mut fixedbitset::FixedBitSet,
    local_index: &rustc_hash::FxHashMap<i32, usize>,
) {
    SemanticExpressionWalk::for_each(Some(expression), &mut |node| {
        if let SemanticExpressionKind::Local { id, .. } = &node.kind
            && let Some(&bit) = local_index.get(id)
        {
            live.insert(bit);
        }
    });
}

pub fn may_throw_statement(statement: &SemanticStatement) -> bool {
    if matches!(
        statement.kind,
        SemanticStatementKind::Throw { .. }
            | SemanticStatementKind::StoreIntrinsic { .. }
            | SemanticStatementKind::IndirectBranch { .. }
    ) {
        return true;
    }
    if matches!(statement.kind, SemanticStatementKind::Branch { .. }) {
        return false;
    }
    let mut throwing = false;
    SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
        if throwing {
            return;
        }
        match &node.kind {
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::NewObject { .. }
            | SemanticExpressionKind::NewArray { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::Dereference { .. }
            | SemanticExpressionKind::Await { .. }
            | SemanticExpressionKind::StackAlloc { .. } => throwing = true,
            SemanticExpressionKind::Field {
                receiver: Some(recv),
                is_static: false,
                ..
            } if !matches!(
                &recv.kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) && !matches!(recv.ty, TypeConstraint::ManagedValue { .. }) =>
            {
                throwing = true;
            }
            SemanticExpressionKind::Binary { operator, .. }
                if matches!(
                    operator.as_ref(),
                    "/" | "%" | "div" | "udiv" | "rem" | "urem"
                ) =>
            {
                throwing = true;
            }
            SemanticExpressionKind::Unary { operator, .. }
                if matches!(operator.as_ref(), "cast" | "unbox" | "checked_cast") =>
            {
                throwing = true;
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if name.as_ref().starts_with("call.")
                    || name.as_ref().starts_with("load.")
                    || name.as_ref().starts_with("atomic.")
                    || name.as_ref().starts_with("il2cpp.") =>
            {
                throwing = true;
            }
            _ => {}
        }
    });
    throwing
}

fn live_call_assignments(
    method: &SemanticMethod,
    read: &IndexSet<i32>,
) -> Vec<Arc<SemanticExpression>> {
    let mut calls = Vec::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(value.kind, SemanticExpressionKind::Call { .. })
                && (matches!(target.kind, SemanticExpressionKind::Field { .. })
                    || matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if read.contains(id)))
            {
                calls.push(value.clone());
            }
        }
    }
    calls
}

fn is_duplicate_of_live_call(
    call: &Arc<SemanticExpression>,
    live_calls: &IndexMap<(String, usize), Vec<Arc<SemanticExpression>>>,
) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        arguments,
        ..
    } = &call.kind
    else {
        return false;
    };
    let name = method
        .as_ref()
        .map(|m| m.name.to_string())
        .unwrap_or_else(|| display_name.to_string());
    if !name.starts_with("get_") && !matches!(call.ty, TypeConstraint::ManagedValue { .. }) {
        return false;
    }
    if matches!(&call.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Void") {
        return false;
    }
    let Some(candidates) = live_calls.get(&(name, arguments.len())) else {
        return false;
    };
    candidates
        .iter()
        .any(|live| same_call_shape(call, live) && same_call_site(call, live))
}

fn same_call_shape(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
    let (
        SemanticExpressionKind::Call {
            method: lm,
            display_name: ld,
            receiver: lr,
            arguments: la,
            ..
        },
        SemanticExpressionKind::Call {
            method: rm,
            display_name: rd,
            receiver: rr,
            arguments: ra,
            ..
        },
    ) = (&left.kind, &right.kind)
    else {
        return false;
    };
    let left_name = lm.as_ref().map(|m| m.name.as_ref()).unwrap_or(ld.as_ref());
    let right_name = rm.as_ref().map(|m| m.name.as_ref()).unwrap_or(rd.as_ref());
    if left_name != right_name || la.len() != ra.len() || !same_receiver_shape(lr, rr) {
        return false;
    }
    la.iter()
        .zip(ra.iter())
        .all(|(a, b)| same_value_shape(a, b))
}

fn same_call_site(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
    match (
        instruction_address(&left.evidence),
        instruction_address(&right.evidence),
    ) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

fn instruction_address(evidence: &EvidenceSet) -> Option<u64> {
    evidence
        .items()
        .iter()
        .find(|item| item.source_kind == EvidenceSourceKind::Instruction)
        .and_then(|item| item.address_start)
}

fn same_receiver_shape(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    same_value_shape_opt(left, right)
}

fn same_value_shape_opt(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => same_value_shape(a, b),
        _ => false,
    }
}

fn same_value_shape(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    match (&left.kind, &right.kind) {
        (
            SemanticExpressionKind::Constant { value: a, .. },
            SemanticExpressionKind::Constant { value: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Parameter { index: a, .. },
            SemanticExpressionKind::Parameter { index: b, .. },
        ) => a == b,
        (
            SemanticExpressionKind::Local { id: a, .. },
            SemanticExpressionKind::Local { id: b, .. },
        ) => a == b,
        _ => false,
    }
}

fn is_redundant_field_store(previous: &SemanticStatement, statement: &SemanticStatement) -> bool {
    let (
        SemanticStatementKind::Assign {
            target: current_field,
            value: current_value,
        },
        SemanticStatementKind::Assign {
            target: previous_field,
            value: previous_value,
        },
    ) = (&statement.kind, &previous.kind)
    else {
        return false;
    };
    let (
        SemanticExpressionKind::Field {
            key: ck,
            receiver: cr,
            is_static: cs,
        },
        SemanticExpressionKind::Field {
            key: pk,
            receiver: pr,
            is_static: ps,
        },
    ) = (&current_field.kind, &previous_field.kind)
    else {
        return false;
    };
    if !same_instance_field(ck, pk)
        || cs != ps
        || !same_value_shape_opt(cr, pr)
        || !same_value_shape(current_value, previous_value)
    {
        return false;
    }
    if has_volatile_or_ordered_evidence(&statement.evidence)
        || has_volatile_or_ordered_evidence(&previous.evidence)
        || any_side_effect(current_value)
        || cr.as_ref().is_some_and(|r| any_side_effect(r))
    {
        return false;
    }
    true
}

fn contains_ascii_case_insensitive(haystack: &str, needle: &str) -> bool {
    let haystack = haystack.as_bytes();
    let needle = needle.as_bytes();
    if needle.is_empty() {
        return true;
    }
    if haystack.len() < needle.len() {
        return false;
    }
    haystack.windows(needle.len()).any(|window| {
        window
            .iter()
            .zip(needle.iter())
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
    })
}

fn has_volatile_or_ordered_evidence(evidence: &EvidenceSet) -> bool {
    evidence.items().iter().any(|item| {
        let rule: &str = &item.rule_id;
        let note: &str = &item.note;
        contains_ascii_case_insensitive(rule, "volatile")
            || contains_ascii_case_insensitive(rule, "release")
            || contains_ascii_case_insensitive(rule, "atomic")
            || contains_ascii_case_insensitive(note, "stlr")
            || contains_ascii_case_insensitive(note, "volatile")
    })
}

fn same_instance_field(left: &FieldKeyX, right: &FieldKeyX) -> bool {
    left.name == right.name && TypeKey::same_definition(&left.declaring_type, &right.declaring_type)
}

type FieldKeyX = khymics_core::model::FieldKey;

struct OutgoingArguments {
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
    ranges: Vec<(i64, i64)>,
}

impl OutgoingArguments {
    fn of(method: &SemanticMethod) -> Option<OutgoingArguments> {
        let definitions = SemanticDefinitions::collect(method);
        let ranges = super::stack_argument_binding::StackArgumentBinding::outgoing_reads(
            method,
            Some(&definitions),
        );
        if ranges.is_empty() {
            None
        } else {
            Some(OutgoingArguments {
                definitions,
                ranges,
            })
        }
    }

    fn covers(&self, statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return false;
        };
        let address_count = if arguments.len() >= 3
            && SemanticConstants::try_int64(arguments.last().expect("last")).is_some()
        {
            2
        } else {
            1
        };
        if arguments.len() <= address_count {
            return false;
        }
        let mut address = AddressForm::zero();
        for part in &arguments[arguments.len() - address_count..] {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), &self.definitions));
        }
        if !address.is_frame() {
            return address.terms.contains_key(AddressForm::FRAME_ATOM);
        }
        let start = address.constant;
        let width = FrameByteIntervals::conservative_store_width(statement, None, None) as i64;
        self.ranges
            .iter()
            .any(|(range_start, range_end)| start < *range_end && *range_start < start + width)
    }
}

fn mentions_lost_frame(expression: &SemanticExpression, frames: &IndexSet<i32>) -> bool {
    let mut found = false;
    SemanticExpressionWalk::for_each_ref(expression, &mut |item| {
        if !found
            && matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if frames.contains(id))
        {
            found = true;
        }
    });
    found
}

/// `expressions_of(expression)` 的借用版：任一结点有副作用。
fn any_side_effect(expression: &SemanticExpression) -> bool {
    let mut found = false;
    SemanticExpressionWalk::for_each_ref(expression, &mut |item| {
        if has_side_effect(item) {
            found = true;
        }
    });
    found
}

/// 除根结点外任一结点有副作用（原 `expressions_of(value).iter().skip(1)`）。
fn any_side_effect_after_root(expression: &SemanticExpression) -> bool {
    let mut found = false;
    let mut skipped_root = false;
    SemanticExpressionWalk::for_each_ref(expression, &mut |item| {
        if !skipped_root {
            skipped_root = true;
            return;
        }
        if has_side_effect(item) {
            found = true;
        }
    });
    found
}

fn frames_of_kept_stores(
    method: &SemanticMethod,
    unread_lost_frames: &IndexSet<i32>,
    outgoing: Option<&OutgoingArguments>,
) -> HashSet<i32> {
    let mut kept: HashSet<i32> = HashSet::new();
    if unread_lost_frames.is_empty() {
        return kept;
    }
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && !is_unread_lost_stack_store(statement, unread_lost_frames, outgoing)
                && let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
            {
                for argument in arguments.iter() {
                    SemanticExpressionWalk::for_each_ref(argument, &mut |local| {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind
                            && unread_lost_frames.contains(id)
                        {
                            kept.insert(*id);
                        }
                    });
                }
            }
        }
    }
    kept
}

fn is_unread_lost_stack_store(
    statement: &SemanticStatement,
    unread_lost_frames: &IndexSet<i32>,
    outgoing: Option<&OutgoingArguments>,
) -> bool {
    if unread_lost_frames.is_empty() {
        return false;
    }
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return false;
    };
    if !name.as_ref().starts_with("store.") || arguments.is_empty() {
        return false;
    }
    if !arguments.iter().all(|a| is_removable(a)) {
        return false;
    }
    if outgoing.is_some_and(|out| out.covers(statement)) {
        return false;
    }
    let value_count = FrameByteIntervals::value_operand_count(statement) as usize;
    let mut address_hits = false;
    for argument in &arguments[value_count.min(arguments.len())..] {
        if mentions_lost_frame(argument, unread_lost_frames) {
            address_hits = true;
            break;
        }
    }
    if !address_hits {
        return false;
    }
    for argument in &arguments[..value_count.min(arguments.len())] {
        if mentions_lost_frame(argument, unread_lost_frames) {
            return false;
        }
    }
    true
}

fn lost_stack_frames_unused_except_stores(method: &SemanticMethod) -> IndexSet<i32> {
    let mut lost: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && FramePointerAddressFolding::is_lost_stack_allocation(value)
            {
                lost.insert(*id);
            }
        }
    }
    if lost.is_empty() {
        return IndexSet::new();
    }
    let mut used_elsewhere: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
                let value_count = FrameByteIntervals::value_operand_count(statement) as usize;
                for argument in &arguments[..value_count.min(arguments.len())] {
                    SemanticExpressionWalk::for_each_ref(argument, &mut |local| {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind
                            && lost.contains(id)
                        {
                            used_elsewhere.insert(*id);
                        }
                    });
                }
                continue;
            }
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if lost.contains(id))
            {
                continue;
            }
            let mut as_return_buffer: IndexMap<i32, i32> = IndexMap::new();
            SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
                if let SemanticExpressionKind::Call {
                    structure_return: Some(sret),
                    ..
                } = &expr.kind
                {
                    SemanticExpressionWalk::for_each_ref(sret, &mut |local| {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind
                            && lost.contains(id)
                        {
                            *as_return_buffer.entry(*id).or_insert(0) += 1;
                        }
                    });
                }
            });
            let mut counts: IndexMap<i32, i32> = IndexMap::new();
            SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
                if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                    && lost.contains(id)
                {
                    *counts.entry(*id).or_insert(0) += 1;
                }
            });
            for (id, count) in counts {
                if count > as_return_buffer.get(&id).copied().unwrap_or(0) {
                    used_elsewhere.insert(id);
                }
            }
        }
    }
    lost.retain(|id| !used_elsewhere.contains(id));
    lost.into_iter().collect()
}

fn without_unread_return_buffers(
    statement: &SemanticStatement,
    unread_lost_frames: &IndexSet<i32>,
) -> Option<SemanticStatement> {
    if unread_lost_frames.is_empty()
        || matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
    {
        return None;
    }
    let mut relevant = false;
    SemanticExpressionWalk::for_each_statement(statement, &mut |expr| {
        if !relevant
            && let SemanticExpressionKind::Call {
                structure_return: Some(buffer),
                ..
            } = &expr.kind
            && mentions_lost_frame(buffer, unread_lost_frames)
        {
            relevant = true;
        }
    });
    if !relevant {
        return None;
    }
    let rewritten =
        khymics_core::ir::SemanticExpressionMap::map_statement(statement, &|expr: Arc<
            SemanticExpression,
        >| {
            if let SemanticExpressionKind::Call {
                structure_return: Some(buffer),
                ..
            } = &expr.kind
                && mentions_lost_frame(buffer, unread_lost_frames)
            {
                let mut e = (*expr).clone();
                if let SemanticExpressionKind::Call {
                    structure_return: sr,
                    ..
                } = &mut e.kind
                {
                    *sr = None;
                }
                return Arc::new(e);
            }
            expr
        });
    (!std::ptr::eq(&rewritten, statement)).then_some(rewritten)
}

fn is_default_instance_field_store(statement: &SemanticStatement) -> bool {
    matches!(&statement.kind, SemanticStatementKind::Assign { target, value }
        if matches!(&target.kind, SemanticExpressionKind::Field { receiver: Some(recv), is_static: false, .. }
            if matches!(&recv.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default"))
            && is_removable(value))
}

fn is_register_spill(statement: &SemanticStatement) -> bool {
    matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, arguments, .. }
        if name.as_ref().starts_with("store.")
            && !arguments.is_empty()
            && arguments.iter().all(|a| matches!(a.kind, SemanticExpressionKind::Unknown { .. })))
}

const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";

fn is_uncaptured_sp_zero_store(statement: &SemanticStatement) -> bool {
    matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, arguments, .. }
        if name.as_ref() == "store.unknown"
            && arguments.len() >= 2
            && SemanticConstants::try_int64(&arguments[0]) == Some(0)
            && is_nested_sp_writeback(&arguments[1]))
}

fn has_program_stack_pointer_use(method: &SemanticMethod) -> bool {
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if is_uncaptured_sp_zero_store(statement) {
                continue;
            }
            let mut touches = false;
            SemanticExpressionWalk::for_each_statement(statement, &mut |e| {
                if touches_stack_pointer(e) {
                    touches = true;
                }
            });
            if touches {
                return true;
            }
        }
    }
    false
}

fn touches_stack_pointer(expression: &SemanticExpression) -> bool {
    is_stack_pointer_live_in(expression) || is_nested_sp_writeback(expression)
}

fn is_nested_sp_writeback(expression: &SemanticExpression) -> bool {
    matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if name.as_ref() == "arm64.store_writeback"
            && !arguments.is_empty()
            && is_stack_pointer_live_in(&arguments[0]))
}

fn is_stack_pointer_live_in(expression: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind else {
        return false;
    };
    let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) else {
        return false;
    };
    let register = rest.split('#').next().unwrap_or("");
    register == "sp" || register == "wsp"
}

pub(crate) fn is_removable(value: &SemanticExpression) -> bool {
    is_pure_value_type_projection(value)
        || is_compiler_generated_allocation(value)
        || !has_unremovable_effect(value)
}

/// `expressions_of(value)` 的借用版：任一结点有副作用且不是纯 getter 调用。
/// 原判定里的 `is_nested_property_read(item, value)` 以指针身份排除根结点，但
/// `expressions_of` 走的是克隆树，根结点与 `value` 指针恒不相等，故等价于只判纯 getter。
fn has_unremovable_effect(value: &SemanticExpression) -> bool {
    let mut found = false;
    SemanticExpressionWalk::for_each_ref(value, &mut |item| {
        if !found
            && has_side_effect(item)
            && !matches!(&item.kind, SemanticExpressionKind::Call { .. } if is_known_pure_getter_call(item))
        {
            found = true;
        }
    });
    found
}

fn is_compiler_generated_allocation(value: &SemanticExpression) -> bool {
    matches!(&value.kind, SemanticExpressionKind::NewObject { object_type, .. }
        if DisplayClassLambdaFolding::is_display_class_name(Some(&object_type.name))
            || DisplayClassLambdaFolding::is_state_machine_name(Some(&object_type.name)))
        && match &value.kind {
            SemanticExpressionKind::NewObject { arguments, .. } => {
                arguments.iter().all(|a| !any_side_effect(a))
            }
            _ => false,
        }
}

fn is_pure_value_type_projection(value: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        ..
    } = &value.kind
        && matches!(
            &receiver.kind,
            SemanticExpressionKind::NewObject { arguments: _, .. }
        )
        && matches!(&receiver.ty, TypeConstraint::ManagedValue { ty: value_type, .. } if is_known_pure_value_type(value_type))
    {
        let SemanticExpressionKind::NewObject { arguments, .. } = &receiver.kind else {
            return false;
        };
        return arguments.iter().all(|a| !any_side_effect(a));
    }
    false
}

fn is_pure_value_construction(created: &SemanticExpression) -> bool {
    let SemanticExpressionKind::NewObject { arguments, .. } = &created.kind else {
        return false;
    };
    matches!(&created.ty, TypeConstraint::ManagedValue { ty: value_type, .. } if is_known_non_throwing_pure_value_type(value_type))
        && arguments.iter().all(|a| !any_side_effect(a))
}

fn is_known_non_throwing_pure_value_type(ty: &TypeKey) -> bool {
    match ty.namespace.as_ref() {
        "UnityEngine" => matches!(
            ty.name.as_ref(),
            "Vector2"
                | "Vector3"
                | "Vector4"
                | "Vector2Int"
                | "Vector3Int"
                | "Quaternion"
                | "Color"
                | "Color32"
                | "Rect"
                | "RectInt"
                | "Bounds"
                | "BoundsInt"
                | "Ray"
                | "Ray2D"
                | "Plane"
                | "Matrix4x4"
                | "LayerMask"
                | "RangeInt"
        ),
        "Unity.Mathematics" => true,
        "System" => {
            matches!(ty.name.as_ref(), "ValueTuple" | "Range")
                || ty.name.as_ref().starts_with("ValueTuple`")
                || ty.name.as_ref().starts_with("Nullable`")
        }
        "System.Collections.Generic" => ty.name.as_ref().starts_with("KeyValuePair`"),
        "System.Numerics" => matches!(
            ty.name.as_ref(),
            "Vector2"
                | "Vector3"
                | "Vector4"
                | "Quaternion"
                | "Matrix4x4"
                | "Matrix3x2"
                | "Plane"
                | "Complex"
        ),
        _ => false,
    }
}

fn is_known_pure_value_type(ty: &TypeKey) -> bool {
    match ty.namespace.as_ref() {
        "UnityEngine" => matches!(
            ty.name.as_ref(),
            "Vector2"
                | "Vector3"
                | "Vector4"
                | "Vector2Int"
                | "Vector3Int"
                | "Quaternion"
                | "Color"
                | "Color32"
                | "Rect"
                | "RectInt"
                | "Bounds"
                | "BoundsInt"
                | "Ray"
                | "Ray2D"
                | "Plane"
                | "Matrix4x4"
                | "LayerMask"
                | "RangeInt"
        ),
        "Unity.Mathematics" => true,
        "System" => {
            matches!(
                ty.name.as_ref(),
                "ValueTuple" | "Range" | "Index" | "Guid" | "Decimal" | "TimeSpan" | "DateTime"
            ) || ty.name.as_ref().starts_with("ValueTuple`")
                || ty.name.as_ref().starts_with("Nullable`")
        }
        "System.Collections.Generic" => ty.name.as_ref().starts_with("KeyValuePair`"),
        "System.Numerics" => matches!(
            ty.name.as_ref(),
            "Vector2"
                | "Vector3"
                | "Vector4"
                | "Quaternion"
                | "Matrix4x4"
                | "Matrix3x2"
                | "Plane"
                | "Complex"
        ),
        _ => false,
    }
}

/// 每个被赋值的局部：它的所有赋值是否都来自 `ManagedValue` 类型。
fn managed_value_assigned_locals(method: &SemanticMethod) -> IndexMap<i32, bool> {
    let mut result: IndexMap<i32, bool> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                let managed = matches!(value.ty, TypeConstraint::ManagedValue { .. });
                result
                    .entry(*id)
                    .and_modify(|ok| *ok &= managed)
                    .or_insert(managed);
            }
        }
    }
    result
}

fn is_non_throwing_field_read(
    field: &SemanticExpression,
    managed_locals: &IndexMap<i32, bool>,
) -> bool {
    let SemanticExpressionKind::Field {
        receiver,
        is_static,
        ..
    } = &field.kind
    else {
        return false;
    };
    if *is_static
        || receiver
            .as_ref()
            .is_some_and(|r| matches!(r.ty, TypeConstraint::ManagedValue { .. }))
    {
        return true;
    }
    let Some(receiver) = receiver else {
        return false;
    };
    let SemanticExpressionKind::Local { id: local_id, .. } = &receiver.kind else {
        return false;
    };
    managed_locals.get(local_id).copied().unwrap_or(false)
}

fn has_side_effect(item: &SemanticExpression) -> bool {
    match &item.kind {
        SemanticExpressionKind::Call {
            structure_return, ..
        } => {
            structure_return.is_some()
                || (!is_pure_getter(item)
                    && !InlinedAccessorPurity::is_pure_load(item)
                    && !InlinedAccessorPurity::is_pure_static_load(item)
                    && !is_pure_operator(item)
                    && !is_pure_array_query(item)
                    && !is_pure_type_handle(item)
                    && !is_pure_pointer_cast(item))
        }
        SemanticExpressionKind::NewObject { .. } => !is_pure_value_construction(item),
        SemanticExpressionKind::NewArray { .. } => true,
        SemanticExpressionKind::StackAlloc { .. } => true,
        SemanticExpressionKind::Lambda { .. } => true,
        SemanticExpressionKind::Await { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
            if name.as_ref().starts_with("il2cpp.") && !EvaluationEffects::is_observable(item) {
                return false;
            }
            if name.as_ref() == "il2cpp.object_new" {
                return false;
            }
            if is_interface_invoke_data_lookup(item) {
                return false;
            }
            if name.as_ref().starts_with("call.") {
                return true;
            }
            FrameByteIntervals::is_volatile_or_acquire_load(item)
                || EvaluationEffects::writes_memory(item)
        }
        _ => false,
    }
}

pub(crate) fn is_interface_invoke_data_lookup(item: &SemanticExpression) -> bool {
    // NOTE(port): 调用协议身份在 Rust intrinsic 上没有 operation 字段，
    // 以 name == call.unknown + 3 参 + !calls_resolved_method 近似（见头注）。
    matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, calls_resolved_method, .. }
        if name.as_ref() == "call.unknown" && !calls_resolved_method && arguments.len() == 3)
}

fn is_pure_getter(call: &SemanticExpression) -> bool {
    !matches!(call.ty, TypeConstraint::ManagedValue { .. }) && is_known_pure_getter_call(call)
}

fn is_known_pure_getter_call(call: &SemanticExpression) -> bool {
    if InlinedAccessorPurity::is_pure_load(call) || InlinedAccessorPurity::is_pure_static_load(call)
    {
        return true;
    }
    let SemanticExpressionKind::Call {
        method,
        display_name,
        arguments,
        ..
    } = &call.kind
    else {
        return false;
    };
    if !arguments.is_empty() {
        return false;
    }
    let name = method
        .as_ref()
        .map(|m| m.name.as_ref())
        .unwrap_or(display_name.as_ref());
    if !name.starts_with("get_") {
        return false;
    }
    let Some(owner) = method.as_ref().map(|m| &m.declaring_type) else {
        return false;
    };
    if is_known_pure_value_type(owner)
        || (owner.namespace.as_ref() == "UnityEngine"
            && matches!(owner.name.as_ref(), "Transform" | "RectTransform"))
    {
        return true;
    }
    (owner.namespace.as_ref() == "System"
        || owner.namespace.as_ref().starts_with("System.Collections"))
        && matches!(
            name,
            "get_Count"
                | "get_Length"
                | "get_Capacity"
                | "get_IsReadOnly"
                | "get_HasValue"
                | "get_Key"
        )
}

fn is_unused_pure_load(call: &SemanticExpression) -> bool {
    (InlinedAccessorPurity::is_pure_load(call)
        && match &call.kind {
            SemanticExpressionKind::Call { receiver, .. } => {
                receiver.as_ref().is_none_or(|r| !any_side_effect(r))
            }
            _ => false,
        })
        || InlinedAccessorPurity::is_pure_static_load(call)
}

fn is_pure_operator(call: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        structure_return,
        ..
    } = &call.kind
    else {
        return false;
    };
    if structure_return.is_some() {
        return false;
    }
    let Some(owner) = method.as_ref().map(|m| &m.declaring_type) else {
        return false;
    };
    if owner.namespace.as_ref() == "System" && owner.name.as_ref() == "Decimal" {
        return false;
    }
    if !is_known_pure_value_type(owner)
        && !(owner.namespace.as_ref() == "System"
            && matches!(owner.name.as_ref(), "Math" | "MathF"))
        && !(owner.namespace.as_ref() == "UnityEngine" && owner.name.as_ref() == "Mathf")
    {
        return false;
    }
    let name = method
        .as_ref()
        .map(|m| m.name.as_ref())
        .unwrap_or(display_name.as_ref());
    if name == "op_Division" && matches!(call.ty, TypeConstraint::Integer { .. }) {
        return false;
    }
    matches!(
        name,
        "op_Multiply"
            | "op_Addition"
            | "op_Subtraction"
            | "op_Division"
            | "op_UnaryNegation"
            | "op_Equality"
            | "op_Inequality"
            | "Sin"
            | "Cos"
            | "Tan"
            | "Abs"
            | "Max"
            | "Min"
            | "Dot"
            | "Sqrt"
            | "Approximately"
    )
}

fn is_pure_array_query(call: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        receiver: Some(receiver),
        arguments,
        ..
    } = &call.kind
    else {
        return false;
    };
    ManagedArrayType::is_array(&receiver.ty)
        && matches!(
            method
                .as_ref()
                .map(|m| m.name.as_ref())
                .unwrap_or(display_name.as_ref()),
            "GetLength" | "GetLowerBound" | "GetUpperBound"
        )
        && matches!(
            arguments.first().map(|a| &a.kind),
            Some(SemanticExpressionKind::Constant { .. })
        )
}

fn is_pure_type_handle(call: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &call.kind
    else {
        return false;
    };
    matches!(
        method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or(display_name.as_ref()),
        "GetTypeFromHandle"
    )
}

fn is_pure_pointer_cast(call: &SemanticExpression) -> bool {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        ..
    } = &call.kind
    else {
        return false;
    };
    matches!(
        method
            .as_ref()
            .map(|m| m.name.as_ref())
            .unwrap_or(display_name.as_ref()),
        "ToPointer"
            | "to.pointer"
            | "FromPointer"
            | "from.pointer"
            | "Il2CppIntrinsics.ToPointer"
            | "Il2CppIntrinsics.FromPointer"
    )
}

fn drop_unused_pure_loads(
    method: SemanticMethod,
    outer_read: Option<&IndexSet<i32>>,
) -> SemanticMethod {
    let mut uses: IndexSet<i32> = outer_read.cloned().unwrap_or_default();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let nodes: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionWalk::all(Some(value))
                }
                _ => SemanticExpressionWalk::all_statement(statement),
            };
            for expression in nodes {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    uses.insert(*id);
                }
            }
        }
    }
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut kept: Vec<SemanticStatement> = Vec::new();
        let mut changed = false;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                && !uses.contains(id)
                && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().starts_with("load."))
                && !FrameByteIntervals::is_volatile_or_acquire_load(value)
            {
                changed = true;
                continue;
            }
            kept.push(statement.clone());
        }
        if changed {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    kept,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    if rewritten.is_empty() {
        method
    } else {
        SemanticReachability::keep_reachable(&method, &rewritten)
    }
}
