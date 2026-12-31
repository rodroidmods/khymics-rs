//! Port of `Khymics.Decompiler/Semantics/OriginResultBufferPromotion.cs`.
//!
//! 经内存返回的结果缓冲提升成一颗有类型的局部（docs/ORIGIN_ENGINE.md §8，帧对象的第一类）。
//! 事实全来自帧模型：一段帧上每一次定义都是「x8 指着它、返回类型经内存返回、大小正好 n」的调用写的结果。
//!
//! NOTE(port): C# 按对象引用建字典（sites/carriers/group）的地方用 `operation_match_key`
//! 值身份；按 `SemanticDump.Expression` 写法登记的读替换改用表达式值相等登记。
//! 仅诊断输出的 `Hops` 与两处 `[origin-result-buffer?]` 打印未移植（纯 trace，不影响落地）。

use std::cell::RefCell;
use std::collections::VecDeque;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    BlockId, ByRefDirection, ConstValue, MachineOpcode, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, SsaOperation, SsaValueId, TypeConstraint,
    TypeConstraintShape,
};
use khymics_core::model::TypeKey;
use khymics_frontend::disasm::tail_unmerging::TailUnmerging;

use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::frame_variable_recovery::FrameVariableRecovery;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::linear_address::{LinearAddress, ScaledTerm};
use super::origin_frame_nodes::OriginFrameNodes;
use super::origin_semantic_frame::OriginSemanticFrame;
use super::semantic_resolvers::IInstanceFieldLookup;
use crate::analysis::origins::call_slots::CallSlots;
use crate::analysis::origins::frame_contents::{
    FrameCallEffect, FrameContents, FrameDefinitionKind,
};
use crate::analysis::origins::linear_form::OriginRootKind;
use crate::analysis::origins::origin_analysis::{AddressKind, OriginFacts};
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::origins::origin_types::OriginTypes;
use crate::analysis::specialization::runtime_specializer::{
    OperationMatchKey, operation_match_key,
};

pub struct OriginResultBufferPromotion;

type CallKey = OperationMatchKey;

impl OriginResultBufferPromotion {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
    ) -> (SemanticMethod, i32) {
        let Some(lookup) = lookup else {
            return (method, 0);
        };
        let (Some(facts), Some(types)) = (OriginScope::current(), OriginScope::current_types())
        else {
            return (method, 0);
        };
        let trace = crate::cached_env!("IL2CPP_TRACE_ORIGINS") == Some("1");

        // 语义层的调用语句按调用指令索引（接口派发快慢路径合并后一条语义调用携带多条机器指令，全部登记）。
        let mut sites: IndexMap<CallKey, Vec<(i32, usize, Arc<SemanticExpression>)>> =
            IndexMap::new();
        let mut site_ops: IndexMap<CallKey, SsaOperation> = IndexMap::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let Some(call) = Self::defining(statement) else {
                    continue;
                };
                for operation in facts.calls_in(&call.evidence) {
                    let key = operation_match_key(&operation);
                    sites
                        .entry(key.clone())
                        .or_default()
                        .push((block.id, index, call.clone()));
                    site_ops.entry(key).or_insert(operation);
                }
            }
        }

        let mut returns: IndexMap<CallKey, TypeConstraint> = IndexMap::new();
        for (key, list) in &sites {
            let Some(first) = Self::returned(&list[0].2) else {
                continue;
            };
            let mut agreed = first;
            let mut ok = true;
            for (_, _, call) in list.iter().skip(1) {
                match Self::returned(call)
                    .and_then(|other| Self::try_merge_return_type(&agreed, &other))
                {
                    Some(merged) => agreed = merged,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                returns.insert(key.clone(), agreed);
            }
        }

        // 拆尾拷贝的同源拷贝补进 returns（同一 x8 缓冲、同返回类型）。
        let mut by_original_address: IndexMap<u64, Option<TypeConstraint>> = IndexMap::new();
        for (key, ty) in &returns {
            if key.0 == 0 {
                continue;
            }
            let physical = TailUnmerging::original_address(key.0);
            match by_original_address.get(&physical) {
                None => {
                    by_original_address.insert(physical, Some(ty.clone()));
                }
                Some(Some(seen)) => {
                    let merged = Self::try_merge_return_type(seen, ty);
                    by_original_address.insert(physical, merged);
                }
                Some(None) => {}
            }
        }
        for block in facts.method().blocks.values() {
            for operation in block.operations.iter() {
                if operation.opcode != MachineOpcode::Call {
                    continue;
                }
                let key = operation_match_key(operation);
                if returns.contains_key(&key) || sites.contains_key(&key) || operation.address == 0
                {
                    continue;
                }
                if let Some(Some(agreed)) =
                    by_original_address.get(&TailUnmerging::original_address(operation.address))
                {
                    returns.insert(key.clone(), agreed.clone());
                    site_ops.entry(key).or_insert_with(|| operation.clone());
                }
            }
        }

        // 候选对象：x8 里正好是帧地址、返回类型经内存返回的调用，按（位移, 大小）归组；同一段上类型不一的不要。
        let mut objects: IndexMap<(i64, i32), Option<(TypeConstraint, Vec<SsaOperation>)>> =
            IndexMap::new();
        for (key, ty) in &returns {
            let Some(operation) = site_ops.get(key) else {
                continue;
            };
            let Some(size) = types.indirect_return_size(ty) else {
                continue;
            };
            let Some(slots) = CallSlots::registers(operation) else {
                continue;
            };
            let Some(result) = slots.iter().position(|slot| slot.as_ref() == "x8") else {
                continue;
            };
            if result >= operation.inputs.len() {
                continue;
            }
            let Some(start) = Self::frame_offset(&facts, operation.inputs[result]) else {
                continue;
            };
            match objects.get_mut(&(start, size)) {
                None => {
                    objects.insert((start, size), Some((ty.clone(), vec![operation.clone()])));
                }
                Some(Some((seen, calls))) => {
                    match Self::try_merge_return_type(seen, ty) {
                        Some(merged) => {
                            calls.push(operation.clone());
                            *seen = merged;
                        }
                        None => {
                            objects.insert((start, size), None);
                        }
                    };
                }
                Some(None) => {}
            }
        }

        struct Candidate {
            start: i64,
            end: i64,
            ty: TypeConstraint,
            calls: Vec<SsaOperation>,
        }
        let mut candidates: Vec<Candidate> = Vec::new();
        for ((start, size), value) in &objects {
            let Some((ty, calls)) = value else {
                continue;
            };
            let end = start + i64::from(*size);
            let overlaps = objects.keys().any(|(other_start, other_size)| {
                let other_end = other_start + i64::from(*other_size);
                (*other_start, other_end) != (*start, end)
                    && *other_start < end
                    && *start < other_end
            });
            if !overlaps {
                candidates.push(Candidate {
                    start: *start,
                    end,
                    ty: ty.clone(),
                    calls: calls.clone(),
                });
            }
        }
        if candidates.is_empty() {
            return (method, 0);
        }
        candidates.sort_by_key(|candidate| candidate.start);

        let frame = OriginSemanticFrame::for_frame(&facts, &types, &method);
        if !frame.is_usable {
            return (method, 0);
        }
        let nodes = OriginFrameNodes::new(
            facts.clone_for_frame(),
            &method,
            Some(frame.shallow_clone()),
        );

        let mut promoted = 0;
        let mut rewritten_reads = 0;
        let mut current_method = method;
        let mut next_local = next_local_id(&current_method);

        for candidate in &candidates {
            let group: IndexSet<CallKey> =
                candidate.calls.iter().map(operation_match_key).collect();
            if !Self::is_only_a_result_buffer(
                &facts,
                &types,
                &frame,
                candidate.start,
                candidate.end,
                &group,
            ) {
                continue;
            }

            // 分网：一次读看得到其中几次调用的结果，那几次调用写的就是同一颗变量。
            let mut webs = Webs::new(candidate.calls.clone());
            for site in facts.sites() {
                if site.is_store {
                    continue;
                }
                let Some(lanes) = frame.access_of(&site.operation) else {
                    continue;
                };
                for (start, end) in lanes {
                    if start < candidate.end && end > candidate.start {
                        webs.join(&Self::writers(
                            &frame,
                            &site.operation,
                            start.max(candidate.start),
                            end.min(candidate.end),
                            &group,
                        ));
                    }
                }
            }

            // 先看一遍： carriers 与读归网；有一处读对不回读指令时整段一颗变量（JoinAll）。
            let mut assigned: IndexMap<i32, i32> = IndexMap::new();
            let mut carriers: IndexMap<CallKey, Option<Arc<SemanticExpression>>> = IndexMap::new();
            for statement in current_method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
            {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *assigned.entry(*id).or_insert(0) += 1;
                }
                if let Some(call) = Self::defining(statement) {
                    let matching: Vec<SsaOperation> = facts
                        .calls_in(&call.evidence)
                        .into_iter()
                        .filter(|op| group.contains(&operation_match_key(op)))
                        .collect();
                    if !matching.is_empty() {
                        webs.join(&matching);
                        let carrier = match &statement.kind {
                            SemanticStatementKind::Assign { target, .. }
                                if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                            {
                                Some(target.clone())
                            }
                            _ => None,
                        };
                        for writer in &matching {
                            let key = operation_match_key(writer);
                            if carriers.contains_key(&key) {
                                carriers.insert(key, None);
                            } else {
                                carriers.insert(key, carrier.clone());
                            }
                        }
                    }
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
                        && let Some((start, end, position)) =
                            Self::locate(&facts, &nodes, &expression)
                        && start >= candidate.start
                        && end <= candidate.end
                        && (position.is_none()
                            || webs
                                .of(&Self::writers(
                                    &frame,
                                    position.as_ref().unwrap(),
                                    start,
                                    end,
                                    &group,
                                ))
                                .is_none())
                    {
                        webs.join_all();
                    }
                }
            }

            // 变量创建（VariableOf）：能复用现成局部就复用，否则补一颗帧变量局部。
            let mut variables: IndexMap<usize, Arc<SemanticExpression>> = IndexMap::new();
            let mut reused: IndexSet<usize> = IndexSet::new();
            let variable_of = |web: usize,
                               variables: &mut IndexMap<usize, Arc<SemanticExpression>>,
                               reused: &mut IndexSet<usize>,
                               next_local: &mut i32,
                               webs: &Webs,
                               carriers: &IndexMap<CallKey, Option<Arc<SemanticExpression>>>,
                               assigned: &IndexMap<i32, i32>,
                               candidate_ty: &TypeConstraint|
             -> Arc<SemanticExpression> {
                if let Some(known) = variables.get(&web) {
                    return known.clone();
                }
                let semantic_members: Vec<SsaOperation> = webs
                    .members(web)
                    .into_iter()
                    .filter(|op| carriers.contains_key(&operation_match_key(op)))
                    .collect();
                if !semantic_members.is_empty() {
                    if let Some(Some(carrier)) =
                        carriers.get(&operation_match_key(&semantic_members[0]))
                        && let TypeConstraint::ManagedValue { .. } = &carrier.ty
                        && semantic_members.iter().all(|member| {
                            carriers
                                .get(&operation_match_key(member))
                                .and_then(|c| c.as_ref())
                                .is_some_and(|other| {
                                    matches!((&carrier.kind, &other.kind),
                                        (SemanticExpressionKind::Local { id: a, .. },
                                         SemanticExpressionKind::Local { id: b, .. }) if a == b)
                                })
                        })
                        && matches!(&carrier.kind, SemanticExpressionKind::Local { id, .. }
                            if assigned.get(id).copied().unwrap_or(0) == 1)
                        && Self::try_merge_return_type(&carrier.ty, candidate_ty).is_some()
                    {
                        reused.insert(web);
                        variables.insert(web, carrier.clone());
                        return carrier.clone();
                    }
                }
                let evidence = candidate_ty.evidence().add(EvidenceRef::new(
                    EvidenceSourceKind::Derived,
                    EvidenceConfidence::Fact,
                    FrameVariableRecovery::FRAME_VARIABLE_RULE,
                    "栈格变量",
                ));
                let local = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Local {
                        id: *next_local,
                        preferred_name: None,
                        ssa_identity: 0,
                    },
                    ty: candidate_ty.clone(),
                    evidence,
                });
                *next_local += 1;
                variables.insert(web, local.clone());
                local
            };

            let variable_at = |position: Option<&SsaOperation>,
                               start: i64,
                               end: i64,
                               webs: &Webs,
                               frame: &FrameContents<'static>,
                               group: &IndexSet<CallKey>,
                               variables: &mut IndexMap<usize, Arc<SemanticExpression>>,
                               reused: &mut IndexSet<usize>,
                               next_local: &mut i32,
                               carriers: &IndexMap<CallKey, Option<Arc<SemanticExpression>>>,
                               assigned: &IndexMap<i32, i32>,
                               candidate_ty: &TypeConstraint|
             -> Option<Arc<SemanticExpression>> {
                if let Some(whole) = webs.single() {
                    return Some(variable_of(
                        whole,
                        variables,
                        reused,
                        next_local,
                        webs,
                        carriers,
                        assigned,
                        candidate_ty,
                    ));
                }
                let position = position?;
                let web = webs.of(&Self::writers(frame, position, start, end, group))?;
                Some(variable_of(
                    web,
                    variables,
                    reused,
                    next_local,
                    webs,
                    carriers,
                    assigned,
                    candidate_ty,
                ))
            };

            let resolver_cell: RefCell<Option<AccessPathResolver>> = RefCell::new(None);
            let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(current_method.blocks.len());
            let mut reads = 0;
            // 交给按值形参的那份拷贝（调用指令 → 拷贝所在的帧段）。
            let copies_cell: RefCell<Vec<(CallKey, i64, i64)>> = RefCell::new(Vec::new());

            for block in &current_method.blocks {
                let mut statements: Vec<SemanticStatement> = Vec::new();
                for statement in block.statements.iter() {
                    // 这一句是写这段缓冲的那次调用：结果交给变量。
                    if let Some(defining) = Self::defining(statement) {
                        let defining_writers: Vec<SsaOperation> = facts
                            .calls_in(&defining.evidence)
                            .into_iter()
                            .filter(|op| group.contains(&operation_match_key(op)))
                            .collect();
                        if !defining_writers.is_empty() {
                            let web = webs.of(&defining_writers).expect("writers in one web");
                            let variable = variable_of(
                                web,
                                &mut variables,
                                &mut reused,
                                &mut next_local,
                                &webs,
                                &carriers,
                                &assigned,
                                &candidate.ty,
                            );
                            if reused.contains(&web) {
                                statements.push(statement.clone());
                                continue;
                            }
                            statements.push(SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: variable.clone(),
                                    value: with_structure_return_none(&defining),
                                },
                                evidence: statement.evidence.clone(),
                            });
                            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                                && matches!(target.kind, SemanticExpressionKind::Local { .. })
                            {
                                statements.push(SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: target.clone(),
                                        value: variable.clone(),
                                    },
                                    evidence: statement.evidence.clone(),
                                });
                            }
                            continue;
                        }
                    }

                    let mut statement = statement.clone();

                    // 落在这段里的读：换成变量上那个位移的访问。
                    let mut replacements: Vec<(SemanticExpression, Arc<SemanticExpression>)> =
                        Vec::new();
                    let mut covered: Vec<Arc<SemanticExpression>> = Vec::new();
                    for expression in SemanticExpressionWalk::all_statement(&statement) {
                        if covered.iter().any(|item| Arc::ptr_eq(item, &expression)) {
                            continue;
                        }
                        if !matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
                        {
                            continue;
                        }
                        let Some((start, end, position)) =
                            Self::locate(&facts, &nodes, &expression)
                        else {
                            continue;
                        };
                        if start < candidate.start || end > candidate.end {
                            continue;
                        }
                        let Some(variable) = variable_at(
                            position.as_ref(),
                            start,
                            end,
                            &webs,
                            &frame,
                            &group,
                            &mut variables,
                            &mut reused,
                            &mut next_local,
                            &carriers,
                            &assigned,
                            &candidate.ty,
                        ) else {
                            continue;
                        };
                        let access = {
                            let mut slot = resolver_cell.borrow_mut();
                            let resolver = slot.get_or_insert_with(|| {
                                AccessPathResolver::new(
                                    Arc::clone(&lookup),
                                    Some(current_method.method.declaring_type.clone()),
                                )
                            });
                            Self::access(
                                &variable,
                                &candidate.ty,
                                start - candidate.start,
                                (end - start) as i32,
                                candidate.end - candidate.start,
                                Some(&expression),
                                resolver,
                            )
                        };
                        replacements.push(((*expression).clone(), access));
                        covered = SemanticExpressionWalk::all(Some(&expression));
                        reads += 1;
                    }
                    if !replacements.is_empty() {
                        let table = &replacements;
                        statement = SemanticExpressionMap::map_statement(
                            &statement,
                            &|expr: Arc<SemanticExpression>| {
                                if matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                                if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
                                    && let Some((_, replacement)) =
                                        table.iter().find(|(key, _)| key == &*expr)
                                {
                                    replacement.clone()
                                } else {
                                    expr
                                }
                            },
                        );
                    }

                    // `x8 = 令牌`：成对读的第 0 路。
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(value.kind, SemanticExpressionKind::Local { .. })
                        && let Some((lane_at, low, high)) = nodes.first_lane(target, value)
                        && low >= candidate.start
                        && high <= candidate.end
                        && let Some(lane_of) = variable_at(
                            Some(&lane_at),
                            low,
                            high,
                            &webs,
                            &frame,
                            &group,
                            &mut variables,
                            &mut reused,
                            &mut next_local,
                            &carriers,
                            &assigned,
                            &candidate.ty,
                        )
                    {
                        let access = {
                            let mut slot = resolver_cell.borrow_mut();
                            let resolver = slot.get_or_insert_with(|| {
                                AccessPathResolver::new(
                                    Arc::clone(&lookup),
                                    Some(current_method.method.declaring_type.clone()),
                                )
                            });
                            Self::access(
                                &lane_of,
                                &candidate.ty,
                                low - candidate.start,
                                (high - low) as i32,
                                candidate.end - candidate.start,
                                None,
                                resolver,
                            )
                        };
                        statement = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: access,
                            },
                            evidence: statement.evidence.clone(),
                        };
                        reads += 1;
                    }

                    // 把这颗值的一份帧上拷贝的地址交给按指针取值的调用 → 取到的就是变量。
                    let mut pointer_taken = false;
                    if let SemanticStatementKind::Assign {
                        target,
                        value: pointer,
                    } = &statement.kind
                        && !matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(&target.ty, TypeConstraint::ManagedValue { .. })
                        && Self::try_merge_return_type(&target.ty, &candidate.ty).is_some()
                        && let Some(pointed) = OriginScope::form_of(pointer)
                    {
                        let classified = facts.classify(&pointed);
                        if classified.kind == AddressKind::Frame {
                            let consumers =
                                facts.calls_in(&statement.evidence.union(&pointer.evidence));
                            if consumers.len() == 1
                                && consumers[0].inputs.iter().any(|input| {
                                    Self::frame_offset(&facts, *input) == Some(classified.offset)
                                })
                                && let Some(origin) = Self::copy_of(
                                    &facts,
                                    &frame,
                                    &consumers[0],
                                    classified.offset,
                                    candidate.start,
                                    candidate.end - candidate.start,
                                    candidate.start,
                                    candidate.end,
                                    &group,
                                )
                                && let Some(whole) = variable_at(
                                    Some(&origin),
                                    candidate.start,
                                    candidate.end,
                                    &webs,
                                    &frame,
                                    &group,
                                    &mut variables,
                                    &mut reused,
                                    &mut next_local,
                                    &carriers,
                                    &assigned,
                                    &candidate.ty,
                                )
                            {
                                statement = SemanticStatement {
                                    kind: SemanticStatementKind::Assign {
                                        target: target.clone(),
                                        value: whole,
                                    },
                                    evidence: statement.evidence.clone(),
                                };
                                reads += 1;
                                pointer_taken = true;
                            } else if trace {
                                eprintln!(
                                    "[origin-result-buffer?] 按指针取值没认成变量：{} 地址=帧{:+} 调用指令={}",
                                    format!("{:?}", statement),
                                    classified.offset,
                                    consumers.len()
                                );
                            }
                        }
                    }
                    let _ = pointer_taken;

                    // 按值传的大结构体（AAPCS64：调用方在帧上放一份拷贝、把拷贝的地址交给被调方）：实参换成变量上那颗值。
                    {
                        let mut call_replacements: Vec<(
                            SemanticExpression,
                            Arc<SemanticExpression>,
                        )> = Vec::new();
                        for expr in SemanticExpressionWalk::all_statement(&statement) {
                            let SemanticExpressionKind::Call {
                                arguments,
                                parameter_types,
                                ..
                            } = &expr.kind
                            else {
                                continue;
                            };
                            if arguments.is_empty()
                                || parameter_types.is_empty()
                                || parameter_types.len() != arguments.len()
                            {
                                continue;
                            }
                            let consumers = facts.calls_in(&expr.evidence);
                            if consumers.len() != 1 {
                                continue;
                            }
                            let consumer = &consumers[0];
                            let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                            let mut changed = false;
                            for position in 0..new_arguments.len() {
                                let Some(form) = OriginScope::form_of(&new_arguments[position])
                                else {
                                    continue;
                                };
                                let classified = facts.classify(&form);
                                if classified.kind != AddressKind::Frame {
                                    continue;
                                }
                                let copy_at = classified.offset;
                                if copy_at < candidate.end && copy_at >= candidate.start {
                                    continue;
                                }
                                if !matches!(
                                    &parameter_types[position],
                                    TypeConstraint::ManagedValue { .. }
                                ) {
                                    continue;
                                }
                                let Some((effect, bytes)) = frame.effect_at(consumer, copy_at)
                                else {
                                    continue;
                                };
                                if effect != FrameCallEffect::Reads {
                                    continue;
                                }
                                let Some((_, from, _)) = Self::origin(
                                    &facts,
                                    &frame,
                                    consumer,
                                    copy_at,
                                    candidate.start,
                                    candidate.end,
                                    &group,
                                    0,
                                ) else {
                                    continue;
                                };
                                let Some(origin) = Self::copy_of(
                                    &facts,
                                    &frame,
                                    consumer,
                                    copy_at,
                                    from,
                                    i64::from(bytes),
                                    candidate.start,
                                    candidate.end,
                                    &group,
                                ) else {
                                    continue;
                                };
                                let Some(variable) = variable_at(
                                    Some(&origin),
                                    from,
                                    from + i64::from(bytes),
                                    &webs,
                                    &frame,
                                    &group,
                                    &mut variables,
                                    &mut reused,
                                    &mut next_local,
                                    &carriers,
                                    &assigned,
                                    &candidate.ty,
                                ) else {
                                    continue;
                                };
                                let value = {
                                    let mut slot = resolver_cell.borrow_mut();
                                    let resolver = slot.get_or_insert_with(|| {
                                        AccessPathResolver::new(
                                            Arc::clone(&lookup),
                                            Some(current_method.method.declaring_type.clone()),
                                        )
                                    });
                                    Self::value_at(
                                        &variable,
                                        &candidate.ty,
                                        from - candidate.start,
                                        bytes,
                                        candidate.end - candidate.start,
                                        &parameter_types[position],
                                        &new_arguments[position].evidence,
                                        resolver,
                                        lookup.as_ref(),
                                        &current_method.method.declaring_type,
                                    )
                                };
                                let Some(value) = value else {
                                    continue;
                                };
                                new_arguments[position] = (*value).clone();
                                copies_cell.borrow_mut().push((
                                    operation_match_key(consumer),
                                    copy_at,
                                    copy_at + i64::from(bytes),
                                ));
                                reads += 1;
                                changed = true;
                            }
                            if changed {
                                call_replacements.push((
                                    (*expr).clone(),
                                    with_call_arguments(&expr, new_arguments),
                                ));
                            }
                        }
                        if !call_replacements.is_empty() {
                            let table = &call_replacements;
                            statement = SemanticExpressionMap::map_statement(
                                &statement,
                                &|node: Arc<SemanticExpression>| {
                                    table
                                        .iter()
                                        .find(|(key, _)| key == &*node)
                                        .map(|(_, replacement)| replacement.clone())
                                        .unwrap_or(node)
                                },
                            );
                        }
                    }

                    statements.push(statement);
                }
                blocks.push(SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                });
            }

            if !copies_cell.borrow().is_empty() {
                let copies = copies_cell.borrow().clone();
                blocks = blocks
                    .iter()
                    .map(|block| {
                        let kept: Vec<SemanticStatement> = block
                            .statements
                            .iter()
                            .filter(|statement| {
                                !Self::is_copy_only_store(statement, &facts, &frame, &copies)
                            })
                            .cloned()
                            .collect();
                        SemanticBlock {
                            id: block.id,
                            statements: Arc::from(kept),
                            exception_successors: block.exception_successors.clone(),
                        }
                    })
                    .collect();
            }

            current_method = AccessPathFolding::with_blocks(&current_method, blocks);
            promoted += 1;
            rewritten_reads += reads;
        }

        if trace && promoted > 0 {
            eprintln!(
                "[origin-result-buffer] {} objects={} reads={}",
                current_method.method, promoted, rewritten_reads
            );
        }
        if promoted > 0 {
            (current_method, promoted)
        } else {
            (current_method, 0)
        }
    }

    /// 语句级的调用：`f(…);`、`t = f(…);`。
    fn defining(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                Some(value.clone())
            }
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
            {
                Some(value.clone())
            }
            _ => None,
        }
    }

    /// `position` 执行之前，这段字节上到达的结果是这组调用里的哪几次写的。
    fn writers(
        frame: &FrameContents<'static>,
        position: &SsaOperation,
        start: i64,
        end: i64,
        group: &IndexSet<CallKey>,
    ) -> Vec<SsaOperation> {
        frame
            .reaching_at(position, start, end)
            .into_iter()
            .filter(|definition| {
                definition.kind == FrameDefinitionKind::CallResult
                    && definition
                        .operation
                        .as_ref()
                        .is_some_and(|op| group.contains(&operation_match_key(op)))
            })
            .map(|definition| definition.operation.expect("checked above"))
            .collect()
    }

    /// 读结点读的帧字节，和它对回的那条读指令（位置）。
    fn locate(
        facts: &OriginFacts,
        nodes: &OriginFrameNodes,
        load: &Arc<SemanticExpression>,
    ) -> Option<(i64, i64, Option<SsaOperation>)> {
        let read = nodes.read(load);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &load.kind
        else {
            return None;
        };
        if name.as_ref() != "load.compound_part"
            && *access_width > 0
            && let Some(address) = nodes.address(load)
        {
            let classified = facts.classify(&address);
            if classified.kind == AddressKind::Frame {
                return Some((
                    classified.offset,
                    classified.offset + i64::from(*access_width),
                    read.map(|(position, _, _)| position),
                ));
            }
        }
        read.map(|(position, low, high)| (low, high, Some(position)))
    }

    /// 只为那份拷贝写的存储：它写的字节全落在拷贝里，读者只有已经改成拿变量的那几次调用。
    fn is_copy_only_store(
        statement: &SemanticStatement,
        facts: &OriginFacts,
        frame: &FrameContents<'static>,
        copies: &[(CallKey, i64, i64)],
    ) -> bool {
        let Some(store) = OriginFrameNodes::store_operation(facts, statement) else {
            return false;
        };
        let Some(lanes) = frame.access_of(&store).filter(|lanes| !lanes.is_empty()) else {
            return false;
        };
        let Some(readers) = frame
            .readers_of(&store)
            .filter(|readers| !readers.is_empty())
        else {
            return false;
        };
        readers.iter().all(|reader| {
            let reader_key = operation_match_key(reader);
            copies.iter().any(|(consumer_key, start, end)| {
                consumer_key == &reader_key
                    && lanes
                        .iter()
                        .all(|(lane_start, lane_end)| lane_start >= start && lane_end <= end)
            })
        })
    }

    /// 变量上 `[offset, offset + bytes)` 这颗类型为 `wanted` 的值。
    fn value_at(
        variable: &Arc<SemanticExpression>,
        ty: &TypeConstraint,
        offset: i64,
        bytes: i32,
        size: i64,
        wanted: &TypeConstraint,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        if offset == 0 && i64::from(bytes) == size {
            return Self::try_merge_return_type(wanted, ty).map(|_| variable.clone());
        }
        let TypeConstraint::ManagedValue { ty: type_key, .. } = ty else {
            return None;
        };
        let storage = with_local_type(
            variable,
            TypeConstraint::ManagedByRef {
                ty: Some(type_key.clone()),
                evidence: evidence.clone(),
                direction: ByRefDirection::Ref,
                erased_reference: false,
            },
        );
        resolver.access_bytes = bytes;
        let resolved = resolver.resolve(
            &LinearAddress {
                base: Some(storage.clone()),
                terms: Arc::from(Vec::<ScaledTerm>::new()),
                offset,
                runtime_descriptor_only: false,
            },
            wanted,
            evidence,
        );
        resolver.access_bytes = 0;
        let field = resolved?;
        if !matches!(field.kind, SemanticExpressionKind::Field { .. }) {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: held_ty, .. } = &field.ty else {
            return None;
        };
        if Self::try_merge_return_type(&field.ty, wanted).is_none()
            || lookup.unboxed_instance_size(held_ty, Some(context)) != Some(bytes)
        {
            return None;
        }
        Some(with_field_receiver_rebased(field, &storage, variable))
    }

    /// 同一段 sret 缓冲上的两条返回臂在引用共享泛型代码里按定义逐参数统一。
    fn try_merge_return_type(
        left: &TypeConstraint,
        right: &TypeConstraint,
    ) -> Option<TypeConstraint> {
        if TypeConstraintShape::same(Some(left), Some(right)) {
            return Some(left.clone());
        }
        let (
            TypeConstraint::ManagedValue {
                ty: left_ty,
                evidence: left_evidence,
            },
            TypeConstraint::ManagedValue {
                ty: right_ty,
                evidence: right_evidence,
            },
        ) = (left, right)
        else {
            return None;
        };
        let unified = Self::try_merge_shared_generic_key(left_ty, right_ty)?;
        Some(TypeConstraint::ManagedValue {
            ty: unified,
            evidence: left_evidence.union(right_evidence),
        })
    }

    fn try_merge_shared_generic_key(left: &TypeKey, right: &TypeKey) -> Option<TypeKey> {
        if left == right {
            return Some(left.clone());
        }
        if Self::is_system_object(left) && Self::is_reference_shared_type_parameter(right) {
            return Some(right.clone());
        }
        if Self::is_system_object(right) && Self::is_reference_shared_type_parameter(left) {
            return Some(left.clone());
        }
        if !left.generic_arguments.is_empty()
            && left.generic_arguments.len() == right.generic_arguments.len()
            && TypeKey::same_definition(left, right)
        {
            let mut merged_args: Vec<TypeKey> = Vec::with_capacity(left.generic_arguments.len());
            for (l, r) in left
                .generic_arguments
                .iter()
                .zip(right.generic_arguments.iter())
            {
                merged_args.push(Self::try_merge_shared_generic_key(l, r)?);
            }
            return Some(TypeKey::with_generic_arguments(
                left.assembly.clone(),
                left.namespace.clone(),
                left.name.clone(),
                Arc::from(merged_args),
            ));
        }
        None
    }

    fn is_system_object(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && ty.name.as_ref() == "Object"
            && ty.generic_arguments.is_empty()
    }

    fn is_reference_shared_type_parameter(ty: &TypeKey) -> bool {
        Self::is_bare_type_parameter(ty) && !FullySharedGenericAbi::is_fully_shared_generic_type(ty)
    }

    /// 键里只有名字的类型形参（`T`、`TValue`）：没有程序集、命名空间与类型实参。
    /// NOTE(port): C# `FactDbSemanticAdapters.IsBareTypeParameter`（F8）本地镜像。
    fn is_bare_type_parameter(key: &TypeKey) -> bool {
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && key.generic_arguments.is_empty()
            && !key.name.is_empty()
            && !key.name.contains('.')
            && !key.name.contains('`')
    }

    /// 调用返回的值类型（闭合实例优先）；不是值类型为空。
    fn returned(call: &Arc<SemanticExpression>) -> Option<TypeConstraint> {
        let SemanticExpressionKind::Call {
            instance_value_return,
            ..
        } = &call.kind
        else {
            return None;
        };
        if let Some(instance) = instance_value_return {
            return Some(TypeConstraint::ManagedValue {
                ty: instance.clone(),
                evidence: call.evidence.clone(),
            });
        }
        match &call.ty {
            TypeConstraint::ManagedValue { .. } => Some(call.ty.clone()),
            _ => None,
        }
    }

    fn frame_offset(facts: &OriginFacts, value: SsaValueId) -> Option<i64> {
        let described = facts.method().values.get(&value)?;
        if described.width != 64 || described.constant.is_some() {
            return None;
        }
        let classified = facts.classify(&facts.form_of(value));
        if classified.kind == AddressKind::Frame {
            Some(classified.offset)
        } else {
            None
        }
    }

    /// 这段字节在这个位置上到达的定义全是这组调用写的整颗结果。
    fn is_result_of(
        frame: &FrameContents<'static>,
        position: &SsaOperation,
        start: i64,
        end: i64,
        low: i64,
        high: i64,
        group: &IndexSet<CallKey>,
    ) -> bool {
        let reaching = frame.reaching_at(position, start, end);
        !reaching.is_empty()
            && reaching.iter().all(|definition| {
                definition.kind == FrameDefinitionKind::CallResult
                    && definition
                        .operation
                        .as_ref()
                        .is_some_and(|op| group.contains(&operation_match_key(op)))
                    && definition.start == low
                    && definition.end == high
            })
    }

    /// `position` 执行之前，帧上从 `source` 起的一段是结果缓冲此刻内容的逐字节拷贝时返回最源头那次读。
    fn copy_of(
        facts: &OriginFacts,
        frame: &FrameContents<'static>,
        position: &SsaOperation,
        source: i64,
        from: i64,
        length: i64,
        low: i64,
        high: i64,
        group: &IndexSet<CallKey>,
    ) -> Option<SsaOperation> {
        let mut first: Option<SsaOperation> = None;
        let mut at: i64 = 0;
        while at < length {
            let (load, read, width) =
                Self::origin(facts, frame, position, source + at, low, high, group, 0)?;
            if read != from + at
                || at + width > length
                || !Self::nothing_rewrites_between(facts, &load, position, group)
            {
                return None;
            }
            if first.is_none() {
                first = Some(load);
            }
            at += width;
        }
        first
    }

    /// 帧上从 `start` 起的一段在 `position` 处的内容沿拷贝追到结果缓冲。
    fn origin(
        facts: &OriginFacts,
        frame: &FrameContents<'static>,
        position: &SsaOperation,
        start: i64,
        low: i64,
        high: i64,
        group: &IndexSet<CallKey>,
        depth: i32,
    ) -> Option<(SsaOperation, i64, i64)> {
        if depth > 8 {
            return None;
        }
        let reaching = frame.reaching_at(position, start, start + 1);
        if reaching.len() != 1 {
            return None;
        }
        let stored = &reaching[0];
        if stored.kind != FrameDefinitionKind::Store || stored.start != start {
            return None;
        }
        let value = stored.value?;
        let form = facts.form_of(value);
        let (root, displacement) = form.try_single_root()?;
        if displacement != 0 || root.kind != OriginRootKind::Memory {
            return None;
        }
        let site = facts.load_of(root.value)?;
        if site.is_store
            || site.size <= 0
            || site.values.is_empty()
            || site.size % site.values.len() as i32 != 0
        {
            return None;
        }
        let classified = facts.classify(&site.address);
        if classified.kind != AddressKind::Frame {
            return None;
        }
        let lane = site.values.iter().position(|v| *v == root.value)?;
        let width = i64::from(site.size) / site.values.len() as i64;
        let from = classified.offset + lane as i64 * width;
        if width != stored.end - stored.start {
            return None;
        }
        let load = site.operation.clone();
        if from >= low && from + width <= high {
            return if Self::is_result_of(frame, &load, from, from + width, low, high, group) {
                Some((load, from, width))
            } else {
                None
            };
        }
        // 读的是另一段帧：它得是同样成立的拷贝（同宽）。
        let (origin_op, at, same_width) =
            Self::origin(facts, frame, &load, from, low, high, group, depth + 1)?;
        if same_width == width {
            Some((origin_op, at, width))
        } else {
            None
        }
    }

    /// 从 `from`（不含）走到 `to` 的任何路径上都不经过 `writers` 里的指令。
    fn nothing_rewrites_between(
        facts: &OriginFacts,
        from: &SsaOperation,
        to: &SsaOperation,
        writers: &IndexSet<CallKey>,
    ) -> bool {
        let Some(start_block) = facts.block_of(from) else {
            return false;
        };
        let from_key = operation_match_key(from);
        let to_key = operation_match_key(to);
        let method = facts.method();
        let mut pending: VecDeque<(BlockId, usize)> = VecDeque::new();
        let mut visited: IndexSet<BlockId> = IndexSet::new();
        let first_ops = &method.blocks[&start_block].operations;
        let first_index = first_ops
            .iter()
            .position(|op| operation_match_key(op) == from_key)
            .map(|index| index + 1)
            .unwrap_or(0);
        pending.push_back((start_block, first_index));
        while let Some((block_id, start_index)) = pending.pop_front() {
            let Some(block) = method.blocks.get(&block_id) else {
                continue;
            };
            let mut open = true;
            for operation in block.operations.iter().skip(start_index) {
                let key = operation_match_key(operation);
                if key == to_key || key == from_key {
                    open = false;
                    break;
                }
                if writers.contains(&key) {
                    return false;
                }
            }
            if !open {
                continue;
            }
            let mut successors: Vec<BlockId> = block.successors.to_vec();
            for edge in block.edges.iter() {
                if let Some(target) = edge.target {
                    successors.push(target);
                }
            }
            for successor in successors {
                if method.blocks.contains_key(&successor) && visited.insert(successor) {
                    pending.push_back((successor, 0));
                }
            }
        }
        true
    }

    /// 这段帧只当过结果缓冲：没有落在它上面的存储指令；每一次读落在它里面的那几路到达的全是这组调用的结果。
    fn is_only_a_result_buffer(
        facts: &OriginFacts,
        types: &OriginTypes,
        frame: &FrameContents<'static>,
        low: i64,
        high: i64,
        group: &IndexSet<CallKey>,
    ) -> bool {
        for site in facts.sites() {
            let classified = facts.classify(&site.address);
            if classified.kind != AddressKind::Frame {
                continue;
            }
            let offset = classified.offset;
            if site.size <= 0 || site.values.is_empty() || site.size % site.values.len() as i32 != 0
            {
                // 宽度说不清的帧访问：从它的地址往上都可能碰到。
                if offset < high {
                    return false;
                }
                continue;
            }
            let width = i64::from(site.size) / site.values.len() as i64;
            for lane in 0..site.values.len() {
                let start = offset + lane as i64 * width;
                let end = start + width;
                if end <= low || start >= high {
                    continue;
                }
                if site.is_store
                    || start < low
                    || end > high
                    || !Self::is_result_of(frame, &site.operation, start, end, low, high, group)
                {
                    return false;
                }
            }
        }

        for block in facts.method().blocks.values() {
            for operation in block.operations.iter() {
                let slots = if matches!(
                    operation.opcode,
                    MachineOpcode::Call | MachineOpcode::TailCall
                ) {
                    CallSlots::registers(operation)
                } else {
                    None
                };
                for (index, input) in operation.inputs.iter().enumerate() {
                    let Some(address) = Self::frame_offset(facts, *input) else {
                        continue;
                    };
                    if address < low || address >= high {
                        continue;
                    }
                    match operation.opcode {
                        MachineOpcode::Call | MachineOpcode::TailCall => {
                            let is_x8 = slots.as_ref().is_some_and(|slots| {
                                slots.get(index).is_some_and(|s| s.as_ref() == "x8")
                            });
                            if types.is_not_passed(operation, index as i32)
                                || (group.contains(&operation_match_key(operation))
                                    && is_x8
                                    && address == low)
                            {
                                continue;
                            }
                            return false;
                        }
                        MachineOpcode::Load
                            if facts.site_of_operation(operation).is_some_and(|read| {
                                facts.classify(&read.address).kind == AddressKind::Frame
                            }) =>
                        {
                            continue;
                        }
                        MachineOpcode::Store
                            if facts.site_of_operation(operation).is_some_and(|written| {
                                index >= written.values.len()
                                    && facts.classify(&written.address).kind == AddressKind::Frame
                            }) =>
                        {
                            continue;
                        }
                        MachineOpcode::Load | MachineOpcode::Store => return false,
                        _ => {
                            // 加减常数、拷贝出来的还是帧地址；别的运算把地址变成了说不清的值。
                            if operation.outputs.is_empty()
                                || operation
                                    .outputs
                                    .iter()
                                    .any(|output| Self::frame_offset(facts, *output).is_none())
                            {
                                return false;
                            }
                            continue;
                        }
                    }
                }

                if operation.phi_inputs.iter().any(|input| {
                    Self::frame_offset(facts, input.value)
                        .is_some_and(|joined| joined >= low && joined < high)
                }) {
                    return false;
                }
            }
        }
        true
    }

    /// 变量上 `[offset, offset + width)` 的读：整颗就是变量本身；正好是一个同宽的字段就是那个字段；否则留成 `load(变量, 位移)`。
    fn access(
        variable: &Arc<SemanticExpression>,
        ty: &TypeConstraint,
        offset: i64,
        width: i32,
        size: i64,
        original: Option<&Arc<SemanticExpression>>,
        resolver: &mut AccessPathResolver,
    ) -> Arc<SemanticExpression> {
        let evidence = original
            .map(|node| node.evidence.clone())
            .unwrap_or_else(|| variable.evidence.clone());
        if offset == 0 && i64::from(width) == size {
            return variable.clone();
        }
        let TypeConstraint::ManagedValue { ty: type_key, .. } = ty else {
            return load_intrinsic(variable, offset, width, original, &evidence);
        };
        let storage = with_local_type(
            variable,
            TypeConstraint::ManagedByRef {
                ty: Some(type_key.clone()),
                evidence: evidence.clone(),
                direction: ByRefDirection::Ref,
                erased_reference: false,
            },
        );
        resolver.access_bytes = width;
        let resolved = resolver.resolve(
            &LinearAddress {
                base: Some(storage.clone()),
                terms: Arc::from(Vec::<ScaledTerm>::new()),
                offset,
                runtime_descriptor_only: false,
            },
            &TypeConstraint::unknown(evidence.clone()),
            &evidence,
        );
        resolver.access_bytes = 0;
        if let Some(field) = resolved
            && matches!(field.kind, SemanticExpressionKind::Field { .. })
            && Self::bytes(&field.ty) == width
        {
            return with_field_receiver_rebased(field, &storage, variable);
        }
        load_intrinsic(variable, offset, width, original, &evidence)
    }

    fn bytes(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => 8,
            TypeConstraint::Integer { width, .. } if *width >= 8 => width / 8,
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Float { width, .. } => width / 8,
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width >= 8 => width / 8,
                _ => 0,
            },
            _ => 0,
        }
    }
}

/// 这组调用按「有读同时看得到」并成的网（并查集）。
struct Webs {
    calls: Vec<SsaOperation>,
    parent: Vec<usize>,
}

impl Webs {
    fn new(calls: Vec<SsaOperation>) -> Self {
        let parent: Vec<usize> = (0..calls.len()).collect();
        Self { calls, parent }
    }

    fn single(&self) -> Option<usize> {
        if self.calls.is_empty() {
            return None;
        }
        // find 需要 &mut；这里用内部路径压缩的只读等价实现。
        let root = self.find_const(0);
        for index in 1..self.parent.len() {
            if self.find_const(index) != root {
                return None;
            }
        }
        Some(root)
    }

    fn find_const(&self, mut index: usize) -> usize {
        while self.parent[index] != index {
            index = self.parent[self.parent[index]];
        }
        index
    }

    fn find(&mut self, mut index: usize) -> usize {
        while self.parent[index] != index {
            let next = self.parent[index];
            index = self.parent[next];
            // 路径减半（C# Find 的双步折叠）。
            // 注：parent 已在上一步更新为祖父。
            let _ = next;
        }
        index
    }

    fn index_of(&self, call: &SsaOperation) -> usize {
        let key = operation_match_key(call);
        self.calls
            .iter()
            .position(|item| operation_match_key(item) == key)
            .expect("call in webs")
    }

    fn join(&mut self, calls: &[SsaOperation]) {
        if calls.is_empty() {
            return;
        }
        let first_root = self.find(self.index_of(&calls[0]));
        for call in calls.iter().skip(1) {
            let root = self.find(self.index_of(call));
            self.parent[root] = first_root;
        }
    }

    fn join_all(&mut self) {
        if self.calls.is_empty() {
            return;
        }
        let root0 = self.find(0);
        for index in 1..self.parent.len() {
            let root = self.find(index);
            self.parent[root] = root0;
        }
    }

    fn of(&self, calls: &[SsaOperation]) -> Option<usize> {
        let mut web: Option<usize> = None;
        for call in calls {
            let root = self.find_const(self.index_of(call));
            if let Some(other) = web
                && other != root
            {
                return None;
            }
            web = Some(root);
        }
        web
    }

    fn members(&self, web: usize) -> Vec<SsaOperation> {
        self.calls
            .iter()
            .enumerate()
            .filter(|(index, _)| self.find_const(*index) == web)
            .map(|(_, call)| call.clone())
            .collect()
    }
}

fn load_intrinsic(
    variable: &Arc<SemanticExpression>,
    offset: i64,
    width: i32,
    original: Option<&Arc<SemanticExpression>>,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(if width > 8 {
                "load.compound"
            } else {
                "load.unknown"
            }),
            arguments: Arc::from(vec![
                (**variable).clone(),
                SemanticExpression::constant(
                    ConstValue::I64(offset),
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence.clone(),
                ),
            ]),
            access: None,
            is_slot_address: false,
            access_width: width,
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::new()),
            argument_registers: Arc::from(Vec::new()),
            usage_method: None,
            usage_field: None,
        },
        ty: original
            .map(|node| node.ty.clone())
            .unwrap_or_else(|| TypeConstraint::unknown(evidence.clone())),
        evidence: evidence.clone(),
    })
}

fn with_local_type(local: &Arc<SemanticExpression>, ty: TypeConstraint) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Local {
        id,
        preferred_name,
        ssa_identity,
    } = &local.kind
    else {
        return local.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Local {
            id: *id,
            preferred_name: preferred_name.clone(),
            ssa_identity: *ssa_identity,
        },
        ty,
        evidence: local.evidence.clone(),
    })
}

fn with_call_arguments(
    call: &Arc<SemanticExpression>,
    arguments: Vec<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        receiver,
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
        ..
    } = &call.kind
    else {
        return call.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: method.clone(),
            display_name: display_name.clone(),
            receiver: receiver.clone(),
            arguments: Arc::from(arguments),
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

fn with_structure_return_none(call: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
        receiver,
        arguments,
        dispatch,
        parameter_types,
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
        ..
    } = &call.kind
    else {
        return call.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: method.clone(),
            display_name: display_name.clone(),
            receiver: receiver.clone(),
            arguments: arguments.clone(),
            dispatch: *dispatch,
            parameter_types: parameter_types.clone(),
            structure_return: None,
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

/// 解析时借来当地址用的那颗（按引用定型的）变量换回值类型的变量本身。
fn rebase(
    receiver: &Option<Arc<SemanticExpression>>,
    storage_id: i32,
    variable: &Arc<SemanticExpression>,
) -> Option<Arc<SemanticExpression>> {
    let receiver = receiver.as_ref()?;
    match &receiver.kind {
        SemanticExpressionKind::Local { id, .. } if *id == storage_id => Some(variable.clone()),
        SemanticExpressionKind::Field {
            key,
            receiver: inner,
            is_static,
        } => Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: key.clone(),
                receiver: rebase(inner, storage_id, variable),
                is_static: *is_static,
            },
            ty: receiver.ty.clone(),
            evidence: receiver.evidence.clone(),
        })),
        _ => Some(receiver.clone()),
    }
}

fn with_field_receiver_rebased(
    field: Arc<SemanticExpression>,
    storage: &Arc<SemanticExpression>,
    variable: &Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Field {
        key,
        receiver,
        is_static,
    } = &field.kind
    else {
        return field;
    };
    let storage_id = match &storage.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => return field,
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Field {
            key: key.clone(),
            receiver: rebase(receiver, storage_id, variable),
            is_static: *is_static,
        },
        ty: field.ty.clone(),
        evidence: field.evidence.clone(),
    })
}

fn next_local_id(method: &SemanticMethod) -> i32 {
    // NOTE(port): C# `HfaReturnUseFolding.NextLocalId`（F6 未以该名落地）；同口径本地实现。
    let mut max = -1;
    for expression in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
        .flat_map(SemanticExpressionWalk::all_statement)
    {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            max = max.max(*id);
        }
    }
    max + 1
}
