//! Port of `Khymics.Decompiler/Semantics/OriginSnapshotForwarding.cs`.
//!
//! 帧模型的第一块（docs/ORIGIN_ENGINE.md M4）：帧上整块拷贝出来的快照。
//! `memcpy(帧[K, K+n), 源, n)` 之后，从这段帧区间里再拷出去的那几个字节就是源的对应字节——
//! 前提是到读的那一点为止，每条路上这段区间最后一次被写就是这次拷贝，而且源在其间没被改过。
//!
//! NOTE(port): `SemanticFlow.ReversePostOrder/Predecessors`（Wave 0 未落地）本地镜像
//! （后继走 `SemanticReachability.successors`，含异常边）；`AccessPathFolding.WithBlocks`
//! 本地镜像 `with_blocks`。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSourceKind;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::access_path_folding::AccessPathFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_flow::SemanticFlow;
use crate::analysis::origins::linear_form::{LinearForm, OriginRoot};
use crate::analysis::origins::origin_analysis::{AddressKind, MemorySite, OriginFacts};
use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::origins::origin_types::{OriginTypes, RuntimeKind};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Effect {
    None,
    Copy,
    Fill,
    Store,
    Call,
}

struct Snapshot {
    id: i32,
    start: i64,
    size: i64,
    source: SemanticExpression,
    #[allow(dead_code)]
    source_form: LinearForm,
    source_root: OriginRoot,
    static_source: bool,
}

pub struct OriginSnapshotForwarding;

impl OriginSnapshotForwarding {
    pub fn apply(
        method: SemanticMethod,
        facts: &OriginFacts,
        types: &OriginTypes,
        trace: bool,
    ) -> SemanticMethod {
        // 第一遍：每条语句对内存做了什么（地址按线性形）。
        let mut copies: Vec<(
            i32,
            usize,
            Option<LinearForm>,
            Option<LinearForm>,
            i64,
            SemanticExpression,
        )> = Vec::new();
        let mut frame_writes: Vec<(i64, i64)> = Vec::new();
        let mut escaped: Vec<i64> = Vec::new();
        let mut exposed_roots: IndexSet<OriginRoot> = IndexSet::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let sized_copy = matches!(Self::classify(statement), Effect::Copy)
                    && Self::effect_call(statement).is_some_and(|call| {
                        matches!(&call.kind, SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                            if arguments.len() == 3
                                && SemanticConstants::try_int64(&arguments[2]).is_some_and(|size| size > 0))
                    });
                match Self::classify(statement) {
                    Effect::Copy if sized_copy => {
                        let call = Self::effect_call(statement).expect("copy call");
                        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind
                        else {
                            continue;
                        };
                        if let Some(size) = SemanticConstants::try_int64(&arguments[2]) {
                            copies.push((
                                block.id,
                                index,
                                OriginScope::form_of(&arguments[0]),
                                OriginScope::form_of(&arguments[1]),
                                size,
                                arguments[1].clone(),
                            ));
                        }
                    }
                    Effect::Copy | Effect::Fill => {
                        let call = Self::effect_call(statement).expect("call");
                        let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &call.kind
                        else {
                            continue;
                        };
                        if !arguments.is_empty()
                            && let Some(unsized_form) = OriginScope::form_of(&arguments[0])
                        {
                            let classified = facts.classify(&unsized_form);
                            if classified.kind == AddressKind::Frame {
                                frame_writes.push((classified.offset, i64::MAX));
                            }
                        }
                        if name.as_ref() == "call.memset"
                            && arguments.len() == 3
                            && let Some(fill_size) = SemanticConstants::try_int64(&arguments[2])
                            && let Some(fill_form) = OriginScope::form_of(&arguments[0])
                        {
                            let classified = facts.classify(&fill_form);
                            if classified.kind == AddressKind::Frame {
                                frame_writes
                                    .push((classified.offset, classified.offset + fill_size));
                            }
                        }
                    }
                    Effect::Store => {
                        let SemanticStatementKind::StoreIntrinsic {
                            arguments,
                            value_count,
                            ..
                        } = &statement.kind
                        else {
                            continue;
                        };
                        if let Some(site) = Self::store_site(statement, facts) {
                            let classified = facts.classify(&site.address);
                            if classified.kind == AddressKind::Frame {
                                frame_writes.push((
                                    classified.offset,
                                    classified.offset + i64::from(site.size.max(1)),
                                ));
                            }
                        }
                        let take = (*value_count).max(1) as usize;
                        for value in arguments.iter().take(take) {
                            Self::expose(value, facts, &mut escaped, &mut exposed_roots);
                        }
                    }
                    Effect::Call => {
                        for argument in Self::call_arguments(statement) {
                            Self::expose(&argument, facts, &mut escaped, &mut exposed_roots);
                        }
                    }
                    Effect::None => {}
                }

                if let SemanticStatementKind::Return {
                    value: Some(returned),
                    ..
                } = &statement.kind
                {
                    Self::expose(returned, facts, &mut escaped, &mut exposed_roots);
                }
            }
        }

        // 候选快照：目的是帧区间、源是按地址传入的值或静态存储块里的地址；这段帧区间除了正好整段的快照拷贝之外没被写过，地址也没交出去。
        let mut snapshots: Vec<Snapshot> = Vec::new();
        let mut writers: IndexMap<(i32, usize), i32> = IndexMap::new();
        for (block_id, index, target, source, size, source_expression) in &copies {
            let (Some(target), Some(source)) = (target, source) else {
                continue;
            };
            let region = facts.classify(target);
            if region.kind != AddressKind::Frame {
                continue;
            }
            let from = facts.classify(source);
            if from.kind != AddressKind::Rooted {
                continue;
            }
            let owner = types.type_of(from.base);
            if !matches!(
                owner.runtime,
                Some(RuntimeKind::ValuePointer | RuntimeKind::StaticStorage)
            ) {
                continue;
            }
            let start = region.offset;
            let end = start + size;
            if escaped
                .iter()
                .any(|address| *address >= start && *address < end)
                || frame_writes
                    .iter()
                    .any(|(write_start, write_end)| *write_start < end && start < *write_end)
                || copies.iter().any(|other| {
                    other.2.as_ref().is_some_and(|other_target| {
                        let other_region = facts.classify(other_target);
                        other_region.kind == AddressKind::Frame
                            && other_region.offset < end
                            && start < other_region.offset + other.4
                            && (other_region.offset != start || other.4 != *size)
                    })
                })
            {
                continue;
            }
            let snapshot = Snapshot {
                id: snapshots.len() as i32,
                start,
                size: *size,
                source: source_expression.clone(),
                source_form: source.clone(),
                source_root: from.base,
                static_source: owner.runtime == Some(RuntimeKind::StaticStorage),
            };
            writers.insert((*block_id, *index), snapshot.id);
            snapshots.push(snapshot);
        }

        if snapshots.is_empty() {
            return method;
        }

        // 第二遍：沿控制流的必经分析。
        let blocks: IndexMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let order = SemanticFlow::reverse_post_order(&method, None);
        let predecessors = SemanticFlow::predecessors(&method, true, None);
        let mut exit: IndexMap<i32, IndexSet<i32>> = IndexMap::new();
        let entry_of = |block_id: i32, exit: &IndexMap<i32, IndexSet<i32>>| -> IndexSet<i32> {
            let mut joined: Option<IndexSet<i32>> = None;
            if let Some(preds) = predecessors.get(&block_id) {
                for predecessor in preds {
                    let Some(state) = exit.get(predecessor) else {
                        continue;
                    };
                    match &mut joined {
                        None => joined = Some(state.clone()),
                        Some(current) => {
                            current.retain(|id| state.contains(id));
                        }
                    }
                }
            }
            if block_id == method.entry_block_id || joined.is_none() {
                IndexSet::new()
            } else {
                joined.unwrap()
            }
        };

        for _round in 0..64 {
            let mut changed = false;
            for block_id in &order {
                let mut valid = entry_of(*block_id, &exit);
                for (index, statement) in blocks[block_id].statements.iter().enumerate() {
                    Self::transfer(
                        statement,
                        (*block_id, index),
                        &mut valid,
                        &snapshots,
                        &writers,
                        facts,
                        types,
                        &exposed_roots,
                    );
                }
                let before = exit.get(block_id);
                if before.is_none_or(|before| before != &valid) {
                    exit.insert(*block_id, valid);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // 第三遍：从快照区间里再拷出去的，源换成「快照的源 + 区间内位移」。
        let mut remaining: IndexMap<i32, i32> = IndexMap::new();
        let mut forwarded: IndexMap<(i32, usize), SemanticStatement> = IndexMap::new();
        for block_id in &order {
            let mut valid = entry_of(*block_id, &exit);
            for (index, statement) in blocks[block_id].statements.iter().enumerate() {
                let key = (*block_id, index);
                if !writers.contains_key(&key)
                    && Self::classify(statement) == Effect::Copy
                    && let Some(call) = Self::effect_call(statement)
                {
                    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind
                    else {
                        continue;
                    };
                    if arguments.len() == 3
                        && let Some(size) = SemanticConstants::try_int64(&arguments[2])
                        && let Some(from) = OriginScope::form_of(&arguments[1])
                    {
                        let read = facts.classify(&from);
                        if read.kind == AddressKind::Frame
                            && let Some(snapshot) = snapshots.iter().find(|item| {
                                read.offset >= item.start
                                    && read.offset + size <= item.start + item.size
                            })
                        {
                            if valid.contains(&snapshot.id)
                                && let SemanticStatementKind::Expression { value } = &statement.kind
                            {
                                let inner = read.offset - snapshot.start;
                                let replaced = if inner == 0 {
                                    snapshot.source.clone()
                                } else {
                                    SemanticExpression {
                                        kind: SemanticExpressionKind::Binary {
                                            operator: Arc::from("+"),
                                            left: Arc::new(snapshot.source.clone()),
                                            right: Arc::new(SemanticExpression::constant(
                                                khymics_core::ir::ConstValue::I64(inner),
                                                TypeConstraint::Integer {
                                                    width: 64,
                                                    signedness: Signedness::Unknown,
                                                    evidence: arguments[1].evidence.clone(),
                                                    is_character: false,
                                                    is_zero_literal: false,
                                                },
                                                arguments[1].evidence.clone(),
                                            )),
                                        },
                                        ty: arguments[1].ty.clone(),
                                        evidence: arguments[1].evidence.clone(),
                                    }
                                };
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
                                } = &call.kind
                                else {
                                    continue;
                                };
                                let new_call = Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                        name: name.clone(),
                                        arguments: Arc::from(vec![
                                            arguments[0].clone(),
                                            replaced,
                                            arguments[2].clone(),
                                        ]),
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
                                    ty: value.ty.clone(),
                                    evidence: value.evidence.clone(),
                                });
                                forwarded.insert(
                                    key,
                                    SemanticStatement {
                                        kind: SemanticStatementKind::Expression { value: new_call },
                                        evidence: statement.evidence.clone(),
                                    },
                                );
                                if trace {
                                    eprintln!(
                                        "[origin-land] {} 从帧上的快照（{} 字节）里拷 {} 字节 → 直接取自源 + {}",
                                        method.method, snapshot.size, size, inner
                                    );
                                }
                                let _ = name;
                            } else {
                                *remaining.entry(snapshot.id).or_insert(0) += 1;
                            }
                        }
                    }
                }
                Self::transfer(
                    statement,
                    key,
                    &mut valid,
                    &snapshots,
                    &writers,
                    facts,
                    types,
                    &exposed_roots,
                );
            }
        }

        if forwarded.is_empty() {
            return method;
        }

        // 还有没解析的读（load 访存点落在区间里）时快照留着。
        for site in facts.sites() {
            if !site.is_store {
                let loaded = facts.classify(&site.address);
                if loaded.kind == AddressKind::Frame {
                    for snapshot in snapshots.iter().filter(|item| {
                        loaded.offset < item.start + item.size
                            && item.start < loaded.offset + i64::from(site.size.max(1))
                    }) {
                        *remaining.entry(snapshot.id).or_insert(0) += 1;
                    }
                }
            }
        }

        let blocks: Vec<SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let mut statements: Vec<SemanticStatement> = Vec::new();
                for (index, statement) in block.statements.iter().enumerate() {
                    let key = (block.id, index);
                    if let Some(writer_id) = writers.get(&key)
                        && !remaining.contains_key(writer_id)
                    {
                        continue;
                    }
                    statements.push(
                        forwarded
                            .get(&key)
                            .cloned()
                            .unwrap_or_else(|| statement.clone()),
                    );
                }
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        AccessPathFolding::with_blocks(&method, blocks)
    }

    #[allow(clippy::too_many_arguments)]
    fn transfer(
        statement: &SemanticStatement,
        at: (i32, usize),
        valid: &mut IndexSet<i32>,
        snapshots: &[Snapshot],
        writers: &IndexMap<(i32, usize), i32>,
        facts: &OriginFacts,
        types: &OriginTypes,
        exposed_roots: &IndexSet<OriginRoot>,
    ) {
        if let Some(written_id) = writers.get(&at) {
            let written_start = snapshots[*written_id as usize].start;
            valid.retain(|id| snapshots[*id as usize].start != written_start);
            valid.insert(*written_id);
            return;
        }
        if valid.is_empty() {
            return;
        }
        match Self::classify(statement) {
            Effect::Copy | Effect::Fill => {
                let call = Self::effect_call(statement).expect("call");
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &call.kind else {
                    return;
                };
                if !arguments.is_empty() {
                    Self::clobber(
                        OriginScope::form_of(&arguments[0]).as_ref(),
                        valid,
                        snapshots,
                        facts,
                        types,
                        exposed_roots,
                    );
                }
            }
            Effect::Store => {
                let address = Self::store_site(statement, facts).map(|site| site.address);
                Self::clobber(
                    address.as_ref(),
                    valid,
                    snapshots,
                    facts,
                    types,
                    exposed_roots,
                );
            }
            Effect::Call => {
                // 被调方可以改静态存储；按地址传入的值只有交给了它（或地址早已外泄）才改得到。
                let mut passed: IndexSet<OriginRoot> = IndexSet::new();
                for argument in Self::call_arguments(statement) {
                    if let Some(form) = OriginScope::form_of(&argument) {
                        let classified = facts.classify(&form);
                        if classified.kind == AddressKind::Rooted {
                            passed.insert(classified.base);
                        }
                    }
                }
                valid.retain(|id| {
                    let snapshot = &snapshots[*id as usize];
                    !(snapshot.static_source
                        || passed.contains(&snapshot.source_root)
                        || exposed_roots.contains(&snapshot.source_root))
                });
            }
            Effect::None => {}
        }
    }

    fn clobber(
        address: Option<&LinearForm>,
        valid: &mut IndexSet<i32>,
        snapshots: &[Snapshot],
        facts: &OriginFacts,
        types: &OriginTypes,
        exposed_roots: &IndexSet<OriginRoot>,
    ) {
        let Some(address) = address else {
            // 写到哪儿说不清：帧区间没外泄，碰不到；源可能被碰到。
            valid.clear();
            return;
        };
        let written = facts.classify(address);
        if written.kind == AddressKind::Rooted {
            let owner = types.type_of(written.base);
            valid.retain(|id| {
                let snapshot = &snapshots[*id as usize];
                !(snapshot.source_root == written.base
                    || snapshot.static_source && owner.runtime == Some(RuntimeKind::StaticStorage)
                    || !owner.is_known() && exposed_roots.contains(&snapshot.source_root))
            });
        } else if !matches!(written.kind, AddressKind::Frame | AddressKind::StackRegion) {
            valid.clear();
        }
    }

    fn classify(statement: &SemanticStatement) -> Effect {
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            return Effect::Store;
        }
        if let SemanticStatementKind::Expression { value } = &statement.kind
            && let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &value.kind
        {
            if matches!(name.as_ref(), "call.memcpy" | "call.memmove") {
                return Effect::Copy;
            }
            if name.as_ref() == "call.memset" {
                return Effect::Fill;
            }
        }
        let has_call = SemanticExpressionWalk::roots(statement)
            .iter()
            .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
            .any(|node| Self::is_call(&node));
        if has_call { Effect::Call } else { Effect::None }
    }

    fn effect_call(statement: &SemanticStatement) -> Option<SemanticExpression> {
        if let SemanticStatementKind::Expression { value } = &statement.kind
            && matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
        {
            return Some((**value).clone());
        }
        None
    }

    fn is_call(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
        ) || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call."))
    }

    fn call_arguments(statement: &SemanticStatement) -> Vec<SemanticExpression> {
        let mut result = Vec::new();
        for node in SemanticExpressionWalk::roots(statement)
            .iter()
            .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
        {
            match &node.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    receiver,
                    ..
                } => {
                    result.extend(arguments.iter().cloned());
                    if let Some(receiver) = receiver {
                        result.push((**receiver).clone());
                    }
                }
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    result.extend(arguments.iter().cloned());
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.starts_with("call.") => {
                    result.extend(arguments.iter().cloned());
                }
                _ => {}
            }
        }
        result
    }

    /// 一颗交出去的值若是地址：帧上的记下位移，某个根上的记下那个根。
    fn expose(
        value: &SemanticExpression,
        facts: &OriginFacts,
        escaped: &mut Vec<i64>,
        roots: &mut IndexSet<OriginRoot>,
    ) {
        let Some(form) = OriginScope::form_of(value) else {
            return;
        };
        let address = facts.classify(&form);
        if address.kind == AddressKind::Frame {
            escaped.push(address.offset);
        } else if address.kind == AddressKind::Rooted {
            roots.insert(address.base);
        }
    }

    fn store_site(statement: &SemanticStatement, facts: &OriginFacts) -> Option<MemorySite> {
        let mut found: Option<MemorySite> = None;
        for item in statement.evidence.items() {
            if item.source_kind != EvidenceSourceKind::Instruction {
                continue;
            }
            let Some(address) = item.address_start else {
                continue;
            };
            for site in facts.sites_at(address) {
                if !site.is_store {
                    continue;
                }
                if let Some(existing) = &found
                    && (existing.block != site.block
                        || existing.operation.address != site.operation.address
                        || existing.operation.source_operation != site.operation.source_operation)
                {
                    return None;
                }
                found = Some(site);
            }
        }
        found
    }
}
