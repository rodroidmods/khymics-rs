//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.LaneReads.cs`.
//!
//! 别的折叠都收不掉、一直留到语义阶段末尾的 lane 读：按「它读的是那颗值的哪几个字节」解。
//!
//! `SplitPackedVectorLocals`（SROA）与 `MaterializePackedInsertLanes`（ANF 物化，
//! Slice 文件）均已 port。`ResolveCursorSlot` 已接线
//! `ArrayAddressing::collect_byte_cursors` / `try_slot`（F2 已落地）。
//! `LaneReader` 的 `Rewrite`/`Read`/`Bytes`/`Taken`/`LowBytes`
//! 与各收集器已 port。
//! 签名变化：`LaneReader` 内部状态改 RefCell（map 回调需 Fn）；`rewrite` 收
//! `&Cell<i32>` 计数器。`resolve_leftover_lane_reads` 公共签名不变。

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::{AccessPathFolding, AccessPathFoldingResult};
use super::access_path_resolver::AccessPathResolver;
use super::array_addressing::ArrayAddressing;
use super::bit_pieces::BitPieces;
use super::linear_address::AddressEvaluator;
use super::semantic_resolvers::{
    IConstantMemoryReader, IConstructorSignatureLookup, IInstanceFieldLookup, IValueTypePartLookup,
    InstanceFieldBinding,
};
use super::value_image_decoding::ValueImageDecoding;

const LANE_HELD: &str = "load.compound_part.held";
const LANE_HELD_REGISTER: &str = "load.register_lane.held";
const LANE_HELD_UNKNOWN: &str = "load.unknown.held";
const REGISTER_LANE_BYTES: i32 = 8;

impl AccessPathFolding {
    /// 别的折叠都收不掉、一直留到语义阶段末尾的 lane 读。
    pub fn resolve_leftover_lane_reads(
        mut method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
        memory: Option<Arc<dyn IConstantMemoryReader>>,
        outer_definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> AccessPathFoldingResult {
        let Some(lookup) = lookup else {
            return AccessPathFoldingResult { method, folded: 0 };
        };
        let has_candidate = |m: &SemanticMethod| {
            m.blocks.iter().flat_map(|b| b.statements.iter()).any(|s| {
                SemanticExpressionWalk::all_statement(s).iter().any(|node| {
                    Self::is_lane_read(node)
                        || Self::is_packed_vector_load_candidate(node)
                        || Self::is_field_of_insert(node)
                        || Self::is_scalar_convert_of_packed(node)
                        || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat"))
                })
            })
        };
        if !has_candidate(&method) {
            return AccessPathFoldingResult { method, folded: 0 };
        }
        let context = method.method.declaring_type.clone();
        let mut folded = 0i32;
        // 跨分支 SLP 向量化局部 SROA（C# 以返回同一对象判无变化；Rust 以 folded 是否增长判）。
        let before_sroa = folded;
        let sroa = Self::split_packed_vector_locals(
            method.clone(),
            &lookup,
            &context,
            &memory,
            &mut folded,
        );
        if folded != before_sroa {
            method = sroa;
            if !has_candidate(&method) {
                return AccessPathFoldingResult { method, folded };
            }
        }
        method = Self::run_lane_reader_pass(
            method,
            &lookup,
            &context,
            memory.clone(),
            outer_definitions,
            &mut folded,
        );
        if method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .any(|s| {
                SemanticExpressionWalk::all_statement(s).iter().any(|node| {
                    Self::is_lane_read(node) || Self::is_packed_vector_load_candidate(node)
                })
            })
        {
            // `MaterializePackedInsertLanes`（Slice 文件实现）。
            let materialized =
                Self::materialize_packed_insert_lanes(method.clone(), false, true, false);
            if materialized.blocks.len() == method.blocks.len() {
                let before_retry = folded;
                let mut retry_folded = folded;
                let retried = Self::run_lane_reader_pass(
                    materialized,
                    &lookup,
                    &context,
                    memory.clone(),
                    outer_definitions,
                    &mut retry_folded,
                );
                if retry_folded > before_retry {
                    method = retried;
                    folded = retry_folded;
                }
            }
        }
        AccessPathFoldingResult { method, folded }
    }

    /// 标量替换（SROA）：C# `SplitPackedVectorLocals` 原式。
    fn split_packed_vector_locals(
        method: SemanticMethod,
        lookup: &Arc<dyn IInstanceFieldLookup>,
        context: &TypeKey,
        memory: &Option<Arc<dyn IConstantMemoryReader>>,
        folded: &mut i32,
    ) -> SemanticMethod {
        let resolver = AccessPathResolver::new(lookup.clone(), Some(context.clone()));
        let mut defs: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut lane_reads: IndexMap<i32, HashSet<i64>> = IndexMap::new();
        let mut disqualified: HashSet<i32> = HashSet::new();
        let mut next_local: i32 = 0;
        let nested_base = semantic_local_renumbering_base();

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    defs.entry(*id).or_default().push(value.clone());
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::Local { id, .. } if *id < nested_base => {
                            next_local = next_local.max(id + 1);
                        }
                        SemanticExpressionKind::Lambda { .. } => {
                            for captured in SemanticExpressionWalk::all(Some(&node)) {
                                if let SemanticExpressionKind::Local { id, .. } = &captured.kind {
                                    disqualified.insert(*id);
                                }
                            }
                        }
                        SemanticExpressionKind::Unary { operator, operand }
                            if matches!(&operand.kind, SemanticExpressionKind::Local { .. })
                                && (operator.to_lowercase().contains("addr")
                                    || matches!(operator.as_ref(), "&" | "ref" | "out")) =>
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                                disqualified.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Call {
                            arguments,
                            parameter_types,
                            ..
                        } if !arguments.is_empty() && !parameter_types.is_empty() => {
                            for i in 0..arguments.len().min(parameter_types.len()) {
                                if let SemanticExpressionKind::Local { id, .. } = &arguments[i].kind
                                    && matches!(
                                        parameter_types[i],
                                        TypeConstraint::ManagedByRef { .. }
                                    )
                                {
                                    disqualified.insert(*id);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        let mut lane_widths: IndexMap<i32, i32> = IndexMap::new();
        let mut consumer_lane_types: IndexMap<i32, IndexMap<i64, TypeConstraint>> = IndexMap::new();

        fn record_consumer_type(
            consumer_lane_types: &mut IndexMap<i32, IndexMap<i64, TypeConstraint>>,
            id: i32,
            lane: i64,
            consumer_type: &TypeConstraint,
        ) {
            if matches!(consumer_type, TypeConstraint::Unknown { .. }) {
                return;
            }
            let map = consumer_lane_types.entry(id).or_default();
            match map.get(&lane) {
                None => {
                    map.insert(lane, consumer_type.clone());
                }
                Some(existing)
                    if matches!(existing, TypeConstraint::Enum { .. })
                        && matches!(consumer_type, TypeConstraint::Integer { .. }) =>
                {
                    map.insert(lane, consumer_type.clone());
                }
                _ => {}
            }
        }

        fn record_lane(
            lane_widths: &mut IndexMap<i32, i32>,
            lane_reads: &mut IndexMap<i32, HashSet<i64>>,
            disqualified: &mut HashSet<i32>,
            id: i32,
            lane: i64,
            width: i32,
        ) {
            if let Some(existing) = lane_widths.get(&id).copied()
                && existing != width
            {
                disqualified.insert(id);
                return;
            }
            lane_widths.insert(id, width);
            lane_reads.entry(id).or_default().insert(lane);
        }

        fn is_four_byte_new_object_arg(
            new_obj: &SemanticExpression,
            arg_index: usize,
            resolver: &AccessPathResolver,
            lookup: &dyn IInstanceFieldLookup,
            context: &TypeKey,
        ) -> bool {
            let SemanticExpressionKind::NewObject {
                object_type,
                arguments,
                parameter_types,
                members,
                ..
            } = &new_obj.kind
            else {
                return false;
            };
            if !parameter_types.is_empty() && arg_index < parameter_types.len() {
                return resolver.slot_width(&parameter_types[arg_index]) == Some(4);
            }
            members.is_empty()
                && lookup
                    .complete_unboxed_instance_fields(object_type, Some(context))
                    .is_some_and(|fields| {
                        !fields.is_empty()
                            && fields.len() == arguments.len()
                            && fields.iter().all(|(_, binding)| {
                                matches!(binding.ty, TypeConstraint::Float { width: 32, .. })
                            })
                    })
        }

        fn lane_read_parts(node: &Arc<SemanticExpression>) -> Option<(i32, i64)> {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &node.kind
            else {
                return None;
            };
            if name.as_ref() != "load.compound_part" || arguments.len() != 2 {
                return None;
            }
            let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
                return None;
            };
            let lane = AccessPathFacts::try_integer(&arguments[1])?;
            if lane < 0 {
                return None;
            }
            Some((*id, lane))
        }

        let mut explicit_lane_read_locals: HashSet<i32> = HashSet::new();
        let mut has_high_lane_read: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let Some((id, lane)) = lane_read_parts(&node) {
                        explicit_lane_read_locals.insert(id);
                        if lane >= 1 {
                            has_high_lane_read.insert(id);
                        }
                    }
                }
            }
        }

        let mut copy_edges: IndexMap<i32, HashSet<i32>> = IndexMap::new();
        let mut copy_sources: IndexMap<i32, HashSet<i32>> = IndexMap::new();
        fn is_packed_direct_float(
            loc: &SemanticExpression,
            has_high_lane_read: &HashSet<i32>,
        ) -> bool {
            match &loc.ty {
                TypeConstraint::Float { width, .. } if *width >= 64 => true,
                TypeConstraint::Float { .. } => matches!(
                    &loc.kind,
                    SemanticExpressionKind::Local { id, .. } if has_high_lane_read.contains(id)
                ),
                _ => false,
            }
        }
        fn is_packable_copy_local(ty: &TypeConstraint) -> bool {
            matches!(ty, TypeConstraint::Float { width, .. } if *width >= 64)
                || matches!(ty, TypeConstraint::Unknown { .. })
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                let mut lane_read_count: IndexMap<i32, i32> = IndexMap::new();
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id: copy_target_id, ..
                    } = &target.kind
                    && let SemanticExpressionKind::Local {
                        id: copy_source_id, ..
                    } = &value.kind
                    && copy_target_id != copy_source_id
                    && is_packable_copy_local(&target.ty)
                    && is_packable_copy_local(&value.ty)
                {
                    *lane_read_count.entry(*copy_source_id).or_insert(0) += 1;
                    copy_edges
                        .entry(*copy_source_id)
                        .or_default()
                        .insert(*copy_target_id);
                    copy_sources
                        .entry(*copy_target_id)
                        .or_default()
                        .insert(*copy_source_id);
                }

                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let Some((id, lane)) = lane_read_parts(&node)
                        && let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } =
                            &node.kind
                    {
                        let width = if *access_width > 0 {
                            *access_width
                        } else if resolver.slot_width(&node.ty) == Some(8) {
                            8
                        } else {
                            4
                        };
                        *lane_read_count.entry(id).or_insert(0) += 1;
                        explicit_lane_read_locals.insert(id);
                        record_lane(
                            &mut lane_widths,
                            &mut lane_reads,
                            &mut disqualified,
                            id,
                            lane,
                            width,
                        );
                        record_consumer_type(&mut consumer_lane_types, id, lane, &node.ty.clone());
                    }
                }

                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: direct_id, .. } = &value.kind
                    && is_packed_direct_float(value, &has_high_lane_read)
                    && resolver.slot_width(&target.ty) == Some(4)
                    && !super::wide_access_evidence::WideAccessEvidence::read(&target.evidence)
                        .is_some_and(|(w, _)| w > 4)
                    && !super::wide_access_evidence::WideAccessEvidence::read(&statement.evidence)
                        .is_some_and(|(w, _)| w > 4)
                {
                    *lane_read_count.entry(*direct_id).or_insert(0) += 1;
                    record_lane(
                        &mut lane_widths,
                        &mut lane_reads,
                        &mut disqualified,
                        *direct_id,
                        0,
                        4,
                    );
                    record_consumer_type(
                        &mut consumer_lane_types,
                        *direct_id,
                        0,
                        &target.ty.clone(),
                    );
                }

                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::Call {
                            arguments,
                            parameter_types,
                            ..
                        } if !arguments.is_empty() && !parameter_types.is_empty() => {
                            for idx in 0..arguments.len().min(parameter_types.len()) {
                                if let SemanticExpressionKind::Local { id, .. } =
                                    &arguments[idx].kind
                                    && is_packed_direct_float(
                                        &Arc::new(arguments[idx].clone()),
                                        &has_high_lane_read,
                                    )
                                    && resolver.slot_width(&parameter_types[idx]) == Some(4)
                                {
                                    *lane_read_count.entry(*id).or_insert(0) += 1;
                                    record_lane(
                                        &mut lane_widths,
                                        &mut lane_reads,
                                        &mut disqualified,
                                        *id,
                                        0,
                                        4,
                                    );
                                    let param_ty = parameter_types[idx].clone();
                                    record_consumer_type(
                                        &mut consumer_lane_types,
                                        *id,
                                        0,
                                        &param_ty,
                                    );
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject { arguments, .. } => {
                            for idx in 0..arguments.len() {
                                if let SemanticExpressionKind::Local { id, .. } =
                                    &arguments[idx].kind
                                    && is_packed_direct_float(
                                        &Arc::new(arguments[idx].clone()),
                                        &has_high_lane_read,
                                    )
                                    && is_four_byte_new_object_arg(
                                        &node, idx, &resolver, &**lookup, context,
                                    )
                                {
                                    *lane_read_count.entry(*id).or_insert(0) += 1;
                                    record_lane(
                                        &mut lane_widths,
                                        &mut lane_reads,
                                        &mut disqualified,
                                        *id,
                                        0,
                                        4,
                                    );
                                    if let SemanticExpressionKind::NewObject {
                                        parameter_types, ..
                                    } = &node.kind
                                        && idx < parameter_types.len()
                                    {
                                        let param_ty = parameter_types[idx].clone();
                                        record_consumer_type(
                                            &mut consumer_lane_types,
                                            *id,
                                            0,
                                            &param_ty,
                                        );
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }

                let mut total_read_count: IndexMap<i32, i32> = IndexMap::new();
                let assign_target: Option<Arc<SemanticExpression>> = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        Some(target.clone())
                    }
                    _ => None,
                };
                let mut skipped_assign_target = false;
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        if !skipped_assign_target
                            && assign_target
                                .as_ref()
                                .is_some_and(|at| Arc::ptr_eq(&node, at))
                        {
                            skipped_assign_target = true;
                            continue;
                        }
                        *total_read_count.entry(*id).or_insert(0) += 1;
                    }
                }
                for (id, total) in total_read_count {
                    if total > lane_read_count.get(&id).copied().unwrap_or(0) {
                        disqualified.insert(id);
                    }
                }
            }
        }

        loop {
            let mut changed = false;
            let edges_snapshot: Vec<(i32, Vec<i32>)> = copy_edges
                .iter()
                .map(|(src, targets)| (*src, targets.iter().copied().collect::<Vec<_>>()))
                .collect();
            for (src, targets) in edges_snapshot {
                if disqualified.contains(&src) {
                    continue;
                }
                for dst in targets {
                    if disqualified.contains(&dst) || !defs.contains_key(&dst) {
                        if disqualified.insert(src) {
                            changed = true;
                        }
                        break;
                    }
                    if explicit_lane_read_locals.contains(&dst)
                        && explicit_lane_read_locals.insert(src)
                    {
                        changed = true;
                    }
                    if let (Some(dst_width), Some(dst_lanes)) = (
                        lane_widths.get(&dst).copied(),
                        lane_reads.get(&dst).cloned(),
                    ) {
                        for lane in dst_lanes {
                            let had = lane_reads
                                .get(&src)
                                .is_some_and(|existing| existing.contains(&lane));
                            record_lane(
                                &mut lane_widths,
                                &mut lane_reads,
                                &mut disqualified,
                                src,
                                lane,
                                dst_width,
                            );
                            if disqualified.contains(&src) {
                                changed = true;
                                break;
                            }
                            if !had {
                                changed = true;
                            }
                        }
                        if disqualified.contains(&src) {
                            break;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }

        let memory_ref: Option<&dyn IConstantMemoryReader> = memory.as_deref();
        let mut candidates: HashSet<i32> = HashSet::new();
        for (local_id, lanes) in &lane_reads {
            if !disqualified.contains(local_id)
                && explicit_lane_read_locals.contains(local_id)
                && !lanes.is_empty()
                && lane_widths.contains_key(local_id)
                && defs.get(local_id).is_some_and(|local_defs| {
                    !local_defs.is_empty()
                        && local_defs
                            .iter()
                            .all(|def| Self::is_pure_packed_tree(def, lanes.len() == 1, memory_ref))
                })
            {
                candidates.insert(*local_id);
            }
        }

        let mut inferred_lane_types: IndexMap<i32, IndexMap<i64, TypeConstraint>> = IndexMap::new();
        loop {
            let mut changed = false;
            for local_id in candidates.iter().copied().collect::<Vec<_>>() {
                if copy_edges.get(&local_id).is_some_and(|targets| {
                    targets.iter().any(|target| !candidates.contains(target))
                }) {
                    candidates.remove(&local_id);
                    changed = true;
                    continue;
                }
                let lane_width = lane_widths[&local_id];
                let lanes: HashSet<i64> = lane_reads[&local_id].clone();
                let local_defs: Vec<Arc<SemanticExpression>> = defs[&local_id].clone();
                let mut lane_types: IndexMap<i64, TypeConstraint> = inferred_lane_types
                    .get(&local_id)
                    .cloned()
                    .unwrap_or_default();
                let consumer_types_for_local = consumer_lane_types.get(&local_id).cloned();
                let mut ok = true;
                for def in &local_defs {
                    if let SemanticExpressionKind::Local { id: src_id, .. } = &def.kind
                        && candidates.contains(src_id)
                    {
                        if let Some(src_types) = inferred_lane_types.get(src_id).cloned() {
                            for lane in &lanes {
                                if let Some(st) = src_types.get(lane) {
                                    let should = match lane_types.get(lane) {
                                        None => true,
                                        Some(cur) => {
                                            (matches!(cur, TypeConstraint::Unknown { .. })
                                                && !matches!(st, TypeConstraint::Unknown { .. }))
                                                || (matches!(cur, TypeConstraint::Integer { .. })
                                                    && matches!(st, TypeConstraint::Float { .. }))
                                        }
                                    };
                                    if should {
                                        lane_types.insert(*lane, st.clone());
                                        changed = true;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    for lane in &lanes {
                        let expected = consumer_types_for_local.as_ref().and_then(|m| m.get(lane));
                        let Some(extracted) = Self::try_extract_packed_lane(
                            def, *lane, lane_width, &resolver, &**lookup, context, expected,
                            memory_ref,
                        ) else {
                            ok = false;
                            break;
                        };
                        let is_zero_fallback = matches!(
                            def.kind,
                            SemanticExpressionKind::Constant { .. }
                        ) || matches!(&def.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty());
                        let should = match lane_types.get(lane) {
                            None => true,
                            Some(cur) => {
                                !is_zero_fallback
                                    && ((matches!(cur, TypeConstraint::Unknown { .. })
                                        && !matches!(extracted.ty, TypeConstraint::Unknown { .. }))
                                        || (matches!(cur, TypeConstraint::Integer { .. })
                                            && matches!(
                                                extracted.ty,
                                                TypeConstraint::Float { .. }
                                            )))
                            }
                        };
                        if should {
                            lane_types.insert(*lane, extracted.ty.clone());
                            changed = true;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
                inferred_lane_types.insert(local_id, lane_types);
                if !ok {
                    candidates.remove(&local_id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        let mut visited_comp: HashSet<i32> = HashSet::new();
        let mut keep_candidates: HashSet<i32> = HashSet::new();
        for seed in candidates.iter().copied().collect::<Vec<_>>() {
            if !visited_comp.insert(seed) {
                continue;
            }
            let mut comp: Vec<i32> = Vec::new();
            let mut queue: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
            queue.push_back(seed);
            while let Some(cur) = queue.pop_front() {
                comp.push(cur);
                if let Some(outs) = copy_edges.get(&cur).cloned() {
                    for next in outs {
                        if candidates.contains(&next) && visited_comp.insert(next) {
                            queue.push_back(next);
                        }
                    }
                }
                if let Some(ins) = copy_sources.get(&cur).cloned() {
                    for prev in ins {
                        if candidates.contains(&prev) && visited_comp.insert(prev) {
                            queue.push_back(prev);
                        }
                    }
                }
            }
            let keep = comp.iter().any(|id| defs[id].len() >= 2)
                && comp.iter().any(|id| {
                    lane_reads[id].iter().any(|lane| *lane > 0)
                        || defs[id].iter().any(|def| {
                            matches!(&def.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "load.unknown" | "load.compound"))
                        })
                })
                && comp.iter().all(|id| {
                    lane_reads[id].iter().all(|lane| {
                        inferred_lane_types
                            .get(id)
                            .is_some_and(|map| map.contains_key(lane))
                    })
                });
            if keep {
                keep_candidates.extend(comp);
            }
        }

        let mut split_map: IndexMap<i32, IndexMap<i64, Arc<SemanticExpression>>> = IndexMap::new();
        let mut split_lane_types: IndexMap<i32, IndexMap<i64, TypeConstraint>> = IndexMap::new();
        let mut split_lane_width: IndexMap<i32, i32> = IndexMap::new();
        for local_id in &keep_candidates {
            let mut ordered_lanes: Vec<i64> = lane_reads[local_id].iter().copied().collect();
            ordered_lanes.sort_unstable();
            let lane_types = inferred_lane_types[local_id].clone();
            let mut per_lane: IndexMap<i64, Arc<SemanticExpression>> = IndexMap::new();
            for lane in ordered_lanes {
                let lane_type = lane_types[&lane].clone();
                let evidence = lane_type.evidence().clone();
                let local = Arc::new(SemanticExpression::local(
                    next_local, None, lane_type, evidence,
                ));
                next_local += 1;
                per_lane.insert(lane, local);
            }
            split_map.insert(*local_id, per_lane);
            split_lane_types.insert(*local_id, lane_types);
            split_lane_width.insert(*local_id, lane_widths[local_id]);
        }

        if split_map.is_empty() {
            return method;
        }

        let local_folded = Cell::new(0i32);
        let mut new_blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut out_stmts: Vec<SemanticStatement> = Vec::new();
            let mut block_changed = false;
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
                    && let Some(per_lane) = split_map.get(target_id)
                {
                    block_changed = true;
                    local_folded.set(local_folded.get() + 1);
                    let lane_types_for_target = &split_lane_types[target_id];
                    let width_for_target = split_lane_width[target_id];
                    let mut ordered: Vec<(&i64, &Arc<SemanticExpression>)> =
                        per_lane.iter().collect();
                    ordered.sort_by_key(|(lane, _)| **lane);
                    for (lane, lane_local) in ordered {
                        let extracted: Arc<SemanticExpression> =
                            if let SemanticExpressionKind::Local { id: src_id, .. } = &value.kind
                                && let Some(src_per_lane) = split_map.get(src_id)
                                && let Some(src_lane_local) = src_per_lane.get(lane)
                            {
                                src_lane_local.clone()
                            } else {
                                Self::try_extract_packed_lane(
                                    value,
                                    *lane,
                                    width_for_target,
                                    &resolver,
                                    &**lookup,
                                    context,
                                    lane_types_for_target.get(lane),
                                    memory_ref,
                                )
                                .unwrap()
                            };
                        out_stmts.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: lane_local.clone(),
                                value: extracted,
                            },
                            evidence: statement.evidence.clone(),
                        });
                    }
                    continue;
                }

                let mut current_stmt = statement.clone();
                let mut direct_replaced = false;
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id: direct_id, .. } = &value.kind
                    && is_packed_direct_float(value, &has_high_lane_read)
                    && resolver.slot_width(&target.ty) == Some(4)
                    && !super::wide_access_evidence::WideAccessEvidence::read(&target.evidence)
                        .is_some_and(|(w, _)| w > 4)
                    && !super::wide_access_evidence::WideAccessEvidence::read(&statement.evidence)
                        .is_some_and(|(w, _)| w > 4)
                    && let Some(lane0_local) = split_map.get(direct_id).and_then(|m| m.get(&0))
                {
                    local_folded.set(local_folded.get() + 1);
                    current_stmt = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: lane0_local.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    };
                    direct_replaced = true;
                }

                let before_cell = local_folded.get();
                let rewrite_fn = |expr: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                    if let Some((id, lane)) = lane_read_parts(&expr)
                        && let Some(per_lane) = split_map.get(&id)
                        && let Some(scalar_local) = per_lane.get(&lane)
                    {
                        local_folded.set(local_folded.get() + 1);
                        return scalar_local.clone();
                    }
                    if let SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } = &expr.kind
                        && !arguments.is_empty()
                        && !parameter_types.is_empty()
                    {
                        let mut changed_args: Option<Vec<SemanticExpression>> = None;
                        for idx in 0..arguments.len().min(parameter_types.len()) {
                            if let SemanticExpressionKind::Local { id, .. } = &arguments[idx].kind
                                && is_packed_direct_float(
                                    &Arc::new(arguments[idx].clone()),
                                    &has_high_lane_read,
                                )
                                && resolver.slot_width(&parameter_types[idx]) == Some(4)
                                && let Some(arg_lane0) = split_map.get(id).and_then(|m| m.get(&0))
                            {
                                let builder =
                                    changed_args.get_or_insert_with(|| arguments.to_vec());
                                builder[idx] = (**arg_lane0).clone();
                                local_folded.set(local_folded.get() + 1);
                            }
                        }
                        if let Some(new_args) = changed_args {
                            let mut kind = expr.kind.clone();
                            if let SemanticExpressionKind::Call { arguments: a2, .. } = &mut kind {
                                *a2 = Arc::from(new_args);
                            }
                            return Arc::new(SemanticExpression {
                                kind,
                                ty: expr.ty.clone(),
                                evidence: expr.evidence.clone(),
                            });
                        }
                    }
                    if let SemanticExpressionKind::NewObject { arguments, .. } = &expr.kind
                        && !arguments.is_empty()
                    {
                        let mut changed_args: Option<Vec<SemanticExpression>> = None;
                        for idx in 0..arguments.len() {
                            if let SemanticExpressionKind::Local { id, .. } = &arguments[idx].kind
                                && is_packed_direct_float(
                                    &Arc::new(arguments[idx].clone()),
                                    &has_high_lane_read,
                                )
                                && is_four_byte_new_object_arg(
                                    &expr, idx, &resolver, &**lookup, context,
                                )
                                && let Some(arg_lane0) = split_map.get(id).and_then(|m| m.get(&0))
                            {
                                let builder =
                                    changed_args.get_or_insert_with(|| arguments.to_vec());
                                builder[idx] = (**arg_lane0).clone();
                                local_folded.set(local_folded.get() + 1);
                            }
                        }
                        if let Some(new_args) = changed_args {
                            let mut kind = expr.kind.clone();
                            if let SemanticExpressionKind::NewObject { arguments: a2, .. } =
                                &mut kind
                            {
                                *a2 = Arc::from(new_args);
                            }
                            return Arc::new(SemanticExpression {
                                kind,
                                ty: expr.ty.clone(),
                                evidence: expr.evidence.clone(),
                            });
                        }
                    }
                    expr
                };
                let rewritten = SemanticExpressionMap::map_statement(&current_stmt, &rewrite_fn);
                if direct_replaced || local_folded.get() != before_cell {
                    block_changed = true;
                }
                out_stmts.push(rewritten);
            }
            new_blocks.push(if block_changed {
                SemanticBlock::with_exception_successors(
                    block.id,
                    out_stmts,
                    block.exception_successors.clone(),
                )
            } else {
                block.clone()
            });
        }

        *folded += local_folded.get();
        Self::with_blocks(&method, new_blocks)
    }

    fn field_arc(
        key: khymics_core::model::FieldKey,
        receiver: Option<Arc<SemanticExpression>>,
        is_static: bool,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            },
            ty,
            evidence: evidence.clone(),
        })
    }

    fn holder_of(ty: &TypeConstraint, resolver: &AccessPathResolver) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: v, .. } => Some(v.clone()),
            TypeConstraint::ManagedReference { ty: Some(r), .. } => Some(r.clone()),
            TypeConstraint::ManagedByRef { ty: Some(b), .. } if resolver.is_value_owner(b) => {
                Some(b.clone())
            }
            _ => None,
        }
    }

    fn try_extract_value_field_at_offset(
        current: &Arc<SemanticExpression>,
        owner: &TypeKey,
        target_offset: i64,
        width: i32,
        resolver: &AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut remaining = target_offset;
        let mut current_owner = owner.clone();
        let mut current_arc = current.clone();
        for _depth in 0..4 {
            if let Some(direct) =
                lookup.find_instance_field(&current_owner, remaining, Some(context))
            {
                let member = Self::field_arc(
                    direct.key.clone(),
                    Some(current_arc.clone()),
                    false,
                    direct.ty.clone(),
                    &current_arc.evidence.clone(),
                );
                if resolver.slot_width(&direct.ty) == Some(width) {
                    return Some(member);
                }
                if let TypeConstraint::ManagedValue { ty: nested, .. } = &direct.ty
                    && lookup.is_value_type(nested, Some(context)) == Some(true)
                {
                    current_arc = member;
                    current_owner = nested.clone();
                    remaining = 0;
                    continue;
                }
                return None;
            }
            let fields = lookup.complete_unboxed_instance_fields(&current_owner, Some(context))?;
            if fields.is_empty() {
                return None;
            }
            let covering = fields.iter().find(|(offset, binding)| {
                *offset <= remaining
                    && matches!(binding.ty, TypeConstraint::ManagedValue { .. })
                    && lookup
                        .unboxed_instance_size(
                            match &binding.ty {
                                TypeConstraint::ManagedValue { ty: inner, .. } => inner,
                                _ => unreachable!(),
                            },
                            Some(context),
                        )
                        .is_some_and(|inner_size| {
                            remaining + width as i64 <= *offset + inner_size as i64
                        })
            })?;
            let (covering_offset, covering_binding) = covering;
            let TypeConstraint::ManagedValue {
                ty: covering_owner, ..
            } = &covering_binding.ty
            else {
                return None;
            };
            let evidence = current_arc.evidence.clone();
            current_arc = Self::field_arc(
                covering_binding.key.clone(),
                Some(current_arc),
                false,
                covering_binding.ty.clone(),
                &evidence,
            );
            current_owner = covering_owner.clone();
            remaining -= *covering_offset;
        }
        None
    }

    fn try_extract_packed_lane(
        expression: &Arc<SemanticExpression>,
        lane: i64,
        lane_width: i32,
        resolver: &AccessPathResolver,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        expected_type: Option<&TypeConstraint>,
        memory: Option<&dyn IConstantMemoryReader>,
    ) -> Option<Arc<SemanticExpression>> {
        let zero_literal = |expr_evidence: &EvidenceSet| -> Arc<SemanticExpression> {
            let (value, ty) = match expected_type {
                Some(TypeConstraint::Float { width: 64, .. }) => (
                    khymics_core::ir::ConstValue::F64(0.0),
                    expected_type.unwrap().clone(),
                ),
                Some(TypeConstraint::Float { .. }) => (
                    khymics_core::ir::ConstValue::F32(0.0f32),
                    expected_type.unwrap().clone(),
                ),
                Some(TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }) => (
                    khymics_core::ir::ConstValue::I32(0),
                    expected_type.unwrap().clone(),
                ),
                _ => (
                    khymics_core::ir::ConstValue::I32(0),
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: expr_evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                ),
            };
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value,
                    written_to_register: false,
                },
                ty,
                evidence: expr_evidence.clone(),
            })
        };

        // C# switch 第一个 case：守卫（memory/rodata/可读）全满足才命中，否则落到后面 case。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && matches!(arguments.len(), 1 | 2)
            && let Some(memory) = memory
            && let Some(ro_addr) = Self::try_rodata_address(arguments)
            && let Some(bytes) = memory.try_read(
                ro_addr.wrapping_add(lane.wrapping_mul(lane_width as i64) as u64),
                lane_width,
            )
            && (bytes.len() as i32) >= lane_width
        {
            let decode_type = expected_type
                .cloned()
                .unwrap_or_else(|| TypeConstraint::Integer {
                    width: lane_width * 8,
                    signedness: Signedness::Signed,
                    evidence: expression.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                });
            return ValueImageDecoding::literal(
                &decode_type,
                &bytes[..lane_width as usize],
                lookup,
                Some(context),
                &expression.evidence,
            );
        }

        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "insert.compound_part"
                && arguments.len() == 3
                && AccessPathFacts::try_integer(&arguments[1]).is_some() =>
            {
                let at = AccessPathFacts::try_integer(&arguments[1]).unwrap();
                if at == lane {
                    return Some(Arc::new(arguments[2].clone()));
                }
                let host = Arc::new(arguments[0].clone());
                return Self::try_extract_packed_lane(
                    &host,
                    lane,
                    lane_width,
                    resolver,
                    lookup,
                    context,
                    expected_type,
                    memory,
                );
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                let cond = Arc::new(arguments[0].clone());
                let t_arc = Arc::new(arguments[1].clone());
                let f_arc = Arc::new(arguments[2].clone());
                let lt = Self::try_extract_packed_lane(
                    &t_arc,
                    lane,
                    lane_width,
                    resolver,
                    lookup,
                    context,
                    expected_type,
                    memory,
                )?;
                let lf = Self::try_extract_packed_lane(
                    &f_arc,
                    lane,
                    lane_width,
                    resolver,
                    lookup,
                    context,
                    expected_type,
                    memory,
                )?;
                let out_ty = if matches!(lt.ty, TypeConstraint::Unknown { .. }) {
                    lf.ty.clone()
                } else {
                    lt.ty.clone()
                };
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a2, .. } = &mut kind {
                    *a2 = Arc::from(vec![(*cond).clone(), (*lt).clone(), (*lf).clone()]);
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: out_ty,
                    evidence: expression.evidence.clone(),
                }));
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } if super::wide_access_evidence::WideAccessEvidence::read(&expression.evidence)
                .is_some() =>
            {
                let (wide_width, wide_offset) =
                    super::wide_access_evidence::WideAccessEvidence::read(&expression.evidence)
                        .unwrap();
                let unit = resolver.slot_width(&expression.ty).unwrap_or(0);
                if !matches!(unit, 1 | 2 | 4 | 8)
                    || unit != lane_width
                    || lane.wrapping_add(1).wrapping_mul(unit as i64) > wide_width as i64
                {
                    return None;
                }
                if lane == 0 {
                    return Some(expression.clone());
                }
                let float_like = matches!(expression.ty, TypeConstraint::Float { .. });
                if *is_static {
                    let statics = resolver.static_lookup.as_ref()?;
                    let next_static = statics.find_static_field(
                        &key.declaring_type,
                        wide_offset.wrapping_add(lane.wrapping_mul(unit as i64)),
                    )?;
                    if resolver.slot_width(&next_static.ty) == Some(unit)
                        && matches!(next_static.ty, TypeConstraint::Float { .. }) == float_like
                    {
                        return Some(Self::field_arc(
                            next_static.key.clone(),
                            None,
                            true,
                            next_static.ty.clone(),
                            &expression.evidence,
                        ));
                    }
                    return None;
                }
                let receiver_arc = receiver.clone()?;
                let owner = Self::holder_of(&receiver_arc.ty, resolver)?;
                let mut start = if resolver.is_value_owner(&owner) {
                    resolver.offset_of_name(&owner, &key.name)
                } else {
                    lookup
                        .instance_field_offset(key)
                        .or_else(|| resolver.offset_of_name(&owner, &key.name))
                };
                let mut current_receiver = receiver_arc;
                let mut current_owner = owner;
                let mut current_offset = start.take()?.wrapping_add(lane.wrapping_mul(unit as i64));
                for _depth in 0..6 {
                    if let Some(next_instance) =
                        lookup.find_instance_field(&current_owner, current_offset, Some(context))
                    {
                        if resolver.slot_width(&next_instance.ty) == Some(unit)
                            && matches!(next_instance.ty, TypeConstraint::Float { .. })
                                == float_like
                        {
                            return Some(Self::field_arc(
                                next_instance.key.clone(),
                                Some(current_receiver.clone()),
                                false,
                                next_instance.ty.clone(),
                                &expression.evidence,
                            ));
                        }
                        if let TypeConstraint::ManagedValue { ty: nested_val, .. } =
                            &next_instance.ty
                            && lookup.is_value_type(nested_val, Some(context)) == Some(true)
                        {
                            let nested_field = Self::field_arc(
                                next_instance.key.clone(),
                                Some(current_receiver.clone()),
                                false,
                                next_instance.ty.clone(),
                                &expression.evidence,
                            );
                            if let Some(nested_leaf) = Self::try_extract_value_field_at_offset(
                                &nested_field,
                                nested_val,
                                0,
                                unit,
                                resolver,
                                lookup,
                                context,
                            ) && matches!(nested_leaf.ty, TypeConstraint::Float { .. })
                                == float_like
                            {
                                return Some(nested_leaf);
                            }
                        }
                    }
                    if lookup.is_value_type(&current_owner, Some(context)) == Some(true)
                        && let Some(value_leaf) = Self::try_extract_value_field_at_offset(
                            &current_receiver,
                            &current_owner,
                            current_offset,
                            unit,
                            resolver,
                            lookup,
                            context,
                        )
                        && matches!(value_leaf.ty, TypeConstraint::Float { .. }) == float_like
                    {
                        return Some(value_leaf);
                    }
                    let (outer_receiver, outer_key) = match &current_receiver.kind {
                        SemanticExpressionKind::Field {
                            key: outer_key,
                            receiver: Some(outer_receiver),
                            is_static: false,
                        } => (outer_receiver.clone(), outer_key.clone()),
                        _ => break,
                    };
                    let Some(outer_owner) = Self::holder_of(&outer_receiver.ty, resolver) else {
                        break;
                    };
                    let outer_start = if resolver.is_value_owner(&outer_owner) {
                        resolver.offset_of_name(&outer_owner, &outer_key.name)
                    } else {
                        lookup
                            .instance_field_offset(&outer_key)
                            .or_else(|| resolver.offset_of_name(&outer_owner, &outer_key.name))
                    };
                    let Some(outer_start) = outer_start else {
                        break;
                    };
                    current_offset = current_offset.wrapping_add(outer_start);
                    current_receiver = outer_receiver;
                    current_owner = outer_owner;
                }
                return None;
            }
            SemanticExpressionKind::Constant { .. }
                if super::semantic_constants::SemanticConstants::try_int64(expression)
                    == Some(0) =>
            {
                return Some(zero_literal(&expression.evidence));
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "Default" && arguments.is_empty() => {
                return Some(zero_literal(&expression.evidence));
            }
            _ => {}
        }

        if let TypeConstraint::ManagedValue {
            ty: value_owner, ..
        } = &expression.ty
            && lookup.is_value_type(value_owner, Some(context)) == Some(true)
        {
            return Self::try_extract_value_field_at_offset(
                expression,
                value_owner,
                lane.wrapping_mul(lane_width as i64),
                lane_width,
                resolver,
                lookup,
                context,
            );
        }
        if matches!(
            expression.ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
        ) && lane == 0
            && resolver.slot_width(&expression.ty) == Some(lane_width)
        {
            return Some(expression.clone());
        }
        None
    }

    fn run_lane_reader_pass(
        method: SemanticMethod,
        lookup: &Arc<dyn IInstanceFieldLookup>,
        context: &TypeKey,
        memory: Option<Arc<dyn IConstantMemoryReader>>,
        outer_definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        folded: &mut i32,
    ) -> SemanticMethod {
        let before_reader_folded = *folded;
        let definitions = super::semantic_definitions::SemanticDefinitions::collect(&method);
        let mut all_definitions: IndexMap<i32, Arc<SemanticExpression>> = definitions.clone();
        if let Some(outer) = outer_definitions
            && !outer.is_empty()
        {
            let assigned_in_method: HashSet<i32> = method
                .blocks
                .iter()
                .flat_map(|b| b.statements.iter())
                .filter_map(|s| match &s.kind {
                    SemanticStatementKind::Assign { target, .. } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    },
                    _ => None,
                })
                .collect();
            for (id, def) in outer {
                if !assigned_in_method.contains(id) && !all_definitions.contains_key(id) {
                    all_definitions.insert(*id, def.clone());
                }
            }
        }
        let packed_vector_locals: HashSet<i32> = all_definitions
            .iter()
            .filter(|(_, v)| {
                matches!(&v.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat"))
            })
            .map(|(k, _)| *k)
            .collect();
        let mut lane_locals: HashSet<i32> = all_definitions
            .iter()
            .filter(|(_, v)| Self::is_lane_read(v))
            .map(|(k, _)| *k)
            .collect();
        // 传递闭包：从 lane 局部派生的纯位运算/掩码局部同样需要进入 LowBytes 切片。
        if !lane_locals.is_empty() {
            loop {
                let mut grew = false;
                for (id, def) in &all_definitions {
                    if !lane_locals.contains(id)
                        && matches!(
                            def.kind,
                            SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. }
                        )
                        && SemanticExpressionWalk::all(Some(def)).iter().any(|l| {
                            matches!(&l.kind, SemanticExpressionKind::Local { id: lid, .. } if lane_locals.contains(lid))
                        })
                    {
                        grew |= lane_locals.insert(*id);
                    }
                }
                if !grew {
                    break;
                }
            }
        }
        let true_float_locals = Self::collect_true_float_locals(&method);
        let integral_bit_carriers = Self::collect_integral_bit_carrier_locals(
            &method,
            &true_float_locals,
            lookup.as_ref(),
            context,
        );
        let expected_unknown_use_types =
            Self::collect_expected_unknown_use_types(&method, lookup.as_ref(), context);
        let stability = super::semantic_value_stability::SemanticValueStability::new(&method);
        let mut sites: IndexMap<i32, (i32, i32)> = IndexMap::new();
        let mut assigned: IndexMap<i32, i32> = IndexMap::new();
        let mut value_types: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
        let mut scalar_float_types: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
        let mut next_local: i32 = 0;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign {
                    target,
                    value: assigned_value,
                } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *assigned.entry(*id).or_insert(0) += 1;
                    sites.insert(*id, (block.id, index as i32));
                    let held = match &target.ty {
                        TypeConstraint::ManagedValue { ty: key, .. }
                            if lookup.is_value_type(key, Some(context)) == Some(true) =>
                        {
                            Some(target.ty.clone())
                        }
                        _ => None,
                    };
                    let entry = value_types.entry(*id).or_insert_with(|| held.clone());
                    *entry = match (&*entry, &held) {
                        (Some(earlier), Some(current))
                            if super::access_path_facts::same_type(
                                match earlier {
                                    TypeConstraint::ManagedValue { ty, .. } => Some(ty),
                                    _ => None,
                                },
                                match current {
                                    TypeConstraint::ManagedValue { ty, .. } => Some(ty),
                                    _ => None,
                                },
                            ) =>
                        {
                            Some(earlier.clone())
                        }
                        _ => {
                            if assigned.get(id).copied().unwrap_or(0) <= 1 {
                                held.clone()
                            } else {
                                None
                            }
                        }
                    };
                    let scalar_float = Self::try_scalar_float32(assigned_value);
                    let fentry = scalar_float_types
                        .entry(*id)
                        .or_insert_with(|| scalar_float.clone());
                    *fentry = match (&*fentry, &scalar_float) {
                        (Some(earlier), Some(_)) => Some(earlier.clone()),
                        _ => {
                            if assigned.get(id).copied().unwrap_or(0) <= 1 {
                                scalar_float.clone()
                            } else {
                                None
                            }
                        }
                    };
                }
                for local in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &local.kind
                        && *id < semantic_local_renumbering_base()
                    {
                        next_local = next_local.max(*id + 1);
                    }
                }
            }
        }
        // DefinitionSite 预计算（C# 懒缓存的等价展开）。
        let mut definition_sites: IndexMap<
            i32,
            (i32, i32, IndexMap<i32, Arc<SemanticExpression>>),
        > = IndexMap::new();
        for (local, site) in &sites {
            if assigned.get(local).copied().unwrap_or(0) == 1
                && !stability.is_written_in_place(*local)
            {
                let defs: IndexMap<i32, Arc<SemanticExpression>> = stability
                    .copyable_definitions_at(&all_definitions, site.0, site.1 + 1)
                    .to_map();
                definition_sites.insert(*local, (site.0, site.1, defs));
            }
        }
        let mut resolver = AccessPathResolver::new(lookup.clone(), Some(context.clone()));
        let path_facts = Arc::new(AccessPathFacts::with_outer_definitions(
            &method,
            Some(Arc::clone(lookup)),
            outer_definitions.cloned(),
        ));
        resolver.definition = Some(Arc::new({
            let defs = path_facts.clone();
            move |id| defs.single_definition(id)
        }));
        resolver.array_rank_witnesses = Some(Arc::new({
            let defs = path_facts.clone();
            move || defs.array_rank_witnesses()
        }));
        let evaluator = AddressEvaluator::new(path_facts.clone());
        let mut reader = LaneReader::new(lookup.clone(), resolver, evaluator, context.clone());
        reader.memory = memory;
        reader.method = Some(method.clone());
        reader.all_definitions = Some(all_definitions.clone());
        reader.return_type = method.return_type.clone();
        reader.next_local = Cell::new(next_local);
        reader.packed_vector_locals = packed_vector_locals;
        reader.integral_bit_carrier_locals = integral_bit_carriers;
        reader.expected_unknown_use_types = expected_unknown_use_types;
        reader.definition_sites = definition_sites;
        reader.declared_value_types = value_types;
        reader.declared_scalar_floats = scalar_float_types;

        let folded_cell = Cell::new(*folded);
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut intra_block_defs: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
            for index in 0..statements.len() {
                let hit = SemanticExpressionWalk::any_statement(
                    &statements[index],
                    &mut |node| {
                        reader.is_handled_lane_read(node)
                            || Self::is_field_of_insert(node)
                            || Self::is_scalar_convert_of_packed(node)
                            || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat"))
                            || (!lane_locals.is_empty()
                                && matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if lane_locals.contains(id)))
                            || (!reader.packed_vector_locals.is_empty()
                                && matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if reader.packed_vector_locals.contains(id)))
                    },
                );
                if hit {
                    reader.evaluator.borrow_mut().use_site = Some((block.id, index as i32));
                    reader.evaluator.borrow_mut().statement = Some(statements[index].clone());
                    let base_defs: IndexMap<i32, Arc<SemanticExpression>> = stability
                        .copyable_definitions_at(&all_definitions, block.id, index as i32)
                        .to_map();
                    if !intra_block_defs.is_empty() {
                        let mut overlaid = base_defs.clone();
                        for (id, def) in &intra_block_defs {
                            overlaid.entry(*id).or_insert_with(|| def.clone());
                        }
                        *reader.definitions.borrow_mut() = overlaid;
                    } else {
                        *reader.definitions.borrow_mut() = base_defs;
                    }
                    let before = folded_cell.get();
                    let next_stmt = reader.rewrite(&statements[index], &folded_cell);
                    if !Arc::ptr_eq(
                        &match &next_stmt.kind {
                            SemanticStatementKind::Assign { value, .. } => value.clone(),
                            _ => Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Unknown {
                                    reason: Arc::from("?"),
                                    address: None,
                                },
                                ty: TypeConstraint::unknown(
                                    khymics_core::evidence::EvidenceSet::empty(),
                                ),
                                evidence: khymics_core::evidence::EvidenceSet::empty(),
                            }),
                        },
                        &match &statements[index].kind {
                            SemanticStatementKind::Assign { value, .. } => value.clone(),
                            _ => Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Unknown {
                                    reason: Arc::from("?"),
                                    address: None,
                                },
                                ty: TypeConstraint::unknown(
                                    khymics_core::evidence::EvidenceSet::empty(),
                                ),
                                evidence: khymics_core::evidence::EvidenceSet::empty(),
                            }),
                        },
                    ) || folded_cell.get() != before
                    {
                        statements[index] = next_stmt.clone();
                    }
                    if Self::trace_lane_reads() {
                        for kept in SemanticExpressionWalk::all_statement(&next_stmt) {
                            if Self::is_lane_read(&kept)
                                && let SemanticExpressionKind::RuntimeIntrinsic {
                                    arguments,
                                    access_width,
                                    ..
                                } = &kept.kind
                            {
                                let first_arg = Arc::new(arguments[0].clone());
                                eprintln!(
                                    "[lane-read] {}\t{}\t{}\tw{}\t{}",
                                    method.method,
                                    reader.explain(&kept),
                                    reader.describe(&first_arg, &all_definitions, 0),
                                    access_width,
                                    super::semantic_dump::type_name(&kept.ty)
                                );
                            }
                        }
                    }
                }
                Self::update_intra_block_defs(
                    &statements[index].clone(),
                    &mut intra_block_defs,
                    &assigned,
                );
            }
            blocks.push(SemanticBlock {
                id: block.id,
                statements: statements.into(),
                exception_successors: block.exception_successors.clone(),
            });
        }
        *folded = folded_cell.get();
        if *folded == before_reader_folded {
            return method;
        }
        let snapshots = reader.snapshots.borrow().clone();
        if !snapshots.is_empty() {
            for block in blocks.iter_mut() {
                let mut out: Vec<SemanticStatement> = Vec::new();
                for stmt in block.statements.iter() {
                    out.push(stmt.clone());
                    if let SemanticStatementKind::Assign { target, .. } = &stmt.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && let Some(taken) = snapshots.get(id)
                    {
                        out.extend(taken.iter().cloned());
                    }
                }
                block.statements = out.into();
            }
        }
        let mut updated_method = Self::with_blocks(&method, blocks);
        let retyped = reader.retyped_bit_carriers.borrow().clone();
        if !retyped.is_empty() {
            updated_method =
                Self::retype_float_bit_carrier_web(updated_method, &retyped, &true_float_locals);
        }
        updated_method
    }

    fn collect_true_float_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(
                        target.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    )
                    && matches!(target.ty, TypeConstraint::Float { .. })
                    && let SemanticExpressionKind::Local { id, .. } = &value.kind
                {
                    result.insert(*id);
                } else if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind
                    && matches!(method.return_type, TypeConstraint::Float { .. })
                    && let SemanticExpressionKind::Local { id, .. } = &value.kind
                {
                    result.insert(*id);
                }
                for node in SemanticExpressionWalk::all_statement(statement) {
                    match &node.kind {
                        SemanticExpressionKind::Binary {
                            operator,
                            left,
                            right,
                        } if matches!(
                            operator.as_ref(),
                            "+f" | "-f" | "*f" | "/f" | "<f" | "<=f" | ">f" | ">=f"
                        ) =>
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &left.kind {
                                result.insert(*id);
                            }
                            if let SemanticExpressionKind::Local { id, .. } = &right.kind {
                                result.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Unary { operator, operand }
                            if matches!(
                                operator.as_ref(),
                                "fneg"
                                    | "int_convert"
                                    | "uint_convert"
                                    | "float_extend"
                                    | "float_truncate"
                            ) && matches!(
                                &operand.kind,
                                SemanticExpressionKind::Local { id: _, .. }
                            ) =>
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                                result.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Call {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            for (i, arg) in arguments.iter().enumerate() {
                                if i < parameter_types.len()
                                    && matches!(parameter_types[i], TypeConstraint::Float { .. })
                                    && let SemanticExpressionKind::Local { id, .. } = &arg.kind
                                {
                                    result.insert(*id);
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            for (i, arg) in arguments.iter().enumerate() {
                                if i < parameter_types.len()
                                    && matches!(parameter_types[i], TypeConstraint::Float { .. })
                                    && let SemanticExpressionKind::Local { id, .. } = &arg.kind
                                {
                                    result.insert(*id);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        result
    }

    fn resolve_new_object_parameter_types(
        created: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        constructors: Option<&dyn IConstructorSignatureLookup>,
        parts: Option<&dyn IValueTypePartLookup>,
    ) -> Vec<TypeConstraint> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            ..
        } = &created.kind
        else {
            return Vec::new();
        };
        if !parameter_types.is_empty() {
            return parameter_types.to_vec();
        }
        if arguments.is_empty() {
            return Vec::new();
        }
        if !members.is_empty() {
            let mut out = Vec::with_capacity(arguments.len());
            for (i, _) in arguments.iter().enumerate() {
                if i >= members.len() {
                    return Vec::new();
                }
                match lookup.find_instance_field_by_name(
                    object_type,
                    &members[i].name,
                    Some(context),
                ) {
                    Some(field) => out.push(field.ty),
                    None => return Vec::new(),
                }
            }
            return out;
        }
        if let Some(ctors) = constructors
            && let Some(ctor_params) =
                ctors.constructor_parameter_types(object_type, arguments.len() as i32)
            && !ctor_params.is_empty()
        {
            return ctor_params.to_vec();
        }
        if let Some(parts) = parts
            && parts
                .find_instance_field_by_layout_index(
                    object_type,
                    arguments.len() as i32,
                    Some(context),
                )
                .is_none()
        {
            let mut layout_types = Vec::with_capacity(arguments.len());
            for i in 0..arguments.len() {
                let Some(field) =
                    parts.find_instance_field_by_layout_index(object_type, i as i32, Some(context))
                else {
                    return Vec::new();
                };
                layout_types.push(field.ty);
            }
            return layout_types;
        }
        Vec::new()
    }

    fn collect_expected_unknown_use_types(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> IndexMap<i32, TypeConstraint> {
        let mut candidates: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
        fn record(
            candidates: &mut IndexMap<i32, Option<TypeConstraint>>,
            expr: &Arc<SemanticExpression>,
            expected: &TypeConstraint,
        ) {
            let SemanticExpressionKind::Local { id, .. } = &expr.kind else {
                return;
            };
            if !matches!(expr.ty, TypeConstraint::Unknown { .. }) {
                return;
            }
            if !matches!(
                expected,
                TypeConstraint::Float { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
            ) {
                return;
            }
            match candidates.get(id) {
                None => {
                    candidates.insert(*id, Some(expected.clone()));
                }
                Some(Some(existing)) => {
                    if !khymics_core::ir::TypeConstraintShape::same(Some(existing), Some(expected))
                    {
                        candidates.insert(*id, None);
                    }
                }
                Some(None) => {}
            }
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Return {
                    value: Some(returned),
                } = &statement.kind
                    && !matches!(method.return_type, TypeConstraint::Unknown { .. })
                {
                    record(&mut candidates, returned, &method.return_type);
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && !matches!(target.ty, TypeConstraint::Unknown { .. })
                {
                    record(&mut candidates, value, &target.ty.clone());
                }
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    match &expr.kind {
                        SemanticExpressionKind::Call {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            for (i, arg) in arguments.iter().enumerate() {
                                if i < parameter_types.len() {
                                    record(
                                        &mut candidates,
                                        &Arc::new(arg.clone()),
                                        &parameter_types[i],
                                    );
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject { .. } => {
                            // C# `lookup as IConstructorSignatureLookup` /
                            // `lookup is IValueTypePartLookup`：经同一适配器的借用面取。
                            let params = Self::resolve_new_object_parameter_types(
                                &expr,
                                lookup,
                                context,
                                lookup
                                    .constructor_signatures_lookup()
                                    .map(|ctors| ctors as &dyn IConstructorSignatureLookup),
                                lookup
                                    .value_type_parts_lookup()
                                    .map(|parts| parts as &dyn IValueTypePartLookup),
                            );
                            if !params.is_empty()
                                && let SemanticExpressionKind::NewObject { arguments, .. } =
                                    &expr.kind
                            {
                                for (i, arg) in arguments.iter().enumerate() {
                                    if i < params.len() {
                                        record(&mut candidates, &Arc::new(arg.clone()), &params[i]);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        candidates
            .into_iter()
            .filter_map(|(id, ty)| ty.map(|ty| (id, ty)))
            .collect()
    }

    fn collect_integral_bit_carrier_locals(
        method: &SemanticMethod,
        true_float_locals: &HashSet<i32>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> HashSet<i32> {
        fn is_matching_integral(
            lookup: &dyn IInstanceFieldLookup,
            context: &TypeKey,
            ty: &TypeConstraint,
            bits: i32,
        ) -> bool {
            match ty {
                TypeConstraint::Integer { width, .. } => *width == bits,
                TypeConstraint::Enum { underlying, .. } => {
                    matches!(&**underlying, TypeConstraint::Integer { width, .. } if *width == bits)
                }
                TypeConstraint::ManagedValue { ty: key, .. } => lookup
                    .value_type_instance_fields(key, Some(context))
                    .is_some_and(|f| {
                        f.len() == 1
                            && f[0].key.name.as_ref() == "value__"
                            && matches!(&f[0].ty, TypeConstraint::Integer { width, .. } if *width == bits)
                    }),
                _ => false,
            }
        }
        let mut float_carrier_bits: IndexMap<i32, i32> = IndexMap::new();
        let mut adj: IndexMap<i32, Vec<i32>> = IndexMap::new();
        let mut witnessed: HashSet<i32> = HashSet::new();
        fn add_edge(adj: &mut IndexMap<i32, Vec<i32>>, a: i32, b: i32) {
            if a == b {
                return;
            }
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value: val } = &stmt.kind {
                    if let SemanticExpressionKind::Local { id: dst, .. } = &target.kind
                        && let TypeConstraint::Float {
                            width: dst_bits, ..
                        } = &target.ty
                        && matches!(*dst_bits, 32 | 64)
                    {
                        float_carrier_bits.insert(*dst, *dst_bits);
                        if let SemanticExpressionKind::Local { id: src, .. } = &val.kind
                            && let TypeConstraint::Float {
                                width: src_bits, ..
                            } = &val.ty
                            && src_bits == dst_bits
                        {
                            float_carrier_bits.insert(*src, *src_bits);
                            add_edge(&mut adj, *dst, *src);
                        } else if !matches!(
                            val.kind,
                            SemanticExpressionKind::RuntimeIntrinsic { .. }
                        ) && is_matching_integral(lookup, context, &val.ty, *dst_bits)
                        {
                            witnessed.insert(*dst);
                        }
                    }
                    // slotTarget 分支：target 非局部、value 是 float 局部且 target 类型为同宽整数。
                    if let SemanticExpressionKind::Local { id: slot_val, .. } = &val.kind
                        && let TypeConstraint::Float {
                            width: slot_bits, ..
                        } = &val.ty
                        && matches!(*slot_bits, 32 | 64)
                        && !matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && is_matching_integral(lookup, context, &target.ty, *slot_bits)
                    {
                        float_carrier_bits.insert(*slot_val, *slot_bits);
                        witnessed.insert(*slot_val);
                    }
                }
                for node in SemanticExpressionWalk::all_statement(stmt) {
                    match &node.kind {
                        SemanticExpressionKind::Unary {
                            operator, operand, ..
                        } if operator.as_ref() == "float_convert"
                            && matches!(node.ty, TypeConstraint::Float { .. })
                            && matches!(&operand.ty, TypeConstraint::Float { .. }) =>
                        {
                            if let (
                                SemanticExpressionKind::Local { id, .. },
                                TypeConstraint::Float {
                                    width: conv_bits, ..
                                },
                            ) = (&operand.kind, &operand.ty)
                                && matches!(*conv_bits, 32 | 64)
                            {
                                float_carrier_bits.insert(*id, *conv_bits);
                                witnessed.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Call {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            for (i, arg) in arguments.iter().enumerate() {
                                if i < parameter_types.len()
                                    && let SemanticExpressionKind::Local { id, .. } = &arg.kind
                                    && let TypeConstraint::Float { width: c_bits, .. } = &arg.ty
                                    && matches!(*c_bits, 32 | 64)
                                    && is_matching_integral(
                                        lookup,
                                        context,
                                        &parameter_types[i],
                                        *c_bits,
                                    )
                                {
                                    float_carrier_bits.insert(*id, *c_bits);
                                    witnessed.insert(*id);
                                }
                            }
                        }
                        SemanticExpressionKind::NewObject {
                            arguments,
                            parameter_types,
                            ..
                        } if !parameter_types.is_empty() => {
                            for (i, arg) in arguments.iter().enumerate() {
                                if i < parameter_types.len()
                                    && let SemanticExpressionKind::Local { id, .. } = &arg.kind
                                    && let TypeConstraint::Float { width: n_bits, .. } = &arg.ty
                                    && matches!(*n_bits, 32 | 64)
                                    && is_matching_integral(
                                        lookup,
                                        context,
                                        &parameter_types[i],
                                        *n_bits,
                                    )
                                {
                                    float_carrier_bits.insert(*id, *n_bits);
                                    witnessed.insert(*id);
                                }
                            }
                        }
                        SemanticExpressionKind::Binary {
                            operator,
                            left,
                            right,
                        } if matches!(operator.as_ref(), "==" | "!=") => {
                            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                                && let TypeConstraint::Float { width: l_bits, .. } = &left.ty
                                && matches!(*l_bits, 32 | 64)
                                && matches!(right.kind, SemanticExpressionKind::Constant { .. })
                                && matches!(right.ty, TypeConstraint::Integer { .. })
                            {
                                float_carrier_bits.insert(*id, *l_bits);
                                witnessed.insert(*id);
                            } else if let SemanticExpressionKind::Local { id, .. } = &right.kind
                                && let TypeConstraint::Float { width: r_bits, .. } = &right.ty
                                && matches!(*r_bits, 32 | 64)
                                && matches!(left.kind, SemanticExpressionKind::Constant { .. })
                                && matches!(left.ty, TypeConstraint::Integer { .. })
                            {
                                float_carrier_bits.insert(*id, *r_bits);
                                witnessed.insert(*id);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let mut result: HashSet<i32> = HashSet::new();
        let mut queue: std::collections::VecDeque<i32> = std::collections::VecDeque::new();
        for id in &witnessed {
            if float_carrier_bits.contains_key(id)
                && !true_float_locals.contains(id)
                && result.insert(*id)
            {
                queue.push_back(*id);
            }
        }
        while let Some(cur) = queue.pop_front() {
            let Some(neighbors) = adj.get(&cur) else {
                continue;
            };
            for next in neighbors.clone() {
                if let (Some(cb), Some(nb)) =
                    (float_carrier_bits.get(&cur), float_carrier_bits.get(&next))
                    && cb == nb
                    && !true_float_locals.contains(&next)
                    && result.insert(next)
                {
                    queue.push_back(next);
                }
            }
        }
        result
    }

    fn retype_float_bit_carrier_web(
        method: SemanticMethod,
        seed_types: &IndexMap<i32, TypeConstraint>,
        true_float_locals: &HashSet<i32>,
    ) -> SemanticMethod {
        let mut retyped: IndexMap<i32, TypeConstraint> = seed_types
            .iter()
            .filter(|(id, _)| !true_float_locals.contains(*id))
            .map(|(k, v)| (*k, v.clone()))
            .collect();
        if retyped.is_empty() {
            return method;
        }
        let mut copy_edges: Vec<(i32, i32)> = Vec::new();
        let mut assign_rhs: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for block in &method.blocks {
            for stmt in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value: val } = &stmt.kind
                    && let SemanticExpressionKind::Local { id: dst, .. } = &target.kind
                {
                    assign_rhs.entry(*dst).or_default().push(val.clone());
                    if let TypeConstraint::Float { width: dst_w, .. } = &target.ty
                        && matches!(*dst_w, 32 | 64)
                        && let SemanticExpressionKind::Local { id: src, .. } = &val.kind
                        && let TypeConstraint::Float { width: src_w, .. } = &val.ty
                        && dst_w == src_w
                        && dst != src
                    {
                        copy_edges.push((*dst, *src));
                    }
                }
            }
        }
        fn compatible_rhs(
            assign_rhs: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
            retyped: &IndexMap<i32, TypeConstraint>,
            id: i32,
            target_type: &TypeConstraint,
        ) -> bool {
            let expected_bits = match target_type {
                TypeConstraint::Integer { width, .. } => *width,
                TypeConstraint::Enum { underlying, .. } => match &**underlying {
                    TypeConstraint::Integer { width, .. } => *width,
                    _ => 32,
                },
                _ => 32,
            };
            let Some(list) = assign_rhs.get(&id) else {
                return true;
            };
            for v in list {
                if matches!(&v.kind, SemanticExpressionKind::Constant { .. })
                    && AccessPathFolding::is_zero_value(v)
                {
                    continue;
                }
                if let SemanticExpressionKind::Local { id: lid, .. } = &v.kind
                    && ((matches!(&v.ty, TypeConstraint::Float { width, .. } if *width == expected_bits))
                        || retyped.contains_key(lid))
                {
                    continue;
                }
                if matches!(&v.ty, TypeConstraint::Integer { width, .. } if *width == expected_bits)
                    || matches!(
                        v.ty,
                        TypeConstraint::Enum { .. } | TypeConstraint::ManagedValue { .. }
                    )
                {
                    continue;
                }
                return false;
            }
            true
        }
        loop {
            let mut changed = false;
            for (dst, src) in &copy_edges {
                if let Some(src_type) = retyped.get(src).cloned()
                    && !retyped.contains_key(dst)
                    && !true_float_locals.contains(dst)
                    && compatible_rhs(&assign_rhs, &retyped, *dst, &src_type)
                {
                    retyped.insert(*dst, src_type);
                    changed = true;
                } else if let Some(dst_type) = retyped.get(dst).cloned()
                    && !retyped.contains_key(src)
                    && !true_float_locals.contains(src)
                    && compatible_rhs(&assign_rhs, &retyped, *src, &dst_type)
                {
                    retyped.insert(*src, dst_type);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let mut new_blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut out_stmts: Vec<SemanticStatement> = Vec::new();
            for stmt in block.statements.iter() {
                let mut cur = stmt.clone();
                if let SemanticStatementKind::Assign { target, value } = &cur.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(new_type) = retyped.get(id)
                    && matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                    && Self::is_zero_value(value)
                {
                    let new_value = if matches!(new_type, TypeConstraint::ManagedValue { .. }) {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
                            ty: new_type.clone(),
                            evidence: value.evidence.clone(),
                        })
                    } else {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: khymics_core::ir::ConstValue::I32(0),
                                written_to_register: false,
                            },
                            ty: new_type.clone(),
                            evidence: value.evidence.clone(),
                        })
                    };
                    let mut new_target = (**target).clone();
                    new_target.ty = new_type.clone();
                    cur = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: new_value,
                        },
                        evidence: cur.evidence.clone(),
                    };
                }
                cur = SemanticExpressionMap::map_statement(&cur, &|expr| match &expr.kind {
                    SemanticExpressionKind::Unary { operator, operand }
                        if operator.as_ref() == "bit_cast"
                            && matches!(&operand.kind, SemanticExpressionKind::Local { id, .. } if retyped.contains_key(id)) =>
                    {
                        let SemanticExpressionKind::Local { id, .. } = &operand.kind else {
                            unreachable!()
                        };
                        Arc::new(SemanticExpression {
                            kind: operand.kind.clone(),
                            ty: retyped[id].clone(),
                            evidence: operand.evidence.clone(),
                        })
                    }
                    SemanticExpressionKind::Local { id, .. } => match retyped.get(id) {
                        Some(mapped) => Arc::new(SemanticExpression {
                            kind: expr.kind.clone(),
                            ty: mapped.clone(),
                            evidence: expr.evidence.clone(),
                        }),
                        None => expr,
                    },
                    _ => expr,
                });
                if let SemanticStatementKind::Assign { target, value } = &cur.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(mapped) = retyped.get(id).cloned()
                {
                    let mut new_target = (**target).clone();
                    new_target.ty = mapped;
                    cur = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: value.clone(),
                        },
                        evidence: cur.evidence.clone(),
                    };
                }
                out_stmts.push(cur);
            }
            new_blocks.push(SemanticBlock {
                id: block.id,
                statements: out_stmts.into(),
                exception_successors: block.exception_successors.clone(),
            });
        }
        Self::with_blocks(&method, new_blocks)
    }

    fn update_intra_block_defs(
        statement: &SemanticStatement,
        intra_block_defs: &mut IndexMap<i32, Arc<SemanticExpression>>,
        assigned_counts: &IndexMap<i32, i32>,
    ) {
        fn invalidate(map: &mut IndexMap<i32, Arc<SemanticExpression>>, local_id: i32) {
            map.shift_remove(&local_id);
            for key in map.keys().copied().collect::<Vec<_>>() {
                let value = map.get(&key).cloned().unwrap();
                if SemanticExpressionWalk::all(Some(&value)).iter().any(|l| {
                    matches!(&l.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                }) {
                    map.shift_remove(&key);
                }
            }
        }
        let writes_memory = matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if !matches!(target.kind, SemanticExpressionKind::Local { .. }))
            || SemanticExpressionWalk::all_statement(statement).iter().any(|node| {
                matches!(
                    node.kind,
                    SemanticExpressionKind::Call { .. }
                        | SemanticExpressionKind::NewObject { .. }
                        | SemanticExpressionKind::NewArray { .. }
                ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "call.unknown" | "call.memcpy" | "call.memmove" | "call.memset"))
            });
        if writes_memory && !intra_block_defs.is_empty() {
            for key in intra_block_defs.keys().copied().collect::<Vec<_>>() {
                let value = intra_block_defs.get(&key).cloned().unwrap();
                if Self::reads_memory(&value) {
                    intra_block_defs.shift_remove(&key);
                }
            }
        }
        for root in SemanticExpressionWalk::roots(statement) {
            for by_ref_id in super::semantic_flow::SemanticFlow::by_ref_locals(&root) {
                invalidate(intra_block_defs, by_ref_id);
            }
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
        {
            let prev = intra_block_defs.get(target_id).cloned();
            invalidate(intra_block_defs, *target_id);
            if assigned_counts.get(target_id).copied().unwrap_or(0) >= 2
                && !Self::has_side_effect(value)
            {
                let self_refs = SemanticExpressionWalk::all(Some(value)).iter().any(|l| {
                    matches!(&l.kind, SemanticExpressionKind::Local { id, .. } if id == target_id)
                });
                if !self_refs {
                    intra_block_defs.insert(*target_id, value.clone());
                } else if let SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } = &value.kind
                    && name.as_ref() == "insert.compound_part"
                    && arguments.len() == 3
                    && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if id == target_id)
                    && !SemanticExpressionWalk::all(Some(&Arc::new(arguments[2].clone()))).iter().any(|l| matches!(&l.kind, SemanticExpressionKind::Local { id, .. } if id == target_id))
                {
                    let host = prev.unwrap_or_else(|| {
                        Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Unknown {
                                reason: Arc::from("prior-value"),
                                address: None,
                            },
                            ty: value.ty.clone(),
                            evidence: value.evidence.clone(),
                        })
                    });
                    let orig_args: Arc<[SemanticExpression]> = match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { arguments: av, .. } => av.clone(),
                        _ => unreachable!(),
                    };
                    let mut kind = value.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind {
                        let new_args: Vec<SemanticExpression> = vec![(*host).clone(), orig_args[1].clone(), orig_args[2].clone()];
                        *a = Arc::from(new_args);
                    }
                    intra_block_defs.insert(
                        *target_id,
                        Arc::new(SemanticExpression {
                            kind,
                            ty: value.ty.clone(),
                            evidence: value.evidence.clone(),
                        }),
                    );
                }
            }
        }
    }

    pub(crate) fn is_lane_read(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane") && arguments.len() == 2 && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }))
    }

    pub(crate) fn is_field_of_insert(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Field { is_static: false, receiver: Some(receiver), .. } if matches!(&receiver.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part"))
    }

    pub(crate) fn is_scalar_convert_of_packed(expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
            return false;
        };
        if !matches!(
            operator.as_ref(),
            "float_convert" | "int_convert" | "uint_convert"
        ) {
            return false;
        }
        matches!(operand.ty, TypeConstraint::ManagedValue { .. })
            || matches!(&operand.ty, TypeConstraint::Float { width, .. } if *width >= 64)
            || matches!(operand.kind, SemanticExpressionKind::Binary { .. })
    }

    pub(crate) fn is_packed_vector_load_candidate(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "load.unknown" && arguments.len() == 2 && matches!(&arguments[0].ty, TypeConstraint::Float { width, .. } if *width >= 64) && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }))
    }

    // C# partial surface; currently unwired.
    #[allow(dead_code)]
    pub(crate) fn invalidate_local_in_defs(
        map: &mut IndexMap<i32, Arc<SemanticExpression>>,
        local_id: i32,
    ) {
        map.shift_remove(&local_id);
        for key in map.keys().copied().collect::<Vec<_>>() {
            let value = map.get(&key).cloned().unwrap();
            if SemanticExpressionWalk::all(Some(&value)).iter().any(
                |l| matches!(&l.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id),
            ) {
                map.shift_remove(&key);
            }
        }
    }

    pub(crate) fn reads_memory(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression)).iter().any(|n| {
            matches!(
                n.kind,
                SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
                    | SemanticExpressionKind::Call { .. }
            ) || matches!(&n.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("load."))
        })
    }

    pub(crate) fn has_side_effect(expression: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all(Some(expression)).iter().any(|n| {
            matches!(
                n.kind,
                SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. }
            ) || matches!(&n.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call.") || name.starts_with("store."))
        })
    }

    pub(crate) fn is_pure_wide_base(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => {
                receiver.is_none()
                    || receiver
                        .as_ref()
                        .is_some_and(|r| Self::is_pure_wide_base(r))
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::is_pure_wide_base(array)
                    && Self::is_pure_wide_base(index)
                    && second.as_ref().is_none_or(|s| Self::is_pure_wide_base(s))
                    && extra_indices.iter().all(|e| Self::is_pure_wide_base(e))
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "cast" | "truncate" | "zero_extend" | "sign_extend"
                ) =>
            {
                Self::is_pure_wide_base(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "+" | "-" | "*" | "<<" | ">>" | ">>u" | "&" | "|"
            ) =>
            {
                Self::is_pure_wide_base(left) && Self::is_pure_wide_base(right)
            }
            _ => false,
        }
    }

    pub(crate) fn try_rodata_address(arguments: &[SemanticExpression]) -> Option<u64> {
        if arguments.len() == 1 {
            let direct = super::semantic_constants::SemanticConstants::try_int64(&arguments[0])?;
            return Some(direct as u64);
        }
        if arguments.len() == 2 {
            let page = super::semantic_constants::SemanticConstants::try_int64(&arguments[0])?;
            let disp = super::semantic_constants::SemanticConstants::try_int64(&arguments[1])?;
            return Some((page as u64).wrapping_add(disp as u64));
        }
        None
    }

    pub(crate) fn is_pure_packed_tree(
        expression: &SemanticExpression,
        allow_single_lane_field: bool,
        memory: Option<&dyn IConstantMemoryReader>,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && matches!(arguments.len(), 1 | 2) =>
            {
                memory.is_some_and(|m| {
                    Self::try_rodata_address(arguments).is_some_and(|addr| {
                        m.is_read_only(addr, if *access_width > 0 { *access_width } else { 8 })
                    })
                })
            }
            SemanticExpressionKind::Field { receiver, .. }
                if super::wide_access_evidence::WideAccessEvidence::read(&expression.evidence)
                    .is_some_and(|(w, _)| w >= 2) =>
            {
                receiver.is_none()
                    || receiver
                        .as_ref()
                        .is_some_and(|r| Self::is_pure_wide_base(r))
            }
            SemanticExpressionKind::Field { receiver, .. } if allow_single_lane_field => {
                receiver.is_none()
                    || receiver
                        .as_ref()
                        .is_some_and(|r| Self::is_pure_wide_base(r))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "Default" && arguments.is_empty() => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "insert.compound_part"
                && arguments.len() == 3
                && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }) =>
            {
                Self::is_pure_packed_tree(&arguments[0], allow_single_lane_field, memory)
                    && Self::is_pure_packed_tree(&arguments[2], allow_single_lane_field, memory)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ssa.select" | "cselect") && arguments.len() == 3 => {
                Self::is_pure_packed_tree(&arguments[0], allow_single_lane_field, memory)
                    && Self::is_pure_packed_tree(&arguments[1], allow_single_lane_field, memory)
                    && Self::is_pure_packed_tree(&arguments[2], allow_single_lane_field, memory)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::is_pure_packed_tree(operand, allow_single_lane_field, memory)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure_packed_tree(left, allow_single_lane_field, memory)
                    && Self::is_pure_packed_tree(right, allow_single_lane_field, memory)
            }
            _ => false,
        }
    }

    pub(crate) fn try_scalar_float32(value: &SemanticExpression) -> Option<TypeConstraint> {
        if matches!(value.ty, TypeConstraint::Float { width: 32, .. }) {
            return Some(value.ty.clone());
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
        {
            let tf = Self::try_scalar_float32(&arguments[1]);
            let ff = Self::try_scalar_float32(&arguments[2]);
            if let Some(tf) = tf
                && (ff.is_some() || Self::is_zero_value(&arguments[2]))
            {
                return Some(tf);
            }
            if let Some(ff) = ff
                && Self::is_zero_value(&arguments[1])
            {
                return Some(ff);
            }
        }
        None
    }

    pub(crate) fn trace_lane_reads() -> bool {
        crate::cached_env!("IL2CPP_TRACE_LANEREAD") == Some("1")
    }
}

fn semantic_local_renumbering_base() -> i32 {
    khymics_core::ir::SemanticLocalRenumbering::NESTED_BASE
}

/// C# `LaneReader` sealed class。内部可变状态走 RefCell（map 回调须为 Fn）。
pub struct LaneReader {
    pub lookup: Arc<dyn IInstanceFieldLookup>,
    pub resolver: RefCell<AccessPathResolver>,
    pub evaluator: RefCell<AddressEvaluator>,
    pub context: TypeKey,
    pub memory: Option<Arc<dyn IConstantMemoryReader>>,
    pub method: Option<SemanticMethod>,
    pub all_definitions: Option<IndexMap<i32, Arc<SemanticExpression>>>,
    pub return_type: TypeConstraint,
    pub next_local: Cell<i32>,
    pub packed_vector_locals: HashSet<i32>,
    pub integral_bit_carrier_locals: HashSet<i32>,
    pub expected_unknown_use_types: IndexMap<i32, TypeConstraint>,
    pub definitions: RefCell<IndexMap<i32, Arc<SemanticExpression>>>,
    pub definition_sites: IndexMap<i32, (i32, i32, IndexMap<i32, Arc<SemanticExpression>>)>,
    pub declared_value_types: IndexMap<i32, Option<TypeConstraint>>,
    pub declared_scalar_floats: IndexMap<i32, Option<TypeConstraint>>,
    pub snapshots: RefCell<IndexMap<i32, Vec<SemanticStatement>>>,
    pub retyped_bit_carriers: RefCell<IndexMap<i32, TypeConstraint>>,
    taken: RefCell<IndexMap<(i32, i64, i32, String), Arc<SemanticExpression>>>,
    slots: RefCell<HashSet<i32>>,
    why: RefCell<Option<String>>,
    /// C# `_cursors ??= ArrayAddressing.CollectByteCursors(Method)` 懒缓存。
    cursors:
        RefCell<Option<std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>>,
}

const LANE_MAX_DEPTH: i32 = 16;

impl LaneReader {
    pub fn new(
        lookup: Arc<dyn IInstanceFieldLookup>,
        resolver: AccessPathResolver,
        evaluator: AddressEvaluator,
        context: TypeKey,
    ) -> Self {
        Self {
            lookup,
            resolver: RefCell::new(resolver),
            evaluator: RefCell::new(evaluator),
            context,
            memory: None,
            method: None,
            all_definitions: None,
            return_type: TypeConstraint::unknown(khymics_core::evidence::EvidenceSet::empty()),
            next_local: Cell::new(0),
            packed_vector_locals: HashSet::new(),
            integral_bit_carrier_locals: HashSet::new(),
            expected_unknown_use_types: IndexMap::new(),
            definitions: RefCell::new(IndexMap::new()),
            definition_sites: IndexMap::new(),
            declared_value_types: IndexMap::new(),
            declared_scalar_floats: IndexMap::new(),
            snapshots: RefCell::new(IndexMap::new()),
            retyped_bit_carriers: RefCell::new(IndexMap::new()),
            taken: RefCell::new(IndexMap::new()),
            slots: RefCell::new(HashSet::new()),
            why: RefCell::new(None),
            cursors: RefCell::new(None),
        }
    }

    fn resolver_slot_width(&self, ty: &TypeConstraint) -> Option<i32> {
        self.resolver.borrow().slot_width(ty)
    }

    fn definition_site(
        &self,
        local: i32,
    ) -> Option<(i32, i32, IndexMap<i32, Arc<SemanticExpression>>)> {
        self.definition_sites.get(&local).cloned()
    }

    fn declared_value_type(&self, local: i32) -> Option<TypeConstraint> {
        self.declared_value_types.get(&local).cloned().flatten()
    }

    fn declared_scalar_float(&self, local: i32) -> Option<TypeConstraint> {
        self.declared_scalar_floats.get(&local).cloned().flatten()
    }

    fn fail(&self, why: &str) -> Option<Arc<SemanticExpression>> {
        let mut slot = self.why.borrow_mut();
        if slot.is_none() {
            *slot = Some(why.to_string());
        }
        None
    }

    pub fn is_packed_vector_load(&self, expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "load.unknown" && arguments.len() == 2 && matches!(&arguments[0].ty, TypeConstraint::Float { width, .. } if *width >= 64) && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if self.packed_vector_locals.contains(id)) && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. }))
    }

    pub fn is_handled_lane_read(&self, expression: &SemanticExpression) -> bool {
        AccessPathFolding::is_lane_read(expression) || self.is_packed_vector_load(expression)
    }

    fn wanted(
        &self,
        lane: &Arc<SemanticExpression>,
        consumer: &TypeConstraint,
        slot: bool,
        count: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        if let Some(value) = self.read(lane, Some(consumer), slot) {
            count.set(count.get() + 1);
            return value;
        }
        held_rename(lane, count)
    }

    pub fn rewrite(&self, statement: &SemanticStatement, folded: &Cell<i32>) -> SemanticStatement {
        let count = Cell::new(folded.get());
        let mut statement = statement.clone();

        // 赋给窄整数 / 按窄整数返回：只用到低几个字节。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && (!matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. })
                || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat")))
            && let Some(low) = self.low_bytes_for(value, &target.ty)
        {
            count.set(count.get() + 1);
            statement = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: low,
                },
                evidence: statement.evidence.clone(),
            };
        } else if let SemanticStatementKind::Return {
            value: Some(returned),
        } = &statement.kind
            && let Some(low) = self.low_bytes_for(returned, &self.return_type.clone())
        {
            count.set(count.get() + 1);
            statement = SemanticStatement {
                kind: SemanticStatementKind::Return { value: Some(low) },
                evidence: statement.evidence.clone(),
            };
        }

        if let SemanticStatementKind::Assign {
            target,
            value: assigned,
        } = &statement.kind
            && self.is_handled_lane_read(assigned)
        {
            let is_slot = matches!(
                target.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            );
            let consumer_type = if matches!(target.ty, TypeConstraint::Unknown { .. })
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && let Some(inferred) = self.expected_unknown_use_types.get(id)
            {
                inferred.clone()
            } else {
                target.ty.clone()
            };
            let value = self.wanted(assigned, &consumer_type, is_slot, &count);
            let is_held = matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), LANE_HELD | LANE_HELD_REGISTER | LANE_HELD_UNKNOWN));
            if is_held
                && let SemanticExpressionKind::Local { id: carrier_id, .. } = &target.kind
                && let TypeConstraint::Float {
                    width: carrier_bits,
                    ..
                } = &target.ty
                && matches!(*carrier_bits, 32 | 64)
                && self.integral_bit_carrier_locals.contains(carrier_id)
            {
                let carrier_idx = match &assigned.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                        if arguments.len() == 2 =>
                    {
                        AccessPathFacts::try_integer(&arguments[1])
                    }
                    _ => None,
                };
                if let Some(carrier_idx) = carrier_idx.filter(|i| *i >= 0) {
                    let carrier_bytes = carrier_bits / 8;
                    let raw_resolved = match &assigned.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                            let base = Arc::new(arguments[0].clone());
                            self.bytes(
                                &base,
                                carrier_idx * self.unit(assigned) as i64,
                                carrier_bytes,
                                None,
                                &assigned.evidence,
                                0,
                                false,
                            )
                        }
                        _ => None,
                    };
                    if let Some(raw_resolved) = raw_resolved
                        && self.resolver_slot_width(&raw_resolved.ty) == Some(carrier_bytes)
                        && Self::kind_of(&raw_resolved.ty) == 'i'
                    {
                        count.set(count.get() + 1);
                        self.retyped_bit_carriers
                            .borrow_mut()
                            .insert(*carrier_id, raw_resolved.ty.clone());
                        let mut new_target = (**target).clone();
                        new_target.ty = raw_resolved.ty.clone();
                        statement = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(new_target),
                                value: raw_resolved,
                            },
                            evidence: statement.evidence.clone(),
                        };
                    } else {
                        statement = SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value,
                            },
                            evidence: statement.evidence.clone(),
                        };
                    }
                } else {
                    statement = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value,
                        },
                        evidence: statement.evidence.clone(),
                    };
                }
            } else if !Arc::ptr_eq(&value, assigned) {
                statement = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value,
                    },
                    evidence: statement.evidence.clone(),
                };
            }
        }

        // 内联属性写 / 调用 / 构造实参按形参类型解。
        statement = SemanticExpressionMap::map_statement(&statement, &|expression| {
            if let SemanticExpressionKind::Call {
                inlined_accessor,
                inlined_field: Some(backing),
                arguments,
                ..
            } = &expression.kind
                && *inlined_accessor == khymics_core::ir::InlinedAccessorKind::Setter
                && arguments.len() == 1
                && self.is_handled_lane_read(&Arc::new(arguments[0].clone()))
                && let Some(slot) = self.field_type(backing)
            {
                let only = Arc::new(arguments[0].clone());
                let stored = self.wanted(&only, &slot, true, &count);
                if Arc::ptr_eq(&stored, &only) {
                    return expression;
                }
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::Call { arguments: a, .. } = &mut kind {
                    *a = Arc::from(vec![(*stored).clone()]);
                }
                return Arc::new(SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                });
            }
            let (arguments, parameters, is_member_init): (
                Vec<SemanticExpression>,
                Vec<TypeConstraint>,
                bool,
            ) = match &expression.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() && !arguments.is_empty() => {
                    (arguments.to_vec(), parameter_types.to_vec(), false)
                }
                SemanticExpressionKind::NewObject { .. } => {
                    let ctors = self.resolver.borrow().constructor_signatures.clone();
                    let parts = self.resolver.borrow().value_type_parts.clone();
                    let params = AccessPathFolding::resolve_new_object_parameter_types(
                        &expression,
                        &*self.lookup,
                        &self.context,
                        ctors.as_deref(),
                        parts.as_deref(),
                    );
                    match &expression.kind {
                        SemanticExpressionKind::NewObject {
                            arguments, members, ..
                        } => (arguments.to_vec(), params, !members.is_empty()),
                        _ => unreachable!(),
                    }
                }
                _ => return expression,
            };
            if arguments.is_empty() || parameters.is_empty() {
                return expression;
            }
            let mut replaced: Option<Vec<SemanticExpression>> = None;
            for index in 0..arguments.len().min(parameters.len()) {
                let arg_arc = Arc::new(arguments[index].clone());
                if self.is_handled_lane_read(&arg_arc) {
                    let argument =
                        self.wanted(&arg_arc, &parameters[index], is_member_init, &count);
                    if !Arc::ptr_eq(&argument, &arg_arc) {
                        let list = replaced.get_or_insert_with(|| arguments.clone());
                        if list.len() <= index {
                            list.resize(index + 1, arguments[index].clone());
                        }
                        list[index] = (*argument).clone();
                        continue;
                    }
                }
                if let Some((source, start, width)) =
                    self.narrowed_lane_bytes(&arg_arc, Some(&parameters[index]))
                    && let Some(narrowed) = self.bytes(
                        &source,
                        start,
                        width,
                        Some(&parameters[index]),
                        &arguments[index].evidence,
                        0,
                        false,
                    )
                {
                    count.set(count.get() + 1);
                    let list = replaced.get_or_insert_with(|| arguments.clone());
                    if list.len() <= index {
                        list.resize(index + 1, arguments[index].clone());
                    }
                    list[index] = (*narrowed).clone();
                } else if let Some(low) = self.low_bytes_for(&arg_arc, &parameters[index]) {
                    count.set(count.get() + 1);
                    let list = replaced.get_or_insert_with(|| arguments.clone());
                    if list.len() <= index {
                        list.resize(index + 1, arguments[index].clone());
                    }
                    list[index] = (*low).clone();
                }
            }
            match replaced {
                None => expression,
                Some(new_args) => {
                    let mut kind = expression.kind.clone();
                    match &mut kind {
                        SemanticExpressionKind::Call { arguments: a, .. } => {
                            *a = Arc::from(new_args)
                        }
                        SemanticExpressionKind::NewObject { arguments: a, .. } => {
                            *a = Arc::from(new_args)
                        }
                        _ => {}
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                }
            }
        });

        // 按整字节截出来的用处。
        statement = SemanticExpressionMap::map_statement(&statement, &|expression| {
            if let Some((source, start, width)) = self.narrowed_lane_bytes(&expression, None)
                && let Some(resolved) = self.bytes(
                    &source,
                    start,
                    width,
                    Some(&expression.ty),
                    &expression.evidence,
                    0,
                    false,
                )
            {
                count.set(count.get() + 1);
                return resolved;
            }
            expression
        });

        // 布尔位测试。
        statement = SemanticExpressionMap::map_statement(&statement, &|expression| {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
                && matches!(operator.as_ref(), "!=" | "==")
            {
                let zero_right = AccessPathFacts::try_integer(right) == Some(0);
                let zero_left = AccessPathFacts::try_integer(left) == Some(0);
                if zero_right || zero_left {
                    let tested = if zero_right { left } else { right };
                    if let SemanticExpressionKind::Binary {
                        operator: mop,
                        left: ml,
                        right: mr,
                    } = &tested.kind
                        && mop.as_ref() == "&"
                    {
                        let mask_right_one = AccessPathFacts::try_integer(mr) == Some(1);
                        let mask_left_one = AccessPathFacts::try_integer(ml) == Some(1);
                        if mask_right_one || mask_left_one {
                            let masked_operand = if mask_right_one { ml } else { mr };
                            let bool_type = TypeConstraint::Integer {
                                width: 1,
                                signedness: Signedness::Unsigned,
                                evidence: expression.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            };
                            let low_bool = self.low_bytes(masked_operand, 1, &bool_type, 0);
                            let unwrapped = unwrap_convert(&low_bool);
                            if !Arc::ptr_eq(&low_bool, masked_operand)
                                && matches!(unwrapped.ty, TypeConstraint::Integer { width: 1, .. })
                            {
                                count.set(count.get() + 1);
                                return if operator.as_ref() == "!=" {
                                    unwrapped
                                } else {
                                    Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Unary {
                                            operator: Arc::from("!"),
                                            operand: unwrapped,
                                        },
                                        ty: bool_type,
                                        evidence: expression.evidence.clone(),
                                    })
                                };
                            }
                        }
                    }
                }
            }
            expression
        });

        // 截断 / 掩码 / 右移高半 / 窄二元运算。
        statement = SemanticExpressionMap::map_statement(&statement, &|expression| {
            if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
                && matches!(operator.as_ref(), "truncate" | "cast")
                && self.is_narrowable_integral(&expression.ty)
                && let Some(demanded) = self
                    .resolver_slot_width(&expression.ty)
                    .filter(|w| matches!(*w, 1 | 2 | 4))
            {
                let low = self.low_bytes(operand, demanded, &expression.ty, 0);
                if !Arc::ptr_eq(&low, operand) {
                    count.set(count.get() + 1);
                    if operator.as_ref() == "cast"
                        && self.fits(&low.ty, Some(&expression.ty))
                        && self.resolver_slot_width(&low.ty) == Some(demanded)
                    {
                        return low;
                    }
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::Unary { operand: o, .. } = &mut kind {
                        *o = low;
                    }
                    return Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
                return expression;
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &expression.kind
                && operator.as_ref() == "&"
            {
                let right_is_mask = AccessPathFacts::try_integer(right).is_some_and(|v| v > 0);
                let left_is_mask = AccessPathFacts::try_integer(left).is_some_and(|v| v > 0);
                if right_is_mask || left_is_mask {
                    let (mask_val, mask_target, is_right) = if right_is_mask {
                        (
                            AccessPathFacts::try_integer(right).unwrap(),
                            left.clone(),
                            true,
                        )
                    } else {
                        (
                            AccessPathFacts::try_integer(left).unwrap(),
                            right.clone(),
                            false,
                        )
                    };
                    if mask_val == 1 {
                        let bool_type = TypeConstraint::Integer {
                            width: 1,
                            signedness: Signedness::Unsigned,
                            evidence: expression.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        };
                        let low_bool = self.low_bytes(&mask_target, 1, &bool_type, 0);
                        if !Arc::ptr_eq(&low_bool, &mask_target) {
                            let unwrapped = unwrap_convert(&low_bool);
                            if matches!(unwrapped.ty, TypeConstraint::Integer { width: 1, .. }) {
                                count.set(count.get() + 1);
                                return unwrapped;
                            }
                        }
                    }
                    let mask_bytes = if mask_val & !0xFF == 0 {
                        1
                    } else if mask_val & !0xFFFF == 0 {
                        2
                    } else {
                        0
                    };
                    if matches!(mask_bytes, 1 | 2) {
                        let byte_type = TypeConstraint::Integer {
                            width: mask_bytes * 8,
                            signedness: Signedness::Unsigned,
                            evidence: expression.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        };
                        let low_operand = self.low_bytes(&mask_target, mask_bytes, &byte_type, 0);
                        if !Arc::ptr_eq(&low_operand, &mask_target) {
                            let unwrapped = unwrap_convert(&low_operand);
                            if !matches!(unwrapped.ty, TypeConstraint::Integer { width: 1, .. }) {
                                count.set(count.get() + 1);
                                let mut kind = expression.kind.clone();
                                if let SemanticExpressionKind::Binary {
                                    left: l, right: r, ..
                                } = &mut kind
                                {
                                    if is_right {
                                        *l = low_operand;
                                    } else {
                                        *r = low_operand;
                                    }
                                }
                                return Arc::new(SemanticExpression {
                                    kind,
                                    ty: expression.ty.clone(),
                                    evidence: expression.evidence.clone(),
                                });
                            }
                        }
                    }
                }
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left: shifted_lane,
                right: shift_amount,
            } = &expression.kind
                && matches!(operator.as_ref(), ">>" | ">>u")
                && let Some(shift_bits) = AccessPathFacts::try_integer(shift_amount)
                && shift_bits > 0
                && shift_bits < 64
                && shift_bits % 8 == 0
            {
                let mut unwrapped_shift = shifted_lane.clone();
                loop {
                    let SemanticExpressionKind::Unary {
                        operator: uop,
                        operand: inner,
                        ..
                    } = &unwrapped_shift.kind
                    else {
                        break;
                    };
                    if !matches!(uop.as_ref(), "cast" | "zero_extend" | "sign_extend") {
                        break;
                    }
                    let narrows = matches!(
                        (self.resolver_slot_width(&unwrapped_shift.ty), self.resolver_slot_width(&inner.ty)),
                        (Some(after), Some(before)) if after < before
                    );
                    if narrows {
                        break;
                    }
                    unwrapped_shift = inner.clone();
                }
                let shift_lane: Option<Arc<SemanticExpression>> = match &unwrapped_shift.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                        Some(unwrapped_shift.clone())
                    }
                    SemanticExpressionKind::Local { id, .. } => {
                        let defs = self.definitions.borrow();
                        defs.get(id).cloned().or_else(|| {
                            self.definition_site(*id)
                                .and_then(|(_, _, site_defs)| site_defs.get(id).cloned())
                        })
                    }
                    _ => None,
                };
                if let Some(shift_lane) = shift_lane
                    && AccessPathFolding::is_lane_read(&shift_lane)
                    && shift_bits / 8 < self.unit(&shift_lane) as i64
                    && let Some(high_field) = self.bytes(
                        &unwrapped_shift,
                        shift_bits / 8,
                        self.unit(&shift_lane) - (shift_bits / 8) as i32,
                        None,
                        &expression.evidence,
                        0,
                        false,
                    )
                {
                    count.set(count.get() + 1);
                    return high_field;
                }
            }
            if let SemanticExpressionKind::Binary { operator, .. } = &expression.kind
                && matches!(operator.as_ref(), "+" | "-" | "*" | "&" | "|" | "^")
                && matches!(expression.ty, TypeConstraint::Integer { .. })
                && let Some(demanded) = self
                    .resolver_slot_width(&expression.ty)
                    .filter(|w| matches!(*w, 1 | 2 | 4))
            {
                let low = self.low_bytes(&expression, demanded, &expression.ty.clone(), 0);
                if !Arc::ptr_eq(&low, &expression) {
                    count.set(count.get() + 1);
                    return low;
                }
            }
            expression
        });

        // insert.compound_part 结果读值类型字段。
        statement = SemanticExpressionMap::map_statement(&statement, &|expression| {
            if let SemanticExpressionKind::Field {
                is_static: false,
                receiver: Some(receiver),
                key,
                ..
            } = &expression.kind
                && matches!(&receiver.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part")
                && let Some(value_fields) = self
                    .lookup
                    .value_type_instance_fields(&key.declaring_type, Some(&self.context))
                && !value_fields.is_empty()
                && let Some(matched) = value_fields.iter().find(|item| {
                    item.key == *key
                        || khymics_core::model::FieldKey::same_definition(&item.key, key)
                })
                && let Some(field_width) =
                    self.resolver_slot_width(&expression.ty).filter(|w| *w > 0)
                && let Some(resolved) = self.bytes(
                    receiver,
                    matched.offset as i64,
                    field_width,
                    Some(&expression.ty),
                    &expression.evidence,
                    0,
                    false,
                )
            {
                count.set(count.get() + 1);
                return resolved;
            }
            expression
        });

        // fcvt 类标量转换只读最低 lane。
        statement = SemanticExpressionMap::map_statement(&statement, &|expression| {
            if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
                && matches!(
                    operator.as_ref(),
                    "float_convert" | "int_convert" | "uint_convert"
                )
                && ((matches!(&operand.ty, TypeConstraint::ManagedValue { ty: mv, .. } if self.lookup.is_value_type(mv, Some(&self.context)) == Some(true))
                    && self.enum_of(&operand.ty).is_none())
                    || matches!(&operand.kind, SemanticExpressionKind::Binary { operator: bop, .. } if matches!(bop.as_ref(), "+" | "+f" | "-" | "-f" | "*" | "*f" | "/" | "/f")))
            {
                let lane_type = match &expression.ty {
                    TypeConstraint::Float { .. } => expression.ty.clone(),
                    _ => TypeConstraint::Float {
                        width: 32,
                        evidence: expression.evidence.clone(),
                    },
                };
                let lane_width = self.resolver_slot_width(&lane_type).unwrap_or(4);
                if let Some(peeled) = self.bytes(
                    operand,
                    0,
                    lane_width,
                    Some(&lane_type),
                    &expression.evidence,
                    0,
                    false,
                ) && !Arc::ptr_eq(&peeled, operand)
                {
                    count.set(count.get() + 1);
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::Unary { operand: o, .. } = &mut kind {
                        *o = peeled;
                    }
                    return Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }
            expression
        });

        // 其余按读自己定的型。
        statement = SemanticExpressionMap::map_statement(&statement, &|expression| {
            if self.is_handled_lane_read(&expression)
                && let Some(value) = self.read(&expression, None, false)
            {
                count.set(count.get() + 1);
                return value;
            }
            expression
        });

        folded.set(count.get());
        SemanticExpressionMap::map_statement(&statement, &|expression| {
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind {
                let restored = match name.as_ref() {
                    LANE_HELD => Some("load.compound_part"),
                    LANE_HELD_REGISTER => Some("load.register_lane"),
                    LANE_HELD_UNKNOWN => Some("load.unknown"),
                    _ => None,
                };
                if let Some(restored_name) = restored {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { name: n, .. } = &mut kind {
                        *n = Arc::from(restored_name);
                    }
                    return Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                }
            }
            expression
        })
    }

    fn is_narrowable_integral(&self, ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) || self.enum_of(ty).is_some()
    }

    fn low_bytes_for(
        &self,
        value: &Arc<SemanticExpression>,
        consumer: &TypeConstraint,
    ) -> Option<Arc<SemanticExpression>> {
        let demanded = self
            .resolver_slot_width(consumer)
            .filter(|w| matches!(*w, 1 | 2 | 4))?;
        let is_packed_source = matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat"))
            || matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if self.packed_vector_locals.contains(id));
        if !self.is_narrowable_integral(consumer)
            && !(is_packed_source && matches!(consumer, TypeConstraint::Float { width: 32, .. }))
        {
            return None;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
        {
            let when_true = Arc::new(arguments[1].clone());
            let when_false = Arc::new(arguments[2].clone());
            let left = self
                .low_bytes_for(&when_true, consumer)
                .unwrap_or_else(|| when_true.clone());
            let right = self
                .low_bytes_for(&when_false, consumer)
                .unwrap_or_else(|| when_false.clone());
            if Arc::ptr_eq(&left, &when_true) && Arc::ptr_eq(&right, &when_false) {
                return None;
            }
            let mut kind = value.kind.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind {
                *a = Arc::from(vec![
                    arguments[0].clone(),
                    (*left).clone(),
                    (*right).clone(),
                ]);
            }
            return Some(Arc::new(SemanticExpression {
                kind,
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            }));
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
        {
            let inner = Arc::new(arguments[0].clone());
            return self.low_bytes_for(&inner, consumer).map(|low_inner| {
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind {
                    *a = Arc::from(vec![(*low_inner).clone()]);
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: value.ty.clone(),
                    evidence: value.evidence.clone(),
                })
            });
        }
        let low = self.low_bytes(value, demanded, consumer, 0);
        if Arc::ptr_eq(&low, value) {
            None
        } else {
            Some(low)
        }
    }

    fn low_bytes(
        &self,
        value: &Arc<SemanticExpression>,
        bytes: i32,
        narrow: &TypeConstraint,
        depth: i32,
    ) -> Arc<SemanticExpression> {
        if depth > LANE_MAX_DEPTH {
            return value.clone();
        }
        match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane")
                && arguments.len() == 2 =>
            {
                let Some(index) = AccessPathFacts::try_integer(&arguments[1]) else {
                    return value.clone();
                };
                let base = Arc::new(arguments[0].clone());
                self.bytes(
                    &base,
                    index * self.unit(value) as i64,
                    bytes,
                    Some(narrow),
                    &value.evidence,
                    0,
                    false,
                )
                .unwrap_or_else(|| value.clone())
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat") =>
            {
                self.bytes(value, 0, bytes, Some(narrow), &value.evidence, 0, false)
                    .unwrap_or_else(|| value.clone())
            }
            SemanticExpressionKind::Local { id, .. } => {
                let defined = {
                    let defs = self.definitions.borrow();
                    defs.get(id).cloned()
                }
                .or_else(|| {
                    self.definition_site(*id)
                        .and_then(|(_, _, site_defs)| site_defs.get(id).cloned())
                });
                let Some(def_expr) = defined else {
                    return value.clone();
                };
                let is_lane_def = matches!(&def_expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound_part" | "load.register_lane" | "insert.compound_part" | "arm64.lane_splat"));
                if is_lane_def {
                    return self
                        .bytes(value, 0, bytes, Some(narrow), &value.evidence, 0, false)
                        .unwrap_or_else(|| value.clone());
                }
                let is_bin_or_un = matches!(&def_expr.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "-" | "*" | "&" | "|" | "^" | "<<"))
                    || matches!(&def_expr.kind, SemanticExpressionKind::Unary { operator, .. } if matches!(operator.as_ref(), "~" | "-" | "neg" | "truncate" | "cast" | "zero_extend" | "sign_extend"));
                if is_bin_or_un {
                    let low_def = self.low_bytes(&def_expr, bytes, narrow, depth + 1);
                    if !Arc::ptr_eq(&low_def, &def_expr) {
                        return low_def;
                    }
                }
                value.clone()
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "-" | "*" | "&" | "|" | "^" | "<<") => {
                if operator.as_ref() == "<<" {
                    let low_shifted = self.low_bytes(left, bytes, narrow, depth + 1);
                    if Arc::ptr_eq(&low_shifted, left) {
                        return value.clone();
                    }
                    let mut kind = value.kind.clone();
                    if let SemanticExpressionKind::Binary { left: l, .. } = &mut kind {
                        *l = low_shifted;
                    }
                    return Arc::new(SemanticExpression {
                        kind,
                        ty: narrow.clone(),
                        evidence: value.evidence.clone(),
                    });
                }
                let low_left = self.low_bytes(left, bytes, narrow, depth + 1);
                let low_right = self.low_bytes(right, bytes, narrow, depth + 1);
                if Arc::ptr_eq(&low_left, left) && Arc::ptr_eq(&low_right, right) {
                    return value.clone();
                }
                if operator.as_ref() == "&"
                    && bytes == 1
                    && matches!(narrow, TypeConstraint::Integer { width: 1, .. })
                {
                    if let Some(ml) = AccessPathFacts::try_integer(&low_left)
                        && ml & 0xFF == 1
                        && matches!(low_right.ty, TypeConstraint::Integer { width: 1, .. })
                    {
                        return low_right;
                    }
                    if let Some(mr) = AccessPathFacts::try_integer(&low_right)
                        && mr & 0xFF == 1
                        && matches!(low_left.ty, TypeConstraint::Integer { width: 1, .. })
                    {
                        return low_left;
                    }
                }
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::Binary {
                    left: l, right: r, ..
                } = &mut kind
                {
                    *l = low_left;
                    *r = low_right;
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: narrow.clone(),
                    evidence: value.evidence.clone(),
                })
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "~" | "-" | "neg") =>
            {
                let low_inner = self.low_bytes(operand, bytes, narrow, depth + 1);
                if Arc::ptr_eq(&low_inner, operand) {
                    return value.clone();
                }
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::Unary { operand: o, .. } = &mut kind {
                    *o = low_inner;
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: narrow.clone(),
                    evidence: value.evidence.clone(),
                })
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "truncate" | "cast" | "zero_extend" | "sign_extend"
                ) && (matches!(
                    value.ty,
                    TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                ) && self
                    .resolver_slot_width(&value.ty)
                    .is_none_or(|w| w >= bytes)
                    && matches!(
                        operand.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
                    )
                    && self
                        .resolver_slot_width(&operand.ty)
                        .is_none_or(|w| w >= bytes)) =>
            {
                let low_inner = self.low_bytes(operand, bytes, narrow, depth + 1);
                if Arc::ptr_eq(&low_inner, operand) {
                    return value.clone();
                }
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::Unary { operand: o, .. } = &mut kind {
                    *o = low_inner;
                }
                Arc::new(SemanticExpression {
                    kind,
                    ty: value.ty.clone(),
                    evidence: value.evidence.clone(),
                })
            }
            _ => value.clone(),
        }
    }

    fn narrowed_lane_bytes(
        &self,
        expression: &Arc<SemanticExpression>,
        consumer: Option<&TypeConstraint>,
    ) -> Option<(Arc<SemanticExpression>, i64, i32)> {
        let SemanticExpressionKind::Unary { operator, operand } = &expression.kind else {
            return None;
        };
        if !matches!(operator.as_ref(), "truncate" | "cast") {
            return None;
        }
        if operator.as_ref() == "cast" && !self.is_narrowable_integral(&expression.ty) {
            return None;
        }
        let own = if matches!(expression.ty, TypeConstraint::Unknown { .. }) {
            None
        } else {
            self.resolver_slot_width(&expression.ty)
        };
        let wanted = consumer
            .filter(|c| !matches!(c, TypeConstraint::Unknown { .. }))
            .and_then(|c| self.resolver_slot_width(c));
        let width = match (own, wanted) {
            (Some(o), Some(w)) if o > 0 && w > 0 => o.min(w),
            (Some(o), _) => o,
            (_, Some(w)) => w,
            _ => return None,
        };
        if width <= 0 {
            return None;
        }
        let mut shift: i64 = 0;
        let mut inner = widened_of(operand, self);
        if let SemanticExpressionKind::Binary {
            operator: bop,
            left: shifted,
            right: amount,
        } = &inner.kind
            && matches!(bop.as_ref(), ">>" | ">>u")
            && let Some(bits) = AccessPathFacts::try_integer(amount)
            && bits >= 0
            && bits % 8 == 0
        {
            shift = bits / 8;
            inner = widened_of(shifted, self);
        }
        let lane: Option<Arc<SemanticExpression>> = match &inner.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. } => Some(inner.clone()),
            SemanticExpressionKind::Local { id, .. } => {
                let defs = self.definitions.borrow();
                defs.get(id).cloned().or_else(|| {
                    self.definition_site(*id)
                        .and_then(|(_, _, site_defs)| site_defs.get(id).cloned())
                })
            }
            _ => None,
        };
        let lane = lane?;
        if AccessPathFolding::is_lane_read(&lane)
            && (operator.as_ref() == "truncate" || shift > 0 || width < self.unit(&lane))
            && shift + width as i64 <= self.unit(&lane) as i64
        {
            Some((inner, shift, width))
        } else {
            None
        }
    }

    pub fn describe(
        &self,
        value: &Arc<SemanticExpression>,
        all: &IndexMap<i32, Arc<SemanticExpression>>,
        depth: i32,
    ) -> String {
        let kind = match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.to_string(),
            SemanticExpressionKind::Field { .. } => {
                format!(
                    "field/{}",
                    super::wide_access_evidence::WideAccessEvidence::read(&value.evidence)
                        .map(|(w, _)| w)
                        .unwrap_or(0)
                )
            }
            SemanticExpressionKind::Constant { .. } => "constant".to_string(),
            SemanticExpressionKind::Parameter { .. } => "parameter".to_string(),
            SemanticExpressionKind::Local { .. } => "local".to_string(),
            SemanticExpressionKind::Binary { .. } => "binary".to_string(),
            SemanticExpressionKind::Unary { .. } => "unary".to_string(),
            SemanticExpressionKind::Call { .. } => "call".to_string(),
            SemanticExpressionKind::ArrayElement { .. } => "arrayelement".to_string(),
            SemanticExpressionKind::StackAlloc { .. } => "stackalloc".to_string(),
            SemanticExpressionKind::Dereference { .. } => "dereference".to_string(),
            SemanticExpressionKind::AddressOf { .. } => "addressof".to_string(),
            SemanticExpressionKind::NewObject { .. } => "newobject".to_string(),
            SemanticExpressionKind::NewArray { .. } => "newarray".to_string(),
            SemanticExpressionKind::Lambda { .. } => "lambda".to_string(),
            SemanticExpressionKind::Await { .. } => "await".to_string(),
            SemanticExpressionKind::Unknown { .. } => "unknown".to_string(),
        };
        let text = format!("{}:{}", kind, semantic_dump_type_name(&value.ty));
        if let SemanticExpressionKind::Local { id, .. } = &value.kind
            && depth < 3
            && let Some(defined) = all.get(id)
        {
            let eq = if self.definitions.borrow().contains_key(id) {
                "="
            } else {
                "!="
            };
            return format!("{text}{eq}{}", self.describe(defined, all, depth + 1));
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "insert.compound_part" | "load.compound_part")
            && depth < 3
            && !arguments.is_empty()
        {
            let inner = Arc::new(arguments[0].clone());
            return format!("{text}({})", self.describe(&inner, all, depth + 1));
        }
        text
    }

    pub fn explain(&self, lane: &Arc<SemanticExpression>) -> String {
        if self.read(lane, None, false).is_some() {
            "consumer".to_string()
        } else {
            self.why.borrow().clone().unwrap_or_else(|| "?".to_string())
        }
    }

    pub fn read(
        &self,
        lane: &Arc<SemanticExpression>,
        consumer: Option<&TypeConstraint>,
        slot: bool,
    ) -> Option<Arc<SemanticExpression>> {
        *self.why.borrow_mut() = None;
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &lane.kind
        else {
            return self.fail("index");
        };
        if arguments.len() != 2 {
            return self.fail("index");
        }
        let Some(index) = AccessPathFacts::try_integer(&arguments[1]).filter(|i| *i >= 0) else {
            return self.fail("index");
        };
        if name.as_ref() == "load.unknown" {
            if let Some(consumer_ty) = consumer
                && let Some(consumer_bytes) =
                    self.resolver_slot_width(consumer_ty).filter(|w| *w > 0)
            {
                let base = Arc::new(arguments[0].clone());
                return self.bytes(
                    &base,
                    index,
                    consumer_bytes,
                    Some(consumer_ty),
                    &lane.evidence,
                    0,
                    false,
                );
            }
            let own_bytes = if *access_width > 0 {
                *access_width
            } else {
                self.resolver_slot_width(&lane.ty).unwrap_or(0)
            };
            if own_bytes > 0 {
                let base = Arc::new(arguments[0].clone());
                let wanted = if matches!(lane.ty, TypeConstraint::Unknown { .. }) {
                    None
                } else {
                    Some(&lane.ty)
                };
                return self.bytes(&base, index, own_bytes, wanted, &lane.evidence, 0, false);
            }
            return self.fail("width");
        }
        let unit = self.unit(lane);
        if let Some(consumer_ty) = consumer
            && let Some(needed) = self.resolver_slot_width(consumer_ty).filter(|w| *w > 0)
        {
            if needed <= unit || (slot && *access_width == 0) {
                let base = Arc::new(arguments[0].clone());
                return self.bytes(
                    &base,
                    index * unit as i64,
                    needed,
                    Some(consumer_ty),
                    &lane.evidence,
                    0,
                    name.as_ref() == "load.register_lane",
                );
            }
            return self.fail("consumer-wider");
        }
        if matches!(lane.ty, TypeConstraint::Unknown { .. }) {
            let base = Arc::new(arguments[0].clone());
            return self.bytes(
                &base,
                index * unit as i64,
                unit,
                None,
                &lane.evidence,
                0,
                true,
            );
        }
        if let Some(own) = self
            .resolver_slot_width(&lane.ty)
            .filter(|w| *w > 0 && *w <= unit)
        {
            let base = Arc::new(arguments[0].clone());
            return self.bytes(
                &base,
                index * unit as i64,
                own,
                Some(&lane.ty),
                &lane.evidence,
                0,
                true,
            );
        }
        self.fail("width")
    }

    pub fn unit(&self, lane: &Arc<SemanticExpression>) -> i32 {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &lane.kind
        else {
            return 4;
        };
        if name.as_ref() == "load.register_lane" {
            return 8;
        }
        if *access_width > 0 {
            return *access_width;
        }
        if let TypeConstraint::ManagedValue { ty: mv, .. } = &lane.ty
            && let Some(mv_size) = self.resolver.borrow().value_size(mv).filter(|s| *s > 0)
        {
            return mv_size;
        }
        match &lane.ty {
            TypeConstraint::Float { width: 64, .. }
            | TypeConstraint::Integer { width: 64, .. }
            | TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. } => 8,
            _ => 4,
        }
    }

    fn bytes(
        &self,
        value: &Arc<SemanticExpression>,
        start: i64,
        width: i32,
        wanted: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
        depth: i32,
        raw_carrier: bool,
    ) -> Option<Arc<SemanticExpression>> {
        if depth > LANE_MAX_DEPTH {
            return self.fail("depth");
        }
        // insert.compound_part
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
            && name.as_ref() == "insert.compound_part"
            && arguments.len() == 3
            && let Some(at) = AccessPathFacts::try_integer(&arguments[1])
        {
            let unit = if *access_width > 0 {
                *access_width
            } else if matches!(&arguments[2].kind, SemanticExpressionKind::RuntimeIntrinsic { access_width: aw, .. } if *aw > 0)
            {
                match &arguments[2].kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        access_width: aw, ..
                    } => *aw,
                    _ => unreachable!(),
                }
            } else {
                self.resolver_slot_width(&arguments[2].ty).unwrap_or(0)
            };
            if unit <= 0 {
                return self.fail("insert-unit");
            }
            let begin = at * unit as i64;
            if start + width as i64 <= begin || start >= begin + unit as i64 {
                let host = Arc::new(arguments[0].clone());
                return self.bytes(
                    &host,
                    start,
                    width,
                    wanted,
                    evidence,
                    depth + 1,
                    raw_carrier,
                );
            }
            if start >= begin && start + width as i64 <= begin + unit as i64 {
                let inserted = Arc::new(arguments[2].clone());
                return self.bytes(
                    &inserted,
                    start - begin,
                    width,
                    wanted,
                    evidence,
                    depth + 1,
                    raw_carrier,
                );
            }
            return self.fail("insert-straddle");
        }
        // nested lane read
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "load.compound_part" | "load.register_lane")
            && arguments.len() == 2
            && let Some(element) = AccessPathFacts::try_integer(&arguments[1]).filter(|i| *i >= 0)
        {
            let unit = self.unit(value);
            if start + width as i64 <= unit as i64 {
                let inner = Arc::new(arguments[0].clone());
                return self.bytes(
                    &inner,
                    element * unit as i64 + start,
                    width,
                    wanted,
                    evidence,
                    depth + 1,
                    raw_carrier,
                );
            }
            return self.fail("nested-range");
        }
        // select distribution
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
        {
            let true_arm = Arc::new(arguments[1].clone());
            let false_arm = Arc::new(arguments[2].clone());
            let t = self.bytes(
                &true_arm,
                start,
                width,
                wanted,
                evidence,
                depth + 1,
                raw_carrier,
            );
            let f = self.bytes(
                &false_arm,
                start,
                width,
                wanted,
                evidence,
                depth + 1,
                raw_carrier,
            );
            if let (Some(t), Some(f)) = (t, f) {
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind {
                    *a = Arc::from(vec![arguments[0].clone(), (*t).clone(), (*f).clone()]);
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: wanted.cloned().unwrap_or_else(|| t.ty.clone()),
                    evidence: value.evidence.clone(),
                }));
            }
            return self.fail("select");
        }
        // splat
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
            && matches!(name.as_ref(), "arm64.dup" | "arm64.lane_splat")
            && !arguments.is_empty()
        {
            let scalar = Arc::new(arguments[0].clone());
            if !Self::is_pure_splat_element(&scalar) {
                return self.fail("splat-impure");
            }
            if *access_width > 0 {
                let unit = *access_width as i64;
                if start % unit + width as i64 <= unit {
                    return self.bytes(
                        &scalar,
                        start % unit,
                        width,
                        wanted,
                        evidence,
                        depth + 1,
                        false,
                    );
                }
                return self.fail("splat-range");
            }
            return self.bytes(&scalar, 0, width, wanted, evidence, depth + 1, false);
        }
        // memory load
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &value.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && (arguments.len() == 1 || arguments.len() == 2)
        {
            if *access_width > 0 && start >= *access_width as i64 {
                return Some(typed_zero_arc(wanted, width, evidence));
            }
            if *access_width > 0 && start + width as i64 > *access_width as i64 {
                return self.fail("load-straddle");
            }
            if let Some(memory) = &self.memory
                && wanted.is_some()
                && let Some(ro_addr) = AccessPathFolding::try_rodata_address(arguments)
            {
                let wanted_ty = wanted.unwrap();
                if let Some(ro_bytes) = memory.try_read(ro_addr.wrapping_add(start as u64), width)
                    && ro_bytes.len() >= width as usize
                    && let Some(ro_lit) = ValueImageDecoding::literal(
                        wanted_ty,
                        &ro_bytes[..width as usize],
                        &*self.lookup,
                        Some(&self.context),
                        evidence,
                    )
                {
                    return Some(ro_lit);
                }
            }
            if let Some(mem_sliced) =
                self.try_slice_memory_load(value, start, width, wanted, evidence, raw_carrier)
            {
                return Some(mem_sliced);
            }
            return self.fail("load-memory");
        }
        // binary lane homomorphism
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
            && matches!(
                operator.as_ref(),
                "+" | "+f" | "-" | "-f" | "*" | "*f" | "/" | "/f"
            )
            && (!matches!(value.ty, TypeConstraint::ManagedValue { .. })
                || matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f"))
        {
            let mut left_slice = self.bytes(left, start, width, wanted, evidence, depth + 1, false);
            let mut right_slice =
                self.bytes(right, start, width, wanted, evidence, depth + 1, false);
            if left_slice.is_none()
                && right_slice.is_some()
                && self.is_broadcast_scalar_operand(left, width, wanted, operator)
            {
                left_slice = Some(left.clone());
            } else if right_slice.is_none()
                && left_slice.is_some()
                && self.is_broadcast_scalar_operand(right, width, wanted, operator)
            {
                right_slice = Some(right.clone());
            }
            if let (Some(l), Some(r)) = (left_slice, right_slice) {
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::Binary {
                    left: bl,
                    right: br,
                    ..
                } = &mut kind
                {
                    *bl = l.clone();
                    *br = r;
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: wanted.cloned().unwrap_or_else(|| l.ty.clone()),
                    evidence: value.evidence.clone(),
                }));
            }
            return self.fail("binary-lane");
        }
        // convert homomorphism
        if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
            && matches!(
                operator.as_ref(),
                "float_convert" | "int_convert" | "uint_convert"
            )
        {
            let inner_wanted = match operator.as_ref() {
                "float_convert" => int_ty_lane(width * 8, Signedness::Signed, evidence),
                _ => TypeConstraint::Float {
                    width: width * 8,
                    evidence: evidence.clone(),
                },
            };
            if let Some(sliced_op) = self.bytes(
                operand,
                start,
                width,
                Some(&inner_wanted),
                evidence,
                depth + 1,
                false,
            ) {
                let out_type = wanted.cloned().unwrap_or_else(|| {
                    if operator.as_ref() == "float_convert" {
                        TypeConstraint::Float {
                            width: width * 8,
                            evidence: evidence.clone(),
                        }
                    } else {
                        int_ty_lane(
                            width * 8,
                            if operator.as_ref() == "uint_convert" {
                                Signedness::Unsigned
                            } else {
                                Signedness::Signed
                            },
                            evidence,
                        )
                    }
                });
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::Unary { operand: o, .. } = &mut kind {
                    *o = sliced_op;
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: out_type,
                    evidence: value.evidence.clone(),
                }));
            }
            return self.fail("convert-lane");
        }
        if let SemanticExpressionKind::Unary { operand, .. } = &value.kind
            && matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. } if matches!(operator.as_ref(), "fneg" | "neg" | "~"))
        {
            if let Some(sliced) =
                self.bytes(operand, start, width, wanted, evidence, depth + 1, false)
            {
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::Unary { operand: o, .. } = &mut kind {
                    *o = sliced.clone();
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: wanted.cloned().unwrap_or_else(|| sliced.ty.clone()),
                    evidence: value.evidence.clone(),
                }));
            }
            return self.fail("unary-lane");
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(
                name.as_ref(),
                "arm64.fsqrt"
                    | "arm64.fabs"
                    | "arm64.fneg"
                    | "arm64.neg"
                    | "arm64.not"
                    | "arm64.scvtf"
                    | "arm64.ucvtf"
                    | "arm64.fcvtzs"
                    | "arm64.fcvtzu"
            )
            && arguments.len() == 1
        {
            let inner_wanted: Option<TypeConstraint> = match name.as_ref() {
                "arm64.scvtf" => Some(int_ty_lane(width * 8, Signedness::Signed, evidence)),
                "arm64.ucvtf" => Some(int_ty_lane(width * 8, Signedness::Unsigned, evidence)),
                "arm64.fcvtzs" | "arm64.fcvtzu" => Some(TypeConstraint::Float {
                    width: width * 8,
                    evidence: evidence.clone(),
                }),
                _ => wanted.cloned(),
            };
            let intr_op = Arc::new(arguments[0].clone());
            if let Some(sliced) = self.bytes(
                &intr_op,
                start,
                width,
                inner_wanted.as_ref(),
                evidence,
                depth + 1,
                false,
            ) {
                let out_type = wanted.cloned().unwrap_or_else(|| {
                    if matches!(
                        name.as_ref(),
                        "arm64.scvtf" | "arm64.ucvtf" | "arm64.fsqrt" | "arm64.fabs" | "arm64.fneg"
                    ) {
                        TypeConstraint::Float {
                            width: width * 8,
                            evidence: evidence.clone(),
                        }
                    } else {
                        int_ty_lane(
                            width * 8,
                            if name.as_ref() == "arm64.fcvtzu" {
                                Signedness::Unsigned
                            } else {
                                Signedness::Signed
                            },
                            evidence,
                        )
                    }
                });
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind {
                    *a = Arc::from(vec![(*sliced).clone()]);
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: out_type,
                    evidence: value.evidence.clone(),
                }));
            }
            return self.fail("intrinsic-unary-lane");
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "arm64.ushll" | "arm64.sshll")
            && arguments.len() == 2
            && AccessPathFacts::try_integer(&arguments[1]) == Some(0)
            && width >= 2
            && width % 2 == 0
            && start % 2 == 0
        {
            let half_width = width / 2;
            let unsigned = name.as_ref() == "arm64.ushll";
            let narrow_wanted: Option<TypeConstraint> = if half_width == 1 {
                None
            } else {
                Some(int_ty_lane(
                    half_width * 8,
                    if unsigned {
                        Signedness::Unsigned
                    } else {
                        Signedness::Signed
                    },
                    evidence,
                ))
            };
            let narrow_vec = Arc::new(arguments[0].clone());
            if let Some(narrow_slice) = self.bytes(
                &narrow_vec,
                start / 2,
                half_width,
                narrow_wanted.as_ref(),
                evidence,
                depth + 1,
                false,
            ) {
                if matches!(narrow_slice.ty, TypeConstraint::Integer { width: 1, .. }) {
                    return Some(narrow_slice);
                }
                let wide_type = wanted.cloned().unwrap_or_else(|| {
                    int_ty_lane(
                        width * 8,
                        if unsigned {
                            Signedness::Unsigned
                        } else {
                            Signedness::Signed
                        },
                        evidence,
                    )
                });
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: Arc::from(if unsigned {
                            "zero_extend"
                        } else {
                            "sign_extend"
                        }),
                        operand: narrow_slice,
                    },
                    ty: wide_type,
                    evidence: evidence.clone(),
                }));
            }
            return self.fail("widen-lane");
        }
        if let SemanticExpressionKind::Call {
            receiver: None,
            display_name,
            method: Some(method_key),
            arguments,
            ..
        } = &value.kind
            && matches!(display_name.as_ref(), "Sqrt" | "Abs")
            && matches!(
                method_key.declaring_type.name.as_ref(),
                "Math" | "Mathf" | "MathF"
            )
            && arguments.len() == 1
        {
            let arg = Arc::new(arguments[0].clone());
            if let Some(sliced) = self.bytes(&arg, start, width, wanted, evidence, depth + 1, false)
            {
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::Call { arguments: a, .. } = &mut kind {
                    *a = Arc::from(vec![(*sliced).clone()]);
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: wanted.cloned().unwrap_or_else(|| sliced.ty.clone()),
                    evidence: value.evidence.clone(),
                }));
            }
            return self.fail("unary-math-lane");
        }
        if let SemanticExpressionKind::Call {
            receiver: None,
            display_name,
            method: Some(method_key),
            arguments,
            ..
        } = &value.kind
            && matches!(display_name.as_ref(), "Max" | "Min")
            && matches!(
                method_key.declaring_type.name.as_ref(),
                "Math" | "Mathf" | "MathF"
            )
            && arguments.len() == 2
            && matches!(value.ty, TypeConstraint::Float { width, .. } if width >= 64)
        {
            let arg_a = Arc::new(arguments[0].clone());
            let arg_b = Arc::new(arguments[1].clone());
            let mut slice_a = self.bytes(&arg_a, start, width, wanted, evidence, depth + 1, false);
            let mut slice_b = self.bytes(&arg_b, start, width, wanted, evidence, depth + 1, false);
            if slice_a.is_none()
                && slice_b.is_some()
                && self.is_broadcast_scalar_operand(&arg_a, width, wanted, "+")
            {
                slice_a = Some(arg_a.clone());
            } else if slice_b.is_none()
                && slice_a.is_some()
                && self.is_broadcast_scalar_operand(&arg_b, width, wanted, "+")
            {
                slice_b = Some(arg_b.clone());
            }
            if let (Some(a), Some(b)) = (slice_a, slice_b) {
                let mut kind = value.kind.clone();
                if let SemanticExpressionKind::Call {
                    arguments: args, ..
                } = &mut kind
                {
                    *args = Arc::from(vec![(*a).clone(), (*b).clone()]);
                }
                return Some(Arc::new(SemanticExpression {
                    kind,
                    ty: wanted.cloned().unwrap_or_else(|| a.ty.clone()),
                    evidence: value.evidence.clone(),
                }));
            }
            return self.fail("minmax-lane");
        }

        // 标量调用返回：高于返回宽度的字节由 ABI 清零。
        if start > 0
            && matches!(value.kind, SemanticExpressionKind::Call { .. })
            && matches!(
                value.ty,
                TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
            )
            && let Some(call_width) = self.resolver_slot_width(&value.ty).filter(|w| *w > 0)
            && start >= call_width as i64
        {
            return Some(if wanted.is_some() {
                typed_zero_arc(wanted, width, evidence)
            } else {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: khymics_core::ir::ConstValue::F32(0.0),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Float {
                        width: width * 8,
                        evidence: evidence.clone(),
                    },
                    evidence: evidence.clone(),
                })
            });
        }

        // 按位拼装寄存器溯源。
        if let Some((bot_source, bot_within)) = BitPieces::locate(value, start, width)
            && !matches!(&bot_source, Some(s) if Arc::ptr_eq(s, value))
        {
            match bot_source {
                None => {
                    return if wanted.is_none() {
                        self.fail("bits-zero-untyped")
                    } else {
                        Some(typed_zero_arc(wanted, width, evidence))
                    };
                }
                Some(source) => {
                    return self.bytes(
                        &source,
                        bot_within,
                        width,
                        wanted,
                        evidence,
                        depth + 1,
                        raw_carrier,
                    );
                }
            }
        }

        if AccessPathFolding::is_zero_value(value) {
            return if wanted.is_none() {
                self.fail("zero-untyped")
            } else {
                Some(typed_zero_arc(wanted, width, evidence))
            };
        }

        if let SemanticExpressionKind::Constant { .. } = value.kind {
            let resolved = if wanted.is_none() {
                if start == 0 && self.resolver_slot_width(&value.ty) == Some(width) {
                    Some(value.clone())
                } else {
                    None
                }
            } else {
                self.literal(value, start, width, wanted.unwrap(), evidence)
            };
            return resolved.or_else(|| self.fail("constant"));
        }

        let untyped_ref_blocked = matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if matches!(value.ty, TypeConstraint::ManagedReference { ty: None, .. }) && {
            let defs = self.definitions.borrow();
            let def = defs.get(id).cloned().or_else(|| {
                self.all_definitions
                    .as_ref()
                    .and_then(|all| all.get(id).cloned())
            });
            def.is_some_and(|d| matches!(d.ty, TypeConstraint::ManagedValue { .. }))
        });
        if start == 0
            && self.resolver_slot_width(&value.ty) == Some(width)
            && self.fits(&value.ty, wanted)
            && !untyped_ref_blocked
        {
            return Some(value.clone());
        }

        if let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty {
            let owner = owner.clone();
            let size_opt = { self.resolver.borrow().value_size(&owner) };
            if let Some(size) = size_opt.filter(|s| start < *s as i64) {
                let is_narrow_def = matches!(&value.kind, SemanticExpressionKind::Local { .. })
                    && self.is_narrow_lane_definition(value, size);
                if !is_narrow_def {
                    let clamped_tail = start + width as i64 > size as i64
                        && raw_carrier
                        && start == REGISTER_LANE_BYTES as i64;
                    let effective_width = if clamped_tail {
                        (size as i64 - start) as i32
                    } else {
                        width
                    };
                    let effective_wanted_owned;
                    let effective_wanted: Option<&TypeConstraint> = if clamped_tail
                        && matches!(wanted, Some(TypeConstraint::Integer { width: 64, .. }))
                    {
                        effective_wanted_owned = None;
                        effective_wanted_owned.as_ref()
                    } else {
                        wanted
                    };
                    if start + effective_width as i64 <= size as i64 {
                        if let SemanticExpressionKind::NewObject { arguments, .. } = &value.kind
                            && !arguments.is_empty()
                            && let Some(layout) = self
                                .lookup
                                .value_type_instance_fields(&owner, Some(&self.context))
                            && layout.len() == arguments.len()
                        {
                            for (field_idx, field_entry) in layout.iter().enumerate() {
                                if field_entry.offset as i64 == start
                                    && self.resolver_slot_width(&field_entry.ty)
                                        == Some(effective_width)
                                    && self.fits(&field_entry.ty, effective_wanted)
                                {
                                    return Some(Arc::new(arguments[field_idx].clone()));
                                }
                            }
                        }
                        if let Some(path) =
                            self.leaf_at(&owner, start, effective_width, effective_wanted)
                        {
                            return Some(AccessPathFolding::chain(value, &path, evidence));
                        }
                        if let Some(sliced_composite) = self.try_slice_composite_value(
                            value,
                            start,
                            effective_width,
                            effective_wanted,
                            evidence,
                            depth,
                        ) {
                            return Some(sliced_composite);
                        }
                        return self.fail("value-leaf");
                    }
                }
            }
        }

        // 静态宽读字段切片。
        if let SemanticExpressionKind::Field {
            is_static: true,
            key,
            ..
        } = &value.kind
            && let Some((wide_width, wide_offset)) =
                super::wide_access_evidence::WideAccessEvidence::read(&value.evidence)
            && start + width as i64 <= wide_width as i64
            && let Some(static_leaf) = self.try_static_wide_leaf(
                &key.declaring_type,
                wide_offset + start,
                width,
                wanted,
                evidence,
            )
        {
            return Some(static_leaf);
        }

        // 数组宽读。
        if let SemanticExpressionKind::ArrayElement {
            array,
            index,
            second: None,
            ..
        } = &value.kind
            && let Some((elem_wide, _)) =
                super::wide_access_evidence::WideAccessEvidence::read(&value.evidence)
            && start + width as i64 <= elem_wide as i64
            && let Some(elem_bytes) = self.resolver_slot_width(&value.ty).filter(|w| *w > 0)
            && elem_bytes as i64 == width as i64
            && start % elem_bytes as i64 == 0
            && self.fits(&value.ty, wanted)
        {
            let step = start / elem_bytes as i64;
            if step == 0 {
                return Some(value.clone());
            }
            let next_index = match AccessPathFacts::try_integer(index) {
                Some(const_idx) => Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: khymics_core::ir::ConstValue::I64(const_idx + step),
                        written_to_register: false,
                    },
                    ty: index.ty.clone(),
                    evidence: index.evidence.clone(),
                }),
                None => Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: index.clone(),
                        right: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Constant {
                                value: khymics_core::ir::ConstValue::I64(step),
                                written_to_register: false,
                            },
                            ty: index.ty.clone(),
                            evidence: index.evidence.clone(),
                        }),
                    },
                    ty: index.ty.clone(),
                    evidence: index.evidence.clone(),
                }),
            };
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: array.clone(),
                    index: next_index,
                    second: None,
                    extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                },
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            }));
        }

        // 比自己宽的字段读 / 内联 getter。
        let wide_info: Option<(
            Arc<SemanticExpression>,
            khymics_core::model::FieldKey,
            i32,
            i64,
        )> = match &value.kind {
            SemanticExpressionKind::Field {
                receiver: Some(recv),
                key,
                ..
            } => super::wide_access_evidence::WideAccessEvidence::read(&value.evidence)
                .map(|(w, o)| (recv.clone(), key.clone(), w, o)),
            SemanticExpressionKind::Call {
                inlined_accessor,
                inlined_field: Some(gf),
                receiver: Some(recv),
                ..
            } if *inlined_accessor == khymics_core::ir::InlinedAccessorKind::Getter => {
                super::wide_access_evidence::WideAccessEvidence::read(&value.evidence)
                    .map(|(w, o)| (recv.clone(), gf.clone(), w, o))
            }
            _ => None,
        };
        if let Some((receiver, wide_key, wide_width, wide_offset)) = wide_info
            && start + width as i64 <= wide_width as i64
            && let Some(holder) = self.owner_of(&receiver.ty)
        {
            let field_start = self.field_start(&holder, &wide_key).or_else(|| {
                if wide_offset >= 0 {
                    Some(wide_offset)
                } else {
                    None
                }
            });
            if let Some(field_start) = field_start {
                let mut current_receiver = receiver.clone();
                let mut current_owner = holder.clone();
                let mut current_offset = field_start + start;
                for _climb in 0..6 {
                    if let Some(path) = self.leaf_at(&current_owner, current_offset, width, wanted)
                    {
                        return Some(AccessPathFolding::chain(&current_receiver, &path, evidence));
                    }
                    let SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(outer_receiver),
                        key: outer_key,
                        ..
                    } = &current_receiver.kind
                    else {
                        break;
                    };
                    let Some(outer_owner) = self.owner_of(&outer_receiver.ty) else {
                        break;
                    };
                    let Some(outer_start) = self.field_start(&outer_owner, outer_key) else {
                        break;
                    };
                    current_offset += outer_start;
                    current_receiver = outer_receiver.clone();
                    current_owner = outer_owner;
                }
                return self.fail("field-leaf");
            }
        }

        let SemanticExpressionKind::Local { id: local_id, .. } = &value.kind else {
            let reason = match &value.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.to_string(),
                SemanticExpressionKind::Field { .. } => "field-range".to_string(),
                _ => kind_name_lower(&value.kind),
            };
            return self.fail(&reason);
        };
        let local_id = *local_id;

        if let Some(declared) = self.declared_value_type(local_id)
            && let TypeConstraint::ManagedValue { ty: held, .. } = &declared
        {
            let held = held.clone();
            let held_size = { self.resolver.borrow().value_size(&held) };
            if let Some(held_size) = held_size
                && start + width as i64 <= held_size as i64
                && !self.is_narrow_lane_definition(value, held_size)
            {
                return match self.leaf_at(&held, start, width, wanted) {
                    Some(path) => {
                        let mut local_copy = (**value).clone();
                        local_copy.ty = declared.clone();
                        Some(AccessPathFolding::chain(
                            &Arc::new(local_copy),
                            &path,
                            evidence,
                        ))
                    }
                    None => self.fail("local-leaf"),
                };
            }
        }
        if start == 0
            && width == 4
            && let Some(scalar_float) = self.declared_scalar_float(local_id)
            && self.fits(&scalar_float, wanted)
        {
            let mut copy = (**value).clone();
            copy.ty = scalar_float;
            return Some(Arc::new(copy));
        }
        {
            let defs = self.definitions.borrow();
            if let Some(defined) = defs.get(&local_id).cloned() {
                drop(defs);
                return self.bytes(
                    &defined,
                    start,
                    width,
                    wanted,
                    evidence,
                    depth + 1,
                    raw_carrier,
                );
            }
        }
        self.taken(value, start, width, wanted, evidence, depth, raw_carrier)
    }

    fn is_narrow_lane_definition(&self, local: &SemanticExpression, owner_size: i32) -> bool {
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return false;
        };
        let def = {
            let defs = self.definitions.borrow();
            defs.get(id).cloned()
        }
        .or_else(|| {
            self.definition_site(*id)
                .and_then(|(_, _, site_defs)| site_defs.get(id).cloned())
        });
        let Some(def) = def else {
            return false;
        };
        AccessPathFolding::is_lane_read(&def) && self.unit(&def) < owner_size
    }

    fn taken(
        &self,
        local: &Arc<SemanticExpression>,
        start: i64,
        width: i32,
        wanted: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
        depth: i32,
        raw_carrier: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Local { id: local_id, .. } = &local.kind else {
            return self.fail("local-multi");
        };
        let local_id = *local_id;
        let Some(site) = self.definition_site(local_id) else {
            return self.fail("local-multi");
        };
        let key = (
            local_id,
            start,
            width,
            wanted.map(semantic_dump_type_name).unwrap_or_default(),
        );
        if let Some(known) = self.taken.borrow().get(&key).cloned() {
            return Some(known);
        }
        let (_sb, _si, site_defs) = site;
        let outer_defs = self.definitions.borrow().clone();
        *self.definitions.borrow_mut() = site_defs.clone();
        let read = match site_defs.get(&local_id) {
            Some(defined) => {
                let defined = defined.clone();
                self.bytes(
                    &defined,
                    start,
                    width,
                    wanted,
                    evidence,
                    depth + 1,
                    raw_carrier,
                )
            }
            None => self.fail("local-effects"),
        };
        *self.definitions.borrow_mut() = outer_defs;
        let mut read = read?;
        let lasting = matches!(read.kind, SemanticExpressionKind::Constant { .. })
            || matches!(&read.kind, SemanticExpressionKind::Local { id: settled, .. } if self.slots.borrow().contains(settled) || self.definition_site(*settled).is_some());
        if !lasting {
            let slot = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: self.next_local.get(),
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: read.ty.clone(),
                evidence: evidence.clone(),
            });
            self.next_local.set(self.next_local.get() + 1);
            self.slots.borrow_mut().insert(match &slot.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => unreachable!(),
            });
            self.snapshots
                .borrow_mut()
                .entry(local_id)
                .or_default()
                .push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: slot.clone(),
                        value: read.clone(),
                    },
                    evidence: evidence.clone(),
                });
            read = slot;
        }
        self.taken.borrow_mut().insert(key, read.clone());
        Some(read)
    }

    pub(crate) fn is_pure_splat_element(scalar: &Arc<SemanticExpression>) -> bool {
        !SemanticExpressionWalk::all(Some(scalar)).iter().any(|node| {
            matches!(
                node.kind,
                SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. }
            ) || matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.starts_with("call.") || name.starts_with("store.") || matches!(name.as_ref(), "load.unknown" | "load.compound"))
        })
    }

    fn try_slice_composite_value(
        &self,
        value: &Arc<SemanticExpression>,
        start: i64,
        width: i32,
        wanted: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        let Some(wanted_ty) = wanted else {
            return None;
        };
        let TypeConstraint::ManagedValue {
            ty: target_type, ..
        } = wanted_ty
        else {
            return None;
        };
        if self.enum_of(wanted_ty).is_some()
            || self.resolver.borrow().value_size(target_type) != Some(width)
        {
            return None;
        }
        let layout = self
            .lookup
            .value_type_instance_fields(target_type, Some(&self.context))?;
        if layout.is_empty() {
            return None;
        }
        if layout.len() > 1 && !Self::is_pure_splat_element(value) {
            return None;
        }
        if layout.len() == 1 && self.fits(&layout[0].ty, wanted) {
            return None;
        }
        let mut args: Vec<SemanticExpression> = Vec::with_capacity(layout.len());
        let mut member_types: Vec<TypeConstraint> = Vec::with_capacity(layout.len());
        let mut members: Vec<khymics_core::model::FieldKey> = Vec::with_capacity(layout.len());
        for field in layout.iter() {
            if field.offset < 0 {
                return None;
            }
            let Some(field_width) = self.resolver_slot_width(&field.ty).filter(|w| *w > 0) else {
                return None;
            };
            if field.offset as i64 + field_width as i64 > width as i64 {
                return None;
            }
            let field_value = self.bytes(
                value,
                start + field.offset as i64,
                field_width,
                Some(&field.ty),
                evidence,
                depth + 1,
                false,
            )?;
            args.push((*field_value).clone());
            member_types.push(field.ty.clone());
            members.push(field.key.clone());
        }
        let constructors = self.resolver.borrow().constructor_signatures.clone();
        if let Some(ctors) = &constructors
            && let Some(ctor_params) =
                ctors.constructor_parameter_types(target_type, args.len() as i32)
            && ctor_params.len() == args.len()
            && (0..args.len()).all(|i| self.fits(&args[i].ty, Some(&ctor_params[i])))
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: target_type.clone(),
                    arguments: Arc::from(args),
                    parameter_types: ctor_params,
                    members: Arc::from(Vec::new()),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: wanted_ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        if constructors.as_ref().is_some_and(|c| {
            c.has_instance_constructor(target_type, args.len() as i32) == Some(false)
        }) {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::NewObject {
                    object_type: target_type.clone(),
                    arguments: Arc::from(args),
                    parameter_types: Arc::from(member_types),
                    members: Arc::from(members),
                    collection_items: Arc::from(Vec::new()),
                },
                ty: wanted_ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        None
    }

    fn is_broadcast_scalar_operand(
        &self,
        operand: &Arc<SemanticExpression>,
        width: i32,
        wanted: Option<&TypeConstraint>,
        op: &str,
    ) -> bool {
        if matches!(&operand.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound" | "insert.compound_part"))
        {
            return false;
        }
        if matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            && matches!(
                wanted,
                Some(TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. })
            )
            && AccessPathFacts::try_integer(operand).is_some()
        {
            return true;
        }
        if matches!(
            operand.ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
        ) && self.resolver_slot_width(&operand.ty) == Some(width)
            && self.fits(&operand.ty, wanted)
        {
            return true;
        }
        matches!(op, "*f" | "/f")
            && matches!(wanted, Some(TypeConstraint::Float { width: 32, .. }))
            && matches!(
                operand.kind,
                SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Constant { .. }
                    | SemanticExpressionKind::Local { .. }
            )
            && matches!(
                operand.ty,
                TypeConstraint::Integer { width: 32, .. }
                    | TypeConstraint::Float { width: 32 | 64, .. }
            )
    }

    fn try_slice_memory_load(
        &self,
        load: &Arc<SemanticExpression>,
        start: i64,
        width: i32,
        wanted: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
        raw_carrier: bool,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        if arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let base_offset = if arguments.len() == 2 {
            AccessPathFacts::try_integer(&arguments[1])?
        } else {
            0
        };
        let target_offset = base_offset.wrapping_add(start);
        let access = wanted
            .cloned()
            .unwrap_or_else(|| TypeConstraint::unknown(evidence.clone()));
        fn resolve_base(
            this: &LaneReader,
            address_base: &Arc<SemanticExpression>,
            target_offset: i64,
            width: i32,
            wanted: Option<&TypeConstraint>,
            access: &TypeConstraint,
            evidence: &EvidenceSet,
            start: i64,
            raw_carrier: bool,
        ) -> Option<Arc<SemanticExpression>> {
            let linear = {
                let mut ev = this.evaluator.borrow_mut();
                ev.evaluate_with_displacement(address_base, target_offset).0
            };
            let Some(linear) = linear else {
                return this.resolve_cursor_slot(
                    address_base,
                    target_offset,
                    width,
                    wanted,
                    evidence,
                    raw_carrier,
                );
            };
            let saved = {
                let r = this.resolver.borrow();
                (r.access_bytes, r.exact_width, r.aggregate)
            };
            {
                let mut r = this.resolver.borrow_mut();
                r.access_bytes = width;
                r.exact_width = true;
                r.aggregate = false;
            }
            let result = (|| {
                let direct = this
                    .resolver
                    .borrow_mut()
                    .resolve(&linear, access, evidence);
                if let Some(direct) = direct {
                    if this.resolver_slot_width(&direct.ty) == Some(width)
                        && this.fits(&direct.ty, wanted)
                    {
                        return Some(direct);
                    }
                    if let TypeConstraint::ManagedValue { ty: val_owner, .. } = &direct.ty
                        && let Some(nested_path) = this.leaf_at(val_owner, 0, width, wanted)
                    {
                        return Some(AccessPathFolding::chain(&direct, &nested_path, evidence));
                    }
                }
                let wants_exact_value = matches!(wanted, Some(TypeConstraint::ManagedValue { ty: wv, .. }) if this.resolver.borrow().value_size(wv) == Some(width));
                let raw_register_carrier = raw_carrier
                    && (wanted.is_none()
                        || matches!(wanted, Some(TypeConstraint::Unknown { .. }))
                        || wanted.is_some_and(|w| match w {
                            TypeConstraint::Float { width, .. } => *width >= 64,
                            _ => false,
                        }));
                if wants_exact_value || raw_register_carrier {
                    {
                        let mut r = this.resolver.borrow_mut();
                        r.aggregate = true;
                        r.exact_width = false;
                    }
                    let agg_access = wanted
                        .cloned()
                        .unwrap_or_else(|| TypeConstraint::unknown(evidence.clone()));
                    let agg = this
                        .resolver
                        .borrow_mut()
                        .resolve(&linear, &agg_access, evidence);
                    if let Some(agg) = agg
                        && let TypeConstraint::ManagedValue { ty: agg_owner, .. } = &agg.ty
                    {
                        let agg_owner = agg_owner.clone();
                        let agg_size = { this.resolver.borrow().value_size(&agg_owner) };
                        if agg_size == Some(width)
                            && (raw_register_carrier || this.fits(&agg.ty, wanted))
                        {
                            return Some(agg);
                        }
                        if raw_register_carrier
                            && agg_size.is_some_and(|s| s > width)
                            && wanted.is_some_and(|w| match w {
                                TypeConstraint::Float { width, .. } => *width >= 64,
                                _ => false,
                            })
                        {
                            let float32 = TypeConstraint::Float {
                                width: 32,
                                evidence: evidence.clone(),
                            };
                            if let Some(first_float) =
                                this.leaf_at(&agg_owner, 0, 4, Some(&float32))
                            {
                                let tagged_evidence =
                                    super::wide_access_evidence::WideAccessEvidence::tag(
                                        evidence,
                                        width,
                                        target_offset,
                                    );
                                let mut chained =
                                    AccessPathFolding::chain(&agg, &first_float, &tagged_evidence);
                                let mut expr = (*chained).clone();
                                expr.evidence = tagged_evidence;
                                chained = Arc::new(expr);
                                return Some(chained);
                            }
                        }
                        if raw_carrier
                            && wanted.is_none()
                            && start == 0
                            && this
                                .lookup
                                .value_type_instance_fields(&agg_owner, Some(&this.context))
                                .is_none()
                            && this
                                .resolver
                                .borrow()
                                .value_type_parts
                                .as_ref()
                                .and_then(|parts| {
                                    parts.find_instance_field_by_layout_index(
                                        &agg_owner,
                                        0,
                                        Some(&this.context),
                                    )
                                })
                                .is_none()
                        {
                            return Some(agg);
                        }
                    }
                    if raw_carrier && wanted.is_none() {
                        {
                            let mut r = this.resolver.borrow_mut();
                            r.aggregate = false;
                            r.exact_width = false;
                            r.access_bytes = 0;
                        }
                        let untyped_access = TypeConstraint::unknown(evidence.clone());
                        if let Some(untyped_direct) =
                            this.resolver
                                .borrow_mut()
                                .resolve(&linear, &untyped_access, evidence)
                        {
                            if let TypeConstraint::ManagedValue {
                                ty: inner_owner, ..
                            } = &untyped_direct.ty
                            {
                                let inner_owner = inner_owner.clone();
                                if let Some(inner_leaf) = this.leaf_at(&inner_owner, 0, width, None)
                                {
                                    return Some(AccessPathFolding::chain(
                                        &untyped_direct,
                                        &inner_leaf,
                                        evidence,
                                    ));
                                }
                                if start == 0
                                    && this
                                        .lookup
                                        .value_type_instance_fields(
                                            &inner_owner,
                                            Some(&this.context),
                                        )
                                        .is_none()
                                    && this
                                        .resolver
                                        .borrow()
                                        .value_type_parts
                                        .as_ref()
                                        .and_then(|parts| {
                                            parts.find_instance_field_by_layout_index(
                                                &inner_owner,
                                                0,
                                                Some(&this.context),
                                            )
                                        })
                                        .is_none()
                                {
                                    return Some(untyped_direct);
                                }
                            }
                            if this.resolver_slot_width(&untyped_direct.ty) == Some(width) {
                                return Some(untyped_direct);
                            }
                        }
                    }
                }
                None
            })();
            {
                let mut r = this.resolver.borrow_mut();
                r.access_bytes = saved.0;
                r.exact_width = saved.1;
                r.aggregate = saved.2;
            }
            result.or_else(|| {
                this.resolve_cursor_slot(
                    address_base,
                    target_offset,
                    width,
                    wanted,
                    evidence,
                    raw_carrier,
                )
            })
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments: sel_args,
            ..
        } = &arguments[0].kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && sel_args.len() == 3
        {
            let cond = Arc::new(sel_args[0].clone());
            let t = Arc::new(sel_args[1].clone());
            let f = Arc::new(sel_args[2].clone());
            let rt = resolve_base(
                self,
                &t,
                target_offset,
                width,
                wanted,
                &access,
                evidence,
                start,
                raw_carrier,
            );
            let rf = resolve_base(
                self,
                &f,
                target_offset,
                width,
                wanted,
                &access,
                evidence,
                start,
                raw_carrier,
            );
            if let (Some(rt), Some(rf)) = (rt, rf) {
                let mut kind = load.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { .. } = &mut kind {}
                // select 结点本身在 load 的首实参位置：重建为 select 表达式（C# `sel with`）。
                let sel_kind = SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(vec![(*cond).clone(), (*rt).clone(), (*rf).clone()]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                    argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                    usage_method: None,
                    usage_field: None,
                };
                let _ = kind;
                return Some(Arc::new(SemanticExpression {
                    kind: sel_kind,
                    ty: wanted.cloned().unwrap_or_else(|| rt.ty.clone()),
                    evidence: load.evidence.clone(),
                }));
            }
            return None;
        }
        let first = Arc::new(arguments[0].clone());
        resolve_base(
            self,
            &first,
            target_offset,
            width,
            wanted,
            &access,
            evidence,
            start,
            raw_carrier,
        )
    }

    fn resolve_cursor_slot(
        &self,
        address_base: &Arc<SemanticExpression>,
        target_offset: i64,
        width: i32,
        wanted: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
        raw_carrier: bool,
    ) -> Option<Arc<SemanticExpression>> {
        // C# ResolveCursorSlot (AccessPathFolding.LaneReads.cs:3323)。
        let method = self.method.as_ref()?;
        let all_definitions = self.all_definitions.as_ref()?;
        {
            let mut slot = self.cursors.borrow_mut();
            if slot.is_none() {
                *slot = Some(ArrayAddressing::collect_byte_cursors(method));
            }
        }
        let cursors = self.cursors.borrow();
        let cursors = cursors.as_ref()?;
        if cursors.is_empty() {
            return None;
        }
        let (array, index, field_offset, element_type) = ArrayAddressing::try_slot(
            address_base,
            target_offset,
            all_definitions,
            Some(&*self.lookup),
            Some(&self.context),
            Some(cursors),
        )?;
        let element = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: Arc::new(array),
                index: Arc::new(index),
                second: None,
                extra_indices: Arc::from(Vec::new()),
            },
            ty: element_type.clone(),
            evidence: evidence.clone(),
        });
        if field_offset == 0
            && self.resolver_slot_width(&element_type) == Some(width)
            && self.fits(&element_type, wanted)
        {
            return Some(element);
        }
        let elem_key = ArrayAddressing::element_key(&element_type)?;
        if let Some(leaf_path) = self.leaf_at(&elem_key, field_offset, width, wanted) {
            return Some(AccessPathFolding::chain(&element, &leaf_path, evidence));
        }
        if let Some(whole_field) =
            self.lookup
                .find_instance_field(&elem_key, field_offset, Some(&self.context))
            && let TypeConstraint::ManagedValue { ty: val_type, .. } = &whole_field.ty
            && self.resolver.borrow().value_size(val_type) == Some(width)
            && (self.fits(&whole_field.ty, wanted)
                || (raw_carrier
                    && (wanted.is_none()
                        || matches!(wanted, Some(TypeConstraint::Unknown { .. }))
                        || wanted.is_some_and(
                            |w| matches!(w, TypeConstraint::Float { width, .. } if *width >= 64),
                        ))))
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: whole_field.key.clone(),
                    receiver: Some(element),
                    is_static: false,
                },
                ty: whole_field.ty.clone(),
                evidence: evidence.clone(),
            }));
        }
        None
    }

    fn try_static_wide_leaf(
        &self,
        declaring_type: &TypeKey,
        offset: i64,
        width: i32,
        wanted: Option<&TypeConstraint>,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let (runtime_present, statics_present) = {
            let r = self.resolver.borrow();
            (r.runtime_facts.is_some(), r.static_lookup.is_some())
        };
        if !runtime_present && !statics_present {
            return None;
        }
        let context_holder = self.context.clone();
        for cursor in (0..=offset).rev() {
            if offset - cursor >= 4096 {
                break;
            }
            let binding = {
                let r = self.resolver.borrow();
                r.runtime_facts
                    .as_ref()
                    .and_then(|rt| rt.static_field_at(declaring_type, cursor, &context_holder))
                    .or_else(|| {
                        r.static_lookup
                            .as_ref()
                            .and_then(|s| s.find_static_field(declaring_type, cursor))
                    })
            };
            let Some(binding) = binding else {
                continue;
            };
            let field_expr = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: binding.key.clone(),
                    receiver: None,
                    is_static: true,
                },
                ty: binding.ty.clone(),
                evidence: evidence.clone(),
            });
            if cursor == offset
                && self.resolver_slot_width(&binding.ty) == Some(width)
                && (self.fits(&binding.ty, wanted)
                    || (width == 8
                        && matches!(binding.ty, TypeConstraint::ManagedReference { .. })
                        && matches!(wanted, Some(TypeConstraint::Integer { width: 64, .. }))))
            {
                return Some(field_expr);
            }
            if let TypeConstraint::ManagedValue { ty: inner, .. } = &binding.ty {
                let inner = inner.clone();
                let inner_size = { self.resolver.borrow().value_size(&inner) };
                if let Some(inner_size) = inner_size
                    && offset - cursor + width as i64 <= inner_size as i64
                    && let Some(path) = self.leaf_at(&inner, offset - cursor, width, wanted)
                {
                    return Some(AccessPathFolding::chain(&field_expr, &path, evidence));
                }
            }
            return None;
        }
        None
    }

    fn literal(
        &self,
        constant: &Arc<SemanticExpression>,
        start: i64,
        width: i32,
        wanted: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let (image, defined) = ValueImageDecoding::try_image(constant)?;
        if start + width as i64 > defined as i64 {
            return None;
        }
        ValueImageDecoding::literal(
            wanted,
            &image[start as usize..(start + width as i64) as usize],
            &*self.lookup,
            Some(&self.context),
            evidence,
        )
    }

    fn leaf_at(
        &self,
        owner: &TypeKey,
        offset: i64,
        width: i32,
        wanted: Option<&TypeConstraint>,
    ) -> Option<Vec<InstanceFieldBinding>> {
        let mut path: Vec<InstanceFieldBinding> = Vec::new();
        let mut owner = owner.clone();
        let mut offset = offset;
        for _depth in 0..6 {
            if let Some(binding) = self.find_field_or_value_part(&owner, offset) {
                path.push(binding.clone());
                let slot_bytes = self.resolver_slot_width(&binding.ty);
                if slot_bytes == Some(width) && self.fits(&binding.ty, wanted) {
                    return Some(path);
                }
                if wanted.is_none()
                    && width == 8
                    && let Some(narrow) = slot_bytes.filter(|w| *w > 0 && *w < width)
                    && !matches!(binding.ty, TypeConstraint::ManagedValue { .. })
                    && self.has_no_field_in_range(
                        &owner,
                        offset + narrow as i64,
                        offset + width as i64,
                    )
                {
                    return Some(path);
                }
                let TypeConstraint::ManagedValue { ty: inner, .. } = &binding.ty else {
                    return None;
                };
                if Self::kind_of(&binding.ty) != 'v' {
                    return None;
                }
                owner = inner.clone();
                offset = 0;
                continue;
            }
            let (outer, field_start) =
                self.lookup
                    .find_enclosing_value_field(&owner, offset, Some(&self.context))?;
            let TypeConstraint::ManagedValue { ty: enclosing, .. } = &outer.ty else {
                return None;
            };
            let enclosing = enclosing.clone();
            path.push(outer);
            owner = enclosing;
            offset -= field_start;
        }
        None
    }

    fn find_field_or_value_part(
        &self,
        owner: &TypeKey,
        offset: i64,
    ) -> Option<InstanceFieldBinding> {
        if let Some(direct) = self
            .lookup
            .find_instance_field(owner, offset, Some(&self.context))
        {
            return Some(direct);
        }
        // `lookup is IValueTypePartLookup` 经 `resolver.value_type_parts` 槽
        // （`AccessPathResolver::new` 从同一适配器自动填充）取同一面。
        let parts = self.resolver.borrow().value_type_parts.clone()?;
        if offset < 0 {
            return None;
        }
        let mut cursor: i64 = 0;
        for index in 0..16 {
            let Some(part) =
                parts.find_instance_field_by_layout_index(owner, index, Some(&self.context))
            else {
                break;
            };
            if cursor == offset {
                return Some(part);
            }
            let Some(step) = self.resolver_slot_width(&part.ty).filter(|w| *w > 0) else {
                break;
            };
            cursor += step as i64;
            if cursor > offset {
                break;
            }
        }
        None
    }

    fn has_no_field_in_range(&self, owner: &TypeKey, start: i64, end: i64) -> bool {
        for at in start..end {
            if self
                .lookup
                .find_instance_field(owner, at, Some(&self.context))
                .is_some()
            {
                return false;
            }
        }
        true
    }

    fn field_start(&self, holder: &TypeKey, key: &khymics_core::model::FieldKey) -> Option<i64> {
        if self.resolver.borrow().is_value_owner(holder) {
            self.resolver.borrow().offset_of_name(holder, &key.name)
        } else {
            self.lookup
                .instance_field_offset(key)
                .or_else(|| self.resolver.borrow().offset_of_name(holder, &key.name))
        }
    }

    fn field_type(&self, key: &khymics_core::model::FieldKey) -> Option<TypeConstraint> {
        self.lookup
            .value_type_instance_fields(&key.declaring_type, Some(&self.context))
            .and_then(|fields| {
                fields
                    .iter()
                    .find(|item| item.key.name == key.name)
                    .map(|item| item.ty.clone())
            })
            .or_else(|| {
                self.lookup.instance_field_offset(key).and_then(|at| {
                    self.lookup
                        .find_instance_field(&key.declaring_type, at, Some(&self.context))
                        .map(|b| b.ty)
                })
            })
    }

    fn owner_of(&self, ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedByRef { ty: Some(key), .. }
                if self.resolver.borrow().is_value_owner(key) =>
            {
                Some(key.clone())
            }
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }

    fn fits(&self, slot: &TypeConstraint, wanted: Option<&TypeConstraint>) -> bool {
        let Some(wanted) = wanted else {
            return true;
        };
        match (Self::kind_of(slot), Self::kind_of(wanted)) {
            ('f', 'f') | ('r', 'r') | ('b', 'b') => true,
            ('i', 'i') => match (self.enum_of(slot), self.enum_of(wanted)) {
                (Some(held), Some(asked)) => {
                    super::access_path_facts::same_type(Some(&held), Some(&asked))
                }
                _ => true,
            },
            ('v', 'v') => match (slot, wanted) {
                (
                    TypeConstraint::ManagedValue { ty: a, .. },
                    TypeConstraint::ManagedValue { ty: b, .. },
                ) => super::access_path_facts::same_type(Some(a), Some(b)),
                _ => false,
            },
            _ => false,
        }
    }

    fn kind_of(ty: &TypeConstraint) -> char {
        match ty {
            TypeConstraint::Float { .. } => 'f',
            TypeConstraint::Integer { width: 1, .. } => 'b',
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => 'i',
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 'r',
            TypeConstraint::ManagedValue { .. } => 'v',
            _ => '?',
        }
    }

    fn enum_of(&self, ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Enum { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => {
                let layout = self
                    .lookup
                    .value_type_instance_fields(key, Some(&self.context))?;
                if ValueImageDecoding::is_enum_layout(&layout) {
                    Some(key.clone())
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

fn held_rename(lane: &Arc<SemanticExpression>, _count: &Cell<i32>) -> Arc<SemanticExpression> {
    let mut kind = lane.kind.clone();
    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &mut kind {
        *name = Arc::from(match name.as_ref() {
            "load.register_lane" => LANE_HELD_REGISTER,
            "load.unknown" => LANE_HELD_UNKNOWN,
            _ => LANE_HELD,
        });
    }
    Arc::new(SemanticExpression {
        kind,
        ty: lane.ty.clone(),
        evidence: lane.evidence.clone(),
    })
}

fn unwrap_convert(expr: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut current = expr.clone();
    loop {
        let SemanticExpressionKind::Unary { operator, operand } = &current.kind else {
            break;
        };
        if !matches!(
            operator.as_ref(),
            "truncate" | "cast" | "zero_extend" | "sign_extend"
        ) {
            break;
        }
        current = operand.clone();
    }
    current
}

fn widened_of(value: &Arc<SemanticExpression>, reader: &LaneReader) -> Arc<SemanticExpression> {
    let mut current = value.clone();
    loop {
        let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &current.kind
        else {
            break;
        };
        if !matches!(operator.as_ref(), "cast" | "zero_extend" | "sign_extend") {
            break;
        }
        let narrows = matches!(
            (
                reader.resolver_slot_width(&current.ty),
                reader.resolver_slot_width(&operand.ty),
            ),
            (Some(after), Some(before)) if after < before
        );
        if narrows {
            break;
        }
        current = operand.clone();
    }
    current
}

fn int_ty_lane(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn typed_zero_arc(
    wanted: Option<&TypeConstraint>,
    width: i32,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    match wanted {
        Some(ty) => AccessPathFolding::typed_zero(ty, evidence.clone(), None),
        None => Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: khymics_core::ir::ConstValue::I64(0),
                written_to_register: false,
            },
            ty: int_ty_lane(width * 8, Signedness::Signed, evidence),
            evidence: evidence.clone(),
        }),
    }
}

fn semantic_dump_type_name(ty: &TypeConstraint) -> String {
    super::semantic_dump::type_name(ty)
}

fn kind_name_lower(kind: &SemanticExpressionKind) -> String {
    match kind {
        SemanticExpressionKind::Constant { .. } => "constant".to_string(),
        SemanticExpressionKind::Parameter { .. } => "parameter".to_string(),
        SemanticExpressionKind::Local { .. } => "local".to_string(),
        SemanticExpressionKind::Binary { .. } => "binary".to_string(),
        SemanticExpressionKind::Unary { .. } => "unary".to_string(),
        SemanticExpressionKind::Call { .. } => "call".to_string(),
        SemanticExpressionKind::Field { .. } => "field".to_string(),
        SemanticExpressionKind::ArrayElement { .. } => "arrayelement".to_string(),
        SemanticExpressionKind::StackAlloc { .. } => "stackalloc".to_string(),
        SemanticExpressionKind::Dereference { .. } => "dereference".to_string(),
        SemanticExpressionKind::AddressOf { .. } => "addressof".to_string(),
        SemanticExpressionKind::NewObject { .. } => "newobject".to_string(),
        SemanticExpressionKind::NewArray { .. } => "newarray".to_string(),
        SemanticExpressionKind::Lambda { .. } => "lambda".to_string(),
        SemanticExpressionKind::Await { .. } => "await".to_string(),
        SemanticExpressionKind::RuntimeIntrinsic { .. } => "runtimeintrinsic".to_string(),
        SemanticExpressionKind::Unknown { .. } => "unknown".to_string(),
    }
}
