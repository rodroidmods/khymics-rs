//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.cs`.
//!
//! 引擎一：按访问路径收 `load.unknown` / `store.unknown`。
//!
//! `FoldInPlace` 主循环与 `InferFloatGprLoadWidths` /
//! `InferCompoundLoadValueTypes` / `RewriteLoadTree` / `RewriteAssignValue` /
//! `RewriteLoad` / `RewriteStore` / `ResolveByteArrayElement` /
//! `TryByteArrayUnalignedLoad` / `SinkPreIncrementUpdates` / `WideFieldOffset`
//! 均已 port。兄弟趟（`ForwardFrameBlockCopies` 等）在各自 partial 文件中。
//! `InferFloatGprLoadWidths` 的 `(lookup as IConstructorSignatureLookup)` 经
//! `AccessPathResolver::constructor_signatures` 注入字段承担（未注入时按空表）。

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{MethodKey, TypeKey};

use super::access_path_facts::AccessPathFacts;
use super::access_path_resolver::AccessPathResolver;
use super::frame_slot_promotion::FrameSlotPromotion;
use super::linear_address::{AddressEvaluator, LinearAddress};
use super::semantic_resolvers::{IConstructorSignatureLookup, IInstanceFieldLookup};

/// C# `record AccessPathFoldingResult(SemanticMethod Method, int Folded)`。
#[derive(Debug)]
pub struct AccessPathFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct AccessPathFolding;

impl AccessPathFolding {
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
        exact_loads: bool,
        outer_definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        include_stores: bool,
        include_loads: bool,
    ) -> AccessPathFoldingResult {
        let Some(lookup) = lookup else {
            return AccessPathFoldingResult { method, folded: 0 };
        };
        if !include_stores && !include_loads {
            return AccessPathFoldingResult { method, folded: 0 };
        }
        let lookup_arc: Arc<dyn IInstanceFieldLookup> = lookup;
        let trace = crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1");
        let mut last = std::time::Instant::now();
        let mut mark = |name: &str| {
            if trace {
                let now = std::time::Instant::now();
                eprintln!(
                    "[access {name}] {}ms",
                    now.duration_since(last).as_millis()
                );
                last = now;
            }
        };
        let mut folded = 0i32;
        let mut method = Self::name_array_bases(method);
        mark("nameArrays");
        if include_stores {
            let copied = Self::forward_frame_block_copies(method);
            method = Self::sink_pre_increment_updates(copied);
            mark("frameCopies+preInc");
        }
        let mut resolver = AccessPathResolver::new(
            Arc::clone(&lookup_arc),
            Some(method.method.declaring_type.clone()),
        );
        let definitions = Arc::new(AccessPathFacts::with_outer_definitions(
            &method,
            Some(Arc::clone(&lookup_arc)),
            outer_definitions.cloned(),
        ));
        resolver.definition = Some(Arc::new({
            let defs = definitions.clone();
            move |id| defs.single_definition(id)
        }));
        resolver.array_rank_witnesses = Some(Arc::new({
            let defs = definitions.clone();
            move || defs.array_rank_witnesses()
        }));
        mark("facts");
        method = Self::fold_in_place(
            method,
            &mut resolver,
            &mut folded,
            exact_loads,
            outer_definitions,
            include_stores,
            include_loads,
            Some(definitions),
        );
        mark("foldInPlace");
        if include_loads && !exact_loads {
            let split = Self::split_lane_reads(&method, &mut resolver);
            // C# 以引用相等判断是否变化；Rust 以 folded 增量近似（split_lane_reads 返回新方法时 folded 由其内部计）。
            let _ = &split;
            if !created_new_method(&method, &split) {
                method = Self::fold_in_place(
                    split,
                    &mut resolver,
                    &mut folded,
                    false,
                    outer_definitions,
                    include_stores,
                    include_loads,
                    None,
                );
            }
            mark("splitLaneReads+fold");
        }
        if include_stores {
            method = Self::coalesce_split_copies(method, &mut resolver, &mut folded);
            mark("coalesceSplitCopies");
            method = Self::split_chunk_copies(method, &mut resolver, &mut folded);
            mark("splitChunkCopies");
        }
        if include_loads {
            method = Self::sink_merged_loads(method, &mut resolver, &mut folded);
            mark("sinkMergedLoads");
        }
        if include_stores {
            method = Self::sink_merged_stores(method, &mut resolver, &mut folded);
            mark("sinkMergedStores");
        }
        AccessPathFoldingResult { method, folded }
    }

    /// 残留普查（`IL2CPP_TRACE_ACCESS=1`）：在语义阶段最后跑一次，每处残留只记一遍。
    pub fn report_residue(method: &SemanticMethod, lookup: Option<Arc<dyn IInstanceFieldLookup>>) {
        if lookup.is_some() && crate::cached_env!("IL2CPP_TRACE_ACCESS") == Some("1") {
            let mut resolver = AccessPathResolver::new(
                lookup.unwrap(),
                Some(method.method.declaring_type.clone()),
            );
            Self::census(method, &mut resolver);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fold_in_place(
        method: SemanticMethod,
        resolver: &mut AccessPathResolver,
        folded: &mut i32,
        exact_loads: bool,
        outer_definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        include_stores: bool,
        include_loads: bool,
        precomputed_facts: Option<Arc<AccessPathFacts>>,
    ) -> SemanticMethod {
        let trace = crate::cached_env!("IL2CPP_TRACE_PASSES") == Some("1");
        let mut last = std::time::Instant::now();
        let mut mark = |name: &str| {
            if trace {
                let now = std::time::Instant::now();
                eprintln!("[fold {name}] {}ms", now.duration_since(last).as_millis());
                last = now;
            }
        };
        let facts = precomputed_facts.unwrap_or_else(|| {
            Arc::new(AccessPathFacts::with_outer_definitions(
                &method,
                Some(resolver.lookup.clone()),
                outer_definitions.cloned(),
            ))
        });
        mark("facts");
        let mut evaluator = AddressEvaluator::new(facts.clone());
        evaluator.chunk_copied = Self::chunk_copied_locals(&method, &facts);
        mark("chunkCopied");
        let expected_values = Self::infer_compound_load_value_types(&method);
        mark("expectedValues");
        let float_gpr_loads = Self::infer_float_gpr_load_widths(
            &method,
            &*resolver.lookup,
            resolver.constructor_signatures.clone(),
        );
        mark("floatGpr");
        let mut typed_locals: IndexMap<i32, TypeConstraint> = IndexMap::new();
        let mut float_typed_locals: IndexMap<i32, TypeConstraint> = IndexMap::new();
        let count = Cell::new(0i32);
        let mut next_local: i32 = 0;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        next_local = next_local.max(*id + 1);
                    }
                }
            }
        }
        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                // 改写是逐句一对一的，下标与原方法一致，到达定义按原方法的位置查。
                evaluator.use_site = Some((block.id, index as i32));
                evaluator.statement = Some(statement.clone());
                let mut expected: Option<TypeConstraint> = None;
                let mut assign_target_value: Option<TypeConstraint> = None;
                let mut expected_float_bits: Option<i32> = None;
                if let SemanticStatementKind::Assign {
                    target,
                    value: raw_assign_value,
                } = &statement.kind
                {
                    if matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
                        assign_target_value = Some(target.ty.clone());
                    }
                    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } =
                        &raw_assign_value.kind
                        && name.as_ref() == "load.compound"
                        && matches!(raw_assign_value.ty, TypeConstraint::Unknown { .. })
                    {
                        expected = assign_target_value.clone().or_else(|| {
                            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                expected_values.get(id).cloned()
                            } else {
                                None
                            }
                        });
                    } else if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } =
                        &raw_assign_value.kind
                        && name.as_ref() == "load.unknown"
                        && matches!(
                            raw_assign_value.ty,
                            TypeConstraint::Integer {
                                width: 32 | 64,
                                signedness: Signedness::Unknown,
                                ..
                            } | TypeConstraint::Unknown { .. }
                        )
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        expected_float_bits = float_gpr_loads.get(id).copied();
                    }
                }

                let mut rewritten: SemanticStatement;
                if !include_loads {
                    rewritten = statement.clone();
                } else if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    let rewritten_target = Self::rewrite_load_tree(
                        target,
                        &mut evaluator,
                        resolver,
                        &count,
                        exact_loads,
                        assign_target_value.as_ref(),
                    );
                    let rewritten_value = Self::rewrite_assign_value(
                        value,
                        &mut evaluator,
                        resolver,
                        &count,
                        expected.as_ref(),
                        assign_target_value.as_ref(),
                        expected_float_bits,
                        exact_loads,
                    );
                    rewritten = if Arc::ptr_eq(&rewritten_target, target)
                        && Arc::ptr_eq(&rewritten_value, value)
                    {
                        statement.clone()
                    } else {
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: rewritten_target,
                                value: rewritten_value,
                            },
                            evidence: statement.evidence.clone(),
                        }
                    };
                } else if let SemanticStatementKind::Return {
                    value: Some(return_value),
                } = &statement.kind
                {
                    let expected_return =
                        if matches!(method.return_type, TypeConstraint::ManagedValue { .. }) {
                            Some(method.return_type.clone())
                        } else {
                            None
                        };
                    let rewritten_return = Self::rewrite_assign_value(
                        return_value,
                        &mut evaluator,
                        resolver,
                        &count,
                        None,
                        expected_return.as_ref(),
                        None,
                        exact_loads,
                    );
                    rewritten = if Arc::ptr_eq(&rewritten_return, return_value) {
                        statement.clone()
                    } else {
                        SemanticStatement {
                            kind: SemanticStatementKind::Return {
                                value: Some(rewritten_return),
                            },
                            evidence: statement.evidence.clone(),
                        }
                    };
                } else {
                    rewritten = Self::rewrite_statement_loads(
                        statement,
                        &mut evaluator,
                        resolver,
                        &count,
                        exact_loads,
                    );
                }

                let expected_key = match &expected {
                    Some(TypeConstraint::ManagedValue { ty, .. }) => Some(ty.clone()),
                    _ => None,
                };
                if expected_key.is_some()
                    && matches!(&rewritten.kind, SemanticStatementKind::Assign { target, value }
                        if matches!(target.ty, TypeConstraint::Unknown { .. })
                            && matches!(&value.ty, TypeConstraint::ManagedValue { ty: resolved, .. } if super::access_path_facts::same_type(Some(resolved), expected_key.as_ref())))
                {
                    let SemanticStatementKind::Assign { target, value } = &rewritten.kind else {
                        unreachable!()
                    };
                    let mut new_target = (**target).clone();
                    new_target.ty = value.ty.clone();
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        typed_locals.insert(*id, value.ty.clone());
                    }
                    rewritten = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: value.clone(),
                        },
                        evidence: rewritten.evidence.clone(),
                    };
                } else if let Some(resolved_float_bits) = expected_float_bits
                    && matches!(&rewritten.kind, SemanticStatementKind::Assign { target, value }
                        if matches!(&value.ty, TypeConstraint::Float { width, .. } if *width == resolved_float_bits))
                {
                    let SemanticStatementKind::Assign { target, value } = &rewritten.kind else {
                        unreachable!()
                    };
                    let mut new_target = (**target).clone();
                    new_target.ty = value.ty.clone();
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        float_typed_locals.insert(*id, value.ty.clone());
                    }
                    rewritten = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(new_target),
                            value: value.clone(),
                        },
                        evidence: rewritten.evidence.clone(),
                    };
                }

                if !include_stores {
                    statements.push(rewritten);
                    continue;
                }
                if let Some(assignment) = Self::try_block_copy(&rewritten, &mut evaluator, resolver)
                {
                    count.set(count.get() + 1);
                    statements.push(assignment);
                    continue;
                }
                if let Some(copies) =
                    Self::try_field_span_copy(&rewritten, &method, &facts, &mut evaluator, resolver)
                {
                    count.set(count.get() + 1);
                    statements.extend(copies);
                    continue;
                }
                if let Some(lanes) = Self::try_field_span_store(
                    &rewritten,
                    &mut evaluator,
                    resolver,
                    &mut next_local,
                ) {
                    count.set(count.get() + 1);
                    statements.extend(lanes);
                    continue;
                }
                if Self::is_padding_store(&rewritten, &mut evaluator, resolver) {
                    count.set(count.get() + 1);
                    continue;
                }
                statements.push(Self::rewrite_store(
                    &rewritten,
                    &mut evaluator,
                    resolver,
                    &count,
                ));
            }
            evaluator.use_site = None;
            evaluator.statement = None;
            blocks.push(SemanticBlock {
                id: block.id,
                statements: statements.into(),
                exception_successors: block.exception_successors.clone(),
            });
        }

        mark("rewriteLoop");
        *folded += count.get();
        if count.get() == 0 {
            return method;
        }

        // 若某无类型局部的全部定义都已收成该值类型，同步把它的 Unknown 读出现补上同一值类型。
        if !typed_locals.is_empty() {
            let mut remaining_untyped: HashSet<i32> = HashSet::new();
            for stmt in blocks.iter().flat_map(|b| b.statements.iter()) {
                if let SemanticStatementKind::Assign { target, value: val } = &stmt.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(expected_val) = typed_locals.get(id)
                    && !matches!(&val.ty, TypeConstraint::ManagedValue { ty, .. } if super::access_path_facts::same_type(Some(ty), match expected_val { TypeConstraint::ManagedValue { ty: t, .. } => Some(t), _ => None }))
                {
                    remaining_untyped.insert(*id);
                }
            }
            for id in &remaining_untyped {
                typed_locals.shift_remove(id);
            }
            if !typed_locals.is_empty() {
                for block in blocks.iter_mut() {
                    block.statements = block
                        .statements
                        .iter()
                        .map(|stmt| {
                            SemanticExpressionMap::map_statement(stmt, &|expr| {
                                if matches!(expr.ty, TypeConstraint::Unknown { .. })
                                    && let SemanticExpressionKind::Local { id, .. } = &expr.kind
                                    && let Some(resolved) = typed_locals.get(id)
                                {
                                    return Arc::new(SemanticExpression {
                                        kind: expr.kind.clone(),
                                        ty: resolved.clone(),
                                        evidence: expr.evidence.clone(),
                                    });
                                }
                                expr
                            })
                        })
                        .collect();
                }
            }
        }

        if !float_typed_locals.is_empty() {
            let mut promoted_floats: IndexMap<i32, TypeConstraint> = float_typed_locals
                .iter()
                .filter(|(id, _)| !facts.is_uncovered(**id))
                .map(|(k, v)| (*k, v.clone()))
                .collect();
            loop {
                let mut changed = false;
                let snapshot: Vec<SemanticStatement> = blocks
                    .iter()
                    .flat_map(|b| b.statements.iter().cloned())
                    .collect();
                for stmt in &snapshot {
                    if let SemanticStatementKind::Assign { target, value } = &stmt.kind
                        && let SemanticExpressionKind::Local { id: dst, .. } = &target.kind
                        && let SemanticExpressionKind::Local { id: src, .. } = &value.kind
                        && !facts.is_uncovered(*dst)
                        && let Some(dst_bits) = float_gpr_loads.get(dst)
                        && let Some(src_float) = promoted_floats.get(src).cloned()
                        && matches!(&src_float, TypeConstraint::Float { width, .. } if width == dst_bits)
                        && !promoted_floats.contains_key(dst)
                    {
                        promoted_floats.insert(*dst, src_float);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            for block in blocks.iter_mut() {
                block.statements = block
                    .statements
                    .iter()
                    .map(|stmt| {
                        let mapped = SemanticExpressionMap::map_statement(stmt, &|expr| {
                            if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                                && let Some(ft) = promoted_floats.get(id)
                            {
                                return Arc::new(SemanticExpression {
                                    kind: expr.kind.clone(),
                                    ty: ft.clone(),
                                    evidence: expr.evidence.clone(),
                                });
                            }
                            expr
                        });
                        if let SemanticStatementKind::Assign { target, value } = &mapped.kind
                            && let SemanticExpressionKind::Local { id, .. } = &target.kind
                            && let Some(dst_float) = promoted_floats.get(id)
                            && matches!(&value.kind, SemanticExpressionKind::Constant { .. })
                            && AccessPathFacts::try_integer(value) == Some(0)
                        {
                            let zero_value = match dst_float {
                                TypeConstraint::Float { width: 64, .. } => {
                                    khymics_core::ir::ConstValue::F64(0.0)
                                }
                                _ => khymics_core::ir::ConstValue::F32(0.0),
                            };
                            return SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: target.clone(),
                                    value: Arc::new(SemanticExpression {
                                        kind: SemanticExpressionKind::Constant {
                                            value: zero_value,
                                            written_to_register: false,
                                        },
                                        ty: dst_float.clone(),
                                        evidence: value.evidence.clone(),
                                    }),
                                },
                                evidence: mapped.evidence.clone(),
                            };
                        }
                        mapped
                    })
                    .collect();
            }
        }

        Self::with_blocks(&method, blocks)
    }

    pub(crate) fn sink_pre_increment_updates(method: SemanticMethod) -> SemanticMethod {
        let by_ref =
            super::semantic_definitions::SemanticDefinitions::by_ref_arguments(&method, None);
        let mut address_taken_locals: HashSet<i32> = HashSet::new();
        let mut lambda_locals: HashSet<i32> = HashSet::new();
        let mut assign_counts: IndexMap<i32, i32> = IndexMap::new();
        let mut single_defs: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        let mut read_counts: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let mut assigned_target: Option<Arc<SemanticExpression>> = None;
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigned_target = Some(target.clone());
                    *assign_counts.entry(*id).or_insert(0) += 1;
                    single_defs.insert(*id, value.clone());
                }
                let mut skipped_target = false;
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::AddressOf { target } = &node.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        address_taken_locals.insert(*id);
                    }
                    if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                        for loc in SemanticExpressionWalk::all(Some(&node)) {
                            if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                                lambda_locals.insert(*id);
                            }
                        }
                    }
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        if !skipped_target
                            && assigned_target
                                .as_ref()
                                .is_some_and(|t| Arc::ptr_eq(t, &node))
                        {
                            skipped_target = true;
                            continue;
                        }
                        *read_counts.entry(*id).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut dependents_by_local: IndexMap<i32, HashSet<i32>> = IndexMap::new();
        for (def_id, def_val) in &single_defs {
            if assign_counts.get(def_id).copied().unwrap_or(0) != 1 {
                continue;
            }
            for loc in SemanticExpressionWalk::all(Some(def_val)) {
                if let SemanticExpressionKind::Local { id, .. } = &loc.kind
                    && *id != *def_id
                {
                    dependents_by_local.entry(*id).or_default().insert(*def_id);
                }
            }
        }
        let mut rewritten: Option<IndexMap<i32, SemanticBlock>> = None;
        for block in &method.blocks {
            if !block.exception_successors.is_empty() || block.statements.len() < 3 {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut block_changed = false;
            for k in (0..statements.len().saturating_sub(1)).rev() {
                let (iv_id, iv_ty, rhs) = match &statements[k].kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                            unreachable!()
                        };
                        (*id, target.ty.clone(), value.clone())
                    }
                    _ => continue,
                };
                if matches!(iv_ty, TypeConstraint::ManagedByRef { .. })
                    || by_ref.contains(&iv_id)
                    || address_taken_locals.contains(&iv_id)
                    || lambda_locals.contains(&iv_id)
                    || !Self::is_pure_register_update(&rhs, 0)
                    || !dependents_by_local.contains_key(&iv_id)
                {
                    continue;
                }
                let dependent_locals = dependents_by_local[&iv_id].clone();
                let mut rhs_locals: HashSet<i32> = HashSet::new();
                let mut rhs_params: HashSet<i32> = HashSet::new();
                let mut reads_self = false;
                for node in SemanticExpressionWalk::all(Some(&rhs)) {
                    match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => {
                            if *id == iv_id {
                                reads_self = true;
                            } else {
                                rhs_locals.insert(*id);
                            }
                        }
                        SemanticExpressionKind::Parameter { index, .. } => {
                            rhs_params.insert(*index);
                        }
                        _ => {}
                    }
                }
                if !reads_self {
                    continue;
                }
                let mut last_dependent: i32 = -1;
                for m in k + 1..statements.len() {
                    let next = statements[m].clone();
                    if matches!(
                        next.kind,
                        SemanticStatementKind::Branch { .. }
                            | SemanticStatementKind::ConditionalBranch { .. }
                            | SemanticStatementKind::IndirectBranch { .. }
                            | SemanticStatementKind::Return { .. }
                            | SemanticStatementKind::Throw { .. }
                    ) {
                        break;
                    }
                    if let SemanticStatementKind::Assign {
                        target,
                        value: dead_val,
                    } = &next.kind
                        && let SemanticExpressionKind::Local { id: dead_id, .. } = &target.kind
                        && !matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                        && read_counts.get(dead_id).copied().unwrap_or(0) == 0
                        && !by_ref.contains(dead_id)
                        && !address_taken_locals.contains(dead_id)
                        && !lambda_locals.contains(dead_id)
                        && *dead_id != iv_id
                        && !rhs_locals.contains(dead_id)
                        && Self::is_pure_register_update(dead_val, 0)
                    {
                        continue;
                    }
                    if Self::touches_any(
                        &next,
                        iv_id,
                        &rhs_locals,
                        &rhs_params,
                        &address_taken_locals,
                    ) {
                        break;
                    }
                    let touches_dependent = SemanticExpressionWalk::roots(&next)
                        .iter()
                        .flat_map(|root| SemanticExpressionWalk::all(Some(root)))
                        .any(|l| matches!(&l.kind, SemanticExpressionKind::Local { id, .. } if dependent_locals.contains(id)));
                    if touches_dependent {
                        last_dependent = m as i32;
                    }
                }
                if last_dependent > k as i32 {
                    let update = statements.remove(k);
                    statements.insert(last_dependent as usize, update);
                    block_changed = true;
                }
            }
            if block_changed {
                rewritten.get_or_insert_with(IndexMap::new).insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: statements.into(),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }
        match rewritten {
            None => method,
            Some(rewritten) => super::semantic_reachability::SemanticReachability::keep_reachable(
                &method, &rewritten,
            ),
        }
    }

    pub(crate) fn is_pure_register_update(
        expression: &Arc<SemanticExpression>,
        depth: i32,
    ) -> bool {
        if depth > 16 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(
                operator.as_ref(),
                "+" | "-" | "*" | "<<" | ">>" | ">>u" | "&" | "|" | "^" | "compare"
            ) =>
            {
                Self::is_pure_register_update(left, depth + 1)
                    && Self::is_pure_register_update(right, depth + 1)
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(
                    operator.as_ref(),
                    "sign_extend"
                        | "zero_extend"
                        | "truncate"
                        | "int_convert"
                        | "uint_convert"
                        | "cast"
                        | "-"
                        | "~"
                ) =>
            {
                Self::is_pure_register_update(operand, depth + 1)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            ) && arguments.len() == 2 =>
            {
                Self::is_pure_register_update(&Arc::new(arguments[0].clone()), depth + 1)
                    && Self::is_pure_register_update(&Arc::new(arguments[1].clone()), depth + 1)
            }
            _ => false,
        }
    }

    pub(crate) fn touches_any(
        statement: &SemanticStatement,
        iv_id: i32,
        rhs_locals: &HashSet<i32>,
        rhs_params: &HashSet<i32>,
        address_taken: &HashSet<i32>,
    ) -> bool {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            match &target.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if *id == iv_id || rhs_locals.contains(id) {
                        return true;
                    }
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    if rhs_params.contains(index) {
                        return true;
                    }
                }
                SemanticExpressionKind::Dereference { .. } => {
                    if rhs_locals.iter().any(|l| address_taken.contains(l)) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        if matches!(
            statement.kind,
            SemanticStatementKind::StoreIntrinsic { .. }
                | SemanticStatementKind::MemoryFence { .. }
        ) && rhs_locals.iter().any(|l| address_taken.contains(l))
        {
            return true;
        }
        for root in SemanticExpressionWalk::roots(statement) {
            for by_ref_local in super::semantic_flow::SemanticFlow::by_ref_locals(&root) {
                if by_ref_local == iv_id || rhs_locals.contains(&by_ref_local) {
                    return true;
                }
            }
            for node in SemanticExpressionWalk::all(Some(&root)) {
                match &node.kind {
                    SemanticExpressionKind::Local { id, .. } if *id == iv_id => return true,
                    SemanticExpressionKind::AddressOf { target } => match &target.kind {
                        SemanticExpressionKind::Local { id, .. }
                            if *id == iv_id || rhs_locals.contains(id) =>
                        {
                            return true;
                        }
                        SemanticExpressionKind::Parameter { index, .. }
                            if rhs_params.contains(index) =>
                        {
                            return true;
                        }
                        _ => {}
                    },
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } if !parameter_types.is_empty() => {
                        for (i, arg) in arguments.iter().enumerate() {
                            if i < parameter_types.len()
                                && matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                && matches!(&arg.kind, SemanticExpressionKind::Parameter { index, .. } if rhs_params.contains(index))
                            {
                                return true;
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
                                && matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                && matches!(&arg.kind, SemanticExpressionKind::Parameter { index, .. } if rhs_params.contains(index))
                            {
                                return true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }

    pub(crate) fn with_blocks(
        method: &SemanticMethod,
        blocks: Vec<SemanticBlock>,
    ) -> SemanticMethod {
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in blocks {
            result.add_block(block);
        }
        result.copy_metadata_from(method, true);
        result
    }

    /// `LoadAddress`：返回 (地址, failure)。
    pub(crate) fn load_address(
        load: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
    ) -> (Option<LinearAddress>, Option<String>) {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return (None, Some("arity".to_string()));
        };
        if arguments.is_empty() || arguments.len() > 2 {
            return (None, Some("arity".to_string()));
        }
        let first = Arc::new(arguments[0].clone());
        if arguments.len() == 1 {
            return evaluator.evaluate(&first);
        }
        match AccessPathFacts::try_integer(&arguments[1]) {
            None => {
                let sum = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: first,
                        right: Arc::new(arguments[1].clone()),
                    },
                    ty: arguments[1].ty.clone(),
                    evidence: load.evidence.clone(),
                });
                evaluator.evaluate(&sum)
            }
            Some(offset) => evaluator.evaluate_with_displacement(&first, offset),
        }
    }

    /// `StoreAddress`：返回 (value, 地址)；arity 不合为 None。
    pub(crate) fn store_address(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
    ) -> Option<(Arc<SemanticExpression>, LinearAddress)> {
        let (value, address) = Self::store_address_full(statement, evaluator)?;
        Some((value, address))
    }

    pub(crate) fn store_address_full(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
    ) -> Option<(Arc<SemanticExpression>, LinearAddress)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        if arguments.len() != 2 && arguments.len() != 3 {
            return None;
        }
        let value = Arc::new(arguments[0].clone());
        if arguments.len() == 3 {
            match AccessPathFacts::try_integer(&arguments[2]) {
                None => {
                    let sum = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from("+"),
                            left: Arc::new(arguments[1].clone()),
                            right: Arc::new(arguments[2].clone()),
                        },
                        ty: arguments[2].ty.clone(),
                        evidence: statement.evidence.clone(),
                    });
                    let (address, _) = evaluator.evaluate(&sum);
                    return address.map(|a| (value, a));
                }
                Some(offset) => {
                    let base = Arc::new(arguments[1].clone());
                    let (address, _) = evaluator.evaluate_with_displacement(&base, offset);
                    return address.map(|a| (value, a));
                }
            }
        }
        let base = Arc::new(arguments[1].clone());
        let (address, _) = evaluator.evaluate(&base);
        address.map(|a| (value, a))
    }

    /// 帧槽定位辅助（FrameSlotPromotion 用）：load 的帧偏移。
    pub(crate) fn load_slot(
        load: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        bases: &HashSet<i32>,
        base_offsets: &IndexMap<i32, i64>,
    ) -> Option<(i32, i64)> {
        let (address, _) = Self::load_address(load, evaluator);
        FrameSlotPromotion::try_frame_relative(address.as_ref(), bases, Some(base_offsets))
    }

    /// 带上访存指令宽度解析。
    pub(crate) fn resolve_sized(
        resolver: &mut AccessPathResolver,
        address: &LinearAddress,
        access: &TypeConstraint,
        evidence: &EvidenceSet,
        width: i32,
        exact: bool,
    ) -> Option<Arc<SemanticExpression>> {
        resolver.access_bytes = width;
        resolver.exact_width = exact;
        let read = if width > 0
            && let TypeConstraint::Integer {
                width: bits,
                signedness,
                evidence: ev,
                is_character,
                is_zero_literal,
            } = access
            && *bits > width * 8
        {
            TypeConstraint::Integer {
                width: width * 8,
                signedness: *signedness,
                evidence: ev.clone(),
                is_character: *is_character,
                is_zero_literal: *is_zero_literal,
            }
        } else {
            access.clone()
        };
        let result = resolver.resolve(address, &read, evidence);
        resolver.access_bytes = 0;
        resolver.exact_width = false;
        result
    }

    /// 写入值的种类就是访问种类；常量 0 能写进任何标量槽。
    pub(crate) fn store_access(value: &SemanticExpression) -> TypeConstraint {
        if AccessPathFacts::try_integer(value) == Some(0) {
            TypeConstraint::unknown(value.evidence.clone())
        } else {
            value.ty.clone()
        }
    }

    pub(crate) fn retarget(
        value: &Arc<SemanticExpression>,
        slot: &TypeConstraint,
    ) -> Arc<SemanticExpression> {
        if AccessPathFacts::try_integer(value) == Some(0)
            && matches!(
                slot,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            )
        {
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: khymics_core::ir::ConstValue::Null,
                    written_to_register: false,
                },
                ty: slot.clone(),
                evidence: value.evidence.clone(),
            })
        } else {
            value.clone()
        }
    }

    /// `stp x0, x1, [addr, #off]`：两个寄存器是同一颗 ≤16 字节值类型的两条 lane。
    pub(crate) fn try_two_lane_value_store(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound" || arguments.len() != 4 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &arguments[0].ty else {
            return None;
        };
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name: lane_name,
            arguments: lane_args,
            ..
        } = &arguments[1].kind
        {
            if lane_name.as_ref() != "load.register_lane" || lane_args.len() != 2 {
                return None;
            }
            if !AccessPathFacts::same_value(
                &Arc::new(arguments[0].clone()),
                &Arc::new(lane_args[0].clone()),
            ) || AccessPathFacts::try_integer(&lane_args[1]) != Some(1)
            {
                return None;
            }
        } else {
            return None;
        }
        let size = resolver.value_size(value_type)?;
        if !(size > 8 && size <= 16) {
            return None;
        }
        let offset = AccessPathFacts::try_integer(&arguments[3])?;
        let target = Arc::new(arguments[2].clone());
        let (address, _) = evaluator.evaluate_with_displacement(&target, offset);
        let address = address?;
        let lvalue = resolver.resolve(&address, &arguments[0].ty, &statement.evidence)?;
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: lvalue,
                value: Arc::new(arguments[0].clone()),
            },
            evidence: statement.evidence.clone(),
        })
    }

    /// 数组的数据指针提到循环外（见 C# 注释）。纯附加改写，其余原样。
    pub(crate) fn name_array_bases(method: SemanticMethod) -> SemanticMethod {
        let mut assigns_by_local: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigns_by_local.entry(*id).or_default().push(value.clone());
                }
            }
        }
        let by_ref =
            super::semantic_definitions::SemanticDefinitions::by_ref_arguments(&method, None);
        let uncovered = super::definition_coverage::DefinitionCoverage::uncovered(&method);
        let next: i32 = -1;
        let alloc_local = |next: &mut i32, ty: &TypeConstraint, ev: &EvidenceSet| {
            if *next < 0 {
                let mut max = 0i32;
                for block in &method.blocks {
                    for statement in block.statements.iter() {
                        for expr in SemanticExpressionWalk::all_statement(statement) {
                            if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                                max = max.max(*id);
                            }
                        }
                    }
                }
                *next = max + 1;
            }
            let id = *next;
            *next += 1;
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: ty.clone(),
                evidence: ev.clone(),
            })
        };
        use std::cell::RefCell;
        let next_cell = RefCell::new(next);
        let alloc = |ty: TypeConstraint, ev: EvidenceSet| {
            let mut n = next_cell.borrow_mut();
            alloc_local(&mut n, &ty, &ev)
        };

        let mut pinned_snapshots: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
        for (id, values) in &assigns_by_local {
            if by_ref.contains(id) || uncovered.contains(id) {
                continue;
            }
            let mut common_type: Option<TypeConstraint> = None;
            let mut single_stable: Option<Arc<SemanticExpression>> = None;
            let mut all_same_stable = true;
            let mut has_non_null = false;
            let mut has_null_or_select = false;
            let mut needs_snapshot = false;
            let mut ok = true;
            for val in values {
                if AccessPathFacts::try_integer(val) == Some(0) {
                    has_null_or_select = true;
                    continue;
                }
                if let Some((arr, _, _, is_select)) = Self::pinned_data_pointer_of(val) {
                    has_non_null = true;
                    has_null_or_select |= is_select;
                    if common_type.is_none() {
                        common_type = Some(arr.ty.clone());
                    } else if !TypeConstraintShape::same(common_type.as_ref(), Some(&arr.ty)) {
                        ok = false;
                        break;
                    }
                    let is_local_or_param = matches!(
                        arr.kind,
                        SemanticExpressionKind::Local { .. }
                            | SemanticExpressionKind::Parameter { .. }
                    );
                    let stable_var = match &arr.kind {
                        SemanticExpressionKind::Local { id: lid, .. } => {
                            assigns_by_local.get(lid).is_none_or(|l| l.len() <= 1)
                                && !by_ref.contains(lid)
                                && !uncovered.contains(lid)
                        }
                        SemanticExpressionKind::Parameter { .. } => true,
                        _ => false,
                    };
                    if !is_local_or_param || !stable_var {
                        needs_snapshot = true;
                        all_same_stable = false;
                    } else if single_stable.is_none() {
                        single_stable = Some(arr.clone());
                    } else if !AccessPathFacts::same_value(single_stable.as_ref().unwrap(), &arr) {
                        needs_snapshot = true;
                        all_same_stable = false;
                    }
                    continue;
                }
                ok = false;
                break;
            }
            if ok
                && has_non_null
                && (has_null_or_select || values.len() > 1)
                && needs_snapshot
                && !all_same_stable
                && let Some(common_type) = common_type
            {
                let ev = common_type.evidence().clone();
                pinned_snapshots.insert(*id, alloc(common_type.clone(), ev));
            }
        }

        let mut blocks: Vec<SemanticBlock> = Vec::with_capacity(method.blocks.len());
        let mut changed = false;
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && let Some(snapshot) = pinned_snapshots.get(id)
                {
                    if AccessPathFacts::try_integer(value) == Some(0) {
                        let stmts = statements.get_or_insert_with(|| {
                            block.statements.iter().take(index).cloned().collect()
                        });
                        stmts.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: snapshot.clone(),
                                value: Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Constant {
                                        value: khymics_core::ir::ConstValue::Null,
                                        written_to_register: false,
                                    },
                                    ty: snapshot.ty.clone(),
                                    evidence: statement.evidence.clone(),
                                }),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        stmts.push(statement.clone());
                        changed = true;
                        continue;
                    }
                    if let Some((arr, header, rebuild, _)) = Self::pinned_data_pointer_of(value) {
                        let stmts = statements.get_or_insert_with(|| {
                            block.statements.iter().take(index).cloned().collect()
                        });
                        stmts.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: snapshot.clone(),
                                value: arr.clone(),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        stmts.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: rebuild(snapshot.clone(), header),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        changed = true;
                        continue;
                    }
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && assigns_by_local.get(id).is_some_and(|l| l.len() == 1)
                    && let Some((array, header_expr, rebuild_single)) = Self::data_pointer_of(value)
                {
                    let mut stmts = statements
                        .take()
                        .unwrap_or_else(|| block.statements.iter().take(index).cloned().collect());
                    let ev = array.evidence.clone();
                    let named = alloc(array.ty.clone(), ev);
                    stmts.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: named.clone(),
                            value: array.clone(),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    stmts.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: rebuild_single(named, header_expr),
                        },
                        evidence: statement.evidence.clone(),
                    });
                    statements = Some(stmts);
                    changed = true;
                    continue;
                }
                if let Some(stmts) = &mut statements {
                    stmts.push(statement.clone());
                }
            }
            blocks.push(match statements {
                Some(stmts) => SemanticBlock {
                    id: block.id,
                    statements: stmts.into(),
                    exception_successors: block.exception_successors.clone(),
                },
                None => block.clone(),
            });
        }
        if changed {
            Self::with_blocks(&method, blocks)
        } else {
            method
        }
    }

    fn pinned_data_pointer_of(
        value: &Arc<SemanticExpression>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<dyn Fn(Arc<SemanticExpression>, Arc<SemanticExpression>) -> Arc<SemanticExpression>>,
        bool,
    )> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && (name.as_ref() == "ssa.select" || name.as_ref() == "cselect")
            && arguments.len() == 3
        {
            let condition = Arc::new(arguments[0].clone());
            let when_true = Arc::new(arguments[1].clone());
            let when_false = Arc::new(arguments[2].clone());
            let select = value.clone();
            if AccessPathFacts::try_integer(&when_true) == Some(0)
                && let Some((arr, hdr, reb, _)) =
                    Self::any_array_data_pointer_of(&when_false).map(|(a, h, r)| (a, h, r, false))
            {
                let wt = when_true.clone();
                return Some((
                    arr,
                    hdr,
                    Arc::new(move |a, h| {
                        let rebuilt = reb(a, h);
                        let mut kind = select.kind.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            arguments: args, ..
                        } = &mut kind
                        {
                            *args = Arc::from(vec![
                                (*condition).clone(),
                                (*wt).clone(),
                                (*rebuilt).clone(),
                            ]);
                        }
                        Arc::new(SemanticExpression {
                            kind,
                            ty: select.ty.clone(),
                            evidence: select.evidence.clone(),
                        })
                    }),
                    true,
                ));
            }
            if AccessPathFacts::try_integer(&when_false) == Some(0)
                && let Some((arr, hdr, reb, _)) =
                    Self::any_array_data_pointer_of(&when_true).map(|(a, h, r)| (a, h, r, false))
            {
                let wf = when_false.clone();
                return Some((
                    arr,
                    hdr,
                    Arc::new(move |a, h| {
                        let rebuilt = reb(a, h);
                        let mut kind = select.kind.clone();
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            arguments: args, ..
                        } = &mut kind
                        {
                            *args = Arc::from(vec![
                                (*condition).clone(),
                                (*rebuilt).clone(),
                                (*wf).clone(),
                            ]);
                        }
                        Arc::new(SemanticExpression {
                            kind,
                            ty: select.ty.clone(),
                            evidence: select.evidence.clone(),
                        })
                    }),
                    true,
                ));
            }
            return None;
        }
        Self::any_array_data_pointer_of(value).map(|(a, h, r)| (a, h, r, false))
    }

    fn any_array_data_pointer_of(
        value: &Arc<SemanticExpression>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<dyn Fn(Arc<SemanticExpression>, Arc<SemanticExpression>) -> Arc<SemanticExpression>>,
    )> {
        let rebuild_binary = |original: &Arc<SemanticExpression>, left_is_array: bool| {
            let orig = original.clone();
            Arc::new(
                move |array: Arc<SemanticExpression>, header: Arc<SemanticExpression>| {
                    let mut kind = orig.kind.clone();
                    if let SemanticExpressionKind::Binary { left, right, .. } = &mut kind {
                        if left_is_array {
                            *left = array;
                            *right = header;
                        } else {
                            *left = header;
                            *right = array;
                        }
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: orig.ty.clone(),
                        evidence: orig.evidence.clone(),
                    })
                },
            )
                as Arc<
                    dyn Fn(
                        Arc<SemanticExpression>,
                        Arc<SemanticExpression>,
                    ) -> Arc<SemanticExpression>,
                >
        };
        let rebuild_intrinsic = |original: &Arc<SemanticExpression>, first_is_array: bool| {
            let orig = original.clone();
            Arc::new(
                move |array: Arc<SemanticExpression>, header: Arc<SemanticExpression>| {
                    let mut kind = orig.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut kind {
                        *arguments = if first_is_array {
                            Arc::from(vec![(*array).clone(), (*header).clone()])
                        } else {
                            Arc::from(vec![(*header).clone(), (*array).clone()])
                        };
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: orig.ty.clone(),
                        evidence: orig.evidence.clone(),
                    })
                },
            )
                as Arc<
                    dyn Fn(
                        Arc<SemanticExpression>,
                        Arc<SemanticExpression>,
                    ) -> Arc<SemanticExpression>,
                >
        };
        match &value.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if Self::is_header(right) && ManagedArrayType::is_single_dimensional(&left.ty) {
                    Some((left.clone(), right.clone(), rebuild_binary(value, true)))
                } else if Self::is_header(left)
                    && ManagedArrayType::is_single_dimensional(&right.ty)
                {
                    Some((right.clone(), left.clone(), rebuild_binary(value, false)))
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "ptr.add" || name.as_ref() == "arm64.add")
                && arguments.len() == 2 =>
            {
                let left = Arc::new(arguments[0].clone());
                let right = Arc::new(arguments[1].clone());
                if Self::is_header(&right) && ManagedArrayType::is_single_dimensional(&left.ty) {
                    Some((left, right, rebuild_intrinsic(value, true)))
                } else if Self::is_header(&left)
                    && ManagedArrayType::is_single_dimensional(&right.ty)
                {
                    Some((right, left, rebuild_intrinsic(value, false)))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn data_pointer_of(
        value: &Arc<SemanticExpression>,
    ) -> Option<(
        Arc<SemanticExpression>,
        Arc<SemanticExpression>,
        Arc<dyn Fn(Arc<SemanticExpression>, Arc<SemanticExpression>) -> Arc<SemanticExpression>>,
    )> {
        // NOTE(port): 与 any_array_data_pointer_of 同形，仅 array-read 条件不同（IsArrayRead）。
        let rebuild = |original: &Arc<SemanticExpression>, first_is_array: bool| {
            let orig = original.clone();
            Arc::new(
                move |array: Arc<SemanticExpression>, header: Arc<SemanticExpression>| {
                    let mut kind = orig.kind.clone();
                    match &mut kind {
                        SemanticExpressionKind::Binary { left, right, .. } => {
                            if first_is_array {
                                *left = array;
                                *right = header;
                            } else {
                                *left = header;
                                *right = array;
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                            *arguments = if first_is_array {
                                Arc::from(vec![(*array).clone(), (*header).clone()])
                            } else {
                                Arc::from(vec![(*header).clone(), (*array).clone()])
                            };
                        }
                        _ => {}
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: orig.ty.clone(),
                        evidence: orig.evidence.clone(),
                    })
                },
            )
                as Arc<
                    dyn Fn(
                        Arc<SemanticExpression>,
                        Arc<SemanticExpression>,
                    ) -> Arc<SemanticExpression>,
                >
        };
        match &value.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => {
                if Self::is_header(right) && Self::is_array_read(left) {
                    Some((left.clone(), right.clone(), rebuild(value, true)))
                } else if Self::is_header(left) && Self::is_array_read(right) {
                    Some((right.clone(), left.clone(), rebuild(value, false)))
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                let left = Arc::new(arguments[0].clone());
                let right = Arc::new(arguments[1].clone());
                if Self::is_header(&right) && Self::is_array_read(&left) {
                    Some((left, right, rebuild(value, true)))
                } else if Self::is_header(&left) && Self::is_array_read(&right) {
                    Some((right, left, rebuild(value, false)))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub(crate) fn is_header(expression: &SemanticExpression) -> bool {
        AccessPathFacts::try_integer(expression) == Some(ManagedArrayType::VECTOR_OFFSET as i64)
    }

    pub(crate) fn is_array_read(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Call { .. }
        ) && ManagedArrayType::is_single_dimensional(&expression.ty)
    }

    pub(crate) fn wide_field_offset(
        field: &SemanticExpression,
        fallback: i64,
        resolver: &AccessPathResolver,
    ) -> i64 {
        let SemanticExpressionKind::Field {
            key,
            receiver,
            is_static,
            ..
        } = &field.kind
        else {
            return fallback;
        };
        if *is_static {
            return fallback;
        }
        let owner = match receiver.as_ref().map(|r| &r.ty) {
            Some(TypeConstraint::ManagedReference { ty: Some(r), .. }) => r.clone(),
            Some(TypeConstraint::ManagedValue { ty: v, .. }) => v.clone(),
            Some(TypeConstraint::ManagedByRef { ty: Some(bv), .. }) => bv.clone(),
            _ => key.declaring_type.clone(),
        };
        resolver
            .offset_of_field(&owner, key)
            .or_else(|| resolver.offset_of_field(&key.declaring_type, key))
            .unwrap_or(fallback)
    }

    fn infer_float_gpr_load_widths(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        constructors: Option<Arc<dyn IConstructorSignatureLookup>>,
    ) -> IndexMap<i32, i32> {
        #[derive(Default)]
        struct FloatInfer {
            candidate_width: IndexMap<i32, i32>,
            has_load_def: HashSet<i32>,
            disqualified: HashSet<i32>,
            copy_edges: IndexMap<i32, HashSet<i32>>,
            direct_float_sink: IndexMap<i32, i32>,
            constructors: Option<Arc<dyn IConstructorSignatureLookup>>,
        }
        impl FloatInfer {
            fn record_float_sink(&mut self, id: i32, width: i32) {
                match self.candidate_width.get(&id) {
                    Some(expected) if *expected == width => {}
                    _ => {
                        self.disqualified.insert(id);
                        return;
                    }
                }
                if let Some(existing) = self.direct_float_sink.get(&id)
                    && *existing != width
                {
                    self.disqualified.insert(id);
                    return;
                }
                self.direct_float_sink.insert(id, width);
            }
            fn scan_uses(
                &mut self,
                lookup: &dyn IInstanceFieldLookup,
                declaring: &TypeKey,
                expr: &Arc<SemanticExpression>,
                expected_float: Option<i32>,
            ) {
                match &expr.kind {
                    SemanticExpressionKind::Local { id, .. }
                        if self.candidate_width.contains_key(id) =>
                    {
                        if let Some(fw) = expected_float {
                            self.record_float_sink(*id, fw);
                        } else {
                            self.disqualified.insert(*id);
                        }
                    }
                    SemanticExpressionKind::NewObject {
                        object_type,
                        arguments,
                        parameter_types,
                        members,
                        ..
                    } => {
                        let mut param_types: Vec<TypeConstraint> = parameter_types.to_vec();
                        if param_types.is_empty() {
                            if !members.is_empty() {
                                for (i, arg) in arguments.iter().enumerate() {
                                    let member_float = if i < members.len() {
                                        lookup
                                            .find_instance_field_by_name(
                                                object_type,
                                                &members[i].name,
                                                Some(declaring),
                                            )
                                            .and_then(|b| match b.ty {
                                                TypeConstraint::Float { width, .. } => Some(width),
                                                _ => None,
                                            })
                                    } else {
                                        None
                                    };
                                    self.scan_uses(
                                        lookup,
                                        declaring,
                                        &Arc::new(arg.clone()),
                                        member_float,
                                    );
                                }
                                return;
                            }
                            if param_types.is_empty()
                                && let Some(ctors) = &self.constructors
                                && let Some(ctor_params) = ctors.constructor_parameter_types(
                                    object_type,
                                    arguments.len() as i32,
                                )
                            {
                                param_types = ctor_params.to_vec();
                            }
                        }
                        for (i, arg) in arguments.iter().enumerate() {
                            let arg_float = if i < param_types.len() {
                                match &param_types[i] {
                                    TypeConstraint::Float { width, .. } => Some(*width),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            self.scan_uses(lookup, declaring, &Arc::new(arg.clone()), arg_float);
                        }
                    }
                    SemanticExpressionKind::Call {
                        receiver,
                        structure_return,
                        hidden_method_info,
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        if let Some(r) = receiver {
                            self.scan_uses(lookup, declaring, r, None);
                        }
                        if let Some(sret) = structure_return {
                            self.scan_uses(lookup, declaring, sret, None);
                        }
                        if let Some(hm) = hidden_method_info {
                            self.scan_uses(lookup, declaring, hm, None);
                        }
                        for (i, arg) in arguments.iter().enumerate() {
                            let arg_float = if i < parameter_types.len() {
                                match &parameter_types[i] {
                                    TypeConstraint::Float { width, .. } => Some(*width),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            self.scan_uses(lookup, declaring, &Arc::new(arg.clone()), arg_float);
                        }
                    }
                    _ => {
                        for child in SemanticExpressionWalk::children(expr) {
                            self.scan_uses(lookup, declaring, &child, None);
                        }
                    }
                }
            }
        }

        let mut infer = FloatInfer {
            constructors: constructors.clone(),
            ..Default::default()
        };
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                let width: i32 = match &target.ty {
                    TypeConstraint::Integer {
                        width: w,
                        signedness: Signedness::Unknown,
                        ..
                    } if matches!(*w, 32 | 64) => *w,
                    TypeConstraint::Unknown { .. } => match &value.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, access_width, ..
                        } if name.as_ref() == "load.unknown" && matches!(*access_width, 4 | 8) => {
                            access_width * 8
                        }
                        _ => 0,
                    },
                    _ => 0,
                };
                if width == 0 {
                    infer.disqualified.insert(*id);
                    continue;
                }
                if let Some(existing) = infer.candidate_width.get(id)
                    && *existing != width
                {
                    infer.disqualified.insert(*id);
                    continue;
                }
                infer.candidate_width.insert(*id, width);
                let is_load_def = matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown" && matches!(value.ty, TypeConstraint::Integer { width: 32 | 64, signedness: Signedness::Unknown, .. } | TypeConstraint::Unknown { .. }));
                if is_load_def {
                    infer.has_load_def.insert(*id);
                } else if matches!(value.kind, SemanticExpressionKind::Local { .. }) {
                    // 拷贝边稍后检查两端均在候选集内。
                } else if AccessPathFacts::try_integer(value) == Some(0)
                    || matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Default" && arguments.is_empty())
                {
                    // 0 / Default 也是合法浮点值。
                } else {
                    infer.disqualified.insert(*id);
                }
            }
        }
        if infer.has_load_def.is_empty() {
            return IndexMap::new();
        }
        let declaring = method.method.declaring_type.clone();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if infer.candidate_width.contains_key(id)) =>
                    {
                        let SemanticExpressionKind::Local { id: src, .. } = &value.kind else {
                            unreachable!()
                        };
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                            if let TypeConstraint::Float { width: fw, .. } = &target.ty {
                                infer.record_float_sink(*src, *fw);
                            } else if infer
                                .candidate_width
                                .get(&target_id_of(target))
                                .is_some_and(|dw| *dw == infer.candidate_width[src])
                                && !infer.disqualified.contains(&target_id_of(target))
                            {
                                infer
                                    .copy_edges
                                    .entry(*src)
                                    .or_default()
                                    .insert(target_id_of(target));
                            } else {
                                infer.disqualified.insert(*src);
                            }
                        } else {
                            if let TypeConstraint::Float { width: fw, .. } = &target.ty {
                                infer.record_float_sink(*src, *fw);
                            } else {
                                infer.disqualified.insert(*src);
                            }
                            infer.scan_uses(lookup, &declaring, target, None);
                        }
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                            infer.scan_uses(lookup, &declaring, target, None);
                        }
                        let expected = match &target.ty {
                            TypeConstraint::Float { width, .. } => Some(*width),
                            _ => None,
                        };
                        infer.scan_uses(lookup, &declaring, value, expected);
                    }
                    SemanticStatementKind::Return {
                        value: Some(returned),
                    } => {
                        let expected = match &method.return_type {
                            TypeConstraint::Float { width, .. } => Some(*width),
                            _ => None,
                        };
                        infer.scan_uses(lookup, &declaring, returned, expected);
                    }
                    _ => {
                        for root in SemanticExpressionWalk::roots(statement) {
                            infer.scan_uses(lookup, &declaring, &root, None);
                        }
                    }
                }
            }
        }
        // 逆向传播淘汰与浮点汇。
        loop {
            let mut changed = false;
            for (src, dsts) in infer.copy_edges.clone() {
                if infer.disqualified.contains(&src) {
                    continue;
                }
                for dst in dsts {
                    if infer.disqualified.contains(&dst) {
                        infer.disqualified.insert(src);
                        changed = true;
                        break;
                    }
                    if let Some(fw) = infer.direct_float_sink.get(&dst).copied() {
                        if let Some(existing) = infer.direct_float_sink.get(&src)
                            && *existing != fw
                        {
                            infer.disqualified.insert(src);
                            changed = true;
                            break;
                        }
                        if !infer.direct_float_sink.contains_key(&src) {
                            infer.direct_float_sink.insert(src, fw);
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        infer
            .candidate_width
            .iter()
            .filter(|(id, width)| {
                !infer.disqualified.contains(*id)
                    && infer
                        .direct_float_sink
                        .get(*id)
                        .is_some_and(|sink| sink == *width)
            })
            .map(|(k, v)| (*k, *v))
            .collect()
    }

    fn infer_compound_load_value_types(method: &SemanticMethod) -> IndexMap<i32, TypeConstraint> {
        let mut defined_by_load: HashSet<i32> = HashSet::new();
        let mut disqualified: HashSet<i32> = HashSet::new();
        let mut sinks: IndexMap<i32, TypeConstraint> = IndexMap::new();
        fn record_sink(
            sinks: &mut IndexMap<i32, TypeConstraint>,
            disqualified: &mut HashSet<i32>,
            id: i32,
            candidate: TypeConstraint,
        ) {
            if disqualified.contains(&id) {
                return;
            }
            if let Some(existing) = sinks.get(&id) {
                let same = match (existing, &candidate) {
                    (
                        TypeConstraint::ManagedValue { ty: a, .. },
                        TypeConstraint::ManagedValue { ty: b, .. },
                    ) => super::access_path_facts::same_type(Some(a), Some(b)),
                    _ => false,
                };
                if !same {
                    disqualified.insert(id);
                    sinks.shift_remove(&id);
                }
                return;
            }
            sinks.insert(id, candidate);
        }
        fn disqualify_any(
            expr: &Arc<SemanticExpression>,
            defined_by_load: &HashSet<i32>,
            disqualified: &mut HashSet<i32>,
        ) {
            for local in SemanticExpressionWalk::all(Some(expr)) {
                if let SemanticExpressionKind::Local { id, .. } = &local.kind
                    && defined_by_load.contains(id)
                {
                    disqualified.insert(*id);
                }
            }
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if !matches!(target.ty, TypeConstraint::Unknown { .. }) {
                    disqualified.insert(*id);
                } else if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound" | "load.unknown"))
                {
                    defined_by_load.insert(*id);
                } else {
                    disqualified.insert(*id);
                }
            }
        }
        defined_by_load.retain(|id| !disqualified.contains(id));
        if defined_by_load.is_empty() {
            return IndexMap::new();
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if defined_by_load.contains(id)) =>
                    {
                        let SemanticExpressionKind::Local { id: src, .. } = &value.kind else {
                            unreachable!()
                        };
                        if matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
                            record_sink(&mut sinks, &mut disqualified, *src, target.ty.clone());
                        } else {
                            disqualified.insert(*src);
                        }
                        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                            disqualify_any(target, &defined_by_load, &mut disqualified);
                        }
                    }
                    SemanticStatementKind::StoreIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "store.compound" | "store.unknown")
                        && (arguments.len() == 2 || arguments.len() == 3)
                        && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if defined_by_load.contains(id))
                        && (arguments.len() == 2
                            || AccessPathFacts::try_integer(&arguments[2]) == Some(0)) =>
                    {
                        let SemanticExpressionKind::Local { id: src, .. } = &arguments[0].kind
                        else {
                            unreachable!()
                        };
                        if matches!(arguments[1].ty, TypeConstraint::ManagedValue { .. }) {
                            record_sink(
                                &mut sinks,
                                &mut disqualified,
                                *src,
                                arguments[1].ty.clone(),
                            );
                        } else if let TypeConstraint::ManagedByRef { ty: Some(br), .. } =
                            &arguments[1].ty
                        {
                            record_sink(
                                &mut sinks,
                                &mut disqualified,
                                *src,
                                TypeConstraint::ManagedValue {
                                    ty: br.clone(),
                                    evidence: arguments[1].evidence.clone(),
                                },
                            );
                        } else {
                            disqualified.insert(*src);
                        }
                        disqualify_any(
                            &Arc::new(arguments[1].clone()),
                            &defined_by_load,
                            &mut disqualified,
                        );
                    }
                    SemanticStatementKind::Return { value: Some(value) } if matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if defined_by_load.contains(id)) =>
                    {
                        let SemanticExpressionKind::Local { id: src, .. } = &value.kind else {
                            unreachable!()
                        };
                        if matches!(method.return_type, TypeConstraint::ManagedValue { .. }) {
                            record_sink(
                                &mut sinks,
                                &mut disqualified,
                                *src,
                                method.return_type.clone(),
                            );
                        } else {
                            disqualified.insert(*src);
                        }
                    }
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        disqualify_any(value, &defined_by_load, &mut disqualified);
                    }
                    _ => {
                        for root in SemanticExpressionWalk::roots(statement) {
                            disqualify_any(&root, &defined_by_load, &mut disqualified);
                        }
                    }
                }
            }
        }
        for id in &disqualified {
            sinks.shift_remove(id);
        }
        sinks
    }

    pub(crate) fn rewrite_statement_loads(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        count: &Cell<i32>,
        exact_loads: bool,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => {
                let next =
                    Self::rewrite_load_tree(value, evaluator, resolver, count, exact_loads, None);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Expression { value: next },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let next = Self::rewrite_load_tree(
                    condition,
                    evaluator,
                    resolver,
                    count,
                    exact_loads,
                    None,
                );
                if Arc::ptr_eq(&next, condition) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::ConditionalBranch {
                            condition: next,
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } if !*is_rethrow => {
                let next =
                    Self::rewrite_load_tree(value, evaluator, resolver, count, exact_loads, None);
                if Arc::ptr_eq(&next, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: next,
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            _ => {
                let resolver_cell = RefCell::new(resolver);
                let evaluator_cell = RefCell::new(evaluator);
                SemanticExpressionMap::map_statement(statement, &|expression| {
                    let mut ev = evaluator_cell.borrow_mut();
                    let mut rs = resolver_cell.borrow_mut();
                    Self::rewrite_load(
                        &expression,
                        &mut *ev,
                        &mut **rs,
                        count,
                        None,
                        None,
                        None,
                        exact_loads,
                    )
                })
            }
        }
    }

    pub(crate) fn rewrite_load_tree(
        expression: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        count: &Cell<i32>,
        exact_loads: bool,
        expected_target_type: Option<&TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        match &expression.kind {
            SemanticExpressionKind::Call {
                receiver,
                structure_return,
                hidden_method_info,
                arguments,
                parameter_types,
                ..
            } => {
                let new_receiver = receiver.as_ref().map(|r| {
                    Self::rewrite_load_tree(r, evaluator, resolver, count, exact_loads, None)
                });
                let resolved_receiver = match &new_receiver {
                    Some(r) => Some(
                        Self::try_resolve_value_receiver(expression, r, evaluator, resolver)
                            .map(|resolved| {
                                count.set(count.get() + 1);
                                resolved
                            })
                            .unwrap_or_else(|| r.clone()),
                    ),
                    None => None,
                };
                let new_sret = structure_return.as_ref().map(|r| {
                    Self::rewrite_load_tree(r, evaluator, resolver, count, exact_loads, None)
                });
                let new_hidden = hidden_method_info.as_ref().map(|r| {
                    Self::rewrite_load_tree(r, evaluator, resolver, count, exact_loads, None)
                });
                let mut args_changed = false;
                let mut new_args: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
                for (i, arg) in arguments.iter().enumerate() {
                    let expected_arg: Option<TypeConstraint> = if !parameter_types.is_empty()
                        && i < parameter_types.len()
                    {
                        match &parameter_types[i] {
                            TypeConstraint::ManagedValue { .. } => Some(parameter_types[i].clone()),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let arg_arc = Arc::new(arg.clone());
                    let next_arg = Self::rewrite_load_tree(
                        &arg_arc,
                        evaluator,
                        resolver,
                        count,
                        exact_loads,
                        expected_arg.as_ref(),
                    );
                    args_changed |= !Arc::ptr_eq(&next_arg, &arg_arc);
                    new_args.push((*next_arg).clone());
                }
                let unchanged = !args_changed
                    && option_ptr_eq(&resolved_receiver, receiver)
                    && option_ptr_eq(&new_sret, structure_return)
                    && option_ptr_eq(&new_hidden, hidden_method_info);
                let rebuilt = if unchanged {
                    expression.clone()
                } else {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::Call {
                        receiver: r,
                        arguments: a,
                        structure_return: s,
                        hidden_method_info: h,
                        ..
                    } = &mut kind
                    {
                        *r = resolved_receiver;
                        *a = Arc::from(new_args);
                        *s = new_sret;
                        *h = new_hidden;
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                };
                Self::rewrite_load(
                    &rebuilt,
                    evaluator,
                    resolver,
                    count,
                    None,
                    expected_target_type,
                    None,
                    exact_loads,
                )
            }
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                ..
            } => {
                let mut args_changed = false;
                let mut new_args: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
                for (i, arg) in arguments.iter().enumerate() {
                    let expected_arg: Option<TypeConstraint> = if !parameter_types.is_empty()
                        && i < parameter_types.len()
                    {
                        match &parameter_types[i] {
                            TypeConstraint::ManagedValue { .. } => Some(parameter_types[i].clone()),
                            _ => None,
                        }
                    } else {
                        None
                    };
                    let arg_arc = Arc::new(arg.clone());
                    let next_arg = Self::rewrite_load_tree(
                        &arg_arc,
                        evaluator,
                        resolver,
                        count,
                        exact_loads,
                        expected_arg.as_ref(),
                    );
                    args_changed |= !Arc::ptr_eq(&next_arg, &arg_arc);
                    new_args.push((*next_arg).clone());
                }
                let rebuilt = if args_changed {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::NewObject { arguments: a, .. } = &mut kind {
                        *a = Arc::from(new_args);
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                } else {
                    expression.clone()
                };
                Self::rewrite_load(
                    &rebuilt,
                    evaluator,
                    resolver,
                    count,
                    None,
                    expected_target_type,
                    None,
                    exact_loads,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. }
                if expected_target_type.is_some() =>
            {
                let mut args_changed = false;
                let mut new_args: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
                for arg in arguments.iter() {
                    let arg_arc = Arc::new(arg.clone());
                    let next_arg = Self::rewrite_load_tree(
                        &arg_arc,
                        evaluator,
                        resolver,
                        count,
                        exact_loads,
                        None,
                    );
                    args_changed |= !Arc::ptr_eq(&next_arg, &arg_arc);
                    new_args.push((*next_arg).clone());
                }
                let rebuilt = if args_changed {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind
                    {
                        *a = Arc::from(new_args);
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                } else {
                    expression.clone()
                };
                Self::rewrite_load(
                    &rebuilt,
                    evaluator,
                    resolver,
                    count,
                    None,
                    expected_target_type,
                    None,
                    exact_loads,
                )
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left =
                    Self::rewrite_load_tree(left, evaluator, resolver, count, exact_loads, None);
                let new_right =
                    Self::rewrite_load_tree(right, evaluator, resolver, count, exact_loads, None);
                let rebuilt = if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                    expression.clone()
                } else {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::Binary {
                        left: l, right: r, ..
                    } = &mut kind
                    {
                        *l = new_left;
                        *r = new_right;
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                };
                Self::rewrite_load(
                    &rebuilt,
                    evaluator,
                    resolver,
                    count,
                    None,
                    expected_target_type,
                    None,
                    exact_loads,
                )
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let new_operand =
                    Self::rewrite_load_tree(operand, evaluator, resolver, count, exact_loads, None);
                let rebuilt = if Arc::ptr_eq(&new_operand, operand) {
                    expression.clone()
                } else {
                    let mut kind = expression.kind.clone();
                    if let SemanticExpressionKind::Unary { operand: o, .. } = &mut kind {
                        *o = new_operand;
                    }
                    Arc::new(SemanticExpression {
                        kind,
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    })
                };
                Self::rewrite_load(
                    &rebuilt,
                    evaluator,
                    resolver,
                    count,
                    None,
                    expected_target_type,
                    None,
                    exact_loads,
                )
            }
            _ => {
                let resolver_cell = RefCell::new(resolver);
                let evaluator_cell = RefCell::new(evaluator);
                SemanticExpressionMap::map(expression.clone(), &|node| {
                    let mut ev = evaluator_cell.borrow_mut();
                    let mut rs = resolver_cell.borrow_mut();
                    Self::rewrite_load(
                        &node,
                        &mut *ev,
                        &mut **rs,
                        count,
                        None,
                        None,
                        None,
                        exact_loads,
                    )
                })
            }
        }
    }

    pub(crate) fn rewrite_assign_value(
        value: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        count: &Cell<i32>,
        expected_compound_type: Option<&TypeConstraint>,
        assign_target_type: Option<&TypeConstraint>,
        expected_float_bits: Option<i32>,
        exact_loads: bool,
    ) -> Arc<SemanticExpression> {
        // 先改写子表达式，再对顶层结点带期望值类型调用 RewriteLoad。
        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind {
            let new_args: Vec<SemanticExpression> = arguments
                .iter()
                .map(|arg| {
                    let arg_arc = Arc::new(arg.clone());
                    (*Self::rewrite_load_tree(
                        &arg_arc,
                        evaluator,
                        resolver,
                        count,
                        exact_loads,
                        None,
                    ))
                    .clone()
                })
                .collect();
            let mut kind = value.kind.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments: a, .. } = &mut kind {
                *a = Arc::from(new_args);
            }
            let rebuilt = Arc::new(SemanticExpression {
                kind,
                ty: value.ty.clone(),
                evidence: value.evidence.clone(),
            });
            return Self::rewrite_load(
                &rebuilt,
                evaluator,
                resolver,
                count,
                expected_compound_type,
                assign_target_type,
                expected_float_bits,
                exact_loads,
            );
        }
        Self::rewrite_load_tree(
            value,
            evaluator,
            resolver,
            count,
            exact_loads,
            assign_target_type,
        )
    }

    pub(crate) fn rewrite_load(
        expression: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        count: &Cell<i32>,
        expected_compound_type: Option<&TypeConstraint>,
        assign_target_type: Option<&TypeConstraint>,
        expected_float_bits: Option<i32>,
        exact_loads: bool,
    ) -> Arc<SemanticExpression> {
        if let Some(selected) = Self::try_select_load(expression, evaluator, resolver) {
            count.set(count.get() + 1);
            return selected;
        }
        if let Some(aggregate) =
            Self::try_aggregate_load(expression, evaluator, resolver, assign_target_type)
        {
            count.set(count.get() + 1);
            return aggregate;
        }
        if !exact_loads
            && let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && operator.as_ref() == "truncate"
            && matches!(&operand.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.register_lane" | "load.compound_part"))
            && let Some(kept) = resolver
                .slot_width(&expression.ty)
                .filter(|w| matches!(*w, 1 | 2 | 4))
            && let Some(narrow_field) = Self::try_lane_read(
                operand,
                evaluator,
                resolver,
                Some((kept, expression.ty.clone())),
                None,
            )
        {
            count.set(count.get() + 1);
            return narrow_field;
        }
        if !exact_loads
            && let Some(lane_field) =
                Self::try_lane_read(expression, evaluator, resolver, None, assign_target_type)
        {
            count.set(count.get() + 1);
            return lane_field;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &expression.kind
            && name.as_ref() == "load.compound"
        {
            let (compound_address, _) = Self::load_address(expression, evaluator);
            if let Some(compound_address) = compound_address {
                let width = if *access_width > 0 { *access_width } else { 16 };
                let load_type = if matches!(expression.ty, TypeConstraint::Unknown { .. })
                    && expected_compound_type.is_some()
                {
                    expected_compound_type.unwrap().clone()
                } else {
                    expression.ty.clone()
                };
                if let Some(unaligned) = Self::try_byte_array_unaligned_load(
                    &compound_address,
                    width,
                    &load_type,
                    &expression.evidence,
                    resolver,
                ) {
                    count.set(count.get() + 1);
                    return unaligned;
                }
            }
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        if name.as_ref() != "load.unknown" {
            return expression.clone();
        }
        let (address, _) = Self::load_address(expression, evaluator);
        let Some(address) = address else {
            return expression.clone();
        };
        if matches!(*access_width, 2 | 4)
            && !matches!(
                expression.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Signed,
                    ..
                }
            )
            && let Some(merged) = resolver.resolve_merged_bytes(
                &address,
                *access_width,
                &expression.ty,
                &expression.evidence,
            )
        {
            count.set(count.get() + 1);
            return merged;
        }
        let mut lvalue = Self::resolve_sized(
            resolver,
            &address,
            &expression.ty,
            &expression.evidence,
            *access_width,
            exact_loads,
        );
        if lvalue.is_none() && matches!(expected_float_bits, Some(32) | Some(64)) {
            let bits = expected_float_bits.unwrap();
            let float_access = TypeConstraint::Float {
                width: bits,
                evidence: expression.evidence.clone(),
            };
            if let Some(float_lvalue) = Self::resolve_sized(
                resolver,
                &address,
                &float_access,
                &expression.evidence,
                *access_width,
                exact_loads,
            ) && matches!(&float_lvalue.ty, TypeConstraint::Float { width: w, .. } if *w == bits)
            {
                lvalue = Some(float_lvalue);
            }
        }
        let Some(mut lvalue) = lvalue else {
            if let Some(interior) = resolver.resolve_field_interior(
                &address,
                *access_width,
                &expression.ty,
                &expression.evidence,
            ) {
                count.set(count.get() + 1);
                return interior;
            }
            if let Some(unaligned) = Self::try_byte_array_unaligned_load(
                &address,
                *access_width,
                &expression.ty,
                &expression.evidence,
                resolver,
            ) {
                count.set(count.get() + 1);
                return unaligned;
            }
            return expression.clone();
        };
        if *access_width >= 2
            && matches!(
                &lvalue.kind,
                SemanticExpressionKind::Field {
                    is_static: false,
                    ..
                }
            )
            && super::wide_access_evidence::WideAccessEvidence::read(&lvalue.evidence).is_none()
            && let Some(field_bytes) = resolver.slot_width(&lvalue.ty)
            && field_bytes > 0
            && field_bytes < *access_width
        {
            let mut tagged = (*lvalue).clone();
            tagged.evidence = super::wide_access_evidence::WideAccessEvidence::tag(
                &lvalue.evidence,
                *access_width,
                Self::wide_field_offset(&lvalue, address.offset, resolver),
            );
            lvalue = Arc::new(tagged);
        }
        count.set(count.get() + 1);
        lvalue
    }

    pub(crate) fn rewrite_store(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
        count: &Cell<i32>,
    ) -> SemanticStatement {
        if let Some(whole) = Self::try_two_lane_value_store(statement, evaluator, resolver) {
            count.set(count.get() + 1);
            return whole;
        }
        if matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if name.as_ref() == "store.compound")
            && let Some(unaligned_write) =
                Self::try_byte_array_compound_store(statement, evaluator, resolver)
        {
            count.set(count.get() + 1);
            return unaligned_write;
        }
        let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
        else {
            return statement.clone();
        };
        if name.as_ref() != "store.unknown" {
            return statement.clone();
        }
        let Some((value, address)) = Self::store_address(statement, evaluator) else {
            return statement.clone();
        };
        let store_evidence = statement.evidence.clone();
        let Some(lvalue) = Self::resolve_sized(
            resolver,
            &address,
            &Self::store_access(&value),
            &store_evidence,
            *access_width,
            true,
        ) else {
            // Clang 经通用寄存器搬运浮点槽：按位重解释回同宽浮点类型后落到浮点槽时还原。
            if let SemanticExpressionKind::Unary { operator, operand } = &value.kind
                && operator.as_ref() == "bit_cast"
                && let TypeConstraint::Float {
                    width: float_bits, ..
                } = &operand.ty
                && (*access_width == 0 || *access_width * 8 == *float_bits)
                && let Some(float_lvalue) = Self::resolve_sized(
                    resolver,
                    &address,
                    &operand.ty,
                    &store_evidence,
                    *access_width,
                    true,
                )
                && matches!(&float_lvalue.ty, TypeConstraint::Float { width: slot_bits, .. } if slot_bits == float_bits)
                && !AccessPathResolver::is_read_only_runtime_member(&float_lvalue)
            {
                count.set(count.get() + 1);
                return SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: float_lvalue,
                        value: operand.clone(),
                    },
                    evidence: store_evidence,
                };
            }
            if let Some(unaligned_write) = Self::try_byte_array_unaligned_store(
                &address,
                &value,
                *access_width,
                &store_evidence,
                resolver,
            ) {
                count.set(count.get() + 1);
                return unaligned_write;
            }
            return statement.clone();
        };
        if AccessPathResolver::is_read_only_runtime_member(&lvalue) {
            return statement.clone();
        }
        count.set(count.get() + 1);
        let retargeted = Self::retarget(&value, &lvalue.ty);
        SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: lvalue,
                value: retargeted,
            },
            evidence: store_evidence,
        }
    }

    fn resolve_byte_array_element(
        address: &LinearAddress,
        resolver: &mut AccessPathResolver,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let base = address.base.as_ref()?;
        if !ManagedArrayType::is_single_dimensional(&base.ty) {
            return None;
        }
        let parsed = ManagedArrayType::try_element(&base.ty)?;
        if !matches!(
            parsed,
            TypeConstraint::Integer {
                width: 8,
                signedness: Signedness::Unsigned,
                ..
            }
        ) {
            return None;
        }
        let byte_access = int_ty_local(8, Signedness::Unsigned, evidence);
        let resolved = resolver.resolve(address, &byte_access, evidence)?;
        if matches!(
            &resolved.kind,
            SemanticExpressionKind::ArrayElement { second: None, .. }
        ) {
            Some(resolved)
        } else {
            None
        }
    }

    fn unaligned_type_for(
        ty: &TypeConstraint,
        width: i32,
        resolver: &AccessPathResolver,
        evidence: &EvidenceSet,
    ) -> Option<(TypeKey, TypeConstraint)> {
        let width = if width <= 0 {
            resolver.slot_width(ty).unwrap_or(0)
        } else {
            width
        };
        if !matches!(width, 2 | 4 | 8 | 16) {
            return None;
        }
        match ty {
            TypeConstraint::Float { width: 32, .. } if width == 4 => Some((
                TypeKey::new("mscorlib.dll", "System", "Single"),
                TypeConstraint::Float {
                    width: 32,
                    evidence: evidence.clone(),
                },
            )),
            TypeConstraint::Float { width: 64, .. } if width == 8 => Some((
                TypeKey::new("mscorlib.dll", "System", "Double"),
                TypeConstraint::Float {
                    width: 64,
                    evidence: evidence.clone(),
                },
            )),
            TypeConstraint::ManagedValue { ty: value_key, .. }
                if resolver.value_size(value_key) == Some(width) =>
            {
                Some((
                    value_key.clone(),
                    TypeConstraint::ManagedValue {
                        ty: value_key.clone(),
                        evidence: evidence.clone(),
                    },
                ))
            }
            TypeConstraint::Enum {
                ty: enum_key,
                underlying,
                ..
            } if matches!(&**underlying, TypeConstraint::Integer { width: bits, .. } if *bits == width * 8) => {
                Some((enum_key.clone(), ty.clone()))
            }
            TypeConstraint::Integer {
                width: bits,
                signedness,
                is_character,
                ..
            } if *bits >= width * 8 => {
                let effective_is_char = *is_character && width == 2;
                let name = match (width, signedness, effective_is_char) {
                    (2, _, true) => Some("Char"),
                    (2, Signedness::Unsigned, _) => Some("UInt16"),
                    (2, _, _) => Some("Int16"),
                    (4, Signedness::Unsigned, _) => Some("UInt32"),
                    (4, _, _) => Some("Int32"),
                    (8, Signedness::Unsigned, _) => Some("UInt64"),
                    (8, _, _) => Some("Int64"),
                    _ => None,
                }?;
                let narrowed = if *bits == width * 8 {
                    ty.clone()
                } else {
                    TypeConstraint::Integer {
                        width: width * 8,
                        signedness: if *signedness == Signedness::Unsigned {
                            Signedness::Unsigned
                        } else {
                            Signedness::Signed
                        },
                        evidence: evidence.clone(),
                        is_character: effective_is_char,
                        is_zero_literal: false,
                    }
                };
                Some((TypeKey::new("mscorlib.dll", "System", name), narrowed))
            }
            _ => {
                let name = match width {
                    2 => Some("Int16"),
                    4 => Some("Int32"),
                    8 => Some("Int64"),
                    _ => None,
                }?;
                Some((
                    TypeKey::new("mscorlib.dll", "System", name),
                    int_ty_local(width * 8, Signedness::Signed, evidence),
                ))
            }
        }
    }

    fn try_byte_array_unaligned_load(
        address: &LinearAddress,
        width: i32,
        load_type: &TypeConstraint,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
    ) -> Option<Arc<SemanticExpression>> {
        if !matches!(width, 2 | 4 | 8 | 16) {
            return None;
        }
        let (type_key, result_type) =
            Self::unaligned_type_for(load_type, width, resolver, evidence)?;
        let element = Self::resolve_byte_array_element(address, resolver, evidence)?;
        Some(make_unsafe_call(
            "ReadUnaligned",
            type_key,
            vec![(*element).clone()],
            vec![TypeConstraint::ManagedByRef {
                ty: Some(TypeKey::new("mscorlib.dll", "System", "Byte")),
                evidence: evidence.clone(),
                direction: khymics_core::ir::ByRefDirection::Ref,
                erased_reference: false,
            }],
            result_type,
            evidence,
        ))
    }

    fn try_byte_array_unaligned_store(
        address: &LinearAddress,
        value: &Arc<SemanticExpression>,
        width: i32,
        evidence: &EvidenceSet,
        resolver: &mut AccessPathResolver,
    ) -> Option<SemanticStatement> {
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() != "Default")
            || matches!(value.kind, SemanticExpressionKind::Unknown { .. })
        {
            return None;
        }
        let effective_width = if width > 0 {
            width
        } else {
            resolver.slot_width(&value.ty).unwrap_or(0)
        };
        if !matches!(effective_width, 2 | 4 | 8 | 16) {
            return None;
        }
        let (type_key, value_type) =
            Self::unaligned_type_for(&value.ty, effective_width, resolver, evidence)?;
        let element = Self::resolve_byte_array_element(address, resolver, evidence)?;
        let mut argument = value.clone();
        if let Some(raw) = AccessPathFacts::try_integer(value)
            && let TypeConstraint::Integer {
                width: nw,
                signedness,
                is_character,
                ..
            } = &value_type
            && *nw < 64
        {
            let narrowed_value = match (*nw, signedness, *is_character) {
                (16, _, true) => khymics_core::ir::ConstValue::Char(
                    char::from_u32(raw as u16 as u32).unwrap_or('\0'),
                ),
                (16, Signedness::Unsigned, _) => khymics_core::ir::ConstValue::U16(raw as u16),
                (16, _, _) => khymics_core::ir::ConstValue::I16(raw as i16),
                (32, Signedness::Unsigned, _) => khymics_core::ir::ConstValue::U32(raw as u32),
                (32, _, _) => khymics_core::ir::ConstValue::I32(raw as i32),
                _ => khymics_core::ir::ConstValue::I64(raw),
            };
            argument = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: narrowed_value,
                    written_to_register: false,
                },
                ty: value_type.clone(),
                evidence: value.evidence.clone(),
            });
        }
        let call = make_unsafe_call(
            "WriteUnaligned",
            type_key,
            vec![(*element).clone(), (*argument).clone()],
            vec![
                TypeConstraint::ManagedByRef {
                    ty: Some(TypeKey::new("mscorlib.dll", "System", "Byte")),
                    evidence: evidence.clone(),
                    direction: khymics_core::ir::ByRefDirection::Ref,
                    erased_reference: false,
                },
                value_type,
            ],
            TypeConstraint::ManagedValue {
                ty: TypeKey::new("mscorlib.dll", "System", "Void"),
                evidence: evidence.clone(),
            },
            evidence,
        );
        Some(SemanticStatement {
            kind: SemanticStatementKind::Expression { value: call },
            evidence: evidence.clone(),
        })
    }

    fn try_byte_array_compound_store(
        statement: &SemanticStatement,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        let (value, target, offset): (Arc<SemanticExpression>, Arc<SemanticExpression>, i64) =
            match arguments.len() {
                2 => (
                    Arc::new(arguments[0].clone()),
                    Arc::new(arguments[1].clone()),
                    0,
                ),
                3 => {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments: lane_args,
                        ..
                    } = &arguments[1].kind
                        && name.as_ref() == "load.register_lane"
                        && lane_args.len() == 2
                        && AccessPathFacts::same_value(
                            &Arc::new(arguments[0].clone()),
                            &Arc::new(lane_args[0].clone()),
                        )
                        && AccessPathFacts::try_integer(&lane_args[1]) == Some(1)
                    {
                        (
                            Arc::new(arguments[0].clone()),
                            Arc::new(arguments[2].clone()),
                            0,
                        )
                    } else if let Some(disp) = AccessPathFacts::try_integer(&arguments[2]) {
                        (
                            Arc::new(arguments[0].clone()),
                            Arc::new(arguments[1].clone()),
                            disp,
                        )
                    } else {
                        return None;
                    }
                }
                4 => {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments: lane_args,
                        ..
                    } = &arguments[1].kind
                    else {
                        return None;
                    };
                    if name.as_ref() != "load.register_lane"
                        || lane_args.len() != 2
                        || !AccessPathFacts::same_value(
                            &Arc::new(arguments[0].clone()),
                            &Arc::new(lane_args[0].clone()),
                        )
                        || AccessPathFacts::try_integer(&lane_args[1]) != Some(1)
                    {
                        return None;
                    }
                    let disp = AccessPathFacts::try_integer(&arguments[3])?;
                    (
                        Arc::new(arguments[0].clone()),
                        Arc::new(arguments[2].clone()),
                        disp,
                    )
                }
                _ => return None,
            };
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &value.ty else {
            return None;
        };
        let size = resolver.value_size(value_type)?;
        if !matches!(size, 8 | 16) {
            return None;
        }
        let (address, _) = evaluator.evaluate_with_displacement(&target, offset);
        let address = address?;
        Self::try_byte_array_unaligned_store(&address, &value, size, &statement.evidence, resolver)
    }

    fn try_resolve_value_receiver(
        call: &Arc<SemanticExpression>,
        receiver: &Arc<SemanticExpression>,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Call {
            method: Some(target),
            ..
        } = &call.kind
        else {
            return None;
        };
        if matches!(
            receiver.kind,
            SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::Constant { .. }
        ) {
            return None;
        }
        let expected = Self::expected_value_receiver_constraint(
            &target.declaring_type,
            resolver,
            &receiver.evidence,
        )?;
        let (address, _) = evaluator.evaluate(receiver);
        let address = address?;
        if address.base.is_none() || address.runtime_descriptor_only {
            return None;
        }
        if address.offset == 0 && address.terms.is_empty() {
            return None;
        }
        let prev_aggregate = resolver.aggregate;
        let prev_bytes = resolver.access_bytes;
        let prev_exact = resolver.exact_width;
        resolver.aggregate = false;
        resolver.access_bytes = 0;
        resolver.exact_width = false;
        let resolved = resolver.resolve(&address, &expected, &receiver.evidence);
        resolver.aggregate = prev_aggregate;
        resolver.access_bytes = prev_bytes;
        resolver.exact_width = prev_exact;
        let resolved = resolved?;
        if matches!(
            resolved.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        ) && Self::matches_value_receiver_type(
            &resolved.ty,
            &target.declaring_type,
            &expected,
            resolver,
        ) {
            Some(resolved)
        } else {
            None
        }
    }

    fn expected_value_receiver_constraint(
        declaring_type: &TypeKey,
        resolver: &AccessPathResolver,
        evidence: &EvidenceSet,
    ) -> Option<TypeConstraint> {
        if declaring_type.namespace.as_ref() == "System" {
            let prim = |name: &str| -> Option<TypeConstraint> {
                Some(match name {
                    "Boolean" => int_ty_local(1, Signedness::Unsigned, evidence),
                    "SByte" => int_ty_local(8, Signedness::Signed, evidence),
                    "Byte" => int_ty_local(8, Signedness::Unsigned, evidence),
                    "Int16" => int_ty_local(16, Signedness::Signed, evidence),
                    "UInt16" => int_ty_local(16, Signedness::Unsigned, evidence),
                    "Char" => TypeConstraint::Integer {
                        width: 16,
                        signedness: Signedness::Unsigned,
                        evidence: evidence.clone(),
                        is_character: true,
                        is_zero_literal: false,
                    },
                    "Int32" => int_ty_local(32, Signedness::Signed, evidence),
                    "UInt32" => int_ty_local(32, Signedness::Unsigned, evidence),
                    "Int64" => int_ty_local(64, Signedness::Signed, evidence),
                    "UInt64" => int_ty_local(64, Signedness::Unsigned, evidence),
                    "Single" => TypeConstraint::Float {
                        width: 32,
                        evidence: evidence.clone(),
                    },
                    "Double" => TypeConstraint::Float {
                        width: 64,
                        evidence: evidence.clone(),
                    },
                    "Enum" => TypeConstraint::unknown(evidence.clone()),
                    _ => return None,
                })
            };
            if let Some(t) = prim(&declaring_type.name) {
                return Some(t);
            }
        }
        if resolver
            .lookup
            .is_value_type(declaring_type, resolver.context.as_ref())
            == Some(true)
        {
            Some(TypeConstraint::ManagedValue {
                ty: declaring_type.clone(),
                evidence: evidence.clone(),
            })
        } else {
            None
        }
    }

    fn matches_value_receiver_type(
        resolved_type: &TypeConstraint,
        declaring_type: &TypeKey,
        expected: &TypeConstraint,
        resolver: &AccessPathResolver,
    ) -> bool {
        match expected {
            TypeConstraint::Unknown { .. } => {
                matches!(resolved_type, TypeConstraint::Enum { .. })
                    || (matches!(resolved_type, TypeConstraint::ManagedValue { ty: enum_key, .. }
                        if resolver.lookup.find_instance_field_by_name(enum_key, "value__", resolver.context.as_ref()).is_some()))
            }
            TypeConstraint::ManagedValue { .. } => {
                (matches!(resolved_type, TypeConstraint::ManagedValue { ty: found, .. } if super::access_path_facts::same_type(Some(found), Some(declaring_type))))
                    || (matches!(resolved_type, TypeConstraint::Enum { ty: enum_found, .. } if super::access_path_facts::same_type(Some(enum_found), Some(declaring_type))))
            }
            TypeConstraint::Integer {
                width: ew,
                signedness: es,
                is_character: ec,
                ..
            } => {
                matches!(resolved_type, TypeConstraint::Integer { width, signedness, is_character, .. } if width == ew && is_character == ec && (signedness == es || *signedness == Signedness::Unknown || *es == Signedness::Unknown))
            }
            TypeConstraint::Float { width: ew, .. } => {
                matches!(resolved_type, TypeConstraint::Float { width, .. } if width == ew)
            }
            _ => false,
        }
    }
}

fn int_ty_local(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
    TypeConstraint::Integer {
        width,
        signedness,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    }
}

fn option_ptr_eq(a: &Option<Arc<SemanticExpression>>, b: &Option<Arc<SemanticExpression>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => Arc::ptr_eq(x, y),
        _ => false,
    }
}

fn target_id_of(target: &Arc<SemanticExpression>) -> i32 {
    match &target.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

fn make_unsafe_call(
    suffix: &str,
    type_key: TypeKey,
    arguments: Vec<SemanticExpression>,
    parameter_types: Vec<TypeConstraint>,
    ty: TypeConstraint,
    evidence: &EvidenceSet,
) -> Arc<SemanticExpression> {
    let unsafe_key = TypeKey::new("mscorlib.dll", "System.Runtime.CompilerServices", "Unsafe");
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: Some(
                MethodKey::new(unsafe_key, format!("Unsafe.{suffix}"))
                    .with_generic_arity(1)
                    .with_generic_arguments(Arc::from(vec![type_key])),
            ),
            display_name: Arc::from(format!("Unsafe.{suffix}")),
            receiver: None,
            arguments: Arc::from(arguments),
            dispatch: khymics_core::ir::CallDispatch::Direct,
            parameter_types: Arc::from(parameter_types),
            structure_return: None,
            inlined_accessor: khymics_core::ir::InlinedAccessorKind::None,
            inlined_field: None,
            hidden_method_info: None,
            runtime_method_stack_offset: None,
            generic_arguments_proven: true,
            instance_value_return: None,
            usage_instance: None,
            receiver_read: None,
            limited_argument: None,
            is_fully_shared_callee: false,
            shared_generic_pointer_param_mask: 0,
        },
        ty,
        evidence: evidence.clone(),
    })
}

fn created_new_method(a: &SemanticMethod, b: &SemanticMethod) -> bool {
    // NOTE(port): C# 以引用相等判断（`split_lane_reads` 无变化时返回原对象）；
    // Rust 值语义下以 blocks 结构相等近似（split 未改写任何语句时块逐一相等）。
    a.blocks == b.blocks
}

// C# partial surface kept for sibling partials; currently unwired.
#[allow(dead_code)]
pub(crate) fn wrap_lookup(lookup: Arc<dyn IInstanceFieldLookup>) -> Arc<dyn IInstanceFieldLookup> {
    lookup
}

// 供兄弟 partial 引用的集合别名（C# `IReadOnlySet<int>` / `HashSet<int>`）。
#[allow(dead_code)]
pub(crate) type IntSet = HashSet<i32>;
#[allow(dead_code)]
pub(crate) type LocalDefs = IndexMap<i32, Arc<SemanticExpression>>;
