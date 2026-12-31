//! Port of `Khymics.Decompiler/Semantics/UnknownLoadFolding.cs` (2281 lines).
//!
//! 把 `load.unknown(obj, offset)` / `load.compound(obj, offset)` 收成字段读或数组元素读。
//! 运行时结构与静态存储归 `RuntimeStructureQueries`/`StaticStorageFolding`，单趟宿主分析归
//! `LoadMethodAnalysis`（`load_owner_analysis.rs`，已落地）。
//!
//! 编排已按 C# `Apply` 落地并接线已落地成员（`RegisterLanes::keep_lane_prefix_reads`、
//! `SemanticDefinitions::{collect, add_missing}`、`LoadMethodAnalysis::analyze`、
//! `InstanceOffsetFields::boxed_stack_locals`、`SemanticValueStability`、
//! `DeadLocalElimination::drop_unused_pure_loads`、`StorageAliasFolding::apply`）；
//! `EnforceWideReadInvariants`、`ProjectLeadingFieldOnValueMismatch`、`CollectScalarUseTypes`、
//! `AddressChainReceiver`/`TryAddressField`/`TryAddress` 链已落地。
//! 核心改写 `Rewrite` 家族（C# 512–1047 语句/表达式改写、1088–1458 `TryField`、
//! 1460–1720 窄化/宽读守卫、1922–2020 `TryArrayElementAccess`、2172–2198
//! `TrySplatComponent`）已逐行移植并接入主循环。
//! `StaticStorageFolding::{fold_string_slot_derefs, fold_bare_static_storage_values}`
//! 已在 `static_storage_folding.rs` 落地并接线（lead，2026-12-13）；裸值折叠的
//! statics 面待管道装配把双 trait 适配器分开传后即活（见 apply 内 NOTE）。
//! F2 并行落地的 `ArrayAddressing::{add_uniform_addresses, collect_byte_cursors,
//! add_outer_cursors, try_slot, try_rectangular_slot, try_indexed_vector,
//! last_dimension_element}` 以 spec 名调用（见各调用点 NOTE 与报告中的假定签名）。
//! `try_slot` 返回元组 `(array, index, field_offset, element_type)`，与
//! `value_type_copy_folding.rs` 本地 `try_slot` 同形；游标表用
//! `runtime_structure_queries::ArrayByteCursor`（`try_scalar_cursor_element` 的入参类型）。
//! NOTE(port): `IValueTypePartLookup` 在 Rust 侧不可由 `dyn IInstanceFieldLookup`
//! 向下转型取得；`TryNarrowFieldLoad`/`ProjectLeadingFloatComponent` 按
//! `instance_offset_fields.rs` 家族惯例以 `value_type_instance_fields` 的布局下标
//! 代替 `FindInstanceFieldByLayoutIndex`（真实适配器同实现两 trait，结果一致）。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
};

use super::array_addressing::ArrayAddressing;
use super::dead_local_elimination::DeadLocalElimination;
use super::frame_addresses::FrameAddresses;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::frame_slot_promotion::FrameSlotPromotion;
use super::instance_offset_fields::InstanceOffsetFields;
use super::load_owner_analysis::{LoadMethodAnalysis, LoadOwnerAnalysis};
use super::register_lanes::RegisterLanes;
use super::runtime_structure_queries::RuntimeStructureQueries;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{
    IInstanceFieldLookup, IUsageAddressLookup, IValueTypePartLookup, InstanceFieldBinding,
    is_primitive_value_type,
};
use super::semantic_value_stability::SemanticValueStability;
use super::storage_alias_folding::StorageAliasFolding;
use super::unknown_memory_proof::UnknownMemoryProof;
use super::value_image_decoding::ValueImageDecoding;
use super::wide_access_evidence::WideAccessEvidence;
use crate::analysis::origins::OriginScope;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{ConstValue, Signedness, TypeConstraint, TypeConstraintShape};
use khymics_core::model::{FieldKey, TypeKey};

pub struct UnknownLoadFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct UnknownLoadFolding;

const MAX_FIELD_FOLD_DEPTH: i32 = 24;

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

/// 本块语句能读到的局部（沿全局定义传递闭包）：稳定定义快照只建这些键。
fn stable_candidate_ids(
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    statements: &[SemanticStatement],
) -> Vec<i32> {
    let mut reachable: IndexSet<i32> = IndexSet::new();
    let mut pending: Vec<i32> = Vec::new();
    for statement in statements {
        for node in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && reachable.insert(*id)
            {
                pending.push(*id);
            }
        }
    }
    while let Some(id) = pending.pop() {
        if let Some(definition) = definitions.get(&id) {
            for node in SemanticExpressionWalk::all(Some(definition)) {
                if let SemanticExpressionKind::Local { id: nested, .. } = &node.kind
                    && reachable.insert(*nested)
                {
                    pending.push(*nested);
                }
            }
        }
    }
    reachable.into_iter().collect()
}

impl UnknownLoadFolding {
    /// C# `Apply`（UnknownLoadFolding.cs 27–36 行）：先跑核心改写，再把这一趟里从地址运算
    /// 收成字段的地址局部按来源引擎证实为字段别名（`StorageAliasFolding.ApplyInteriorAliases`）。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
        reaching: Option<&Definitions>,
        usages: Option<&dyn IUsageAddressLookup>,
    ) -> UnknownLoadFoldingResult {
        let inner = Self::apply_inner(method, lookup, reaching, usages);
        let UnknownLoadFoldingResult {
            method: inner_method,
            folded: inner_folded,
        } = inner;
        let (aliased, aliased_folded) = StorageAliasFolding::apply_interior_aliases(inner_method);
        UnknownLoadFoldingResult {
            method: aliased,
            folded: inner_folded + aliased_folded,
        }
    }

    fn apply_inner(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
        reaching: Option<&Definitions>,
        usages: Option<&dyn IUsageAddressLookup>,
    ) -> UnknownLoadFoldingResult {
        let Some(lookup) = lookup else {
            return UnknownLoadFoldingResult { method, folded: 0 };
        };
        let original_method = method.clone();
        let _ = MAX_FIELD_FOLD_DEPTH;

        // C# 59：先收字串字面量槽解引用。
        let mut folded = 0i32;
        let method = super::static_storage_folding::StaticStorageFolding::fold_string_slot_derefs(
            &method,
            &mut folded,
        );
        let (method, lane_folded) =
            RegisterLanes::keep_lane_prefix_reads(method, Arc::clone(&lookup));
        folded += lane_folded;

        let mut definitions = SemanticDefinitions::collect(&method);
        super::writeback_folding::remember_field_addresses(&method, &mut definitions);
        SemanticDefinitions::add_missing(&mut definitions, reaching);
        // NOTE(port): F2 并行落地 `ArrayAddressing::add_uniform_addresses`（C# ArrayAddressing.cs:3477
        // `AddUniformAddresses(method, definitions)`，in-place 扩登记「地址恒定的局部」）。
        // 签名假定：`pub fn add_uniform_addresses(&SemanticMethod, &mut IndexMap<i32, Arc<SemanticExpression>>)`。
        super::array_addressing::ArrayAddressing::add_uniform_addresses(&method, &mut definitions);

        // C# 还传 `lookup as IStaticFieldLookup`；Rust 经 `static_fields_lookup()` 取同一适配器的静态面。
        let mut analysis = LoadMethodAnalysis::analyze(
            &method,
            &definitions,
            reaching,
            &*lookup,
            lookup.static_fields_lookup(),
        );
        let scalar_use_types = Self::collect_scalar_use_types(&method, &*lookup);
        // C# 70-71：地址落在结构体字段内时，`AddressBases` 只保留「`+k` 解成非整颗值类型字段」的局部。
        {
            let context = &method.method.declaring_type;
            let equivalent = analysis.equivalent_load_owners.clone();
            analysis.address_bases.retain(|id| {
                definitions.get(id).is_some_and(|defined| {
                    Self::try_address_field(
                        defined,
                        context,
                        &definitions,
                        &*lookup,
                        equivalent.as_ref(),
                    )
                    .is_some_and(|field| !matches!(field.ty, TypeConstraint::ManagedValue { .. }))
                })
            });
        }

        // NOTE(port): F2 并行落地 `ArrayAddressing::collect_byte_cursors`（C# 3254）/
        // `add_outer_cursors`（C# 3296）。签名假定：
        // `pub fn collect_byte_cursors(&SemanticMethod) -> IndexMap<i32, runtime_structure_queries::ArrayByteCursor>`
        // `pub fn add_outer_cursors(&mut IndexMap<i32, ArrayByteCursor>, Option<&IndexMap<i32, ArrayByteCursor>>)`.
        let mut cursors = super::array_addressing::ArrayAddressing::collect_byte_cursors(&method);
        super::array_addressing::ArrayAddressing::add_outer_cursors(&mut cursors, None);
        let boxed_locals: std::collections::HashSet<i32> =
            InstanceOffsetFields::boxed_stack_locals(
                &method,
                Some(&*lookup),
                Some(&method.method.declaring_type),
            )
            .into_iter()
            .collect();
        let stability = SemanticValueStability::new(&method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let pre_folded = folded;
        let mut address_locals: IndexSet<i32> = IndexSet::new();

        for block in &method.blocks {
            let candidate_ids = stable_candidate_ids(&definitions, &block.statements);
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            let skip_overlay = Self::bare_loaded_multi_assign_locals(block);
            let mut reachable: Definitions = definitions.clone();

            for (index, statement) in block.statements.iter().enumerate() {
                // 稳定定义集照 C# 算出并喂给核心改写 Rewrite（语句在链改写后原地替换）。
                let mut current = statement.clone();
                let stable_view =
                    stability.register_stable_definitions_at(&reachable, block.id, index as i32);
                let memory_view = stability.definitions_at(&reachable, block.id, index as i32);
                // C# 传两张稳定表；Rust 侧物化成普通快照表（try_get 过滤稳定键），
                // 供 Deref / 宿主归属等以 Definitions 为形参的 helper 使用。
                let stable: Definitions = candidate_ids
                    .iter()
                    .filter_map(|id| stable_view.try_get(*id).map(|value| (*id, value)))
                    .collect();
                let memory_stable_owned: Definitions = candidate_ids
                    .iter()
                    .filter_map(|id| memory_view.try_get(*id).map(|value| (*id, value)))
                    .collect();
                let memory_stable = &memory_stable_owned;

                // AddressChainReceiver 链改写（C# 94-109，在 Rewrite 之前）。
                if !analysis.address_bases.is_empty() {
                    let chained = SemanticExpressionRewrite::statement(
                        &current,
                        &|expr: Arc<SemanticExpression>| {
                            if let SemanticExpressionKind::Call {
                                receiver: Some(receiver),
                                ..
                            } = &expr.kind
                                && matches!(receiver.kind, SemanticExpressionKind::Local { .. })
                                && let Some(address) = Self::address_chain_receiver(
                                    receiver,
                                    &analysis.address_bases,
                                    &definitions,
                                )
                                && let Some(field) = Self::try_address_field(
                                    &address,
                                    &method.method.declaring_type,
                                    &definitions,
                                    &*lookup,
                                    analysis.equivalent_load_owners.as_ref(),
                                )
                            {
                                with_call_receiver(&expr, field)
                            } else {
                                expr
                            }
                        },
                        true,
                    );
                    if chained != current {
                        current = chained;
                        folded += 1;
                    }
                }

                let next = if Self::is_preserved_address_or_klass_assign(&current, &analysis) {
                    current.clone()
                } else {
                    let mut rewrite_folded = 0i32;
                    let rewritten_next = Self::rewrite_statement(
                        &current,
                        &method.method.declaring_type,
                        &stable,
                        Some(memory_stable),
                        &*lookup,
                        usages,
                        &analysis,
                        &mut cursors,
                        &boxed_locals,
                        &mut rewrite_folded,
                        Some(&scalar_use_types),
                    );
                    folded += rewrite_folded;
                    rewritten_next
                };
                let next = Self::enforce_wide_read_invariants(
                    &method.method.declaring_type.clone(),
                    &method,
                    &current,
                    &next,
                    &definitions,
                    &analysis.lane_extracted,
                    &*lookup,
                );

                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local {
                        id: address_local, ..
                    } = &target.kind
                    && (Self::is_pure_field_address(value)
                        || Self::is_writeback_field_address(value))
                    && matches!(&next.kind, SemanticStatementKind::Assign { value: next_value, .. }
                        if matches!(next_value.kind, SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }))
                {
                    address_locals.insert(*address_local);
                }

                changed |= next != *statement;
                statements.push(next.clone());

                if let SemanticStatementKind::Assign { target, value } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && !definitions.contains_key(id)
                    && !skip_overlay.contains(id)
                {
                    reachable.insert(*id, value.clone());
                }
            }

            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        let context = method.method.declaring_type.clone();
        let mut cleaned = if folded == pre_folded {
            method
        } else {
            SemanticReachability::keep_reachable(&method, &rewritten)
        };
        // C# 172：裸静态存储值收成 0 号静态字段。
        cleaned =
            super::static_storage_folding::StaticStorageFolding::fold_bare_static_storage_values(
                &cleaned,
                Some(&*lookup),
                lookup
                    .static_fields_lookup()
                    .map(|statics| statics as &dyn super::semantic_resolvers::IStaticFieldLookup),
                &mut folded,
            );
        cleaned = DeadLocalElimination::drop_unused_pure_loads(cleaned, None);
        let (cleaned, projected) =
            Self::project_leading_field_on_value_mismatch(cleaned, &*lookup, &context);
        let mut cleaned = cleaned;
        folded += projected;
        if !address_locals.is_empty() {
            cleaned = StorageAliasFolding::apply(cleaned, &address_locals);
        }

        if folded == 0 {
            UnknownLoadFoldingResult {
                method: original_method,
                folded: 0,
            }
        } else {
            UnknownLoadFoldingResult {
                method: cleaned,
                folded,
            }
        }
    }

    fn is_preserved_address_or_klass_assign(
        statement: &SemanticStatement,
        analysis: &LoadMethodAnalysis,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let (SemanticExpressionKind::Local { id: target_id, .. }, _) = (&target.kind, value) else {
            return false;
        };
        let is_klass_load = matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if name.as_ref() == "load.unknown" && arguments.len() == 1)
            && analysis.klass_loads.contains(target_id);
        if is_klass_load {
            return true;
        }
        (analysis.store_bases.contains(target_id)
            || analysis.address_bases.contains(target_id)
            || analysis.merged_load_bases.contains(target_id)
            || analysis.merged_receivers.contains(target_id))
            && (Self::is_pure_field_address(value) || Self::is_writeback_field_address(value))
    }

    fn is_writeback_field_address(expression: &Arc<SemanticExpression>) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
            if matches!(name.as_ref(), "arm64.address_writeback" | "arm64.store_writeback")
                && arguments.len() == 2
                && Self::is_base_and_offset(&arguments[0], &arguments[1]))
    }

    fn is_pure_field_address(expression: &Arc<SemanticExpression>) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                Self::is_base_and_offset(&arguments[0], &arguments[1])
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => Self::is_base_and_offset(left, right),
            _ => false,
        }
    }

    fn is_base_and_offset(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        let is_const =
            |e: &SemanticExpression| matches!(e.kind, SemanticExpressionKind::Constant { .. });
        let is_ref_local = |e: &SemanticExpression| {
            matches!(
                e.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) && matches!(
                e.ty,
                khymics_core::ir::TypeConstraint::ManagedReference { .. }
            )
        };
        (is_const(left) && is_ref_local(right)) || (is_ref_local(left) && is_const(right))
    }

    fn bare_loaded_multi_assign_locals(block: &SemanticBlock) -> IndexSet<i32> {
        let mut counts: IndexMap<i32, i32> = IndexMap::new();
        let mut bare: IndexSet<i32> = IndexSet::new();
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_insert(0) += 1;
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 1
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                {
                    bare.insert(*id);
                }
            }
        }
        counts
            .into_iter()
            .filter(|(id, count)| *count > 1 && bare.contains(id))
            .map(|(id, _)| id)
            .collect()
    }

    /// C# `Rewrite(SemanticStatement …)` (512–649)。`definitions` 是稳定表
    /// （`StableDefinitions` 的快照由调用方无法持有，故此处传稳定表的拥有型快照：
    /// `register_stable_definitions_at` 的键集与 `definitions_at` 同源，C# 两表同传）。
    /// NOTE(port): C# 此处分传 `stableReachable` 与 `memoryStableReachable` 两张表；
    /// Rust 侧在 statement 入口把 register_stable 表拷成普通 `Definitions` 传入，
    /// memoryStable 表只有在 TryField 的 compound_part 分支用到，见 `try_field`。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_statement(
        statement: &SemanticStatement,
        context: &TypeKey,
        stable: &Definitions,
        memory_stable: Option<&Definitions>,
        lookup: &dyn IInstanceFieldLookup,
        usages: Option<&dyn IUsageAddressLookup>,
        analysis: &LoadMethodAnalysis,
        cursors: &mut std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        boxed_locals: &std::collections::HashSet<i32>,
        folded: &mut i32,
        scalar_use_types: Option<&IndexMap<i32, TypeConstraint>>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let used_as = LoadOwnerAnalysis::assigned_use_type(target, &analysis.receiver_uses);
                let expected = if !matches!(target.ty, TypeConstraint::Unknown { .. }) {
                    Some(target.ty.clone())
                } else if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    scalar_use_types.and_then(|m| m.get(id)).cloned()
                } else {
                    None
                };
                let data_pointer = matches!(&target.kind, SemanticExpressionKind::Local { id, .. }
                    if analysis.data_load_bases.contains(id));
                let new_value = Self::rewrite_expr(
                    value,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    used_as.as_ref(),
                    data_pointer,
                    expected.as_ref(),
                );
                if Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: new_value,
                        },
                        evidence: statement.evidence.clone(),
                    }
                }
            }
            SemanticStatementKind::Expression { value } => {
                let new_value = Self::rewrite_expr(
                    value,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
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
                let new_value = Self::rewrite_expr(
                    value,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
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
                is_rethrow: false,
                ..
            } => {
                let new_value = Self::rewrite_expr(
                    value,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
                if Arc::ptr_eq(&new_value, value) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::Throw {
                            value: new_value,
                            runtime_raised: matches!(
                                statement.kind,
                                SemanticStatementKind::Throw {
                                    runtime_raised: true,
                                    ..
                                }
                            ),
                            is_rethrow: false,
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
                let new_condition = Self::rewrite_expr(
                    condition,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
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
                // C# 616-631：纯字段地址那一格原样留着，其余格照常改写。
                let basis = Self::store_base_index(statement);
                let kept: Option<SemanticExpression> = basis.and_then(|b| {
                    if Self::is_pure_field_address(&Arc::new(arguments[b].clone())) {
                        Some(arguments[b].clone())
                    } else {
                        None
                    }
                });
                let rest: Vec<SemanticExpression> = match (basis, &kept) {
                    (Some(b), Some(_)) => arguments
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != b)
                        .map(|(_, a)| a.clone())
                        .collect(),
                    _ => arguments.to_vec(),
                };
                let rewritten = Self::rewrite_slice(
                    &rest,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                    &[],
                );
                let final_args: Arc<[SemanticExpression]> = match (basis, &kept) {
                    (Some(b), Some(k)) => {
                        let mut v = rewritten.to_vec();
                        v.insert(b, k.clone());
                        Arc::from(v)
                    }
                    _ => Arc::from(rewritten),
                };
                if Arc::ptr_eq(&final_args, arguments) {
                    statement.clone()
                } else {
                    SemanticStatement {
                        kind: SemanticStatementKind::StoreIntrinsic {
                            name: name.clone(),
                            arguments: final_args,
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

    /// C# `Rewrite(ImmutableArray<SemanticExpression> …)` (651–696)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_slice(
        expressions: &[SemanticExpression],
        context: &TypeKey,
        stable: &Definitions,
        memory_stable: Option<&Definitions>,
        lookup: &dyn IInstanceFieldLookup,
        usages: Option<&dyn IUsageAddressLookup>,
        analysis: &LoadMethodAnalysis,
        cursors: &mut std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        boxed_locals: &std::collections::HashSet<i32>,
        folded: &mut i32,
        used_as: Option<&TypeKey>,
        _used_as_data_pointer: bool,
        _expected_scalar: Option<&TypeConstraint>,
        expected_parameter_types: &[TypeConstraint],
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return Arc::from(Vec::<SemanticExpression>::new());
        }
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(expressions.len());
        for (index, expr) in expressions.iter().enumerate() {
            let expected_arg =
                if !expected_parameter_types.is_empty() && index < expected_parameter_types.len() {
                    Some(&expected_parameter_types[index])
                } else {
                    None
                };
            let arc = Arc::new(expr.clone());
            let rewritten = Self::rewrite_expr(
                &arc,
                context,
                stable,
                memory_stable,
                lookup,
                usages,
                analysis,
                cursors,
                boxed_locals,
                folded,
                used_as,
                false,
                expected_arg,
            );
            builder.push(SemanticExpression::clone(&*rewritten));
        }
        Arc::from(builder)
    }

    /// C# `RewriteLoadArguments` (698–738)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_load_arguments(
        intrinsic: &SemanticExpression,
        context: &TypeKey,
        stable: &Definitions,
        memory_stable: Option<&Definitions>,
        lookup: &dyn IInstanceFieldLookup,
        usages: Option<&dyn IUsageAddressLookup>,
        analysis: &LoadMethodAnalysis,
        cursors: &mut std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        boxed_locals: &std::collections::HashSet<i32>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return Arc::from(Vec::<SemanticExpression>::new());
        };
        if arguments.is_empty() {
            return arguments.clone();
        }
        let as_data = RuntimeStructureQueries::is_load(name);
        let mut builder: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for (index, arg) in arguments.iter().enumerate() {
            let arc = Arc::new(arg.clone());
            let rewritten = Self::rewrite_expr(
                &arc,
                context,
                stable,
                memory_stable,
                lookup,
                usages,
                analysis,
                cursors,
                boxed_locals,
                folded,
                None,
                as_data && index == 0,
                None,
            );
            builder.push(SemanticExpression::clone(&*rewritten));
        }
        Arc::from(builder)
    }

    /// C# `Rewrite(SemanticExpression …)` (740–1047)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_expr(
        expression: &Arc<SemanticExpression>,
        context: &TypeKey,
        stable: &Definitions,
        memory_stable: Option<&Definitions>,
        lookup: &dyn IInstanceFieldLookup,
        usages: Option<&dyn IUsageAddressLookup>,
        analysis: &LoadMethodAnalysis,
        cursors: &mut std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        boxed_locals: &std::collections::HashSet<i32>,
        folded: &mut i32,
        used_as: Option<&TypeKey>,
        used_as_data_pointer: bool,
        expected_scalar_type: Option<&TypeConstraint>,
    ) -> Arc<SemanticExpression> {
        // ARM64 dup / lane_splat 代数恒等式：广播向量的任意分量仍是原标量。
        if let Some(splat) = Self::try_splat_component(expression, stable) {
            *folded += 1;
            return Self::rewrite_expr(
                &splat,
                context,
                stable,
                memory_stable,
                lookup,
                usages,
                analysis,
                cursors,
                boxed_locals,
                folded,
                used_as,
                used_as_data_pointer,
                expected_scalar_type,
            );
        }

        if let Some(type_test) =
            RuntimeStructureQueries::try_sealed_klass_test(expression, stable, None, lookup)
        {
            *folded += 1;
            return type_test;
        }

        if let Some(defaults_type) =
            RuntimeStructureQueries::try_defaults_class_token(expression, stable, None)
        {
            *folded += 1;
            return defaults_type;
        }

        if let Some(peeled) = LoadOwnerAnalysis::try_peel_count_host(
            expression,
            stable,
            Some(&analysis.unreliable_owners),
            lookup,
        ) {
            *folded += 1;
            return peeled;
        }

        // C# `lookup is IUsageAddressLookup usages && usages.FindUsageAt(address)`：
        // 显式传入的 `usages` 优先，否则经 lookup 的适配器借用面桥接。
        let usage_slot = match usages {
            Some(usages) => RuntimeStructureQueries::try_usage_slot_with(
                expression,
                stable,
                usages,
                lookup,
                used_as_data_pointer,
            ),
            None => RuntimeStructureQueries::try_usage_slot(
                expression,
                stable,
                lookup,
                used_as_data_pointer,
            ),
        };
        if let Some(usage) = usage_slot {
            *folded += 1;
            return usage;
        }

        // C# 107：`lookup as IStaticFieldLookup` 经适配器的静态面接入。

        if let Some(field) = Self::try_field(
            expression,
            context,
            stable,
            memory_stable,
            lookup,
            analysis,
            cursors,
            boxed_locals,
            used_as,
            used_as_data_pointer,
            expected_scalar_type,
            0,
        ) {
            *folded += 1;
            return Self::tag_wide_read(expression, &field, lookup, context);
        }

        let rewritten: Arc<SemanticExpression> = match &expression.kind {
            SemanticExpressionKind::Call { .. } => {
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
                } = &expression.kind
                else {
                    unreachable!()
                };
                let new_receiver = match receiver {
                    Some(nested) => Some(Self::rewrite_expr(
                        nested,
                        context,
                        stable,
                        memory_stable,
                        lookup,
                        usages,
                        analysis,
                        cursors,
                        boxed_locals,
                        folded,
                        method.as_ref().map(|m| &m.declaring_type),
                        false,
                        None,
                    )),
                    None => None,
                };
                // C# 854：OperatorUseType(call) 作 usedAs（Rust 版为 Option<TypeKey> 拥有型）。
                let op_used_as = LoadOwnerAnalysis::operator_use_type(expression);
                let new_arguments = Self::rewrite_slice(
                    arguments,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    op_used_as.as_ref(),
                    false,
                    None,
                    parameter_types,
                );
                let changed =
                    !opt_arc_eq(&new_receiver, receiver) || !Arc::ptr_eq(&new_arguments, arguments);
                if !changed {
                    return expression.clone();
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
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::Field {
                key,
                receiver,
                is_static,
            } => {
                let new_receiver = match receiver {
                    Some(r) => Some(Self::rewrite_expr(
                        r,
                        context,
                        stable,
                        memory_stable,
                        lookup,
                        usages,
                        analysis,
                        cursors,
                        boxed_locals,
                        folded,
                        None,
                        false,
                        None,
                    )),
                    None => None,
                };
                if opt_arc_eq(&new_receiver, receiver) {
                    return expression.clone();
                }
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
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let new_left = Self::rewrite_expr(
                    left,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
                let new_right = Self::rewrite_expr(
                    right,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
                let candidate = if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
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
                };
                LoadOwnerAnalysis::peel_integer_compare(&candidate, stable, folded)
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let new_operand = Self::rewrite_expr(
                    operand,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
                if Arc::ptr_eq(&new_operand, operand) {
                    return expression.clone();
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Unary {
                        operator: operator.clone(),
                        operand: new_operand,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            SemanticExpressionKind::NewObject {
                object_type,
                parameter_types,
                members,
                collection_items,
                ..
            } => {
                let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind else {
                    unreachable!()
                };
                let expected =
                    Self::expected_new_object_parameter_types(expression, lookup, context, None);
                let expected_slice: &[TypeConstraint] = expected.as_deref().unwrap_or(&[]);
                let new_arguments = Self::rewrite_slice(
                    arguments,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                    expected_slice,
                );
                if Arc::ptr_eq(&new_arguments, arguments) {
                    return expression.clone();
                }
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
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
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
                    unreachable!()
                };
                let new_arguments = Self::rewrite_load_arguments(
                    expression,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                );
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind
                else {
                    unreachable!()
                };
                if Arc::ptr_eq(&new_arguments, arguments) {
                    return expression.clone();
                }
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
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let new_array = Self::rewrite_expr(
                    array,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
                let new_index = Self::rewrite_expr(
                    index,
                    context,
                    stable,
                    memory_stable,
                    lookup,
                    usages,
                    analysis,
                    cursors,
                    boxed_locals,
                    folded,
                    None,
                    false,
                    None,
                );
                let new_second = match second {
                    Some(trailing) => Some(Self::rewrite_expr(
                        trailing,
                        context,
                        stable,
                        memory_stable,
                        lookup,
                        usages,
                        analysis,
                        cursors,
                        boxed_locals,
                        folded,
                        None,
                        false,
                        None,
                    )),
                    None => None,
                };
                if Arc::ptr_eq(&new_array, array)
                    && Arc::ptr_eq(&new_index, index)
                    && opt_arc_eq(&new_second, second)
                {
                    return expression.clone();
                }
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
            SemanticExpressionKind::Lambda {
                delegate_type,
                parameters,
                body,
                graph,
                type_parameters,
                structured_body,
            } => {
                let new_body = Self::rewrite_lambda(
                    body,
                    context,
                    analysis,
                    lookup,
                    usages,
                    cursors,
                    boxed_locals,
                    folded,
                );
                if Arc::ptr_eq(&new_body, body) {
                    return expression.clone();
                }
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Lambda {
                        delegate_type: delegate_type.clone(),
                        parameters: parameters.clone(),
                        body: new_body,
                        graph: graph.clone(),
                        type_parameters: type_parameters.clone(),
                        structured_body: structured_body.clone(),
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            }
            _ => return expression.clone(),
        };

        if !Arc::ptr_eq(&rewritten, expression)
            && let Some(after) = Self::try_field(
                &rewritten,
                context,
                stable,
                memory_stable,
                lookup,
                analysis,
                cursors,
                boxed_locals,
                used_as,
                used_as_data_pointer,
                expected_scalar_type,
                0,
            )
        {
            *folded += 1;
            return Self::tag_wide_read(&rewritten, &after, lookup, context);
        }

        if let Some(peeled_after) = LoadOwnerAnalysis::try_peel_count_host(
            &rewritten,
            stable,
            Some(&analysis.unreliable_owners),
            lookup,
        ) && !Arc::ptr_eq(&peeled_after, &rewritten)
        {
            *folded += 1;
            return peeled_after;
        }

        rewritten
    }

    /// C# `RewriteLambda` (1049–1086)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_lambda(
        body: &Arc<[SemanticStatement]>,
        context: &TypeKey,
        analysis: &LoadMethodAnalysis,
        lookup: &dyn IInstanceFieldLookup,
        usages: Option<&dyn IUsageAddressLookup>,
        cursors: &mut std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        boxed_locals: &std::collections::HashSet<i32>,
        folded: &mut i32,
    ) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return body.clone();
        }
        // C# 1066：dataLoadBases 按 lambda 体本身收集（不是外层方法的）。
        let data_load_bases = LoadOwnerAnalysis::collect_data_load_bases(body);
        // C# 1072/1080：definitions 用外层 `analysis.MethodDefinitions`，receiverUses /
        // unreliableOwners 传空表。Rust 的 `rewrite_statement` 把这两组集合读在
        // `analysis` 字段上、definitions 另行以普通表传入（主循环里那张表是
        // `SemanticValueStability` 稳定视图的物化快照；lambda 体不在外层方法的块表里，
        // 造不出按块定位的稳定视图，故按 C# 原样用 MethodDefinitions 快照），
        // 因此这里复制一份只把这两组集合换成空表、data_load_bases 换成 lambda 体的分析。
        let lambda_analysis = LoadMethodAnalysis {
            method_definitions: analysis.method_definitions.clone(),
            receiver_uses: IndexMap::new(),
            unreliable_owners: IndexSet::new(),
            equivalent_load_owners: analysis.equivalent_load_owners.clone(),
            data_load_bases,
            store_bases: analysis.store_bases.clone(),
            address_bases: analysis.address_bases.clone(),
            merged_load_bases: analysis.merged_load_bases.clone(),
            merged_receivers: analysis.merged_receivers.clone(),
            instance_loads_at_klass_offsets: analysis.instance_loads_at_klass_offsets.clone(),
            klass_loads: analysis.klass_loads.clone(),
            lane_extracted: analysis.lane_extracted.clone(),
        };
        let definitions = &lambda_analysis.method_definitions;
        let mut builder: Vec<SemanticStatement> = Vec::with_capacity(body.len());
        for statement in body.iter() {
            builder.push(Self::rewrite_statement(
                statement,
                context,
                definitions,
                None,
                lookup,
                usages,
                &lambda_analysis,
                cursors,
                boxed_locals,
                folded,
                None,
            ));
        }
        if builder
            .iter()
            .zip(body.iter())
            .all(|(now, before)| now == before)
        {
            return body.clone();
        }
        Arc::from(builder)
    }

    /// C# `TryField` (1088–1458)。
    #[allow(clippy::too_many_arguments)]
    fn try_field(
        expression: &Arc<SemanticExpression>,
        context: &TypeKey,
        stable: &Definitions,
        memory_stable: Option<&Definitions>,
        lookup: &dyn IInstanceFieldLookup,
        analysis: &LoadMethodAnalysis,
        cursors: &mut std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        boxed_locals: &std::collections::HashSet<i32>,
        used_as: Option<&TypeKey>,
        _used_as_data_pointer: bool,
        expected_scalar_type: Option<&TypeConstraint>,
        fold_depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if fold_depth >= MAX_FIELD_FOLD_DEPTH {
            return None;
        }

        if let Some(addressed) =
            Self::try_address_field_entry(expression, context, stable, lookup, analysis)
        {
            return Some(addressed);
        }

        // load.compound_part(load.compound(base, off), k) ≡ load.unknown(base, off + k*laneWidth)
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width: part_width,
            ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let Some(lane_index) = RuntimeStructureQueries::try_constant(&arguments[1])
            && lane_index >= 0
        {
            let lane_width = if *part_width > 0 {
                *part_width
            } else {
                RuntimeStructureQueries::type_byte_width(&expression.ty)
            };
            if lane_width > 0 {
                let compound_source: Option<Arc<SemanticExpression>> =
                    if matches!(arguments[0].kind, SemanticExpressionKind::Local { .. }) {
                        memory_stable.and_then(|m| {
                            m.get(match &arguments[0].kind {
                                SemanticExpressionKind::Local { id, .. } => id,
                                _ => unreachable!(),
                            })
                            .cloned()
                        })
                    } else {
                        Some(Arc::new(arguments[0].clone()))
                    };
                if let Some(source) = compound_source
                    && let SemanticExpressionKind::RuntimeIntrinsic {
                        name: compound_name,
                        arguments: compound_args,
                        access_width: compound_width,
                        ..
                    } = &source.kind
                    && matches!(compound_name.as_ref(), "load.compound" | "load.unknown")
                    && !compound_args.is_empty()
                    && compound_args.len() <= 2
                    && (*compound_width <= 0
                        || (lane_index + 1) * i64::from(lane_width) <= i64::from(*compound_width))
                {
                    let compound_offset = if compound_args.len() == 1 {
                        0
                    } else {
                        RuntimeStructureQueries::try_constant(&compound_args[1])?
                    };
                    let lane_load = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("load.unknown"),
                            arguments: Arc::from(vec![
                                compound_args[0].clone(),
                                SemanticExpression::constant(
                                    ConstValue::I64(
                                        compound_offset + lane_index * i64::from(lane_width),
                                    ),
                                    TypeConstraint::Integer {
                                        width: 64,
                                        signedness: Signedness::Signed,
                                        evidence: expression.evidence.clone(),
                                        is_character: false,
                                        is_zero_literal: false,
                                    },
                                    expression.evidence.clone(),
                                ),
                            ]),
                            access: None,
                            is_slot_address: false,
                            access_width: lane_width,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::new()),
                            argument_registers: Arc::from(Vec::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        ty: expression.ty.clone(),
                        evidence: expression.evidence.clone(),
                    });
                    return Self::try_field(
                        &lane_load,
                        context,
                        stable,
                        memory_stable,
                        lookup,
                        analysis,
                        cursors,
                        boxed_locals,
                        used_as,
                        _used_as_data_pointer,
                        expected_scalar_type,
                        fold_depth + 1,
                    );
                }
            }
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name: intrinsic_name,
            arguments: intrinsic_args,
            access_width: intrinsic_width,
            ..
        } = &expression.kind
        else {
            return None;
        };
        if !RuntimeStructureQueries::is_load(intrinsic_name)
            || intrinsic_args.is_empty()
            || RuntimeStructureQueries::is_method_usage_value(&intrinsic_args[0], stable)
        {
            return None;
        }

        let definitions = stable;

        if intrinsic_args.len() == 2
            && let SemanticExpressionKind::Constant { .. } = &intrinsic_args[1].kind
            && matches!(&SemanticDefinitions::deref(&Arc::new(intrinsic_args[0].clone()), definitions).kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ptr.add")
            && let Some(hoisted) = super::array_addressing::ArrayAddressing::last_dimension_element(
                &intrinsic_args[0],
                &intrinsic_args[1],
                definitions,
                Some(lookup),
                Some(context),
                &expression.evidence,
            )
        {
            return Some(Arc::new(hoisted));
        }

        let mut offset: i64 = 0;
        let mut load_receiver_owned: SemanticExpression = intrinsic_args[0].clone();
        if intrinsic_args.len() >= 2
            && RuntimeStructureQueries::try_constant(&intrinsic_args[1]).is_none()
        {
            if let Some((indexed_base, indexed_baked, _, _)) = Self::try_address_entry(
                &SemanticDefinitions::deref(&Arc::new(intrinsic_args[0].clone()), definitions),
            ) {
                let rebuilt = SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: indexed_base.clone(),
                        right: Arc::new(SemanticExpression::constant(
                            ConstValue::I64(indexed_baked),
                            TypeConstraint::Integer {
                                width: 32,
                                signedness: Signedness::Signed,
                                evidence: expression.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            expression.evidence.clone(),
                        )),
                    },
                    ty: load_receiver_owned.ty.clone(),
                    evidence: expression.evidence.clone(),
                };
                load_receiver_owned = rebuilt;
            }

            if let Some((indexed_array, indexed_index, indexed_element)) =
                super::array_addressing::ArrayAddressing::try_indexed_vector(
                    &load_receiver_owned,
                    &intrinsic_args[1],
                    definitions,
                    Some(lookup),
                    Some(context),
                    Some(cursors),
                )
                && Self::scalar_element_width_agrees(&indexed_element, *intrinsic_width)
                && (!matches!(indexed_array.ty, TypeConstraint::NativePointer { .. })
                    || Self::pointer_scalar_category_agrees(
                        &indexed_element,
                        Self::effective_load_type(&expression.ty, expected_scalar_type).as_ref(),
                    ))
            {
                let element_expr = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: Arc::new(indexed_array.clone()),
                        index: Arc::new(indexed_index),
                        second: None,
                        extra_indices: Arc::from(Vec::new()),
                    },
                    ty: indexed_element.clone(),
                    evidence: expression.evidence.clone(),
                });
                return Some(Self::narrow_scalar_element_if_truncated(
                    &element_expr,
                    &indexed_element,
                    expression,
                ));
            }

            if let Some(last_dim) = super::array_addressing::ArrayAddressing::last_dimension_element(
                &load_receiver_owned,
                &intrinsic_args[1],
                definitions,
                Some(lookup),
                Some(context),
                &expression.evidence,
            ) {
                return Some(Arc::new(last_dim));
            }

            if Self::is_collected_cursor_local(&intrinsic_args[1], cursors) {
                let shifted = ArrayAddressing::add_offset(&load_receiver_owned, &intrinsic_args[1]);
                if let Some(cursor_element) = Self::try_array_element_access(
                    &shifted,
                    0,
                    &expression.evidence,
                    context,
                    definitions,
                    lookup,
                    Some(cursors),
                    *intrinsic_width,
                    Self::effective_load_type(&expression.ty, expected_scalar_type).as_ref(),
                ) {
                    return Some(cursor_element);
                }
            }

            return None;
        }

        if intrinsic_args.len() >= 2 {
            // offset 已由上面恒定分支保证为常数（非恒定已 return）。
            offset = RuntimeStructureQueries::try_constant(&intrinsic_args[1]).unwrap_or(0);
            let rsq_cursors: IndexMap<i32, super::runtime_structure_queries::ArrayByteCursor> =
                cursors
                    .iter()
                    .map(|(id, c)| {
                        (
                            *id,
                            super::runtime_structure_queries::ArrayByteCursor {
                                index_id: c.index_id,
                                stride: c.stride,
                                origin: c.origin,
                                array: c.array.as_ref().map(|a| Arc::new(a.clone())),
                            },
                        )
                    })
                    .collect();
            if let Some(offset_element) = RuntimeStructureQueries::try_scalar_cursor_element(
                &Arc::new(load_receiver_owned.clone()),
                &expression.evidence,
                Some(&rsq_cursors),
                offset,
            ) {
                return Some(offset_element);
            }
        }

        let bound_host =
            SemanticDefinitions::deref(&Arc::new(load_receiver_owned.clone()), definitions);
        if LoadOwnerAnalysis::is_load_from_count(&load_receiver_owned, &bound_host, definitions) {
            return Some(bound_host);
        }

        // AAPCS64 ≤16B 寄存器返回结构体作基址：经首引用字段读其成员。
        if intrinsic_args.len() >= 2
            && let SemanticExpressionKind::Call { .. } = &bound_host.kind
            && let TypeConstraint::ManagedValue {
                ty: returned_value, ..
            } = &bound_host.ty
            && let Some(returned_size) = lookup.unboxed_instance_size(returned_value, Some(context))
            && returned_size <= 16
            && offset >= i64::from(returned_size)
            && let Some(register_head) =
                RuntimeStructureQueries::struct_head_binding(&load_receiver_owned, lookup, context)
            && let TypeConstraint::ManagedReference {
                ty: Some(head_type),
                ..
            } = &register_head.ty
            && let Some(in_head) = lookup.find_instance_field(head_type, offset, Some(context))
        {
            let head_field = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: register_head.key.clone(),
                    receiver: Some(Arc::new(load_receiver_owned.clone())),
                    is_static: false,
                },
                ty: register_head.ty.clone(),
                evidence: expression.evidence.clone(),
            });
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: in_head.key.clone(),
                    receiver: Some(head_field),
                    is_static: false,
                },
                ty: in_head.ty.clone(),
                evidence: expression.evidence.clone(),
            }));
        }

        // 静态存储基址上的 1 参读 = 0 号静态字段。
        if intrinsic_args.len() == 1
            && let Some(statics) = lookup.static_fields_lookup()
            && let Some(zero_owner) = RuntimeStructureQueries::try_static_storage_owner(
                &load_receiver_owned,
                definitions,
                statics,
                Some(context),
            )
            && let Some(zero_field) = InstanceOffsetFields::resolve_static(
                statics,
                lookup,
                &zero_owner,
                0,
                Some(context),
                &expression.evidence,
                used_as,
            )
        {
            return Some(Self::tag_wide_static_field(
                &Arc::new(zero_field),
                *intrinsic_width,
                0,
                lookup,
                context,
            ));
        }

        if intrinsic_args.len() == 1 {
            if let SemanticExpressionKind::Local { id, .. } = &load_receiver_owned.kind
                && matches!(load_receiver_owned.ty, TypeConstraint::Float { .. })
                && !definitions.contains_key(id)
            {
                return Some(Arc::new(load_receiver_owned.clone()));
            }

            let rsq_cursors: IndexMap<i32, super::runtime_structure_queries::ArrayByteCursor> =
                cursors
                    .iter()
                    .map(|(id, c)| {
                        (
                            *id,
                            super::runtime_structure_queries::ArrayByteCursor {
                                index_id: c.index_id,
                                stride: c.stride,
                                origin: c.origin,
                                array: c.array.as_ref().map(|a| Arc::new(a.clone())),
                            },
                        )
                    })
                    .collect();
            if let Some(scalar_element) = RuntimeStructureQueries::try_scalar_cursor_element(
                &Arc::new(load_receiver_owned.clone()),
                &expression.evidence,
                Some(&rsq_cursors),
                0,
            ) {
                return Some(scalar_element);
            }

            if !OriginScope::is_register_held_value(&load_receiver_owned)
                && Self::is_whole_value_read(expression, &load_receiver_owned, lookup, context)
            {
                return Some(Arc::new(load_receiver_owned.clone()));
            }

            let bound =
                SemanticDefinitions::deref(&Arc::new(load_receiver_owned.clone()), definitions);
            if RuntimeStructureQueries::is_scalar_by_ref_slot(&bound)
                && !LoadOwnerAnalysis::holds_referenced_object(&load_receiver_owned)
            {
                return Some(bound);
            }

            let head_input = if matches!(bound.kind, SemanticExpressionKind::Call { .. }) {
                Arc::new(load_receiver_owned.clone())
            } else {
                bound.clone()
            };
            if let Some(head) = RuntimeStructureQueries::try_struct_head_reference(
                &head_input,
                lookup,
                context,
                &expression.evidence,
            ) {
                return Some(head);
            }

            // 非托管指针字段（T*）的 load.unknown(this.Ptr) 是指针解引用，绝不能擦成指针值本身。
            if let SemanticExpressionKind::Field {
                is_static: false, ..
            } = &bound.kind
                && !matches!(
                    bound.ty,
                    TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
                )
            {
                if *intrinsic_width > 0 {
                    if let Some(narrowed) =
                        Self::try_narrow_field_load(expression, &bound, lookup, context, None, 0)
                    {
                        return Some(narrowed);
                    }
                }
                return Some(bound);
            }

            if RuntimeStructureQueries::is_type_info_operand(&bound, definitions) {
                return Some(RuntimeStructureQueries::peel_type_info_slot(
                    &bound,
                    definitions,
                ));
            }

            if LoadOwnerAnalysis::is_resolved_object_copy(&bound, definitions) {
                return Some(bound);
            }
        }

        let address_base =
            SemanticDefinitions::deref(&Arc::new(load_receiver_owned.clone()), definitions);
        if let Some((peeled, baked, _, _)) = Self::try_address_entry(&address_base) {
            offset += baked;
            load_receiver_owned = SemanticExpression::clone(&*peeled);
            if super::writeback_folding::is_writeback(&address_base)
                && let SemanticExpressionKind::Field {
                    key: writeback_key,
                    receiver: Some(writeback_owner),
                    is_static: false,
                } = &peeled.kind
                && let Some(field_offset) =
                    super::writeback_folding::try_known_instance_offset(writeback_key)
            {
                load_receiver_owned = SemanticExpression::clone(&*writeback_owner);
                offset += field_offset;
            }
        }

        if offset == 0
            && !OriginScope::is_register_held_value(&load_receiver_owned)
            && Self::is_whole_value_read(expression, &load_receiver_owned, lookup, context)
        {
            return Some(Arc::new(load_receiver_owned.clone()));
        }

        if offset == 0 {
            let derefed =
                SemanticDefinitions::deref(&Arc::new(load_receiver_owned.clone()), definitions);
            if RuntimeStructureQueries::is_scalar_by_ref_slot(&derefed)
                && !LoadOwnerAnalysis::holds_referenced_object(&load_receiver_owned)
            {
                return Some(derefed);
            }
        }

        if let Some(element) = Self::try_array_element_access(
            &load_receiver_owned,
            offset,
            &expression.evidence,
            context,
            definitions,
            lookup,
            Some(cursors),
            *intrinsic_width,
            Self::effective_load_type(&expression.ty, expected_scalar_type).as_ref(),
        ) {
            if let Some(projected) =
                Self::project_leading_float_component(expression, &element, lookup, context)
            {
                return Some(projected);
            }
            return Some(Self::narrow_scalar_element_if_truncated(
                &element,
                &element.ty.clone(),
                expression,
            ));
        }

        offset =
            InstanceOffsetFields::unbox_stack_offset(&load_receiver_owned, offset, boxed_locals);

        // NOTE(port): C# 的 `IsKlassPointerDisplacement(lookup, offset)` 经 lookup 的静态面取位移表。
        if RuntimeStructureQueries::is_klass_pointer_displacement(offset, lookup.static_fields_lookup())
            && !analysis.instance_loads_at_klass_offsets.contains(&(
                LoadOwnerAnalysis::receiver_key(&load_receiver_owned),
                offset,
            ))
            && RuntimeStructureQueries::is_klass_pointer(&load_receiver_owned, definitions)
        {
            return None;
        }

        if !RuntimeStructureQueries::is_klass_pointer(&load_receiver_owned, definitions)
            && !LoadOwnerAnalysis::is_count_like(
                &SemanticDefinitions::deref(&Arc::new(load_receiver_owned.clone()), definitions),
                definitions,
            )
            && let Some(owner) = LoadOwnerAnalysis::closed_owner_type(
                &Arc::new(load_receiver_owned.clone()),
                definitions,
                Some(context),
                lookup,
                Some(&analysis.receiver_uses),
                Some(&analysis.unreliable_owners),
                analysis.equivalent_load_owners.as_ref(),
            )
            && let Some(mut instance) = InstanceOffsetFields::resolve(
                &owner,
                offset,
                &load_receiver_owned,
                lookup,
                Some(context),
                &expression.evidence,
                used_as,
            )
            && (!matches!(load_receiver_owned.ty, TypeConstraint::NativePointer { .. })
                || Self::pointer_scalar_category_agrees(
                    &instance.ty.clone(),
                    Self::effective_load_type(&expression.ty, expected_scalar_type).as_ref(),
                ))
        {
            // C# 1416-1428：证据换成 UnknownMemoryProof.ForField（resolve 已带同类证据，
            // 此处按原式覆写，accessWidth 传 intrinsic 的宽度）。
            if let SemanticExpressionKind::Field { key: inst_key, .. } = &instance.kind {
                let proven = UnknownMemoryProof::for_field(
                    &instance.evidence.clone(),
                    &load_receiver_owned,
                    &inst_key.declaring_type.clone(),
                    offset,
                    &instance.ty.clone(),
                    lookup,
                    Some(context),
                    *intrinsic_width,
                    Some(&inst_key.name.clone()),
                );
                instance = SemanticExpression {
                    kind: instance.kind.clone(),
                    ty: instance.ty.clone(),
                    evidence: proven,
                };
            }
            let instance_arc = Arc::new(instance);
            if let Some(component) =
                Self::try_narrow_field_load(expression, &instance_arc, lookup, context, None, 0)
            {
                return Some(component);
            }

            if Self::is_partial_aggregate_load(expression, &instance_arc, lookup)
                || Self::spills_sub_word_scalar_load(
                    expression,
                    &instance_arc,
                    &owner,
                    offset,
                    lookup,
                    context,
                )
            {
                return None;
            }

            return Some(instance_arc);
        }

        if let Some(statics) = lookup.static_fields_lookup()
            && let Some(static_owner) = RuntimeStructureQueries::try_static_storage_owner(
                &load_receiver_owned,
                definitions,
                statics,
                Some(context),
            )
            && let Some(static_field) = InstanceOffsetFields::resolve_static(
                statics,
                lookup,
                &static_owner,
                offset,
                Some(context),
                &expression.evidence,
                used_as,
            )
        {
            return Some(Self::tag_wide_static_field(
                &Arc::new(static_field),
                *intrinsic_width,
                offset,
                lookup,
                context,
            ));
        }

        None
    }

    /// C# `ScalarElementWidthAgrees` (1460–1470)。
    fn scalar_element_width_agrees(element_type: &TypeConstraint, access_width: i32) -> bool {
        if access_width <= 0 {
            return true;
        }
        match element_type {
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => access_width <= width / 8,
                _ => true,
            },
            TypeConstraint::Integer { width, .. } if *width > 1 => access_width <= width / 8,
            TypeConstraint::Float { width, .. } => access_width == width / 8,
            _ => true,
        }
    }

    /// C# `NarrowScalarElementIfTruncated` (1472–1498)。
    fn narrow_scalar_element_if_truncated(
        element: &Arc<SemanticExpression>,
        element_type: &TypeConstraint,
        intrinsic: &SemanticExpression,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &intrinsic.kind else {
            return element.clone();
        };
        if *access_width <= 0 || *access_width >= 8 {
            return element.clone();
        }
        if !matches!(element.kind, SemanticExpressionKind::ArrayElement { .. }) {
            return element.clone();
        }
        let elem_bytes: i32 = match element_type {
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => width / 8,
                _ => 0,
            },
            TypeConstraint::Integer { width, .. } if *width > 1 => width / 8,
            _ => 0,
        };
        if elem_bytes <= *access_width {
            return element.clone();
        }
        let target_type = if let TypeConstraint::Integer {
            width: target_bits, ..
        } = &intrinsic.ty
            && *target_bits == access_width * 8
        {
            intrinsic.ty.clone()
        } else {
            TypeConstraint::Integer {
                width: access_width * 8,
                signedness: Signedness::Signed,
                evidence: intrinsic.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Unary {
                operator: Arc::from("truncate"),
                operand: element.clone(),
            },
            ty: target_type,
            evidence: intrinsic.evidence.clone(),
        })
    }

    /// C# `TagWideRead` (1500–1512)。
    fn tag_wide_read(
        original: &Arc<SemanticExpression>,
        folded: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &original.kind
            && matches!(name.as_ref(), "load.compound" | "load.unknown")
            && *access_width >= 8
            && let SemanticExpressionKind::Field {
                is_static: false, ..
            } = &folded.kind
            && WideAccessEvidence::read(&folded.evidence).is_none()
            && let Some(start) = Self::field_offset_in_declaring_type(folded, lookup, context)
            && let Some(bytes) =
                RuntimeStructureQueries::value_byte_size(&folded.ty, lookup, context)
            && bytes < *access_width
        {
            let tagged = WideAccessEvidence::tag(&folded.evidence, *access_width, start);
            return Arc::new(SemanticExpression {
                kind: folded.kind.clone(),
                ty: folded.ty.clone(),
                evidence: tagged,
            });
        }
        folded.clone()
    }

    /// C# `TagWideStaticField` (1514–1526)。
    fn tag_wide_static_field(
        field: &Arc<SemanticExpression>,
        access_width: i32,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Arc<SemanticExpression> {
        if access_width >= 8
            && matches!(
                &field.kind,
                SemanticExpressionKind::Field {
                    is_static: true,
                    ..
                }
            )
            && WideAccessEvidence::read(&field.evidence).is_none()
            && let Some(field_bytes) =
                RuntimeStructureQueries::value_byte_size(&field.ty, lookup, context)
            && field_bytes < access_width
        {
            let tagged = WideAccessEvidence::tag(&field.evidence, access_width, offset);
            return Arc::new(SemanticExpression {
                kind: field.kind.clone(),
                ty: field.ty.clone(),
                evidence: tagged,
            });
        }
        field.clone()
    }

    /// C# `TryNarrowFieldLoad` (1528–1609)。
    /// `parts`：`IValueTypePartLookup`（C# 经 lookup 向下转型）；Rust 侧由调用方传入
    /// 独立 trait 对象（`expected_new_object_parameter_types` 的 `constructors` 参数同例）。
    /// NOTE(port): `parts` 为 `None` 时按本文件头注的既有惯例以
    /// `value_type_instance_fields` 的布局下标 0 代替 `FindInstanceFieldByLayoutIndex`
    /// （调用方恒传 `None`，真实适配器同实现两 trait，结果一致）。
    fn try_narrow_field_load(
        intrinsic: &SemanticExpression,
        field: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        parts: Option<&dyn IValueTypePartLookup>,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        // depth > 6 或字段类型不是带值类型键的 ManagedValue 时返回 None。
        if depth > 6 {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &field.ty else {
            return None;
        };
        let first: InstanceFieldBinding = match parts.and_then(|parts| {
            parts.find_instance_field_by_layout_index(value_type, 0, Some(context))
        }) {
            Some(binding) => binding,
            None => {
                let fields = lookup.value_type_instance_fields(value_type, Some(context))?;
                let head = fields.first()?;
                InstanceFieldBinding {
                    key: head.key.clone(),
                    ty: head.ty.clone(),
                }
            }
        };
        if first.key.name.as_ref() == "value__" {
            return if depth > 0 { Some(field.clone()) } else { None };
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        let load_width = RuntimeStructureQueries::type_byte_width(&intrinsic.ty);
        let narrowed = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(field.clone()),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: intrinsic.evidence.clone(),
        });
        let outer_size = lookup
            .unboxed_instance_size(value_type, Some(context))
            .unwrap_or_else(|| lookup.classify(&field.ty).size);
        let read_width = if *access_width > 0 {
            *access_width
        } else {
            load_width
        };
        if read_width > 0 && outer_size > 0 && read_width >= outer_size {
            return if depth > 0
                && !Self::spills_into_next_member(
                    field,
                    i64::from(outer_size),
                    i64::from(read_width),
                    lookup,
                    context,
                ) {
                Some(field.clone())
            } else {
                None
            };
        }
        if *access_width > 0
            && outer_size > *access_width
            && RuntimeStructureQueries::value_byte_size(&first.ty, lookup, context)
                == Some(*access_width)
        {
            return Some(narrowed);
        }
        if matches!(first.ty, TypeConstraint::Float { .. }) {
            if load_width == InstanceOffsetFields::FLOAT32_STRIDE {
                return if outer_size > 0 && outer_size <= InstanceOffsetFields::FLOAT32_STRIDE {
                    None
                } else {
                    Some(narrowed)
                };
            }
            if name.as_ref() == "load.unknown"
                && load_width == 0
                && matches!(intrinsic.ty, TypeConstraint::Unknown { .. })
                && outer_size > InstanceOffsetFields::FLOAT32_STRIDE
            {
                return if lookup
                    .classify(&field.ty)
                    .is_homogeneous_floating_aggregate()
                {
                    None
                } else {
                    Some(narrowed)
                };
            }
            return None;
        }
        if name.as_ref() == "load.unknown"
            && (load_width == 0
                || load_width == 8
                || matches!(
                    intrinsic.ty,
                    TypeConstraint::ManagedReference { .. }
                        | TypeConstraint::NativePointer { .. }
                        | TypeConstraint::Unknown { .. }
                ))
            && matches!(
                first.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            )
            && outer_size > 8
        {
            return Some(narrowed);
        }
        if matches!(first.ty, TypeConstraint::ManagedValue { .. }) {
            return Self::try_narrow_field_load(
                intrinsic,
                &narrowed,
                lookup,
                context,
                parts,
                depth + 1,
            );
        }
        None
    }

    /// C# `SpillsIntoNextMember` (1611–1620)。
    #[allow(dead_code)]
    fn spills_into_next_member(
        member: &Arc<SemanticExpression>,
        size: i64,
        read_width: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        if read_width <= size {
            return false;
        }
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &member.kind
        else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: enclosing, .. } = &receiver.ty else {
            return false;
        };
        match lookup.value_type_instance_fields(enclosing, Some(context)) {
            Some(siblings) if !siblings.is_empty() => siblings.iter().any(|sibling| {
                i64::from(sibling.offset) >= size && i64::from(sibling.offset) < read_width
            }),
            _ => false,
        }
    }

    /// C# `SpillsSubWordScalarLoad` (1627–1685)。成员名在既有代码里为
    /// `spills_sub_word_scalar_load` 者不存在，故按原名新增。
    fn spills_sub_word_scalar_load(
        intrinsic: &SemanticExpression,
        instance: &SemanticExpression,
        outer_owner: &TypeKey,
        outer_offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &intrinsic.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown" || *access_width <= 1 || *access_width > 8 {
            return false;
        }
        let leaf_bytes: Option<i32> =
            if let TypeConstraint::ManagedValue { ty: value_key, .. } = &instance.ty {
                lookup.unboxed_instance_size(value_key, Some(context))
            } else if *access_width >= 8 {
                return false;
            } else {
                Self::scalar_byte_width(&instance.ty)
            };
        let Some(bytes) = leaf_bytes.filter(|b| *b > 0) else {
            return false;
        };
        if bytes >= *access_width {
            return false;
        }

        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &instance.kind
            && let TypeConstraint::ManagedValue {
                ty: inner_owner, ..
            } = &receiver.ty
            && let Some(inner_offset) =
                Self::field_offset_in_declaring_type(instance, lookup, context)
        {
            if let Some(inner_size) = lookup.unboxed_instance_size(inner_owner, Some(context))
                && inner_offset + i64::from(*access_width) > i64::from(inner_size)
            {
                return true;
            }
            if let Some(siblings) = lookup.value_type_instance_fields(inner_owner, Some(context))
                && !siblings.is_empty()
                && siblings.iter().any(|sibling| {
                    i64::from(sibling.offset) >= inner_offset + i64::from(bytes)
                        && i64::from(sibling.offset) < inner_offset + i64::from(*access_width)
                })
            {
                return true;
            }
        }

        let mut probe = outer_offset + i64::from(bytes);
        while probe < outer_offset + i64::from(*access_width) {
            if lookup
                .find_instance_field(outer_owner, probe, Some(context))
                .is_some()
            {
                return true;
            }
            probe += 1;
        }
        false
    }

    /// C# `IsWholeValueRead` (1687–1696)。
    fn is_whole_value_read(
        intrinsic: &SemanticExpression,
        receiver: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &intrinsic.kind else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: read, .. } = &intrinsic.ty else {
            return false;
        };
        let TypeConstraint::ManagedValue { ty: held, .. } = &receiver.ty else {
            return false;
        };
        if !TypeKey::same_definition(read, held) {
            return false;
        }
        *access_width == 0
            || lookup
                .unboxed_instance_size(held, Some(context))
                .is_some_and(|size| size == *access_width)
    }

    /// C# `IsPartialAggregateLoad` (1698–1720)。
    /// NOTE(port): `lookup is IAbiLayoutClassifier` —— Rust 侧 `lookup` 本就实现该
    /// supertrait（`classify`），故直接取分类结果。
    fn is_partial_aggregate_load(
        intrinsic: &SemanticExpression,
        field: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        if !matches!(field.ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &intrinsic.kind
        else {
            return false;
        };
        let load_size: i32 = if name.as_ref() == "load.unknown" && *access_width > 0 {
            *access_width
        } else {
            RuntimeStructureQueries::type_byte_width(&intrinsic.ty)
        };
        let field_size = lookup.classify(&field.ty).size;
        if name.as_ref() == "load.unknown" && field_size > 8 {
            return load_size != field_size;
        }
        load_size > InstanceOffsetFields::FLOAT32_STRIDE && field_size > load_size
    }

    /// C# `ProjectLeadingFloatComponent` (1722–1779)。
    /// NOTE(port): C# 的 `lookup is IValueTypePartLookup parts` 向下转型无 Rust 等价，
    /// 按本文件头注惯例以 `value_type_instance_fields` 的布局下标代替
    /// `FindInstanceFieldByLayoutIndex`（真实适配器同实现两 trait，结果一致）。
    fn project_leading_float_component(
        load: &SemanticExpression,
        folded: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let layout_field = |owner: &TypeKey, index: i32| -> Option<InstanceFieldBinding> {
            let fields = lookup.value_type_instance_fields(owner, Some(context))?;
            let field = fields.get(index as usize)?;
            Some(InstanceFieldBinding {
                key: field.key.clone(),
                ty: field.ty.clone(),
            })
        };
        if RuntimeStructureQueries::type_byte_width(&load.ty)
            != InstanceOffsetFields::FLOAT32_STRIDE
            || !matches!(
                folded.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            )
        {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &folded.ty else {
            return None;
        };
        let mut receiver: Arc<SemanticExpression> = folded.clone();
        let mut owner: TypeKey = value_type.clone();
        let mut descended = false;
        for _depth in 0..4 {
            let Some(inner) = layout_field(&owner, 0) else {
                break;
            };
            let TypeConstraint::ManagedValue { ty: nested, .. } = &inner.ty else {
                break;
            };
            receiver = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: inner.key.clone(),
                    receiver: Some(receiver),
                    is_static: false,
                },
                ty: inner.ty.clone(),
                evidence: load.evidence.clone(),
            });
            owner = nested.clone();
            descended = true;
        }
        let first = layout_field(&owner, 0)?;
        let SemanticExpressionKind::RuntimeIntrinsic { access_width, .. } = &load.kind else {
            return None;
        };
        if !matches!(first.ty, TypeConstraint::Float { .. })
            && !(*access_width == InstanceOffsetFields::FLOAT32_STRIDE
                && RuntimeStructureQueries::value_byte_size(&first.ty, lookup, context)
                    == Some(InstanceOffsetFields::FLOAT32_STRIDE))
        {
            return None;
        }
        let size = lookup
            .unboxed_instance_size(value_type, Some(context))
            .unwrap_or_else(|| lookup.classify(&folded.ty).size);
        if size == 0 {
            match layout_field(value_type, 1) {
                Some(second) if matches!(second.ty, TypeConstraint::Float { .. }) => {}
                _ => return None,
            }
        } else if size <= InstanceOffsetFields::FLOAT32_STRIDE {
            return None;
        }
        if first.key.name.as_ref() == "value__" && descended {
            return Some(receiver);
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(receiver),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: load.evidence.clone(),
        }))
    }

    /// C# `TryArrayElementAccess` (1922–2020)。
    #[allow(clippy::too_many_arguments)]
    fn try_array_element_access(
        address: &SemanticExpression,
        offset: i64,
        evidence: &EvidenceSet,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
        access_width: i32,
        load_type: Option<&TypeConstraint>,
    ) -> Option<Arc<SemanticExpression>> {
        // NOTE(port): F2 并行落地 `ArrayAddressing::try_rectangular_slot` /
        // `try_slot`（C# 28 / 663）。假定签名：
        // `pub fn try_rectangular_slot(address, offset, definitions, lookup: Option<&dyn …>, context: Option<&TypeKey>)
        //   -> Option<(array, row, column, field_offset, element_type)>`
        // `pub fn try_slot(address, offset, definitions, lookup: Option<&dyn …>, context: Option<&TypeKey>,
        //   cursors: Option<&IndexMap<i32, ArrayByteCursor>>)
        //   -> Option<(array, index, field_offset, element_type)>`
        // 与 `value_type_copy_folding.rs` 本地 `try_slot` 同形（后者返回 Arc 四元组）。
        let (array, index, second, field_offset, element_type) =
            if let Some((array, row, column, field_offset, element_type)) =
                super::array_addressing::ArrayAddressing::try_rectangular_slot(
                    address,
                    offset,
                    definitions,
                    Some(lookup),
                    Some(context),
                )
            {
                (
                    array,
                    row,
                    Some(Arc::new(column)),
                    field_offset,
                    element_type,
                )
            } else {
                match super::array_addressing::ArrayAddressing::try_slot(
                    address,
                    offset,
                    definitions,
                    Some(lookup),
                    Some(context),
                    cursors,
                ) {
                    Some((array, index, field_offset, element_type)) => {
                        (array, index, None, field_offset, element_type)
                    }
                    None => return None,
                }
            };

        if !Self::scalar_element_width_agrees(&element_type, access_width)
            || (matches!(array.ty, TypeConstraint::NativePointer { .. })
                && !Self::pointer_scalar_category_agrees(&element_type, load_type))
        {
            return None;
        }

        let element_key = ArrayAddressing::element_key(&element_type);
        let slot = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: Arc::new(array.clone()),
                index: Arc::new(index),
                second: second.clone(),
                extra_indices: Arc::from(Vec::new()),
            },
            ty: element_type.clone(),
            evidence: evidence.clone(),
        });

        let narrow = access_width > 0
            && matches!(element_type, TypeConstraint::ManagedValue { .. })
            && element_key.as_ref().is_some_and(|narrow_key| {
                lookup
                    .unboxed_instance_size(narrow_key, Some(context))
                    .is_some_and(|element_size| {
                        access_width < element_size
                            && lookup
                                .find_instance_field(narrow_key, field_offset, Some(context))
                                .is_some_and(|scalar| {
                                    !matches!(scalar.ty, TypeConstraint::Float { .. })
                                        && RuntimeStructureQueries::value_byte_size(
                                            &scalar.ty, lookup, context,
                                        ) == Some(access_width)
                                })
                    })
            });

        if field_offset == 0
            && element_key.is_some()
            && matches!(element_type, TypeConstraint::ManagedValue { .. })
            && access_width > 0
            && element_key.as_ref().is_some_and(|whole_key| {
                lookup
                    .unboxed_instance_size(whole_key, Some(context))
                    .is_some_and(|whole_size| access_width >= whole_size)
            })
        {
            return Some(slot);
        }

        if field_offset == 0
            && matches!(element_type, TypeConstraint::ManagedValue { .. })
            && !narrow
        {
            if let Some(leading) = ArrayAddressing::try_leading_reference_field(
                element_key.as_ref(),
                &slot,
                lookup,
                Some(context),
                evidence,
            ) {
                return Some(Arc::new(leading));
            }
            return Some(slot);
        }

        if let Some(typed) = &element_key
            && (matches!(element_type, TypeConstraint::ManagedValue { .. })
                || lookup.is_value_type(typed, Some(context)) != Some(false))
            && let Some(field) = InstanceOffsetFields::resolve(
                typed,
                field_offset,
                &slot,
                lookup,
                Some(context),
                evidence,
                None,
            )
        {
            if matches!(array.ty, TypeConstraint::NativePointer { .. })
                && !Self::pointer_scalar_category_agrees(&field.ty, load_type)
            {
                return None;
            }
            return Some(Arc::new(field));
        }

        if field_offset == 0 && !narrow {
            Some(slot)
        } else {
            None
        }
    }

    /// `ArrayAddressing.IsCollectedCursor` 的本地等价（游标表类型为 IndexMap，
    /// 而 `array_addressing.rs` 的 `is_collected_cursor` 入参为 HashMap + 本族
    /// ArrayByteCursor，类型不一致故本地判键存在）。
    fn is_collected_cursor_local(
        expression: &SemanticExpression,
        cursors: &std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
    ) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if cursors.contains_key(id))
    }

    /// C# `TryAddressField` 的入口包装：复用既有实现（definitions 为稳定快照表）。
    fn try_address_field_entry(
        expression: &Arc<SemanticExpression>,
        context: &TypeKey,
        stable: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        analysis: &LoadMethodAnalysis,
    ) -> Option<Arc<SemanticExpression>> {
        Self::try_address_field(
            expression,
            context,
            stable,
            lookup,
            analysis.equivalent_load_owners.as_ref(),
        )
    }

    /// C# `TryAddress` 的入口包装：复用既有实现。
    fn try_address_entry(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64, EvidenceSet, bool)> {
        Self::try_address(expression)
    }

    /// C# `TrySplatComponent` (2172–2198)。
    fn try_splat_component(
        expression: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static: false,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(
            key.name.as_ref(),
            "x" | "y" | "z" | "w" | "r" | "g" | "b" | "a"
        ) {
            return None;
        }
        let derefed = SemanticDefinitions::deref(receiver, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &derefed.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup") || arguments.len() != 1 {
            return None;
        }
        let broadcast = &arguments[0];
        if matches!(&broadcast.ty, TypeConstraint::Float { width, .. } if *width <= 32) {
            Some(Arc::new(broadcast.clone()))
        } else {
            None
        }
    }

    /// `StableDefinitions` 的普通表快照（try_get 过滤稳定键）。
    /// C# 的 `SemanticDefinitions.Deref` 在此表上跑；本文件既有代码均用此快照。
    fn enforce_wide_read_invariants(
        _context: &TypeKey,
        method: &SemanticMethod,
        original: &SemanticStatement,
        next: &SemanticStatement,
        definitions: &Definitions,
        lane_extracted: &IndexSet<i32>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> SemanticStatement {
        let context = &method.method.declaring_type;
        let SemanticStatementKind::Assign {
            value: original_value,
            ..
        } = &original.kind
        else {
            return next.clone();
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name: original_name,
            access_width: original_width,
            ..
        } = &original_value.kind
        else {
            return next.clone();
        };
        if !matches!(original_name.as_ref(), "load.compound" | "load.unknown") {
            return next.clone();
        }
        let mut next = next.clone();

        if let SemanticStatementKind::Assign { target, value } = &next.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "ssa.select" | "cselect"))
            && original_name.as_ref() == "load.compound"
            && lane_extracted.contains(id)
        {
            return original.clone();
        }

        if let SemanticStatementKind::Assign { target, value } = &next.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && matches!(
                value.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            )
            && matches!(&value.ty, TypeConstraint::Float { width, .. } if *width <= 32)
            && (original_name.as_ref() == "load.compound" || *original_width >= 8)
            && lane_extracted.contains(id)
        {
            return original.clone();
        }
        if let SemanticStatementKind::Assign { target, value } = &next.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && matches!(
                value.kind,
                SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
            )
            && matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width <= 32)
            && (original_name.as_ref() == "load.compound" || *original_width >= 8)
            && lane_extracted.contains(id)
        {
            return original.clone();
        }

        // 宽读目标已按整颗值类型定型、读的是同一类型值开头的字节、且后续只访问落在该宽读内的字段 → 整值拷贝。
        if *original_width > 0
            && let SemanticStatementKind::Assign { target, value } = &next.kind
            && let SemanticExpressionKind::Local { id: prefix_id, .. } = &target.kind
            && let TypeConstraint::ManagedValue {
                ty: prefix_type, ..
            } = &target.ty
            && let SemanticExpressionKind::Field {
                key: prefix_key,
                receiver: Some(prefix_source),
                is_static: false,
            } = &value.kind
            && matches!(&prefix_source.ty, TypeConstraint::ManagedValue { ty: source_type, .. } if TypeKey::same_definition(prefix_type, source_type))
            && Self::field_offset_in_declaring_type(value.as_ref(), lookup, context) == Some(0)
            && RuntimeStructureQueries::value_byte_size(&value.ty, lookup, context)
                .is_some_and(|first_bytes| first_bytes < *original_width)
            && lookup
                .unboxed_instance_size(prefix_type, Some(context))
                .is_some_and(|prefix_size| *original_width <= prefix_size)
            && Self::only_fields_within(method, *prefix_id, i64::from(*original_width), lookup)
        {
            let _ = prefix_key;
            next = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: prefix_source.clone(),
                },
                evidence: next.evidence.clone(),
            };
        }

        // 搬运切出来的一段按整颗值类型定了型：退回外层同类型字段。
        if *original_width > 8
            && let SemanticStatementKind::Assign {
                target: original_target,
                ..
            } = &original.kind
            && let TypeConstraint::ManagedValue { ty: whole_type, .. } = &original_target.ty
            && let SemanticStatementKind::Assign {
                value: whole_value, ..
            } = &next.kind
            && matches!(whole_value.kind, SemanticExpressionKind::Field { .. })
        {
            let mut level = whole_value.clone();
            loop {
                let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } = &level.kind
                else {
                    break;
                };
                if !matches!(receiver.kind, SemanticExpressionKind::Field { .. }) {
                    break;
                }
                let inner_is_whole = matches!(&receiver.ty, TypeConstraint::ManagedValue { ty: inner_type, .. } if TypeKey::same_definition(inner_type, whole_type));
                if inner_is_whole {
                    break;
                }
                level = receiver.clone();
            }
            if !Arc::ptr_eq(&level, whole_value)
                && matches!(&level.ty, TypeConstraint::ManagedValue { ty: level_type, .. } if TypeKey::same_definition(level_type, whole_type))
            {
                next = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: match &next.kind {
                            SemanticStatementKind::Assign { target, .. } => target.clone(),
                            _ => unreachable!(),
                        },
                        value: level,
                    },
                    evidence: next.evidence.clone(),
                };
            }
        }

        // 目标是另一种同尺寸值类型且载体里从起点连续对上每个字段 → 构造该值类型。
        if *original_width > 4
            && let SemanticStatementKind::Assign {
                target: original_target,
                ..
            } = &original.kind
            && let TypeConstraint::ManagedValue {
                ty: reinterpreted, ..
            } = &original_target.ty
            && let SemanticStatementKind::Assign { target, value } = &next.kind
            && let SemanticExpressionKind::Field {
                key: leading_key,
                receiver: Some(carrier),
                is_static: false,
            } = &value.kind
        {
            let carried = match &carrier.ty {
                TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                _ => leading_key.declaring_type.clone(),
            };
            if !TypeKey::same_definition(reinterpreted, &carried)
                && !is_primitive_value_type(reinterpreted)
                && lookup.unboxed_instance_size(reinterpreted, Some(context))
                    == Some(*original_width)
                && let Some(reinterpret_start) =
                    Self::field_offset_in_declaring_type(value, lookup, context)
                && let Some(wanted_fields) =
                    lookup.value_type_instance_fields(reinterpreted, Some(context))
                && !wanted_fields.is_empty()
                && !ValueImageDecoding::is_enum_layout(&wanted_fields)
                && let Some(carried_fields) = Self::carried_fields(
                    &carried,
                    reinterpret_start,
                    &wanted_fields,
                    lookup,
                    context,
                )
            {
                let arguments: Vec<SemanticExpression> = carried_fields
                    .iter()
                    .map(|field| SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: field.key.clone(),
                            receiver: Some(carrier.clone()),
                            is_static: false,
                        },
                        ty: field.ty.clone(),
                        evidence: value.evidence.clone(),
                    })
                    .collect();
                next = SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::NewObject {
                                object_type: reinterpreted.clone(),
                                arguments: Arc::from(arguments),
                                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                                members: Arc::from(Vec::<FieldKey>::new()),
                                collection_items: Arc::from(Vec::<
                                    khymics_core::ir::CollectionInitializerItem,
                                >::new(
                                )),
                            },
                            ty: original_target.ty.clone(),
                            evidence: value.evidence.clone(),
                        }),
                    },
                    evidence: next.evidence.clone(),
                };
            }
        }

        // 整宽写进帧的宽读不能收窄成标量字段，否则帧其余字节失去来源。
        if *original_width > 4
            && let SemanticStatementKind::Assign {
                target: original_target,
                ..
            } = &original.kind
            && let SemanticExpressionKind::Local { id: wide_id, .. } = &original_target.kind
            && let SemanticStatementKind::Assign {
                value: narrow_value,
                ..
            } = &next.kind
            && matches!(narrow_value.kind, SemanticExpressionKind::Field { .. })
            && Self::scalar_byte_width(&narrow_value.ty)
                .is_some_and(|narrow_bytes| narrow_bytes < *original_width)
            && Self::stored_whole_into_frame(method, *wide_id, *original_width, definitions)
        {
            return original.clone();
        }

        next
    }

    fn scalar_byte_width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
            TypeConstraint::Float { width, .. } if *width > 0 => Some(*width / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
                _ => None,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => Some(8),
            _ => None,
        }
    }

    /// 值类型局部 T 被赋了另一种值类型 S 的值时，沿 S 偏移 0 的值类型字段链投影出 T；
    /// 或单字段结构体的值局部被赋了同型唯一字段时还原为整值拷贝。
    fn project_leading_field_on_value_mismatch(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> (SemanticMethod, i32) {
        let mut folded = 0;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    statements.push(statement.clone());
                    continue;
                };
                // 单字段结构体：局部类型与字段宿主同型、字段宽==整型体积、且是偏移 0 的字段 → 整值拷贝。
                if let SemanticExpressionKind::Local { .. } = &target.kind
                    && let TypeConstraint::ManagedValue {
                        ty: single_owner, ..
                    } = &target.ty
                    && let SemanticExpressionKind::Field {
                        key: single_key,
                        receiver: Some(field_receiver),
                        is_static: false,
                    } = &value.kind
                {
                    let source_owner = match &field_receiver.ty {
                        TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                        TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
                        _ => None,
                    };
                    if let Some(source_owner) = source_owner
                        && TypeKey::same_definition(single_owner, &source_owner)
                        && lookup
                            .unboxed_instance_size(single_owner, Some(context))
                            .is_some_and(|single_size| {
                                FrameSlotPromotion::width(&value.ty) == Some(single_size)
                            })
                        && lookup
                            .find_instance_field(single_owner, 0, Some(context))
                            .is_some_and(|head| head.key.name == single_key.name)
                    {
                        let new_value =
                            if matches!(field_receiver.ty, TypeConstraint::ManagedReference { .. })
                            {
                                Arc::new(SemanticExpression {
                                    kind: SemanticExpressionKind::Unary {
                                        operator: Arc::from("cast"),
                                        operand: field_receiver.clone(),
                                    },
                                    ty: target.ty.clone(),
                                    evidence: value.evidence.clone(),
                                })
                            } else {
                                field_receiver.clone()
                            };
                        statements.push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: new_value,
                            },
                            evidence: statement.evidence.clone(),
                        });
                        folded += 1;
                        changed = true;
                        continue;
                    }
                }

                if let SemanticExpressionKind::Local { .. } = &target.kind
                    && let TypeConstraint::ManagedValue { ty: wanted, .. } = &target.ty
                    && let TypeConstraint::ManagedValue { ty: given, .. } = &value.ty
                    && !TypeKey::same_definition(wanted, given)
                    && let Some(projected) =
                        Self::leading_field_of_type(value, given, wanted, lookup, context)
                {
                    statements.push(SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: projected,
                        },
                        evidence: statement.evidence.clone(),
                    });
                    folded += 1;
                    changed = true;
                    continue;
                }

                statements.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(statements),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if rewritten.is_empty() {
            (method, folded)
        } else {
            (
                SemanticReachability::keep_reachable(&method, &rewritten),
                folded,
            )
        }
    }

    fn leading_field_of_type(
        value: &Arc<SemanticExpression>,
        owner: &TypeKey,
        wanted: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = value.clone();
        let mut owner = owner.clone();
        for _ in 0..4 {
            let leading = lookup.find_instance_field(&owner, 0, Some(context))?;
            let TypeConstraint::ManagedValue { ty: inner, .. } = &leading.ty else {
                return None;
            };
            current = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: leading.key.clone(),
                    receiver: Some(current),
                    is_static: false,
                },
                ty: leading.ty.clone(),
                evidence: value.evidence.clone(),
            });
            if TypeKey::same_definition(inner, wanted) {
                return Some(current);
            }
            owner = inner.clone();
        }
        None
    }

    fn collect_scalar_use_types(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> IndexMap<i32, TypeConstraint> {
        let context = &method.method.declaring_type;
        let mut candidates: IndexMap<i32, Option<TypeConstraint>> = IndexMap::new();
        fn record(
            candidates: &mut IndexMap<i32, Option<TypeConstraint>>,
            expr: &SemanticExpression,
            expected: &TypeConstraint,
        ) {
            if !matches!(expr.kind, SemanticExpressionKind::Local { .. })
                || !matches!(expr.ty, TypeConstraint::Unknown { .. })
            {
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
            let SemanticExpressionKind::Local { id, .. } = &expr.kind else {
                return;
            };
            match candidates.get(id) {
                None => {
                    candidates.insert(*id, Some(expected.clone()));
                }
                Some(Some(existing)) => {
                    if !TypeConstraintShape::same(Some(existing), Some(expected)) {
                        candidates.insert(*id, None);
                    }
                }
                Some(None) => {}
            }
        }

        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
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
                record(&mut candidates, value, &target.ty);
            }
            for expr in SemanticExpressionWalk::all_statement(statement) {
                match &expr.kind {
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } if !parameter_types.is_empty() => {
                        for (arg, param) in arguments.iter().zip(parameter_types.iter()) {
                            record(&mut candidates, arg, param);
                        }
                    }
                    SemanticExpressionKind::NewObject { arguments, .. }
                        if !arguments.is_empty() =>
                    {
                        // NOTE(port): C# 经 lookup 双 trait 取构造形参；Rust 侧 IConstructorSignatureLookup
                        // 未单独传入，ExpectedNewObjectParameterTypes 的构造器分支取不到——成员/布局分支照常。
                        if let Some(expected) =
                            Self::expected_new_object_parameter_types(&expr, lookup, context, None)
                        {
                            for (arg, param) in arguments.iter().zip(expected.iter()) {
                                record(&mut candidates, arg, param);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        candidates
            .into_iter()
            .filter_map(|(id, ty)| ty.map(|ty| (id, ty)))
            .collect()
    }

    fn expected_new_object_parameter_types(
        created: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        constructors: Option<&dyn super::semantic_resolvers::IConstructorSignatureLookup>,
    ) -> Option<Arc<[TypeConstraint]>> {
        let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            ..
        } = &created.kind
        else {
            return None;
        };
        if !parameter_types.is_empty() {
            return Some(parameter_types.clone());
        }
        if arguments.is_empty() {
            return None;
        }
        if !members.is_empty() {
            let mut result: Vec<TypeConstraint> = Vec::with_capacity(arguments.len());
            for (i, member) in members.iter().enumerate() {
                if i >= arguments.len() {
                    return None;
                }
                let binding =
                    lookup.find_instance_field_by_name(object_type, &member.name, Some(context))?;
                result.push(binding.ty);
            }
            if result.len() != arguments.len() {
                return None;
            }
            return Some(Arc::from(result));
        }
        if let Some(ctor_params) = constructors
            .and_then(|c| c.constructor_parameter_types(object_type, arguments.len() as i32))
            && !ctor_params.is_empty()
        {
            return Some(ctor_params);
        }
        // NOTE(port): IValueTypePartLookup 双 trait 在 Rust 侧不可用（lookup 只带 IInstanceFieldLookup），
        // 该分支按 C#「lookup is not IValueTypePartLookup」返回空。
        None
    }

    fn effective_load_type(
        load_type: &TypeConstraint,
        expected_scalar_type: Option<&TypeConstraint>,
    ) -> Option<TypeConstraint> {
        if matches!(load_type, TypeConstraint::Unknown { .. }) {
            expected_scalar_type.cloned()
        } else {
            Some(load_type.clone())
        }
    }

    fn pointer_scalar_category_agrees(
        element_type: &TypeConstraint,
        load_type: Option<&TypeConstraint>,
    ) -> bool {
        match (element_type, load_type) {
            (
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. },
                Some(TypeConstraint::Float { .. }),
            ) => false,
            (
                TypeConstraint::Float { .. },
                Some(TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }),
            ) => false,
            (
                TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::Float { .. },
                Some(TypeConstraint::ManagedValue { .. }),
            ) => false,
            _ => true,
        }
    }

    fn address_chain_receiver(
        receiver: &Arc<SemanticExpression>,
        address_bases: &IndexSet<i32>,
        definitions: &Definitions,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = receiver.clone();
        let mut offset: i64 = 0;
        let mut guarded = false;
        for _ in 0..6 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let Some(defined) = definitions.get(id) else {
                break;
            };
            let Some((owner, step, _, _)) = Self::try_address(defined) else {
                break;
            };
            guarded |= address_bases.contains(id);
            offset += step;
            current = owner;
        }
        if guarded && offset > 0 {
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ptr.add"),
                    arguments: Arc::from(vec![
                        SemanticExpression::clone(&*current),
                        SemanticExpression::constant(
                            khymics_core::ir::ConstValue::I64(offset),
                            TypeConstraint::Integer {
                                width: 64,
                                signedness: Signedness::Signed,
                                evidence: receiver.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            receiver.evidence.clone(),
                        ),
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width: 0,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::new()),
                    argument_registers: Arc::from(Vec::new()),
                    usage_method: None,
                    usage_field: None,
                },
                ty: receiver.ty.clone(),
                evidence: receiver.evidence.clone(),
            }))
        } else {
            None
        }
    }

    fn try_address_field(
        expression: &Arc<SemanticExpression>,
        context: &TypeKey,
        definitions: &Definitions,
        lookup: &dyn IInstanceFieldLookup,
        equivalent_load_owners: Option<&IndexMap<(String, i64), TypeKey>>,
    ) -> Option<Arc<SemanticExpression>> {
        let (owner_expression, offset, evidence, _) = Self::try_address(expression)?;
        // C# 经 lookup 的静态面判 klass 位移。
        if RuntimeStructureQueries::is_klass_pointer_displacement(offset, lookup.static_fields_lookup())
            && Self::address_field_owners(&owner_expression, definitions)
                .iter()
                .any(|candidate| {
                    RuntimeStructureQueries::is_klass_pointer(candidate, definitions)
                        || RuntimeStructureQueries::is_runtime_method_info(candidate, definitions)
                })
        {
            return None;
        }

        for candidate in Self::address_field_owners(&owner_expression, definitions) {
            if ArrayAddressing::is_array_typed(&candidate, definitions) && offset >= 32 {
                return None;
            }
            if RuntimeStructureQueries::is_klass_pointer(&candidate, definitions) {
                continue;
            }
            let Some(owner) = LoadOwnerAnalysis::owner_type(
                &candidate,
                definitions,
                Some(context),
                None,
                None,
                Some(lookup),
                equivalent_load_owners,
            ) else {
                continue;
            };
            let Some(resolved) = InstanceOffsetFields::resolve(
                &owner,
                offset,
                &candidate,
                lookup,
                Some(context),
                &evidence,
                None,
            ) else {
                continue;
            };
            if !Self::is_address_taken_field(&resolved.ty) {
                continue;
            }
            return Some(Arc::new(resolved));
        }
        None
    }

    fn is_address_taken_field(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedValue { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::Enum { .. }
        )
    }

    fn address_field_owners(
        owner: &Arc<SemanticExpression>,
        definitions: &Definitions,
    ) -> Vec<Arc<SemanticExpression>> {
        let mut result = vec![owner.clone()];
        if let SemanticExpressionKind::Field {
            receiver: Some(inner),
            is_static: false,
            ..
        } = &owner.kind
            && matches!(owner.ty, TypeConstraint::ManagedValue { .. })
        {
            result.push(inner.clone());
        }
        let bound = SemanticDefinitions::deref(owner, definitions);
        if !Arc::ptr_eq(&bound, owner) {
            result.push(bound.clone());
            if let SemanticExpressionKind::Field {
                receiver: Some(nested),
                is_static: false,
                ..
            } = &bound.kind
                && matches!(bound.ty, TypeConstraint::ManagedValue { .. })
            {
                result.push(nested.clone());
            }
        }
        result
    }

    /// 把「地址表达式」剥成 (宿主, 常量偏移, 证据, 是否剥过一层)。
    fn try_address(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64, EvidenceSet, bool)> {
        let mut owner = expression.clone();
        let mut offset: i64 = 0;
        let mut evidence = expression.evidence.clone();
        let mut peeled = false;
        loop {
            match &owner.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add") => {
                    if let Some(positive) = RuntimeStructureQueries::try_constant(right) {
                        offset += positive;
                        owner = left.clone();
                    } else if let Some(reversed) = RuntimeStructureQueries::try_constant(left) {
                        offset += reversed;
                        owner = right.clone();
                    } else {
                        break;
                    }
                    evidence = owner.evidence.clone();
                    peeled = true;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "-" | "sub") => {
                    let Some(negative) = RuntimeStructureQueries::try_constant(right) else {
                        break;
                    };
                    offset -= negative;
                    owner = left.clone();
                    evidence = owner.evidence.clone();
                    peeled = true;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "ptr.add" | "arm64.add" | "arm64.store_writeback" | "arm64.address_writeback"
                ) && arguments.len() >= 2 =>
                {
                    if let Some(intrinsic_offset) =
                        RuntimeStructureQueries::try_constant(&arguments[1])
                    {
                        offset += intrinsic_offset;
                        owner = Arc::new(arguments[0].clone());
                    } else if matches!(name.as_ref(), "ptr.add" | "arm64.add")
                        && let Some(swapped_offset) =
                            RuntimeStructureQueries::try_constant(&arguments[0])
                    {
                        offset += swapped_offset;
                        owner = Arc::new(arguments[1].clone());
                    } else {
                        break;
                    }
                    evidence = owner.evidence.clone();
                    peeled = true;
                }
                _ => break,
            }
        }
        if peeled {
            Some((owner, offset, evidence, true))
        } else {
            None
        }
    }

    fn stored_whole_into_frame(
        method: &SemanticMethod,
        local: i32,
        width: i32,
        definitions: &Definitions,
    ) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| {
                let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                else {
                    return false;
                };
                if !matches!(name.as_ref(), "store.compound" | "store.unknown")
                    || *access_width < width
                    || !matches!(arguments.len(), 2 | 3)
                {
                    return false;
                }
                if !matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == local) {
                    return false;
                }
                let (root, _) = FrameAddresses::try_flatten(&arguments[1], definitions, None, false);
                let SemanticExpressionKind::Local { id: root_id, .. } = &root.kind else {
                    return false;
                };
                let Some(root_definition) = definitions.get(root_id) else {
                    return false;
                };
                FramePointerAddressFolding::is_lost_stack_allocation(root_definition)
            })
    }

    fn only_fields_within(
        method: &SemanticMethod,
        id: i32,
        width: i64,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let mut receivers = 0;
            for node in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    is_static: false,
                    ..
                } = &node.kind
                    && matches!(&receiver.kind, SemanticExpressionKind::Local { id: receiver_id, .. } if *receiver_id == id)
                {
                    let Some(offset) = Self::field_offset_in_declaring_type(
                        &node,
                        lookup,
                        &method.method.declaring_type,
                    ) else {
                        return false;
                    };
                    let Some(bytes) = RuntimeStructureQueries::value_byte_size(
                        &node.ty,
                        lookup,
                        &method.method.declaring_type,
                    ) else {
                        return false;
                    };
                    if offset + i64::from(bytes) > width {
                        return false;
                    }
                    receivers += 1;
                }
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &node.kind
                    && name.as_ref() == "load.compound_part"
                    && *access_width > 0
                    && arguments.len() == 2
                    && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id: lane_owner, .. } if *lane_owner == id)
                {
                    let Some(lane) = RuntimeStructureQueries::try_constant(&arguments[1]) else {
                        return false;
                    };
                    if (lane + 1) * i64::from(*access_width) > width {
                        return false;
                    }
                    receivers += 1;
                }
            }
            let mentions = SemanticExpressionWalk::all_statement(statement)
                .iter()
                .filter(|node| {
                    matches!(&node.kind, SemanticExpressionKind::Local { id: seen, .. } if *seen == id)
                })
                .count() as i32;
            let assigned = if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id)
            {
                1
            } else {
                0
            };
            if mentions - assigned != receivers {
                return false;
            }
        }
        true
    }

    fn field_offset_in_declaring_type(
        field: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i64> {
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return None;
        };
        match lookup.value_type_instance_fields(&key.declaring_type, Some(context)) {
            Some(fields) => fields
                .iter()
                .find(|candidate| candidate.key.name == key.name)
                .map(|found| i64::from(found.offset)),
            None => lookup.instance_field_offset(key),
        }
    }

    fn carried_fields(
        carried: &TypeKey,
        start: i64,
        wanted: &[super::semantic_resolvers::ValueTypeField],
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Vec<super::semantic_resolvers::InstanceFieldBinding>> {
        let value_fields = lookup.value_type_instance_fields(carried, Some(context));
        if value_fields.is_none() && lookup.is_value_type(carried, Some(context)) != Some(false) {
            return None;
        }
        let mut wanted_sorted: Vec<&super::semantic_resolvers::ValueTypeField> =
            wanted.iter().collect();
        wanted_sorted.sort_by_key(|field| field.offset);
        let mut found: Vec<super::semantic_resolvers::InstanceFieldBinding> =
            Vec::with_capacity(wanted.len());
        for field in wanted_sorted {
            let offset = start + i64::from(field.offset);
            let matched = match &value_fields {
                Some(fields) => fields
                    .iter()
                    .find(|candidate| {
                        i64::from(candidate.offset) == offset
                            && TypeConstraintShape::same(Some(&candidate.ty), Some(&field.ty))
                    })
                    .map(
                        |value_field| super::semantic_resolvers::InstanceFieldBinding {
                            key: value_field.key.clone(),
                            ty: value_field.ty.clone(),
                        },
                    ),
                None => lookup
                    .find_instance_field(carried, offset, Some(context))
                    .filter(|instance_field| {
                        TypeConstraintShape::same(Some(&instance_field.ty), Some(&field.ty))
                    }),
            };
            found.push(matched?);
        }
        Some(found)
    }

    pub fn store_base_index(statement: &SemanticStatement) -> Option<usize> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        if let Some(known) = statement.known_address_start() {
            return Some(known as usize);
        }
        let address_count = if arguments.len() >= 3
            && SemanticConstants::try_int64(arguments.last().unwrap()).is_some()
        {
            2
        } else {
            1
        };
        Some(arguments.len() - address_count)
    }
}

fn opt_arc_eq(
    left: &Option<Arc<SemanticExpression>>,
    right: &Option<Arc<SemanticExpression>>,
) -> bool {
    match (left, right) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

fn with_call_receiver(
    call: &Arc<SemanticExpression>,
    receiver: Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Call {
        method,
        display_name,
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
        ..
    } = &call.kind
    else {
        return call.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Call {
            method: method.clone(),
            display_name: display_name.clone(),
            receiver: Some(receiver),
            arguments: arguments.clone(),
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
