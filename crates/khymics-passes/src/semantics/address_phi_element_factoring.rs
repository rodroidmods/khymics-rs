//! Port of `Khymics.Decompiler/Semantics/AddressPhiElementFactoring.cs` (330 lines).
//!
//! clang 把 `(c ? a : b)[j].x = v` 写成「各条来路各算一次元素字段的地址、汇合后写一次」。
//! 每次赋值经元素寻址（`ArrayAddressing.TrySlot`）解成（数组ᵢ，下标，字段位移）后，
//! 插 `Q = 数组ᵢ` 并把每次赋值改成同一棵规范地址 `Q + (下标 × 元素体积 + 32 + 字段位移)`。
//!
//! `Apply` 前置分析（赋值点/出现次数/访存基址/覆盖分析）与 `MemoryBase`、`ElementSize`
//! 已落地；插入 Q 并改写规范地址的主体（C# 88–298）已逐行移植：逐块局部赋值下标表、
//! 共享 Q 与每块最早站点插入、规范地址 `(Q + 下标×体积) + (32+字段位移)`。
//! NOTE(port): `ArrayAddressing::try_slot`/`collect_byte_cursors` 由 F2 并行落地，
//! 以 spec 名调用（签名假定见 UnknownLoad 报告：四元组 + IndexMap 游标表）。
//! `SemanticDump::expression` 未落地，Trace 路径以 Debug 近似。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::definition_coverage::DefinitionCoverage;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;

pub struct AddressPhiElementFactoringResult {
    pub method: SemanticMethod,
    pub factored: i32,
}

pub struct AddressPhiElementFactoring;

impl AddressPhiElementFactoring {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> AddressPhiElementFactoringResult {
        let Some(lookup) = lookup else {
            return AddressPhiElementFactoringResult {
                method,
                factored: 0,
            };
        };
        let _ = lookup;

        // 前置分析（C# Apply 前半）：赋值点、出现次数、访存基址使用、未被定义覆盖的局部。
        let mut assigns: IndexMap<i32, Vec<(i32, usize)>> = IndexMap::new();
        let mut occurrences: IndexMap<i32, i32> = IndexMap::new();
        let mut base_uses: IndexMap<i32, i32> = IndexMap::new();
        let mut max_local = 0;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigns.entry(*id).or_default().push((block.id, index));
                }
                let written_local = match &statement.kind {
                    SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        Some(target.clone())
                    }
                    _ => None,
                };
                for root in SemanticExpressionWalk::roots(statement) {
                    for local in SemanticExpressionWalk::all(Some(&root)) {
                        if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                            max_local = max_local.max(*id);
                            if written_local
                                .as_ref()
                                .is_some_and(|written| Arc::ptr_eq(written, &local))
                            {
                                continue;
                            }
                            *occurrences.entry(*id).or_insert(0) += 1;
                        }
                    }
                }
                if let Some(base) = Self::memory_base(statement)
                    && let SemanticExpressionKind::Local { id, .. } = &base.kind
                {
                    *base_uses.entry(*id).or_insert(0) += 1;
                }
            }
        }

        let definitions = SemanticDefinitions::collect(&method);
        let uncovered = DefinitionCoverage::uncovered(&method);
        let by_ref = SemanticDefinitions::by_ref_arguments(&method, None);
        let mut address_or_lambda: IndexSet<i32> = uncovered.iter().copied().collect();
        address_or_lambda.extend(by_ref.iter().copied());
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            match &node.kind {
                SemanticExpressionKind::AddressOf { target }
                    if matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. }) =>
                {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        address_or_lambda.insert(*id);
                    }
                }
                SemanticExpressionKind::Lambda { body, graph, .. }
                    if !body.is_empty() || graph.is_some() =>
                {
                    for statement in node.body_statements() {
                        for local in SemanticExpressionWalk::all_statement(statement) {
                            if let SemanticExpressionKind::Local { id, .. } = &local.kind {
                                address_or_lambda.insert(*id);
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let context = &method.method.declaring_type;
        let trace = crate::cached_env!("IL2CPP_TRACE_PHI_ELEMENT") == Some("1");

        // 每块内每个局部被赋值的语句下标（C# 88–106）。
        let mut block_local_assign_indices: IndexMap<i32, IndexMap<i32, Vec<usize>>> =
            IndexMap::new();
        for block in &method.blocks {
            let mut per_local: IndexMap<i32, Vec<usize>> = IndexMap::new();
            for (stmt_idx, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    per_local.entry(*id).or_default().push(stmt_idx);
                }
            }
            block_local_assign_indices.insert(block.id, per_local);
        }

        // NOTE(port): F2 并行落地 `ArrayAddressing::collect_byte_cursors`（签名假定同 UnknownLoad）。
        let cursors = super::array_addressing::ArrayAddressing::collect_byte_cursors(&method);
        // inserts / sharedInserts / replaced 以语句在块内的 (block, index) 定位（引用相等在 Rust 无对应，
        // 用 (块号, 语句下标) 键等价：赋值语句在方法内唯一）。
        let mut inserts: IndexMap<(i32, usize), Vec<SemanticStatement>> = IndexMap::new();
        let mut shared: IndexMap<String, Arc<SemanticExpression>> = IndexMap::new();
        let mut shared_inserts: IndexMap<
            (i32, i32),
            (
                usize,
                (i32, usize),
                Arc<SemanticExpression>,
                SemanticExpression,
            ),
        > = IndexMap::new();
        let mut replaced: IndexMap<(i32, usize), SemanticStatement> = IndexMap::new();
        let mut factored = 0i32;
        let mut max_local = max_local;

        for (id, sites) in assigns.iter() {
            let id = *id;
            if sites.len() < 2
                || definitions.contains_key(&id)
                || address_or_lambda.contains(&id)
                || base_uses.get(&id).copied().unwrap_or(0) == 0
                || base_uses.get(&id).copied().unwrap_or(0)
                    != occurrences.get(&id).copied().unwrap_or(0)
            {
                continue;
            }

            let mut slots: Vec<(SemanticExpression, SemanticExpression, i64, TypeConstraint)> =
                Vec::new();
            let mut failed = false;
            for (site_block, site_index) in sites.iter() {
                let assign_value = Self::assign_value_at(&method, *site_block, *site_index);
                let Some(value) = assign_value else {
                    failed = true;
                    break;
                };
                match super::array_addressing::ArrayAddressing::try_slot(
                    &value,
                    0,
                    &definitions,
                    Some(lookup),
                    Some(context),
                    Some(&cursors),
                ) {
                    Some((array, index, field_offset, element)) => {
                        slots.push((array, index, field_offset, element));
                    }
                    None => {
                        if trace {
                            eprintln!(
                                "[phi-element] {} #{}: 解不出 {:?}",
                                method.method, id, value
                            );
                        }
                        failed = true;
                        break;
                    }
                }
            }
            if failed {
                slots.clear();
            }
            if trace && !slots.is_empty() {
                for slot in &slots {
                    eprintln!(
                        "[phi-element] {} #{}: {:?}[{:?}] +{} {:?}",
                        method.method, id, slot.0, slot.1, slot.2, slot.3
                    );
                }
            }

            if slots.len() != sites.len() {
                continue;
            }
            let size = match Self::element_size(&slots[0].3, lookup, context) {
                Some(size) => size,
                None => continue,
            };
            let consistent = slots.iter().skip(1).all(|slot| {
                SemanticDefinitions::structurally_equal(
                    &Arc::new(slot.1.clone()),
                    &Arc::new(slots[0].1.clone()),
                ) && slot.2 == slots[0].2
                    && TypeConstraintShape::same(Some(&slot.3), Some(&slots[0].3))
            });
            if !consistent {
                continue;
            }
            let index_mentions_id = SemanticExpressionWalk::all(Some(&Arc::new(slots[0].1.clone())))
                .iter()
                .any(|item| matches!(&item.kind, SemanticExpressionKind::Local { id: used, .. } if *used == id));
            if index_mentions_id {
                continue;
            }

            let basis: Arc<SemanticExpression> = if slots.iter().skip(1).all(|slot| {
                SemanticDefinitions::structurally_equal(
                    &Arc::new(slot.0.clone()),
                    &Arc::new(slots[0].0.clone()),
                )
            }) {
                Arc::new(slots[0].0.clone())
            } else {
                let array_type: TypeConstraint = if ManagedArrayType::is_array(&slots[0].0.ty) {
                    slots[0].0.ty.clone()
                } else if let Some(created) = ManagedArrayType::try_create(&slots[0].3) {
                    TypeConstraint::ManagedReference {
                        ty: Some(created),
                        evidence: slots[0].0.evidence.clone(),
                    }
                } else {
                    continue;
                };

                let mut distinct_blocks: IndexSet<i32> = IndexSet::new();
                for (site_block, _) in sites.iter() {
                    distinct_blocks.insert(*site_block);
                }
                let mut can_share = distinct_blocks.len() == sites.len();
                for (position, (site_block, site_index)) in sites.iter().enumerate() {
                    if !can_share {
                        break;
                    }
                    let per_local = &block_local_assign_indices[site_block];
                    let array_expr = &slots[position].0;
                    let reads_memory =
                        SemanticExpressionWalk::all(Some(&Arc::new(array_expr.clone())))
                            .iter()
                            .any(|node| match &node.kind {
                                SemanticExpressionKind::Field { .. }
                                | SemanticExpressionKind::ArrayElement { .. }
                                | SemanticExpressionKind::Dereference { .. }
                                | SemanticExpressionKind::Call { .. }
                                | SemanticExpressionKind::NewObject { .. } => true,
                                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                                    name.starts_with("load.")
                                }
                                SemanticExpressionKind::Local { .. } => {
                                    matches!(node.ty, TypeConstraint::ManagedByRef { .. })
                                }
                                SemanticExpressionKind::Parameter { .. } => {
                                    matches!(node.ty, TypeConstraint::ManagedByRef { .. })
                                }
                                _ => false,
                            });
                    let rewritten_after_site =
                        SemanticExpressionWalk::all(Some(&Arc::new(array_expr.clone())))
                            .iter()
                            .any(|node| {
                                let SemanticExpressionKind::Local { id: local_id, .. } = &node.kind
                                else {
                                    return false;
                                };
                                per_local.get(local_id).is_some_and(|indices| {
                                    indices.len() > 1
                                        || indices.first().is_some_and(|first| *first > *site_index)
                                })
                            });
                    if reads_memory || rewritten_after_site {
                        can_share = false;
                    }
                }

                let key = if can_share {
                    let mut entries: Vec<(i32, String)> = sites
                        .iter()
                        .enumerate()
                        .map(|(position, (site_block, _))| {
                            (*site_block, format!("{:?}", slots[position].0))
                        })
                        .collect();
                    entries.sort();
                    entries.dedup();
                    entries
                        .into_iter()
                        .map(|(block_id, array)| format!("{block_id}:{array}"))
                        .collect::<Vec<_>>()
                        .join(";")
                } else {
                    format!("unique:{id}")
                };
                let chosen = shared
                    .entry(key)
                    .or_insert_with(|| {
                        max_local += 1;
                        Arc::new(SemanticExpression::local(
                            max_local,
                            Some(Arc::from("array")),
                            array_type.clone(),
                            slots[0].0.evidence.clone(),
                        ))
                    })
                    .clone();

                for (site, (site_block, site_index)) in sites.iter().enumerate() {
                    if can_share {
                        let insert_key = (chosen_local_id(&chosen), *site_block);
                        let replace_existing = !shared_inserts.contains_key(&insert_key)
                            || *site_index < shared_inserts[&insert_key].0;
                        if replace_existing {
                            shared_inserts.insert(
                                insert_key,
                                (
                                    *site_index,
                                    (*site_block, *site_index),
                                    chosen.clone(),
                                    slots[site].0.clone(),
                                ),
                            );
                        }
                    } else {
                        inserts.entry((*site_block, *site_index)).or_default().push(
                            SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: chosen.clone(),
                                    value: Arc::new(slots[site].0.clone()),
                                },
                                evidence: Self::assign_statement_at(
                                    &method,
                                    *site_block,
                                    *site_index,
                                )
                                .evidence
                                .clone(),
                            },
                        );
                    }
                }
                chosen
            };

            let evidence = Self::assign_statement_at(&method, sites[0].0, sites[0].1)
                .evidence
                .clone();
            let integer = TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            };
            let scaled = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("*"),
                    left: Arc::new(slots[0].1.clone()),
                    right: Arc::new(SemanticExpression::constant(
                        khymics_core::ir::ConstValue::I64(size),
                        integer.clone(),
                        evidence.clone(),
                    )),
                },
                ty: integer.clone(),
                evidence: evidence.clone(),
            });
            let within = Arc::new(SemanticExpression::constant(
                khymics_core::ir::ConstValue::I64(
                    i64::from(ManagedArrayType::VECTOR_OFFSET) + slots[0].2,
                ),
                integer.clone(),
                evidence.clone(),
            ));
            for (site_block, site_index) in sites.iter() {
                let original = Self::assign_statement_at(&method, *site_block, *site_index);
                let SemanticStatementKind::Assign { target, value } = &original.kind else {
                    continue;
                };
                let rewritten_value = Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Binary {
                                operator: Arc::from("+"),
                                left: basis.clone(),
                                right: scaled.clone(),
                            },
                            ty: value.ty.clone(),
                            evidence: value.evidence.clone(),
                        }),
                        right: within.clone(),
                    },
                    ty: value.ty.clone(),
                    evidence: value.evidence.clone(),
                });
                replaced.insert(
                    (*site_block, *site_index),
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: rewritten_value,
                        },
                        evidence: original.evidence.clone(),
                    },
                );
            }
            factored += 1;
        }

        if factored == 0 {
            return AddressPhiElementFactoringResult {
                method,
                factored: 0,
            };
        }

        for (_, (target_block, target_index), chosen, array_expr) in shared_inserts.values() {
            inserts
                .entry((*target_block, *target_index))
                .or_default()
                .push(SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: chosen.clone(),
                        value: Arc::new(array_expr.clone()),
                    },
                    evidence: Self::assign_statement_at(&method, *target_block, *target_index)
                        .evidence
                        .clone(),
                });
        }

        let mut rewritten_blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if !block
                .statements
                .iter()
                .enumerate()
                .any(|(index, _)| replaced.contains_key(&(block.id, index)))
            {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                if let Some(before) = inserts.get(&(block.id, index)) {
                    statements.extend(before.iter().cloned());
                }
                statements.push(
                    replaced
                        .get(&(block.id, index))
                        .cloned()
                        .unwrap_or_else(|| statement.clone()),
                );
            }
            rewritten_blocks.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(statements),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        AddressPhiElementFactoringResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten_blocks),
            factored,
        }
    }

    fn assign_statement_at(
        method: &SemanticMethod,
        block_id: i32,
        index: usize,
    ) -> SemanticStatement {
        method
            .blocks
            .iter()
            .find(|b| b.id == block_id)
            .and_then(|b| b.statements.get(index).cloned())
            .expect("assign site exists")
    }

    fn assign_value_at(
        method: &SemanticMethod,
        block_id: i32,
        index: usize,
    ) -> Option<SemanticExpression> {
        let statement = method
            .blocks
            .iter()
            .find(|b| b.id == block_id)
            .and_then(|b| b.statements.get(index))?;
        match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => Some(SemanticExpression::clone(value)),
            _ => None,
        }
    }

    /// 访存语句的基址位：`store.unknown(v, 基址[, 位移])`、`store.compound(v…, 基址[, 位移])`、`x = load.*(基址[, 位移])`。
    fn memory_base(statement: &SemanticStatement) -> Option<SemanticExpression> {
        if let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
            && matches!(name.as_ref(), "store.unknown" | "store.compound")
            && arguments.len() >= 2
        {
            let address_count = if arguments.len() >= 3
                && SemanticConstants::try_int64(arguments.last().unwrap()).is_some()
            {
                2
            } else {
                1
            };
            return Some(arguments[arguments.len() - address_count].clone());
        }
        if let SemanticStatementKind::Assign { value, .. } = &statement.kind
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &value.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && !arguments.is_empty()
        {
            return Some(arguments[0].clone());
        }
        None
    }

    fn element_size(
        element: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i64> {
        match element {
            TypeConstraint::ManagedValue { ty, .. } => lookup
                .unboxed_instance_size(ty, Some(context))
                .map(i64::from),
            TypeConstraint::ManagedReference { ty: Some(ty), .. }
                if lookup.is_value_type(ty, Some(context)) == Some(true) =>
            {
                lookup
                    .unboxed_instance_size(ty, Some(context))
                    .map(i64::from)
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Float { width, .. } => Some(i64::from(width / 8)),
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } if *width >= 8 => Some(i64::from(width / 8)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => {
                    Some(i64::from((*width / 8).max(1)))
                }
                _ => None,
            },
            _ => None,
        }
    }
}

fn chosen_local_id(chosen: &Arc<SemanticExpression>) -> i32 {
    match &chosen.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

#[allow(dead_code)]
fn _arc_marker(_: &Arc<SemanticExpression>) {}
