//! Port of `Khymics.Decompiler/Semantics/FrameVariableRecovery.SpillWebs.cs` (492 lines).
//!
//! 本 partial 的成员全部挂在 `FrameVariableRecovery` 上（C# 为同一 `partial class`）：
//! `SpillAccess`/`SpillScan` 数据结构、`SplitSpillWebs`、`IsSpillKey`、`SpillConstraint`、
//! `ScanSpillStatement`、`ScanSpillExpression`、`SpillWebs`、`ReachingSpillStores`。
//! 依赖 main file 的 `AbandonedSlots`/`IsReusedReferenceWord`/`TryFrameSlotType`/
//! `IsZeroPlaceholder`/`IsPrimitive`/`PrimitiveConstraint`/`StoredIntoScalar` 与
//! RegionWebs partial 的 `HasUnresolvedIndirectBranch`/`FlowSuccessors`，均已落地；
//! `split_spill_webs` 本体见其函数 NOTE（`jumpTables` 按 C# 原式穿到底）。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use khymics_core::ir::SemanticExpressionMap;

use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::frame_variable_recovery::{
    Candidate, EvidenceKind, FrameAddressResolver, FrameVariableRecovery, Slot,
};
use super::semantic_resolvers::IInstanceFieldLookup;
use super::stack_argument_binding::StackArgumentBinding;

/// 帧上一次访问：起点、宽度；单值标量读写才是 Simple。C# `SpillAccess` (SpillWebs.cs:12)。
#[derive(Clone, Debug)]
pub(crate) struct SpillAccess {
    pub block: i32,
    pub index: usize,
    pub offset: i64,
    pub width: i64,
    pub is_store: bool,
    pub simple: bool,
    pub value: Option<SemanticExpression>,
    pub ty: Option<TypeConstraint>,
}

/// 一趟扫描收下的帧访问、取址和「帧地址加了变量偏移」。C# `SpillScan` (:15)。
#[derive(Clone, Debug, Default)]
pub(crate) struct SpillScan {
    pub accesses: Vec<SpillAccess>,
    pub addresses: Vec<i64>,
    pub dynamic: bool,
}

impl FrameVariableRecovery {
    /// C# `SplitSpillWebs` (SpillWebs.cs:34-149)：按到达定义把溢出格拆成各自的局部。
    /// 返回 `(method, split)`；不满足拆分条件时为 None。
    ///
    /// NOTE(port): 写回经 `SemanticExpressionMap::map_statement`（core 已落地）按
    /// `(block, index, offset)` 定位读节点，不依赖 Arc 指针身份。
    pub(crate) fn split_spill_webs(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> Option<(SemanticMethod, i32)> {
        let mut targets: Vec<i64> = Self::abandoned_slots(candidates, lookup)
            .into_iter()
            .filter(|(_, strong)| {
                strong.iter().all(|candidate| {
                    matches!(
                        candidate.kind,
                        EvidenceKind::TypedStore | EvidenceKind::TypedLoad
                    )
                })
            })
            .map(|(start, _)| start)
            .filter(|start| {
                candidates
                    .iter()
                    .filter(|candidate| candidate.start == *start)
                    .all(|candidate| Self::is_spill_key(&candidate.ty, lookup))
            })
            .collect();
        targets.sort_unstable();
        targets.dedup();
        if targets.is_empty() || Self::has_unresolved_indirect_branch(method, jump_tables) {
            return None;
        }

        let mut scan = SpillScan::default();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                Self::scan_spill_statement(statement, block.id, index, resolver, &mut scan);
            }
        }
        if scan.dynamic {
            return None;
        }

        let outgoing_reads = StackArgumentBinding::outgoing_reads(method, None);
        let mut next_id: i32 = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|node| match &node.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;

        let mut store_locals: HashMap<(i32, usize), (Slot, i64)> = HashMap::new();
        let mut load_locals: HashMap<(i32, usize, i64), SemanticExpression> = HashMap::new();
        let mut split: i32 = 0;
        for start in &targets {
            let Some(webs) = Self::spill_webs(
                method,
                *start,
                &scan,
                candidates,
                lookup,
                jump_tables,
                &outgoing_reads,
            ) else {
                continue;
            };
            for (ty, key, stores, loads) in webs {
                let evidence = stores[0].value.as_ref()?.evidence.clone();
                let local = SemanticExpression::local(next_id, None, ty, evidence);
                next_id += 1;
                let slot = Slot::new(
                    start.clone(),
                    stores[0].width,
                    key.unwrap_or_default(),
                    local.clone(),
                    true,
                );
                for store in &stores {
                    store_locals.insert((store.block, store.index), (slot.clone(), store.width));
                }
                for load in &loads {
                    load_locals.insert((load.block, load.index, *start), local.clone());
                }
                split += (stores.len() + loads.len()) as i32;
            }
        }
        if split == 0 {
            return None;
        }

        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for (index, statement) in block.statements.iter().enumerate() {
                let block_id = block.id;
                let mapped = SemanticExpressionMap::map_statement(statement, &|expression| {
                    if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
                        && name.as_ref() == "load.unknown"
                        && let Some((offset, _)) = Self::try_load_access(&expression, resolver)
                        && let Some(replacement) = load_locals.get(&(block_id, index, offset))
                    {
                        return Arc::new(replacement.clone());
                    }
                    expression
                });
                let statement = if let Some((slot, width)) = store_locals.get(&(block.id, index))
                    && let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &mapped.kind
                    && !arguments.is_empty()
                {
                    SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(slot.local.clone()),
                            value: Arc::new(Self::stored_into_scalar(
                                &slot.local.ty,
                                &arguments[0],
                                *width as i32,
                            )),
                        },
                        mapped.evidence.clone(),
                    )
                } else {
                    mapped
                };
                statements.push(statement);
            }
            result.add_block(khymics_core::ir::SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }
        result.copy_metadata_from(method, true);
        Some((result, split))
    }

    /// C# `IsSpillKey` (SpillWebs.cs:152)：基元、引用、枚举：一格就是整颗值。
    pub(crate) fn is_spill_key(ty: &TypeKey, lookup: &dyn IInstanceFieldLookup) -> bool {
        Self::is_primitive(ty)
            || lookup.is_value_type(ty, None) == Some(false)
            || lookup
                .find_instance_field_by_name(ty, "value__", None)
                .is_some()
    }

    /// C# `SpillConstraint` (SpillWebs.cs:157)。
    pub(crate) fn spill_constraint(
        key: &TypeKey,
        evidence: &EvidenceSet,
        lookup: &dyn IInstanceFieldLookup,
    ) -> TypeConstraint {
        if Self::is_primitive(key) {
            Self::primitive_constraint(key, evidence)
        } else if lookup.is_value_type(key, None) == Some(false) {
            TypeConstraint::ManagedReference {
                ty: Some(key.clone()),
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedValue {
                ty: key.clone(),
                evidence: evidence.clone(),
            }
        }
    }

    /// C# `ScanSpillStatement` (SpillWebs.cs:164)。
    pub(crate) fn scan_spill_statement(
        statement: &SemanticStatement,
        block_id: i32,
        index: usize,
        resolver: &FrameAddressResolver,
        scan: &mut SpillScan,
    ) {
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            && let Some((offset, values, _)) = Self::try_store_access_full(statement, resolver)
        {
            let SemanticStatementKind::StoreIntrinsic {
                name, access_width, ..
            } = &statement.kind
            else {
                unreachable!()
            };
            let simple = name.as_ref() == "store.unknown" && values.len() == 1;
            let width = if simple {
                if *access_width > 0 {
                    *access_width as i64
                } else {
                    Self::stored_width(statement, &values[0])
                }
            } else if *access_width > 0 {
                *access_width as i64
            } else {
                values
                    .iter()
                    .map(|value| Self::stored_width(statement, value))
                    .sum()
            };
            scan.accesses.push(SpillAccess {
                block: block_id,
                index,
                offset,
                width,
                is_store: true,
                simple: simple && width <= 8,
                value: if simple {
                    Some(values[0].clone())
                } else {
                    None
                },
                ty: None,
            });
            for value in &values {
                Self::scan_spill_expression(value, block_id, index, resolver, scan);
            }
            return;
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { .. })
        {
            // 帧地址的别名算不上取址；解不出的局部接住了帧地址则整个方法不拆。
            if let Some(aliased) = resolver.try_offset(value) {
                if resolver.try_offset(target) != Some(aliased) {
                    scan.dynamic = true;
                }
                return;
            }
            Self::scan_spill_expression(value, block_id, index, resolver, scan);
            return;
        }
        for root in SemanticExpressionWalk::roots(statement) {
            Self::scan_spill_expression(&root, block_id, index, resolver, scan);
        }
    }

    /// C# `ScanSpillExpression` (SpillWebs.cs:207)。
    pub(crate) fn scan_spill_expression(
        expression: &SemanticExpression,
        block_id: i32,
        index: usize,
        resolver: &FrameAddressResolver,
        scan: &mut SpillScan,
    ) {
        if matches!(expression.kind, SemanticExpressionKind::Constant { .. }) {
            return;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && let Some((offset, width)) = Self::try_load_access(expression, resolver)
        {
            let simple = name.as_ref() == "load.unknown" && width <= 8;
            scan.accesses.push(SpillAccess {
                block: block_id,
                index,
                offset,
                width: width as i64,
                is_store: false,
                simple,
                value: None,
                ty: Some(expression.ty.clone()),
            });
            for argument in &arguments[1.min(arguments.len())..] {
                Self::scan_spill_expression(argument, block_id, index, resolver, scan);
            }
            return;
        }
        if let Some(address) = resolver.try_offset(expression) {
            scan.addresses.push(address);
            return;
        }
        // 帧地址加了变量偏移（`sp + i * 4`）：指到哪一格说不清。
        let is_add = matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub"))
            || matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "ptr.add" | "ptr.subtract"));
        if is_add
            && SemanticExpressionWalk::children(expression)
                .iter()
                .any(|child| {
                    !matches!(child.kind, SemanticExpressionKind::Constant { .. })
                        && resolver.try_offset(child).is_some()
                })
        {
            scan.dynamic = true;
            return;
        }
        for child in SemanticExpressionWalk::children(expression) {
            Self::scan_spill_expression(&child, block_id, index, resolver, scan);
        }
    }

    /// C# `SpillWebs` (SpillWebs.cs:251)：一格上的网。
    /// 返回每张网的 `(type, key, stores, loads)`；不满足拆分条件时为 None。
    pub(crate) fn spill_webs(
        _method: &SemanticMethod,
        start: i64,
        scan: &SpillScan,
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
        jump_tables: Option<&JumpTableRegistry>,
        outgoing_reads: &[(i64, i64)],
    ) -> Option<
        Vec<(
            TypeConstraint,
            Option<TypeKey>,
            Vec<SpillAccess>,
            Vec<SpillAccess>,
        )>,
    > {
        let own: Vec<SpillAccess> = scan
            .accesses
            .iter()
            .filter(|access| access.offset == start)
            .cloned()
            .collect();
        if own.is_empty() || own.iter().any(|access| !access.simple) {
            return None;
        }
        let width = own.iter().map(|access| access.width).max()?;
        if outgoing_reads
            .iter()
            .any(|range| start < range.1 && range.0 < start + width)
        {
            return None;
        }
        if scan.accesses.iter().any(|access| {
            access.offset != start
                && access.offset < start + width
                && start < access.offset + access.width
        }) || candidates.iter().any(|candidate| {
            candidate.start != start
                && candidate.start < start + width
                && start < candidate.start + candidate.size
        }) {
            return None;
        }
        // 取址：落在这一格里，或比它低而体积不明 / 盖得到它。
        for address in &scan.addresses {
            if *address >= start + width {
                continue;
            }
            if *address >= start {
                return None;
            }
            let extent = candidates
                .iter()
                .filter(|candidate| {
                    candidate.start == *address
                        && candidate.kind
                            > crate::semantics::frame_variable_recovery::EvidenceKind::TypedStore
                })
                .map(|candidate| candidate.size)
                .max()
                .unwrap_or(-1);
            if extent < 0 || address + extent > start {
                return None;
            }
        }
        let mut stores: Vec<SpillAccess> = own
            .iter()
            .filter(|access| access.is_store)
            .cloned()
            .collect();
        stores.sort_by_key(|access| (access.block, access.index));
        let loads: Vec<SpillAccess> = own
            .iter()
            .filter(|access| !access.is_store)
            .cloned()
            .collect();
        if stores.is_empty() || loads.is_empty() {
            return None;
        }
        let reaching = Self::reaching_spill_stores(_method, &stores, &loads, jump_tables)?;
        let mut parent: Vec<usize> = (0..stores.len()).collect();
        fn find(parent: &mut [usize], mut id: usize) -> usize {
            while parent[id] != id {
                let next = parent[parent[id]];
                parent[id] = next;
                id = parent[id];
            }
            id
        }
        for reached in &reaching {
            let first = reached[0];
            for other in &reached[1..] {
                let root_first = find(&mut parent, first);
                let root_other = find(&mut parent, *other);
                parent[root_other] = root_first;
            }
        }
        let mut webs: Vec<(
            TypeConstraint,
            Option<TypeKey>,
            Vec<SpillAccess>,
            Vec<SpillAccess>,
        )> = Vec::new();
        let mut by_root: HashMap<usize, usize> = HashMap::new();
        for id in 0..stores.len() {
            let root = find(&mut parent, id);
            let web_index = *by_root.entry(root).or_insert_with(|| {
                webs.push((
                    TypeConstraint::unknown(Default::default()),
                    None,
                    Vec::new(),
                    Vec::new(),
                ));
                webs.len() - 1
            });
            webs[web_index].2.push(stores[id].clone());
        }
        for (load_index, load) in loads.iter().enumerate() {
            let root = find(&mut parent, reaching[load_index][0]);
            let web_index = by_root[&root];
            webs[web_index].3.push(load.clone());
        }
        if webs.len() < 2 {
            return None;
        }
        for web in webs.iter_mut() {
            let web_stores = &web.2;
            let web_loads = &web.3;
            if web_loads.is_empty() {
                return None;
            }
            let first_width = web_stores[0].width;
            if web_stores.iter().any(|store| store.width != first_width) {
                return None;
            }
            let mut keys: Vec<TypeKey> = Vec::new();
            for store in web_stores {
                let value = store.value.as_ref()?;
                if !Self::is_zero_placeholder(value)
                    && let Some(key) = Self::try_frame_slot_type(&value.ty)
                    && !keys.iter().any(|existing| Self::same_type(existing, &key))
                {
                    keys.push(key);
                }
            }
            if keys.is_empty() {
                for load in web_loads {
                    if let Some(load_ty) = &load.ty
                        && let Some(key) = Self::try_frame_slot_type(load_ty)
                        && !keys.iter().any(|existing| Self::same_type(existing, &key))
                    {
                        keys.push(key);
                    }
                }
            }
            if keys.len() > 1 || keys.iter().any(|key| !Self::is_spill_key(key, lookup)) {
                return None;
            }
            let evidence = web_stores[0].value.as_ref()?.evidence.clone();
            if let Some(only) = keys.into_iter().next() {
                let constraint = Self::spill_constraint(&only, &evidence, lookup);
                web.0 = constraint;
                web.1 = Some(only);
            } else {
                web.0 = TypeConstraint::Integer {
                    width: (first_width * 8) as i32,
                    signedness: Signedness::Unknown,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
                web.1 = None;
            }
        }
        Some(webs)
    }

    /// C# `ReachingSpillStores` (SpillWebs.cs:404)：每次读能到达的写。
    pub(crate) fn reaching_spill_stores(
        method: &SemanticMethod,
        stores: &[SpillAccess],
        loads: &[SpillAccess],
        jump_tables: Option<&JumpTableRegistry>,
    ) -> Option<Vec<Vec<usize>>> {
        const ENTRY: i32 = -1;
        let mut in_block: HashMap<i32, Vec<usize>> = HashMap::new();
        for (id, store) in stores.iter().enumerate() {
            in_block.entry(store.block).or_default().push(id);
        }
        let block_ids: Vec<i32> = method.blocks.iter().map(|block| block.id).collect();
        let mut normal: HashMap<i32, Vec<i32>> = HashMap::new();
        let mut exceptional: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            // C# `FlowSuccessors(block, jumpTables).Distinct()`（SpillWebs.cs:423）。
            let mut seen_successors: Vec<i32> = Vec::new();
            for successor in Self::flow_successors(block, jump_tables) {
                if !seen_successors.contains(&successor) {
                    seen_successors.push(successor);
                    normal.entry(successor).or_default().push(block.id);
                }
            }
            for successor in block.exception_successors.iter() {
                exceptional.entry(*successor).or_default().push(block.id);
            }
        }
        if !block_ids.contains(&method.entry_block_id) {
            return None;
        }
        let mut entries: HashMap<i32, HashSet<i32>> = HashMap::new();
        for block in &method.blocks {
            entries.insert(block.id, HashSet::new());
        }
        entries.get_mut(&method.entry_block_id)?.insert(ENTRY);
        let exit_of = |entries: &HashMap<i32, HashSet<i32>>, block_id: i32| -> Vec<i32> {
            match in_block.get(&block_id) {
                Some(own) => vec![*own.last().unwrap() as i32],
                None => entries
                    .get(&block_id)
                    .map(|set| set.iter().copied().collect())
                    .unwrap_or_default(),
            }
        };
        let mut changed = true;
        let mut round = 0;
        while changed {
            if round > 4 * method.blocks.len() + 16 {
                return None;
            }
            round += 1;
            changed = false;
            for block in &method.blocks {
                let normal_preds = normal.get(&block.id).cloned().unwrap_or_default();
                let exceptional_preds = exceptional.get(&block.id).cloned().unwrap_or_default();
                let mut additions: Vec<i32> = Vec::new();
                for predecessor in &normal_preds {
                    additions.extend(exit_of(&entries, *predecessor));
                }
                for predecessor in &exceptional_preds {
                    if let Some(pred_entry) = entries.get(predecessor).cloned() {
                        additions.extend(pred_entry);
                    }
                    if let Some(all) = in_block.get(predecessor) {
                        additions.extend(all.iter().map(|id| *id as i32));
                    }
                }
                let into = entries.entry(block.id).or_default();
                let before = into.len();
                into.extend(additions);
                if into.len() != before {
                    changed = true;
                }
            }
        }
        let mut reaching: Vec<Vec<usize>> = Vec::with_capacity(loads.len());
        for load in loads {
            let earlier: Vec<usize> = in_block
                .get(&load.block)
                .map(|own| {
                    own.iter()
                        .copied()
                        .filter(|id| stores[*id].index < load.index)
                        .collect()
                })
                .unwrap_or_default();
            let reached: Vec<usize> = if !earlier.is_empty() {
                vec![*earlier.last().unwrap()]
            } else {
                entries
                    .get(&load.block)
                    .map(|set| set.iter().map(|id| *id as usize).collect())
                    .unwrap_or_default()
            };
            if reached.is_empty() || reached.iter().any(|id| *id as i32 == ENTRY) {
                return None;
            }
            reaching.push(reached);
        }
        Some(reaching)
    }
}
