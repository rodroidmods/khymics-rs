//! Port of `Khymics.Decompiler/Semantics/PiecewiseCopyFolding.cs`.
//! NOTE(port): `FrameAddresses.TryFlatten` 在 Rust foundation 里恒成功
//! （返回 `(root, offset)`），故 C# 里「摊不开就跳过」的分支在此恒走成功
//! 分支，结果等价。`IL2CPP_TRACE_PIECEWISE` 诊断输出走 `eprintln!`。
//! 写段的数组元素地址段经 `ArrayAddressing::try_slot` /
//! `collect_byte_cursors` 落地，与 C# 同一判据。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
    TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use super::array_addressing::{ArrayAddressing, ArrayByteCursor};
use super::frame_addresses::FrameAddresses;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::unknown_store_folding::UnknownStoreFolding;
use super::unread_value_local_stores::destination as store_destination_expr;

pub struct PiecewiseCopyFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 把 clang 内联展开的结构体 memcpy 收回一次整颗写。
pub struct PiecewiseCopyFolding;

impl PiecewiseCopyFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        apply_result(method, lookup).method
    }
}

/// C# `PiecewiseCopyFolding.cs:1421-1425` 的 `Constant(value, evidence)`。
fn constant_expr(value: i64, evidence: &EvidenceSet) -> SemanticExpression {
    SemanticExpression::constant(
        ConstValue::I64(value),
        TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Unknown,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        },
        evidence.clone(),
    )
}

fn store_unknown_statement(
    arguments: Vec<SemanticExpression>,
    access_width: i32,
    evidence: EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::StoreIntrinsic {
            name: Arc::from("store.unknown"),
            arguments: Arc::from(arguments),
            access_width,
            value_count: 1,
            zero_from: 0,
        },
        evidence,
    }
}

/// 一次读段：源 `Source` 上偏移 `Offset` 起 `Width` 字节，读进局部 `Piece`。
/// `Index` 是读段在当前语句序列里的下标，别的块里读的记 -1。
#[derive(Clone)]
struct PieceLoad {
    piece: i32,
    source: Arc<SemanticExpression>,
    offset: i64,
    width: i32,
    index: i32,
}

/// 一次写段：`Base` / `Offset` 是这条 store 自己写的基址与位移，
/// `Width` 是这一段的字节数。
#[derive(Clone)]
struct PieceStore {
    index: i32,
    base: Arc<SemanticExpression>,
    offset: i64,
    width: i32,
    load: PieceLoad,
    overwritten_at: Option<i32>,
}

struct CopyGroup {
    source: Arc<SemanticExpression>,
    stores: Vec<PieceStore>,
    overwritten_at: Option<i32>,
}

/// 一条 store 里的一路写（`PieceStores` 的元素）。
struct PieceLane {
    value: Arc<SemanticExpression>,
    base: Arc<SemanticExpression>,
    offset: i64,
    lane: i32,
    single_compound: bool,
    width: i32,
}

type Definitions = IndexMap<i32, Arc<SemanticExpression>>;

pub fn apply_result(
    method: SemanticMethod,
    lookup: Option<&dyn IInstanceFieldLookup>,
) -> PiecewiseCopyFoldingResult {
    let Some(lookup) = lookup else {
        return PiecewiseCopyFoldingResult { method, folded: 0 };
    };
    let definitions = SemanticDefinitions::collect(&method);
    let context = method.method.declaring_type.clone();
    let global_loads = collect_global_loads(&method, &definitions, lookup, &context);
    let written = written_locals(&method, &definitions);
    // 结构体数组按字节游标遍历（`p = arr + 32` 进循环、`p += sizeof(T)`）：经游标读的几段就是当前元素的几段。
    let cursors = ArrayAddressing::collect_byte_cursors(&method);
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    let mut folded = 0i32;
    for chain in straight_line_chains(&method) {
        // 一条直线链当成一个语句序列找分组：clang 常把一次拷贝的几段写用 `b` 切到两段代码里，中间只夹一条常量装载。
        let statements: Vec<SemanticStatement> = chain
            .iter()
            .flat_map(|b| b.statements.iter().cloned())
            .collect();
        let owners: Vec<(i32, usize)> = chain
            .iter()
            .flat_map(|b| b.statements.iter().enumerate().map(|(i, _)| (b.id, i)))
            .collect();
        let groups = find_groups(
            &statements,
            &definitions,
            &global_loads,
            &written,
            lookup,
            &context,
            &cursors,
        );
        if groups.is_empty() {
            continue;
        }
        let mut replacements: IndexMap<usize, Vec<SemanticStatement>> = IndexMap::new();
        let mut drop: HashSet<usize> = HashSet::new();
        for group in &groups {
            let first = group
                .stores
                .iter()
                .map(|s| s.index as usize)
                .min()
                .expect("group stores");
            let head = &statements[first];
            // 目的地址照抄源偏移最小那一段自己的写法，后面的折叠都按原来的基址局部认。
            let start = group
                .stores
                .iter()
                .min_by_key(|s| s.load.offset)
                .expect("start store");
            let width = group
                .stores
                .iter()
                .map(|s| s.load.offset + s.width as i64)
                .max()
                .unwrap_or(0)
                - group
                    .stores
                    .iter()
                    .map(|s| s.load.offset)
                    .min()
                    .unwrap_or(0);
            let whole = store_unknown_statement(
                vec![
                    (*group.source).clone(),
                    (*start.base).clone(),
                    constant_expr(start.offset, &head.evidence),
                ],
                width as i32,
                head.evidence.clone(),
            );
            // 读完之后源又被写了：拷贝读到的是那次写之前的源，整颗写排在它前面。
            if let Some(overwrite) = group.overwritten_at {
                let overwrite = overwrite as usize;
                let at_overwrite = match replacements.get(&overwrite) {
                    Some(existing) => {
                        let mut joined = vec![whole];
                        joined.extend(existing.iter().cloned());
                        joined
                    }
                    None => vec![whole, statements[overwrite].clone()],
                };
                replacements.insert(overwrite, at_overwrite);
                for store in &group.stores {
                    match kept_lane(&statements[store.index as usize], store) {
                        Some(kept) => {
                            replacements.insert(store.index as usize, vec![kept]);
                        }
                        None => {
                            drop.insert(store.index as usize);
                        }
                    }
                }
                folded += 1;
                continue;
            }
            replacements.insert(first, vec![whole.clone()]);
            for store in &group.stores {
                // 成对写里不属于这次拷贝的那一路原样留下（只是换成单路写）。
                let kept = kept_lane(&statements[store.index as usize], store);
                if store.index as usize == first {
                    if let Some(kept) = kept {
                        replacements.insert(first, vec![whole.clone(), kept]);
                    }
                } else if let Some(kept) = kept {
                    replacements.insert(store.index as usize, vec![kept]);
                } else {
                    drop.insert(store.index as usize);
                }
            }
            folded += 1;
        }
        for block in &chain {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for (global_index, (owner_block, _)) in owners.iter().enumerate() {
                if *owner_block != block.id {
                    continue;
                }
                if drop.contains(&global_index) {
                    changed = true;
                    continue;
                }
                if let Some(replaced) = replacements.get(&global_index) {
                    kept.extend(replaced.iter().cloned());
                    changed = true;
                    continue;
                }
                kept.push(statements[global_index].clone());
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
    }
    if folded == 0 {
        PiecewiseCopyFoldingResult { method, folded: 0 }
    } else {
        PiecewiseCopyFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

/// 把方法切成若干直线链：从不是别的块唯一直落后继的块起，沿「末句是 goto、目标只有这一个
/// 前驱、不是异常落地点、不是入口」往下串。每个块恰好落在一条链里。
fn straight_line_chains(method: &SemanticMethod) -> Vec<Vec<SemanticBlock>> {
    let blocks: IndexMap<i32, SemanticBlock> =
        method.blocks.iter().map(|b| (b.id, b.clone())).collect();
    let mut pred_counts: IndexMap<i32, i32> = IndexMap::new();
    let mut exception_targets: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        let mut succ = SemanticReachability::successors(block);
        succ.sort_unstable();
        succ.dedup();
        for s in succ {
            *pred_counts.entry(s).or_insert(0) += 1;
        }
        exception_targets.extend(block.exception_successors.iter().copied());
    }
    let continues = |block: &SemanticBlock| -> Option<i32> {
        match block.statements.last().map(|s| &s.kind) {
            Some(SemanticStatementKind::Branch { target_block })
                if *target_block != block.id
                    && *target_block != method.entry_block_id
                    && pred_counts.get(target_block).copied().unwrap_or(0) == 1
                    && !exception_targets.contains(target_block) =>
            {
                Some(*target_block)
            }
            _ => None,
        }
    };
    let mut continuation: HashSet<i32> = HashSet::new();
    for block in &method.blocks {
        if let Some(next) = continues(block) {
            continuation.insert(next);
        }
    }
    let mut chains: Vec<Vec<SemanticBlock>> = Vec::new();
    for block in &method.blocks {
        if continuation.contains(&block.id) {
            continue;
        }
        let mut chain: Vec<SemanticBlock> = vec![block.clone()];
        let mut seen: HashSet<i32> = HashSet::from([block.id]);
        let mut current = block.clone();
        while let Some(next_id) = continues(&current) {
            if !seen.insert(next_id) {
                break;
            }
            let Some(next) = blocks.get(&next_id) else {
                break;
            };
            chain.push(next.clone());
            current = next.clone();
        }
        chains.push(chain);
    }
    chains
}

fn collect_global_loads(
    method: &SemanticMethod,
    definitions: &Definitions,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> IndexMap<i32, PieceLoad> {
    let mut loads: IndexMap<i32, PieceLoad> = IndexMap::new();
    for block in method.blocks.iter() {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: piece_id, .. } = &target.kind else {
                continue;
            };
            if !definitions.contains_key(piece_id) {
                continue;
            }
            if let Some(load) = try_piece_load(statement, lookup, context, -1) {
                loads.insert(load.piece, load);
            } else if let Some(field) = try_field_piece(target, definitions, lookup, context, -1) {
                loads.insert(field.piece, field);
            }
        }
    }
    loads
}

fn try_piece_offset(arguments: &[SemanticExpression]) -> Option<i64> {
    if arguments.len() == 1 {
        Some(0)
    } else {
        SemanticConstants::try_int64(&arguments[1])
    }
}

fn load_intrinsic_parts<'a>(
    value: &'a SemanticExpression,
) -> Option<(&'a str, &'a [SemanticExpression])> {
    match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
            Some((name.as_ref(), &**arguments))
        }
        _ => None,
    }
}

fn try_piece_load(
    statement: &SemanticStatement,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    index: i32,
) -> Option<PieceLoad> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Local { id: piece_id, .. } = &target.kind else {
        return None;
    };
    // 位移 0 常被降层省掉（一实参的 `load.unknown(t)`）：与带位移的那几段是同一颗值的头一段。
    if let Some((_, arguments)) = load_intrinsic_parts(value)
        && !arguments.is_empty()
        && arguments.len() <= 2
        && let Some(load_offset) = try_piece_offset(arguments)
        && is_whole_value_source(&arguments[0], lookup, context)
    {
        return Some(PieceLoad {
            piece: *piece_id,
            source: Arc::new(arguments[0].clone()),
            offset: load_offset,
            width: piece_width(value, &target.ty),
            index,
        });
    }
    // `ldr q0, [elem]` 落在大于 16 字节的值起点，降层把它写成整颗的 `v0 = arr[i]`：读的是这颗值从 0 起的一段，
    // 宽度只有写它的那条 `str q` 说得清（宽度记 0，由写段定）。
    if is_whole_value_source(value, lookup, context)
        && matches!((&target.ty, &value.ty),
            (TypeConstraint::ManagedValue { ty: a, .. }, TypeConstraint::ManagedValue { ty: b, .. }) if TypeKey::same_definition(a, b))
    {
        return Some(PieceLoad {
            piece: *piece_id,
            source: value.clone(),
            offset: 0,
            width: 0,
            index,
        });
    }
    None
}

/// 值类型数组元素经裸地址读的一段：源记成持有同一个元素的那颗局部，各段才分进同一组；
/// 地址也可以是每轮前进的字节游标。
fn try_element_address_piece(
    statement: &SemanticStatement,
    definitions: &Definitions,
    holders: &IndexMap<String, Arc<SemanticExpression>>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    index: i32,
    cursors: &HashMap<i32, ArrayByteCursor>,
) -> Option<PieceLoad> {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Local { id: piece_id, .. } = &target.kind else {
        return None;
    };
    let (_, arguments) = load_intrinsic_parts(value)?;
    if arguments.is_empty() || arguments.len() > 2 {
        return None;
    }
    let load_offset = try_piece_offset(arguments)?;
    let address = &arguments[0];
    if is_whole_value_source(address, lookup, context) {
        return None;
    }
    let (array, element, field_offset, element_type) = ArrayAddressing::try_slot(
        address,
        load_offset,
        definitions,
        Some(lookup),
        Some(context),
        Some(cursors),
    )?;
    let TypeConstraint::ManagedValue { ty, .. } = &element_type else {
        return None;
    };
    let size = lookup.unboxed_instance_size(ty, Some(context))?;
    if size <= 16 || field_offset < 0 || field_offset >= size as i64 {
        return None;
    }
    let element_expr = Arc::new(SemanticExpression::new(
        SemanticExpressionKind::ArrayElement {
            array: Arc::new(array),
            index: Arc::new(element),
            second: None,
            extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
        },
        element_type.clone(),
        value.evidence.clone(),
    ));
    let source = holders
        .get(&SemanticDump::expression(&element_expr))
        .cloned()
        .unwrap_or(element_expr);
    Some(PieceLoad {
        piece: *piece_id,
        source,
        offset: field_offset,
        width: piece_width(value, &target.ty),
        index,
    })
}

/// 整颗读进局部的一块内存（`W = load(B, b)`，W 是大于 16 字节的值类型、只赋值一次）：
/// 基址的根写法 → (W, 起点, 体积, 下标)。
fn memory_holders(
    statements: &[SemanticStatement],
    definitions: &Definitions,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> IndexMap<String, Vec<(Arc<SemanticExpression>, i64, i32, i32)>> {
    let mut holders: IndexMap<String, Vec<(Arc<SemanticExpression>, i64, i32, i32)>> =
        IndexMap::new();
    for (index, statement) in statements.iter().enumerate() {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        let SemanticExpressionKind::Local { id: holder_id, .. } = &target.kind else {
            continue;
        };
        let TypeConstraint::ManagedValue { ty, .. } = &target.ty else {
            continue;
        };
        let Some((_, arguments)) = load_intrinsic_parts(value) else {
            continue;
        };
        if !definitions.contains_key(holder_id) || arguments.is_empty() || arguments.len() > 2 {
            continue;
        }
        let Some(displacement) = try_piece_offset(arguments) else {
            continue;
        };
        let address = &arguments[0];
        if is_whole_value_source(address, lookup, context) {
            continue;
        }
        let Some(size) = lookup.unboxed_instance_size(ty, Some(context)) else {
            continue;
        };
        if size <= 16 {
            continue;
        }
        let (root, root_offset) = FrameAddresses::try_flatten(address, definitions, None, false);
        let key = SemanticDump::expression(&root);
        holders.entry(key).or_default().push((
            target.clone(),
            root_offset + displacement,
            size,
            index as i32,
        ));
    }
    holders
}

/// 按地址读的一段落在前面整颗读进局部 W 的那块内存里：源记成 W。
fn try_held_memory_piece(
    statement: &SemanticStatement,
    statements: &[SemanticStatement],
    definitions: &Definitions,
    holders: &IndexMap<String, Vec<(Arc<SemanticExpression>, i64, i32, i32)>>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    index: i32,
) -> Option<PieceLoad> {
    if holders.is_empty() {
        return None;
    }
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        return None;
    };
    let SemanticExpressionKind::Local { id: piece_id, .. } = &target.kind else {
        return None;
    };
    let (_, arguments) = load_intrinsic_parts(value)?;
    if arguments.is_empty() || arguments.len() > 2 {
        return None;
    }
    let displacement = try_piece_offset(arguments)?;
    let address = &arguments[0];
    if is_whole_value_source(address, lookup, context) {
        return None;
    }
    let (root, root_offset) = FrameAddresses::try_flatten(address, definitions, None, false);
    let candidates = holders.get(&SemanticDump::expression(&root))?;
    let at = root_offset + displacement;
    for (holder, start, size, holder_index) in candidates {
        let holder_id = match &holder.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => continue,
        };
        if *holder_index < index
            && at >= *start
            && at < start + *size as i64
            && holder_id != *piece_id
            && !writes_between(
                statements,
                *holder_index,
                index,
                Some(&Arc::new(root.clone())),
                Some(holder),
            )
        {
            return Some(PieceLoad {
                piece: *piece_id,
                source: holder.clone(),
                offset: at - start,
                width: piece_width(value, &target.ty),
                index,
            });
        }
    }
    None
}

/// (from, to) 之间有写内存（非单赋值局部的赋值、内建写、内存屏障）、任意调用
/// 或改写源/地址依赖局部的语句。
fn writes_between(
    statements: &[SemanticStatement],
    from: i32,
    to: i32,
    watched_a: Option<&Arc<SemanticExpression>>,
    watched_b: Option<&Arc<SemanticExpression>>,
) -> bool {
    let mut watched_locals: HashSet<i32> = HashSet::new();
    let mut watched_params: HashSet<i32> = HashSet::new();
    for watched in [watched_a, watched_b].into_iter().flatten() {
        for node in SemanticExpressionWalk::all(Some(watched)) {
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    watched_locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    watched_params.insert(*index);
                }
                _ => {}
            }
        }
    }
    for index in (from + 1)..to {
        if index < 0 {
            continue;
        }
        let statement = &statements[index as usize];
        let bad = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. }
            | SemanticStatementKind::MemoryFence { .. }
            | SemanticStatementKind::Throw { .. } => true,
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => watched_locals.contains(id),
                SemanticExpressionKind::Parameter { index, .. } => watched_params.contains(index),
                _ => true, // 非局部的赋值目标（字段/元素等存储）
            },
            _ => false,
        };
        if bad {
            return true;
        }
        if SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| has_call_shape(item))
        {
            return true;
        }
    }
    false
}

fn has_call_shape(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Call { .. }
        | SemanticExpressionKind::NewObject { .. }
        | SemanticExpressionKind::NewArray { .. } => true,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.starts_with("call."),
        _ => false,
    }
}

/// 按字段读的一段落在一个已整颗读进局部的数组元素上时，源记成那颗局部。
fn held_element(
    load: &PieceLoad,
    statements: &[SemanticStatement],
    holders: &IndexMap<String, Arc<SemanticExpression>>,
    index: i32,
) -> PieceLoad {
    if !matches!(
        load.source.kind,
        SemanticExpressionKind::ArrayElement { .. }
    ) {
        return load.clone();
    }
    let Some(holder) = holders.get(&SemanticDump::expression(&load.source)) else {
        return load.clone();
    };
    let SemanticExpressionKind::Local { id: holder_id, .. } = &holder.kind else {
        return load.clone();
    };
    let holder_id = *holder_id;
    // 持有者自己整颗被写出去时，它那一段的源就是元素，字段读也留在元素上才分得进同一组。
    let stored_elsewhere = statements.iter().any(|statement| match &statement.kind {
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
            let take = arguments.len().saturating_sub(1);
            arguments[..take].iter().any(|argument| {
                matches!(&argument.kind, SemanticExpressionKind::Local { id, .. } if *id == holder_id)
            })
        }
        SemanticStatementKind::Assign { value, .. } => {
            matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if *id == holder_id)
        }
        _ => false,
    });
    if stored_elsewhere {
        return load.clone();
    }
    for at in (0..index).rev() {
        if let SemanticStatementKind::Assign { target, .. } = &statements[at as usize].kind
            && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == holder_id)
        {
            return if writes_between(statements, at, index, Some(&load.source), Some(holder)) {
                load.clone()
            } else {
                PieceLoad {
                    source: holder.clone(),
                    ..load.clone()
                }
            };
        }
    }
    load.clone()
}

/// 源是另一颗局部的单赋值拷贝（`t = t'`）时换成被拷的那颗。
fn held_source(load: &PieceLoad, definitions: &Definitions) -> PieceLoad {
    let mut source = load.source.clone();
    for _ in 0..4 {
        let SemanticExpressionKind::Local { id, .. } = &source.kind else {
            break;
        };
        let Some(copied) = definitions.get(id) else {
            break;
        };
        let SemanticExpressionKind::Local { .. } = &copied.kind else {
            break;
        };
        if !matches!(copied.ty, TypeConstraint::ManagedValue { .. })
            || !TypeConstraintShape::same(Some(&copied.ty), Some(&source.ty))
        {
            break;
        }
        source = copied.clone();
    }
    if Arc::ptr_eq(&source, &load.source) {
        load.clone()
    } else {
        PieceLoad {
            source,
            ..load.clone()
        }
    }
}

/// 这一串语句里单赋值、定义就是一个整颗值类型数组元素（`t = arr[i]`）的局部：元素写法 → 那个局部。
fn element_holders(
    statements: &[SemanticStatement],
    definitions: &Definitions,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> IndexMap<String, Arc<SemanticExpression>> {
    let mut holders: IndexMap<String, Arc<SemanticExpression>> = IndexMap::new();
    for statement in statements {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            continue;
        };
        let SemanticExpressionKind::Local { id: holder_id, .. } = &target.kind else {
            continue;
        };
        let SemanticExpressionKind::ArrayElement { second, .. } = &value.kind else {
            continue;
        };
        if second.is_some() {
            continue;
        }
        if definitions.contains_key(holder_id) && is_whole_value_source(value, lookup, context) {
            holders
                .entry(SemanticDump::expression(value))
                .or_insert_with(|| target.clone());
        }
    }
    holders
}

/// 写段里就地的一次读（不经局部）：与 `TryPieceLoad` 同一套判据，下标就是这条写。
fn inline_piece_load(
    value: &Arc<SemanticExpression>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    index: i32,
) -> Option<PieceLoad> {
    if matches!(value.kind, SemanticExpressionKind::Field { .. }) {
        let (root, offset, width) = field_piece(value, lookup, context)?;
        return Some(PieceLoad {
            piece: -1,
            source: root,
            offset,
            width,
            index,
        });
    }
    let (_, arguments) = load_intrinsic_parts(value)?;
    if arguments.len() != 2 {
        return None;
    }
    let load_offset = SemanticConstants::try_int64(&arguments[1])?;
    if !is_whole_value_source(&arguments[0], lookup, context) {
        return None;
    }
    Some(PieceLoad {
        piece: -1,
        source: Arc::new(arguments[0].clone()),
        offset: load_offset,
        width: piece_width(value, &value.ty),
        index,
    })
}

/// 写段落在引用对象的一个值类型字段里时，换成对象上的位移。
fn object_address(
    root: &Arc<SemanticExpression>,
    offset: i64,
    lookup: &dyn IInstanceFieldLookup,
) -> (Arc<SemanticExpression>, i64) {
    if let SemanticExpressionKind::Field {
        key,
        receiver: Some(owner),
        is_static: false,
    } = &root.kind
        && matches!(owner.ty, TypeConstraint::ManagedReference { .. })
        && let Some(at) = lookup.instance_field_offset(key)
    {
        (owner.clone(), at + offset)
    } else {
        (root.clone(), offset)
    }
}

/// 段宽先看读指令本身（AccessWidth：ldr q / ldp q 的一路是 16）；没记下才按值的类型猜。
fn piece_width(load: &SemanticExpression, value_type: &TypeConstraint) -> i32 {
    match &load.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } => {
            if *access_width > 0 {
                *access_width
            } else if name.as_ref() == "load.compound" {
                16
            } else {
                width_of(value_type).unwrap_or(8)
            }
        }
        _ => width_of(value_type).unwrap_or(8),
    }
}

fn width_of(ty: &TypeConstraint) -> Option<i32> {
    match ty {
        TypeConstraint::Integer { width, .. } if *width > 0 => Some((*width / 8).max(1)),
        TypeConstraint::Float { width, .. } if *width > 0 => Some((*width / 8).max(1)),
        TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => Some(8),
        _ => None,
    }
}

/// 字段链 `S.a.b` 落在哪颗值里的哪一段：沿接收者往上，按布局累加各层的未装箱偏移，
/// 停在第一颗大于 16 字节的值类型接收者上。
fn field_piece(
    field: &SemanticExpression,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<(Arc<SemanticExpression>, i64, i32)> {
    let width = width_of(&field.ty).or_else(|| match &field.ty {
        TypeConstraint::ManagedValue { ty, .. } => lookup.unboxed_instance_size(ty, Some(context)),
        _ => None,
    })?;
    let mut offset = 0i64;
    let mut current: Arc<SemanticExpression> = Arc::new(field.clone());
    for _ in 0..8 {
        let (level_name, receiver) = match &current.kind {
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static: false,
            } => (key.name.clone(), receiver.clone()),
            _ => return None,
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return None;
        };
        let owner = owner.clone();
        let size = lookup.unboxed_instance_size(&owner, Some(context))?;
        if size > 4096 {
            return None;
        }
        let at = field_offset(&owner, &level_name, size, lookup, context)?;
        offset += at;
        if is_whole_value_source(&receiver, lookup, context) {
            return Some((receiver, offset, width));
        }
        current = receiver;
    }
    None
}

/// 读段已经收成 `S.field`（顺单赋值拷贝链找到定义）。
fn try_field_piece(
    piece: &Arc<SemanticExpression>,
    definitions: &Definitions,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    index: i32,
) -> Option<PieceLoad> {
    let SemanticExpressionKind::Local { id: piece_id, .. } = &piece.kind else {
        return None;
    };
    let piece_id = *piece_id;
    let mut id = piece_id;
    let mut seen: HashSet<i32> = HashSet::new();
    let mut current: Arc<SemanticExpression> = piece.clone();
    while seen.insert(id) {
        let Some(definition) = definitions.get(&id) else {
            break;
        };
        if let SemanticExpressionKind::Local { id: inner_id, .. } = &definition.kind {
            id = *inner_id;
            current = definition.clone();
            continue;
        }
        current = definition.clone();
        break;
    }
    if !matches!(current.kind, SemanticExpressionKind::Field { .. }) {
        return None;
    }
    let (receiver, offset, width) = field_piece(&current, lookup, context)?;
    Some(PieceLoad {
        piece: piece_id,
        source: receiver,
        offset,
        width,
        index,
    })
}

fn field_offset(
    owner: &TypeKey,
    name: &str,
    size: i32,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<i64> {
    for offset in 0..size as i64 {
        if let Some(field) = lookup.find_instance_field(owner, offset, Some(context))
            && field.key.name.as_ref() == name
        {
            return Some(offset);
        }
    }
    None
}

fn find_groups(
    statements: &[SemanticStatement],
    definitions: &Definitions,
    global_loads: &IndexMap<i32, PieceLoad>,
    written: &HashSet<i32>,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
    cursors: &HashMap<i32, ArrayByteCursor>,
) -> Vec<CopyGroup> {
    let trace = crate::cached_env!("IL2CPP_TRACE_PIECEWISE") == Some("1");
    let mut loads: IndexMap<i32, PieceLoad> = IndexMap::new();
    let element_holders_map = element_holders(statements, definitions, lookup, context);
    let memory_holders_map = memory_holders(statements, definitions, lookup, context);
    // 本块里 `v0 = v2`：寄存器局部在别的块还有别的定义，全局单赋值表对不上，但这次 store 用的就是本块刚抄过来的那一段。
    let mut alias: IndexMap<i32, i32> = IndexMap::new();
    let mut candidates: IndexMap<(String, String, i64), Vec<PieceStore>> = IndexMap::new();
    let mut group_bases: IndexMap<
        (String, String, i64),
        (Arc<SemanticExpression>, Arc<SemanticExpression>),
    > = IndexMap::new();
    for (index_usize, statement) in statements.iter().enumerate() {
        let index = index_usize as i32;
        let piece_load = try_piece_load(statement, lookup, context, index)
            .or_else(|| {
                try_held_memory_piece(
                    statement,
                    statements,
                    definitions,
                    &memory_holders_map,
                    lookup,
                    context,
                    index,
                )
            })
            .or_else(|| {
                try_element_address_piece(
                    statement,
                    definitions,
                    &element_holders_map,
                    lookup,
                    context,
                    index,
                    cursors,
                )
            });
        if let Some(piece_load) = piece_load {
            let held = held_source(&piece_load, definitions);
            loads.insert(held.piece, held);
            continue;
        }
        // 字段读段：顺定义找，或寄存器局部这一句直接读的就是字段。
        let mut field_load: Option<PieceLoad> = None;
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            field_load =
                try_field_piece(target, definitions, lookup, context, index).or_else(|| {
                    if matches!(value.kind, SemanticExpressionKind::Field { .. })
                        && let SemanticExpressionKind::Local { id: named_id, .. } = &target.kind
                        && let Some((field_root, field_offset_value, field_width)) =
                            field_piece(value, lookup, context)
                    {
                        Some(PieceLoad {
                            piece: *named_id,
                            source: field_root,
                            offset: field_offset_value,
                            width: field_width,
                            index,
                        })
                    } else {
                        None
                    }
                });
        }
        if let Some(field_load) = field_load {
            let held = held_element(&field_load, statements, &element_holders_map, index);
            loads.insert(held.piece, held);
            continue;
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: copied_id, .. } = &target.kind
            && let SemanticExpressionKind::Local { id: from_id, .. } = &value.kind
        {
            let resolved = alias.get(from_id).copied().unwrap_or(*from_id);
            alias.insert(*copied_id, resolved);
        }
        let Some(lanes) = piece_stores(statement, lookup, context) else {
            continue;
        };
        // `stp a, b` 的第二路紧跟第一路之后，间距是第一路的宽度（q 对 16、x 对 8）。
        let mut pair_cursor: i64 = 0;
        for lane in &lanes {
            let (load, same_block) = if let SemanticExpressionKind::Local { .. } = &lane.value.kind
            {
                let root = piece_root(&aliased(&lane.value, &alias), definitions);
                if let Some(found) = loads.get(&root) {
                    (found.clone(), true)
                } else if let Some(found) = global_loads.get(&root) {
                    (found.clone(), false)
                } else if lane.lane == 0 {
                    break;
                } else {
                    continue;
                }
            } else if let Some(inline) = inline_piece_load(&lane.value, lookup, context, index) {
                // 就地的读与写是同一条语句：读到的就是写的这一刻的源，中间什么都没执行。
                (inline, true)
            } else if lane.lane == 0 {
                break;
            } else {
                continue;
            };
            // 段的宽度：单寄存器 `store.compound`（str q）一次 16 字节；写的是字段时按字段宽；其余按读段的宽度。
            let width = if lane.single_compound {
                16
            } else if lane.width > 0 {
                lane.width
            } else {
                load.width
            };
            if width <= 0 {
                continue;
            }
            let store_offset = lane.offset + if lane.lane == 0 { 0 } else { pair_cursor };
            pair_cursor += width as i64;
            let mut overwritten_at: Option<i32> = None;
            if same_block {
                if !is_still_valid(
                    statements,
                    load.index,
                    index,
                    &load.source,
                    &lane.base,
                    definitions,
                    &mut overwritten_at,
                ) {
                    continue;
                }
            } else {
                // 别的块里读的段：只有 S 除定义外从未被写过，才能断定这里写的还是那份值。
                let still_whole = match &load.source.kind {
                    SemanticExpressionKind::Local { id, .. } => !written.contains(id),
                    _ => false,
                };
                if !still_whole {
                    continue;
                }
            }
            // 各段的基址可能各有各的写法：剥到同一个根再分组。
            let (destination_root, root_offset) =
                FrameAddresses::try_flatten(&lane.base, definitions, None, false);
            let delta = root_offset + store_offset - load.offset;
            let key = (
                SemanticDump::expression(&load.source),
                SemanticDump::expression(&destination_root),
                delta,
            );
            if trace {
                eprintln!(
                    "[piecewise-lane] #{} {}+{} → {}+{} w{}",
                    index,
                    key.0,
                    load.offset,
                    key.1,
                    root_offset + store_offset,
                    width
                );
            }
            let list = candidates.entry(key.clone()).or_default();
            group_bases
                .entry(key)
                .or_insert_with(|| (load.source.clone(), Arc::new(destination_root.clone())));
            list.push(PieceStore {
                index,
                base: lane.base.clone(),
                offset: store_offset,
                width,
                load,
                overwritten_at,
            });
        }
    }
    let mut groups: Vec<CopyGroup> = Vec::new();
    for (key, stores) in candidates {
        let (source, destination_root) = group_bases.get(&key).expect("group base").clone();
        let size_and_type: Option<(i32, TypeKey)> = match &source.ty {
            TypeConstraint::ManagedValue { ty, .. } => lookup
                .unboxed_instance_size(ty, Some(context))
                .filter(|size| *size > 16)
                .map(|size| (size, ty.clone())),
            _ => None,
        };
        let why: Option<&str> = match &size_and_type {
            None => Some("源不是大于 16 字节的值类型"),
            Some((size, ty)) => {
                if !covers_exactly(&stores, *size, ty, lookup, context) {
                    Some("拼不满")
                } else if !pieces_are_adjacent(
                    statements,
                    &stores,
                    &destination_root,
                    definitions,
                    if matches!(source.kind, SemanticExpressionKind::Local { .. }) {
                        copied_range(&stores, definitions, *size)
                    } else {
                        None
                    },
                ) {
                    Some("段间有写或调用")
                } else if !whole_statements(statements, &stores, lookup, context) {
                    Some("成对写只收了一路")
                } else if stores.iter().any(|store| {
                    kept_lane(&statements[store.index as usize], store).is_some()
                        && store.load.offset + (store.width as i64) < (*size as i64)
                }) {
                    Some("留下的一路不在末尾")
                } else {
                    None
                }
            }
        };
        if why.is_some() {
            if trace && stores.len() > 1 {
                let segments: Vec<String> = stores
                    .iter()
                    .map(|s| format!("{}+{}@{}", s.load.offset, s.width, s.index))
                    .collect();
                eprintln!(
                    "[piecewise] {} → {} Δ{}: {}；段 {}",
                    key.0,
                    key.1,
                    key.2,
                    why.expect("why"),
                    segments.join(",")
                );
            }
            continue;
        }
        let overwritten_at = stores.iter().filter_map(|s| s.overwritten_at).min();
        if let Some(overwrite) = overwritten_at
            && !copy_fits_before(statements, &stores, overwrite, &destination_root)
        {
            continue;
        }
        groups.push(CopyGroup {
            source,
            stores,
            overwritten_at,
        });
    }
    groups
}

/// 各段按源偏移排好后无缝、无重叠地铺满 [0, size)。同一段搬了两次只算一次；
/// 空着的字节若全是布局填充也算覆盖。
fn covers_exactly(
    stores: &[PieceStore],
    size: i32,
    ty: &TypeKey,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> bool {
    let mut seen: HashSet<(i64, i32)> = HashSet::new();
    let mut ordered: Vec<(i64, i32)> = Vec::new();
    for store in stores {
        let key = (store.load.offset, store.width);
        if seen.insert(key) {
            ordered.push(key);
        }
    }
    ordered.sort_by_key(|(offset, _)| *offset);
    let mut expected = 0i64;
    for (offset, width) in ordered {
        if offset != expected
            && (offset < expected
                || !UnknownStoreFolding::is_padding_range(ty, expected, offset, lookup, context))
        {
            return false;
        }
        expected = offset + width as i64;
    }
    // 最后一段允许把体积尾部的对齐填充一起搬走；没搬到体积末尾时剩下的得全是填充。
    if expected >= size as i64 {
        expected - (size as i64) < 8
    } else {
        UnknownStoreFolding::is_padding_range(ty, expected, size as i64, lookup, context)
    }
}

/// 这组写在目的根上盖住的区间 [起点, 起点 + 体积)。
fn copied_range(stores: &[PieceStore], definitions: &Definitions, size: i32) -> Option<(i64, i64)> {
    let mut start: Option<i64> = None;
    for store in stores {
        let (_, root_offset) = FrameAddresses::try_flatten(&store.base, definitions, None, false);
        let at = root_offset + store.offset;
        start = Some(match start {
            Some(low) => low.min(at),
            None => at,
        });
    }
    start.map(|low| (low, low + size as i64))
}

/// 一组写段之间不能夹着调用，也不能有对目的基址的再赋值。
fn pieces_are_adjacent(
    statements: &[SemanticStatement],
    stores: &[PieceStore],
    store_base: &Arc<SemanticExpression>,
    definitions: &Definitions,
    copied: Option<(i64, i64)>,
) -> bool {
    let indices: HashSet<i32> = stores.iter().map(|s| s.index).collect();
    let first = *indices.iter().min().expect("stores");
    let last = *indices.iter().max().expect("stores");
    for index in (first + 1)..last {
        if indices.contains(&index) {
            continue;
        }
        let statement = &statements[index as usize];
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind
                && definitions.contains_key(id)
            {
                continue;
            }
            if SemanticDefinitions::structurally_equal(&field_root(target), store_base) {
                return false;
            }
        }
        if matches!(
            statement.kind,
            SemanticStatementKind::MemoryFence { .. } | SemanticStatementKind::Throw { .. }
        ) {
            return false;
        }
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            && !copied.is_some_and(|range| outside_range(statement, store_base, definitions, range))
        {
            return false;
        }
        if SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| has_call_shape(item))
        {
            return false;
        }
    }
    true
}

/// 这次写落在 `root` 上、宽度已知、整段在 `range` 之外。
fn outside_range(
    statement: &SemanticStatement,
    root: &Arc<SemanticExpression>,
    definitions: &Definitions,
    range: (i64, i64),
) -> bool {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return false;
    };
    if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 3 {
        return false;
    }
    let Some(displacement) = SemanticConstants::try_int64(arguments.last().expect("args")) else {
        return false;
    };
    let (written, root_offset) =
        FrameAddresses::try_flatten(&arguments[arguments.len() - 2], definitions, None, false);
    if !SemanticDefinitions::structurally_equal(&Arc::new(written), root) {
        return false;
    }
    let Some(width) = stored_bytes(statement) else {
        return false;
    };
    let start = root_offset + displacement;
    start + width <= range.0 || start >= range.1
}

/// 写了几个字节：指令记下的宽度，没记就把各路值的标量宽度加起来。
fn stored_bytes(statement: &SemanticStatement) -> Option<i64> {
    let SemanticStatementKind::StoreIntrinsic {
        arguments,
        access_width,
        ..
    } = &statement.kind
    else {
        return None;
    };
    if *access_width > 0 {
        return Some(*access_width as i64);
    }
    if arguments.len() < 2 {
        return None;
    }
    let mut total = 0i64;
    for value in &arguments[..arguments.len() - 2] {
        match &value.ty {
            TypeConstraint::Float { width, .. } if matches!(*width, 32 | 64) => {
                total += (*width / 8) as i64;
            }
            TypeConstraint::Integer { width, .. } if matches!(*width, 8 | 16 | 32 | 64) => {
                total += (*width / 8) as i64;
            }
            _ => return None,
        }
    }
    if total > 0 { Some(total) } else { None }
}

/// 成对写的两路必须都属于这一组：只收了一路就把整条语句换掉，另一路的写就丢了。
fn whole_statements(
    statements: &[SemanticStatement],
    stores: &[PieceStore],
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> bool {
    let mut counts: IndexMap<i32, usize> = IndexMap::new();
    for store in stores {
        *counts.entry(store.index).or_insert(0) += 1;
    }
    for (index, count) in counts {
        let lanes = piece_stores(&statements[index as usize], lookup, context)
            .map(|lanes| lanes.len())
            .unwrap_or(0);
        if count != lanes {
            return false;
        }
    }
    true
}

fn field_root(target: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
    let mut root = target.clone();
    while let SemanticExpressionKind::Field {
        receiver: Some(receiver),
        ..
    } = &root.kind
    {
        root = receiver.clone();
    }
    root
}

fn is_whole_value_source(
    source: &SemanticExpression,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> bool {
    matches!(
        source.kind,
        SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::ArrayElement { .. }
    ) && matches!(&source.ty, TypeConstraint::ManagedValue { ty, .. }
        if lookup.unboxed_instance_size(ty, Some(context)).is_some_and(|s| s > 16))
}

fn aliased(
    stored: &Arc<SemanticExpression>,
    alias: &IndexMap<i32, i32>,
) -> Arc<SemanticExpression> {
    if let SemanticExpressionKind::Local { id, .. } = &stored.kind
        && let Some(via) = alias.get(id)
    {
        let mut node = (**stored).clone();
        if let SemanticExpressionKind::Local { id: node_id, .. } = &mut node.kind {
            *node_id = *via;
        }
        Arc::new(node)
    } else {
        stored.clone()
    }
}

/// 写的值可能是读段局部的单赋值拷贝，顺着拷贝找到读段。
fn piece_root(stored: &Arc<SemanticExpression>, definitions: &Definitions) -> i32 {
    let SemanticExpressionKind::Local { id, .. } = &stored.kind else {
        return -1;
    };
    let mut id = *id;
    let mut seen: HashSet<i32> = HashSet::new();
    while seen.insert(id) {
        let Some(definition) = definitions.get(&id) else {
            break;
        };
        match &definition.kind {
            SemanticExpressionKind::Local { id: inner_id, .. } => {
                id = *inner_id;
            }
            _ => break,
        }
    }
    id
}

/// 一条 store 里的各段：`store.unknown(v, D, off)` 一段；`stp` 的两段第二段位移由调用方按第一段的宽度累加。
/// 降层成字段赋值的写按布局算回它在目的里的偏移。
fn piece_stores(
    statement: &SemanticStatement,
    lookup: &dyn IInstanceFieldLookup,
    context: &TypeKey,
) -> Option<Vec<PieceLane>> {
    match &statement.kind {
        SemanticStatementKind::StoreIntrinsic { .. } => Some(piece_stores_store(statement)),
        SemanticStatementKind::Assign { target, value }
            if matches!(target.kind, SemanticExpressionKind::Field { .. })
                && matches!(
                    value.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Field { .. }
                ) =>
        {
            let (root, offset, width) = field_piece(target, lookup, context)?;
            let (basis, at) = object_address(&root, offset, lookup);
            Some(vec![PieceLane {
                value: value.clone(),
                base: basis,
                offset: at,
                lane: 0,
                single_compound: false,
                width,
            }])
        }
        _ => None,
    }
}

fn piece_stores_store(statement: &SemanticStatement) -> Vec<PieceLane> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return Vec::new();
    };
    if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
        return Vec::new();
    }
    let compound = name.as_ref() == "store.compound";
    let lane = |value: &SemanticExpression,
                base: &SemanticExpression,
                offset: i64,
                lane_no: i32,
                single: bool|
     -> PieceLane {
        PieceLane {
            value: Arc::new(value.clone()),
            base: Arc::new(base.clone()),
            offset,
            lane: lane_no,
            single_compound: single,
            width: 0,
        }
    };
    match arguments.len() {
        2 if is_piece_value(&arguments[0]) => {
            vec![lane(&arguments[0], &arguments[1], 0, 0, compound)]
        }
        3 if is_piece_value(&arguments[0])
            && SemanticConstants::try_int64(&arguments[2]).is_some() =>
        {
            let offset = SemanticConstants::try_int64(&arguments[2]).expect("offset");
            vec![lane(&arguments[0], &arguments[1], offset, 0, compound)]
        }
        3 if compound
            && is_piece_value(&arguments[0])
            && is_piece_value(&arguments[1])
            && SemanticConstants::try_int64(&arguments[2]).is_none() =>
        {
            vec![
                lane(&arguments[0], &arguments[2], 0, 0, false),
                lane(&arguments[1], &arguments[2], 0, 1, false),
            ]
        }
        4 if compound
            && is_piece_value(&arguments[0])
            && is_piece_value(&arguments[1])
            && SemanticConstants::try_int64(&arguments[3]).is_some() =>
        {
            let offset = SemanticConstants::try_int64(&arguments[3]).expect("pair offset");
            vec![
                lane(&arguments[0], &arguments[2], offset, 0, false),
                lane(&arguments[1], &arguments[2], offset, 1, false),
            ]
        }
        // `stp x9, xzr, [x19, #0x28]`：第二路是后面那颗字段的清零，由并组时单独留下（见 KeptLane）。
        4 if compound
            && kept_lane_value(statement).is_some()
            && SemanticConstants::try_int64(&arguments[3]).is_some() =>
        {
            let offset = SemanticConstants::try_int64(&arguments[3]).expect("head offset");
            vec![lane(&arguments[0], &arguments[2], offset, 0, false)]
        }
        3 if compound && kept_lane_value(statement).is_some() => {
            vec![lane(&arguments[0], &arguments[2], 0, 0, false)]
        }
        _ => Vec::new(),
    }
}

/// 写段的值：读段读进来的局部，或就地的一次读。
fn is_piece_value(value: &SemanticExpression) -> bool {
    if matches!(value.kind, SemanticExpressionKind::Local { .. }) {
        return true;
    }
    match &value.kind {
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "load.unknown" | "load.compound") && arguments.len() == 2 => {
            SemanticConstants::try_int64(&arguments[1]).is_some()
        }
        _ => false,
    }
}

/// 成对写的第二路不是局部（`xzr` 的 0 常见）：它不是任何读段搬来的，不能跟着第一路并进整颗拷贝。
fn kept_lane_value(statement: &SemanticStatement) -> Option<SemanticExpression> {
    let SemanticStatementKind::StoreIntrinsic {
        name, arguments, ..
    } = &statement.kind
    else {
        return None;
    };
    if name.as_ref() != "store.compound" {
        return None;
    }
    match arguments.len() {
        4 if is_piece_value(&arguments[0])
            && !is_piece_value(&arguments[1])
            && SemanticConstants::try_int64(&arguments[3]).is_some() =>
        {
            Some(arguments[1].clone())
        }
        3 if is_piece_value(&arguments[0])
            && matches!(arguments[1].kind, SemanticExpressionKind::Constant { .. })
            && SemanticConstants::try_int64(&arguments[2]).is_none() =>
        {
            Some(arguments[1].clone())
        }
        _ => None,
    }
}

/// 并组后留下的那一路：`stp` 两路同宽，第二路紧跟第一路这一段之后，按单路写原样写回。
fn kept_lane(statement: &SemanticStatement, store: &PieceStore) -> Option<SemanticStatement> {
    if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
        return None;
    }
    let second = kept_lane_value(statement)?;
    Some(store_unknown_statement(
        vec![
            second,
            (*store.base).clone(),
            constant_expr(store.offset + store.width as i64, &statement.evidence),
        ],
        store.width,
        statement.evidence.clone(),
    ))
}

/// 读段与写段之间不能再改源、目的基址，也不能有调用。单赋值局部（SSA 名）的那次定义不算改写。
/// 夹着的 `store.*` 写到源上时记下它的位置，整颗写要排在它前面。
fn is_still_valid(
    statements: &[SemanticStatement],
    load_index: i32,
    store_index: i32,
    source: &Arc<SemanticExpression>,
    store_base: &Arc<SemanticExpression>,
    definitions: &Definitions,
    overwritten_at: &mut Option<i32>,
) -> bool {
    *overwritten_at = None;
    for index in (load_index + 1)..store_index {
        if index < 0 {
            continue;
        }
        let statement = &statements[index as usize];
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            && let Some(written) = store_destination_expr(statement)
            && SemanticDefinitions::structurally_equal(&written, source)
        {
            if overwritten_at.is_none() {
                *overwritten_at = Some(index);
            }
            continue;
        }
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if let SemanticExpressionKind::Local { id, .. } = &target.kind
                && definitions.contains_key(id)
            {
                continue;
            }
            let root = field_root(target);
            // 同一次拷贝里排在前面的另一段：写的是目的地的另一段，S 没变。
            if matches!(value.kind, SemanticExpressionKind::Field { .. })
                && SemanticDefinitions::structurally_equal(&field_root(value), source)
                && !SemanticDefinitions::structurally_equal(&root, source)
            {
                continue;
            }
            // 写目的端不改源——源是一颗值（局部）时；源是内存时目的端的写可能就落在它上面。
            if SemanticDefinitions::structurally_equal(&root, source)
                || (SemanticDefinitions::structurally_equal(&root, store_base)
                    && !matches!(source.kind, SemanticExpressionKind::Local { .. }))
                || SemanticDefinitions::structurally_equal(target, source)
            {
                return false;
            }
        }
        if matches!(
            statement.kind,
            SemanticStatementKind::MemoryFence { .. } | SemanticStatementKind::Throw { .. }
        ) || SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|item| has_call_shape(item))
        {
            return false;
        }
    }
    true
}

/// 整颗写挪到 `overwrite` 之前还成立：每一段都读在那之前、每条写都是整条收走的，
/// 目的基址在那之后没有定义或写入。
fn copy_fits_before(
    statements: &[SemanticStatement],
    stores: &[PieceStore],
    overwrite: i32,
    destination_root: &Arc<SemanticExpression>,
) -> bool {
    if stores.iter().any(|store| {
        store.load.index >= overwrite
            || kept_lane(&statements[store.index as usize], store).is_some()
    }) {
        return false;
    }
    let mut base_locals: HashSet<i32> = HashSet::new();
    for store in stores {
        for node in SemanticExpressionWalk::all(Some(&store.base)) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                base_locals.insert(*id);
            }
        }
    }
    let first = stores.iter().map(|s| s.index).min().expect("stores");
    for index in (overwrite + 1)..first {
        if index < 0 {
            continue;
        }
        match &statements[index as usize].kind {
            SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if base_locals.contains(id)) =>
            {
                return false;
            }
            SemanticStatementKind::Assign { target, .. }
                if SemanticDefinitions::structurally_equal(
                    &field_root(target),
                    destination_root,
                ) =>
            {
                return false;
            }
            SemanticStatementKind::StoreIntrinsic { .. }
                if store_destination_expr(&statements[index as usize]).is_some_and(|written| {
                    SemanticDefinitions::structurally_equal(&written, destination_root)
                }) =>
            {
                return false;
            }
            _ => {}
        }
    }
    true
}

/// 除单赋值定义之外还可能被写到的局部：字段写的根、store 的基址、调用的接收者、
/// 按引用交出去的实参、进了未解析调用 / 指针算术的局部。
fn written_locals(method: &SemanticMethod, definitions: &Definitions) -> HashSet<i32> {
    let mut written: HashSet<i32> = HashSet::new();
    for statement in method
        .blocks
        .iter()
        .flat_map(|block| block.statements.iter())
    {
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if !definitions.contains_key(id)) => {
                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                    written.insert(*id);
                }
            }
            SemanticStatementKind::Assign { target, .. }
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                if let SemanticExpressionKind::Local { id, .. } = &field_root(target).kind {
                    written.insert(*id);
                }
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                let start = if arguments.len() >= 3 {
                    arguments.len() - 2
                } else {
                    1
                };
                for argument in &arguments[start.min(arguments.len())..] {
                    mark_address_root(argument, definitions, &mut written);
                }
            }
            _ => {}
        }
        for expression in SemanticExpressionWalk::all_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if let Some(receiver) = receiver
                        && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                    {
                        written.insert(*id);
                    }
                    for (index, argument) in arguments.iter().enumerate() {
                        let by_ref = parameter_types.is_empty()
                            || index >= parameter_types.len()
                            || matches!(
                                parameter_types[index],
                                TypeConstraint::ManagedByRef { .. }
                                    | TypeConstraint::NativePointer { .. }
                            );
                        if by_ref {
                            mark_address_root(argument, definitions, &mut written);
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.starts_with("call.")
                    || name.starts_with("ptr.")
                    || name.starts_with("arm64.") =>
                {
                    for argument in arguments.iter() {
                        mark_address_root(argument, definitions, &mut written);
                    }
                }
                _ => {}
            }
        }
    }
    written
}

fn mark_address_root(
    expression: &SemanticExpression,
    definitions: &Definitions,
    written: &mut HashSet<i32>,
) {
    let (root, _) = FrameAddresses::try_flatten(expression, definitions, None, false);
    if let SemanticExpressionKind::Local { id, .. } = &root.kind {
        written.insert(*id);
    }
}
