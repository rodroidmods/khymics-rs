//! Port of `Khymics.Decompiler/Semantics/FrameValueLayoutFolding.cs` (764 lines).
//!
//! 帧上的值类型被拆成 `load/store.compound(帧, 位移)` 时，位移是对象起点加字段偏移。
//! 只在本方法已经出现的值类型里找：字段宽度和这次访存一致、至少两次访存落在同一颗对象上、
//! 而且没有第二种类型能同样解释这些位移，才收成字段。对上两种类型时，本地模型只能从这两种里选。
//!
//! NOTE(port): C# 的 `FullySharedGenericAbi.LayoutVariesWithShared(type, lookup, context)`
//! 在 Rust 侧走 `FullySharedGenericAbi::layout_varies_with_shared_lookup`（优先 metadata 视图，
//! 无视图时回退同名静态启发式，结果等价）。`IL2CPP_TRACE_LAYOUT=1` 的诊断走 `eprintln!`
//! （stderr），与 C# 的 `Console.Error.WriteLine` 同。

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};

/// C# `record FrameValueLayoutFoldingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FrameValueLayoutFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

#[derive(Clone, Debug)]
struct LayoutField {
    offset: i64,
    width: i32,
    key: FieldKey,
    ty: TypeConstraint,
}

#[derive(Clone, Debug)]
struct Placement {
    root: i32,
    ty: TypeKey,
    start: i64,
    explained: i32,
    fields: HashMap<i64, LayoutField>,
}

#[derive(Clone, Copy, Debug)]
struct Site {
    root: i32,
    offset: i64,
    width: i32,
    store: bool,
}

pub struct FrameValueLayoutFolding;

fn trace_layout_enabled() -> bool {
    crate::cached_env!("IL2CPP_TRACE_LAYOUT") == Some("1")
}

impl FrameValueLayoutFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FrameValueLayoutFoldingResult {
        let Some(lookup) = lookup else {
            return FrameValueLayoutFoldingResult { method, folded: 0 };
        };
        let definitions = SemanticDefinitions::collect(&method);
        let sites = Self::collect(&method, &definitions);
        if sites.len() < 2 {
            return FrameValueLayoutFoldingResult { method, folded: 0 };
        }

        let context = method.method.declaring_type.clone();
        let layouts = Self::layouts(&method, lookup, &context);
        let placements = Self::placements(&sites, &layouts);
        let candidates: Vec<(Placement, i64)> = Self::choose(&placements, &method)
            .into_iter()
            .filter(|(placement, offset)| {
                sites.iter().any(|site| {
                    site.store
                        && site.root == placement.root
                        && placement.fields.contains_key(&site.offset)
                }) && placement.fields.contains_key(offset)
            })
            .collect();
        let chosen = Self::consistent(&method, candidates, &sites, &layouts, &definitions);

        if trace_layout_enabled() {
            eprintln!(
                "[frame-layout] {} sites={} types={} placements={} chosen={}",
                method.method.name,
                sites.len(),
                layouts.len(),
                placements.len(),
                chosen.len()
            );
            let mut offsets: Vec<String> = Vec::new();
            for site in &sites {
                let rendered = format!("{}/{}", site.offset, site.width);
                if !offsets.contains(&rendered) {
                    offsets.push(rendered);
                }
            }
            eprintln!(
                "[frame-layout] 位移 {}",
                offsets.into_iter().take(24).collect::<Vec<_>>().join(",")
            );
            for (layout_key, layout_fields) in layouts.iter().take(12) {
                let fields_text = layout_fields
                    .iter()
                    .map(|field| format!("{}@{}w{}", field.key.name, field.offset, field.width))
                    .collect::<Vec<_>>()
                    .join(",");
                eprintln!("[frame-layout] layout {} {}", layout_key.name, fields_text);
            }
            let mut ordered = placements.clone();
            ordered.sort_by(|left, right| right.explained.cmp(&left.explained));
            for placement in ordered.iter().take(8) {
                let fields_text = placement
                    .fields
                    .iter()
                    .map(|(offset, field)| format!("{}@{}", field.key.name, offset))
                    .collect::<Vec<_>>()
                    .join(",");
                eprintln!(
                    "[frame-layout]   {} @{} n={} {}",
                    placement.ty.full_name(),
                    placement.start,
                    placement.explained,
                    fields_text
                );
            }
        }

        if chosen.is_empty() {
            return FrameValueLayoutFoldingResult { method, folded: 0 };
        }

        let mut receivers: HashMap<(i32, String, i64), Arc<SemanticExpression>> = HashMap::new();
        let mut next_id: i32 = {
            let mut max_seen: Option<i32> = None;
            for block in &method.blocks {
                for statement in block.statements.iter() {
                    for expression in SemanticExpressionWalk::all_statement(statement) {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                            max_seen = Some(max_seen.map_or(*id, |best| best.max(*id)));
                        }
                    }
                }
            }
            max_seen.unwrap_or(0) + 1
        };
        let mut plan: HashMap<(i32, i64), (Arc<SemanticExpression>, LayoutField)> = HashMap::new();
        for (placement, offset) in &chosen {
            let receiver_key = (placement.root, placement.ty.full_name(), placement.start);
            let receiver = receivers
                .entry(receiver_key)
                .or_insert_with(|| {
                    let created = SemanticExpression::local(
                        next_id,
                        None,
                        TypeConstraint::ManagedValue {
                            ty: placement.ty.clone(),
                            evidence: EvidenceSet::empty(),
                        },
                        EvidenceSet::empty(),
                    );
                    next_id += 1;
                    Arc::new(created)
                })
                .clone();
            plan.insert(
                (placement.root, *offset),
                (receiver, placement.fields[offset].clone()),
            );
        }

        let folded = Cell::new(0i32);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for statement in block.statements.iter() {
                let mut updated = SemanticExpressionRewrite::statement(
                    statement,
                    &|expression: Arc<SemanticExpression>| {
                        Self::fold_load(expression, &definitions, &plan, &folded)
                    },
                    false,
                );
                if matches!(updated.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && let Some((value, root, offset)) = Self::try_store(&updated, &definitions)
                    && let Some(slot) = plan.get(&(root, offset))
                    && Self::value_fits(&value, &slot.1.ty)
                {
                    folded.set(folded.get() + 1);
                    let evidence = updated.evidence.clone();
                    updated = SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Field {
                                    key: slot.1.key.clone(),
                                    receiver: Some(slot.0.clone()),
                                    is_static: false,
                                },
                                ty: slot.1.ty.clone(),
                                evidence: evidence.clone(),
                            }),
                            value,
                        },
                        evidence,
                    };
                }
                statements.push(updated);
            }
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }

        if trace_layout_enabled() && folded.get() > 0 {
            eprintln!(
                "[frame-layout] {} folded={}",
                method.method.name,
                folded.get()
            );
        }

        if folded.get() == 0 {
            FrameValueLayoutFoldingResult { method, folded: 0 }
        } else {
            FrameValueLayoutFoldingResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                folded: folded.get(),
            }
        }
    }

    /// <summary>
    /// 选中的一颗对象，它那段帧上的每一次访存都得落成它的字段，每一次写都得写得进去（值的类型对得上字段）。只改了读、
    /// 写没改（成对写、类型对不上的写），或者那段帧的地址交给了调用，接收者就成了没人赋值的局部，读它读到的是 default（错码：
    /// UniTask 完全共享的 GetAwaiter 里溢出的 memcpy 长度和返回缓冲指针被读成一颗没定义的 UniTask`1 的字段）。
    /// </summary>
    fn consistent(
        method: &SemanticMethod,
        chosen: Vec<(Placement, i64)>,
        sites: &[Site],
        layouts: &IndexMap<TypeKey, Vec<LayoutField>>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(Placement, i64)> {
        let statements: Vec<&SemanticStatement> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .collect();
        // C# 按 Placement 记录分组；各份的 Placement 同源同键，这里以 (Root, Type.FullName, Start) 为组键（与 Placements 的去重键一致）。
        let mut groups: Vec<(Placement, Vec<(Placement, i64)>)> = Vec::new();
        for item in chosen {
            let group_key = (item.0.root, item.0.ty.full_name(), item.0.start);
            if let Some(group) = groups.iter_mut().find(|(placement, _)| {
                (placement.root, placement.ty.full_name(), placement.start) == group_key
            }) {
                group.1.push(item);
            } else {
                groups.push((item.0.clone(), vec![item]));
            }
        }

        let mut kept: Vec<(Placement, i64)> = Vec::new();
        for (placement, group) in &groups {
            let Some(layout_fields) = layouts.get(&placement.ty) else {
                continue;
            };
            let Some(max_end) = layout_fields
                .iter()
                .map(|field| field.offset + field.width as i64)
                .max()
            else {
                continue;
            };
            let end = placement.start + max_end;
            let picked: HashSet<i64> = group.iter().map(|item| item.1).collect();
            if placement.fields.keys().all(|key| picked.contains(key))
                && sites
                    .iter()
                    .filter(|site| {
                        site.root == placement.root
                            && site.offset < end
                            && placement.start < site.offset + site.width as i64
                    })
                    .all(|site| {
                        placement
                            .fields
                            .get(&site.offset)
                            .is_some_and(|field| field.width == site.width)
                    })
                && statements
                    .iter()
                    .all(|statement| Self::untouched(statement, placement, end, definitions))
            {
                kept.extend(group.iter().cloned());
            }
        }
        kept
    }

    /// 这条语句不经别的途径碰那颗对象：写进去的值对得上字段，那段帧（或它下面的地址）没交给调用、没被存起来。
    fn untouched(
        statement: &SemanticStatement,
        placement: &Placement,
        end: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        fn reaches(
            address: &Arc<SemanticExpression>,
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
            placement: &Placement,
            end: i64,
        ) -> bool {
            match FrameValueLayoutFolding::try_address(address, definitions) {
                Some((root, offset)) => root == placement.root && offset < end,
                None => false,
            }
        }

        if let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
            && name.as_ref().starts_with("store.")
        {
            match Self::try_store(statement, definitions) {
                Some((value, root, offset)) if root == placement.root => {
                    let width = Self::width_of_store(statement).unwrap_or(8) as i64;
                    if offset < end
                        && placement.start < offset + width
                        && match placement.fields.get(&offset) {
                            Some(field) => !Self::value_fits(&value, &field.ty),
                            None => true,
                        }
                    {
                        return false;
                    }
                }
                _ => {
                    if let Some(last) = arguments.last() {
                        let (basis_address, displacement): (Arc<SemanticExpression>, i64) =
                            if let Some(displacement) = SemanticConstants::try_int64(last)
                                && arguments.len() >= 3
                            {
                                (
                                    Arc::new(arguments[arguments.len() - 2].clone()),
                                    displacement,
                                )
                            } else {
                                (Arc::new(last.clone()), 0i64)
                            };
                        if let Some((other_root, other_offset)) =
                            Self::try_address(&basis_address, definitions)
                            && other_root == placement.root
                            && other_offset + displacement < end
                            && placement.start < other_offset + displacement + 32
                        {
                            return false;
                        }
                    }
                }
            }

            // 存起来的值是那段帧的地址。
            let tail_count = if arguments
                .last()
                .is_some_and(|last| SemanticConstants::try_int64(last).is_some())
            {
                2usize
            } else {
                1usize
            };
            let take_count = arguments.len().saturating_sub(tail_count);
            return !arguments[..take_count]
                .iter()
                .any(|argument| reaches(&Arc::new(argument.clone()), definitions, placement, end));
        }

        for expression in SemanticExpressionWalk::all_statement(statement) {
            let mut handed: Vec<Arc<SemanticExpression>> = Vec::new();
            match &expression.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    receiver,
                    structure_return,
                    ..
                } => {
                    handed.extend(arguments.iter().map(|argument| Arc::new(argument.clone())));
                    if let Some(receiver) = receiver {
                        handed.push(receiver.clone());
                    }
                    if let Some(sret) = structure_return {
                        handed.push(sret.clone());
                    }
                }
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    handed.extend(arguments.iter().map(|argument| Arc::new(argument.clone())));
                }
                // 地址算式本身不是交出去；它流进调用时在调用的实参里认。
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if !name.as_ref().starts_with("load.")
                    && !name.as_ref().starts_with("ptr.")
                    && !name.as_ref().starts_with("arm64.") =>
                {
                    handed.extend(arguments.iter().map(|argument| Arc::new(argument.clone())));
                }
                _ => {}
            }
            if handed
                .iter()
                .any(|address| reaches(address, definitions, placement, end))
            {
                return false;
            }
        }

        true
    }

    /// 帧地址（根与 TryFrameOffset 认的一样，是帧分配局部）：沿局部定义剥 ± 常数与 ptr.add / ptr.subtract。
    fn try_address(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        let root: i32;
        let mut offset: i64 = 0;
        let mut current = expression.clone();
        for _step in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "-" | "sub")
                    && SemanticConstants::try_int64(right).is_some() =>
                {
                    offset -= SemanticConstants::try_int64(right).unwrap();
                    current = left.clone();
                    continue;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add")
                    && SemanticConstants::try_int64(right).is_some() =>
                {
                    offset += SemanticConstants::try_int64(right).unwrap();
                    current = left.clone();
                    continue;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "add")
                    && SemanticConstants::try_int64(left).is_some() =>
                {
                    offset += SemanticConstants::try_int64(left).unwrap();
                    current = right.clone();
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "ptr.add" | "arm64.add")
                    && arguments.len() == 2
                    && SemanticConstants::try_int64(&arguments[1]).is_some() =>
                {
                    offset += SemanticConstants::try_int64(&arguments[1]).unwrap();
                    current = Arc::new(arguments[0].clone());
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.subtract"
                    && arguments.len() == 2
                    && SemanticConstants::try_int64(&arguments[1]).is_some() =>
                {
                    offset -= SemanticConstants::try_int64(&arguments[1]).unwrap();
                    current = Arc::new(arguments[0].clone());
                    continue;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    let defined = definitions.get(id)?;
                    if FramePointerAddressFolding::is_lost_stack_allocation(defined) {
                        root = *id;
                        return Some((root, offset));
                    }
                    current = defined.clone();
                    continue;
                }
                _ => return None,
            }
        }
        None
    }

    fn choose(placements: &[Placement], _method: &SemanticMethod) -> Vec<(Placement, i64)> {
        let mut picked: Vec<(Placement, i64)> = Vec::new();
        let mut ambiguous: HashMap<String, Vec<(Placement, i64)>> = HashMap::new();
        let mut offsets: Vec<i64> = Vec::new();
        for placement in placements {
            for offset in placement.fields.keys() {
                if !offsets.contains(offset) {
                    offsets.push(*offset);
                }
            }
        }
        for offset in offsets {
            let covering: Vec<&Placement> = placements
                .iter()
                .filter(|placement| placement.fields.contains_key(&offset))
                .collect();
            if covering.is_empty() {
                continue;
            }

            // 同一种类型能沿字段表滑动、把同一位移解释成不同字段时，没有唯一布局。
            let mut anchored: Vec<&Placement> = Vec::new();
            let mut type_groups: Vec<(String, Vec<&Placement>)> = Vec::new();
            for placement in &covering {
                let full_name = placement.ty.full_name();
                if let Some(group) = type_groups.iter_mut().find(|(name, _)| *name == full_name) {
                    group.1.push(placement);
                } else {
                    type_groups.push((full_name, vec![placement]));
                }
            }
            for (_name, group) in &type_groups {
                let mut starts: Vec<i64> = Vec::new();
                for placement in group {
                    if !starts.contains(&placement.start) {
                        starts.push(placement.start);
                    }
                }
                if starts.len() == 1 {
                    anchored.extend(group.iter().copied());
                }
            }
            if anchored.is_empty() {
                continue;
            }

            let best = anchored
                .iter()
                .map(|placement| placement.explained)
                .max()
                .unwrap();
            let winners: Vec<&Placement> = anchored
                .iter()
                .copied()
                .filter(|placement| placement.explained == best)
                .collect();
            let mut types: Vec<String> = Vec::new();
            for placement in &winners {
                let full_name = placement.ty.full_name();
                if !types.contains(&full_name) {
                    types.push(full_name);
                }
            }
            let mut field_names: Vec<Arc<str>> = Vec::new();
            for placement in &winners {
                let field_name = placement.fields[&offset].key.name.clone();
                if !field_names.contains(&field_name) {
                    field_names.push(field_name);
                }
            }
            if types.len() == 1 && field_names.len() == 1 {
                picked.push(((*winners[0]).clone(), offset));
                continue;
            }

            let mut sorted_types = types.clone();
            sorted_types.sort();
            let key = sorted_types.join("|");
            let group = ambiguous.entry(key).or_default();
            for winner in &winners {
                group.push(((*winner).clone(), offset));
            }
        }
        let _ = ambiguous;
        picked
    }

    fn placements(sites: &[Site], layouts: &IndexMap<TypeKey, Vec<LayoutField>>) -> Vec<Placement> {
        let mut placements: Vec<Placement> = Vec::new();
        let mut seen: HashSet<(i32, String, i64)> = HashSet::new();
        for (ty, fields) in layouts.iter() {
            if fields.len() < 2 {
                continue;
            }
            let size = fields
                .iter()
                .map(|field| field.offset + field.width as i64)
                .max()
                .unwrap_or(0);
            for site in sites {
                for field in fields {
                    if field.width != site.width {
                        continue;
                    }
                    let start = site.offset - field.offset;
                    if start % 4 != 0 || !seen.insert((site.root, ty.full_name(), start)) {
                        continue;
                    }

                    let mut explained: HashMap<i64, LayoutField> = HashMap::new();
                    for other in sites {
                        if other.root != site.root {
                            continue;
                        }
                        let relative = other.offset - start;
                        if relative < 0 || relative >= size {
                            continue;
                        }
                        if let Some(match_field) = fields.iter().find(|candidate| {
                            candidate.offset == relative && candidate.width == other.width
                        }) {
                            explained.insert(other.offset, match_field.clone());
                        }
                    }

                    if explained.len() >= 2 {
                        placements.push(Placement {
                            root: site.root,
                            ty: ty.clone(),
                            start,
                            explained: explained.len() as i32,
                            fields: explained,
                        });
                    }
                }
            }
        }
        placements
    }

    fn layouts(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> IndexMap<TypeKey, Vec<LayoutField>> {
        let mut layouts: IndexMap<TypeKey, Vec<LayoutField>> = IndexMap::new();
        for ty in Self::value_types(method, lookup, context) {
            // 布局随 T 变的类型（完全共享实例、带类型形参的）：metadata 给的那份字段偏移不是运行时的，拿来对位移就是瞎猜。
            if FullySharedGenericAbi::layout_varies_with_shared_lookup(
                &ty,
                Some(lookup),
                Some(context),
            ) {
                continue;
            }
            let Some(size) = lookup.unboxed_instance_size(&ty, Some(context)) else {
                continue;
            };
            if size <= 0 || size > 1024 {
                continue;
            }

            let mut starts: Vec<(i64, InstanceFieldBinding)> = Vec::new();
            if let Some(complete) = lookup.complete_unboxed_instance_fields(&ty, Some(context))
                && !complete.is_empty()
            {
                let mut sorted = complete;
                sorted.sort_by_key(|(offset, _)| *offset);
                starts.extend(sorted);
            } else {
                let mut previous: Option<Arc<str>> = None;
                for offset in 0..size as i64 {
                    let Some(binding) = lookup.find_instance_field(&ty, offset, Some(context))
                    else {
                        continue;
                    };
                    if previous.as_ref() == Some(&binding.key.name) {
                        continue;
                    }
                    previous = Some(binding.key.name.clone());
                    starts.push((offset, binding));
                }
            }

            let mut fields: Vec<LayoutField> = Vec::new();
            for index in 0..starts.len() {
                let end_offset = if index + 1 < starts.len() {
                    starts[index + 1].0
                } else {
                    size as i64
                };
                let gap = (end_offset - starts[index].0) as i32;
                let width = Self::width_of(&starts[index].1, gap, lookup, context);
                if width <= 0 {
                    continue;
                }
                fields.push(LayoutField {
                    offset: starts[index].0,
                    width,
                    key: starts[index].1.key.clone(),
                    ty: starts[index].1.ty.clone(),
                });
            }

            if fields.len() >= 2 {
                layouts.insert(ty, fields);
            }
        }
        layouts
    }

    fn width_of(
        binding: &InstanceFieldBinding,
        gap: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        match &binding.ty {
            TypeConstraint::ManagedReference { .. } => {
                if gap >= 8 {
                    8
                } else {
                    0
                }
            }
            TypeConstraint::ManagedValue { ty: nested, .. } => {
                if let Some(size) = lookup.unboxed_instance_size(nested, Some(context))
                    && size > 0
                    && size <= gap
                {
                    return size;
                }
                gap
            }
            TypeConstraint::Integer { width, .. }
                if matches!(*width, 8 | 16 | 32 | 64) && *width / 8 <= gap =>
            {
                *width / 8
            }
            TypeConstraint::Float { width, .. }
                if matches!(*width, 32 | 64) && *width / 8 <= gap =>
            {
                *width / 8
            }
            _ => gap,
        }
    }

    fn value_types(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Vec<TypeKey> {
        let mut found: IndexMap<String, TypeKey> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    Self::consider_type(&expression.ty, lookup, context, &mut found);
                    if let SemanticExpressionKind::Field { key, .. } = &expression.kind {
                        Self::consider_key(&key.declaring_type, lookup, context, &mut found);
                    }
                    if let SemanticExpressionKind::Call {
                        method: Some(called),
                        ..
                    } = &expression.kind
                    {
                        Self::consider_key(&called.declaring_type, lookup, context, &mut found);
                    }
                }
            }
        }
        for parameter in method.parameters.iter() {
            Self::consider_type(&parameter.ty, lookup, context, &mut found);
        }
        found.into_values().collect()
    }

    fn value_type_add(
        ty: Option<&TypeKey>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        found: &mut IndexMap<String, TypeKey>,
    ) {
        let Some(key) = ty else {
            return;
        };
        if key.name.is_empty()
            || lookup.is_value_type(key, Some(context)) != Some(true)
            || found.len() >= 40
        {
            return;
        }
        found.entry(key.full_name()).or_insert_with(|| key.clone());
    }

    fn consider_key(
        key: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        found: &mut IndexMap<String, TypeKey>,
    ) {
        Self::value_type_add(Some(key), lookup, context, found);
        for argument in key.arguments() {
            Self::consider_key(argument, lookup, context, found);
        }
    }

    fn consider_type(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        found: &mut IndexMap<String, TypeKey>,
    ) {
        match ty {
            TypeConstraint::ManagedValue { ty: value, .. } => {
                Self::consider_key(value, lookup, context, found);
            }
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } => {
                Self::consider_key(reference, lookup, context, found);
            }
            _ => {}
        }
    }

    fn collect(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<Site> {
        let mut sites: Vec<Site> = Vec::new();
        let mut missed = 0;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &expression.kind
                else {
                    continue;
                };
                if !matches!(name.as_ref(), "load.unknown" | "load.compound") {
                    continue;
                }
                let fallback_width = if name.as_ref() == "load.compound" {
                    16
                } else {
                    8
                };
                if let Some((root, offset, width)) = Self::try_access(
                    arguments,
                    fallback_width,
                    *access_width,
                    &expression.ty,
                    definitions,
                ) {
                    sites.push(Site {
                        root,
                        offset,
                        width,
                        store: false,
                    });
                    continue;
                }
                if name.as_ref() == "load.compound" && missed < 3 && trace_layout_enabled() {
                    missed += 1;
                    let shown: Arc<SemanticExpression> = arguments
                        .first()
                        .map(|argument| Arc::new(argument.clone()))
                        .unwrap_or_else(|| expression.clone());
                    eprintln!(
                        "[frame-layout] 没对上帧 {}",
                        SemanticDump::expression(&shown)
                    );
                }
            }

            if matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if matches!(name.as_ref(), "store.unknown" | "store.compound"))
                && let Some((_, store_root, store_offset)) = Self::try_store(statement, definitions)
                && let Some(store_width) = Self::width_of_store(statement)
            {
                sites.push(Site {
                    root: store_root,
                    offset: store_offset,
                    width: store_width,
                    store: true,
                });
            }
        }
        sites
    }

    fn value_fits(value: &Arc<SemanticExpression>, field_type: &TypeConstraint) -> bool {
        if SemanticConstants::try_int64(value) == Some(0) {
            return !matches!(field_type, TypeConstraint::ManagedReference { .. });
        }

        match &value.ty {
            TypeConstraint::Integer { .. } => matches!(
                field_type,
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
            ),
            TypeConstraint::Float { .. } => {
                matches!(field_type, TypeConstraint::Float { .. })
            }
            TypeConstraint::ManagedReference { .. } => {
                matches!(field_type, TypeConstraint::ManagedReference { .. })
            }
            TypeConstraint::ManagedValue { ty: left, .. } => {
                matches!(field_type, TypeConstraint::ManagedValue { ty: right, .. } if TypeKey::same_definition(left, right))
            }
            _ => false,
        }
    }

    fn fold_load(
        expression: Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        plan: &HashMap<(i32, i64), (Arc<SemanticExpression>, LayoutField)>,
        folded: &Cell<i32>,
    ) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
        else {
            return expression;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") {
            return expression;
        }
        let fallback_width = if name.as_ref() == "load.compound" {
            16
        } else {
            8
        };
        let Some((root, offset, _width)) = Self::try_access(
            arguments,
            fallback_width,
            *access_width,
            &expression.ty,
            definitions,
        ) else {
            return expression;
        };
        let Some(slot) = plan.get(&(root, offset)) else {
            return expression;
        };
        folded.set(folded.get() + 1);
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: slot.1.key.clone(),
                receiver: Some(slot.0.clone()),
                is_static: false,
            },
            ty: slot.1.ty.clone(),
            evidence: expression.evidence.clone(),
        })
    }

    fn width_of_store(statement: &SemanticStatement) -> Option<i32> {
        let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
        else {
            return None;
        };
        if *access_width > 0 {
            return Some(*access_width);
        }
        Some(if name.as_ref() == "store.compound" {
            16
        } else {
            8
        })
    }

    fn try_store(
        store: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(Arc<SemanticExpression>, i32, i64)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };
        if arguments.len() < 2 {
            return None;
        }
        let value = Arc::new(arguments[0].clone());
        if let Some(displacement) = SemanticConstants::try_int64(&arguments[arguments.len() - 1])
            && arguments.len() >= 3
        {
            let address = Arc::new(arguments[arguments.len() - 2].clone());
            let (root, basis) = Self::try_frame_offset(&address, definitions)?;
            let offset = basis + displacement;
            return (arguments.len() == 3).then_some((value, root, offset));
        }
        let address = Arc::new(arguments[arguments.len() - 1].clone());
        let (root, offset) = Self::try_frame_offset(&address, definitions)?;
        (arguments.len() == 2).then_some((value, root, offset))
    }

    fn try_access(
        arguments: &[SemanticExpression],
        fallback_width: i32,
        access_width: i32,
        ty: &TypeConstraint,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64, i32)> {
        let mut width = if access_width > 0 {
            access_width
        } else {
            fallback_width
        };
        if arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let mut displacement: i64 = 0;
        if arguments.len() == 2 {
            displacement = SemanticConstants::try_int64(&arguments[1])?;
        }
        let basis_address = Arc::new(arguments[0].clone());
        let (root, basis) = Self::try_frame_offset(&basis_address, definitions)?;
        let offset = basis + displacement;
        if width <= 0 {
            width = match ty {
                TypeConstraint::Integer { width: w, .. } if matches!(*w, 8 | 16 | 32 | 64) => {
                    *w / 8
                }
                TypeConstraint::Float { width: w, .. } if matches!(*w, 32 | 64) => *w / 8,
                _ => 0,
            };
        }
        (width > 0).then_some((root, offset, width))
    }

    fn try_frame_offset(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        let mut offset: i64 = 0;
        let mut current = expression.clone();
        for _step in 0..6 {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && operator.as_ref() == "+"
                && let Some(right_value) = SemanticConstants::try_int64(right)
            {
                offset += right_value;
                current = left.clone();
                continue;
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && operator.as_ref() == "+"
                && let Some(left_value) = SemanticConstants::try_int64(left)
            {
                offset += left_value;
                current = right.clone();
                continue;
            }

            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return None;
            };
            let local_id = *id;
            let defined = definitions.get(&local_id)?;
            if FramePointerAddressFolding::is_lost_stack_allocation(defined) {
                return Some((local_id, offset));
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &defined.kind
                && operator.as_ref() == "+"
                && let Some(added) = SemanticConstants::try_int64(right)
            {
                offset += added;
                current = left.clone();
                continue;
            }
            current = defined.clone();
        }
        None
    }
}
