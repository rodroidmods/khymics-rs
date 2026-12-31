//! Port of `Khymics.Decompiler/Semantics/AccessPaths/FrameSlotPromotion.cs`.
//!
//! 引擎一的帧区域：把只按固定偏移、固定宽度读写、地址不外泄的帧槽 `[帧基址 + o]` 提升成局部（mem2reg）。
//!
//! NOTE(port): 跨族依赖（lead 接入）：`FramePointerAddressFolding::is_lost_stack_allocation` /
//! `stack_allocation_offset`（F2）、`StackArgumentBinding::outgoing_reads`（F2）、
//! `SemanticDefinitions::collect`（foundation）、`AccessPathFacts::new`（见 linear_address.rs 头注）。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatementKind, TypeConstraint,
};

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::frame_slot_promotion_scan::FrameSlotScanner;
use super::linear_address::{AddressEvaluator, LinearAddress};
use super::semantic_resolvers::IInstanceFieldLookup;

/// 所有已知相对入口 sp 固定偏移的帧基址统一折算到同一个 SP0 坐标系下，消除多段 sub sp 别名盲区。
pub(crate) const CANONICAL_SP0_BASE: i32 = -1;

#[derive(Clone, Debug)]
pub(crate) struct Access {
    pub(crate) base: i32,
    pub(crate) offset: i64,
    pub(crate) width: Option<i32>,
    pub(crate) is_load: bool,
    pub(crate) is_zero_store: bool,
    pub(crate) ty: TypeConstraint,
    pub(crate) evidence: EvidenceSet,
    pub(crate) can_rewrite: bool,
}

impl Access {
    pub(crate) fn new(
        base: i32,
        offset: i64,
        width: Option<i32>,
        is_load: bool,
        is_zero_store: bool,
        ty: TypeConstraint,
        evidence: EvidenceSet,
    ) -> Self {
        Self {
            base,
            offset,
            width,
            is_load,
            is_zero_store,
            ty,
            evidence,
            can_rewrite: true,
        }
    }
}

pub struct FrameSlotPromotion;

impl FrameSlotPromotion {
    pub fn apply(
        method: SemanticMethod,
        folded: &mut i32,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        let facts = Arc::new(AccessPathFacts::new(&method, None));
        // NOTE(port): `SemanticDefinitions::collect`（foundation）。
        let definitions = super::semantic_definitions::SemanticDefinitions::collect(&method);
        let mut bases: HashSet<i32> = HashSet::new();
        let mut base_offsets: IndexMap<i32, i64> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && facts.assign_count(*id) == 1
                    // NOTE(port): `FramePointerAddressFolding`（F2）。
                    && super::frame_pointer_address_folding::FramePointerAddressFolding::is_lost_stack_allocation(
                        value,
                    )
                {
                    bases.insert(*id);
                    // NOTE(port): F2 实 API 为 `try_lost_stack_pointer`（原 `stack_allocation_offset` 签名未落地）。
                    if let Some(allocated) =
                        super::frame_pointer_address_folding::FramePointerAddressFolding::try_lost_stack_pointer(
                            value,
                        )
                    {
                        base_offsets.insert(*id, allocated);
                    }
                }
            }
        }
        if bases.is_empty() {
            return method;
        }
        let trace_frame = crate::cached_env!("IL2CPP_TRACE_FRAME") == Some("1");
        // 出参区：仍会经被调方入口 sp 读的那几格不提升。
        // NOTE(port): `StackArgumentBinding::outgoing_reads`（F2）未落地该方法，出参区暂按空集（deferred）。
        let outgoing_reads: Vec<(i64, i64)> = Vec::new();
        let _ = &definitions;
        let outgoing = Self::outgoing_slots(&bases, &base_offsets, &outgoing_reads);

        let mut evaluator = AddressEvaluator::new(facts.clone());
        let tokens = Self::pair_tokens(&method, &bases, &base_offsets, &mut evaluator, &facts);
        let mut scanner = FrameSlotScanner::new(
            bases.clone(),
            base_offsets.clone(),
            evaluator,
            facts.clone(),
            lookup,
            method.method.declaring_type.clone(),
            tokens.clone(),
        );
        for block in &method.blocks {
            for statement in block.statements.iter() {
                scanner.statement(statement);
            }
        }
        let (accesses, escapes, derived) = scanner.into_parts();
        let mut slots = Self::plan(&accesses, &escapes, &derived);
        for key in slots.keys().copied().collect::<Vec<_>>() {
            if let Some(reserved) = outgoing.get(&key.0) {
                let width = slots[&key].width.max(1) as i64;
                if reserved
                    .iter()
                    .any(|(start, end)| key.1 < *end && *start < key.1 + width)
                {
                    slots.shift_remove(&key);
                }
            }
        }
        if trace_frame {
            let mut flat: Vec<String> = Vec::new();
            for ranges in escapes.values() {
                for (start, end) in ranges {
                    flat.push(if *end == i64::MAX {
                        format!("{start}+")
                    } else {
                        format!("[{start},{end})")
                    });
                }
            }
            eprintln!(
                "[frame] {} escapes={} promoted={}",
                method.method.name,
                flat.join(","),
                slots.len()
            );
            // 按 (base, offset) 分组、按 offset 排序打印（C# 日志的等价输出）。
            let mut groups: IndexMap<(i32, i64), Vec<&Access>> = IndexMap::new();
            for access in &accesses {
                groups
                    .entry((access.base, access.offset))
                    .or_default()
                    .push(access);
            }
            let mut keys: Vec<(i32, i64)> = groups.keys().copied().collect();
            keys.sort_by_key(|k| k.1);
            for key in keys {
                let items = &groups[&key];
                let detail: Vec<String> = items
                    .iter()
                    .map(|a| {
                        format!(
                            "{}{}:{}",
                            if a.is_load {
                                "L"
                            } else if a.is_zero_store {
                                "Z"
                            } else {
                                "S"
                            },
                            a.width.map(|w| w.to_string()).unwrap_or_else(|| "?".into()),
                            Self::kind_of(&a.ty)
                                .map(|k| format!("{k:?}"))
                                .unwrap_or_else(|| a.ty.variant_name().to_string())
                        )
                    })
                    .collect();
                eprintln!(
                    "[frame]   +{} {} {}",
                    key.1,
                    if slots.contains_key(&key) {
                        "OK "
                    } else {
                        "-- "
                    },
                    detail.join(" ")
                );
            }
        }
        if slots.is_empty() {
            return method;
        }

        let mut next = Self::next_local_id(&method);
        let mut locals: IndexMap<(i32, i64), Arc<SemanticExpression>> = IndexMap::new();
        for (key, slot) in &slots {
            let local = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Local {
                    id: next,
                    preferred_name: None,
                    ssa_identity: 0,
                },
                ty: slot.ty.clone(),
                evidence: slot.evidence.clone(),
            });
            next += 1;
            locals.insert(*key, local);
        }
        // 成对读的每条已提升 lane 在读点上抄进一颗新局部。
        let mut lanes: IndexMap<(i32, i64), Arc<SemanticExpression>> = IndexMap::new();
        for (token, pair) in &tokens {
            for (lane, _) in &pair.lanes {
                if let Some(slot) =
                    slots.get(&(pair.base, pair.offset + lane * pair.lane_width as i64))
                    && slot.width == pair.lane_width
                {
                    let local = Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: next,
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: slot.ty.clone(),
                        evidence: slot.evidence.clone(),
                    });
                    next += 1;
                    lanes.insert((*token, *lane), local);
                }
            }
        }

        let dead = super::frame_slot_promotion_plan::DeadBytes::new(&accesses, &escapes);
        let mut count = 0i32;
        let evaluator2 = AddressEvaluator::new(facts.clone());
        let blocks: Vec<khymics_core::ir::SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| {
                let mut statements = Vec::new();
                for statement in block.statements.iter() {
                    // evaluator 在 Rewrite 内按语句设置 Use；此处每语句新建以保持 C# 共享实例语义的近似。
                    let mut eval = AddressEvaluator::new(facts.clone());
                    let _ = &evaluator2;
                    statements.extend(Self::rewrite(
                        statement,
                        &bases,
                        &base_offsets,
                        &mut eval,
                        &slots,
                        &locals,
                        &tokens,
                        &lanes,
                        &dead,
                        &mut count,
                        lookup,
                        &method.method.declaring_type,
                    ));
                }
                khymics_core::ir::SemanticBlock {
                    id: block.id,
                    statements: statements.into(),
                    exception_successors: block.exception_successors.clone(),
                }
            })
            .collect();
        *folded += count;
        if count == 0 {
            method
        } else {
            AccessPathFolding::with_blocks(&method, blocks)
        }
    }

    /// 出参区字节区间换算到各个帧基址上。
    fn outgoing_slots(
        bases: &HashSet<i32>,
        base_offsets: &IndexMap<i32, i64>,
        reads: &[(i64, i64)],
    ) -> IndexMap<i32, Vec<(i64, i64)>> {
        let mut result: IndexMap<i32, Vec<(i64, i64)>> = IndexMap::new();
        if reads.is_empty() {
            return result;
        }
        if !base_offsets.is_empty() {
            result.insert(CANONICAL_SP0_BASE, reads.to_vec());
        }
        let min_sp0 = reads.iter().map(|r| r.0).min().unwrap_or(0);
        let shifted: Vec<(i64, i64)> = reads
            .iter()
            .map(|r| (r.0 - min_sp0, r.1 - min_sp0))
            .collect();
        for local_id in bases {
            if !base_offsets.contains_key(local_id) {
                let mut v = reads.to_vec();
                v.extend(shifted.iter().copied());
                result.insert(*local_id, v);
            }
        }
        result
    }

    /// 外泄的帧地址够得着 `[from, to)` 里的字节。
    pub(crate) fn escaped(
        escapes: &IndexMap<i32, Vec<(i64, i64)>>,
        frame: i32,
        from: i64,
        to: i64,
    ) -> bool {
        escapes
            .get(&frame)
            .is_some_and(|ranges| ranges.iter().any(|(s, e)| *s < to && *e > from))
    }

    pub(crate) fn try_frame_relative(
        address: Option<&LinearAddress>,
        bases: &HashSet<i32>,
        base_offsets: Option<&IndexMap<i32, i64>>,
    ) -> Option<(i32, i64)> {
        let address = address?;
        if address.base.is_some() || address.terms.len() != 1 {
            return None;
        }
        let term = &address.terms[0];
        if term.scale != 1 {
            return None;
        }
        let SemanticExpressionKind::Local { id, .. } = &term.index.kind else {
            return None;
        };
        if !bases.contains(id) {
            return None;
        }
        Some(match base_offsets.and_then(|m| m.get(id)) {
            Some(allocated) => (CANONICAL_SP0_BASE, allocated + address.offset),
            None => (*id, address.offset),
        })
    }

    pub(crate) fn width(ty: &TypeConstraint) -> Option<i32> {
        match ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => {
                Some(if *width <= 8 { 1 } else { width / 8 })
            }
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if *width > 0 => {
                    Some(if *width <= 8 { 1 } else { width / 8 })
                }
                _ => None,
            },
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => Some(8),
            _ => None,
        }
    }

    fn next_local_id(method: &SemanticMethod) -> i32 {
        let mut max = -1i32;
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind {
                        max = max.max(*id);
                    }
                }
            }
        }
        max + 1
    }

    // 供兄弟文件（Plan/Scan/Rewrite）以 C# 同名引用的类型别名。
}
