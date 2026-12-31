//! Port of `Khymics.Decompiler/Semantics/FrameVariableRecovery.cs` (9541 lines) —
//! foundation types landed this round: `EvidenceKind`, `Candidate`, `Slot`,
//! `FrameBlockMoves`, store/load accessors, and `FrameAddressResolver`
//! (ctor + `TryOffset`/`TryLocal`/`TryConstant`/`OnFrameRoot`/`CollectAddressCells`/
//! `CollectReusedCellLoads`/`TryAddressCell`). The evidence-collection family
//! (CollectEvidence through RefineSharedInstantiations) is ported below; the main
//! `Apply` pipeline (`RewriteDefinedSlots`/`BlockAccessedSlots`/`StrandedReadSlots`/
//! `ApplyPassedByValue` :834-1259) is wired below, with the `Rewriter` class
//! (:5740-9540) ported through `Run` (:6365) and the rewrite families to the end
//! of the class (:9533); see the `FrameRewriter` doc for port notes. Partial
//! bodies (RegionWebs/SpillWebs/WideCopies/ZeroFills/PointerFacts) live in
//! their sibling files.
//!
//! `JumpTableRegistry?` param of `Apply` 按 C# 原式穿到分网/拆宽拷贝各趟与
//! 末段 `FrameCopyPropagation::apply` 的 `jumpTables`。
//! `CollectAddressCells`/`CollectReusedCellLoads` live here; `PointerFact`/
//! `SolvePointers`/`AddressFlow` live in `frame_variable_recovery_pointer_facts.rs`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::ir::{
    ByRefDirection, ConstValue, ManagedArrayType, MemoryRegion, SemanticBlock, SemanticExpression,
    SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::address_form::AddressForm;
use super::dead_local_elimination::DeadLocalElimination;
use super::frame_copy_propagation::FrameCopyPropagation;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::method_info_call_folding::MethodInfoCallFolding;
use super::semantic_constants::SemanticConstants;
use super::semantic_def_use::SemanticDefUse;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, InstanceFieldBinding};

/// C# `record FrameVariableRecoveryResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FrameVariableRecoveryResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 证据强度（C# `EvidenceKind`）。
///
/// NOTE(port): C# 里 `StructureReturn` 与 `ByRefParameter` 同为 12（枚举别名，
/// 按值相等）；Rust 不允许重复判别式，故强度值走 `rank()`，相等与次序按 rank 比较。
#[derive(Clone, Copy, Debug)]
pub(crate) enum EvidenceKind {
    PairLane,
    TypedLoad,
    PrimitiveThis,
    TypedStore,
    ByValueArgument,
    ValueThis,
    StructureReturn,
    ByRefParameter,
}

impl EvidenceKind {
    pub(crate) fn rank(self) -> i32 {
        match self {
            EvidenceKind::PairLane => 3,
            EvidenceKind::TypedLoad => 4,
            EvidenceKind::PrimitiveThis => 5,
            EvidenceKind::TypedStore => 6,
            EvidenceKind::ByValueArgument => 8,
            EvidenceKind::ValueThis => 10,
            EvidenceKind::StructureReturn | EvidenceKind::ByRefParameter => 12,
        }
    }
}

impl PartialEq for EvidenceKind {
    fn eq(&self, other: &Self) -> bool {
        self.rank() == other.rank()
    }
}

impl Eq for EvidenceKind {}

impl PartialOrd for EvidenceKind {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for EvidenceKind {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank().cmp(&other.rank())
    }
}

/// 一次证据候选。C# `Candidate`。
#[derive(Clone, Debug)]
pub(crate) struct Candidate {
    pub start: i64,
    pub ty: TypeKey,
    pub size: i64,
    pub kind: EvidenceKind,
    pub evidence: EvidenceSet,
    pub defines: bool,
    pub pointer: bool,
}

/// 一格帧变量。C# `Slot`。
#[derive(Clone, Debug)]
pub(crate) struct Slot {
    pub start: i64,
    pub size: i64,
    pub ty: TypeKey,
    pub local: SemanticExpression,
    pub is_scalar: bool,
    pub versioned: bool,
}

impl Slot {
    pub fn new(
        start: i64,
        size: i64,
        ty: TypeKey,
        local: SemanticExpression,
        is_scalar: bool,
    ) -> Self {
        Self {
            start,
            size,
            ty,
            local,
            is_scalar,
            versioned: false,
        }
    }

    pub fn versioned(
        start: i64,
        size: i64,
        ty: TypeKey,
        local: SemanticExpression,
        is_scalar: bool,
    ) -> Self {
        Self {
            start,
            size,
            ty,
            local,
            is_scalar,
            versioned: true,
        }
    }

    pub fn end(&self) -> i64 {
        self.start + self.size
    }

    pub fn contains(&self, offset: i64) -> bool {
        offset >= self.start && offset < self.end()
    }
}

/// 一次把结构体返回值写进帧缓冲的调用。C# `StructureReturnSite`。
#[derive(Clone, Debug)]
pub(crate) struct StructureReturnSite {
    pub offset: i64,
    pub ty: TypeKey,
}

/// 一片帧到帧的整块搬运。C# `FrameCopy` (:3151)。
///
/// NOTE(port): C# 的 `Dictionary<FrameCopy, TypeKey>`（引用相等）改以拷贝在
/// `copies` 列表中的下标为键（`ReachingReturnTypes` 返回 `HashMap<usize, TypeKey>`）；
/// `WholeSlotCopies` 的结果表以 `(BlockId, Order)` 为键（同一句 `stp` 的多片共用同一键，
/// 与 C# 按语句引用相等同效）。
#[derive(Clone, Debug)]
pub(crate) struct FrameCopy {
    pub destination: i64,
    pub source: i64,
    pub width: i64,
    pub store: SemanticStatement,
    pub block_id: i32,
    pub order: i32,
}

/// 帧上一片被写进一颗有类型的（不在帧上）值。C# `ValueCopy` (:2608)。
#[derive(Clone, Debug)]
pub(crate) struct ValueCopy {
    pub destination: SemanticExpression,
    pub ty: TypeKey,
    pub offset: i64,
    pub source: i64,
    pub width: i64,
}

/// 帧上被整块读走的区间与所有非占位写（C# `FrameBlockMoves`）。
#[derive(Clone, Debug, Default)]
pub(crate) struct FrameBlockMoves {
    pub reads: Vec<(i64, i64)>,
    pub writes: Vec<(i64, i64)>,
}

impl FrameBlockMoves {
    pub fn carries_other_data(&self, start: i64, end: i64) -> bool {
        self.reads.iter().any(|read| {
            read.0 < end
                && start < read.1
                && self.writes.iter().any(|write| {
                    write.0 < read.1 && read.0 < write.1 && (write.0 < start || write.0 >= end)
                })
        })
    }

    pub fn collect(method: &SemanticMethod, resolver: &FrameAddressResolver) -> Self {
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind
                && let Some((store_offset, values, _)) =
                    FrameVariableRecovery::try_store_access_full(statement, resolver)
                && !values.is_empty()
            {
                let lane_bytes = if *access_width > 0 {
                    *access_width / values.len() as i32
                } else {
                    0
                };
                let mut cursor = store_offset;
                for value in &values {
                    let bytes = if lane_bytes > 0 {
                        lane_bytes as i64
                    } else {
                        FrameVariableRecovery::stored_width(statement, value)
                    };
                    let is_placeholder = matches!(
                        value.kind,
                        SemanticExpressionKind::Unknown { .. }
                    ) || matches!(&value.kind, SemanticExpressionKind::Constant { value: v, .. } if matches!(v, khymics_core::ir::ConstValue::Null | khymics_core::ir::ConstValue::I64(0) | khymics_core::ir::ConstValue::U64(0) | khymics_core::ir::ConstValue::I32(0) | khymics_core::ir::ConstValue::U32(0) | khymics_core::ir::ConstValue::F32(0.0) | khymics_core::ir::ConstValue::F64(0.0)));
                    if !is_placeholder {
                        writes.push((cursor, cursor + bytes));
                    }
                    cursor += bytes;
                }
            }

            for expression in SemanticExpressionWalk::all_statement(statement) {
                if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                    && let Some((load_offset, width)) =
                        FrameVariableRecovery::try_load_access(&expression, resolver)
                    && width >= 16
                {
                    reads.push((load_offset, load_offset + width as i64));
                }
            }
        }
        Self { reads, writes }
    }
}

const LIVE_IN_PREFIX: &str = "未绑定的 SSA live-in ";

pub struct FrameVariableRecovery;

impl FrameVariableRecovery {
    /// 栈格恢复出的变量在证据上记的规则。C# `FrameVariableRule`.
    pub const FRAME_VARIABLE_RULE: &str = "frame.variable";

    /// 这颗局部是栈格恢复出的变量（`FrameVariableRule`）。
    /// C# `IsFrameVariable(SemanticExpression.Local)`: 证据里有该规则即可。
    /// (Rust adaptation: 参数是整颗表达式，判据只看证据规则，不要求 Local 种类。)
    pub fn is_frame_variable(expression: &SemanticExpression) -> bool {
        expression
            .evidence
            .items()
            .iter()
            .any(|item| item.rule_id.as_ref() == Self::FRAME_VARIABLE_RULE)
    }

    fn frame_evidence(evidence: &EvidenceSet) -> EvidenceSet {
        if evidence
            .items()
            .iter()
            .any(|item| item.rule_id.as_ref() == Self::FRAME_VARIABLE_RULE)
        {
            evidence.clone()
        } else {
            evidence.add(EvidenceRef::new(
                EvidenceSourceKind::Derived,
                EvidenceConfidence::Fact,
                Self::FRAME_VARIABLE_RULE,
                "栈格变量",
            ))
        }
    }

    pub(crate) fn is_stack_pointer(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Unknown { reason, .. } if Self::is_stack_pointer_live_in(reason))
            || matches!(&expression.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if Self::is_stack_pointer_name(Some(name)))
    }

    pub(crate) fn is_stack_pointer_name(name: Option<&str>) -> bool {
        matches!(name, Some("sp" | "wsp"))
    }

    pub(crate) fn is_stack_pointer_live_in(reason: &str) -> bool {
        let Some(rest) = reason.strip_prefix(LIVE_IN_PREFIX) else {
            return false;
        };
        rest.starts_with("sp#") || rest.starts_with("wsp#") || rest == "sp" || rest == "wsp"
    }

    /// C# `Apply` (FrameVariableRecovery.cs:108 三参形重载 -> :256 四参本体)：
    /// `splitSpillWebs: true`、`regionRounds = RegionRounds (3)`、`wideCopyRounds = WideCopyRounds (8)`。
    ///
    /// `jumpTables` 按 C# 原式穿到分网入口 `split_region_webs`/`split_spill_webs`
    /// 的 `flow_successors` 与各趟递归。
    /// `lookup` 为 None 时 C# 仍走证据收集（各收集器内 null 守卫、字段查询退化），Rust 侧
    /// `collect_evidence`/`build_slots` 等签名要 `&dyn IInstanceFieldLookup`，无对应 null 形，
    /// 故 None 时只跑栈保护拆除后返回（同 `apply_wide_copies` 的 None 退化先例）。
    /// 末段 `RewriteDefinedSlots` 依赖 `Rewriter` 类（:5740-9540，已全量移植，见
    /// `FrameRewriter` doc）；分网/拆宽拷贝各趟递归按原式接线。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        jump_tables: Option<&JumpTableRegistry>,
    ) -> FrameVariableRecoveryResult {
        Self::apply_inner(
            method,
            lookup,
            true,
            jump_tables,
            super::frame_variable_recovery_wide_copies::REGION_ROUNDS,
            super::frame_variable_recovery_wide_copies::WIDE_COPY_ROUNDS,
        )
    }

    /// C# `Apply` 四参本体 (:256-502)，参数序同 C#。
    fn apply_inner(
        mut method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        split_spill_webs: bool,
        jump_tables: Option<&JumpTableRegistry>,
        region_rounds: i32,
        wide_copy_rounds: i32,
    ) -> FrameVariableRecoveryResult {
        let mut resolver = FrameAddressResolver::new(&method);
        let mut definitions = SemanticDefinitions::collect(&method);
        let (protector_free, protector_folded_count) =
            Self::remove_stack_protector_resolver(method, &resolver);
        let mut protector_folded = protector_folded_count;
        // NOTE(port): Rust 所有权下 `method` 已移入上行调用，无条件收回；
        // `folded == 0` 时 helper 返回等价方法（`keep_reachable` 空表），仅 resolver 重建保留 C# 的条件式。
        method = protector_free;
        if protector_folded > 0 {
            resolver = FrameAddressResolver::new(&method);
        }

        if let Some(lookup) = lookup
            && let Some((retyped_method, count)) = Self::retype_stored_struct_phis(&method, lookup)
        {
            method = retyped_method;
            protector_folded += count;
            resolver = FrameAddressResolver::new(&method);
        }

        if let Some(lookup) = lookup
            && let Some(narrowed) = Self::trailing_hfa_lanes(&method, &resolver, lookup)
        {
            method = narrowed;
            resolver = FrameAddressResolver::new(&method);
        }

        if let Some((narrowed_loads, count)) =
            Self::narrow_single_use_compound_frame_loads(&method, &resolver)
        {
            method = narrowed_loads;
            protector_folded += count;
            resolver = FrameAddressResolver::new(&method);
            definitions = SemanticDefinitions::collect(&method);
        }

        if !resolver.has_frame() {
            return FrameVariableRecoveryResult {
                method,
                folded: protector_folded,
            };
        }

        let Some(lookup) = lookup else {
            // NOTE(port): 见 `apply` doc（Rust 证据收集器无 null-lookup 形）。
            return FrameVariableRecoveryResult {
                method,
                folded: protector_folded,
            };
        };

        let mut candidates: Vec<Candidate> = Vec::new();
        let mut structure_returns: IndexMap<usize, StructureReturnSite> = IndexMap::new();
        let mut sret_receiver_arguments: HashMap<i64, Option<Vec<TypeKey>>> = HashMap::new();
        let mut copies: Vec<FrameCopy> = Vec::new();
        let mut value_copies: Vec<ValueCopy> = Vec::new();
        let returned_storage = Self::returned_storage_locals(&method);
        let moves = FrameBlockMoves::collect(&method, &resolver);
        for block in &method.blocks {
            Self::collect_implicit_structure_returns(
                block,
                &resolver,
                lookup,
                &mut candidates,
                &mut structure_returns,
            );
            let mut reaching: HashMap<i32, SemanticExpression> = HashMap::new();
            for (order, statement) in block.statements.iter().enumerate() {
                Self::collect_evidence(
                    statement,
                    &resolver,
                    lookup,
                    &mut candidates,
                    &mut sret_receiver_arguments,
                    &mut structure_returns,
                    &reaching,
                    &definitions,
                    &moves,
                );
                Self::collect_frame_copy(
                    statement,
                    &resolver,
                    &reaching,
                    &mut copies,
                    block.id,
                    order as i32,
                );
                Self::collect_value_copy(statement, &resolver, &reaching, &mut value_copies);
                Self::collect_memcpy_copy(
                    statement,
                    &resolver,
                    lookup,
                    &method.method.declaring_type,
                    &mut candidates,
                    &mut copies,
                    block.id,
                    order as i32,
                    &returned_storage,
                    &definitions,
                );
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    reaching.insert(*id, (**value).clone());
                }
            }
        }

        Self::collect_returned_pair_loads(
            &method,
            &resolver,
            lookup,
            &definitions,
            &mut candidates,
        );
        Self::type_frames_copied_into_values(&mut candidates, &value_copies, lookup);
        let reaching_returns =
            Self::reaching_return_types(&method, &copies, &structure_returns, lookup);
        Self::propagate_types_along_copies(&mut candidates, &copies, Some(&reaching_returns));

        if Self::trace_frame_enabled() {
            for copy in &copies {
                eprintln!(
                    "[frame] 帧拷贝 {} -> {} 宽={}",
                    copy.source, copy.destination, copy.width
                );
            }
            for candidate in &candidates {
                eprintln!(
                    "[frame] 候选表 @{} {:?} size={}",
                    candidate.start, candidate.ty, candidate.size
                );
            }
        }

        let refined =
            Self::refine_shared_instantiations(candidates, &sret_receiver_arguments, Some(lookup));

        if region_rounds > 0
            && let Some((swept_method, swept_split)) = Self::split_region_webs(
                &method,
                &resolver,
                &refined,
                lookup,
                jump_tables,
                true,
                None,
                true,
            )
        {
            let again = Self::apply_inner(
                swept_method,
                Some(lookup),
                split_spill_webs,
                jump_tables,
                region_rounds,
                wide_copy_rounds,
            );
            return FrameVariableRecoveryResult {
                method: again.method,
                folded: again.folded + swept_split + protector_folded,
            };
        }

        if region_rounds > 0 {
            let shared = Self::wider_stored_scalars(&method, &resolver, &refined, lookup);
            if !shared.is_empty()
                && let Some((untangled_method, untangled_split)) = Self::split_region_webs(
                    &method,
                    &resolver,
                    &refined,
                    lookup,
                    jump_tables,
                    false,
                    Some(&shared),
                    false,
                )
            {
                let again = Self::apply_inner(
                    untangled_method,
                    Some(lookup),
                    split_spill_webs,
                    jump_tables,
                    region_rounds - 1,
                    wide_copy_rounds,
                );
                return FrameVariableRecoveryResult {
                    method: again.method,
                    folded: again.folded + untangled_split + protector_folded,
                };
            }
        }

        if region_rounds > 0 {
            let regions = Self::split_region_webs(
                &method,
                &resolver,
                &refined,
                lookup,
                jump_tables,
                false,
                None,
                false,
            );
            let distinct_values = !Self::colored_slots(&refined, lookup).is_empty()
                || Self::has_cut_fields(&refined, lookup, Some(&method.method.declaring_type));
            let colored = if regions.is_some()
                || !Self::abandoned_slots(&refined, lookup).is_empty()
                || distinct_values
                || Self::has_float_over_reference(&method, &resolver, &refined, lookup)
            {
                Self::split_region_webs(
                    &method,
                    &resolver,
                    &refined,
                    lookup,
                    jump_tables,
                    true,
                    None,
                    false,
                )
            } else {
                None
            };
            if regions.is_some() || colored.is_some() {
                let plain = Self::apply_inner(
                    method.clone(),
                    Some(lookup),
                    split_spill_webs,
                    jump_tables,
                    0,
                    wide_copy_rounds,
                );
                let mut best_score = if distinct_values && colored.is_some() {
                    i32::MAX
                } else {
                    Self::unsettled_frame_accesses(&plain.method, lookup)
                };
                let plain_folded = plain.folded;
                let mut best = FrameVariableRecoveryResult {
                    method: plain.method,
                    folded: plain_folded + protector_folded,
                };
                if let Some((moved_method, moved_split)) = regions {
                    // NOTE(port): C# 此处递归不传 wideCopyRounds，取默认值 WideCopyRounds(8)。
                    let again = Self::apply_inner(
                        moved_method,
                        Some(lookup),
                        split_spill_webs,
                        jump_tables,
                        region_rounds - 1,
                        super::frame_variable_recovery_wide_copies::WIDE_COPY_ROUNDS,
                    );
                    let score = Self::unsettled_frame_accesses(&again.method, lookup);
                    if Self::trace_frame_enabled() {
                        eprintln!(
                            "[frame] {} 按网拆：未落位 {}",
                            again.method.method,
                            score
                        );
                    }
                    if score < best_score {
                        best_score = score;
                        let again_folded = again.folded;
                        best = FrameVariableRecoveryResult {
                            method: again.method,
                            folded: again_folded + moved_split + protector_folded,
                        };
                    }
                }
                if let Some((split_method, split_count)) = colored {
                    // NOTE(port): 同上，wideCopyRounds 取 C# 默认值 8。
                    let again = Self::apply_inner(
                        split_method,
                        Some(lookup),
                        split_spill_webs,
                        jump_tables,
                        region_rounds - 1,
                        super::frame_variable_recovery_wide_copies::WIDE_COPY_ROUNDS,
                    );
                    let score = Self::unsettled_frame_accesses(&again.method, lookup);
                    if Self::trace_frame_enabled() {
                        eprintln!(
                            "[frame] {} 每段按网拆：未落位 {}",
                            again.method.method, score
                        );
                    }
                    if score < best_score || (score == 0 && best_score == 0) {
                        let again_folded = again.folded;
                        best = FrameVariableRecoveryResult {
                            method: again.method,
                            folded: again_folded + split_count + protector_folded,
                        };
                    }
                }
                return best;
            }
        }

        if split_spill_webs
            && let Some((webs_method, webs_split)) =
                Self::split_spill_webs(&method, &resolver, &refined, lookup, jump_tables)
        {
            let again = Self::apply_inner(
                webs_method,
                Some(lookup),
                false,
                jump_tables,
                region_rounds.max(1),
                wide_copy_rounds,
            );
            return FrameVariableRecoveryResult {
                method: again.method,
                folded: again.folded + webs_split + protector_folded,
            };
        }

        let mut slots = Self::build_slots(&refined, lookup, &method);
        let aliased = Self::aliased_through_unresolved_locals(&method, &resolver);
        if !aliased.is_empty() {
            slots.retain(|slot| !aliased.iter().any(|offset| slot.contains(*offset)));
        }
        let escaped = Self::pointer_escaped_offsets(&method, &resolver, lookup);
        if !escaped.is_empty() {
            let lowest = *escaped.iter().min().unwrap();
            slots.retain(|slot| slot.end() <= lowest);
        }
        let composite_parts =
            Self::narrow_scalars_under_written_wide_load(&method, &resolver, &slots);
        if !composite_parts.is_empty() {
            slots.retain(|slot| !composite_parts.contains(&slot_local_id(slot)));
        }

        if wide_copy_rounds > 0
            && let Some(split_copies) =
                Self::split_wide_copies(&method, &resolver, &slots, lookup, false)
        {
            // C# `FrameCopyPropagation.Apply(..., forwardOnly: true, jumpTables)`
            // （`drop_dead_stores: false` 同 C# 默认）。
            let propagated =
                FrameCopyPropagation::apply(split_copies, Some(lookup), true, jump_tables, false)
                    .method;
            let again = Self::apply_inner(
                propagated,
                Some(lookup),
                split_spill_webs,
                jump_tables,
                region_rounds,
                wide_copy_rounds - 1,
            );
            return FrameVariableRecoveryResult {
                method: again.method,
                folded: again.folded + 1 + protector_folded,
            };
        }

        if slots.is_empty() {
            return FrameVariableRecoveryResult {
                method,
                folded: protector_folded,
            };
        }

        Self::trace(&method, &slots);
        let (rewritten, folded) = Self::rewrite_defined_slots(
            &method,
            slots,
            &resolver,
            &structure_returns,
            &copies,
            Some(lookup),
        );
        if folded + protector_folded == 0 {
            FrameVariableRecoveryResult { method, folded: 0 }
        } else {
            FrameVariableRecoveryResult {
                method: rewritten,
                folded: folded + protector_folded,
            }
        }
    }

    /// C# `ApplyPassedByValue` (FrameVariableRecovery.cs:1210)：只补按值传的大结构体，
    /// 不再收集别的证据。`Rewriter` 依赖同 `apply`。
    pub fn apply_passed_by_value(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> FrameVariableRecoveryResult {
        let Some(lookup) = lookup else {
            return FrameVariableRecoveryResult { method, folded: 0 };
        };
        let resolver = FrameAddressResolver::new(&method);
        if !resolver.has_frame() {
            return FrameVariableRecoveryResult { method, folded: 0 };
        }
        let mut candidates: Vec<Candidate> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    ..
                } = &expression.kind
                else {
                    continue;
                };
                Self::collect_passed_by_value(
                    arguments,
                    parameter_types,
                    &expression.evidence,
                    &resolver,
                    lookup,
                    &mut candidates,
                );
            }
        }
        if candidates.is_empty() {
            return FrameVariableRecoveryResult { method, folded: 0 };
        }
        let slots = Self::build_slots(&candidates, lookup, &method);
        if slots.is_empty() {
            return FrameVariableRecoveryResult { method, folded: 0 };
        }
        let structure_returns: IndexMap<usize, StructureReturnSite> = IndexMap::new();
        let copies: Vec<FrameCopy> = Vec::new();
        let (rewritten, folded) = Self::rewrite_defined_slots(
            &method,
            slots,
            &resolver,
            &structure_returns,
            &copies,
            Some(lookup),
        );
        if folded == 0 {
            FrameVariableRecoveryResult { method, folded: 0 }
        } else {
            FrameVariableRecoveryResult {
                method: rewritten,
                folded,
            }
        }
    }

    /// C# `RewriteDefinedSlots` (FrameVariableRecovery.cs:834)：四趟试提升，
    /// 读无定义 / 被整块访问 / 读不到提升写的槽逐趟剔除。
    ///
    /// NOTE(port): C# 的 `Func<List<Slot>, Rewriter> create` 在 Rust 收成
    /// `resolver`/`structure_returns`/`copies` 三参，每趟内 `whole_slot_copies(kept, copies)`
    /// 现算（同 C# 的 `WholeSlotCopies(kept, copies)`）；槽身份以 `kept` 下标记
    /// （C# 为 `HashSet<Slot>` 引用相等，Rust 侧重走下标与 landed 约定一致）。
    /// `block_accessed_slots`/`stranded_read_slots` 的返回集合同理走下标。
    pub(crate) fn rewrite_defined_slots(
        method: &SemanticMethod,
        slots: Vec<Slot>,
        resolver: &FrameAddressResolver,
        structure_returns: &IndexMap<usize, StructureReturnSite>,
        copies: &[FrameCopy],
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let before = SemanticDefUse::undefined_reads(method);
        let mut kept = slots;
        for _attempt in 0..4 {
            if kept.is_empty() {
                break;
            }
            let whole = Self::whole_slot_copies(&kept, copies);
            let mut rewriter = FrameRewriter::new(
                method,
                resolver,
                kept.clone(),
                structure_returns.clone(),
                whole,
            );
            let (rewritten, folded) = rewriter.run(lookup);
            let mut undefined = SemanticDefUse::undefined_reads(&rewritten);
            undefined.retain(|id| !before.contains(id));
            let mut broken: HashSet<usize> = HashSet::new();
            for (index, slot) in kept.iter().enumerate() {
                if undefined.contains(&slot_local_id(slot)) {
                    broken.insert(index);
                }
            }
            let return_buffers = rewriter.structure_return_offsets().clone();
            broken.extend(Self::block_accessed_slots(
                method,
                &kept,
                &return_buffers,
                lookup,
            ));
            broken.extend(Self::stranded_read_slots(
                method,
                &rewritten,
                &kept,
                &return_buffers,
            ));
            if broken.is_empty() {
                return (rewritten, folded);
            }
            if Self::trace_frame_enabled() {
                let parts: Vec<String> = kept
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| broken.contains(index))
                    .map(|(_, slot)| {
                        format!(
                            "@{}{}",
                            slot.start,
                            if undefined.contains(&slot_local_id(slot)) {
                                "(读无定义)"
                            } else {
                                "(被整块访问)"
                            }
                        )
                    })
                    .collect();
                eprintln!(
                    "[frame] {} 不提升无定义的槽：{}",
                    method.method,
                    parts.join(",")
                );
            }
            kept = kept
                .into_iter()
                .enumerate()
                .filter(|(index, _)| !broken.contains(index))
                .map(|(_, slot)| slot)
                .collect();
        }
        (method.clone(), 0)
    }

    /// C# `BlockAccessedSlots` (FrameVariableRecovery.cs:878)：经帧地址整块读写盖到的槽。
    /// 返回槽在 `slots` 中的下标集（见 `rewrite_defined_slots` NOTE）。
    pub(crate) fn block_accessed_slots(
        method: &SemanticMethod,
        slots: &[Slot],
        return_buffers: &HashSet<i64>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HashSet<usize> {
        let mut touched: HashSet<usize> = HashSet::new();
        let resolver = FrameAddressResolver::new(method);
        if !resolver.has_frame() {
            return touched;
        }
        let definitions = SemanticDefinitions::collect(method);
        let mut access_ranges: Option<Vec<(i64, i64)>> = None;
        let context = &method.method.declaring_type;
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                else {
                    continue;
                };
                let Some(operands) = Self::block_access_operands(name) else {
                    continue;
                };
                let arguments = MethodInfoCallFolding::without_compiler_hidden_method_info_list(
                    arguments.clone(),
                );
                let size = if arguments.len() >= 3 {
                    SemanticConstants::try_int64(&arguments[2]).filter(|size| *size > 0)
                } else {
                    None
                };
                let Some(size) = size else {
                    for index in operands {
                        let index = *index as usize;
                        if index >= arguments.len() {
                            continue;
                        }
                        if let Some(dyn_start) = resolver.try_offset(&arguments[index]) {
                            for (slot_index, slot) in slots.iter().enumerate() {
                                if !slot.versioned
                                    && !return_buffers.contains(&slot.start)
                                    && slot.end() > dyn_start
                                {
                                    touched.insert(slot_index);
                                }
                            }
                        } else if AddressForm::of(&Arc::new(arguments[index].clone()), &definitions)
                            .terms
                            .contains_key(AddressForm::FRAME_ATOM)
                        {
                            for (slot_index, slot) in slots.iter().enumerate() {
                                if !slot.versioned && !return_buffers.contains(&slot.start) {
                                    touched.insert(slot_index);
                                }
                            }
                        }
                    }
                    continue;
                };
                for index in operands {
                    let index = *index as usize;
                    if matches!(name.as_ref(), "call.memset" | "memset")
                        && SemanticConstants::try_int64(&arguments[1]) == Some(0)
                        && let Some(zeroed) = resolver.try_offset(&arguments[index])
                        && (slots.iter().any(|slot| {
                            Self::is_field_aligned_zero_fill(
                                slot,
                                zeroed,
                                size,
                                lookup,
                                Some(context),
                            )
                        }) || Self::slots_tiling_zero_fill(
                            slots,
                            zeroed,
                            size,
                            access_ranges.get_or_insert_with(|| {
                                Self::zero_fill_access_ranges(method, &resolver)
                            }),
                        )
                        .is_some())
                    {
                        continue;
                    }
                    if let Some(start) = resolver.try_offset(&arguments[index]) {
                        let is_whole_or_field = slots.iter().any(|slot| {
                            (slot.start == start && Self::sizes_agree(size, slot.size))
                                || (matches!(
                                    name.as_ref(),
                                    "call.memcpy" | "memcpy" | "call.memmove" | "memmove"
                                ) && Self::is_field_aligned_block_copy(
                                    slot, start, size, lookup, context,
                                ))
                        });
                        if !is_whole_or_field {
                            for (slot_index, slot) in slots.iter().enumerate() {
                                if !slot.versioned
                                    && !return_buffers.contains(&slot.start)
                                    && slot.start < start + size
                                    && start < slot.end()
                                {
                                    touched.insert(slot_index);
                                }
                            }
                        }
                    } else if index < arguments.len()
                        && AddressForm::of(&Arc::new(arguments[index].clone()), &definitions)
                            .terms
                            .contains_key(AddressForm::FRAME_ATOM)
                    {
                        for (slot_index, slot) in slots.iter().enumerate() {
                            if !slot.versioned && !return_buffers.contains(&slot.start) {
                                touched.insert(slot_index);
                            }
                        }
                    }
                }
            }
        }
        touched
    }

    /// C# `IsFieldAlignedBlockCopy` (FrameVariableRecovery.cs:967)。
    pub(crate) fn is_field_aligned_block_copy(
        slot: &Slot,
        start: i64,
        size: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> bool {
        let Some(lookup) = lookup else {
            return false;
        };
        if slot.is_scalar || start < slot.start || start + size > slot.end() {
            return false;
        }
        let relative_offset = start - slot.start;
        let Some(field) = lookup.find_instance_field(&slot.ty, relative_offset, Some(context))
        else {
            return false;
        };
        let field_type = match &field.ty {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(referenced),
                ..
            } if lookup.is_value_type(referenced, Some(context)) == Some(true) => {
                Some(referenced.clone())
            }
            _ => None,
        };
        field_type.is_some_and(|field_type| {
            lookup
                .unboxed_instance_size(&field_type, Some(context))
                .is_some_and(|field_size| Self::sizes_agree(size, field_size as i64))
        })
    }

    /// C# `StrandedReadSlots` (FrameVariableRecovery.cs:1008)：改写后还读内存、又盖到已提升槽的读。
    /// 返回槽在 `slots` 中的下标集（见 `rewrite_defined_slots` NOTE）。
    pub(crate) fn stranded_read_slots(
        original: &SemanticMethod,
        rewritten: &SemanticMethod,
        slots: &[Slot],
        return_buffers: &HashSet<i64>,
    ) -> HashSet<usize> {
        let mut stranded: HashSet<usize> = HashSet::new();
        let resolver = FrameAddressResolver::new(rewritten);
        if !resolver.has_frame() {
            return stranded;
        }
        let original_resolver = FrameAddressResolver::new(original);
        let mut original_writes: Vec<(i64, i64)> = Vec::new();
        for statement in original
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && let Some((stored, values)) =
                    Self::try_store_access(statement, &original_resolver)
                && !values.is_empty()
            {
                let width = Self::written_width(statement, &values);
                original_writes.push((stored, stored + width));
            }
        }

        let mut reads: Vec<(i64, i64)> = Vec::new();
        let mut writes: Vec<(i64, i64)> = Vec::new();
        let mut used: HashSet<i32> = HashSet::new();
        for statement in rewritten
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let nodes: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    SemanticExpressionWalk::all(Some(value))
                }
                _ => SemanticExpressionWalk::all_statement(statement),
            };
            for node in nodes {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    used.insert(*id);
                }
            }
        }

        fn collect_uses(
            expression: &SemanticExpression,
            part_uses: &mut HashMap<i32, HashSet<(i64, i32)>>,
            whole_uses: &mut HashSet<i32>,
        ) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &expression.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                && let Some(index) = SemanticConstants::try_int64(&arguments[1])
            {
                part_uses
                    .entry(*id)
                    .or_default()
                    .insert((index, *access_width));
                return;
            }
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                whole_uses.insert(*id);
                return;
            }
            for child in SemanticExpressionWalk::children(expression) {
                collect_uses(&child, part_uses, whole_uses);
            }
        }

        let mut part_uses: HashMap<i32, HashSet<(i64, i32)>> = HashMap::new();
        let mut whole_uses: HashSet<i32> = HashSet::new();
        for statement in rewritten
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let roots: Vec<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    vec![value.clone()]
                }
                _ => SemanticExpressionWalk::roots(statement),
            };
            for root in &roots {
                collect_uses(root, &mut part_uses, &mut whole_uses);
            }
        }

        fn used_bytes(
            holder_id: i32,
            holder_ty: &TypeConstraint,
            width: i64,
            whole_uses: &HashSet<i32>,
            part_uses: &HashMap<i32, HashSet<(i64, i32)>>,
        ) -> Option<Vec<(i64, i64)>> {
            let half = width / 2;
            let mut ranges: Vec<(i64, i64)> = Vec::new();
            if whole_uses.contains(&holder_id) {
                match holder_ty {
                    TypeConstraint::Integer { width: bits, .. }
                        if *bits > 0 && (i64::from(*bits) / 8) <= half =>
                    {
                        ranges.push((0, half));
                    }
                    _ => return None,
                }
            }
            if let Some(lanes) = part_uses.get(&holder_id) {
                for (lane, lane_width) in lanes {
                    if !matches!(lane, 0 | 1) || (*lane_width as i64) != half {
                        return None;
                    }
                    ranges.push((*lane * half, (*lane + 1) * half));
                }
            }
            Some(ranges)
        }

        for statement in rewritten
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && let Some((stored, values)) = Self::try_store_access(statement, &resolver)
                && !values.is_empty()
            {
                let width = Self::written_width(statement, &values);
                writes.push((stored, stored + width));
            }

            let mut holder: Option<(i32, TypeConstraint)> = None;
            let mut dead_ptr: Option<usize> = None;
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                if matches!(value.kind, SemanticExpressionKind::RuntimeIntrinsic { .. }) {
                    holder = Some((*id, target.ty.clone()));
                }
                if !used.contains(id) {
                    dead_ptr = Some(Arc::as_ptr(value) as usize);
                }
            }

            for node in SemanticExpressionWalk::all_statement(statement) {
                let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &node.kind else {
                    continue;
                };
                if !matches!(name.as_ref(), "load.unknown" | "load.compound") {
                    continue;
                }
                if dead_ptr == Some(Arc::as_ptr(&node) as usize) {
                    continue;
                }
                let Some((loaded, width)) = Self::try_load_access(&node, &resolver) else {
                    continue;
                };
                if width <= 0 {
                    continue;
                }
                let width64 = width as i64;
                let direct = matches!(
                    &statement.kind,
                    SemanticStatementKind::Assign { value, .. } if Arc::ptr_eq(value, &node)
                );
                if let Some((holder_id, holder_ty)) = &holder
                    && direct
                    && matches!(width, 8 | 16)
                    && let Some(consumed) =
                        used_bytes(*holder_id, holder_ty, width64, &whole_uses, &part_uses)
                {
                    reads.extend(
                        consumed
                            .iter()
                            .map(|range| (loaded + range.0, loaded + range.1)),
                    );
                    continue;
                }
                reads.push((loaded, loaded + width64));
            }
        }

        for (slot_index, slot) in slots.iter().enumerate() {
            if slot.versioned || return_buffers.contains(&slot.start) {
                continue;
            }
            for (start, end) in &reads {
                let low = (*start).max(slot.start);
                let high = (*end).min(slot.end());
                if low < high
                    && writes
                        .iter()
                        .filter(|write| write.0 < high && low < write.1)
                        .count()
                        < original_writes
                            .iter()
                            .filter(|write| write.0 < high && low < write.1)
                            .count()
                {
                    stranded.insert(slot_index);
                    break;
                }
                if low < high && !writes.iter().any(|write| write.0 < high && low < write.1) {
                    stranded.insert(slot_index);
                    break;
                }
            }
        }
        stranded
    }

    /// C# `BlockAccessOperands` (FrameVariableRecovery.cs:1185)：整块访问的内存实参位置。
    pub(crate) fn block_access_operands(name: &str) -> Option<&'static [i32]> {
        match name {
            "call.memcpy" | "memcpy" | "call.memmove" | "memmove" => Some(&[0, 1]),
            "call.memset" | "memset" => Some(&[0]),
            _ => None,
        }
    }

    /// C# `FlowSuccessors` (FrameVariableRecovery.RegionWebs.cs:1242)：块的语句后继；
    /// 跳转表目标不在语句里，按机器层登记的表算（注册表缺席时退回语句后继）。
    /// `jump_tables` 为 None 时与 C# `SemanticReachability.StatementSuccessors` 同式。
    /// NOTE(port): C# 这里走 `JumpTableSwitchProvider.TableOf` 只取 `Cases`（不并
    /// 稀疏表的 `Default`，与 `SemanticJumpTables::registered` 不同），照原式以证据
    /// 地址查表、身份键冲突时退回语句后继；`branch_address` 相等近似 C# 引用相等。
    pub(crate) fn flow_successors(
        block: &khymics_core::ir::SemanticBlock,
        jump_tables: Option<
            &khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry,
        >,
    ) -> Vec<i32> {
        if let Some(registry) = jump_tables
            && let Some(last) = block.statements.last()
            && matches!(last.kind, SemanticStatementKind::IndirectBranch { .. })
        {
            let mut found: Option<u64> = None;
            let mut targets: Vec<i32> = Vec::new();
            let mut ambiguous = false;
            for item in last.evidence.items() {
                let Some(address) = item.address_start else {
                    continue;
                };
                let Some(table) = registry.try_get(address) else {
                    continue;
                };
                if found.is_some_and(|known| known != table.branch_address) {
                    ambiguous = true;
                    break;
                }
                found = Some(table.branch_address);
                targets = table.cases.iter().map(|(_, target)| target.0).collect();
            }
            if !ambiguous && found.is_some() {
                return targets;
            }
        }
        super::semantic_reachability::SemanticReachability::statement_successors(block)
    }

    /// C# `HasUnresolvedIndirectBranch` (RegionWebs.cs:1237)：有间接跳转、机器层又没读出它的表。
    pub(crate) fn has_unresolved_indirect_branch(
        method: &SemanticMethod,
        jump_tables: Option<
            &khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry,
        >,
    ) -> bool {
        method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .any(|statement| {
                matches!(statement.kind, SemanticStatementKind::IndirectBranch { .. })
                    && (jump_tables.is_none()
                        || jump_tables.is_some_and(|registry| {
                            super::semantic_jump_tables::SemanticJumpTables::registered(
                                statement, registry,
                            )
                            .is_none()
                        }))
            })
    }

    /// C# `IsZeroPlaceholder` (FrameVariableRecovery.cs:5035)：常量 0 / null / 0f。
    pub(crate) fn is_zero_placeholder(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, khymics_core::ir::ConstValue::Null | khymics_core::ir::ConstValue::I64(0) | khymics_core::ir::ConstValue::U64(0) | khymics_core::ir::ConstValue::I32(0) | khymics_core::ir::ConstValue::U32(0) | khymics_core::ir::ConstValue::I16(0) | khymics_core::ir::ConstValue::U16(0) | khymics_core::ir::ConstValue::I8(0) | khymics_core::ir::ConstValue::U8(0) | khymics_core::ir::ConstValue::F32(0.0) | khymics_core::ir::ConstValue::F64(0.0)))
    }

    /// C# `TryFrameSlotType` (FrameVariableRecovery.cs:4955)：帧槽类型；无法定型时为 None。
    pub(crate) fn try_frame_slot_type(ty: &TypeConstraint) -> Option<TypeKey> {
        if let Some(key) = Self::try_float_primitive(ty) {
            return Some(key);
        }
        if let Some(key) = Self::try_integer_primitive(ty) {
            return Some(key);
        }
        let stored = Self::stored_frame_value_type(ty)?;
        if Self::is_primitive(&stored) {
            return None;
        }
        Some(stored)
    }

    pub(crate) fn try_float_primitive(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::Float { width: 32, .. } => {
                Some(TypeKey::new("mscorlib.dll", "System", "Single"))
            }
            TypeConstraint::Float { width: 64, .. } => {
                Some(TypeKey::new("mscorlib.dll", "System", "Double"))
            }
            TypeConstraint::ManagedValue { ty: named, .. }
                if matches!(named.name.as_ref(), "Single" | "Double")
                    && matches!(named.namespace.as_ref(), "System" | "") =>
            {
                Some(named.clone())
            }
            _ => None,
        }
    }

    pub(crate) fn try_integer_primitive(ty: &TypeConstraint) -> Option<TypeKey> {
        let TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } = ty
        else {
            return None;
        };
        // 符号未知不认（见 C# 注释 :4990）。
        if *signedness == Signedness::Unknown || *width <= 0 {
            return None;
        }
        let name = match (*width, *signedness, *is_character) {
            (1, _, _) => "Boolean",
            (8, Signedness::Signed, _) => "SByte",
            (8, _, _) => "Byte",
            (16, _, true) => "Char",
            (16, Signedness::Signed, _) => "Int16",
            (16, _, _) => "UInt16",
            (32, Signedness::Unsigned, _) => "UInt32",
            (32, _, _) => "Int32",
            (64, Signedness::Unsigned, _) => "UInt64",
            (64, _, _) => "Int64",
            _ => return None,
        };
        Some(TypeKey::new("mscorlib.dll", "System", name))
    }

    /// C# `StoredFrameValueType` (FrameVariableRecovery.cs:5061)。
    pub(crate) fn stored_frame_value_type(ty: &TypeConstraint) -> Option<TypeKey> {
        Self::value_type_key_of(ty).or_else(|| {
            if let TypeConstraint::ManagedReference { ty: Some(key), .. } = ty
                && !key.name.is_empty()
                && !Self::is_type_parameter_key(key)
                && !Self::is_void_key(key)
            {
                Some(key.clone())
            } else {
                None
            }
        })
    }

    /// C# `ValueTypeKeyOf` (FrameVariableRecovery.cs:4742)。
    pub(crate) fn value_type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        if let TypeConstraint::ManagedValue { ty: key, .. } = ty
            && !key.name.is_empty()
            && !Self::is_void_key(key)
        {
            Some(key.clone())
        } else {
            None
        }
    }

    pub(crate) fn is_void_key(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System" && key.name.as_ref() == "Void"
    }

    /// C# `IsTypeParameter` (FrameVariableRecovery.cs:3835)。
    pub(crate) fn is_type_parameter_key(key: &TypeKey) -> bool {
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && (matches!(
                key.name.as_ref(),
                "T" | "TResult" | "TKey" | "TValue" | "TSource" | "TElement" | "TStateMachine"
            ) || key.name.starts_with('!')
                || (key.name.len() <= 2 && key.name.starts_with('T')))
    }

    /// C# `IsPrimitive` (FrameVariableRecovery.cs:5089) + `Primitives` 表 (:5071)。
    pub(crate) fn is_primitive(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System"
            && !key.is_constructed()
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "Byte"
                    | "SByte"
                    | "Char"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "IntPtr"
                    | "UIntPtr"
                    | "Single"
                    | "Double"
            )
    }

    pub(crate) fn primitive_size(key: &TypeKey) -> i32 {
        match key.name.as_ref() {
            "Boolean" | "Byte" | "SByte" => 1,
            "Char" | "Int16" | "UInt16" => 2,
            "Int32" | "UInt32" | "Single" => 4,
            _ => 8,
        }
    }

    /// C# `PrimitiveConstraint` (FrameVariableRecovery.cs:5094)。
    pub(crate) fn primitive_constraint(key: &TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
        let integer =
            |width: i32, signedness: Signedness, is_character: bool| TypeConstraint::Integer {
                width,
                signedness,
                evidence: evidence.clone(),
                is_character,
                is_zero_literal: false,
            };
        match key.name.as_ref() {
            "Boolean" => integer(1, Signedness::Unsigned, false),
            "Byte" => integer(8, Signedness::Unsigned, false),
            "SByte" => integer(8, Signedness::Signed, false),
            "Char" => integer(16, Signedness::Unsigned, true),
            "Int16" => integer(16, Signedness::Signed, false),
            "UInt16" => integer(16, Signedness::Unsigned, false),
            "Int32" | "IntPtr" => integer(32, Signedness::Signed, false),
            "UInt32" | "UIntPtr" => integer(32, Signedness::Unsigned, false),
            "Int64" => integer(64, Signedness::Signed, false),
            "UInt64" => integer(64, Signedness::Unsigned, false),
            "Single" => TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            "Double" => TypeConstraint::Float {
                width: 64,
                evidence: evidence.clone(),
            },
            _ => TypeConstraint::unknown(evidence.clone()),
        }
    }

    /// C# `Rewriter.StoredIntoScalar` (FrameVariableRecovery.cs:9106)：
    /// 写进标量槽的值按槽类型落（常量位模式转浮点、窄写截断）。
    pub(crate) fn stored_into_scalar(
        slot_local_ty: &TypeConstraint,
        value: &SemanticExpression,
        width: i32,
    ) -> SemanticExpression {
        let target = slot_local_ty.clone();
        if let SemanticExpressionKind::Constant { value: raw, .. } = &value.kind
            && !matches!(
                raw,
                khymics_core::ir::ConstValue::F32(_) | khymics_core::ir::ConstValue::F64(_)
            )
            && let Some(bits) = SemanticConstants::try_int64(value)
        {
            return match &target {
                TypeConstraint::Float { width: 32, .. } if width == 4 => {
                    SemanticExpression::constant(
                        khymics_core::ir::ConstValue::F32(f32::from_bits(bits as i32 as u32)),
                        target.clone(),
                        value.evidence.clone(),
                    )
                }
                TypeConstraint::Float { width: 64, .. } if width == 8 => {
                    SemanticExpression::constant(
                        khymics_core::ir::ConstValue::F64(f64::from_bits(bits as u64)),
                        target.clone(),
                        value.evidence.clone(),
                    )
                }
                TypeConstraint::Integer {
                    width: bits_wide, ..
                } if *bits_wide <= width * 8 => {
                    let mut converted = value.clone();
                    converted.ty = target.clone();
                    converted
                }
                _ => value.clone(),
            };
        }
        if width == 4
            && matches!(&target, TypeConstraint::Float { width: 32, .. })
            && (matches!(&value.ty, TypeConstraint::Float { width, .. } if *width > 32)
                || matches!(value.ty, TypeConstraint::ManagedValue { .. }))
        {
            return SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("load.compound_part"),
                    arguments: Arc::from(vec![
                        value.clone(),
                        SemanticExpression::constant(
                            khymics_core::ir::ConstValue::I64(0),
                            TypeConstraint::Integer {
                                width: 32,
                                signedness: Signedness::Signed,
                                evidence: value.evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            },
                            value.evidence.clone(),
                        ),
                    ]),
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
                target,
                value.evidence.clone(),
            );
        }
        if matches!(width, 1 | 2 | 4)
            && let TypeConstraint::Integer {
                width: target_bits, ..
            } = &target
            && *target_bits <= width * 8
            && !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && let TypeConstraint::Integer {
                width: source_bits, ..
            } = &value.ty
            && *source_bits > width * 8
        {
            return SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: Arc::new(value.clone()),
                },
                target,
                value.evidence.clone(),
            );
        }
        value.clone()
    }

    /// C# `SameType` (FrameVariableRecovery.cs:4406)。
    pub(crate) fn same_type(left: &TypeKey, right: &TypeKey) -> bool {
        let normalized_left =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(left.clone());
        let normalized_right =
            super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(right.clone());
        TypeKey::same_definition(&normalized_left, &normalized_right)
            && (normalized_left.generic_arguments.is_empty()
                || normalized_right.generic_arguments.is_empty()
                || (normalized_left.generic_arguments.len()
                    == normalized_right.generic_arguments.len()
                    && normalized_left
                        .generic_arguments
                        .iter()
                        .zip(normalized_right.generic_arguments.iter())
                        .all(|(first, second)| Self::same_argument(first, second))))
    }

    /// C# `SameArgument` (FrameVariableRecovery.cs:4422)。
    pub(crate) fn same_argument(left: &TypeKey, right: &TypeKey) -> bool {
        Self::same_type(left, right)
            || super::shared_generic_placeholders::same_kept_argument(left, right)
            || super::shared_generic_placeholders::same_kept_argument(right, left)
    }

    /// C# `IsFieldAt` (FrameVariableRecovery.cs:4376)。
    pub(crate) fn is_field_at(
        outer: &Candidate,
        inner: &Candidate,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        let relative = inner.start - outer.start;
        if let Some(field) = lookup.find_instance_field(&outer.ty, relative, None) {
            if let TypeConstraint::ManagedValue { ty: field_type, .. } = &field.ty {
                return Self::same_type(field_type, &inner.ty);
            }
            return match &field.ty {
                TypeConstraint::ManagedReference { .. } => {
                    lookup.is_value_type(&inner.ty, None) == Some(false)
                        && !Self::is_primitive(&inner.ty)
                }
                TypeConstraint::Integer { width: bits, .. } => {
                    Self::is_primitive(&inner.ty)
                        && !Self::is_float_type(&inner.ty)
                        && inner.size == (*bits / 8).max(1) as i64
                }
                _ => Self::try_float_primitive(&field.ty)
                    .is_some_and(|float_field| Self::same_type(&float_field, &inner.ty)),
            };
        }
        lookup
            .find_enclosing_value_field(&outer.ty, relative, None)
            .is_some()
    }

    pub(crate) fn is_float_type(key: &TypeKey) -> bool {
        key.namespace.as_ref() == "System" && matches!(key.name.as_ref(), "Single" | "Double")
    }

    /// C# `FieldWidth` (FrameVariableRecovery.cs:4019)。
    pub(crate) fn field_width(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup) -> i64 {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => lookup
                .unboxed_instance_size(key, None)
                .filter(|size| *size > 0)
                .map_or(0, |size| size as i64),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::Integer { width, .. } => (width / 8) as i64,
            TypeConstraint::Float { width, .. } => (width / 8) as i64,
            _ => 0,
        }
    }

    /// C# `SameFieldType` (FrameVariableRecovery.cs:3977)。
    pub(crate) fn same_field_type(left: &TypeConstraint, right: &TypeConstraint) -> bool {
        match (left, right) {
            (
                TypeConstraint::ManagedValue { ty: l, .. },
                TypeConstraint::ManagedValue { ty: r, .. },
            ) => Self::same_type(l, r),
            (
                TypeConstraint::ManagedReference { ty: Some(l), .. },
                TypeConstraint::ManagedReference { ty: Some(r), .. },
            ) => Self::same_type(l, r),
            (TypeConstraint::Float { width: l, .. }, TypeConstraint::Float { width: r, .. }) => {
                l == r
            }
            (
                TypeConstraint::Integer {
                    width: l,
                    signedness: ls,
                    ..
                },
                TypeConstraint::Integer {
                    width: r,
                    signedness: rs,
                    ..
                },
            ) => l == r && ls == rs,
            (TypeConstraint::NativePointer { .. }, TypeConstraint::NativePointer { .. }) => true,
            _ => false,
        }
    }

    /// C# `IsLayoutPrefix` (FrameVariableRecovery.cs:3993)：从偏移 0 起逐字段比名+类型。
    pub(crate) fn is_layout_prefix(
        narrow: &Candidate,
        wide: &Candidate,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        let mut at: i64 = 0;
        while at < narrow.size {
            let (Some(inner), Some(outer)) = (
                lookup.find_instance_field(&narrow.ty, at, None),
                lookup.find_instance_field(&wide.ty, at, None),
            ) else {
                return false;
            };
            if inner.key.name != outer.key.name || !Self::same_field_type(&inner.ty, &outer.ty) {
                return false;
            }
            let width = Self::field_width(&inner.ty, lookup);
            if width <= 0 || at + width > narrow.size {
                return false;
            }
            at += width;
        }
        at == narrow.size
    }

    /// C# `IsSharedForm` (FrameVariableRecovery.cs:3631) / `Concretizes` (:3642) /
    /// `IsObjectKey` (:4368)。
    pub(crate) fn is_object_key(key: &TypeKey) -> bool {
        (key.namespace.is_empty() || key.namespace.as_ref() == "System")
            && matches!(
                key.name.as_ref(),
                "Object"
                    | "SByteEnum"
                    | "Int16Enum"
                    | "Int32Enum"
                    | "Int64Enum"
                    | "ByteEnum"
                    | "UInt16Enum"
                    | "UInt32Enum"
                    | "UInt64Enum"
            )
    }

    pub(crate) fn is_shared_form(key: &TypeKey, lookup: Option<&dyn IInstanceFieldLookup>) -> bool {
        if !key.is_constructed() {
            return Self::is_object_key(key);
        }
        let _ = lookup;
        key.generic_arguments
            .iter()
            .any(|argument| Self::is_object_key(argument))
            || key
                .generic_arguments
                .iter()
                .any(|argument| Self::is_type_parameter_key(argument))
    }

    pub(crate) fn concretizes(
        concrete: &[TypeKey],
        shared: &[TypeKey],
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        // NOTE(port): C# `Concretizes` 另查每颗实参的共享形占位（`IsSharedForm` +
        // `SharedGenericPlaceholders`）；完整原式在 `RefineSharedArgumentsWithin`
        // 落地时一并补齐，这里按实参逐个 SameArgument 的保守近似，不发明共享占位逻辑。
        let _ = lookup;
        concrete.len() == shared.len()
            && concrete
                .iter()
                .zip(shared.iter())
                .all(|(first, second)| Self::same_argument(first, second))
    }

    /// C# `RefineSharedArgumentsWithin` (FrameVariableRecovery.cs:4331)。
    pub(crate) fn refine_shared_arguments_within(
        group: Vec<Candidate>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Vec<Candidate> {
        let concrete: Vec<Candidate> = group
            .iter()
            .filter(|candidate| {
                candidate.ty.is_constructed() && !Self::is_shared_form(&candidate.ty, lookup)
            })
            .cloned()
            .collect();
        if concrete.is_empty() {
            return group;
        }
        let has_structure_return = concrete
            .iter()
            .any(|candidate| candidate.kind == EvidenceKind::StructureReturn)
            && group.iter().any(|candidate| {
                candidate.kind == EvidenceKind::StructureReturn
                    && Self::is_shared_form(&candidate.ty, lookup)
            });
        if has_structure_return {
            return group;
        }
        group
            .into_iter()
            .map(|candidate| {
                if !Self::is_shared_form(&candidate.ty, lookup) {
                    return candidate;
                }
                let sibling = concrete.iter().find(|other| {
                    TypeKey::same_definition(&other.ty, &candidate.ty)
                        && Self::concretizes(
                            &other.ty.generic_arguments,
                            &candidate.ty.generic_arguments,
                            lookup,
                        )
                });
                match sibling {
                    Some(sibling) => Candidate {
                        ty: sibling.ty.clone(),
                        ..candidate
                    },
                    None => candidate,
                }
            })
            .collect()
    }

    /// C# `RivalsOf` (FrameVariableRecovery.cs:4058)。
    pub(crate) fn rivals_of(
        group: &[Candidate],
        best: &Candidate,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Vec<Candidate> {
        let mut rivals: Vec<Candidate> = group
            .iter()
            .filter(|candidate| !Self::same_type(&candidate.ty, &best.ty))
            .cloned()
            .collect();
        if lookup.is_value_type(&best.ty, None) == Some(true) {
            rivals.retain(|rival| {
                !(rival.size < best.size
                    && !(rival.kind == EvidenceKind::StructureReturn
                        && best.kind == EvidenceKind::StructureReturn)
                    && Self::is_field_at(best, rival, lookup))
            });
            rivals.retain(|rival| {
                !(lookup.is_value_type(&rival.ty, None) == Some(true)
                    && rival.size < best.size
                    && Self::is_layout_prefix(rival, best, lookup))
            });
        }
        rivals
    }

    /// C# `IsReusedReferenceWord` (FrameVariableRecovery.cs:4307)。
    pub(crate) fn is_reused_reference_word(
        strong: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        if strong.len() < 2
            || strong
                .iter()
                .any(|candidate| candidate.size != 8 || Self::is_primitive(&candidate.ty))
        {
            return false;
        }
        let distinct: HashSet<&TypeKey> = strong.iter().map(|candidate| &candidate.ty).collect();
        strong
            .iter()
            .all(|candidate| lookup.is_value_type(&candidate.ty, None) == Some(false))
            && distinct.len() > 1
    }

    /// C# `TryMemcpyOperands` (FrameVariableRecovery.cs:3101) + `IsMemcpyName` (:3143)。
    /// 返回 `(destination, source, size, evidence)`。
    pub(crate) fn try_memcpy_operands(
        statement: &SemanticStatement,
    ) -> Option<(SemanticExpression, SemanticExpression, i64, EvidenceSet)> {
        let call = match &statement.kind {
            SemanticStatementKind::Expression { value }
            | SemanticStatementKind::Assign { value, .. } => {
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &value.kind
                else {
                    return None;
                };
                if !Self::is_memcpy_name(name) {
                    return None;
                }
                (arguments.clone(), value.evidence.clone())
            }
            _ => return None,
        };
        let arguments =
            super::method_info_call_folding::MethodInfoCallFolding::without_compiler_hidden_method_info_list(
                call.0.clone(),
            );
        if arguments.len() < 3 {
            return None;
        }
        let size = SemanticConstants::try_int64(&arguments[2])?;
        if size < 8 {
            return None;
        }
        Some((arguments[0].clone(), arguments[1].clone(), size, call.1))
    }

    pub(crate) fn is_memcpy_name(name: &str) -> bool {
        matches!(
            name,
            "call.unknown"
                | "call.indirect"
                | "call.memcpy"
                | "memcpy"
                | "call.memmove"
                | "memmove"
        )
    }

    /// C# `SubstituteGenericParameter` (FrameVariableRecovery.cs:3670) +
    /// `ConstructedTypeArguments` (:3772) + `IsSharedGenericArguments` (:3799) +
    /// `ManagedTypeOfReceiver` (:3805)。
    pub(crate) fn substitute_generic_parameter(
        ty: &TypeKey,
        call: &SemanticExpressionKind,
    ) -> Option<TypeKey> {
        if !Self::is_type_parameter_key(ty) {
            return Some(ty.clone());
        }
        let SemanticExpressionKind::Call {
            method, receiver, ..
        } = call
        else {
            return None;
        };
        if let Some(method_key) = method
            && method_key.generic_arguments.len() == 1
        {
            return Some(method_key.generic_arguments[0].clone());
        }
        let constructed = Self::constructed_type_arguments(call);
        if constructed.len() == 1 {
            return Some(constructed[0].clone());
        }
        if constructed.len() >= 2 && ty.name.as_ref() == "TValue" {
            return Some(constructed[1].clone());
        }
        if !constructed.is_empty() && ty.name.as_ref() == "TKey" {
            return Some(constructed[0].clone());
        }
        if ty.name.starts_with('!')
            && let Ok(index) = ty.name[1..].parse::<usize>()
            && index < constructed.len()
        {
            return Some(constructed[index].clone());
        }
        let _ = receiver;
        None
    }

    pub(crate) fn constructed_type_arguments(call: &SemanticExpressionKind) -> Vec<TypeKey> {
        let SemanticExpressionKind::Call {
            method, receiver, ..
        } = call
        else {
            return Vec::new();
        };
        let declaring: Vec<TypeKey> = method
            .as_ref()
            .filter(|method_key| method_key.declaring_type.is_constructed())
            .map(|method_key| method_key.declaring_type.generic_arguments.to_vec())
            .unwrap_or_default();
        let receiver_args: Vec<TypeKey> = receiver
            .as_ref()
            .and_then(|recv| Self::managed_type_of_receiver(&recv.ty))
            .filter(|key| key.is_constructed())
            .map(|key| key.generic_arguments.to_vec())
            .unwrap_or_default();
        if !receiver_args.is_empty()
            && (declaring.is_empty()
                || Self::is_shared_generic_arguments(&declaring, &receiver_args))
        {
            return receiver_args;
        }
        if !declaring.is_empty() {
            return declaring;
        }
        method
            .as_ref()
            .map(|method_key| method_key.generic_arguments.to_vec())
            .unwrap_or_default()
    }

    pub(crate) fn is_shared_generic_arguments(declaring: &[TypeKey], receiver: &[TypeKey]) -> bool {
        !declaring.is_empty()
            && (declaring.iter().all(|argument| {
                Self::is_object_key(argument) || Self::is_type_parameter_key(argument)
            }) || (declaring.len() == receiver.len()
                && declaring
                    .iter()
                    .zip(receiver.iter())
                    .all(|(first, second)| {
                        Self::is_object_key(first)
                            || Self::is_type_parameter_key(first)
                            || super::shared_generic_placeholders::same_kept_argument(first, second)
                    })))
    }

    pub(crate) fn managed_type_of_receiver(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// C# `AbandonedSlots` (FrameVariableRecovery.cs:4031)。
    pub(crate) fn abandoned_slots(
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
    ) -> Vec<(i64, Vec<Candidate>)> {
        let mut groups: Vec<(i64, Vec<Candidate>)> = Vec::new();
        for candidate in candidates {
            match groups
                .iter_mut()
                .find(|(start, _)| *start == candidate.start)
            {
                Some((_, group)) => group.push(candidate.clone()),
                None => groups.push((candidate.start, vec![candidate.clone()])),
            }
        }
        let mut abandoned = Vec::new();
        for (start, raw_group) in groups {
            let group = Self::refine_shared_arguments_within(raw_group, Some(lookup));
            let Some(best) = group
                .iter()
                .max_by(|left, right| {
                    left.kind
                        .cmp(&right.kind)
                        .then_with(|| left.size.cmp(&right.size))
                })
                .cloned()
            else {
                continue;
            };
            let rivals = Self::rivals_of(&group, &best, lookup);
            if !rivals
                .iter()
                .any(|rival| rival.kind.rank() >= best.kind.rank())
            {
                continue;
            }
            let strong: Vec<Candidate> = group
                .iter()
                .filter(|candidate| candidate.kind.rank() >= best.kind.rank())
                .cloned()
                .collect();
            if strong
                .iter()
                .all(|candidate| candidate.kind == EvidenceKind::StructureReturn)
                || Self::is_reused_reference_word(&strong, lookup)
            {
                continue;
            }
            abandoned.push((start, strong));
        }
        abandoned
    }

    /// 帧上的写：返回 `(offset, values, on_frame_root)`。C# `TryStoreAccess` (:4492)。
    pub(crate) fn try_store_access_full(
        store: &SemanticStatement,
        resolver: &FrameAddressResolver,
    ) -> Option<(i64, Vec<SemanticExpression>, bool)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 2 {
            return None;
        }
        // 位移为 0 时降层不带偏移实参：末参是常量就是偏移。
        if let Some(displacement) =
            SemanticConstants::try_constant_int64(&arguments[arguments.len() - 1])
        {
            if arguments.len() < 3 {
                return None;
            }
            let basis_arg = &arguments[arguments.len() - 2];
            let basis = resolver.try_offset(basis_arg)?;
            let on_frame_root = resolver.on_frame_root(basis_arg, basis);
            return Some((
                basis + displacement,
                arguments[..arguments.len() - 2].to_vec(),
                on_frame_root,
            ));
        }
        let last = &arguments[arguments.len() - 1];
        let plain_basis = resolver.try_offset(last)?;
        let on_frame_root = resolver.on_frame_root(last, plain_basis);
        Some((
            plain_basis,
            arguments[..arguments.len() - 1].to_vec(),
            on_frame_root,
        ))
    }

    /// C# `TryStoreAccess` 三参重载 (:4429)。
    pub(crate) fn try_store_access(
        store: &SemanticStatement,
        resolver: &FrameAddressResolver,
    ) -> Option<(i64, Vec<SemanticExpression>)> {
        Self::try_store_access_full(store, resolver).map(|(offset, values, _)| (offset, values))
    }

    /// C# `TryLoadAccess` (:4580)。返回 `(offset, width)`。
    pub(crate) fn try_load_access(
        load: &SemanticExpression,
        resolver: &FrameAddressResolver,
    ) -> Option<(i64, i32)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &load.kind
        else {
            return None;
        };
        if arguments.len() > 2 || arguments.is_empty() {
            return None;
        }
        let width = if *access_width > 0 {
            *access_width
        } else if name.as_ref() == "load.compound" {
            16
        } else {
            Self::type_byte_width(&load.ty).max(1)
        };
        let basis = resolver.try_offset(&arguments[0])?;
        let mut displacement: i64 = 0;
        if arguments.len() == 2 {
            displacement = SemanticConstants::try_constant_int64(&arguments[1])?;
        }
        Some((basis + displacement, width))
    }

    /// 一条写落下的字节数。C# `WrittenWidth` (:4712)。
    pub(crate) fn written_width(store: &SemanticStatement, values: &[SemanticExpression]) -> i64 {
        let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &store.kind else {
            return 0;
        };
        if *access_width > 0 {
            *access_width as i64
        } else {
            values.iter().map(|v| Self::stored_width(store, v)).sum()
        }
    }

    /// 一个被存的值占几个字节。C# `StoredWidth` (:4715)。
    pub(crate) fn stored_width(store: &SemanticStatement, value: &SemanticExpression) -> i64 {
        let type_width: i64 = match &value.ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => (*width / 8).max(1) as i64,
            TypeConstraint::Float { width, .. } if *width > 0 => (width / 8) as i64,
            _ => 0,
        };
        let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &store.kind
        else {
            return type_width;
        };
        // 单路存储的 AccessWidth 是 ARM64 指令物理写宽：取指令写宽与值类型宽的较小值。
        if name.as_ref() == "store.unknown" && *access_width > 0 {
            return if type_width > 0 {
                (*access_width as i64).min(type_width)
            } else {
                *access_width as i64
            };
        }
        if type_width > 0 {
            type_width
        } else if name.as_ref() == "store.compound" {
            16
        } else {
            8
        }
    }

    /// C# `IsAbstractValueBase` (:3832)。
    pub(crate) fn is_abstract_value_base(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && matches!(ty.name.as_ref(), "Enum" | "ValueType" | "Object")
    }

    /// C# `CompetitionStrength` (:5027)：重叠竞争用的强度（与 EvidenceKind 同序，但写入/读取同一档）。
    pub(crate) fn competition_strength(kind: EvidenceKind) -> i32 {
        match kind {
            EvidenceKind::StructureReturn | EvidenceKind::ByRefParameter => 5,
            EvidenceKind::ValueThis => 4,
            EvidenceKind::ByValueArgument => 3,
            _ => 2,
        }
    }

    /// C# `Overlaps(Slot, Candidate)` (:4318)。
    pub(crate) fn overlaps_slot_candidate(slot: &Slot, candidate: &Candidate) -> bool {
        slot.start < candidate.start + candidate.size && candidate.start < slot.end()
    }

    /// C# `Overlaps(Candidate, Candidate)` (:4373)。
    pub(crate) fn overlaps_candidate(left: &Candidate, right: &Candidate) -> bool {
        left.start < right.start + right.size && right.start < left.start + left.size
    }

    /// C# `CanYieldToVersioned` (:4326)。
    pub(crate) fn can_yield_to_versioned(
        existing: &Slot,
        versions: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        (existing.is_scalar
            || lookup
                .find_instance_field_by_name(&existing.ty, "value__", None)
                .is_some())
            && versions.iter().any(|version| {
                existing.start >= version.start && existing.end() <= version.start + version.size
            })
    }

    /// C# `CoversLeadingFields` (:3932)。
    pub(crate) fn covers_leading_fields(
        lookup: &dyn IInstanceFieldLookup,
        ty: &TypeKey,
        written: i64,
        size: i64,
    ) -> bool {
        let mut at: i64 = 0;
        while at < written {
            let Some(field) = lookup.find_instance_field(ty, at, Some(ty)) else {
                return false;
            };
            if Self::field_start_of(lookup, ty, &field.key.name, size) != at {
                return false;
            }
            let width = Self::field_width(&field.ty, lookup);
            if width <= 0 {
                return false;
            }
            at += width;
        }
        at == written
    }

    /// C# `FieldStartOf` (:3960)。
    pub(crate) fn field_start_of(
        lookup: &dyn IInstanceFieldLookup,
        ty: &TypeKey,
        name: &str,
        size: i64,
    ) -> i64 {
        let mut offset: i64 = 0;
        while offset < size {
            if let Some(binding) = lookup.find_instance_field(ty, offset, Some(ty))
                && binding.key.name.as_ref() == name
            {
                return offset;
            }
            offset += 1;
        }
        -1
    }

    /// C# `AddCandidate` (:3858)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_candidate(
        candidates: &mut Vec<Candidate>,
        offset: i64,
        ty: TypeKey,
        kind: EvidenceKind,
        evidence: &EvidenceSet,
        lookup: &dyn IInstanceFieldLookup,
        written_bytes: Option<i64>,
        defines: bool,
        pointer: bool,
    ) {
        // System.Object 不当槽类型（值类型方法的 this 是装箱形状的假对象；未定型的引用不带信息），
        // 但签名说是 out object / ref object 时，那一格就是一枚 object 引用；共享泛型体里 out TValue：那一格就是一枚指针。
        let shared_parameter =
            kind == EvidenceKind::ByRefParameter && Self::is_type_parameter_key(&ty);
        if ty.name.is_empty()
            || (Self::is_type_parameter_key(&ty) && !shared_parameter)
            || (Self::is_abstract_value_base(&ty)
                && !(kind == EvidenceKind::ByRefParameter
                    && ty.namespace.as_ref() == "System"
                    && ty.name.as_ref() == "Object"))
        {
            return;
        }
        let ty = super::printed_generic_type_keys::PrintedGenericTypeKeys::normalize(ty);
        // 基元按宽度；引用类型或值类型方法的 this 指针按指针宽；结构体按 metadata 体积；判不出来不猜。
        let size: Option<i64> = if shared_parameter || pointer {
            Some(8)
        } else if Self::is_primitive(&ty) {
            Some(Self::primitive_size(&ty) as i64)
        } else {
            match lookup.is_value_type(&ty, None) {
                Some(false) => Some(8),
                Some(true) => lookup
                    .unboxed_instance_size(&ty, None)
                    .map(|size| size as i64),
                None => None,
            }
        };
        let Some(size) = size.filter(|size| *size > 0) else {
            return;
        };
        // 寄存器写的宽度小于 metadata 体积：这次访存不是整颗值。
        if !pointer
            && let Some(written) = written_bytes
            && matches!(kind, EvidenceKind::TypedStore | EvidenceKind::TypedLoad)
            && lookup.is_value_type(&ty, None) == Some(true)
            && written < size
            && !Self::covers_leading_fields(lookup, &ty, written, size)
        {
            return;
        }
        candidates.push(Candidate {
            start: offset,
            ty,
            size,
            kind,
            evidence: evidence.clone(),
            defines,
            pointer,
        });
    }

    /// C# `BuildSlots` (:4078)。
    pub(crate) fn build_slots(
        candidates: &[Candidate],
        lookup: &dyn IInstanceFieldLookup,
        method: &SemanticMethod,
    ) -> Vec<Slot> {
        let mut chosen: Vec<Candidate> = Vec::new();
        let mut versioned_groups: Vec<Vec<Candidate>> = Vec::new();
        let mut reference_reuse_groups: Vec<Vec<Candidate>> = Vec::new();
        let mut starts: Vec<i64> = candidates.iter().map(|candidate| candidate.start).collect();
        starts.sort_unstable();
        starts.dedup();
        for start in &starts {
            let raw_group: Vec<Candidate> = candidates
                .iter()
                .filter(|candidate| candidate.start == *start)
                .cloned()
                .collect();
            let mut group = Self::refine_shared_arguments_within(raw_group, Some(lookup));
            let mut best = group
                .iter()
                .max_by(|left, right| {
                    left.kind
                        .cmp(&right.kind)
                        .then_with(|| left.size.cmp(&right.size))
                })
                .cloned()
                .unwrap();
            // 结构体在栈上逐字段拼好再整颗读走：开头那次写只是它的首字段，整颗的读才说明这一段是什么。
            let whole_read = group
                .iter()
                .filter(|candidate| {
                    candidate.kind == EvidenceKind::TypedLoad
                        && candidate.size > best.size
                        && !Self::is_primitive(&candidate.ty)
                        && lookup.is_value_type(&candidate.ty, None) == Some(true)
                        && Self::is_field_at(candidate, &best, lookup)
                })
                .max_by_key(|candidate| candidate.size)
                .cloned();
            if let Some(whole_read) = whole_read {
                // 同起点上比它窄、又正好是它字段的那些也就不是对手了。
                group.retain(|candidate| {
                    Self::same_type(&candidate.ty, &whole_read.ty)
                        || candidate.size >= whole_read.size
                        || !Self::is_field_at(&whole_read, candidate, lookup)
                });
                best = whole_read;
            }
            // rivals 按 group 下标记（C# 的 HashSet<Candidate> 按值等价；Candidate 无 PartialEq，索引等价）。
            let mut rivals: Vec<usize> = group
                .iter()
                .enumerate()
                .filter(|(_, candidate)| !Self::same_type(&candidate.ty, &best.ty))
                .map(|(position, _)| position)
                .collect();
            // 同一起点上"整颗值类型"与"落在它区间里的标量"不是竞争关系：那些标量就是它的 lane。
            if lookup.is_value_type(&best.ty, None) == Some(true) {
                rivals.retain(|position| {
                    let rival = &group[*position];
                    !(rival.size < best.size
                        && !(rival.kind == EvidenceKind::StructureReturn
                            && best.kind == EvidenceKind::StructureReturn)
                        && Self::is_field_at(&best, rival, lookup))
                });
            }
            // 窄值类型是宽值类型的"前缀视图"时也不是竞争。
            if lookup.is_value_type(&best.ty, None) == Some(true) {
                rivals.retain(|position| {
                    let rival = &group[*position];
                    !(lookup.is_value_type(&rival.ty, None) == Some(true)
                        && rival.size < best.size
                        && Self::is_layout_prefix(rival, &best, lookup)
                        && !(rival.defines && best.defines))
                });
            }
            fn redefines(
                rival: &Candidate,
                best: &Candidate,
                lookup: &dyn IInstanceFieldLookup,
            ) -> bool {
                rival.defines
                    && !FrameVariableRecovery::is_field_at(rival, best, lookup)
                    && !FrameVariableRecovery::is_layout_prefix(best, rival, lookup)
            }
            if rivals.iter().any(|position| {
                let rival = &group[*position];
                rival.kind.rank() >= best.kind.rank() || redefines(rival, &best, lookup)
            }) {
                let strong: Vec<Candidate> = group
                    .iter()
                    .enumerate()
                    .filter(|(position, candidate)| {
                        candidate.kind.rank() >= best.kind.rank()
                            || (rivals.contains(position) && redefines(candidate, &best, lookup))
                    })
                    .map(|(_, candidate)| candidate.clone())
                    .collect();
                if strong.iter().all(|candidate| {
                    candidate.kind == EvidenceKind::StructureReturn || candidate.defines
                }) {
                    versioned_groups.push(strong);
                } else if Self::is_reused_reference_word(&strong, lookup) {
                    // 同一个 8 字节字先后溅过不同的托管引用。每种类型一颗局部，按写入切换。
                    reference_reuse_groups.push(strong);
                }
                continue;
            }
            chosen.push(best);
        }

        // 重叠：里面那颗是外面那颗的字段就并进外层；否则留强的那个。
        chosen.sort_by(|left, right| {
            left.start
                .cmp(&right.start)
                .then_with(|| right.size.cmp(&left.size))
        });
        let mut slot_candidates: Vec<Candidate> = Vec::new();
        for candidate in chosen {
            let outer_index = slot_candidates
                .iter()
                .position(|existing| Self::overlaps_candidate(existing, &candidate));
            let Some(outer_index) = outer_index else {
                slot_candidates.push(candidate);
                continue;
            };
            let outer = slot_candidates[outer_index].clone();
            if candidate.start >= outer.start
                && candidate.start + candidate.size <= outer.start + outer.size
                && Self::is_field_at(&outer, &candidate, lookup)
            {
                continue;
            }
            // 只有调用侧给的类型证据（sret / byref / 值类型 this / 按值实参）才算更强。
            if Self::competition_strength(candidate.kind) > Self::competition_strength(outer.kind) {
                slot_candidates.remove(outer_index);
                slot_candidates.push(candidate);
            }
        }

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
        let mut result: Vec<Slot> = Vec::new();
        slot_candidates.sort_by_key(|candidate| candidate.start);
        for candidate in &slot_candidates {
            // 基元与引用类型（含值类型方法的 this 指针）的槽都是"一格就是整个值"：整宽读写直接成局部；结构体槽按字段解。
            let primitive = !candidate.pointer && Self::is_primitive(&candidate.ty);
            let reference = candidate.pointer
                || (!primitive && lookup.is_value_type(&candidate.ty, None) == Some(false));
            let ty = if primitive {
                Self::primitive_constraint(&candidate.ty, &candidate.evidence)
            } else if reference {
                TypeConstraint::ManagedReference {
                    ty: Some(candidate.ty.clone()),
                    evidence: candidate.evidence.clone(),
                }
            } else {
                TypeConstraint::ManagedValue {
                    ty: candidate.ty.clone(),
                    evidence: candidate.evidence.clone(),
                }
            };
            let local = SemanticExpression::local(
                next_id,
                None,
                ty,
                Self::frame_evidence(&candidate.evidence),
            );
            next_id += 1;
            result.push(Slot::new(
                candidate.start,
                candidate.size,
                candidate.ty.clone(),
                local,
                primitive || reference,
            ));
        }

        // 复用的 sret 缓冲：每种返回类型一颗值类型局部。与某个定型的槽重叠时说不清谁是谁，整组放弃。
        for group in &versioned_groups {
            let mut versions: Vec<Candidate> = Vec::new();
            for candidate in group {
                if !versions
                    .iter()
                    .any(|existing| Self::same_type(&existing.ty, &candidate.ty))
                {
                    versions.push(candidate.clone());
                }
            }
            if versions.iter().any(|version| {
                Self::is_primitive(&version.ty)
                    || lookup.is_value_type(&version.ty, None) != Some(true)
            }) {
                continue;
            }
            // 版本化 sret 里的 float/double 车道是字段，不是另一颗独立槽。
            let overlapping: Vec<usize> = result
                .iter()
                .enumerate()
                .filter(|(_, existing)| {
                    !existing.versioned
                        && versions
                            .iter()
                            .any(|version| Self::overlaps_slot_candidate(existing, version))
                })
                .map(|(position, _)| position)
                .collect();
            if overlapping.iter().any(|position| {
                !Self::can_yield_to_versioned(&result[*position], &versions, lookup)
            }) {
                continue;
            }
            for position in overlapping.iter().rev() {
                result.remove(*position);
            }
            for version in &versions {
                let local = SemanticExpression::local(
                    next_id,
                    None,
                    TypeConstraint::ManagedValue {
                        ty: version.ty.clone(),
                        evidence: version.evidence.clone(),
                    },
                    Self::frame_evidence(&version.evidence),
                );
                next_id += 1;
                result.push(Slot::versioned(
                    version.start,
                    version.size,
                    version.ty.clone(),
                    local,
                    false,
                ));
            }
        }

        for group in &reference_reuse_groups {
            let mut versions: Vec<Candidate> = Vec::new();
            for candidate in group {
                if !versions
                    .iter()
                    .any(|existing| Self::same_type(&existing.ty, &candidate.ty))
                {
                    versions.push(candidate.clone());
                }
            }
            if result.iter().any(|existing| {
                versions
                    .iter()
                    .any(|version| Self::overlaps_slot_candidate(existing, version))
            }) {
                continue;
            }
            for version in &versions {
                let local = SemanticExpression::local(
                    next_id,
                    None,
                    TypeConstraint::ManagedReference {
                        ty: Some(version.ty.clone()),
                        evidence: version.evidence.clone(),
                    },
                    Self::frame_evidence(&version.evidence),
                );
                next_id += 1;
                result.push(Slot::versioned(
                    version.start,
                    version.size,
                    version.ty.clone(),
                    local,
                    true,
                ));
            }
        }

        result
    }

    /// C# `CollectPassedByValue` (:1265)：大于 16 字节的聚合按值传时在帧上那份副本定型。
    pub(crate) fn collect_passed_by_value(
        arguments: &[SemanticExpression],
        parameter_types: &[TypeConstraint],
        evidence: &EvidenceSet,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        candidates: &mut Vec<Candidate>,
    ) {
        let count = arguments.len().min(parameter_types.len());
        for index in 0..count {
            let TypeConstraint::ManagedValue { ty: value_type, .. } = &parameter_types[index]
            else {
                continue;
            };
            if Self::is_primitive(value_type)
                || Self::is_type_parameter_key(value_type)
                || lookup.is_value_type(value_type, None) != Some(true)
            {
                continue;
            }
            let Some(size) = lookup.unboxed_instance_size(value_type, None) else {
                continue;
            };
            if size <= 16 || size > 4096 {
                continue;
            }
            let Some(argument_offset) = resolver.try_offset(&arguments[index]) else {
                continue;
            };
            Self::add_candidate(
                candidates,
                argument_offset,
                value_type.clone(),
                EvidenceKind::ByValueArgument,
                evidence,
                lookup,
                None,
                false,
                false,
            );
        }
    }

    /// C# `NarrowSingleUseCompoundFrameLoads` (:130)。
    pub(crate) fn narrow_single_use_compound_frame_loads(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
    ) -> Option<(SemanticMethod, i32)> {
        let mut assign_counts: HashMap<i32, i32> = HashMap::new();
        let mut read_counts: HashMap<i32, i32> = HashMap::new();
        let mut compound_loads: HashSet<i32> = HashSet::new();
        let mut narrow_targets: HashMap<i32, (TypeConstraint, i32)> = HashMap::new();

        fn scan_reads(
            expression: &SemanticExpression,
            read_counts: &mut HashMap<i32, i32>,
            narrow_targets: &mut HashMap<i32, (TypeConstraint, i32)>,
        ) {
            for node in SemanticExpressionWalk::all(Some(&Arc::new(expression.clone()))) {
                match &node.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        *read_counts.entry(*id).or_default() += 1;
                    }
                    SemanticExpressionKind::Unary {
                        operator, operand, ..
                    } if matches!(operator.as_ref(), "cast" | "truncate")
                        && matches!(&operand.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        let width = match &node.ty {
                            TypeConstraint::Integer { width: 1 | 8, .. } => 1,
                            TypeConstraint::Integer { width: 16, .. } => 2,
                            TypeConstraint::Integer { width: 32, .. } => 4,
                            TypeConstraint::Integer { width: 64, .. } => 8,
                            TypeConstraint::Float { width: 32, .. } => 4,
                            TypeConstraint::Float { width: 64, .. } => 8,
                            _ => 0,
                        };
                        if width > 0
                            && let SemanticExpressionKind::Local { id, .. } = &operand.kind
                        {
                            narrow_targets.insert(*id, (node.ty.clone(), width));
                        }
                    }
                    _ => {}
                }
            }
        }

        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    *assign_counts.entry(*id).or_default() += 1;
                    if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "load.compound" && (arguments.len() == 1 || arguments.len() == 2))
                        && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                            &value.kind
                        && resolver.try_offset(&arguments[0]).is_some()
                        && (arguments.len() == 1
                            || SemanticConstants::try_int64(&arguments[1]).is_some())
                    {
                        compound_loads.insert(*id);
                    }
                    scan_reads(value, &mut read_counts, &mut narrow_targets);
                } else {
                    for root in SemanticExpressionWalk::roots(statement) {
                        scan_reads(&root, &mut read_counts, &mut narrow_targets);
                    }
                }
            }
        }

        let mut eligible: HashMap<i32, (TypeConstraint, i32)> = HashMap::new();
        for id in &compound_loads {
            if assign_counts.get(id).copied().unwrap_or(0) == 1
                && read_counts.get(id).copied().unwrap_or(0) == 1
                && let Some(target) = narrow_targets.get(id)
            {
                eligible.insert(*id, target.clone());
            }
        }
        if eligible.is_empty() {
            return None;
        }

        let mut count: i32 = 0;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            for i in 0..statements.len() {
                let narrowed = match &statements[i].kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if eligible.contains_key(id))
                            && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound") =>
                    {
                        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                            unreachable!()
                        };
                        let (narrow_type, width) = eligible[id].clone();
                        let mut new_target = (**target).clone();
                        new_target.ty = narrow_type.clone();
                        let mut new_value = (**value).clone();
                        new_value.ty = narrow_type;
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, access_width, ..
                        } = &mut new_value.kind
                        {
                            *name = Arc::from("load.unknown");
                            *access_width = width;
                        }
                        count += 1;
                        changed = true;
                        Some(SemanticStatement::new(
                            SemanticStatementKind::Assign {
                                target: Arc::new(new_target),
                                value: Arc::new(new_value),
                            },
                            statements[i].evidence.clone(),
                        ))
                    }
                    _ => None,
                };
                if let Some(narrowed) = narrowed {
                    statements[i] = narrowed;
                    continue;
                }
                let mapped = khymics_core::ir::SemanticExpressionMap::map_statement(
                    &statements[i],
                    &|expression| {
                        if let SemanticExpressionKind::Unary {
                            operator, operand, ..
                        } = &expression.kind
                            && matches!(operator.as_ref(), "cast" | "truncate")
                            && let SemanticExpressionKind::Local { id, .. } = &operand.kind
                            && let Some((info_type, _)) = eligible.get(id)
                            && khymics_core::ir::TypeConstraintShape::same(
                                Some(&expression.ty),
                                Some(info_type),
                            )
                        {
                            let mut lowered = (**operand).clone();
                            lowered.ty = info_type.clone();
                            return Arc::new(lowered);
                        }
                        expression
                    },
                );
                if !mapped.ptr_eq(&statements[i]) {
                    statements[i] = mapped;
                    changed = true;
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if count == 0 {
            None
        } else {
            Some((
                SemanticReachability::keep_reachable(method, &rewritten),
                count,
            ))
        }
    }

    /// C# `RemoveStackProtector(SemanticMethod)` (:119)。
    pub fn remove_stack_protector(method: SemanticMethod) -> SemanticMethod {
        let resolver = FrameAddressResolver::new(&method);
        Self::remove_stack_protector_resolver(method, &resolver).0
    }

    /// C# `RemoveStackProtector(SemanticMethod, FrameAddressResolver, out int)` (:1306)：
    /// 拆掉 clang 的栈保护（canary 存帧、返回前比对、失败边直走通过边）。
    /// 返回 `(method, folded)`。
    pub(crate) fn remove_stack_protector_resolver(
        method: SemanticMethod,
        resolver: &FrameAddressResolver,
    ) -> (SemanticMethod, i32) {
        let mut folded: i32 = 0;
        let mut definitions: HashMap<i32, SemanticExpression> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                definitions.insert(*id, (**value).clone());
            }
        }
        fn traced(
            expression: &SemanticExpression,
            definitions: &HashMap<i32, SemanticExpression>,
        ) -> SemanticExpression {
            let mut current = expression.clone();
            for _depth in 0..4 {
                if let SemanticExpressionKind::Local { id, .. } = &current.kind
                    && let Some(definition) = definitions.get(id)
                {
                    current = definition.clone();
                    continue;
                }
                break;
            }
            current
        }

        // TLS 基址自己也可能溅到帧上：这一格只存过 TLS 基址时，读回的就是它。
        let mut tls_slots: HashSet<i64> = HashSet::new();
        let mut other_slots: HashSet<i64> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind else {
                continue;
            };
            let Some((stored, values, _)) =
                FrameVariableRecovery::try_store_access_full(statement, resolver)
            else {
                continue;
            };
            if values.is_empty() {
                continue;
            }
            // 成对写逐格算位置：TLS 基址常是和别的值一起溅出去的。
            let lane = if *access_width > 0 {
                (*access_width / values.len() as i32) as i64
            } else {
                8
            };
            for (index, value) in values.iter().enumerate() {
                let cell = stored + index as i64 * lane;
                if matches!(&traced(value, &definitions).kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.mrs")
                {
                    tls_slots.insert(cell);
                } else {
                    other_slots.insert(cell);
                }
            }
        }
        for slot in &other_slots {
            tls_slots.remove(slot);
        }

        fn is_guard_word(
            expression: &SemanticExpression,
            definitions: &HashMap<i32, SemanticExpression>,
            resolver: &FrameAddressResolver,
            tls_slots: &HashSet<i64>,
        ) -> bool {
            let traced_load = traced(expression, definitions);
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &traced_load.kind
            else {
                return false;
            };
            if name.as_ref() != "load.unknown" || arguments.len() != 2 {
                return false;
            }
            let basis = traced(&arguments[0], definitions);
            if matches!(&basis.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "arm64.mrs")
            {
                return true;
            }
            matches!(&basis.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
                && FrameVariableRecovery::try_load_access(&basis, resolver)
                    .is_some_and(|(slot, _)| tls_slots.contains(&slot))
        }
        fn is_frame_word(
            expression: &SemanticExpression,
            definitions: &HashMap<i32, SemanticExpression>,
            resolver: &FrameAddressResolver,
        ) -> Option<i64> {
            let current = traced(expression, definitions);
            if matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
            {
                FrameVariableRecovery::try_load_access(&current, resolver).map(|(offset, _)| offset)
            } else {
                None
            }
        }

        let blocks_by_id: HashMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        fn calls_stack_check_fail(
            mut block_id: i32,
            blocks_by_id: &HashMap<i32, &SemanticBlock>,
        ) -> bool {
            // 失败边可能先经过一个只含 goto 的空跳板。
            let mut visited: HashSet<i32> = HashSet::new();
            while visited.insert(block_id) {
                let Some(block) = blocks_by_id.get(&block_id) else {
                    return false;
                };
                if block
                    .statements
                    .iter()
                    .flat_map(SemanticExpressionWalk::all_statement)
                    .any(|expression| match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                            name.as_ref().contains("__stack_chk_fail")
                        }
                        SemanticExpressionKind::Call {
                            method,
                            display_name,
                            ..
                        } => {
                            let called = method
                                .as_ref()
                                .map_or(display_name.as_ref(), |key| key.name.as_ref());
                            called.contains("__stack_chk_fail")
                        }
                        _ => false,
                    })
                {
                    return true;
                }
                // φ 拷贝块：几条局部赋值 + goto。
                if !block.statements.is_empty()
                    && let Some(SemanticStatementKind::Branch { target_block }) =
                        block.statements.last().map(|statement| &statement.kind)
                    && block.statements[..block.statements.len() - 1].iter().all(|statement| {
                        matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { .. }))
                    })
                {
                    block_id = *target_block;
                    continue;
                }
                return false;
            }
            false
        }

        let mut canary_slots: HashSet<i64> = HashSet::new();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let Some(last) = block.statements.last() else {
                continue;
            };
            let SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } = &last.kind
            else {
                continue;
            };
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &condition.kind
            else {
                continue;
            };
            if !matches!(operator.as_ref(), "==" | "!=" | "eq" | "ne") {
                continue;
            }
            let equal_means_keep_true = matches!(operator.as_ref(), "==" | "eq");
            let frame_slot = if is_guard_word(left, &definitions, resolver, &tls_slots) {
                is_frame_word(right, &definitions, resolver)
            } else if is_guard_word(right, &definitions, resolver, &tls_slots) {
                is_frame_word(left, &definitions, resolver)
            } else {
                None
            };
            let mut keep_block: Option<i32> = None;
            if let Some(slot_offset) = frame_slot
                && calls_stack_check_fail(
                    if equal_means_keep_true {
                        *false_block
                    } else {
                        *true_block
                    },
                    &blocks_by_id,
                )
            {
                canary_slots.insert(slot_offset);
                keep_block = Some(if equal_means_keep_true {
                    *true_block
                } else {
                    *false_block
                });
            } else if is_guard_word(left, &definitions, resolver, &tls_slots)
                && is_guard_word(right, &definitions, resolver, &tls_slots)
            {
                // 帧上的 canary 被拷贝传播换成了刚存进去的 TLS 字，比较两边都是 mrs 的加载。
                let fail_on_true = calls_stack_check_fail(*true_block, &blocks_by_id);
                let fail_on_false = calls_stack_check_fail(*false_block, &blocks_by_id);
                if fail_on_true != fail_on_false {
                    keep_block = Some(if fail_on_true {
                        *false_block
                    } else {
                        *true_block
                    });
                }
            }
            if let Some(keep) = keep_block {
                let mut statements: Vec<SemanticStatement> =
                    block.statements[..block.statements.len() - 1].to_vec();
                statements.push(SemanticStatement::new(
                    SemanticStatementKind::Branch { target_block: keep },
                    last.evidence.clone(),
                ));
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
                folded += 1;
            }
        }
        if folded == 0 {
            return (method, 0);
        }

        // 删掉 canary 存帧。
        for block in &method.blocks {
            let source = rewritten
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.clone());
            let kept: Vec<SemanticStatement> = source
                .statements
                .iter()
                .filter(|statement| {
                    if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                        return true;
                    }
                    let Some((offset, values, _)) =
                        FrameVariableRecovery::try_store_access_full(statement, resolver)
                    else {
                        return true;
                    };
                    !(canary_slots.contains(&offset)
                        && values.len() == 1
                        && is_guard_word(&values[0], &definitions, resolver, &tls_slots))
                })
                .cloned()
                .collect();
            if kept.len() != source.statements.len() {
                folded += 1;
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
        (
            SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        )
    }

    /// C# `IsFloatPrimitive` (:5058)。
    pub(crate) fn is_float_primitive(ty: &TypeKey) -> bool {
        matches!(ty.namespace.as_ref(), "System" | "")
            && matches!(ty.name.as_ref(), "Single" | "Double")
    }

    /// C# `TrailingHfaLanes` (:4538)：成对写的第二路以后若挂着全浮点值类型整体值，
    /// 先换成首字段的读。返回 None 表示没改。
    pub(crate) fn trailing_hfa_lanes(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<SemanticMethod> {
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            for index in 0..statements.len() {
                let SemanticStatementKind::StoreIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &statements[index].kind
                else {
                    continue;
                };
                if name.as_ref() != "store.compound" || *access_width <= 0 {
                    continue;
                }
                let Some((_, values, _)) =
                    Self::try_store_access_full(&statements[index].clone(), resolver)
                else {
                    continue;
                };
                if values.len() < 2
                    || *access_width % values.len() as i32 != 0
                    || !matches!(access_width / values.len() as i32, 4 | 8)
                {
                    continue;
                }
                let lane_bytes = access_width / values.len() as i32;
                let mut new_arguments: Vec<SemanticExpression> = arguments.to_vec();
                let mut changed = false;
                for lane in 1..values.len() {
                    let TypeConstraint::ManagedValue { ty: owner, .. } = &values[lane].ty else {
                        continue;
                    };
                    let Some(fields) = lookup.value_type_instance_fields(owner, None) else {
                        continue;
                    };
                    if fields.is_empty()
                        || !fields.iter().all(|field| {
                            matches!(&field.ty, TypeConstraint::Float { width, .. } if *width == lane_bytes * 8)
                        })
                    {
                        continue;
                    }
                    let first = fields.iter().min_by_key(|field| field.offset).unwrap();
                    new_arguments[lane] = SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: first.key.clone(),
                            receiver: Some(Arc::new(values[lane].clone())),
                            is_static: false,
                        },
                        first.ty.clone(),
                        values[lane].evidence.clone(),
                    );
                    changed = true;
                }
                if changed {
                    if let SemanticStatementKind::StoreIntrinsic {
                        name,
                        access_width,
                        value_count,
                        zero_from,
                        ..
                    } = &statements[index].kind
                    {
                        statements[index] = SemanticStatement::new(
                            SemanticStatementKind::StoreIntrinsic {
                                name: name.clone(),
                                arguments: Arc::from(new_arguments),
                                access_width: *access_width,
                                value_count: *value_count,
                                zero_from: *zero_from,
                            },
                            statements[index].evidence.clone(),
                        );
                    }
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            block.id,
                            statements.clone(),
                            block.exception_successors.clone(),
                        ),
                    );
                }
            }
        }
        if rewritten.is_empty() {
            None
        } else {
            let blocks: Vec<SemanticBlock> = method
                .blocks
                .iter()
                .map(|block| {
                    rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone())
                })
                .collect();
            Some(super::access_path_folding::AccessPathFolding::with_blocks(
                method, blocks,
            ))
        }
    }

    /// C# `VectorStoredStarts` (:4610)。
    pub(crate) fn vector_stored_starts(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        slots: &[Slot],
    ) -> HashSet<i64> {
        let mut sizes: HashMap<i64, i64> = HashMap::new();
        for slot in slots
            .iter()
            .filter(|slot| slot.is_scalar && Self::is_float_primitive(&slot.ty))
        {
            sizes.entry(slot.start).or_insert(slot.size);
        }
        let mut starts: HashSet<i64> = HashSet::new();
        if sizes.is_empty() {
            return starts;
        }
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                continue;
            }
            let Some((offset, values, _)) = Self::try_store_access_full(statement, resolver) else {
                continue;
            };
            if let Some(size) = sizes.get(&offset)
                && values.len() == 1
                && !matches!(&values[0].ty, TypeConstraint::Float { width: 32 | 64, .. })
                && !Self::is_zero_placeholder(&values[0])
                && Self::stored_width(statement, &values[0]) > *size
            {
                starts.insert(offset);
            }
        }
        starts
    }

    /// C# `MultiLaneLoadedStarts` (:4645)。
    pub(crate) fn multi_lane_loaded_starts(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        slots: &[Slot],
    ) -> HashSet<i64> {
        let mut sizes: HashMap<i64, i64> = HashMap::new();
        for slot in slots
            .iter()
            .filter(|slot| slot.is_scalar && Self::is_float_primitive(&slot.ty))
        {
            sizes.entry(slot.start).or_insert(slot.size);
        }
        let mut starts: HashSet<i64> = HashSet::new();
        if sizes.is_empty() {
            return starts;
        }
        let mut multi_lane_holders: HashSet<i32> = HashSet::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &node.kind
            else {
                continue;
            };
            if name.as_ref() != "load.compound_part" || arguments.len() < 2 {
                continue;
            }
            let Some(lane) = SemanticConstants::try_int64(&arguments[1]) else {
                continue;
            };
            if lane <= 0 {
                continue;
            }
            match &arguments[0].kind {
                SemanticExpressionKind::Local { id, .. } => {
                    multi_lane_holders.insert(*id);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name: inner_name, ..
                } if matches!(inner_name.as_ref(), "load.compound" | "load.unknown") => {
                    if let Some((inline_offset, inline_width)) =
                        Self::try_load_access(&arguments[0], resolver)
                        && let Some(inline_size) = sizes.get(&inline_offset)
                        && inline_width as i64 > *inline_size
                    {
                        starts.insert(inline_offset);
                    }
                }
                _ => {}
            }
        }
        if multi_lane_holders.is_empty() {
            return starts;
        }
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if !multi_lane_holders.contains(id) {
                continue;
            }
            if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound" | "load.unknown"))
                && let Some((offset, width)) = Self::try_load_access(value, resolver)
                && let Some(size) = sizes.get(&offset)
                && width as i64 > *size
            {
                starts.insert(offset);
            }
        }
        starts
    }

    /// C# `RetypeStoredStructPhis` (:1847)：存进帧的小结构体 φ 先按定义定成那种结构体。
    /// 返回 `(method, count)`；无可改时为 None。
    pub(crate) fn retype_stored_struct_phis(
        method: &SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<(SemanticMethod, i32)> {
        let mut stored: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
                continue;
            };
            for argument in arguments.iter() {
                if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                    stored.insert(*id);
                }
            }
        }
        if stored.is_empty() {
            return None;
        }
        // None = 已判否（C# 的 null 值条目）；Some(default) = 只见过零占位。
        let mut types: HashMap<i32, Option<TypeKey>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if !stored.contains(id) {
                continue;
            }
            if matches!(types.get(id), Some(None)) {
                continue;
            }
            if Self::is_zero_placeholder(value) {
                types.entry(*id).or_insert(Some(TypeKey::default()));
                continue;
            }
            let value_type = match &value.ty {
                TypeConstraint::ManagedValue { ty, .. } if !ty.name.is_empty() => Some(ty.clone()),
                _ => None,
            };
            let qualifies = value_type.as_ref().is_some_and(|value_type| {
                !Self::is_primitive(value_type)
                    && lookup.is_value_type(value_type, None) == Some(true)
                    && (!types.contains_key(id)
                        || matches!(types.get(id), Some(None))
                        || types.get(id).is_some_and(|earlier| {
                            earlier.as_ref().is_none_or(|known| {
                                known.name.is_empty() || Self::same_type(known, value_type)
                            })
                        }))
            });
            types.insert(*id, if qualifies { value_type } else { None });
        }
        let mut retype: HashMap<i32, TypeKey> = types
            .into_iter()
            .filter_map(|(id, value)| {
                value
                    .filter(|key| !key.name.is_empty())
                    .map(|key| (id, key))
            })
            .collect();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && retype.contains_key(id)
                && !matches!(
                    &node.ty,
                    TypeConstraint::Unknown { .. }
                        | TypeConstraint::Integer {
                            signedness: Signedness::Unknown,
                            ..
                        }
                )
            {
                retype.remove(id);
            }
        }
        if retype.is_empty() {
            return None;
        }
        let count = retype.len() as i32;
        let mut result = SemanticMethod::new(
            method.method.clone(),
            method.is_static,
            method.return_type.clone(),
            method.parameters.clone(),
        );
        result.entry_block_id = method.entry_block_id;
        result.copy_metadata_from(method, false);
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            for statement in block.statements.iter() {
                let mut mapped = khymics_core::ir::SemanticExpressionMap::map_statement(
                    statement,
                    &|expression| {
                        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                            && let Some(ty) = retype.get(id)
                        {
                            let mut retyped = (*expression).clone();
                            retyped.ty = TypeConstraint::ManagedValue {
                                ty: ty.clone(),
                                evidence: expression.evidence.clone(),
                            };
                            return Arc::new(retyped);
                        }
                        expression
                    },
                );
                if let SemanticStatementKind::Assign { target, value } = &mapped.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && retype.contains_key(id)
                    && Self::is_zero_placeholder(value)
                {
                    let zero_evidence = value.evidence.clone();
                    let target_ty = target.ty.clone();
                    mapped = SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(SemanticExpression::new(
                                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
                                target_ty,
                                zero_evidence,
                            )),
                        },
                        mapped.evidence.clone(),
                    );
                }
                statements.push(mapped);
            }
            result.add_block(SemanticBlock::with_exception_successors(
                block.id,
                statements,
                block.exception_successors.clone(),
            ));
        }
        result.diagnostics.extend_from(&method.diagnostics);
        Some((result, count))
    }

    /// C# `TypeByteWidth` (:4734)。
    pub(crate) fn type_byte_width(ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::Float { width, .. } => width / 8,
            TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
                _ => 8,
            },
            _ => 8,
        }
    }
}

impl FrameVariableRecovery {
    // ------------------------------------------------------------------ 证据收集
    // C# FrameVariableRecovery.cs:1494-3464 与 :508/:661/:745（收集器族）。

    /// C# `structureReturns` 字典键：Call 表达式节点的 Arc 地址（C# 按引用相等）。
    fn call_key(call: &Arc<SemanticExpression>) -> usize {
        Arc::as_ptr(call) as usize
    }

    /// C# `IL2CPP_TRACE_FRAME` 环境开关（`TraceFrame`，:1192）。
    pub(crate) fn trace_frame_enabled() -> bool {
        crate::cached_env!("IL2CPP_TRACE_FRAME") == Some("1")
    }

    /// C# `DisabledFieldStoragePointee`（:1200）。
    fn disabled_field_storage_pointee() -> bool {
        crate::cached_env!("IL2CPP_NO_FIELD_STORAGE_POINTEE") == Some("1")
    }

    /// C# `DisabledUsageReceiverInstance`（:1203）。
    fn disabled_usage_receiver_instance() -> bool {
        crate::cached_env!("IL2CPP_NO_USAGE_RECEIVER_INSTANCE") == Some("1")
    }

    /// C# `Trace` (:1494)。诊断输出；受 `IL2CPP_TRACE_FRAME` 门控。
    pub(crate) fn trace(method: &SemanticMethod, slots: &[Slot]) {
        if !Self::trace_frame_enabled() {
            return;
        }
        eprintln!(
            "[frame {}] {} slots",
            method.method,
            slots.len()
        );
        for slot in slots {
            let local_id = match &slot.local.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => -1,
            };
            let arguments: Vec<&str> = slot
                .ty
                .generic_arguments
                .iter()
                .map(|argument| argument.name.as_ref())
                .collect();
            eprintln!(
                "   [{}, {}) {}<{}> scalar={}{} -> #{}",
                slot.start,
                slot.end(),
                slot.ty,
                arguments.join(","),
                slot.is_scalar,
                if slot.versioned { " versioned" } else { "" },
                local_id,
            );
        }
    }

    /// C# `CollectImplicitStructureReturns` (:1515)。
    pub(crate) fn collect_implicit_structure_returns(
        block: &SemanticBlock,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        candidates: &mut Vec<Candidate>,
        structure_returns: &mut IndexMap<usize, StructureReturnSite>,
    ) {
        let mut pending_x8: Option<i64> = None;
        let mut pending_x8_local_id: Option<i32> = None;
        let mut pending_x8_max_access_offset: i64 = -1;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local {
                    id: x8_id,
                    preferred_name: Some(name),
                    ..
                } = &target.kind
                && name.as_ref() == "x8"
            {
                pending_x8 = resolver.try_offset(value.as_ref());
                pending_x8_local_id = pending_x8.map(|_| *x8_id);
                pending_x8_max_access_offset = -1;
                continue;
            }

            let call: Option<Arc<SemanticExpression>> = match &statement.kind {
                SemanticStatementKind::Expression { value }
                | SemanticStatementKind::Assign { value, .. }
                    if matches!(value.kind, SemanticExpressionKind::Call { .. }) =>
                {
                    Some(value.clone())
                }
                _ => None,
            };
            let Some(call) = call else {
                // 若 x8 在调用前被当作某大结构体的基址做字段写/子偏移取址（如 `store(..., x8, 60)` / `192 + x8`），
                // 记录通过 x8 访问到的最大偏移：若远超后续调用返回值体积，说明 x8 只是通用地址暂存寄存器而非本次调用的 sret 缓冲。
                if let Some(tracked_id) = pending_x8_local_id {
                    if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                        && arguments.len() >= 2
                    {
                        for index in 0..arguments.len() {
                            if matches!(&arguments[index].kind, SemanticExpressionKind::Local { id, .. } if *id == tracked_id)
                            {
                                let offset = if index + 1 < arguments.len() {
                                    SemanticConstants::try_int64(&arguments[index + 1]).unwrap_or(0)
                                } else {
                                    0
                                };
                                pending_x8_max_access_offset =
                                    pending_x8_max_access_offset.max(offset);
                            }
                        }
                    } else {
                        for expression in SemanticExpressionWalk::all_statement(statement) {
                            match &expression.kind {
                                SemanticExpressionKind::Binary {
                                    operator,
                                    left,
                                    right,
                                } if operator.as_ref() == "+"
                                    && matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if *id == tracked_id)
                                    && SemanticConstants::try_int64(right).is_some() =>
                                {
                                    let right_offset = SemanticConstants::try_int64(right).unwrap();
                                    pending_x8_max_access_offset =
                                        pending_x8_max_access_offset.max(right_offset);
                                }
                                SemanticExpressionKind::Binary {
                                    operator,
                                    left,
                                    right,
                                } if operator.as_ref() == "+"
                                    && matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if *id == tracked_id)
                                    && SemanticConstants::try_int64(left).is_some() =>
                                {
                                    let left_offset = SemanticConstants::try_int64(left).unwrap();
                                    pending_x8_max_access_offset =
                                        pending_x8_max_access_offset.max(left_offset);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                continue;
            };

            let SemanticExpressionKind::Call {
                structure_return, ..
            } = &call.kind
            else {
                unreachable!()
            };
            // 已经由降层或早趟 FrameVariableRecovery 收成 `tN:val T = call(...)` 的调用不再有待认领的隐式 x8 sret 缓冲。
            let already_bound_to_value_local = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.ty, TypeConstraint::ManagedValue { ty: assigned_type, .. } if Self::value_type_key_of(&call.ty).is_some_and(|ret_key| Self::same_type(assigned_type, &ret_key))));

            if let Some(buffer) = pending_x8
                && structure_return.is_none()
                && !already_bound_to_value_local
            {
                let returned = Self::value_type_key_of(&call.ty);
                let size = returned
                    .as_ref()
                    .filter(|key| !Self::is_primitive(key))
                    .and_then(|key| lookup.unboxed_instance_size(key, None))
                    .map(|size| size as i64);
                if let (Some(ty), Some(size)) = (returned, size)
                    && size > 16
                    && lookup.is_value_type(&ty, None) == Some(true)
                    && (pending_x8_max_access_offset < 0 || pending_x8_max_access_offset < size)
                {
                    structure_returns.insert(
                        Self::call_key(&call),
                        StructureReturnSite {
                            offset: buffer,
                            ty: ty.clone(),
                        },
                    );
                    Self::add_candidate(
                        candidates,
                        buffer,
                        ty,
                        EvidenceKind::StructureReturn,
                        &call.evidence,
                        lookup,
                        None,
                        false,
                        false,
                    );
                }
            }

            // 任何调用都会破坏 x8。
            pending_x8 = None;
            pending_x8_local_id = None;
            pending_x8_max_access_offset = -1;
        }
    }

    /// C# `CollectEvidence` (:1619)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_evidence(
        statement: &SemanticStatement,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        candidates: &mut Vec<Candidate>,
        sret_receiver_arguments: &mut HashMap<i64, Option<Vec<TypeKey>>>,
        structure_returns: &mut IndexMap<usize, StructureReturnSite>,
        reaching: &HashMap<i32, SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        moves: &FrameBlockMoves,
    ) {
        // 按值类型 T 定型的局部被赋了一个帧地址：大于 16 字节的聚合按值传时实参寄存器装的是帧上副本的地址（AAPCS64 B.4）。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Local { .. })
            && let TypeConstraint::ManagedValue { ty: held_type, .. } = &target.ty
            && matches!(value.kind, SemanticExpressionKind::Binary { .. })
            && !Self::is_primitive(held_type)
            && !Self::is_type_parameter_key(held_type)
            && lookup.is_value_type(held_type, None) == Some(true)
            && lookup
                .unboxed_instance_size(held_type, None)
                .is_some_and(|size| size > 16 && size <= 65536)
            && let Some(held_offset) = resolver.try_offset(value)
        {
            Self::add_candidate(
                candidates,
                held_offset,
                held_type.clone(),
                EvidenceKind::ByValueArgument,
                &statement.evidence,
                lookup,
                None,
                false,
                false,
            );
        }

        // 浮点写落在整块搬运、又装着别的数据的区间里不算证据；整数写不挡（见 C# :1648-1651 注释）。
        let typed_store = (|| {
            let SemanticStatementKind::StoreIntrinsic {
                name, access_width, ..
            } = &statement.kind
            else {
                return None;
            };
            let (store_offset, values, _) = Self::try_store_access_full(statement, resolver)?;
            let typed_values = Self::with_defined_reference_types(&values, reaching, definitions);
            let (stored, stored_lane) = Self::try_typed_store_value(&typed_values)?;
            if Self::is_float_primitive(&stored)
                && moves.carries_other_data(
                    store_offset,
                    store_offset + Self::written_width(statement, &values),
                )
            {
                return None;
            }
            if name.as_ref() == "store.unknown"
                && *access_width == 8
                && values.len() == 1
                && super::indirect_result_abi::IndirectResultAbi::is_pointer_to_caller_copy(
                    &values[0],
                    Some(lookup),
                )
            {
                return None;
            }
            Some((store_offset, values, stored, stored_lane))
        })();
        if let Some((store_offset, values, stored, stored_lane)) = typed_store {
            let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind else {
                unreachable!()
            };
            // 定了型的值在成对写的后一路上按该路自己的地址算；首路若不是值类型聚合按单路宽算（见 C# :1663-1666）。
            let single_lane_only = stored_lane > 0
                || (values.len() >= 2
                    && !matches!(values[stored_lane].ty, TypeConstraint::ManagedValue { .. }));
            let lane_bytes: i32 = if single_lane_only
                && *access_width > 0
                && values.len() > 0
                && *access_width % values.len() as i32 == 0
            {
                *access_width / values.len() as i32
            } else {
                0
            };
            let is_struct_this_pointer = matches!(
                &values[stored_lane].kind,
                SemanticExpressionKind::Parameter { index: -1, .. }
            ) && matches!(
                values[stored_lane].ty,
                TypeConstraint::ManagedReference { .. }
            );
            Self::add_candidate(
                candidates,
                store_offset + stored_lane as i64 * lane_bytes as i64,
                stored,
                EvidenceKind::TypedStore,
                &statement.evidence,
                lookup,
                Some(if lane_bytes > 0 {
                    lane_bytes as i64
                } else {
                    Self::written_width(statement, &values)
                }),
                false,
                is_struct_this_pointer,
            );
        } else if let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
            && name.as_ref() == "store.compound"
            && *access_width > 0
            && let Some((pair_offset, lanes, _)) = Self::try_store_access_full(statement, resolver)
            && lanes.len() >= 2
            && *access_width % lanes.len() as i32 == 0
            && matches!(*access_width / lanes.len() as i32, 4 | 8 | 16)
            && !moves.carries_other_data(pair_offset, pair_offset + *access_width as i64)
        {
            // 成对写的每一路都是正好一路宽的浮点：每一路是它自己那几个字节上的一颗浮点。
            let lane_bytes = *access_width / lanes.len() as i32;
            if lanes.iter().all(|lane| {
                Self::try_frame_slot_type(&lane.ty).is_some_and(|lane_key| {
                    Self::is_float_primitive(&lane_key)
                        && if lane_bytes == 16 {
                            Self::primitive_size(&lane_key) <= lane_bytes
                        } else {
                            Self::primitive_size(&lane_key) == lane_bytes
                        }
                })
            }) {
                for (index, lane) in lanes.iter().enumerate() {
                    if let Some(lane_key) = Self::try_frame_slot_type(&lane.ty) {
                        Self::add_candidate(
                            candidates,
                            pair_offset + index as i64 * lane_bytes as i64,
                            lane_key.clone(),
                            EvidenceKind::TypedStore,
                            &statement.evidence,
                            lookup,
                            Some(Self::primitive_size(&lane_key) as i64),
                            false,
                            false,
                        );
                    }
                }
            }
        }

        // 两颗引用一起溢出：后一路是它自己那 8 字节上的另一颗引用。
        if let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
            && name.as_ref() == "store.compound"
            && *access_width == 16
            && let Some((references_offset, reference_lanes, _)) =
                Self::try_store_access_full(statement, resolver)
        {
            let typed_lanes =
                Self::with_defined_reference_types(&reference_lanes, reaching, definitions);
            if let [low, high] = typed_lanes.as_slice()
                && matches!(low.ty, TypeConstraint::ManagedReference { .. })
                && matches!(high.ty, TypeConstraint::ManagedReference { .. })
                && let Some(low_key) = Self::try_frame_slot_type(&low.ty)
                && lookup.is_value_type(&low_key, None) == Some(false)
                && let Some(high_key) = Self::try_frame_slot_type(&high.ty)
                && lookup.is_value_type(&high_key, None) == Some(false)
            {
                Self::add_candidate(
                    candidates,
                    references_offset + 8,
                    high_key,
                    EvidenceKind::PairLane,
                    &statement.evidence,
                    lookup,
                    Some(8),
                    false,
                    false,
                );
            }
        }

        for expression in SemanticExpressionWalk::all_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::Call { .. } => {
                    Self::collect_call_evidence(
                        &expression,
                        resolver,
                        lookup,
                        candidates,
                        sret_receiver_arguments,
                        structure_returns,
                    );
                }
                SemanticExpressionKind::NewObject {
                    members,
                    arguments,
                    parameter_types,
                    ..
                } if members.is_empty() => {
                    Self::collect_passed_by_value(
                        arguments,
                        parameter_types,
                        &expression.evidence,
                        resolver,
                        lookup,
                        candidates,
                    );
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if (name.as_ref() == "box"
                    || expression.runtime_operation()
                        == Some(super::runtime_operations::RuntimeOperation::Box))
                    && arguments.len() >= 2 =>
                {
                    if let Some(boxed_type) = Self::boxed_type_of(&arguments[0], definitions)
                        && !Self::is_type_parameter_key(&boxed_type)
                        && (Self::is_primitive(&boxed_type)
                            || lookup.is_value_type(&boxed_type, None) == Some(true))
                        && let Some(boxed_offset) = resolver.try_offset(&arguments[1])
                    {
                        Self::add_candidate(
                            candidates,
                            boxed_offset,
                            boxed_type.clone(),
                            if Self::is_primitive(&boxed_type) {
                                EvidenceKind::PrimitiveThis
                            } else {
                                EvidenceKind::ByValueArgument
                            },
                            &expression.evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "load.unknown" | "load.compound") =>
                {
                    if let Some((load_offset, loaded_width)) =
                        Self::try_load_access(&expression, resolver)
                        && let Some(read) = Self::try_frame_slot_type(&expression.ty)
                    {
                        Self::add_candidate(
                            candidates,
                            load_offset,
                            read,
                            EvidenceKind::TypedLoad,
                            &expression.evidence,
                            lookup,
                            Some(loaded_width as i64),
                            false,
                            false,
                        );
                    }
                }
                _ => {}
            }
        }

        Self::collect_typed_load_assignment(statement, reaching, resolver, lookup, candidates);
        Self::collect_thrown_load(
            statement,
            reaching,
            definitions,
            resolver,
            lookup,
            candidates,
        );
    }

    /// C# `CollectThrownLoad` (:1780)。
    pub(crate) fn collect_thrown_load(
        statement: &SemanticStatement,
        reaching: &HashMap<i32, SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        candidates: &mut Vec<Candidate>,
    ) {
        let SemanticStatementKind::Throw { value, .. } = &statement.kind else {
            return;
        };
        // 读与 throw 常隔着判空分在两块：块内找不到就按方法里唯一的定义。
        let resolved = match &value.kind {
            SemanticExpressionKind::Local { id, .. }
                if !reaching.contains_key(id) && definitions.get(id).is_some() =>
            {
                let SemanticExpressionKind::Local { id, .. } = &value.kind else {
                    unreachable!()
                };
                (**definitions.get(id).unwrap()).clone()
            }
            _ => Self::unwrap_assigned(value, reaching),
        };
        if matches!(&resolved.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
            && let Some((offset, width)) = Self::try_load_access(&resolved, resolver)
            && width == 8
        {
            Self::add_candidate(
                candidates,
                offset,
                TypeKey::new("mscorlib.dll", "System", "Exception"),
                EvidenceKind::TypedLoad,
                &statement.evidence,
                lookup,
                Some(width as i64),
                false,
                false,
            );
        }
    }

    /// C# `WithDefinedReferenceTypes` (:1819)。
    pub(crate) fn with_defined_reference_types(
        values: &[SemanticExpression],
        reaching: &HashMap<i32, SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<SemanticExpression> {
        let mut typed: Option<Vec<SemanticExpression>> = None;
        for (index, value) in values.iter().enumerate() {
            let SemanticExpressionKind::Local { id, .. } = &value.kind else {
                continue;
            };
            if !matches!(value.ty, TypeConstraint::Unknown { .. }) {
                continue;
            }
            let Some(definition_ty) = reaching
                .get(id)
                .map(|defined| defined.ty.clone())
                .or_else(|| definitions.get(id).map(|defined| defined.ty.clone()))
            else {
                continue;
            };
            if !matches!(definition_ty, TypeConstraint::ManagedReference { .. }) {
                continue;
            }
            if Self::stored_frame_value_type(&definition_ty).is_some() {
                typed.get_or_insert_with(|| values.to_vec())[index].ty = definition_ty;
            }
        }
        typed.unwrap_or_else(|| values.to_vec())
    }

    /// C# `TryTypedStoreValue` (:4751)：返回 `(stored, lane)`。
    pub(crate) fn try_typed_store_value(values: &[SemanticExpression]) -> Option<(TypeKey, usize)> {
        let mut value_type: Option<TypeKey> = None;
        let mut reference: Option<TypeKey> = None;
        let mut floating: Option<TypeKey> = None;
        let (mut value_lane, mut reference_lane) = (0usize, 0usize);
        for (index, item) in values.iter().enumerate() {
            // 零占位不提供类型证据。
            if Self::is_zero_placeholder(item) {
                continue;
            }
            let Some(key) = Self::try_frame_slot_type(&item.ty) else {
                continue;
            };
            if Self::is_float_primitive(&key) {
                floating.get_or_insert(key);
                continue;
            }
            if matches!(item.ty, TypeConstraint::ManagedValue { .. }) {
                value_type = Some(key);
                value_lane = index;
            } else if reference.is_none() {
                reference = Some(key);
                reference_lane = index;
            }
        }
        if let Some(chosen_value) = value_type {
            return Some((chosen_value, value_lane));
        }
        if let Some(chosen_reference) = reference {
            return Some((chosen_reference, reference_lane));
        }
        if values.len() == 1
            && let Some(chosen_float) = floating
        {
            return Some((chosen_float, 0));
        }
        None
    }

    /// C# `CollectTypedLoadAssignment` (:2047)。
    pub(crate) fn collect_typed_load_assignment(
        statement: &SemanticStatement,
        reaching: &HashMap<i32, SemanticExpression>,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        candidates: &mut Vec<Candidate>,
    ) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let typed: Option<TypeKey> = match &target.kind {
            SemanticExpressionKind::Field { .. } => {
                if let TypeConstraint::ManagedValue { ty: field_type, .. } = &target.ty {
                    Some(field_type.clone())
                } else if let Some(field_float) = Self::try_float_primitive(&target.ty) {
                    Some(field_float)
                } else {
                    Self::field_value_type(target, lookup)
                }
            }
            SemanticExpressionKind::Local { .. } => {
                if let TypeConstraint::ManagedValue { ty: local_type, .. } = &target.ty {
                    Some(local_type.clone())
                } else {
                    Self::try_float_primitive(&target.ty)
                }
            }
            _ => None,
        };
        let Some(assigned_type) = typed else {
            return;
        };
        if Self::is_primitive(&assigned_type) && !Self::is_float_primitive(&assigned_type) {
            return;
        }
        let resolved = Self::unwrap_assigned(value, reaching);
        if matches!(&resolved.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
            && let Some((assigned_offset, _)) = Self::try_load_access(&resolved, resolver)
        {
            Self::add_candidate(
                candidates,
                assigned_offset,
                assigned_type,
                EvidenceKind::TypedLoad,
                &statement.evidence,
                lookup,
                None,
                false,
                false,
            );
        }
    }

    /// C# `FieldValueType` (:2091)。
    pub(crate) fn field_value_type(
        field: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Field { key, .. } = &field.kind else {
            return None;
        };
        for name in Self::field_name_candidates(&key.name) {
            if let Some(binding) =
                lookup.find_instance_field_by_name(&key.declaring_type, &name, None)
                && let TypeConstraint::ManagedValue { ty: typed, .. } = &binding.ty
                && !Self::is_primitive(typed)
            {
                return Some(typed.clone());
            }
        }
        None
    }

    /// C# `FieldNameCandidates` (:2110)。
    pub(crate) fn field_name_candidates(name: &str) -> Vec<String> {
        let mut candidates = vec![name.to_string(), format!("m_{name}")];
        if let Some(first) = name.chars().next() {
            let rest: String = name.chars().skip(1).collect();
            candidates.push(format!("m_{}{rest}", first.to_uppercase()));
        }
        candidates
    }

    /// C# `UnwrapAssigned` (:2120)。
    pub(crate) fn unwrap_assigned(
        value: &SemanticExpression,
        reaching: &HashMap<i32, SemanticExpression>,
    ) -> SemanticExpression {
        let mut current = value.clone();
        for _depth in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(definition) = reaching.get(id) else {
                        return current;
                    };
                    current = definition.clone();
                    continue;
                }
                SemanticExpressionKind::Unary { operand, .. } => {
                    current = (**operand).clone();
                    continue;
                }
                _ => return current,
            }
        }
        current
    }

    /// C# `ReturnedWords` (:2023)：`insert.register_lane(insert.register_lane(Default(T), 0, a), 1, b)` 的两路。
    pub(crate) fn returned_words(
        value: &SemanticExpression,
    ) -> Option<[Option<SemanticExpression>; 2]> {
        let mut words: [Option<SemanticExpression>; 2] = [None, None];
        let mut current = value.clone();
        let mut inserted = 0;
        loop {
            let extracted = match &current.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == super::register_lanes::INSERT && arguments.len() == 3 => {
                    match SemanticConstants::try_int64(&arguments[1]) {
                        Some(lane) if matches!(lane, 0 | 1) => {
                            Some((lane as usize, arguments[2].clone(), arguments[0].clone()))
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let Some((lane, word, next)) = extracted else {
                break;
            };
            if words[lane].is_none() {
                words[lane] = Some(word);
            }
            inserted += 1;
            current = next;
        }
        if inserted > 0
            && matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "Default" | "Uninitialized") && arguments.is_empty())
        {
            Some(words)
        } else {
            None
        }
    }

    /// C# `CollectReturnedPairLoads` (:1942)。
    pub(crate) fn collect_returned_pair_loads(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        candidates: &mut Vec<Candidate>,
    ) {
        let returned = match &method.return_type {
            TypeConstraint::ManagedValue { ty, .. } if !ty.name.is_empty() => ty.clone(),
            _ => return,
        };
        if Self::is_primitive(&returned)
            || Self::is_type_parameter_key(&returned)
            || lookup.is_value_type(&returned, None) != Some(true)
            || !lookup
                .unboxed_instance_size(&returned, Some(&method.method.declaring_type))
                .is_some_and(|size| size > 8 && size <= 16)
        {
            return;
        }

        fn part(
            word: Option<&SemanticExpression>,
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        ) -> Option<(i32, i64)> {
            let mut current = word.cloned();
            for _depth in 0..4 {
                let local_id = match &current {
                    Some(expr) => match &expr.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => break,
                    },
                    None => break,
                };
                match definitions.get(&local_id) {
                    Some(defined) => current = Some((**defined).clone()),
                    None => break,
                }
            }
            let expr = current.as_ref()?;
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expr.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let SemanticExpressionKind::Local { id: pair, .. } = &arguments[0].kind
                && let Some(lane) = SemanticConstants::try_int64(&arguments[1])
            {
                Some((*pair, lane))
            } else {
                None
            }
        }

        let statements: Vec<&SemanticStatement> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .collect();
        for statement in &statements {
            let SemanticStatementKind::Return {
                value: Some(value), ..
            } = &statement.kind
            else {
                continue;
            };
            let Some(words) = Self::returned_words(value) else {
                continue;
            };
            let pair = match part(words[0].as_ref(), definitions) {
                Some((first, 0)) => Some(first),
                _ => match part(words[1].as_ref(), definitions) {
                    Some((last, 1)) => Some(last),
                    _ => None,
                },
            };
            let Some(pair) = pair else {
                continue;
            };
            let Some(read) = definitions.get(&pair) else {
                continue;
            };
            if !matches!(&read.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
            {
                continue;
            }
            let Some((start, width)) = Self::try_load_access(read, resolver) else {
                continue;
            };
            if width != 2 * super::register_lanes::LANE_BYTES {
                continue;
            }
            // 成对读的结果只经 `load.compound_part(它, k)` 用；每一路要么是这条 return 的同号那一路，要么已没人读。
            let leading = part(words[0].as_ref(), definitions) == Some((pair, 0));
            let second = part(words[1].as_ref(), definitions) == Some((pair, 1));
            let (mut reads, mut parts, mut misplaced) = (0i32, 0i32, false);
            for other in &statements {
                for expression in SemanticExpressionWalk::all_statement(other) {
                    match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "load.compound_part"
                            && arguments.len() == 2
                            && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == pair) =>
                        {
                            parts += 1;
                            let lane = SemanticConstants::try_int64(&arguments[1]);
                            misplaced |= lane.is_none()
                                || !(lane == Some(0) && leading || lane == Some(1) && second);
                        }
                        SemanticExpressionKind::Local { id, .. } if *id == pair => {
                            reads += 1;
                        }
                        _ => {}
                    }
                }
                // 被赋值的那一次不是读。
                if let SemanticStatementKind::Assign { target, .. } = &other.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == pair)
                {
                    reads -= 1;
                }
            }
            if !misplaced && reads == parts {
                Self::add_candidate(
                    candidates,
                    start,
                    returned.clone(),
                    EvidenceKind::TypedLoad,
                    &statement.evidence,
                    lookup,
                    None,
                    false,
                    false,
                );
            }
        }
    }

    /// C# `CollectCallEvidence` (:2143)。
    ///
    /// NOTE(port): C# 的 `IL2CPP_TRACE_FRAME` 诊断打印全部略去（仅诊断）。
    /// C# 对 `lookup` 做 `IMethodReturnTypeLookup` 向下转型；Rust 的 `IInstanceFieldLookup`
    /// 已带 `method_parameter_types`/`method_return_type` 同源方法，直接调用。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_call_evidence(
        call: &Arc<SemanticExpression>,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        candidates: &mut Vec<Candidate>,
        sret_receiver_arguments: &mut HashMap<i64, Option<Vec<TypeKey>>>,
        structure_returns: &mut IndexMap<usize, StructureReturnSite>,
    ) {
        let SemanticExpressionKind::Call {
            method,
            receiver,
            arguments,
            parameter_types,
            structure_return,
            instance_value_return,
            ..
        } = &call.kind
        else {
            return;
        };
        let evidence = &call.evidence;

        if let Some(sret) = structure_return
            && let Some(sret_offset) = resolver.try_offset(sret)
        {
            let mut resolved_return: Option<TypeKey> = None;
            let mut recorded = false;
            // 调用自带的类型是共享实现的形而接收者是闭合实例时，不拿它：按接收者的闭合实例问 metadata。
            if let Some(returned) = Self::value_type_key_of(&call.ty)
                && !Self::is_type_parameter_key(&returned)
                && !(Self::is_shared_form(&returned, Some(lookup))
                    && Self::constructed_receiver_type(call).is_some())
            {
                resolved_return = Some(returned);
            } else if let Some(proven) = instance_value_return {
                // 隐藏 MethodInfo* 证明了这次调用的实例：接收者还没定型时，缓冲里的类型由它定。
                resolved_return = Some(proven.clone());
                if let Some(closed_receiver) = Self::constructed_receiver_type(call)
                    && proven.generic_arguments == closed_receiver.generic_arguments
                {
                    Self::record_sret_receiver(
                        sret_receiver_arguments,
                        sret_offset,
                        closed_receiver.generic_arguments.to_vec(),
                    );
                    recorded = true;
                }
            } else if Self::returns_type_parameter(&call.ty)
                && let Some(element) = Self::receiver_element_type(call)
            {
                // `List<CasterEntry>.get_Item` 在 metadata 里返回 T：接收者只有一个类型实参时 T 就是它。
                resolved_return = Some(element);
            } else if let Some(source) = Self::constructed_receiver_type(call) {
                // 返回类型不明但接收者是已实例化的集合：问 metadata 该方法返回什么、把 T 换成接收者的实参。
                if let Some(key) = method {
                    let mut precise_key = key.clone();
                    precise_key.declaring_type = source.clone();
                    if let Some(TypeConstraint::ManagedValue { ty: precise, .. }) =
                        lookup.method_return_type(&precise_key)
                    {
                        resolved_return = Some(precise);
                    }
                }
                // 同一槽上后面按共享形认出的 this 类型也要换成接收者的实参。
                Self::record_sret_receiver(
                    sret_receiver_arguments,
                    sret_offset,
                    source.generic_arguments.to_vec(),
                );
                recorded = true;
            }

            // 同一段 sret 缓冲又借给了一次结果停在共享形、实例没证出来的调用：这一格作废（default）。
            if !recorded
                && let Some(shared) = &resolved_return
                && Self::is_shared_form(shared, Some(lookup))
            {
                sret_receiver_arguments.insert(sret_offset, None);
            }

            if let Some(sret_type) = &resolved_return
                && lookup.is_value_type(sret_type, None) == Some(true)
            {
                structure_returns.insert(
                    Self::call_key(call),
                    StructureReturnSite {
                        offset: sret_offset,
                        ty: sret_type.clone(),
                    },
                );
                Self::add_candidate(
                    candidates,
                    sret_offset,
                    sret_type.clone(),
                    EvidenceKind::StructureReturn,
                    evidence,
                    lookup,
                    None,
                    false,
                    false,
                );
            }
        }

        // 帧地址接收者：方法签名声明的类型是这颗值（值类型 this 按值可能走指针）。
        // 声明类型是 System.Enum / ValueType 时那是装箱形状的假对象，不算。
        if let Some(receiver) = receiver
            && let Some(this_offset) = resolver.try_offset(receiver)
        {
            let declaring: Option<TypeKey> = if Self::disabled_usage_receiver_instance() {
                method.as_ref().map(|key| key.declaring_type.clone())
            } else {
                call.declaring_instance()
            };
            let receiver_value_type: Option<TypeKey> = match &declaring {
                Some(non_null_declaring)
                    if !non_null_declaring.name.is_empty()
                        && !Self::is_primitive(non_null_declaring)
                        && !Self::is_abstract_value_base(non_null_declaring)
                        && lookup.is_value_type(non_null_declaring, None) == Some(true) =>
                {
                    Some(Self::with_receiver_arguments(non_null_declaring, receiver))
                }
                _ => match &receiver.ty {
                    TypeConstraint::ManagedByRef {
                        ty: Some(constrained_struct),
                        ..
                    } if !constrained_struct.name.is_empty()
                        && !Self::is_primitive(constrained_struct)
                        && !Self::is_abstract_value_base(constrained_struct)
                        && lookup.is_value_type(constrained_struct, None) == Some(true) =>
                    {
                        Some(constrained_struct.clone())
                    }
                    _ => None,
                },
            };
            if let Some(resolved_this_type) = receiver_value_type {
                Self::add_candidate(
                    candidates,
                    this_offset,
                    resolved_this_type,
                    EvidenceKind::ValueThis,
                    evidence,
                    lookup,
                    None,
                    method
                        .as_ref()
                        .is_some_and(|key| key.name.as_ref() == ".ctor"),
                    false,
                );
            }
        }

        // 基元的实例方法读的就是 this 指着的那颗值：落在结构体槽里时它只是那颗结构体的字段，不跟它抢。
        if let Some(receiver) = receiver
            && let Some(primitive_this) = resolver.try_offset(receiver)
            && let Some(key) = method
            && !key.declaring_type.name.is_empty()
            && Self::is_primitive(&key.declaring_type)
        {
            Self::add_candidate(
                candidates,
                primitive_this,
                key.declaring_type.clone(),
                EvidenceKind::PrimitiveThis,
                evidence,
                lookup,
                None,
                false,
                false,
            );
        }

        let declared = Self::declared_by_ref_types(call, lookup);
        // 元数据声明成非托管指针的那几位：帧地址是 `&局部`，不是 out / ref。
        let pointers = Self::declared_pointer_parameters(call, lookup);
        if parameter_types.is_empty() {
            Self::collect_inferred_frame_by_refs(
                call,
                resolver,
                lookup,
                candidates,
                declared.as_deref(),
                pointers.as_deref(),
            );
            return;
        }

        let count = arguments.len().min(parameter_types.len());
        for index in 0..count {
            let Some(argument_offset) = resolver.try_offset(&arguments[index]) else {
                // 按值传的大结构体，几条路各拷一份到自己的临时格、尾部合并成一次调用：每一格都是一份实参。
                if let Some(copies) = resolver.phi_offsets(&arguments[index]).cloned()
                    && let TypeConstraint::ManagedValue { ty: by_value, .. } =
                        &parameter_types[index]
                    && !Self::is_primitive(by_value)
                    && !Self::is_type_parameter_key(by_value)
                    && lookup.is_value_type(by_value, None) == Some(true)
                    && lookup
                        .unboxed_instance_size(by_value, None)
                        .is_some_and(|size| size > 16)
                {
                    for copy in copies {
                        Self::add_candidate(
                            candidates,
                            copy,
                            by_value.clone(),
                            EvidenceKind::ByValueArgument,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    }
                }
                continue;
            };

            // 元数据的签名说这一位是 `ref X`：帧上那格就是一颗 X，不再按调用上残缺的 C 签名去猜。
            if let Some(declared_by_ref) = declared
                .as_ref()
                .and_then(|declared| declared.get(index))
                .and_then(|declared| declared.clone())
            {
                Self::add_candidate(
                    candidates,
                    argument_offset,
                    declared_by_ref,
                    EvidenceKind::ByRefParameter,
                    evidence,
                    lookup,
                    None,
                    false,
                    false,
                );
                continue;
            }

            if pointers.as_ref().is_some_and(|declared_pointers| {
                declared_pointers.get(index).copied().unwrap_or(false)
            }) {
                continue;
            }

            match &parameter_types[index] {
                TypeConstraint::ManagedByRef {
                    ty: Some(by_ref_type),
                    ..
                } => {
                    let substituted = Self::substitute_generic_parameter(by_ref_type, &call.kind)
                        .filter(|concrete| !concrete.name.is_empty());
                    if let Some(concrete) = substituted {
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            concrete,
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    } else if let Some(inferred) =
                        Self::infer_frame_by_ref_pointee(call, index, resolver)
                    {
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            inferred,
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    }
                }
                TypeConstraint::NativePointer {
                    pointee: Some(pointee),
                    ..
                } if ManagedArrayType::key_of(pointee).is_some_and(|pointee_key| {
                    !pointee_key.name.is_empty() && !Self::is_type_parameter_key(&pointee_key)
                }) =>
                {
                    let pointee_key = ManagedArrayType::key_of(pointee).unwrap();
                    // script.json 里 `out int` 写成 `int32_t*`：指针指到的类型就是槽的类型。
                    Self::add_candidate(
                        candidates,
                        argument_offset,
                        pointee_key,
                        EvidenceKind::ByRefParameter,
                        evidence,
                        lookup,
                        None,
                        false,
                        false,
                    );
                }
                TypeConstraint::ManagedByRef { ty: None, .. }
                | TypeConstraint::ManagedReference { ty: None, .. }
                | TypeConstraint::NativePointer { pointee: None, .. } => {
                    // 形参类型没解出来。帧地址不可能是托管对象引用，只能是 byref。
                    if let Some(key) = method
                        && key.generic_arguments.len() == 1
                    {
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            key.generic_arguments[0].clone(),
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    } else if let Some(key) = method
                        && let Some(printed) =
                            super::printed_generic_type_keys::PrintedGenericTypeKeys::try_parse(
                                &TypeKey::new("", "", key.name.clone()),
                            )
                        && printed.generic_arguments.len() == 1
                    {
                        // 按地址直接调的实例：方法表的名字里写着实参，键上没有。
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            printed.generic_arguments[0].clone(),
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    } else if let Some(inferred) =
                        Self::infer_frame_by_ref_pointee(call, index, resolver)
                    {
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            inferred,
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    } else if matches!(
                        &parameter_types[index],
                        TypeConstraint::ManagedByRef {
                            erased_reference: true,
                            ..
                        }
                    ) {
                        // 共享泛型引用形参的 out/ref 槽：立 System.Object 标量槽供后续恢复为 `out TValue`。
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            TypeKey::new("mscorlib.dll", "System", "Object"),
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    }
                }
                TypeConstraint::ManagedReference {
                    ty: Some(reference),
                    ..
                } if !Self::is_type_parameter_key(reference)
                    && lookup.is_value_type(reference, None) != Some(true) =>
                {
                    // VAR/CLASS 的 byref 位丢了：形参被收成 `TValue` 而不是 `out TValue`。帧地址仍然只能是 byref。
                    let pointee = Self::infer_frame_by_ref_pointee(call, index, resolver)
                        .unwrap_or_else(|| reference.clone());
                    Self::add_candidate(
                        candidates,
                        argument_offset,
                        pointee,
                        EvidenceKind::ByRefParameter,
                        evidence,
                        lookup,
                        None,
                        false,
                        false,
                    );
                }
                TypeConstraint::ManagedReference {
                    ty: Some(value_reference),
                    ..
                } if !Self::is_type_parameter_key(value_reference)
                    && lookup.is_value_type(value_reference, None) == Some(true) =>
                {
                    // 值类型的 T* 被收成了 `TextState`：帧地址只能是 byref，声明可能被代换带偏，以推断为准。
                    let pointee = Self::infer_frame_by_ref_pointee(call, index, resolver)
                        .unwrap_or_else(|| value_reference.clone());
                    Self::add_candidate(
                        candidates,
                        argument_offset,
                        pointee,
                        EvidenceKind::ByRefParameter,
                        evidence,
                        lookup,
                        None,
                        false,
                        false,
                    );
                }
                TypeConstraint::ManagedReference { ty: Some(open), .. }
                    if Self::is_type_parameter_key(open) =>
                {
                    if let Some(instanced) = Self::closed_by_usage_instance(call, index, lookup) {
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            instanced,
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    } else if let Some(substituted) =
                        Self::substitute_generic_parameter(open, &call.kind)
                            .filter(|substituted| !substituted.name.is_empty())
                    {
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            substituted,
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    } else if let Some(inferred) =
                        Self::infer_frame_by_ref_pointee(call, index, resolver)
                    {
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            inferred,
                            EvidenceKind::ByRefParameter,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    }
                }
                TypeConstraint::ManagedValue { ty: value_type, .. }
                    if !Self::is_primitive(value_type)
                        && !Self::is_type_parameter_key(value_type) =>
                {
                    // 大于 16 字节的聚合按值传：调用方在帧上放一份副本再传地址。
                    if lookup.is_value_type(value_type, None) == Some(true)
                        && lookup
                            .unboxed_instance_size(value_type, None)
                            .is_some_and(|size| size > 16)
                    {
                        Self::add_candidate(
                            candidates,
                            argument_offset,
                            value_type.clone(),
                            EvidenceKind::ByValueArgument,
                            evidence,
                            lookup,
                            None,
                            false,
                            false,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    /// C# `ClosedByUsageInstance` (:2429)。
    ///
    /// NOTE(port): C# 另查 `FactDbSemanticAdapters.IsBareTypeParameter`，Rust 同名实现
    /// 在 `fact_db_semantic_adapters_generic_constraints::SemanticMethodContext`。
    pub(crate) fn closed_by_usage_instance(
        call: &Arc<SemanticExpression>,
        index: usize,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            parameter_types,
            usage_instance,
            ..
        } = &call.kind
        else {
            return None;
        };
        let instance = usage_instance.as_ref()?;
        let closed = lookup
            .method_parameter_types(instance)
            .or_else(|| lookup.method_parameter_types_in_scope(instance))?;
        if closed.len() != parameter_types.len() {
            return None;
        }
        let candidate = match &closed[index] {
            TypeConstraint::ManagedByRef {
                ty: Some(referent), ..
            } => TypeConstraint::ManagedReference {
                ty: Some(referent.clone()),
                evidence: call.evidence.clone(),
            },
            other => other.clone(),
        };
        let key = ManagedArrayType::key_of(&candidate)?;
        if key.name.is_empty()
            || Self::is_type_parameter_key(&key)
            || super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(&key)
        {
            None
        } else {
            Some(key)
        }
    }

    /// C# `DeclaredByRefTypes` (:2445)。空位为 None；签名查不到时整体为 None。
    pub(crate) fn declared_by_ref_types(
        call: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Vec<Option<TypeKey>>> {
        let SemanticExpressionKind::Call {
            method, arguments, ..
        } = &call.kind
        else {
            return None;
        };
        let method = method.as_ref()?;
        let parameters = lookup.method_parameter_types(method)?;
        let mut declared: Vec<Option<TypeKey>> = vec![None; parameters.len().max(arguments.len())];
        for (index, parameter) in parameters.iter().enumerate() {
            if let TypeConstraint::ManagedByRef {
                ty: Some(pointee), ..
            } = parameter
                && !pointee.name.is_empty()
                && !Self::is_type_parameter_key(pointee)
                && !(pointee.namespace.as_ref() == "System" && pointee.name.as_ref() == "Object")
            {
                declared[index] = Some(pointee.clone());
            }
        }
        Some(declared)
    }

    /// C# `DeclaredPointerParameters` (:729)：每一位是不是非托管指针；签名查不到时为空。
    pub(crate) fn declared_pointer_parameters(
        call: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<Vec<bool>> {
        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return None;
        };
        let method = method.as_ref()?;
        let parameters = lookup.method_parameter_types(method)?;
        Some(
            parameters
                .iter()
                .map(Self::is_unmanaged_pointer_constraint)
                .collect(),
        )
    }

    /// C# `IsUnmanagedPointerConstraint` (:652 局部函数)。
    pub(crate) fn is_unmanaged_pointer_constraint(parameter: &TypeConstraint) -> bool {
        matches!(parameter, TypeConstraint::NativePointer { .. })
            || matches!(&parameter, TypeConstraint::ManagedValue { ty, .. } if ty.namespace.as_ref() == "System" && matches!(ty.name.as_ref(), "IntPtr" | "UIntPtr"))
    }

    /// C# `CollectInferredFrameByRefs` (:2472)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_inferred_frame_by_refs(
        call: &Arc<SemanticExpression>,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        candidates: &mut Vec<Candidate>,
        declared: Option<&[Option<TypeKey>]>,
        pointers: Option<&[bool]>,
    ) {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return;
        };
        for index in 0..arguments.len() {
            if pointers.is_some_and(|declared_pointers| {
                declared_pointers.get(index).copied().unwrap_or(false)
            }) {
                continue;
            }
            let Some(argument_offset) = resolver.try_offset(&arguments[index]) else {
                continue;
            };
            let pointee = declared
                .and_then(|declared| declared.get(index))
                .and_then(|declared| declared.clone())
                .or_else(|| Self::infer_frame_by_ref_pointee(call, index, resolver));
            let Some(pointee) = pointee else {
                continue;
            };
            Self::add_candidate(
                candidates,
                argument_offset,
                pointee,
                EvidenceKind::ByRefParameter,
                &call.evidence,
                lookup,
                None,
                false,
                false,
            );
        }
    }

    /// C# `ReturnsTypeParameter` (:2501)。
    pub(crate) fn returns_type_parameter(ty: &TypeConstraint) -> bool {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => {
                Self::is_type_parameter_key(key)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => Self::is_type_parameter_key(key),
            _ => false,
        }
    }

    /// C# `ConstructedReceiverType` (:3451)。
    pub(crate) fn constructed_receiver_type(call: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let SemanticExpressionKind::Call { receiver, .. } = &call.kind else {
            return None;
        };
        let receiver = receiver.as_ref()?;
        match &receiver.ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } if key.is_constructed() => {
                Some(key.clone())
            }
            TypeConstraint::ManagedValue { ty: key, .. } if key.is_constructed() => {
                Some(key.clone())
            }
            _ => None,
        }
    }

    /// C# `ReceiverElementType` (:3650)。
    pub(crate) fn receiver_element_type(call: &Arc<SemanticExpression>) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            method, receiver, ..
        } = &call.kind
        else {
            return None;
        };
        let receiver_type: Option<TypeKey> =
            receiver.as_ref().and_then(|receiver| match &receiver.ty {
                TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
                TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
                _ => None,
            });
        let declaring = method.as_ref().map(|key| &key.declaring_type);
        let constructed = receiver_type
            .filter(|key| key.is_constructed())
            .or_else(|| declaring.filter(|key| key.is_constructed()).cloned());
        match constructed {
            Some(constructed) if constructed.generic_arguments.len() == 1 => {
                let element = &constructed.generic_arguments[0];
                if Self::is_type_parameter_key(element) {
                    None
                } else {
                    Some(element.clone())
                }
            }
            _ => None,
        }
    }

    /// C# `InferFrameByRefPointee` (:3716)。
    pub(crate) fn infer_frame_by_ref_pointee(
        call: &Arc<SemanticExpression>,
        parameter_index: usize,
        resolver: &FrameAddressResolver,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return None;
        };
        let constructed = Self::constructed_type_arguments(&call.kind);
        if constructed.is_empty() {
            return None;
        }
        let mut unused = constructed.clone();
        let mut frame_indices: Vec<usize> = Vec::new();
        for index in 0..arguments.len() {
            if resolver.try_offset(&arguments[index]).is_some() {
                frame_indices.push(index);
                continue;
            }
            if let Some(used) = Self::concrete_argument_type(call, index)
                && let Some(found) = unused
                    .iter()
                    .position(|candidate| TypeKey::same_definition(candidate, &used))
            {
                unused.remove(found);
            }
        }
        if unused.len() == 1 {
            return unused.into_iter().next();
        }
        // 形参个数与构造实参个数相同：第 i 个形参对第 i 个 T。
        if constructed.len() == arguments.len()
            && parameter_index < constructed.len()
            && unused
                .iter()
                .any(|candidate| TypeKey::same_definition(candidate, &constructed[parameter_index]))
        {
            return Some(constructed[parameter_index].clone());
        }
        // 最后一个实参是帧地址：out/ref 写的是最后一个还没被值实参吃掉的 T。
        if parameter_index == arguments.len().saturating_sub(1) && !unused.is_empty() {
            return unused.into_iter().last();
        }
        let rank = frame_indices
            .iter()
            .position(|frame_index| *frame_index == parameter_index)?;
        unused.into_iter().nth(rank)
    }

    /// C# `ConcreteArgumentType` (:3814)。
    pub(crate) fn concrete_argument_type(
        call: &Arc<SemanticExpression>,
        index: usize,
    ) -> Option<TypeKey> {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return None;
        };
        if !parameter_types.is_empty()
            && index < parameter_types.len()
            && let Some(declared) = ManagedArrayType::key_of(&parameter_types[index])
            && !declared.name.is_empty()
            && !Self::is_type_parameter_key(&declared)
        {
            return Some(declared);
        }
        match &arguments[index].ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if !key.name.is_empty() && !Self::is_type_parameter_key(key) =>
            {
                Some(key.clone())
            }
            TypeConstraint::ManagedValue { ty: value, .. }
                if !value.name.is_empty() && !Self::is_type_parameter_key(value) =>
            {
                Some(value.clone())
            }
            _ => None,
        }
    }

    /// C# `WithReceiverArguments` (:3843)。
    pub(crate) fn with_receiver_arguments(
        declaring: &TypeKey,
        receiver: &SemanticExpression,
    ) -> TypeKey {
        if declaring.is_constructed() {
            return declaring.clone();
        }
        match &receiver.ty {
            TypeConstraint::ManagedValue { ty: typed, .. }
                if TypeKey::same_definition(typed, declaring) && typed.is_constructed() =>
            {
                typed.clone()
            }
            TypeConstraint::ManagedByRef {
                ty: Some(typed), ..
            } if TypeKey::same_definition(typed, declaring) && typed.is_constructed() => {
                typed.clone()
            }
            _ => declaring.clone(),
        }
    }

    /// C# `RecordSretReceiver` (:3584)：记下这一格的接收者实参；不一致或已作废（None）就一直作废。
    pub(crate) fn record_sret_receiver(
        record: &mut HashMap<i64, Option<Vec<TypeKey>>>,
        offset: i64,
        arguments: Vec<TypeKey>,
    ) {
        let invalidated = match record.get(&offset) {
            Some(None) => true,
            Some(Some(known)) => *known != arguments,
            None => false,
        };
        record.insert(offset, if invalidated { None } else { Some(arguments) });
    }

    /// C# `BoxedTypeOf` (:3594)。
    pub(crate) fn boxed_type_of(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<TypeKey> {
        let mut current = super::semantic_definitions::SemanticDefinitions::deref(
            &Arc::new(expression.clone()),
            definitions,
        );
        loop {
            let next = match &current.kind {
                SemanticExpressionKind::Unary {
                    operator, operand, ..
                } if operator.as_ref() == "cast" => {
                    super::semantic_definitions::SemanticDefinitions::deref(operand, definitions)
                }
                _ => break,
            };
            current = next;
        }
        if let TypeConstraint::ManagedReference {
            ty: Some(direct), ..
        } = &current.ty
            && !(direct.namespace.as_ref() == "System"
                && matches!(direct.name.as_ref(), "Type" | "RuntimeType"))
        {
            return Some(direct.clone());
        }
        if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
            && (name.starts_with("metadata.type:") || name.starts_with("typeof:"))
        {
            let raw = &name[name.find(':').unwrap() + 1..];
            if let Some(colon) = raw.find(':')
                && colon > 0
                && colon + 1 < raw.len()
            {
                let assembly = &raw[..colon];
                let full_name = &raw[colon + 1..];
                if !full_name.contains('<') {
                    let (namespace, type_name) = match full_name.rfind('.') {
                        Some(dot) if dot > 0 => (
                            full_name[..dot].to_string(),
                            full_name[dot + 1..].to_string(),
                        ),
                        _ => (String::new(), full_name.to_string()),
                    };
                    return Some(TypeKey::new(assembly, namespace, type_name));
                }
            }
        }
        None
    }

    /// C# `CollectFrameCopy` (:2513)。
    pub(crate) fn collect_frame_copy(
        statement: &SemanticStatement,
        resolver: &FrameAddressResolver,
        reaching: &HashMap<i32, SemanticExpression>,
        copies: &mut Vec<FrameCopy>,
        block_id: i32,
        order: i32,
    ) {
        let Some((destination, values, _)) = Self::try_store_access_full(statement, resolver)
        else {
            return;
        };
        if values.is_empty() {
            return;
        }
        // 一条 `stp` / `str q` 写两路时逐颗记一条 FrameCopy（目的位移、宽度见 C# :2528-2535）。
        let mut resolved_pieces: Vec<(i64, i64, i64)> = Vec::new();
        for value in &values {
            let mut resolved = value.clone();
            if let SemanticExpressionKind::Local { id, .. } = &value.kind {
                if let Some(in_block) = reaching.get(id) {
                    resolved = in_block.clone();
                } else if let Some(definition) = resolver.try_definition(*id) {
                    resolved = (**definition).clone();
                }
            }
            if !matches!(&resolved.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
            {
                return;
            }
            let Some((source, load_width)) = Self::try_load_access(&resolved, resolver) else {
                return;
            };
            let mut source_offset: i64 = 0;
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &resolved.kind
                && arguments.len() >= 2
            {
                match SemanticConstants::try_int64(&arguments[1]) {
                    Some(offset) => source_offset = offset,
                    None => return,
                }
            }
            resolved_pieces.push((source, source_offset, load_width as i64));
        }

        // 两路的源偏移相同（`stp q0, q1` 读同一段相邻 16 字节）时目的偏移按 ABI 顺序；
        // 源偏移严格递增时按源偏移差还原目的位移（`ldp`/`stp` 平移链）。
        let increasing = resolved_pieces.len() > 1
            && resolved_pieces.windows(2).all(|pair| pair[1].1 > pair[0].1);
        for index in 0..values.len() {
            let piece = resolved_pieces[index];
            let relative: i64 = if increasing {
                if index == 0 {
                    0
                } else {
                    piece.1 - resolved_pieces[0].1
                }
            } else if index > 0 {
                resolved_pieces[..index].iter().map(|item| item.2).sum()
            } else {
                0
            };
            // 这次写实际只覆盖它自己的宽度：读宽比写宽大时必须按写宽截断。
            let mut width = piece.2.min(Self::stored_width(statement, &values[index]));
            if index + 1 < resolved_pieces.len() {
                let gap = if increasing {
                    resolved_pieces[index + 1].1 - piece.1
                } else {
                    resolved_pieces[index + 1]
                        .2
                        .min(Self::stored_width(statement, &values[index + 1]))
                };
                width = width.min(gap.max(1));
            }
            copies.push(FrameCopy {
                destination: destination + relative,
                source: piece.0,
                width,
                store: statement.clone(),
                block_id,
                order,
            });
        }
    }

    /// C# `CollectValueCopy` (:2614)。
    pub(crate) fn collect_value_copy(
        statement: &SemanticStatement,
        resolver: &FrameAddressResolver,
        reaching: &HashMap<i32, SemanticExpression>,
        copies: &mut Vec<ValueCopy>,
    ) {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound")
            || *access_width <= 0
            || arguments.len() < 2
        {
            return;
        }
        let address_count = if arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
        {
            2
        } else {
            1
        };
        let displacement: i64 = if address_count == 2 {
            SemanticConstants::try_int64(&arguments[arguments.len() - 1]).unwrap_or(0)
        } else {
            0
        };
        let values = &arguments[..arguments.len() - address_count];
        let destination_expr = &arguments[arguments.len() - address_count];
        let TypeConstraint::ManagedValue { ty: dest_ty, .. } = &destination_expr.ty else {
            return;
        };
        if !matches!(destination_expr.kind, SemanticExpressionKind::Local { .. })
            || resolver.try_offset(destination_expr).is_some()
            || values.is_empty()
            || *access_width % values.len() as i32 != 0
        {
            return;
        }
        let width = *access_width / values.len() as i32;
        for (index, value) in values.iter().enumerate() {
            let mut resolved = value.clone();
            if let SemanticExpressionKind::Local { id, .. } = &value.kind {
                if let Some(in_block) = reaching.get(id) {
                    resolved = in_block.clone();
                } else if let Some(definition) = resolver.try_definition(*id) {
                    resolved = (**definition).clone();
                }
            }
            if !matches!(&resolved.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
            {
                return;
            }
            let Some((source, load_width)) = Self::try_load_access(&resolved, resolver) else {
                return;
            };
            copies.push(ValueCopy {
                destination: destination_expr.clone(),
                ty: dest_ty.clone(),
                offset: displacement + index as i64 * width as i64,
                source,
                width: (width as i64).min(load_width as i64),
            });
        }
    }

    /// C# `TypeFramesCopiedIntoValues` (:2673)。
    pub(crate) fn type_frames_copied_into_values(
        candidates: &mut Vec<Candidate>,
        copies: &[ValueCopy],
        lookup: &dyn IInstanceFieldLookup,
    ) {
        let mut groups: IndexMap<(i32, i64), Vec<ValueCopy>> = IndexMap::new();
        for copy in copies {
            let destination_id = match &copy.destination.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => continue,
            };
            groups
                .entry((destination_id, copy.source - copy.offset))
                .or_default()
                .push(copy.clone());
        }
        for (delta_key, group) in &groups {
            let ty = &group[0].ty;
            let Some(size) = lookup.unboxed_instance_size(ty, None) else {
                continue;
            };
            if group
                .iter()
                .any(|copy| !TypeKey::same_definition(&copy.ty, ty))
                || lookup.is_value_type(ty, None) != Some(true)
                || size <= 0
                || !Self::covers(
                    &group
                        .iter()
                        .map(|copy| (copy.offset, copy.offset + copy.width))
                        .collect::<Vec<_>>(),
                    0,
                    size as i64,
                )
            {
                continue;
            }
            Self::add_candidate(
                candidates,
                delta_key.1,
                ty.clone(),
                EvidenceKind::TypedStore,
                &group[0].destination.evidence,
                lookup,
                None,
                false,
                false,
            );
        }
    }

    /// C# `CollectMemcpyCopy` (:2696)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn collect_memcpy_copy(
        statement: &SemanticStatement,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        candidates: &mut Vec<Candidate>,
        copies: &mut Vec<FrameCopy>,
        block_id: i32,
        order: i32,
        returned_storage: &HashSet<i32>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        let Some((dest, src, size, evidence)) = Self::try_memcpy_operands(statement) else {
            return;
        };
        if !(16..=4096).contains(&size) {
            return;
        }
        let destination = resolver.try_offset(&dest);
        let source = resolver.try_offset(&src);
        if destination.is_some() != source.is_some() {
            // 一端是帧槽、另一端是指向值类型 T 的指针：整颗拷进 / 拷出的那一格就是一颗 T。
            let (frame_offset, other_end) = match (destination, &src) {
                (Some(offset), _) => (offset, &src),
                (None, _) => (source.unwrap(), &dest),
            };
            if let Some(pointee) = Self::pointee_value_type(
                other_end,
                lookup,
                context,
                Some(returned_storage),
                Some(definitions),
                Some(size),
            ) && let Some(measured) = lookup.unboxed_instance_size(&pointee, Some(context))
                && Self::sizes_agree(size, measured as i64)
            {
                Self::add_candidate(
                    candidates,
                    frame_offset,
                    pointee,
                    EvidenceKind::ByValueArgument,
                    &evidence,
                    lookup,
                    None,
                    false,
                    false,
                );
            }
            return;
        }
        let (Some(destination), Some(source)) = (destination, source) else {
            return;
        };
        if destination == source {
            return;
        }
        copies.push(FrameCopy {
            destination,
            source,
            width: size,
            store: statement.clone(),
            block_id,
            order,
        });
        if let Some(ty) = Self::type_for_memcpy_size(destination, source, size, candidates) {
            Self::add_candidate(
                candidates,
                destination,
                ty.clone(),
                EvidenceKind::TypedStore,
                &evidence,
                lookup,
                None,
                false,
                false,
            );
            Self::add_candidate(
                candidates,
                source,
                ty,
                EvidenceKind::TypedLoad,
                &evidence,
                lookup,
                None,
                false,
                false,
            );
        }
    }

    /// C# `PointeeValueType` (:2760)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pointee_value_type(
        pointer: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        returned_storage: Option<&HashSet<i32>>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        expected_size: Option<i64>,
    ) -> Option<TypeKey> {
        match &pointer.ty {
            TypeConstraint::ManagedReference {
                ty: Some(reference),
                ..
            } if !reference.name.is_empty()
                && !ManagedArrayType::is_array_key(reference)
                && lookup.is_value_type(reference, Some(context)) == Some(true) =>
            {
                return Some(reference.clone());
            }
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref), ..
            } if !by_ref.name.is_empty()
                && lookup.is_value_type(by_ref, Some(context)) == Some(true) =>
            {
                return Some(by_ref.clone());
            }
            _ => {}
        }
        if let TypeConstraint::ManagedValue { ty: by_value, .. } = &pointer.ty
            && !by_value.name.is_empty()
        {
            // 按值传的大结构体形参 / sret 返回存储：寄存器里是那份拷贝的地址。
            let is_parameter_or_returned = matches!(
                pointer.kind,
                SemanticExpressionKind::Parameter { .. }
            ) || (matches!(&pointer.kind, SemanticExpressionKind::Local { id, .. } if returned_storage.is_some_and(|stored| stored.contains(id))));
            if is_parameter_or_returned
                && lookup.is_value_type(by_value, Some(context)) == Some(true)
            {
                return Some(by_value.clone());
            }
            // 拷贝另一端是一颗已经恢复成值类型变量的局部：局部唯一的定义本身就是一颗 T。
            if let SemanticExpressionKind::Local { id: held, .. } = &pointer.kind
                && let Some(definitions) = definitions
                && let Some(held_definition) = definitions.get(held)
                && let TypeConstraint::ManagedValue {
                    ty: defined_type, ..
                } = &held_definition.ty
                && TypeKey::same_definition(defined_type, by_value)
                && lookup.is_value_type(by_value, Some(context)) == Some(true)
            {
                return Some(by_value.clone());
            }
            // 拷贝另一端写的就是一处值类型字段（存储路径）。
            if matches!(pointer.kind, SemanticExpressionKind::Field { .. })
                && !Self::disabled_field_storage_pointee()
                && lookup.is_value_type(by_value, Some(context)) == Some(true)
            {
                return Some(by_value.clone());
            }
        }

        // 对象或结构体内部字段地址：按元数据布局逐层下钻到对应偏移的值类型字段。
        if let Some(interior_field) = Self::interior_field_pointee(
            pointer,
            lookup,
            context,
            returned_storage,
            definitions,
            expected_size,
        ) {
            return Some(interior_field);
        }

        // `arr + 32` / `ptr.add(32, arr)`：在 T[] 的元素区里整颗搬 sizeof(T) 字节只能是一整格。
        let (array, displacement, variable) = Self::array_term(pointer, definitions)?;
        let element = ManagedArrayType::try_element(&array.ty)?;
        let element_key = ManagedArrayType::key_of(&element)?;
        if element_key.name.is_empty()
            || lookup.is_value_type(&element_key, Some(context)) != Some(true)
        {
            return None;
        }
        let stride = lookup.unboxed_instance_size(&element_key, Some(context))?;
        if stride <= 0 {
            return None;
        }
        let data_offset = super::collection_add_folding::CollectionAddFolding::ARRAY_DATA_OFFSET;
        if variable
            || (displacement >= data_offset && (displacement - data_offset) % stride as i64 == 0)
        {
            Some(element_key)
        } else {
            None
        }
    }

    /// C# `InteriorFieldPointee` (:2837)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn interior_field_pointee(
        pointer: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        returned_storage: Option<&HashSet<i32>>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        expected_size: Option<i64>,
    ) -> Option<TypeKey> {
        let mut owner_expression: Option<SemanticExpression> = None;
        let mut displacement: i64 = 0;
        let mut pending: Vec<SemanticExpression> = vec![pointer.clone()];
        let mut visited: HashSet<i32> = HashSet::new();
        let mut guard = 0;
        while !pending.is_empty() && guard < 16 {
            guard += 1;
            let mut term = pending.pop().unwrap();
            if let SemanticExpressionKind::Local { id, .. } = &term.kind
                && let Some(definitions) = definitions
                && visited.insert(*id)
                && let Some(defined) = definitions.get(id)
                && (matches!(&defined.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "+" | "-"))
                    || matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "ptr.add" | "ptr.subtract"))
                    || matches!(defined.kind, SemanticExpressionKind::Local { .. }))
            {
                term = (**defined).clone();
            }
            match &term.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+" => {
                    pending.push((**left).clone());
                    pending.push((**right).clone());
                    continue;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "-" && SemanticConstants::try_int64(right).is_some() => {
                    displacement -= SemanticConstants::try_int64(right).unwrap();
                    pending.push((**left).clone());
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                    pending.push(arguments[0].clone());
                    pending.push(arguments[1].clone());
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.subtract"
                    && arguments.len() == 2
                    && SemanticConstants::try_int64(&arguments[1]).is_some() =>
                {
                    displacement -= SemanticConstants::try_int64(&arguments[1]).unwrap();
                    pending.push(arguments[0].clone());
                    continue;
                }
                _ => {}
            }
            if let Some(constant) = SemanticConstants::try_int64(&term) {
                displacement += constant;
            } else if owner_expression.is_none() {
                owner_expression = Some(term);
            } else {
                return None;
            }
        }
        let owner_expression = owner_expression?;
        if !pending.is_empty() || displacement < 0 {
            return None;
        }
        // 值类型 owner 必须是形参、字段、返回存储局部，或定义本身就是值类型的局部（见 C# :2910-2917）。
        let owner_local_id = match &owner_expression.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        };
        let owner_is_value_owner = matches!(
            owner_expression.kind,
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Field { .. }
        ) || owner_local_id.is_some_and(|id| {
            returned_storage.is_some_and(|stored| stored.contains(&id))
                || definitions.is_some_and(|definitions| {
                    definitions.get(&id).is_some_and(|definition| {
                        matches!(definition.ty, TypeConstraint::ManagedValue { .. })
                    })
                })
        });
        let owner_type: Option<TypeKey> = match &owner_expression.ty {
            TypeConstraint::ManagedReference {
                ty: Some(ref_type), ..
            } if !ref_type.name.is_empty() && !ManagedArrayType::is_array_key(ref_type) => {
                Some(ref_type.clone())
            }
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref_type),
                ..
            } if !by_ref_type.name.is_empty() => Some(by_ref_type.clone()),
            TypeConstraint::ManagedValue { ty: val_type, .. }
                if !val_type.name.is_empty()
                    && owner_is_value_owner
                    && lookup.is_value_type(val_type, Some(context)) == Some(true) =>
            {
                Some(val_type.clone())
            }
            _ => None,
        };
        let mut current_owner = owner_type?;
        let mut remaining = displacement;
        for _depth in 0..6 {
            if let Some(binding) =
                lookup.find_instance_field(&current_owner, remaining, Some(context))
                && let TypeConstraint::ManagedValue { ty: field_type, .. } = &binding.ty
                && !field_type.name.is_empty()
                && lookup.is_value_type(field_type, Some(context)) == Some(true)
            {
                let Some(wanted) = expected_size else {
                    return Some(field_type.clone());
                };
                if let Some(measured) = lookup.unboxed_instance_size(field_type, Some(context)) {
                    let measured = measured as i64;
                    if Self::sizes_agree(wanted, measured) {
                        return Some(field_type.clone());
                    }
                    if measured > wanted {
                        current_owner = field_type.clone();
                        remaining = 0;
                        continue;
                    }
                }
            }
            if let Some((binding, start)) =
                lookup.find_enclosing_value_field(&current_owner, remaining, Some(context))
                && let TypeConstraint::ManagedValue {
                    ty: enclosing_type, ..
                } = &binding.ty
                && !enclosing_type.name.is_empty()
                && remaining >= start
                && lookup.is_value_type(enclosing_type, Some(context)) == Some(true)
            {
                if let Some(wanted_size) = expected_size
                    && remaining == start
                    && lookup
                        .unboxed_instance_size(enclosing_type, Some(context))
                        .is_some_and(|size| Self::sizes_agree(wanted_size, size as i64))
                {
                    return Some(enclosing_type.clone());
                }
                current_owner = enclosing_type.clone();
                remaining -= start;
                continue;
            }
            break;
        }
        None
    }

    /// C# `ArrayTerm` (:2986)。
    pub(crate) fn array_term(
        pointer: &SemanticExpression,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Option<(SemanticExpression, i64, bool)> {
        let mut array: Option<SemanticExpression> = None;
        let mut displacement: i64 = 0;
        let mut variable = false;
        let mut pending: Vec<SemanticExpression> = vec![pointer.clone()];
        let mut guard = 0;
        while !pending.is_empty() && guard < 16 {
            guard += 1;
            let mut term = pending.pop().unwrap();
            if let SemanticExpressionKind::Local { id, .. } = &term.kind
                && let Some(definitions) = definitions
                && let Some(defined) = definitions.get(id)
                && (matches!(&defined.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "+")
                    || matches!(&defined.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "ptr.add"))
            {
                term = (**defined).clone();
            }
            match &term.kind {
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "+" => {
                    pending.push((**left).clone());
                    pending.push((**right).clone());
                    continue;
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if operator.as_ref() == "-" && SemanticConstants::try_int64(right).is_some() => {
                    displacement -= SemanticConstants::try_int64(right).unwrap();
                    pending.push((**left).clone());
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.add" && arguments.len() == 2 => {
                    pending.push(arguments[0].clone());
                    pending.push(arguments[1].clone());
                    continue;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "ptr.subtract"
                    && arguments.len() == 2
                    && SemanticConstants::try_int64(&arguments[1]).is_some() =>
                {
                    displacement -= SemanticConstants::try_int64(&arguments[1]).unwrap();
                    pending.push(arguments[0].clone());
                    continue;
                }
                _ => {}
            }
            if let Some(constant) = SemanticConstants::try_int64(&term) {
                displacement += constant;
            } else if ManagedArrayType::is_array(&term.ty) {
                if array.is_some() {
                    return None;
                }
                array = Some(term);
            } else if matches!(
                term.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            ) {
                variable = true;
            } else {
                return None;
            }
        }
        if array.is_none() || !pending.is_empty() {
            return None;
        }
        Some((array.unwrap(), displacement, variable))
    }

    /// C# `TypeForMemcpySize` (:3055)。
    pub(crate) fn type_for_memcpy_size(
        destination: i64,
        source: i64,
        size: i64,
        candidates: &[Candidate],
    ) -> Option<TypeKey> {
        for candidate in candidates {
            if (candidate.start == destination || candidate.start == source)
                && Self::sizes_agree(size, candidate.size)
            {
                return Some(candidate.ty.clone());
            }
        }
        None
    }

    /// C# `ReturnedStorageLocals` (:3070)。
    pub(crate) fn returned_storage_locals(method: &SemanticMethod) -> HashSet<i32> {
        let mut locals: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Return {
                value: Some(value), ..
            } = &statement.kind
            else {
                continue;
            };
            let returned_id: Option<i32> = match &value.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(value.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    Some(*id)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.compound" | "load.unknown")
                    && arguments.len() == 1
                    && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
                    && matches!(arguments[0].ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    match &arguments[0].kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    }
                }
                _ => None,
            };
            if let Some(id) = returned_id {
                locals.insert(id);
            }
        }
        locals
    }

    /// C# `ReachingReturnTypes` (:3159)。键为 `copies` 中的下标（见 `FrameCopy` 的 NOTE）。
    pub(crate) fn reaching_return_types(
        method: &SemanticMethod,
        copies: &[FrameCopy],
        structure_returns: &IndexMap<usize, StructureReturnSite>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> HashMap<usize, TypeKey> {
        let mut result: HashMap<usize, TypeKey> = HashMap::new();
        if copies.is_empty() || structure_returns.is_empty() {
            return result;
        }
        // (order, start, end, type)
        let mut writes: HashMap<i32, Vec<(i32, i64, i64, TypeKey)>> = HashMap::new();
        for block in &method.blocks {
            for (order, statement) in block.statements.iter().enumerate() {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(&expression.kind, SemanticExpressionKind::Call { .. })
                        && let Some(site) = structure_returns.get(&Self::call_key(&expression))
                        && let Some(size) = lookup.unboxed_instance_size(&site.ty, None)
                        && size > 0
                    {
                        writes.entry(block.id).or_default().push((
                            order as i32,
                            site.offset,
                            site.offset + size as i64,
                            site.ty.clone(),
                        ));
                    }
                }
            }
        }
        let all: Vec<(i32, i64, i64, TypeKey)> = writes.values().flatten().cloned().collect();
        if !all.iter().any(|write| {
            all.iter()
                .any(|other| other.1 == write.1 && !Self::same_type(&other.3, &write.3))
        }) {
            return result;
        }
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            let mut successors = SemanticReachability::successors(block);
            for successor in block.exception_successors.iter() {
                if !successors.contains(successor) {
                    successors.push(*successor);
                }
            }
            for successor in successors {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }
        for (copy_index, copy) in copies.iter().enumerate() {
            let mut block_id = copy.block_id;
            let mut before = copy.order;
            let mut visited: HashSet<i32> = HashSet::new();
            let mut depth = 0;
            while depth < 16 && visited.insert(block_id) {
                depth += 1;
                let reaching = writes.get(&block_id).and_then(|list| {
                    list.iter()
                        .filter(|write| {
                            write.0 < before
                                && write.1 <= copy.source
                                && copy.source + copy.width <= write.2
                        })
                        .max_by_key(|write| write.0)
                        .map(|write| write.3.clone())
                });
                if let Some(ty) = reaching {
                    result.insert(copy_index, ty);
                    break;
                }
                match predecessors.get(&block_id) {
                    Some(from) if from.len() == 1 => {
                        block_id = from[0];
                        before = i32::MAX;
                    }
                    _ => break,
                }
            }
        }
        result
    }

    /// C# `PropagateTypesAlongCopies` (:3245)。
    pub(crate) fn propagate_types_along_copies(
        candidates: &mut Vec<Candidate>,
        copies: &[FrameCopy],
        reaching_returns: Option<&HashMap<usize, TypeKey>>,
    ) {
        if copies.is_empty() {
            return;
        }
        // 沿整颗拷贝链求传递闭包：单跳只传一层，链首槽就会丢型。
        for _round in 0..16 {
            let mut added: Vec<Candidate> = Vec::new();
            let snapshot = candidates.clone();
            for candidate in &snapshot {
                for from_source in [true, false] {
                    let pieces: Vec<usize> = copies
                        .iter()
                        .enumerate()
                        .filter(|(copy_index, copy)| {
                            let anchor = if from_source {
                                copy.source
                            } else {
                                copy.destination
                            };
                            let in_range = anchor >= candidate.start
                                && (anchor + copy.width <= candidate.start + candidate.size
                                    || (anchor == candidate.start
                                        && Self::sizes_agree(copy.width, candidate.size)));
                            let reaching_ok = !from_source
                                || reaching_returns.is_none_or(|reaching| {
                                    reaching.get(copy_index).is_none_or(|reached| {
                                        Self::same_type(reached, &candidate.ty)
                                    })
                                });
                            in_range && reaching_ok
                        })
                        .map(|(copy_index, _)| copy_index)
                        .collect();
                    if pieces.is_empty() {
                        continue;
                    }
                    let mut deltas: Vec<i64> = Vec::new();
                    for copy_index in &pieces {
                        let delta = copies[*copy_index].destination - copies[*copy_index].source;
                        if !deltas.contains(&delta) {
                            deltas.push(delta);
                        }
                    }
                    for delta in deltas {
                        let covered: Vec<(i64, i64)> = pieces
                            .iter()
                            .map(|copy_index| &copies[*copy_index])
                            .filter(|copy| copy.destination - copy.source == delta)
                            .map(|copy| {
                                if from_source {
                                    (copy.source, copy.source + copy.width)
                                } else {
                                    (copy.destination, copy.destination + copy.width)
                                }
                            })
                            .collect();
                        // 基元/标量没有结构体尾部填充：必须严格盖满（CoversExactly）。
                        let full = if Self::is_primitive(&candidate.ty) {
                            Self::covers_exactly(
                                &covered,
                                candidate.start,
                                candidate.start + candidate.size,
                            )
                        } else {
                            Self::covers(
                                &covered,
                                candidate.start,
                                candidate.start + candidate.size,
                            )
                        };
                        if !full {
                            continue;
                        }
                        let target = if from_source {
                            candidate.start + delta
                        } else {
                            candidate.start - delta
                        };
                        if candidates.iter().chain(added.iter()).any(|existing| {
                            existing.start == target
                                && existing.size == candidate.size
                                && Self::same_type(&existing.ty, &candidate.ty)
                        }) {
                            continue;
                        }
                        added.push(Candidate {
                            start: target,
                            ty: candidate.ty.clone(),
                            size: candidate.size,
                            kind: EvidenceKind::TypedStore,
                            evidence: candidate.evidence.clone(),
                            defines: false,
                            pointer: false,
                        });
                    }
                }
            }
            if added.is_empty() {
                break;
            }
            candidates.extend(added);
        }
    }

    /// C# `WholeSlotCopies` (:3325)：键 `(BlockId, Order)`（见 `FrameCopy` 的 NOTE）。
    pub(crate) fn whole_slot_copies(
        slots: &[Slot],
        copies: &[FrameCopy],
    ) -> HashMap<(i32, i32), Option<SemanticStatement>> {
        let mut result: HashMap<(i32, i32), Option<SemanticStatement>> = HashMap::new();
        for (destination_index, destination) in slots.iter().enumerate() {
            if destination.is_scalar || destination.versioned {
                continue;
            }
            let pieces: Vec<FrameCopy> = copies
                .iter()
                .filter(|copy| {
                    copy.destination >= destination.start
                        && (copy.destination + copy.width <= destination.end()
                            || (copy.destination == destination.start
                                && Self::sizes_agree(copy.width, destination.size)))
                        && copy.source
                            >= destination.start
                                - (copy.destination - copy.source).abs()
                                - destination.size
                        && copy.source + copy.width
                            <= destination.end()
                                + (copy.destination - copy.source).abs()
                                + destination.size
                                + 8
                })
                .filter(|copy| !Self::is_fieldwise_reuse(copy, slots))
                .cloned()
                .collect();
            let mut groups: IndexMap<(i32, i64), Vec<FrameCopy>> = IndexMap::new();
            for piece in pieces {
                groups
                    .entry((piece.block_id, piece.destination - piece.source))
                    .or_default()
                    .push(piece);
            }
            for (group_key, mut group) in groups {
                let delta = group_key.1;
                let Some(source) = slots
                    .iter()
                    .enumerate()
                    .find(|(slot_index, slot)| {
                        *slot_index != destination_index
                            && slot.start == destination.start - delta
                            && !slot.is_scalar
                            && Self::same_type(&slot.ty, &destination.ty)
                            && slot.size == destination.size
                    })
                    .map(|(_, slot)| slot)
                else {
                    continue;
                };
                group.sort_by_key(|copy| copy.order);
                let mut run: Vec<FrameCopy> = Vec::new();
                for piece in group {
                    if run.iter().any(|existing| {
                        existing.destination < piece.destination + piece.width
                            && piece.destination < existing.destination + existing.width
                    }) {
                        Self::flush_whole_slot_run(&mut result, &mut run, destination, source);
                    }
                    run.push(piece.clone());
                    let covered: Vec<(i64, i64)> = run
                        .iter()
                        .map(|copy| (copy.destination, copy.destination + copy.width))
                        .collect();
                    if Self::covers_exactly(&covered, destination.start, destination.end()) {
                        Self::flush_whole_slot_run(&mut result, &mut run, destination, source);
                    }
                }
                Self::flush_whole_slot_run(&mut result, &mut run, destination, source);
            }
        }
        result
    }

    fn flush_whole_slot_run(
        result: &mut HashMap<(i32, i32), Option<SemanticStatement>>,
        run: &mut Vec<FrameCopy>,
        destination: &Slot,
        source: &Slot,
    ) {
        if !run.is_empty() {
            let covered: Vec<(i64, i64)> = run
                .iter()
                .map(|copy| (copy.destination, copy.destination + copy.width))
                .collect();
            if Self::covers(&covered, destination.start, destination.end()) {
                let first = &run[0];
                let first_key = (first.block_id, first.order);
                result.insert(
                    first_key,
                    Some(SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(destination.local.clone()),
                            value: Arc::new(source.local.clone()),
                        },
                        first.store.evidence.clone(),
                    )),
                );
                // 同一条 `stp` 的两路共用一条语句：已换成赋值，不再按多余片段抹掉。
                let mut extras: Vec<(i32, i32)> = Vec::new();
                for copy in &run[1..] {
                    let key = (copy.block_id, copy.order);
                    if key != first_key && !extras.contains(&key) {
                        extras.push(key);
                    }
                }
                for key in extras {
                    result.insert(key, None);
                }
            }
        }
        run.clear();
    }

    /// C# `IsFieldwiseReuse` (:3406)。
    pub(crate) fn is_fieldwise_reuse(copy: &FrameCopy, slots: &[Slot]) -> bool {
        slots.iter().any(|slot| {
            slot.start < copy.destination + copy.width
                && copy.destination < slot.end()
                && (slot.is_scalar || slot.versioned)
        })
    }

    /// C# `CoversExactly` (:3415)。
    pub(crate) fn covers_exactly(ranges: &[(i64, i64)], start: i64, end: i64) -> bool {
        let mut sorted: Vec<(i64, i64)> = ranges.to_vec();
        sorted.sort_by_key(|range| range.0);
        let mut cursor = start;
        for range in sorted {
            if range.0 > cursor {
                return false;
            }
            cursor = cursor.max(range.1);
        }
        cursor >= end
    }

    /// C# `Covers` (:3435)：差不到 8 字节的结构体对齐尾巴也算盖住。
    pub(crate) fn covers(ranges: &[(i64, i64)], start: i64, end: i64) -> bool {
        let mut sorted: Vec<(i64, i64)> = ranges.to_vec();
        sorted.sort_by_key(|range| range.0);
        let mut cursor = start;
        for range in sorted {
            if range.0 > cursor {
                return false;
            }
            cursor = cursor.max(range.1);
        }
        cursor >= end || (cursor > start && end - cursor < 8)
    }

    /// C# `RefineSharedInstantiations` (:3464)。
    ///
    /// NOTE(port): 沿用本文件已落地的 `is_shared_form`/`concretizes` 近似式
    /// （精确式仍待 `RefineSharedArgumentsWithin` 一并补齐，见两处函数头注）；
    /// C# 以 `lookup` 为空时 `IsValueType` 恒缺席，本实现同。
    pub(crate) fn refine_shared_instantiations(
        candidates: Vec<Candidate>,
        sret_receiver_arguments: &HashMap<i64, Option<Vec<TypeKey>>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Vec<Candidate> {
        if sret_receiver_arguments.is_empty() {
            return candidates;
        }
        fn with_arguments(ty: &TypeKey, arguments: &[TypeKey]) -> TypeKey {
            TypeKey::with_generic_arguments(
                ty.assembly.clone(),
                ty.namespace.clone(),
                ty.name.clone(),
                Arc::from(arguments.to_vec()),
            )
        }
        let mut refined: Vec<Candidate> = Vec::with_capacity(candidates.len());
        for candidate in candidates {
            if let Some(Some(arguments)) = sret_receiver_arguments.get(&candidate.start)
                && Self::is_shared_form(&candidate.ty, lookup)
                && Self::concretizes(arguments, &candidate.ty.generic_arguments, lookup)
            {
                refined.push(Candidate {
                    ty: with_arguments(&candidate.ty, arguments),
                    ..candidate
                });
                continue;
            }
            refined.push(candidate);
        }
        // 编译器把枚举器从 sret 缓冲拷到循环用的另一格：同定义只出现过一种闭合实参时别处共享形也换成它。
        let proven: Vec<TypeKey> = refined
            .iter()
            .filter(|candidate| {
                candidate.kind == EvidenceKind::StructureReturn
                    && sret_receiver_arguments.contains_key(&candidate.start)
                    && candidate.ty.is_constructed()
                    && !Self::is_shared_form(&candidate.ty, lookup)
            })
            .map(|candidate| candidate.ty.clone())
            .collect();
        let unproven: Vec<TypeKey> = refined
            .iter()
            .filter(|candidate| {
                candidate.kind == EvidenceKind::StructureReturn
                    && Self::is_shared_form(&candidate.ty, lookup)
            })
            .map(|candidate| candidate.ty.clone())
            .collect();
        let closed_returns: Vec<TypeKey> = refined
            .iter()
            .filter(|candidate| {
                candidate.kind == EvidenceKind::StructureReturn
                    && candidate.ty.is_constructed()
                    && !Self::is_shared_form(&candidate.ty, lookup)
            })
            .map(|candidate| candidate.ty.clone())
            .collect();
        for index in 0..refined.len() {
            if proven.is_empty() {
                break;
            }
            let candidate = refined[index].clone();
            if !Self::is_shared_form(&candidate.ty, lookup) {
                continue;
            }
            let matches: Vec<Vec<TypeKey>> = proven
                .iter()
                .filter(|ty| {
                    Self::concretizes(
                        &ty.generic_arguments,
                        &candidate.ty.generic_arguments,
                        lookup,
                    ) && TypeKey::same_definition(ty, &candidate.ty)
                })
                .map(|ty| ty.generic_arguments.to_vec())
                .collect();
            if !matches.is_empty()
                && matches.iter().all(|arguments| *arguments == matches[0])
                && !closed_returns.iter().any(|ty| {
                    ty.generic_arguments.len() == candidate.ty.generic_arguments.len()
                        && TypeKey::same_definition(ty, &candidate.ty)
                        && ty.generic_arguments.as_ref() != matches[0].as_slice()
                })
                && !unproven
                    .iter()
                    .any(|ty| TypeKey::same_definition(ty, &candidate.ty))
            {
                refined[index] = Candidate {
                    ty: with_arguments(&candidate.ty, &matches[0].clone()),
                    ..candidate
                };
            }
        }
        // 出现过两种闭合实例（同一循环格共用）时：循环格留共享形，sret 那几格退回共享形。
        let proven_at: Vec<Candidate> = refined
            .iter()
            .filter(|candidate| {
                candidate.kind == EvidenceKind::StructureReturn
                    && sret_receiver_arguments.contains_key(&candidate.start)
                    && candidate.ty.is_constructed()
                    && !Self::is_shared_form(&candidate.ty, lookup)
            })
            .cloned()
            .collect();
        for index in 0..refined.len() {
            let candidate = refined[index].clone();
            // 值类型实参没有共享形可退（各有各的代码与布局）。
            if !sret_receiver_arguments.contains_key(&candidate.start)
                || !candidate.ty.is_constructed()
                || Self::is_shared_form(&candidate.ty, lookup)
                || candidate.ty.generic_arguments.iter().any(|argument| {
                    lookup.is_some_and(|lookup| lookup.is_value_type(argument, None) == Some(true))
                })
            {
                continue;
            }
            let rivals: Vec<TypeKey> = proven_at
                .iter()
                .filter(|other| {
                    other.start != candidate.start
                        && other.ty.generic_arguments.len() == candidate.ty.generic_arguments.len()
                        && TypeKey::same_definition(&other.ty, &candidate.ty)
                })
                .map(|other| other.ty.clone())
                .collect();
            let shared_copy = refined.iter().find(|other| {
                !sret_receiver_arguments.contains_key(&other.start)
                    && Self::is_shared_form(&other.ty, lookup)
                    && other.ty.generic_arguments.len() == candidate.ty.generic_arguments.len()
                    && TypeKey::same_definition(&other.ty, &candidate.ty)
            });
            if let Some(shared_copy) = shared_copy
                && rivals
                    .iter()
                    .any(|ty| ty.generic_arguments != candidate.ty.generic_arguments)
            {
                let shared_arguments = shared_copy.ty.generic_arguments.to_vec();
                refined[index] = Candidate {
                    ty: with_arguments(&candidate.ty, &shared_arguments),
                    ..candidate
                };
            }
        }
        refined
    }

    /// C# `PointerEscapedOffsets` (:508)。
    pub(crate) fn pointer_escaped_offsets(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Vec<i64> {
        let mut escaped: Vec<i64> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        if super::frame_byte_intervals::FrameByteIntervals::call_may_retain_frame_pointer(
                            &expression,
                            Some(lookup),
                        ) {
                            if let Some(receiver) = receiver
                                && let Some(receiver_offset) = resolver.try_offset(receiver)
                            {
                                escaped.push(receiver_offset);
                            }
                            for argument in arguments.iter() {
                                if let Some(argument_offset) = resolver.try_offset(argument) {
                                    escaped.push(argument_offset);
                                }
                            }
                            continue;
                        }
                        let pointers = Self::declared_pointer_parameters(&expression, lookup);
                        for index in 0..arguments.len() {
                            // 元数据签名存在时以元数据为准；仅在元数据缺失时回退到调用自身的 ParameterTypes。
                            let is_pointer = match &pointers {
                                Some(pointers) => pointers.get(index).copied().unwrap_or(false),
                                None => {
                                    !parameter_types.is_empty()
                                        && index < parameter_types.len()
                                        && Self::is_unmanaged_pointer_constraint(
                                            &parameter_types[index],
                                        )
                                }
                            };
                            if is_pointer
                                && let Some(offset) = resolver.try_offset(&arguments[index])
                            {
                                escaped.push(offset);
                            }
                        }
                    }
                    SemanticExpressionKind::NewObject {
                        arguments,
                        parameter_types,
                        ..
                    } => {
                        if super::frame_byte_intervals::FrameByteIntervals::new_object_may_retain_frame_pointer(
                            &expression,
                            Some(lookup),
                        ) {
                            for argument in arguments.iter() {
                                if let Some(argument_offset) = resolver.try_offset(argument) {
                                    escaped.push(argument_offset);
                                }
                            }
                            continue;
                        }
                        if !parameter_types.is_empty() {
                            let count = parameter_types.len().min(arguments.len());
                            for index in 0..count {
                                if Self::is_unmanaged_pointer_constraint(&parameter_types[index])
                                    && let Some(offset) = resolver.try_offset(&arguments[index])
                                {
                                    escaped.push(offset);
                                }
                            }
                        }
                    }
                    SemanticExpressionKind::AddressOf { target } => {
                        if let Some(address_offset) = resolver.try_offset(target) {
                            escaped.push(address_offset);
                        }
                    }
                    _ => {}
                }
            }
        }

        // 传递性指针表逃逸：若帧槽地址 &slotA 被存入另一帧槽，且该指针表逃逸给调用/取址，则被指向的 &slotA 同样已逃逸。
        let mut pointer_table: Vec<(i64, i64)> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let Some((cell_base, stored_values, _)) =
                Self::try_store_access_full(statement, resolver)
            {
                for (index, stored_value) in stored_values.iter().enumerate() {
                    if let Some(pointee_offset) = resolver.try_offset(stored_value) {
                        pointer_table.push((cell_base + index as i64 * 8, pointee_offset));
                    }
                }
            }
        }
        if !pointer_table.is_empty() {
            // 同时收集传给未知调用（call.unknown / call.indirect）的指针表基址。
            for statement in method
                .blocks
                .iter()
                .flat_map(|block| block.statements.iter())
            {
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                        && matches!(name.as_ref(), "call.unknown" | "call.indirect")
                    {
                        for argument in arguments.iter() {
                            if let Some(argument_offset) = resolver.try_offset(argument)
                                && pointer_table.iter().any(|(cell_offset, _)| {
                                    *cell_offset >= argument_offset
                                        && *cell_offset < argument_offset + 128
                                })
                            {
                                escaped.push(argument_offset);
                            }
                        }
                    }
                }
            }
            if !escaped.is_empty() {
                let mut seen: HashSet<i64> = escaped.iter().copied().collect();
                let mut queue: VecDeque<i64> = seen.iter().copied().collect();
                while let Some(table_base) = queue.pop_front() {
                    for (cell_offset, pointee_offset) in &pointer_table {
                        if *cell_offset >= table_base
                            && *cell_offset < table_base + 128
                            && seen.insert(*pointee_offset)
                        {
                            escaped.push(*pointee_offset);
                            queue.push_back(*pointee_offset);
                        }
                    }
                }
            }
        }
        escaped
    }

    /// C# `NarrowScalarsUnderWrittenWideLoad` (:661)。
    pub(crate) fn narrow_scalars_under_written_wide_load(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        slots: &[Slot],
    ) -> HashSet<i32> {
        let narrow_scalars: Vec<&Slot> = slots
            .iter()
            .filter(|slot| slot.is_scalar && matches!(slot.size, 1 | 2 | 4))
            .collect();
        if narrow_scalars.is_empty() {
            return HashSet::new();
        }
        let mut non_zero_stores: Vec<(i64, i64)> = Vec::new();
        let mut wide_loads: Vec<(i64, i32)> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind
                && let Some((store_offset, values, _)) =
                    Self::try_store_access_full(statement, resolver)
                && !values.is_empty()
            {
                let lane_bytes = if *access_width > 0 {
                    *access_width / values.len() as i32
                } else {
                    0
                };
                let mut cursor = store_offset;
                for value in &values {
                    let bytes = if lane_bytes > 0 {
                        lane_bytes as i64
                    } else {
                        Self::stored_width(statement, value)
                    };
                    if !matches!(value.kind, SemanticExpressionKind::Unknown { .. })
                        && !Self::is_zero_placeholder(value)
                    {
                        non_zero_stores.push((cursor, cursor + bytes));
                    }
                    cursor += bytes;
                }
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.unknown")
                    && let Some((load_offset, width)) = Self::try_load_access(&expression, resolver)
                    && width > 1
                {
                    wide_loads.push((load_offset, width));
                }
            }
        }
        if non_zero_stores.is_empty() || wide_loads.is_empty() {
            return HashSet::new();
        }
        let mut rejected: HashSet<i32> = HashSet::new();
        for slot in narrow_scalars {
            for (load_offset, width) in &wide_loads {
                if *load_offset == slot.start
                    && (*width as i64) > slot.size
                    && non_zero_stores.iter().any(|written| {
                        written.0 < load_offset + *width as i64 && written.1 > slot.end()
                    })
                {
                    if let SemanticExpressionKind::Local { id, .. } = &slot.local.kind {
                        rejected.insert(*id);
                    }
                    break;
                }
            }
        }
        rejected
    }

    /// C# `AliasedThroughUnresolvedLocals` (:745)。
    pub(crate) fn aliased_through_unresolved_locals(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
    ) -> Vec<i64> {
        let mut dereferenced: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                && arguments.len() >= 2
            {
                let address_arg = if SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                    .is_some()
                    && arguments.len() >= 3
                {
                    &arguments[arguments.len() - 2]
                } else {
                    &arguments[arguments.len() - 1]
                };
                Self::collect_address_base_locals(address_arg, &mut dereferenced);
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && !arguments.is_empty() =>
                    {
                        Self::collect_address_base_locals(&arguments[0], &mut dereferenced);
                    }
                    SemanticExpressionKind::Dereference { pointer } => {
                        Self::collect_address_base_locals(pointer, &mut dereferenced);
                    }
                    _ => {}
                }
            }
        }

        let mut aliased: Vec<i64> = Vec::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                continue;
            };
            if !dereferenced.contains(target_id) {
                continue;
            }
            if let Some(offset) = resolver.try_offset(value)
                && resolver.try_offset(target) != Some(offset)
            {
                aliased.push(offset);
            } else if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "ssa.select" && arguments.len() == 3)
                && resolver.try_offset(target).is_none()
            {
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
                    unreachable!()
                };
                if let Some(true_offset) = resolver.try_offset(&arguments[1]) {
                    aliased.push(true_offset);
                }
                if let Some(false_offset) = resolver.try_offset(&arguments[2]) {
                    aliased.push(false_offset);
                }
            }
        }
        aliased
    }

    fn collect_address_base_locals(
        expression: &SemanticExpression,
        dereferenced: &mut HashSet<i32>,
    ) {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                dereferenced.insert(*id);
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                Self::collect_address_base_locals(left, dereferenced);
                if !matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
                    Self::collect_address_base_locals(right, dereferenced);
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "ptr.subtract" | "arm64.add" | "arm64.sub"
            ) && !arguments.is_empty() =>
            {
                Self::collect_address_base_locals(&arguments[0], dereferenced);
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "cast"
                    | "sign_extend"
                    | "zero_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
            ) =>
            {
                Self::collect_address_base_locals(operand, dereferenced);
            }
            _ => {}
        }
    }
}

/// 槽的局部编号。C# `slot.Local.Id`（槽的 `Local` 恒为局部表达式，退化值 -1 不会命中真实局部）。
fn slot_local_id(slot: &Slot) -> i32 {
    match &slot.local.kind {
        SemanticExpressionKind::Local { id, .. } => *id,
        _ => -1,
    }
}

/// C# `ComputeEntryStates` 的状态三元组 `(Active, Consumed, Spills)`。
type RewriterState = (IndexMap<i64, Slot>, HashSet<i32>, HashMap<i64, i32>);

/// C# `Rewriter` (FrameVariableRecovery.cs:5740-9540)：按槽改写语句/表达式的主体。
///
/// NOTE(port): 本类已全量移植 (:5740-9533)：ctor 字段、`OutOfBoundsAnchors` (:5947)、
/// 版本激活族 (:6004-6361)、`Run` (:6365)、`SinkAddressCaptures`/`RemoveDeadSlotStores`/
/// `RemoveDeadAddressDefinitions`/`RemoveDeadPieceLoads` (:6486-6931)、拷贝消费与入口状态
/// (:6937-7276)、`DeclareSlots`/`TryLaneNeighbourSlot`/`SlotOfLocal`/`SlotAt` (:7279-7469)、
/// 零填充族 (:7475-8157)、`RewriteStatement` (:8159)、`TiledByValueLeaves` (:8480)、
/// `RewriteGeneric` (:8596)、指针成对族 (:8676-8865)、`RewriteExpression` (:8867)、
/// `RewriteIntrinsic`/`RewriteNewObject`/`BindScalarCallArguments`/`RewriteBinary` (:9043-9098)、
/// `ZeroedSlots`/`CoveredScalarSlots`/`LaneSlots`/`SplitLaneStore`/`FrameLaneStore` (:9156-9313)、
/// `RewriteCallParts`/`LeadingFieldArguments`/`ByRefParameterTypes` (:9315-9470)、
/// `RewriteNewArray`/`RewriteElement`/`RewriteLambda`/`RewriteArguments` (:9472-9532)。
/// `StoredIntoScalar` (:9106) 在 `FrameVariableRecovery::stored_into_scalar`；
/// `WritesWholeSlot`/`TryWholeStoredValue`/`SameStoredValue`/`IsFieldOf` 等外层静态
/// (:4819-4949) 落在本 impl 底部。调用键以 Arc 分配地址（`call_key`）为键，与
/// `structure_returns` landed 形态一致；`lookup` 不入字段——C# 的 `Lookup` 属性对应位
/// 在 `rewrite_defined_slots`/`run` 处以同名参数透传。余 NOTE(port) 近似（就地标注）：
/// 引用相等集（`_addressCaptures`/`_droppedZeroStores`、各处 `ReferenceEquals` 改写检测）
/// 以结构相等近似；`FieldStart` 静态字段分支在 `&dyn IInstanceFieldLookup` 形下恒 None；
/// `RewriteIntrinsic` 的 `Operation` 在 Rust IR 无字段，仅 `call.` 前缀触发 scalar 绑定；
/// `TiledByValueLeaves` 用本地带路径区间拆分代替 `AccessPathResolver`（`Arc<dyn …>` 构造面）；
/// `resolver` 克隆存字段（手写 `Clone`，改写期间不回写）。
pub(crate) struct FrameRewriter {
    method: SemanticMethod,
    /// NOTE(port): C# `Rewriter` 构造参数 `resolver` 在 Rust 侧克隆一份存字段
    /// （`FrameAddressResolver` 手写 `Clone`）；`lookup` 按既定约定不入字段，透传参数。
    resolver: FrameAddressResolver,
    slots: Vec<Slot>,
    static_slots: Vec<Slot>,
    versioned_slots: Vec<Slot>,
    structure_returns: IndexMap<usize, StructureReturnSite>,
    whole_slot_copies: HashMap<(i32, i32), Option<SemanticStatement>>,
    structure_return_offsets: HashSet<i64>,
    vector_stored_starts: HashSet<i64>,
    multi_lane_loaded_starts: HashSet<i64>,
    return_locals: IndexMap<usize, Slot>,
    merged_versions: HashMap<i32, Slot>,
    folded: i32,
    /// C# `_active`：走到当前语句时各复用缓冲上生效的那一版（按起点）。
    active: IndexMap<i64, Slot>,
    /// C# `_consumed`：已整颗搬走的 sret 临时缓冲（槽局部编号）。
    consumed: HashSet<i32>,
    /// C# `_spills`：帧格上溢出的"某颗槽的地址"（帧偏移 → 槽局部编号）。
    spills: HashMap<i64, i32>,
    /// C# `_wholeAssigned`。
    whole_assigned: HashSet<i32>,
    /// C# `_writtenSlots`：按块顺序走到当前语句时已写过（非清零）的槽。
    written_slots: HashSet<i32>,
    /// C# `_droppedZeroStores`（引用相等集）：Rust 近似为语句结构相等集。
    dropped_zero_stores: HashSet<SemanticStatement>,
    /// C# `_addressCaptures`（引用相等集）：Rust 近似为语句结构相等集。
    address_captures: HashSet<SemanticStatement>,
    /// C# `_pairOrigins`。
    pair_origins: HashMap<i32, i64>,
    /// C# `_mixedPairOrigins`。
    mixed_pair_origins: HashMap<i32, (i64, SemanticExpression, i64)>,
    /// C# `_blockStatements`：正在改写块的原语句（供 `CompletesSlot` 回望）。
    block_statements: Vec<SemanticStatement>,
    /// C# `_statementIndex`。
    statement_index: i32,
    /// C# `_nextUses`：每块、每语句之后各复用缓冲起点下一次按类型用到的类型。
    next_uses: Option<HashMap<i32, Vec<Option<HashMap<i64, TypeKey>>>>>,
    /// C# `_outOfBoundsAnchors`（懒算）。
    out_of_bounds_anchors: Option<HashSet<i32>>,
    /// C# `_accessRanges`（懒算）。
    access_ranges: Option<Vec<(i64, i64)>>,
    /// C# `_templateIds`（懒算，见 `dedicated_templates`）。
    template_ids: Option<HashSet<i32>>,
}

impl FrameRewriter {
    /// C# `Rewriter` 主构造 (:5740) 的字段初始化段。
    pub(crate) fn new(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        slots: Vec<Slot>,
        structure_returns: IndexMap<usize, StructureReturnSite>,
        whole_slot_copies: HashMap<(i32, i32), Option<SemanticStatement>>,
    ) -> Self {
        let static_slots: Vec<Slot> = slots
            .iter()
            .filter(|slot| !slot.versioned)
            .cloned()
            .collect();
        let versioned_slots: Vec<Slot> = slots
            .iter()
            .filter(|slot| slot.versioned)
            .cloned()
            .collect();
        let structure_return_offsets =
            Self::collect_structure_return_offsets(method, resolver, &structure_returns);
        let vector_stored_starts =
            FrameVariableRecovery::vector_stored_starts(method, resolver, &slots);
        let multi_lane_loaded_starts =
            FrameVariableRecovery::multi_lane_loaded_starts(method, resolver, &slots);
        let return_locals = Self::dedicated_return_locals(method, &slots, &structure_returns);
        Self {
            method: method.clone(),
            resolver: resolver.clone(),
            slots,
            static_slots,
            versioned_slots,
            structure_returns,
            whole_slot_copies,
            structure_return_offsets,
            vector_stored_starts,
            multi_lane_loaded_starts,
            return_locals,
            merged_versions: HashMap::new(),
            folded: 0,
            active: IndexMap::new(),
            consumed: HashSet::new(),
            spills: HashMap::new(),
            whole_assigned: HashSet::new(),
            written_slots: HashSet::new(),
            dropped_zero_stores: HashSet::new(),
            address_captures: HashSet::new(),
            pair_origins: HashMap::new(),
            mixed_pair_origins: HashMap::new(),
            block_statements: Vec::new(),
            statement_index: -1,
            next_uses: None,
            out_of_bounds_anchors: None,
            access_ranges: None,
            template_ids: None,
        }
    }

    /// C# `StructureReturnOffsets` (:5792)。
    pub(crate) fn structure_return_offsets(&self) -> &HashSet<i64> {
        &self.structure_return_offsets
    }

    /// C# `CollectStructureReturnOffsets` (:5871)。
    fn collect_structure_return_offsets(
        method: &SemanticMethod,
        resolver: &FrameAddressResolver,
        structure_returns: &IndexMap<usize, StructureReturnSite>,
    ) -> HashSet<i64> {
        let mut offsets: HashSet<i64> =
            structure_returns.values().map(|site| site.offset).collect();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Call {
                    structure_return: Some(sret),
                    ..
                } = &expression.kind
                    && let Some(offset) = resolver.try_offset(sret)
                {
                    offsets.insert(offset);
                }
            }
        }
        offsets
    }

    /// C# `DedicatedReturnLocals` (:5895)：同一偏移、同一种返回类型、不止一次 sret 时每调用一颗局部。
    /// 调用键以 Arc 分配地址为键（见模块 doc）。
    fn dedicated_return_locals(
        method: &SemanticMethod,
        slots: &[Slot],
        structure_returns: &IndexMap<usize, StructureReturnSite>,
    ) -> IndexMap<usize, Slot> {
        let mut dedicated: IndexMap<usize, Slot> = IndexMap::new();
        let mut next: i32 = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .filter_map(|expression| match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .chain(slots.iter().map(slot_local_id))
            .max()
            .unwrap_or(0)
            + 1;
        let mut groups: IndexMap<i64, Vec<(usize, TypeKey)>> = IndexMap::new();
        for (call_key, site) in structure_returns {
            groups
                .entry(site.offset)
                .or_default()
                .push((*call_key, site.ty.clone()));
        }
        for (offset, calls) in groups {
            if calls.len() < 2
                || calls
                    .iter()
                    .map(|(_, ty)| ty)
                    .collect::<HashSet<&TypeKey>>()
                    .len()
                    != 1
            {
                continue;
            }
            let Some(template) = slots
                .iter()
                .find(|slot| slot.start == offset && !slot.is_scalar && !slot.versioned)
            else {
                continue;
            };
            for (call_key, _) in calls {
                let mut local = template.local.clone();
                if let SemanticExpressionKind::Local { id, .. } = &mut local.kind {
                    *id = next;
                }
                next += 1;
                dedicated.insert(
                    call_key,
                    Slot {
                        start: template.start,
                        size: template.size,
                        ty: template.ty.clone(),
                        local,
                        is_scalar: template.is_scalar,
                        versioned: template.versioned,
                    },
                );
            }
        }
        dedicated
    }

    /// C# `Representative` (:5818)。
    #[allow(dead_code)]
    fn representative(&self, slot: &Slot) -> Slot {
        let mut current = slot.clone();
        while let Some(parent) = self.merged_versions.get(&slot_local_id(&current)) {
            current = parent.clone();
        }
        current
    }

    /// C# `MergeVersions` (:5829)。
    #[allow(dead_code)]
    fn merge_versions(&mut self, left: Slot, right: Slot) -> Option<Slot> {
        let left = self.representative(&left);
        let right = self.representative(&right);
        if slot_local_id(&left) == slot_local_id(&right) {
            return Some(left);
        }
        if left.start != right.start
            || left.size != right.size
            || !FrameVariableRecovery::same_type(&left.ty, &right.ty)
            || !self
                .return_locals
                .values()
                .any(|dedicated| slot_local_id(dedicated) == slot_local_id(&left))
            || !self
                .return_locals
                .values()
                .any(|dedicated| slot_local_id(dedicated) == slot_local_id(&right))
        {
            return None;
        }
        let (keep, drop) = if slot_local_id(&left) <= slot_local_id(&right) {
            (left, right)
        } else {
            (right, left)
        };
        self.merged_versions
            .insert(slot_local_id(&drop), keep.clone());
        if FrameVariableRecovery::trace_frame_enabled() {
            eprintln!(
                "[frame] 汇合处合并 sret 版本 @{}：#{} → #{}",
                keep.start,
                slot_local_id(&drop),
                slot_local_id(&keep)
            );
        }
        Some(keep)
    }

    // ---- 小构件（C# 静态 Constant 等） ----

    /// C# `Constant(long, EvidenceSet)` (:9534)。
    fn constant(value: i64, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression::constant(
            ConstValue::I64(value),
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        )
    }

    /// C# `new SemanticExpression.RuntimeIntrinsic("Default", [], ty, evidence)`。
    fn default_expr(ty: TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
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
            ty,
            evidence.clone(),
        )
    }

    fn assign_stmt(
        target: SemanticExpression,
        value: SemanticExpression,
        evidence: &EvidenceSet,
    ) -> SemanticStatement {
        SemanticStatement::new(
            SemanticStatementKind::Assign {
                target: Arc::new(target),
                value: Arc::new(value),
            },
            evidence.clone(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn store_stmt(
        name: &str,
        arguments: Vec<SemanticExpression>,
        evidence: &EvidenceSet,
        access_width: i32,
        value_count: i32,
    ) -> SemanticStatement {
        SemanticStatement::new(
            SemanticStatementKind::StoreIntrinsic {
                name: Arc::from(name),
                arguments: Arc::from(arguments),
                access_width,
                value_count,
                zero_from: 0,
            },
            evidence.clone(),
        )
    }

    /// 槽记录相等（C# `Slot` 为 record，`==` 按全部字段）。
    fn slot_eq(left: &Slot, right: &Slot) -> bool {
        left.start == right.start
            && left.size == right.size
            && left.ty == right.ty
            && slot_local_id(left) == slot_local_id(right)
            && left.is_scalar == right.is_scalar
            && left.versioned == right.versioned
    }

    /// C# `_dedicatedTemplates` (:5862)：懒算后缓存。
    fn dedicated_templates(&mut self) -> HashSet<i32> {
        if let Some(ids) = &self.template_ids {
            return ids.clone();
        }
        let dedicated_starts: HashSet<i64> =
            self.return_locals.values().map(|slot| slot.start).collect();
        let ids: HashSet<i32> = self
            .slots
            .iter()
            .filter(|slot| {
                !slot.is_scalar
                    && !slot.versioned
                    && dedicated_starts.contains(&slot.start)
                    && self.return_locals.values().any(|dedicated| {
                        dedicated.start == slot.start
                            && slot_local_id(dedicated) != slot_local_id(slot)
                    })
            })
            .map(slot_local_id)
            .collect();
        self.template_ids = Some(ids.clone());
        ids
    }

    /// 语句直取的 Call（Assign 值 / Expression 值）。C# `ActivateVersions` 的 switch。
    fn statement_call(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        match &statement.kind {
            SemanticStatementKind::Expression { value } => {
                matches!(value.kind, SemanticExpressionKind::Call { .. }).then(|| value.clone())
            }
            SemanticStatementKind::Assign { value, .. } => {
                matches!(value.kind, SemanticExpressionKind::Call { .. }).then(|| value.clone())
            }
            _ => None,
        }
    }

    // ---- OutOfBoundsAnchors (:5947) ----

    /// C# `OutOfBoundsAnchors` (:5947)：多槽帧锚点局部（见 C# doc）。
    fn out_of_bounds_anchors(&mut self) -> HashSet<i32> {
        if let Some(anchors) = &self.out_of_bounds_anchors {
            return anchors.clone();
        }
        let mut anchors: HashSet<i32> = HashSet::new();
        for statement in self
            .method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let SemanticStatementKind::StoreIntrinsic {
                name, arguments, ..
            } = &statement.kind
                && matches!(name.as_ref(), "store.unknown" | "store.compound")
                && arguments.len() >= 3
                && let SemanticExpressionKind::Local { id: store_id, .. } =
                    &arguments[arguments.len() - 2].kind
                && let Some(store_disp) =
                    SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                && store_disp != 0
            {
                let base = arguments[arguments.len() - 2].clone();
                let store_id = *store_id;
                self.check_anchor(&base, store_id, store_disp, &mut anchors);
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expression.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() == 2
                    && let SemanticExpressionKind::Local { id: load_id, .. } = &arguments[0].kind
                    && let Some(load_disp) = SemanticConstants::try_int64(&arguments[1])
                    && load_disp != 0
                {
                    let base = arguments[0].clone();
                    let load_id = *load_id;
                    self.check_anchor(&base, load_id, load_disp, &mut anchors);
                }
            }
        }
        self.out_of_bounds_anchors = Some(anchors.clone());
        anchors
    }

    fn check_anchor(
        &self,
        anchor: &SemanticExpression,
        anchor_id: i32,
        disp: i64,
        target: &mut HashSet<i32>,
    ) {
        let Some(base_offset) = self.resolver.try_offset(anchor) else {
            return;
        };
        let Some(base_slot) = self.slots.iter().find(|slot| slot.contains(base_offset)) else {
            return;
        };
        let effective = base_offset + disp;
        if !base_slot.contains(effective) && !self.slots.iter().any(|slot| slot.contains(effective))
        {
            target.insert(anchor_id);
        }
    }

    // ---- 版本激活 (:6004-:6361) ----

    /// C# `TryStructureReturnSlot` (:6004)。调用键以 Arc 分配地址为键（见模块 doc）。
    fn try_structure_return_slot(&mut self, call: &Arc<SemanticExpression>) -> Option<Slot> {
        let key = FrameVariableRecovery::call_key(call);
        if let Some(dedicated) = self.return_locals.get(&key).cloned() {
            let dedicated = self.representative(&dedicated);
            self.consumed.remove(&slot_local_id(&dedicated));
            self.active.insert(dedicated.start, dedicated.clone());
            return Some(dedicated);
        }
        let offset = if let Some(site) = self.structure_returns.get(&key) {
            site.offset
        } else if let SemanticExpressionKind::Call {
            structure_return: Some(sret),
            ..
        } = &call.kind
            && let Some(offset) = self.resolver.try_offset(sret)
        {
            offset
        } else {
            return None;
        };
        let found = self.slot_at_ignoring_consumed(offset)?;
        if found.start != offset || found.is_scalar {
            return None;
        }
        self.consumed.remove(&slot_local_id(&found));
        Some(found)
    }

    /// C# `SlotAtIgnoringConsumed` (:6037)。
    fn slot_at_ignoring_consumed(&self, offset: i64) -> Option<Slot> {
        if let Some(active) = self.active.values().find(|slot| slot.contains(offset)) {
            return Some(active.clone());
        }
        self.static_slots
            .iter()
            .find(|slot| slot.contains(offset))
            .cloned()
    }

    /// C# `SlotAt` (:7447)：复用缓冲只认当前生效版本，其它槽是方法级的；已用完的不认。
    fn slot_at(&self, offset: i64) -> Option<Slot> {
        if let Some(active) = self
            .active
            .values()
            .find(|slot| slot.contains(offset) && !self.consumed.contains(&slot_local_id(slot)))
        {
            return Some(active.clone());
        }
        self.static_slots
            .iter()
            .find(|slot| slot.contains(offset) && !self.consumed.contains(&slot_local_id(slot)))
            .cloned()
    }

    /// C# `SlotOfLocal` (:7442)。
    fn slot_of_local(&self, local_id: i32) -> Option<Slot> {
        self.active
            .values()
            .find(|slot| slot_local_id(slot) == local_id)
            .cloned()
            .or_else(|| {
                self.static_slots
                    .iter()
                    .find(|slot| slot_local_id(slot) == local_id)
                    .cloned()
            })
            .or_else(|| {
                self.versioned_slots
                    .iter()
                    .find(|slot| slot_local_id(slot) == local_id)
                    .cloned()
            })
    }

    fn remove_overlapping_active(&mut self, version: &Slot) {
        let starts: Vec<i64> = self
            .active
            .iter()
            .filter(|(_, slot)| slot.start < version.end() && version.start < slot.end())
            .map(|(start, _)| *start)
            .collect();
        for start in starts {
            self.active.shift_remove(&start);
        }
    }

    /// C# `ActivateVersions` (:6054)。
    fn activate_versions(&mut self, statement: &SemanticStatement) {
        if self.versioned_slots.is_empty() {
            return;
        }
        let Some(call) = Self::statement_call(statement) else {
            return;
        };
        let key = FrameVariableRecovery::call_key(&call);
        let mut version: Option<Slot> = if let Some(site) = self.structure_returns.get(&key) {
            let site = site.clone();
            self.versioned_slots
                .iter()
                .find(|slot| {
                    slot.start == site.offset
                        && FrameVariableRecovery::same_type(&slot.ty, &site.ty)
                })
                .cloned()
        } else if let SemanticExpressionKind::Call {
            method: Some(method),
            receiver: Some(receiver),
            ..
        } = &call.kind
            && method.name.as_ref() == ".ctor"
            && let Some(constructed) = self.resolver.try_offset(receiver)
        {
            let declaring = method.declaring_type.clone();
            let found = self
                .versioned_slots
                .iter()
                .find(|slot| {
                    !slot.is_scalar
                        && slot.start == constructed
                        && TypeKey::same_definition(&slot.ty, &declaring)
                })
                .cloned();
            if let Some(version) = &found {
                self.consumed.remove(&slot_local_id(version));
            }
            found
        } else {
            None
        };
        let Some(version_slot) = version.take() else {
            return;
        };
        self.remove_overlapping_active(&version_slot);
        self.active.insert(version_slot.start, version_slot);
    }

    /// C# `ActivateValueStoreVersion` (:6106)。
    fn activate_value_store_version(&mut self, statement: &SemanticStatement) {
        if self.versioned_slots.is_empty() {
            return;
        }
        let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind else {
            return;
        };
        if name.as_ref() != "store.unknown" {
            return;
        }
        let Some((offset, values)) =
            FrameVariableRecovery::try_store_access(statement, &self.resolver)
        else {
            return;
        };
        if values.len() != 1 {
            return;
        }
        let TypeConstraint::ManagedValue { ty: key, .. } = &values[0].ty else {
            return;
        };
        let key = key.clone();
        let Some(version) = self
            .versioned_slots
            .iter()
            .find(|slot| {
                !slot.is_scalar
                    && slot.start == offset
                    && FrameVariableRecovery::same_type(&slot.ty, &key)
            })
            .cloned()
        else {
            return;
        };
        self.remove_overlapping_active(&version);
        self.consumed.remove(&slot_local_id(&version));
        self.active.insert(version.start, version);
    }

    /// C# `ActivateByNextUse` (:6138)。
    fn activate_by_next_use(
        &mut self,
        statement: &SemanticStatement,
        after: Option<&HashMap<i64, TypeKey>>,
    ) {
        let Some(after) = after.filter(|after| !after.is_empty()) else {
            return;
        };
        let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind else {
            return;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
            return;
        }
        let Some((offset, values)) =
            FrameVariableRecovery::try_store_access(statement, &self.resolver)
        else {
            return;
        };
        if values.len() == 1 && matches!(values[0].ty, TypeConstraint::ManagedValue { .. }) {
            return;
        }
        for (start, ty) in after {
            let Some(version) = self
                .versioned_slots
                .iter()
                .find(|slot| {
                    !slot.is_scalar
                        && slot.start == *start
                        && FrameVariableRecovery::same_type(&slot.ty, ty)
                })
                .cloned()
            else {
                continue;
            };
            if !version.contains(offset) {
                continue;
            }
            if let Some(current) = self.active.get(start)
                && Self::slot_eq(current, &version)
            {
                continue;
            }
            self.remove_overlapping_active(&version);
            self.consumed.remove(&slot_local_id(&version));
            self.active.insert(version.start, version);
        }
    }

    /// C# `NextUseAfter` (:6174)。
    fn next_use_after(&mut self, block_id: i32, index: usize) -> Option<HashMap<i64, TypeKey>> {
        if !self.versioned_slots.iter().any(|slot| !slot.is_scalar) {
            return None;
        }
        if self.next_uses.is_none() {
            self.next_uses = Some(self.compute_next_uses());
        }
        self.next_uses
            .as_ref()?
            .get(&block_id)
            .and_then(|after| after.get(index).cloned())
            .flatten()
    }

    fn compute_next_uses(&self) -> HashMap<i32, Vec<Option<HashMap<i64, TypeKey>>>> {
        type NextState = HashMap<i64, Option<TypeKey>>;
        let starts: HashSet<i64> = self
            .versioned_slots
            .iter()
            .filter(|slot| !slot.is_scalar)
            .map(|slot| slot.start)
            .collect();
        let mut entries: HashMap<i32, NextState> = self
            .method
            .blocks
            .iter()
            .map(|block| (block.id, NextState::new()))
            .collect();
        let mut changed = true;
        let mut guard = 0;
        while changed && guard < self.method.blocks.len() * 4 + 4 {
            guard += 1;
            changed = false;
            for position in (0..self.method.blocks.len()).rev() {
                let block = &self.method.blocks[position];
                let mut state = Self::meet_next_uses(block, &entries);
                for index in (0..block.statements.len()).rev() {
                    self.transfer_next_use(&block.statements[index], &mut state, &starts);
                }
                if !Self::same_next_uses(&entries[&block.id], &state) {
                    entries.insert(block.id, state);
                    changed = true;
                }
            }
        }
        let mut result: HashMap<i32, Vec<Option<HashMap<i64, TypeKey>>>> = HashMap::new();
        for block in &self.method.blocks {
            let mut after: Vec<Option<HashMap<i64, TypeKey>>> = vec![None; block.statements.len()];
            let mut state = Self::meet_next_uses(block, &entries);
            for index in (0..block.statements.len()).rev() {
                after[index] = Some(
                    state
                        .iter()
                        .filter_map(|(start, ty)| ty.as_ref().map(|ty| (*start, ty.clone())))
                        .collect(),
                );
                self.transfer_next_use(&block.statements[index], &mut state, &starts);
            }
            result.insert(block.id, after);
        }
        result
    }

    /// C# `MeetNextUses` (:6231)。
    fn meet_next_uses(
        block: &SemanticBlock,
        entries: &HashMap<i32, HashMap<i64, Option<TypeKey>>>,
    ) -> HashMap<i64, Option<TypeKey>> {
        let mut met: HashMap<i64, Option<TypeKey>> = HashMap::new();
        for successor in SemanticReachability::successors(block) {
            let Some(incoming) = entries.get(&successor) else {
                continue;
            };
            for (start, ty) in incoming {
                let merged = match met.get(start) {
                    Some(existing) => match (existing, ty) {
                        (Some(left), Some(right))
                            if FrameVariableRecovery::same_type(left, right) =>
                        {
                            Some(left.clone())
                        }
                        _ => None,
                    },
                    None => ty.clone(),
                };
                met.insert(*start, merged);
            }
        }
        met
    }

    /// C# `SameNextUses` (:6252)。
    fn same_next_uses(
        left: &HashMap<i64, Option<TypeKey>>,
        right: &HashMap<i64, Option<TypeKey>>,
    ) -> bool {
        left.len() == right.len()
            && left.iter().all(|(start, ty)| match right.get(start) {
                Some(other) => match (ty, other) {
                    (None, None) => true,
                    (Some(a), Some(b)) => FrameVariableRecovery::same_type(a, b),
                    _ => false,
                },
                None => false,
            })
    }

    /// C# `ReferentOrValue` (:6314)。
    fn referent_or_value(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedByRef {
                ty: Some(referent), ..
            } => Some(referent.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => None,
        }
    }

    /// C# `TransferNextUse` (:6258)。
    fn transfer_next_use(
        &self,
        statement: &SemanticStatement,
        state: &mut HashMap<i64, Option<TypeKey>>,
        starts: &HashSet<i64>,
    ) {
        if let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind
            && name.as_ref() == "store.unknown"
            && let Some((whole_offset, whole_values)) =
                FrameVariableRecovery::try_store_access(statement, &self.resolver)
            && whole_values.len() == 1
            && matches!(whole_values[0].ty, TypeConstraint::ManagedValue { .. })
            && starts.contains(&whole_offset)
        {
            state.remove(&whole_offset);
        }
        for node in SemanticExpressionWalk::all_statement(statement) {
            if matches!(node.kind, SemanticExpressionKind::Call { .. })
                && let Some(site) = self
                    .structure_returns
                    .get(&FrameVariableRecovery::call_key(&node))
                && starts.contains(&site.offset)
            {
                let offset = site.offset;
                state.remove(&offset);
            }
        }
        for node in SemanticExpressionWalk::all_statement(statement) {
            match &node.kind {
                SemanticExpressionKind::Call {
                    arguments,
                    parameter_types,
                    receiver,
                    method,
                    ..
                } => {
                    for (index, argument) in arguments.iter().enumerate() {
                        if let Some(parameter) = parameter_types.get(index)
                            && let Some(referent) = Self::referent_or_value(parameter)
                            && let Some(argument_offset) = self.resolver.try_offset(argument)
                            && starts.contains(&argument_offset)
                        {
                            state.insert(argument_offset, Some(referent));
                        }
                    }
                    if let Some(receiver) = receiver
                        && let Some(method) = method
                        && let Some(receiver_offset) = self.resolver.try_offset(receiver)
                        && starts.contains(&receiver_offset)
                        && self.versioned_slots.iter().any(|slot| {
                            slot.start == receiver_offset
                                && FrameVariableRecovery::same_type(
                                    &slot.ty,
                                    &method.declaring_type,
                                )
                        })
                    {
                        state.insert(receiver_offset, Some(method.declaring_type.clone()));
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && matches!(&node.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    if let TypeConstraint::ManagedValue { ty: loaded, .. } = &node.ty
                        && let Some((load_offset, _)) =
                            FrameVariableRecovery::try_load_access(&node, &self.resolver)
                        && starts.contains(&load_offset)
                    {
                        state.insert(load_offset, Some(loaded.clone()));
                    }
                }
                _ => {}
            }
        }
    }

    /// C# `ActivateReferenceReuse` (:6325)。
    fn activate_reference_reuse(&mut self, statement: &SemanticStatement) {
        if !self.versioned_slots.iter().any(|slot| slot.is_scalar) {
            return;
        }
        let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind else {
            return;
        };
        if name.as_ref() != "store.unknown" {
            return;
        }
        let Some((offset, values)) =
            FrameVariableRecovery::try_store_access(statement, &self.resolver)
        else {
            return;
        };
        if values.len() != 1 {
            return;
        }
        let value = &values[0];
        if SemanticConstants::try_int64(value) == Some(0) {
            if let Some(active) = self.active.get(&offset)
                && active.versioned
                && active.is_scalar
            {
                self.active.shift_remove(&offset);
            }
            return;
        }
        let TypeConstraint::ManagedReference { ty: Some(key), .. } = &value.ty else {
            return;
        };
        let key = key.clone();
        let Some(version) = self
            .versioned_slots
            .iter()
            .find(|slot| {
                slot.is_scalar
                    && slot.start == offset
                    && FrameVariableRecovery::same_type(&slot.ty, &key)
            })
            .cloned()
        else {
            return;
        };
        self.consumed.remove(&slot_local_id(&version));
        self.active.insert(offset, version);
    }

    // ---- 入口状态不动点 (:6978-:7276) ----

    /// C# `RecordSpills` (:7118)。
    fn record_spills(
        &mut self,
        store: &SemanticStatement,
        offset: i64,
        values: &[SemanticExpression],
    ) {
        for (index, value) in values.iter().enumerate() {
            let at = offset + index as i64 * 8;
            if let Some(pointee) = self.resolver.try_offset(value)
                && let Some(pointed) = self.slot_at_ignoring_consumed(pointee)
                && pointed.start == pointee
            {
                let pointed_id = slot_local_id(&pointed);
                self.spills.insert(at, pointed_id);
            } else {
                self.spills.remove(&at);
                if FrameVariableRecovery::stored_width(store, value) > 8 {
                    self.spills.remove(&(at + 8));
                }
            }
        }
    }

    /// C# `SimulateBlock` (:7140)。
    fn simulate_block(&mut self, block: &SemanticBlock) {
        let block_id = block.id;
        for index in 0..block.statements.len() {
            let statement = block.statements[index].clone();
            self.statement_index = index as i32;
            self.activate_versions(&statement);
            self.activate_value_store_version(&statement);
            let after = self.next_use_after(block_id, index);
            self.activate_by_next_use(&statement, after.as_ref());
            self.activate_reference_reuse(&statement);
            if let Some(replacement) = self
                .whole_slot_copies
                .get(&(block_id, index as i32))
                .cloned()
            {
                let active_source = self.active_copy_source(replacement);
                self.apply_copy_consumption(&active_source);
                continue;
            }
            if let Some(call) = Self::statement_call(&statement) {
                self.try_structure_return_slot(&call);
                continue;
            }
            if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                && let Some((offset, values)) =
                    FrameVariableRecovery::try_store_access(&statement, &self.resolver)
            {
                if self.slot_at(offset).is_none()
                    && let Some(consumed_slot) = self.slot_at_ignoring_consumed(offset)
                    && consumed_slot.start == offset
                    && Self::writes_whole_slot(&values, &consumed_slot.ty)
                {
                    let id = slot_local_id(&consumed_slot);
                    self.consumed.remove(&id);
                } else if let Some((zeroed, zero_start, _)) = self.try_zero_store(&statement)
                    && zero_start == zeroed.start
                {
                    let id = slot_local_id(&zeroed);
                    self.consumed.remove(&id);
                } else if self.slot_at(offset).is_none() {
                    self.record_spills(&statement, offset, &values);
                }
            }
        }
    }

    /// C# `Predecessors` (:7193)。
    fn predecessors(method: &SemanticMethod) -> HashMap<i32, Vec<(i32, bool)>> {
        let mut predecessors: HashMap<i32, Vec<(i32, bool)>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in &method.blocks {
            for successor in SemanticReachability::statement_successors(block) {
                if let Some(list) = predecessors.get_mut(&successor) {
                    list.push((block.id, false));
                }
            }
            for handler in block.exception_successors.iter() {
                if let Some(list) = predecessors.get_mut(handler) {
                    list.push((block.id, true));
                }
            }
        }
        predecessors
    }

    /// C# `ReversePostOrder` (:7222)。
    fn reverse_post_order(
        method: &SemanticMethod,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Vec<i32> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut order: Vec<i32> = Vec::new();
        fn walk(
            roots: &[i32],
            exception_edges: bool,
            blocks: &HashMap<i32, SemanticBlock>,
            seen: &mut HashSet<i32>,
            order: &mut Vec<i32>,
        ) {
            let mut post: Vec<i32> = Vec::new();
            let mut stack: Vec<(i32, bool)> = roots.iter().map(|id| (*id, false)).collect();
            while let Some((current, expanded)) = stack.pop() {
                if expanded {
                    post.push(current);
                    continue;
                }
                if !seen.insert(current) || !blocks.contains_key(&current) {
                    continue;
                }
                stack.push((current, true));
                let block = &blocks[&current];
                let successors = if exception_edges {
                    SemanticReachability::successors(block)
                } else {
                    SemanticReachability::statement_successors(block)
                };
                for successor in successors.iter().rev() {
                    stack.push((*successor, false));
                }
            }
            post.reverse();
            order.extend(post);
        }
        walk(
            &[method.entry_block_id],
            false,
            blocks,
            &mut seen,
            &mut order,
        );
        let mut landing_roots: Vec<i32> = Vec::new();
        for block in &method.blocks {
            if !block.exception_successors.is_empty() {
                for handler in block.exception_successors.iter() {
                    if !landing_roots.contains(handler) {
                        landing_roots.push(*handler);
                    }
                }
            }
        }
        walk(&landing_roots, true, blocks, &mut seen, &mut order);
        for block in &method.blocks {
            if seen.insert(block.id) {
                order.push(block.id);
            }
        }
        order
    }

    /// C# `SameState` (:7105)。
    fn same_state(left: &RewriterState, right: &RewriterState) -> bool {
        left.1 == right.1
            && left.0.len() == right.0.len()
            && left.0.iter().all(|(start, slot)| {
                right
                    .0
                    .get(start)
                    .is_some_and(|other| Self::slot_eq(slot, other))
            })
            && left.2 == right.2
    }

    /// C# `ComputeEntryStates` (:6978)。
    fn compute_entry_states(
        &mut self,
        blocks: &HashMap<i32, SemanticBlock>,
        order: &[i32],
    ) -> HashMap<i32, RewriterState> {
        let predecessors = Self::predecessors(&self.method);
        let entry_block_id = self.method.entry_block_id;
        let dedicated = self.dedicated_templates();
        let all_slots: HashSet<i32> = self.slots.iter().map(slot_local_id).collect();
        let mut entry: HashMap<i32, RewriterState> = HashMap::new();
        let mut exit: HashMap<i32, RewriterState> = HashMap::new();
        for _round in 0..8 {
            let mut changed = false;
            for block_id in order {
                let block_id = *block_id;
                let block = &blocks[&block_id];
                let (mut active, mut consumed, mut spills): (
                    Option<IndexMap<i64, Slot>>,
                    Option<HashSet<i32>>,
                    Option<HashMap<i64, i32>>,
                ) = (None, None, None);
                let block_predecessors = predecessors.get(&block_id).cloned().unwrap_or_default();
                if block_id == entry_block_id || block_predecessors.is_empty() {
                    active = Some(IndexMap::new());
                    consumed = Some(dedicated.clone());
                    spills = Some(HashMap::new());
                } else {
                    for (predecessor, is_exception) in &block_predecessors {
                        let source_map = if *is_exception { &entry } else { &exit };
                        let Some(state) = source_map.get(predecessor).cloned() else {
                            continue;
                        };
                        let state = if *is_exception
                            && let Some(pred_exit) = exit.get(predecessor).cloned()
                        {
                            let mut stable_active: IndexMap<i64, Slot> = IndexMap::new();
                            for (start, slot) in &state.0 {
                                if let Some(exit_slot) = pred_exit.0.get(start)
                                    && Self::slot_eq(
                                        &self.representative(exit_slot),
                                        &self.representative(slot),
                                    )
                                {
                                    stable_active.insert(*start, slot.clone());
                                }
                            }
                            let stable_consumed: HashSet<i32> =
                                state.1.intersection(&pred_exit.1).copied().collect();
                            let mut stable_spills: HashMap<i64, i32> = HashMap::new();
                            for (off, spill_id) in &state.2 {
                                if pred_exit.2.get(off) == Some(spill_id) {
                                    stable_spills.insert(*off, *spill_id);
                                }
                            }
                            (stable_active, stable_consumed, stable_spills)
                        } else {
                            state
                        };
                        if active.is_none() {
                            active = Some(state.0.clone());
                            consumed = Some(state.1.clone());
                            spills = Some(state.2.clone());
                            continue;
                        }
                        let active_map = active.as_mut().unwrap();
                        let starts: Vec<i64> = active_map.keys().copied().collect();
                        for start in starts {
                            match state.0.get(&start) {
                                None => {
                                    active_map.shift_remove(&start);
                                }
                                Some(other)
                                    if !Self::slot_eq(
                                        &self.representative(other),
                                        &self.representative(&active_map[&start]),
                                    ) =>
                                {
                                    let current = active_map[&start].clone();
                                    match self.merge_versions(current, other.clone()) {
                                        Some(merged) => {
                                            active_map.insert(start, merged);
                                        }
                                        None => {
                                            active_map.shift_remove(&start);
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                        consumed.as_mut().unwrap().retain(|id| state.1.contains(id));
                        let spill_map = spills.as_mut().unwrap();
                        let offsets: Vec<i64> = spill_map.keys().copied().collect();
                        for offset in offsets {
                            if state.2.get(&offset) != spill_map.get(&offset) {
                                spill_map.remove(&offset);
                            }
                        }
                    }
                    if active.is_none() {
                        active = Some(IndexMap::new());
                        consumed = Some(all_slots.clone());
                        spills = Some(HashMap::new());
                    }
                }
                let active = active.unwrap();
                let consumed = consumed.unwrap();
                let spills = spills.unwrap();
                entry.insert(block_id, (active.clone(), consumed.clone(), spills.clone()));
                self.active = active;
                self.consumed = consumed;
                self.spills = spills;
                self.simulate_block(block);
                let next: RewriterState = (
                    std::mem::take(&mut self.active),
                    std::mem::take(&mut self.consumed),
                    std::mem::take(&mut self.spills),
                );
                let unchanged = exit
                    .get(&block_id)
                    .is_some_and(|previous| Self::same_state(previous, &next));
                if !unchanged {
                    exit.insert(block_id, next);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        entry
    }

    // ---- 整颗拷贝消费 (:6937) ----

    /// C# `ApplyCopyConsumption` (:6937)。
    fn apply_copy_consumption(&mut self, copy_replacement: &Option<SemanticStatement>) {
        let Some(SemanticStatementKind::Assign { target, value }) =
            copy_replacement.as_ref().map(|stmt| &stmt.kind)
        else {
            return;
        };
        if let (
            SemanticExpressionKind::Local { id: copied_id, .. },
            SemanticExpressionKind::Local { id: source_id, .. },
        ) = (&target.kind, &value.kind)
        {
            self.consumed.remove(copied_id);
            let source_slot = self
                .slots
                .iter()
                .find(|slot| slot_local_id(slot) == *source_id)
                .cloned()
                .or_else(|| {
                    self.active
                        .values()
                        .find(|slot| slot_local_id(slot) == *source_id)
                        .cloned()
                });
            if let Some(source_slot) = source_slot
                && self.structure_return_offsets.contains(&source_slot.start)
            {
                self.consumed.insert(*source_id);
            }
        }
    }

    /// C# `ActiveCopySource` (:6957)。
    fn active_copy_source(
        &self,
        replacement: Option<SemanticStatement>,
    ) -> Option<SemanticStatement> {
        let Some(stmt) = &replacement else {
            return replacement;
        };
        let SemanticStatementKind::Assign { target, value } = &stmt.kind else {
            return replacement;
        };
        let SemanticExpressionKind::Local { id: source_id, .. } = &value.kind else {
            return replacement;
        };
        let Some(template) = self
            .slots
            .iter()
            .find(|slot| slot_local_id(slot) == *source_id)
        else {
            return replacement;
        };
        let Some(active) = self.active.get(&template.start) else {
            return replacement;
        };
        if slot_local_id(active) != *source_id
            && active.size == template.size
            && FrameVariableRecovery::same_type(&active.ty, &template.ty)
            && !self.consumed.contains(&slot_local_id(active))
        {
            let active_local = active.local.clone();
            return Some(SemanticStatement::new(
                SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Arc::new(active_local),
                },
                stmt.evidence.clone(),
            ));
        }
        replacement
    }

    // ---- Run (:6365) 与死写清理族 ----

    /// C# `Run` (:6365)。`lookup` 透传参数（见类 doc）。
    pub(crate) fn run(
        &mut self,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> (SemanticMethod, i32) {
        let blocks: HashMap<i32, SemanticBlock> = self
            .method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let order = Self::reverse_post_order(&self.method, &blocks);
        let entry_states = self.compute_entry_states(&blocks, &order);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block_id in &order {
            let block = &blocks[block_id];
            let (active, consumed, spills) = entry_states.get(block_id).cloned().unwrap_or((
                IndexMap::new(),
                HashSet::new(),
                HashMap::new(),
            ));
            self.active = active
                .into_iter()
                .map(|(start, slot)| {
                    let representative = self.representative(&slot);
                    (start, representative)
                })
                .collect();
            self.consumed = consumed;
            self.spills = spills;
            if FrameVariableRecovery::trace_frame_enabled()
                && (!self.consumed.is_empty() || !self.spills.is_empty() || !self.active.is_empty())
            {
                eprintln!(
                    "[frame] B{} 入口 active=[{}] consumed=[{}] spills=[{}]",
                    block_id,
                    self.active
                        .keys()
                        .map(|k| k.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    self.consumed
                        .iter()
                        .map(|id| id.to_string())
                        .collect::<Vec<_>>()
                        .join(","),
                    self.spills
                        .iter()
                        .map(|(offset, id)| format!("{}→#{}", offset, id))
                        .collect::<Vec<_>>()
                        .join(",")
                );
            }
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            self.block_statements = block.statements.to_vec();
            for index in 0..block.statements.len() {
                let statement = block.statements[index].clone();
                self.statement_index = index as i32;
                self.activate_versions(&statement);
                self.activate_value_store_version(&statement);
                let after = self.next_use_after(block.id, index);
                self.activate_by_next_use(&statement, after.as_ref());
                self.activate_reference_reuse(&statement);
                if self.dropped_zero_stores.contains(&statement) {
                    changed = true;
                    continue;
                }
                if let Some(copy_replacement) = self
                    .whole_slot_copies
                    .get(&(block.id, index as i32))
                    .cloned()
                {
                    let copy_replacement = self.active_copy_source(copy_replacement);
                    self.folded += 1;
                    changed = true;
                    if let Some(SemanticStatementKind::Assign { target, .. }) =
                        copy_replacement.as_ref().map(|stmt| &stmt.kind)
                        && let SemanticExpressionKind::Local { id: copied_id, .. } = &target.kind
                    {
                        let copied_id = *copied_id;
                        self.whole_assigned.insert(copied_id);
                        self.written_slots.insert(copied_id);
                        statements.push(copy_replacement.clone().unwrap());
                    }
                    self.apply_copy_consumption(&copy_replacement);
                    continue;
                }
                if let Some(filled) = self.try_collapse_zero_fill(&block.statements, index)
                {
                    statements.push(filled);
                    changed = true;
                    continue;
                }
                if let Some(zeroed_many) = self.try_collapse_multi_slot_zero_fill(
                    &block.statements,
                    index,
                    lookup,
                ) {
                    statements.extend(zeroed_many);
                    changed = true;
                    continue;
                }
                if let Some(zero_fields) = self.rewrite_zero_fill(&statement, lookup) {
                    statements.extend(zero_fields);
                    changed = true;
                    continue;
                }
                // 帧地址的定义原样留着：用途大多改写成了槽，没改写掉的还要靠它。
                if self.is_dead_address_definition(&statement) {
                    statements.push(statement);
                    continue;
                }
                // NOTE(port): C# 以引用相等判改写（`!ReferenceEquals(next, statement)`）；
                // Rust 以结构相等近似（`RewriteStatement` 未变时返回原语句克隆）。
                let next = self.rewrite_statement(&statement, &mut statements, lookup);
                changed |= match &next {
                    None => true,
                    Some(next_stmt) => *next_stmt != statement,
                };
                if let Some(next_stmt) = next {
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && let Some(captured_offset) = self.resolver.try_offset(value)
                        && let Some(captured_slot) = self.slot_at(captured_offset)
                        && captured_slot.start == captured_offset
                        && let SemanticStatementKind::Assign {
                            target: next_target,
                            value: next_value,
                        } = &next_stmt.kind
                        && matches!(next_target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(&next_value.kind, SemanticExpressionKind::Local { id, .. } if *id == slot_local_id(&captured_slot))
                    {
                        self.address_captures.insert(next_stmt.clone());
                    }
                    statements.push(next_stmt);
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if self.folded == 0 {
            return (self.method.clone(), 0);
        }
        let result = SemanticReachability::keep_reachable(&self.method, &rewritten);
        let result = self.remove_dead_piece_loads(result);
        let result = self.remove_dead_address_definitions(result);
        let result = self.sink_address_captures(result);
        let result = self.remove_dead_slot_stores(result);
        let declared = self.declare_slots(result);
        (declared, self.folded)
    }

    /// C# `SinkAddressCaptures` (:6486)（`_addressCaptures` 以结构相等近似引用相等，见字段 doc）。
    fn sink_address_captures(&self, current: SemanticMethod) -> SemanticMethod {
        if self.address_captures.is_empty() {
            return current;
        }
        fn written_root(target: &SemanticExpression) -> Option<i32> {
            let mut current = target;
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &current.kind
            {
                current = receiver;
            }
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            }
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &current.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut moved = false;
            for index in (0..statements.len()).rev() {
                if !self.address_captures.contains(&statements[index]) {
                    continue;
                }
                let SemanticStatementKind::Assign { target, value } = &statements[index].kind
                else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: holder_id, .. } = &target.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id: slot_id, .. } = &value.kind else {
                    continue;
                };
                let holder_id = *holder_id;
                let slot_id = *slot_id;
                let mut last_write: i32 = -1;
                let mut first_read: i32 = i32::MAX;
                for later in index + 1..statements.len() {
                    if first_read == i32::MAX
                        && SemanticExpressionWalk::all_statement(&statements[later])
                            .iter()
                            .any(|local| {
                                matches!(&local.kind, SemanticExpressionKind::Local { id, .. } if *id == holder_id)
                            })
                    {
                        first_read = later as i32;
                    }
                    let is_slot_write = (matches!(
                        statements[later].kind,
                        SemanticStatementKind::StoreIntrinsic { .. }
                    ) && Self::store_base_slot(&statements[later])
                        == Some(slot_id))
                        || (matches!(&statements[later].kind, SemanticStatementKind::Assign { target, .. } if written_root(target) == Some(slot_id)));
                    if is_slot_write {
                        last_write = later as i32;
                    }
                }
                if last_write < 0 || first_read < last_write {
                    continue;
                }
                let capture = statements.remove(index);
                statements.insert(last_write as usize, capture);
                moved = true;
            }
            if moved {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if rewritten.is_empty() {
            current
        } else {
            SemanticReachability::keep_reachable(&current, &rewritten)
        }
    }

    /// C# `RemoveDeadSlotStores` (:6562)。
    fn remove_dead_slot_stores(&self, current: SemanticMethod) -> SemanticMethod {
        let slot_ids: HashSet<i32> = self.slots.iter().map(slot_local_id).collect();
        if slot_ids.is_empty() {
            return current;
        }
        let blocks: HashMap<i32, SemanticBlock> = current
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &current.blocks {
            let mut kept: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && let Some(slot_id) = Self::store_base_slot(statement)
                    && slot_ids.contains(&slot_id)
                    && Self::is_slot_dead_after(&blocks, block, index, slot_id)
                {
                    continue;
                }
                kept.push(statement.clone());
            }
            if kept.len() != block.statements.len() {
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
        if rewritten.is_empty() {
            current
        } else {
            SemanticReachability::keep_reachable(&current, &rewritten)
        }
    }

    /// C# `StoreBaseSlot` (:6599)。
    fn store_base_slot(statement: &SemanticStatement) -> Option<i32> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.len() < 2 {
            return None;
        }
        let basis = if SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
            && arguments.len() >= 3
        {
            &arguments[arguments.len() - 2]
        } else {
            &arguments[arguments.len() - 1]
        };
        match &basis.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        }
    }

    /// C# `Mentions` (:6612)。
    fn mentions(expression: &SemanticExpression, local_id: i32) -> bool {
        SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
            .iter()
            .any(|local| {
                matches!(&local.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
    }

    /// C# `IsSlotDeadAfter` (:6616)。
    fn is_slot_dead_after(
        blocks: &HashMap<i32, SemanticBlock>,
        block: &SemanticBlock,
        index: usize,
        slot_id: i32,
    ) -> bool {
        fn scan(block: &SemanticBlock, from: usize, id: i32) -> (Option<bool>, bool) {
            let mut saw_throw = false;
            for cursor in from..block.statements.len() {
                let statement = &block.statements[cursor];
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id) =>
                    {
                        return (
                            Some(FrameRewriter::mentions(value, id)),
                            saw_throw || DeadLocalElimination::may_throw_statement(statement),
                        );
                    }
                    SemanticStatementKind::StoreIntrinsic { arguments, .. }
                        if FrameRewriter::store_base_slot(statement) == Some(id) =>
                    {
                        let value_count = arguments.len()
                            - if SemanticConstants::try_int64(&arguments[arguments.len() - 1])
                                .is_some()
                                && arguments.len() >= 3
                            {
                                2
                            } else {
                                1
                            };
                        if arguments[..value_count]
                            .iter()
                            .any(|argument| FrameRewriter::mentions(argument, id))
                        {
                            return (Some(true), saw_throw);
                        }
                        saw_throw = true;
                        continue;
                    }
                    _ => {
                        if SemanticExpressionWalk::all_statement(statement).iter().any(|local| {
                            matches!(&local.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
                        }) {
                            return (Some(true), saw_throw);
                        }
                        if DeadLocalElimination::may_throw_statement(statement) {
                            saw_throw = true;
                        }
                    }
                }
            }
            (None, saw_throw)
        }
        let mut visited: HashSet<i32> = HashSet::from([block.id]);
        let mut pending: Vec<i32> = Vec::new();
        let (initial, initial_throw) = scan(block, index + 1, slot_id);
        if initial == Some(true) {
            return false;
        }
        if initial == Some(false) {
            if !initial_throw || block.exception_successors.is_empty() {
                return true;
            }
            pending.extend(block.exception_successors.iter().copied());
        } else {
            pending.extend(SemanticReachability::successors(block));
        }
        while let Some(next) = pending.pop() {
            if !visited.insert(next) {
                continue;
            }
            let Some(successor) = blocks.get(&next) else {
                continue;
            };
            let (decided, saw_throw) = scan(successor, 0, slot_id);
            match decided {
                Some(true) => return false,
                Some(false) => {
                    if saw_throw && !successor.exception_successors.is_empty() {
                        pending.extend(successor.exception_successors.iter().copied());
                    }
                }
                None => {
                    pending.extend(SemanticReachability::successors(successor));
                }
            }
        }
        true
    }

    /// C# `RemoveDeadAddressDefinitions` (:6725)。
    fn remove_dead_address_definitions(&self, current: SemanticMethod) -> SemanticMethod {
        if self.slots.is_empty() {
            return current;
        }
        let mut reads: HashSet<i32> = HashSet::new();
        for statement in current
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let target_ptr = match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => Some(Arc::as_ptr(target)),
                _ => None,
            };
            for local in SemanticExpressionWalk::all_statement(statement) {
                let is_target = target_ptr.is_some_and(|ptr| ptr == Arc::as_ptr(&local));
                if !is_target && let SemanticExpressionKind::Local { id, .. } = &local.kind {
                    reads.insert(*id);
                }
            }
        }
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &current.blocks {
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|statement| {
                    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                        return true;
                    };
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        return true;
                    };
                    reads.contains(id)
                        || !self.resolver.is_address_definition(*id)
                        || self.resolver.try_offset(value).is_none()
                        || self.resolver.try_offset(value).is_some_and(|offset| {
                            !self.slots.iter().any(|slot| slot.contains(offset))
                        })
                })
                .cloned()
                .collect();
            if kept.len() != block.statements.len() {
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
        if rewritten.is_empty() {
            current
        } else {
            SemanticReachability::keep_reachable(&current, &rewritten)
        }
    }

    /// C# `RemoveDeadPieceLoads` (:6767)。
    fn remove_dead_piece_loads(&self, mut current: SemanticMethod) -> SemanticMethod {
        fn piece_values(
            method: &SemanticMethod,
            keys: &HashMap<(i32, i32), Option<SemanticStatement>>,
        ) -> HashSet<i32> {
            // NOTE(port): C# 的 `wholeSlotCopies.Keys` 是语句引用集；Rust 键为
            // `(BlockId, Order)`（landed 约定），按键回查原语句复原同一集合。
            let mut values = HashSet::new();
            for (block_id, order) in keys.keys() {
                let Some(block) = method.blocks.iter().find(|block| block.id == *block_id) else {
                    continue;
                };
                let Some(statement) = block.statements.get(*order as usize) else {
                    continue;
                };
                if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
                    && arguments.len() >= 2
                    && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                {
                    values.insert(*id);
                }
            }
            values
        }
        let mut piece_values = piece_values(&self.method, &self.whole_slot_copies);
        if piece_values.is_empty() {
            return current;
        }
        loop {
            let blocks: HashMap<i32, SemanticBlock> = current
                .blocks
                .iter()
                .map(|block| (block.id, block.clone()))
                .collect();
            let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
            let mut exposed: HashSet<i32> = HashSet::new();
            for block in &current.blocks {
                let mut kept: Vec<SemanticStatement> = Vec::new();
                for (index, statement) in block.statements.iter().enumerate() {
                    let dead_piece = if let SemanticStatementKind::Assign { target, value } =
                        &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && piece_values.contains(id)
                        && (matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                            || matches!(value.kind, SemanticExpressionKind::Field { .. })
                            || matches!(value.kind, SemanticExpressionKind::Local { .. }))
                        && Self::is_dead_after(&blocks, block, index, *id)
                    {
                        for operand in SemanticExpressionWalk::all(Some(value)) {
                            if let SemanticExpressionKind::Local { id: operand_id, .. } =
                                &operand.kind
                            {
                                exposed.insert(*operand_id);
                            }
                        }
                        true
                    } else {
                        false
                    };
                    if dead_piece {
                        continue;
                    }
                    kept.push(statement.clone());
                }
                if kept.len() != block.statements.len() {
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
            if rewritten.is_empty() {
                return current;
            }
            current = SemanticReachability::keep_reachable(&current, &rewritten);
            piece_values.extend(exposed);
        }
    }

    /// C# `IsDeadAfter` (:6833)。
    fn is_dead_after(
        blocks: &HashMap<i32, SemanticBlock>,
        block: &SemanticBlock,
        index: usize,
        local_id: i32,
    ) -> bool {
        fn reads(statement: &SemanticStatement, id: i32) -> bool {
            let target_ptr = match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => Some(Arc::as_ptr(target)),
                _ => None,
            };
            SemanticExpressionWalk::all_statement(statement).iter().any(|local| {
                let is_target = target_ptr.is_some_and(|ptr| ptr == Arc::as_ptr(local));
                !is_target
                    && matches!(&local.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
            })
        }
        fn writes(statement: &SemanticStatement, id: i32) -> bool {
            matches!(&statement.kind, SemanticStatementKind::Assign { target, .. } if matches!(&target.kind, SemanticExpressionKind::Local { id: target_id, .. } if *target_id == id))
        }
        fn scan(block: &SemanticBlock, from: usize, id: i32) -> (Option<bool>, bool) {
            let mut saw_throw = false;
            for cursor in from..block.statements.len() {
                let statement = &block.statements[cursor];
                if reads(statement, id) {
                    return (Some(true), saw_throw);
                }
                if writes(statement, id) {
                    return (
                        Some(false),
                        saw_throw || DeadLocalElimination::may_throw_statement(statement),
                    );
                }
                if DeadLocalElimination::may_throw_statement(statement) {
                    saw_throw = true;
                }
            }
            (None, saw_throw)
        }
        let mut visited: HashSet<i32> = HashSet::from([block.id]);
        let mut pending: Vec<i32> = Vec::new();
        let (initial, initial_throw) = scan(block, index + 1, local_id);
        if initial == Some(true) {
            return false;
        }
        if initial == Some(false) {
            if !initial_throw || block.exception_successors.is_empty() {
                return true;
            }
            pending.extend(block.exception_successors.iter().copied());
        } else {
            pending.extend(SemanticReachability::successors(block));
        }
        while let Some(next) = pending.pop() {
            if !visited.insert(next) {
                continue;
            }
            let Some(successor) = blocks.get(&next) else {
                continue;
            };
            let (decided, saw_throw) = scan(successor, 0, local_id);
            match decided {
                Some(true) => return false,
                Some(false) => {
                    if saw_throw && !successor.exception_successors.is_empty() {
                        pending.extend(successor.exception_successors.iter().copied());
                    }
                }
                None => {
                    pending.extend(SemanticReachability::successors(successor));
                }
            }
        }
        true
    }

    /// C# `DeclareSlots` (:7279)。
    fn declare_slots(&self, current: SemanticMethod) -> SemanticMethod {
        let declarations: Vec<SemanticStatement> = self
            .static_slots
            .iter()
            .filter(|slot| !self.whole_assigned.contains(&slot_local_id(slot)) && !slot.is_scalar)
            .map(|slot| {
                Self::assign_stmt(
                    slot.local.clone(),
                    Self::default_expr(slot.local.ty.clone(), &slot.local.evidence),
                    &slot.local.evidence,
                )
            })
            .collect();
        if declarations.is_empty() {
            return current;
        }
        let Some(entry) = current
            .blocks
            .iter()
            .find(|block| block.id == current.entry_block_id)
            .cloned()
        else {
            return current;
        };
        let mut statements = declarations;
        statements.extend(entry.statements.iter().cloned());
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        rewritten.insert(
            entry.id,
            SemanticBlock::with_exception_successors(
                entry.id,
                statements,
                entry.exception_successors.clone(),
            ),
        );
        SemanticReachability::keep_reachable(&current, &rewritten)
    }

    /// C# `IsDeadAddressDefinition` (:7464)。
    fn is_dead_address_definition(&self, statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return false;
        };
        self.resolver.is_address_definition(*id)
            && self
                .resolver
                .try_offset(value)
                .is_some_and(|offset| self.static_slots.iter().any(|slot| slot.contains(offset)))
            && !self.versioned_slots.iter().any(|slot| {
                self.resolver
                    .try_offset(value)
                    .is_some_and(|offset| slot.contains(offset))
            })
    }

    // ---- 零填充族 (:7475-:8157) ----

    /// C# `RewriteZeroFill` (:7475)。
    fn rewrite_zero_fill(
        &mut self,
        statement: &SemanticStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Vec<SemanticStatement>> {
        let (start, size, evidence) =
            FrameVariableRecovery::try_frame_zero_fill(statement, &self.resolver)?;
        let slot = self.slot_at(start);
        let field_aligned = slot.as_ref().is_some_and(|slot| {
            FrameVariableRecovery::is_field_aligned_zero_fill(
                slot,
                start,
                size,
                lookup,
                Some(&self.method.method.declaring_type),
            )
        });
        let slot = match (slot, field_aligned) {
            (Some(slot), true) => slot,
            _ => {
                if self.access_ranges.is_none() {
                    let ranges = FrameVariableRecovery::zero_fill_access_ranges(
                        &self.method,
                        &self.resolver,
                    );
                    self.access_ranges = Some(ranges);
                }
                let ranges = self.access_ranges.clone().unwrap_or_default();
                let tiling = FrameVariableRecovery::slots_tiling_zero_fill(
                    &self.static_slots,
                    start,
                    size,
                    &ranges,
                )?;
                if tiling.iter().any(|tile| {
                    self.slot_at(tile.start)
                        .is_none_or(|at| !Self::slot_eq(&at, tile))
                }) {
                    return None;
                }
                self.folded += 1;
                let mut result = Vec::new();
                for tile in &tiling {
                    self.whole_assigned.insert(slot_local_id(tile));
                    result.push(Self::assign_stmt(
                        tile.local.clone(),
                        Self::default_expr(tile.local.ty.clone(), &evidence),
                        &evidence,
                    ));
                }
                return Some(result);
            }
        };
        self.folded += 1;
        if start == slot.start && FrameVariableRecovery::sizes_agree(size, slot.size) {
            self.whole_assigned.insert(slot_local_id(&slot));
            return Some(vec![Self::assign_stmt(
                slot.local.clone(),
                Self::default_expr(slot.local.ty.clone(), &evidence),
                &evidence,
            )]);
        }
        self.written_slots.insert(slot_local_id(&slot));
        let lookup = lookup?;
        let fields = FrameVariableRecovery::fields_covering(
            &slot.ty,
            start - slot.start,
            (start + size - slot.start).min(slot.size),
            lookup,
            Some(&self.method.method.declaring_type),
        )?;
        Some(
            fields
                .into_iter()
                .map(|(offset, field_type, field_size)| {
                    Self::store_stmt(
                        "store.unknown",
                        vec![
                            Self::default_expr(field_type, &evidence),
                            slot.local.clone(),
                            Self::constant(offset, &evidence),
                        ],
                        &evidence,
                        field_size,
                        1,
                    )
                })
                .collect(),
        )
    }

    /// C# `TryCollapseZeroFill` (:7523)。
    fn try_collapse_zero_fill(
        &mut self,
        statements: &[SemanticStatement],
        index: usize,
    ) -> Option<SemanticStatement> {
        let (slot, start, end) = self.try_zero_store(&statements[index])?;
        let mut covered: Vec<(i64, i64)> = vec![(start, end)];
        let mut zero_indices: Vec<usize> = vec![index];
        for next in index + 1..statements.len() {
            if let Some((other, other_start, other_end)) = self.try_zero_store(&statements[next])
                && Self::slot_eq(&other, &slot)
            {
                covered.push((other_start, other_end));
                zero_indices.push(next);
                continue;
            }
            if self.touches_slot(&statements[next], &slot) {
                break;
            }
        }
        if !FrameVariableRecovery::covers(&covered, slot.start, slot.end()) {
            return None;
        }
        self.folded += zero_indices.len() as i32;
        self.whole_assigned.insert(slot_local_id(&slot));
        for dropped in zero_indices.iter().skip(1) {
            self.dropped_zero_stores
                .insert(statements[*dropped].clone());
        }
        let evidence = statements[index].evidence.clone();
        Some(Self::assign_stmt(
            slot.local.clone(),
            Self::default_expr(slot.local.ty.clone(), &evidence),
            &evidence,
        ))
    }

    /// C# `TryCollapseMultiSlotZeroFill` (:7574)。
    fn try_collapse_multi_slot_zero_fill(
        &mut self,
        statements: &[SemanticStatement],
        index: usize,
        _lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Vec<SemanticStatement>> {
        let (mut min_start, mut max_end) = self.try_any_frame_zero_store(&statements[index])?;
        let mut candidates: Vec<(usize, i64, i64)> = Vec::new();
        for next in index + 1..statements.len() {
            if self.dropped_zero_stores.contains(&statements[next]) {
                continue;
            }
            if let Some((other_start, other_end)) = self.try_any_frame_zero_store(&statements[next])
            {
                candidates.push((next, other_start, other_end));
                continue;
            }
            if !self.is_frame_independent_statement(&statements[next]) {
                break;
            }
        }
        let mut used: Vec<usize> = vec![index];
        let mut merged = true;
        while merged {
            merged = false;
            for i in (0..candidates.len()).rev() {
                let candidate = candidates[i];
                if candidate.1 <= max_end && candidate.2 >= min_start {
                    min_start = min_start.min(candidate.1);
                    max_end = max_end.max(candidate.2);
                    used.push(candidate.0);
                    candidates.remove(i);
                    merged = true;
                }
            }
        }
        if used.len() < 2 && self.slot_at(min_start).is_some() {
            return None;
        }
        let span = max_end - min_start;
        if span <= 0 || span > i32::MAX as i64 {
            return None;
        }
        let zeroed = self.zeroed_slots(min_start, span as i32)?;
        if zeroed.is_empty()
            || self.has_external_frame_read_outside_slots(min_start, max_end, &zeroed)
        {
            return None;
        }
        let evidence = statements[index].evidence.clone();
        let zero = Self::constant(0, &evidence);
        let mut assignments: Vec<SemanticStatement> = Vec::with_capacity(zeroed.len());
        for target in &zeroed {
            self.consumed.remove(&slot_local_id(target));
            self.whole_assigned.insert(slot_local_id(target));
            let value = if target.is_scalar {
                FrameVariableRecovery::stored_into_scalar(
                    &target.local.ty,
                    &zero,
                    target.size as i32,
                )
            } else {
                Self::default_expr(target.local.ty.clone(), &evidence)
            };
            assignments.push(Self::assign_stmt(target.local.clone(), value, &evidence));
        }
        self.folded += used.len() as i32;
        for dropped in &used {
            if *dropped != index {
                self.dropped_zero_stores
                    .insert(statements[*dropped].clone());
            }
        }
        Some(assignments)
    }

    /// C# `TryAnyFrameZeroStore` (:7662)。
    fn try_any_frame_zero_store(&self, statement: &SemanticStatement) -> Option<(i64, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
            return None;
        }
        let (offset, values) = FrameVariableRecovery::try_store_access(statement, &self.resolver)?;
        if values.is_empty()
            || !values
                .iter()
                .all(|value| SemanticConstants::try_int64(value) == Some(0))
        {
            return None;
        }
        let width = if *access_width > 0 {
            *access_width as i64
        } else {
            values
                .iter()
                .map(|value| FrameVariableRecovery::stored_width(statement, value))
                .sum()
        };
        if width <= 0 {
            return None;
        }
        Some((offset, offset + width))
    }

    /// C# `IsFrameIndependentStatement` (:7684)。
    fn is_frame_independent_statement(&self, statement: &SemanticStatement) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        for expr in SemanticExpressionWalk::all(Some(value)) {
            if matches!(
                expr.kind,
                SemanticExpressionKind::Call { .. } | SemanticExpressionKind::NewObject { .. }
            ) || matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                || self.resolver.try_offset(&expr).is_some()
            {
                return false;
            }
        }
        true
    }

    /// C# `HasExternalFrameReadOutsideSlots` (:7704)。
    fn has_external_frame_read_outside_slots(
        &self,
        start: i64,
        end: i64,
        covered: &[Slot],
    ) -> bool {
        let outside = |offset: i64, covered: &[Slot]| -> bool {
            offset >= start && offset < end && !covered.iter().any(|slot| slot.contains(offset))
        };
        for block in &self.method.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if matches!(&expr.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                        && let Some((loaded, width)) =
                            FrameVariableRecovery::try_load_access(&expr, &self.resolver)
                    {
                        let load_end = loaded + width as i64;
                        if loaded < end
                            && start < load_end
                            && !covered
                                .iter()
                                .any(|slot| slot.start <= loaded && load_end <= slot.end())
                        {
                            return true;
                        }
                    } else if let SemanticExpressionKind::Call {
                        receiver,
                        arguments,
                        ..
                    } = &expr.kind
                    {
                        if let Some(receiver) = receiver
                            && let Some(ro) = self.resolver.try_offset(receiver)
                            && outside(ro, covered)
                        {
                            return true;
                        }
                        for arg in arguments.iter() {
                            if let Some(ao) = self.resolver.try_offset(arg)
                                && outside(ao, covered)
                            {
                                return true;
                            }
                        }
                    } else if let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expr.kind
                        && name.as_ref().starts_with("call.")
                    {
                        for arg in arguments.iter() {
                            if let Some(ao) = self.resolver.try_offset(arg)
                                && outside(ao, covered)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// C# `TouchesSlot` (:7759)。
    fn touches_slot(&self, statement: &SemanticStatement, slot: &Slot) -> bool {
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let Some(offset) = self.resolver.try_offset(&expression)
                && slot.contains(offset)
            {
                return true;
            }
            if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                && let Some((load_offset, _)) =
                    FrameVariableRecovery::try_load_access(&expression, &self.resolver)
                && slot.contains(load_offset)
            {
                return true;
            }
        }
        matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            && FrameVariableRecovery::try_store_access(statement, &self.resolver)
                .is_some_and(|(store_offset, _)| slot.contains(store_offset))
    }

    fn store_access_width(statement: &SemanticStatement) -> i32 {
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { access_width, .. } => *access_width,
            _ => 0,
        }
    }

    /// C# `CompletesSlot` (:7790)。
    fn completes_slot(
        &self,
        store: &SemanticStatement,
        slot: &Slot,
        offset: i64,
        values: &[SemanticExpression],
        whole: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let access_width = Self::store_access_width(store);
        if access_width == 0
            || access_width as i64 >= slot.size
            || !Self::same_stored_value(&values[0], whole)
        {
            return true;
        }
        let tail = offset + access_width as i64;
        let start_index = (self.statement_index + 1).max(0) as usize;
        for index in start_index..self.block_statements.len() {
            if self
                .tail_store(&self.block_statements[index], slot, tail)
                .is_some()
            {
                return true;
            }
            if self.touches_slot(&self.block_statements[index], slot) {
                break;
            }
        }
        let mut index = self.statement_index - 1;
        while index >= 0 {
            let earlier = &self.block_statements[index as usize];
            if let Some(earlier_store) = self.tail_store(earlier, slot, tail) {
                return FrameVariableRecovery::try_store_access(&earlier_store, &self.resolver)
                    .is_some_and(|(at, written)| {
                        !written.is_empty()
                            && self.continues_whole(&written[0], whole, at - offset, lookup)
                    });
            }
            if self.touches_slot(earlier, slot) {
                break;
            }
            index -= 1;
        }
        false
    }

    /// C# `TailStore` (:7833)。
    fn tail_store(
        &self,
        statement: &SemanticStatement,
        slot: &Slot,
        tail: i64,
    ) -> Option<SemanticStatement> {
        if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            return None;
        }
        let (at, _) = FrameVariableRecovery::try_store_access(statement, &self.resolver)?;
        if at < slot.end() && at + (Self::store_access_width(statement) as i64).max(1) > tail {
            Some(statement.clone())
        } else {
            None
        }
    }

    /// C# `ContinuesWhole` (:7842)。
    fn continues_whole(
        &self,
        lane: &SemanticExpression,
        whole: &SemanticExpression,
        delta: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let defined = self.defined_expr(lane);
        let continues_part = match &defined.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && !arguments.is_empty() => {
                Self::same_stored_value(&arguments[0], whole)
            }
            _ => false,
        };
        Self::is_field_of(&defined, whole)
            || continues_part
            || self.continues_read(lane, whole, delta, lookup)
    }

    /// C# `TryZeroStore` (:7848)。
    fn try_zero_store(&self, statement: &SemanticStatement) -> Option<(Slot, i64, i64)> {
        if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            return None;
        }
        let (offset, values) = FrameVariableRecovery::try_store_access(statement, &self.resolver)?;
        if !values
            .iter()
            .all(|value| SemanticConstants::try_int64(value) == Some(0))
        {
            return None;
        }
        let width: i64 = values
            .iter()
            .map(|value| FrameVariableRecovery::stored_width(statement, value))
            .sum();
        let found = self.slot_at(offset)?;
        if found.is_scalar || offset + width > found.start + (found.size + 15) / 16 * 16 {
            return None;
        }
        let end = (offset + width).min(found.end());
        Some((found, offset, end))
    }

    /// C# `WideLanesContinue` (:7881)。
    fn wide_lanes_continue(
        &self,
        store: &SemanticStatement,
        values: &[SemanticExpression],
        slot: &Slot,
        whole: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let lane = if values.len() > 1 {
            Self::store_access_width(store) / values.len() as i32
        } else {
            0
        };
        if lane < 16 {
            return true;
        }
        if !Self::same_stored_value(&values[0], whole) {
            return false;
        }
        for index in 1..values.len() {
            if (index as i64) * lane as i64 >= slot.size {
                break;
            }
            if !Self::is_field_of(&values[index], whole)
                && !self.continues_read(&values[index], whole, index as i64 * lane as i64, lookup)
            {
                return false;
            }
        }
        true
    }

    /// C# `LanesInSlot` (:7910)。
    fn lanes_in_slot(store: &SemanticStatement, value_count: usize, slot: &Slot) -> usize {
        let access_width = Self::store_access_width(store);
        if value_count < 2
            || access_width <= 0
            || access_width % value_count as i32 != 0
            || slot.size <= 0
        {
            return value_count;
        }
        let lane = access_width / value_count as i32;
        (((slot.size + lane as i64 - 1) / lane as i64).clamp(1, value_count as i64)) as usize
    }

    /// C# `TrailingLanes` (:7927)。
    fn trailing_lanes(
        &mut self,
        store: &SemanticStatement,
        values: &[SemanticExpression],
        first: usize,
        assigned: SemanticStatement,
        output: &mut Vec<SemanticStatement>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticStatement> {
        let lane = Self::store_access_width(store) / values.len() as i32;
        output.push(assigned);
        for index in first..values.len().saturating_sub(1) {
            if let Some(rewritten) = self.rewrite_statement(
                &Self::single_lane_store(
                    store,
                    values.len(),
                    &values[index],
                    index as i64 * lane as i64,
                    lane,
                ),
                output,
                lookup,
            ) {
                output.push(rewritten);
            }
        }
        let last = values.len() - 1;
        self.rewrite_statement(
            &Self::single_lane_store(
                store,
                values.len(),
                &values[last],
                last as i64 * lane as i64,
                lane,
            ),
            output,
            lookup,
        )
    }

    /// C# `TrailingLanesFit` (:7952)。
    fn trailing_lanes_fit(
        &self,
        store: &SemanticStatement,
        values: &[SemanticExpression],
        first: usize,
        offset: i64,
    ) -> bool {
        let lane = Self::store_access_width(store) / values.len() as i32;
        (first..values.len()).all(|index| {
            self.trailing_lane_fits(&values[index], offset + index as i64 * lane as i64, lane)
        })
    }

    /// C# `TrailingLaneFits` (:7970)。
    fn trailing_lane_fits(&self, value: &SemanticExpression, start: i64, lane: i32) -> bool {
        let overlapping: Vec<&Slot> = self
            .slots
            .iter()
            .filter(|other| other.start < start + lane as i64 && start < other.end())
            .collect();
        if overlapping.is_empty() {
            return true;
        }
        if overlapping.len() == 1
            && !overlapping[0].is_scalar
            && overlapping[0].start <= start
            && start + lane as i64 <= overlapping[0].end()
        {
            return true;
        }
        if SemanticConstants::try_int64(value) == Some(0)
            && self
                .zeroed_slots(start, lane)
                .is_some_and(|zeroed| !zeroed.is_empty())
        {
            return true;
        }
        overlapping.len() == 1
            && overlapping[0].start == start
            && (overlapping[0].size == lane as i64
                || (matches!(value.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(value.ty, TypeConstraint::Integer { .. }))
                || (matches!(&value.ty, TypeConstraint::ManagedValue { ty, .. } if FrameVariableRecovery::same_type(ty, &overlapping[0].ty)))
                || (matches!(
                    value.ty,
                    TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
                ) && FrameVariableRecovery::type_byte_width(&value.ty) as i64
                    == overlapping[0].size))
    }

    /// C# `SplitLanesKeepingMismatched` (:8008)。
    fn split_lanes_keeping_mismatched(
        &mut self,
        store: &SemanticStatement,
        values: &[SemanticExpression],
        rewritten_values: &[SemanticExpression],
        inside: usize,
        offset: i64,
        output: &mut Vec<SemanticStatement>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticStatement> {
        let lane = Self::store_access_width(store) / values.len() as i32;
        let mut last: Option<SemanticStatement> = None;
        for index in 0..values.len() {
            let lane_offset = index as i64 * lane as i64;
            let piece = if index < inside
                || self.trailing_lane_fits(&rewritten_values[index], offset + lane_offset, lane)
            {
                self.rewrite_statement(
                    &Self::single_lane_store(
                        store,
                        values.len(),
                        &values[index],
                        lane_offset,
                        lane,
                    ),
                    output,
                    lookup,
                )
            } else {
                Some(Self::single_lane_store(
                    store,
                    values.len(),
                    &rewritten_values[index],
                    lane_offset,
                    lane,
                ))
            };
            let Some(piece) = piece else {
                continue;
            };
            if let Some(previous) = last.take() {
                output.push(previous);
            }
            last = Some(piece);
        }
        last
    }

    /// C# `LanesOn` (:8041)。
    fn lanes_on(
        store: &SemanticStatement,
        value_count: usize,
        slot: &Slot,
        relative: i64,
    ) -> Option<usize> {
        let name = match &store.kind {
            SemanticStatementKind::StoreIntrinsic { name, .. } => name.clone(),
            _ => return None,
        };
        let access_width = Self::store_access_width(store);
        if name.as_ref() != "store.compound"
            || value_count < 2
            || access_width <= 0
            || access_width % value_count as i32 != 0
        {
            return None;
        }
        let lane = access_width / value_count as i32;
        Some(
            (((slot.size - relative + lane as i64 - 1) / lane as i64).clamp(1, value_count as i64))
                as usize,
        )
    }

    /// C# `SplitLanes` (:8053)。
    fn split_lanes(
        &mut self,
        store: &SemanticStatement,
        values: &[SemanticExpression],
        output: &mut Vec<SemanticStatement>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticStatement> {
        let lane = Self::store_access_width(store) / values.len() as i32;
        for index in 0..values.len().saturating_sub(1) {
            if let Some(rewritten) = self.rewrite_statement(
                &Self::single_lane_store(
                    store,
                    values.len(),
                    &values[index],
                    index as i64 * lane as i64,
                    lane,
                ),
                output,
                lookup,
            ) {
                output.push(rewritten);
            }
        }
        let last = values.len() - 1;
        self.rewrite_statement(
            &Self::single_lane_store(
                store,
                values.len(),
                &values[last],
                last as i64 * lane as i64,
                lane,
            ),
            output,
            lookup,
        )
    }

    /// C# `FrameLaneStore` (:9295)。
    fn frame_lane_store(
        store: &SemanticStatement,
        value_count: usize,
        value: &SemanticExpression,
        lane_offset: i64,
        width: i32,
    ) -> SemanticStatement {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return store.clone();
        };
        let displacement = if arguments.len() > value_count + 1 {
            SemanticConstants::try_int64(&arguments[arguments.len() - 1]).unwrap_or(0)
        } else {
            0
        };
        Self::store_stmt(
            "store.unknown",
            vec![
                value.clone(),
                arguments[value_count].clone(),
                Self::constant(displacement + lane_offset, &store.evidence),
            ],
            &store.evidence,
            width,
            1,
        )
    }

    /// C# `SingleLaneStore` (:8068)。
    fn single_lane_store(
        store: &SemanticStatement,
        value_count: usize,
        value: &SemanticExpression,
        lane_offset: i64,
        width: i32,
    ) -> SemanticStatement {
        let single = Self::frame_lane_store(store, value_count, value, lane_offset, width);
        if width >= 16 {
            Self::store_stmt(
                "store.compound",
                match &single.kind {
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments.to_vec(),
                    _ => Vec::new(),
                },
                &single.evidence,
                width,
                1,
            )
        } else {
            single
        }
    }

    /// C# `ContinuesRead` (:8084)。
    fn continues_read(
        &self,
        lane: &SemanticExpression,
        whole: &SemanticExpression,
        delta: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let Some((lane_base, lane_offset)) = self.read_at(lane) else {
            return false;
        };
        if let Some((whole_base, whole_offset)) = self.read_at(whole)
            && SemanticDefinitions::structurally_equal(
                &Arc::new(lane_base.clone()),
                &Arc::new(whole_base.clone()),
            )
            && lane_offset == whole_offset + delta
        {
            return true;
        }
        self.field_start(whole, &lane_base, lookup)
            .is_some_and(|start| lane_offset == start + delta)
    }

    /// C# `FieldStart` (:8095)。
    ///
    /// NOTE(port): C# 静态字段分支把 `lookup` 转 `IStaticFieldLookup` 读
    /// `StaticFieldsDisplacement`/`StaticFieldOffset`；Rust 的 `lookup` 是
    /// `&dyn IInstanceFieldLookup`（无该转型面），静态分支恒 None。
    fn field_start(
        &self,
        whole: &SemanticExpression,
        lane_base: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<i64> {
        let lookup = lookup?;
        let defined_whole = self.defined_expr(whole);
        let SemanticExpressionKind::Field {
            key,
            receiver: Some(receiver),
            is_static,
        } = &defined_whole.kind
        else {
            return None;
        };
        if *is_static {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } = &receiver.ty
        else {
            return None;
        };
        let context = &self.method.method.declaring_type;
        if lookup.is_value_type(owner, Some(context)) == Some(true) {
            return None;
        }
        let defined_receiver = self.defined_expr(receiver);
        let defined_lane_base = self.defined_expr(lane_base);
        if !SemanticDefinitions::structurally_equal(
            &Arc::new(defined_receiver),
            &Arc::new(defined_lane_base),
        ) {
            return None;
        }
        lookup.instance_field_offset(key)
    }

    /// C# `Defined` (:8125)：沿单赋值定义看穿至多 8 层。
    fn defined_expr(&self, value: &SemanticExpression) -> SemanticExpression {
        let mut current = value.clone();
        for _ in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            match self.resolver.try_definition(*id) {
                Some(defined) => current = (**defined).clone(),
                None => break,
            }
        }
        current
    }

    /// C# `ReadAt` (:8137)。
    fn read_at(&self, value: &SemanticExpression) -> Option<(SemanticExpression, i64)> {
        let defined = self.defined_expr(value);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &defined.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        let basis = arguments[0].clone();
        match arguments.len() {
            1 => Some((basis, 0)),
            2 => SemanticConstants::try_int64(&arguments[1]).map(|offset| (basis, offset)),
            _ => None,
        }
    }

    // ---- 外层静态小构件（C# FrameVariableRecovery 静态成员，Rewriter 调用） ----

    /// C# `WritesWholeSlot` (:4819)。
    fn writes_whole_slot(values: &[SemanticExpression], slot_type: &TypeKey) -> bool {
        values.iter().any(|value| match &value.ty {
            TypeConstraint::ManagedValue { ty: value_type, .. } => {
                FrameVariableRecovery::same_type(value_type, slot_type)
            }
            TypeConstraint::ManagedReference {
                ty: Some(reference_type),
                ..
            } => {
                !reference_type.name.is_empty()
                    && FrameVariableRecovery::same_type(reference_type, slot_type)
            }
            _ => false,
        })
    }

    /// C# `TryWholeStoredValue` (:4836)。
    fn try_whole_stored_value(
        values: &[SemanticExpression],
        slot: &Slot,
    ) -> Option<SemanticExpression> {
        let mut found: Option<SemanticExpression> = None;
        for value in values {
            if let TypeConstraint::ManagedValue { ty: value_type, .. } = &value.ty
                && FrameVariableRecovery::same_type(value_type, &slot.ty)
            {
                found = Some(value.clone());
                break;
            }
            if slot.is_scalar
                && let TypeConstraint::ManagedReference {
                    ty: Some(reference),
                    ..
                } = &value.ty
                && !reference.name.is_empty()
                && FrameVariableRecovery::same_type(reference, &slot.ty)
            {
                found = Some(value.clone());
                break;
            }
            if slot.is_scalar
                && FrameVariableRecovery::is_float_primitive(&slot.ty)
                && let Some(floating) = FrameVariableRecovery::try_float_primitive(&value.ty)
                && FrameVariableRecovery::same_type(&floating, &slot.ty)
            {
                found = Some(value.clone());
                break;
            }
        }
        let found = found?;
        Self::other_lanes_are_leftover(values, &found).then_some(found)
    }

    /// C# `OtherLanesAreLeftover` (:4879)。
    fn other_lanes_are_leftover(values: &[SemanticExpression], whole: &SemanticExpression) -> bool {
        values.iter().all(|value| {
            Self::same_stored_value(value, whole) || Self::is_abi_leftover_lane(value, whole)
        })
    }

    /// C# `SameStoredValue` (:4896)。
    ///
    /// NOTE(port): C# 首项为引用相等；Rust 值为所有权克隆，以局部编号相等或结构相等近似。
    fn same_stored_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: left_id, .. },
                SemanticExpressionKind::Local { id: right_id, .. },
            ) => left_id == right_id,
            _ => left == right,
        }
    }

    /// C# `IsAbiLeftoverLane` (:4906)。
    fn is_abi_leftover_lane(lane: &SemanticExpression, whole: &SemanticExpression) -> bool {
        if SemanticConstants::try_int64(lane) == Some(0) {
            return true;
        }
        if matches!(&lane.kind, SemanticExpressionKind::Constant { value, .. } if matches!(value, ConstValue::F32(0.0) | ConstValue::F64(0.0)))
        {
            return true;
        }
        if Self::is_field_of(lane, whole) {
            return true;
        }
        match &whole.ty {
            TypeConstraint::ManagedValue { .. } => matches!(
                lane.ty,
                TypeConstraint::Float { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
                    | TypeConstraint::Unknown { .. }
            ),
            TypeConstraint::ManagedReference { .. } => matches!(
                lane.ty,
                TypeConstraint::Float { .. }
                    | TypeConstraint::Integer { .. }
                    | TypeConstraint::Enum { .. }
                    | TypeConstraint::Unknown { .. }
                    | TypeConstraint::ManagedValue { .. }
            ),
            TypeConstraint::Float { .. } => matches!(
                lane.ty,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. }
                    | TypeConstraint::Unknown { .. }
            ),
            _ => false,
        }
    }

    /// C# `IsFieldOf` (:4947)。
    fn is_field_of(expression: &SemanticExpression, owner: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Self::same_stored_value(receiver, owner) || Self::is_field_of(receiver, owner),
            _ => false,
        }
    }

    // ---- 改写语句 (:8159) ----

    fn with_store_arguments(
        statement: &SemanticStatement,
        arguments: Vec<SemanticExpression>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name,
                access_width,
                value_count,
                zero_from,
                ..
            } => SemanticStatement::new(
                SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(arguments),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                statement.evidence.clone(),
            ),
            _ => statement.clone(),
        }
    }

    /// C# `RewriteStatement` (:8159)。
    fn rewrite_statement(
        &mut self,
        statement: &SemanticStatement,
        output: &mut Vec<SemanticStatement>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticStatement> {
        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            && let Some(direct) = self.dereferenced_store(statement)
        {
            return self.rewrite_statement(&direct, output, lookup);
        }
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. }
                if FrameVariableRecovery::try_store_access(statement, &self.resolver).is_some() =>
            {
                self.rewrite_store_statement(statement, output, lookup)
            }
            SemanticStatementKind::Expression { value }
                if matches!(value.kind, SemanticExpressionKind::Call { .. })
                    && self.try_structure_return_slot(value).is_some() =>
            {
                let target = self.try_structure_return_slot(value).unwrap();
                self.folded += 1;
                let rewritten_call =
                    self.rewrite_call_parts(&Self::call_without_structure_return(value), lookup);
                self.whole_assigned.insert(slot_local_id(&target));
                self.written_slots.insert(slot_local_id(&target));
                Some(Self::assign_stmt(
                    target.local,
                    rewritten_call,
                    &statement.evidence,
                ))
            }
            SemanticStatementKind::Assign {
                target: result,
                value,
            } if matches!(result.kind, SemanticExpressionKind::Local { .. })
                && matches!(value.kind, SemanticExpressionKind::Call { .. })
                && self.try_structure_return_slot(value).is_some() =>
            {
                let target = self.try_structure_return_slot(value).unwrap();
                self.folded += 1;
                let rewritten_call =
                    self.rewrite_call_parts(&Self::call_without_structure_return(value), lookup);
                self.whole_assigned.insert(slot_local_id(&target));
                self.written_slots.insert(slot_local_id(&target));
                let result_id = match &result.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => -1,
                };
                if result_id == slot_local_id(&target) {
                    Some(Self::assign_stmt(
                        target.local,
                        rewritten_call,
                        &statement.evidence,
                    ))
                } else {
                    output.push(Self::assign_stmt(
                        target.local.clone(),
                        rewritten_call,
                        &statement.evidence,
                    ));
                    Some(Self::assign_stmt(
                        (**result).clone(),
                        target.local,
                        &statement.evidence,
                    ))
                }
            }
            _ => Some(self.rewrite_generic(statement, lookup)),
        }
    }

    fn call_without_structure_return(call: &SemanticExpression) -> SemanticExpression {
        let mut cloned = call.clone();
        if let SemanticExpressionKind::Call {
            structure_return, ..
        } = &mut cloned.kind
        {
            *structure_return = None;
        }
        cloned
    }

    /// `RewriteStatement` 的 StoreIntrinsic 分支 (:8169-:8440)。
    fn rewrite_store_statement(
        &mut self,
        statement: &SemanticStatement,
        output: &mut Vec<SemanticStatement>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticStatement> {
        let (offset, values) = FrameVariableRecovery::try_store_access(statement, &self.resolver)?;
        let (store_name, store_arguments, access_width, zero_from) = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                zero_from,
                ..
            } => (name.clone(), arguments.to_vec(), *access_width, *zero_from),
            _ => return Some(statement.clone()),
        };
        let mut slot = self.slot_at(offset);
        if slot.is_none()
            && let Some(consumed) = self.slot_at_ignoring_consumed(offset)
            && consumed.start == offset
            && Self::writes_whole_slot(&values, &consumed.ty)
        {
            self.consumed.remove(&slot_local_id(&consumed));
            slot = Some(consumed);
        }
        if slot.is_none() {
            let straddling: Vec<SemanticExpression> =
                if store_name.as_ref() == "store.compound" && values.len() >= 2 {
                    values
                        .iter()
                        .map(|value| self.rewrite_expression(value, lookup))
                        .collect()
                } else {
                    Vec::new()
                };
            if store_name.as_ref() == "store.compound"
                && values.len() >= 2
                && let Some((lane_slots, lane_width)) =
                    self.lane_slots(statement, &straddling, offset)
                && lane_slots.iter().any(|lane| lane.is_some())
            {
                self.folded += 1;
                return Some(self.split_lane_store(
                    statement,
                    values.len(),
                    &straddling,
                    &lane_slots,
                    lane_width,
                    output,
                ));
            }
            if store_name.as_ref() == "store.compound"
                && values.len() >= 2
                && access_width > 0
                && access_width % values.len() as i32 == 0
                && (1..values.len()).any(|lane| {
                    self.slot_at(offset + lane as i64 * (access_width / values.len() as i32) as i64)
                        .is_some()
                })
                && self.trailing_lanes_fit(statement, &values, 0, offset)
            {
                self.folded += 1;
                return self.split_lanes(statement, &values, output, lookup);
            }
            self.record_spills(statement, offset, &values);
            let written: Vec<SemanticExpression> = values
                .iter()
                .map(|value| self.rewrite_expression(value, lookup))
                .collect();
            if written.iter().zip(values.iter()).all(|(a, b)| a == b) {
                return Some(statement.clone());
            }
            let mut arguments = written;
            arguments.extend(store_arguments[values.len()..].iter().cloned());
            return Some(Self::with_store_arguments(statement, arguments));
        }
        let slot = slot.unwrap();
        self.folded += 1;
        let rewritten_values: Vec<SemanticExpression> = values
            .iter()
            .map(|value| self.rewrite_expression(value, lookup))
            .collect();
        let relative = offset - slot.start;
        if !rewritten_values
            .iter()
            .all(|value| SemanticConstants::try_int64(value) == Some(0))
        {
            self.written_slots.insert(slot_local_id(&slot));
        }
        if slot.versioned && slot.is_scalar {
            if relative == 0
                && rewritten_values.len() == 1
                && store_name.as_ref() == "store.unknown"
                && let TypeConstraint::ManagedReference {
                    ty: Some(written_key),
                    ..
                } = &rewritten_values[0].ty
                && FrameVariableRecovery::same_type(written_key, &slot.ty)
            {
                self.whole_assigned.insert(slot_local_id(&slot));
                let value = rewritten_values[0].clone();
                output.push(Self::assign_stmt(
                    slot.local.clone(),
                    value,
                    &statement.evidence,
                ));
            }
            return Some(self.rewrite_generic(statement, lookup));
        }
        if slot.is_scalar
            && relative == 0
            && store_name.as_ref() == "store.compound"
            && rewritten_values.len() >= 2
            && let Some((lane_slots, lane_width)) =
                self.lane_slots(statement, &rewritten_values, offset)
        {
            return Some(self.split_lane_store(
                statement,
                values.len(),
                &rewritten_values,
                &lane_slots,
                lane_width,
                output,
            ));
        }
        // `str q0, [sp, #k]`：寄存器里那颗标量是这颗值类型槽的首字段，其余为 0。
        if relative == 0
            && zero_from > 0
            && rewritten_values.len() == 1
            && !slot.is_scalar
            && access_width as i64 >= slot.size
            && let TypeConstraint::Float { width: scalar_bits, .. } = &rewritten_values[0].ty
            && scalar_bits / 8 == zero_from
            && lookup.is_some_and(|lookup| {
                lookup
                    .find_instance_field(
                        &slot.ty,
                        0,
                        Some(&self.method.method.declaring_type),
                    )
                    .is_some_and(|head| {
                        matches!(&head.ty, TypeConstraint::Float { width: field_bits, .. } if field_bits == scalar_bits)
                    })
            })
            && self
                .zeroed_slots(slot.end(), (offset + access_width as i64 - slot.end()) as i32)
                .is_some()
        {
            let lookup = lookup.unwrap();
            let head = lookup
                .find_instance_field(&slot.ty, 0, Some(&self.method.method.declaring_type))
                .unwrap();
            let beyond = self
                .zeroed_slots(slot.end(), (offset + access_width as i64 - slot.end()) as i32)
                .unwrap_or_default();
            let zero = Self::constant(0, &statement.evidence);
            for other in &beyond {
                let value = if other.is_scalar {
                    FrameVariableRecovery::stored_into_scalar(
                        &other.local.ty,
                        &zero,
                        other.size as i32,
                    )
                } else {
                    Self::default_expr(other.local.ty.clone(), &statement.evidence)
                };
                output.push(Self::assign_stmt(
                    other.local.clone(),
                    value,
                    &statement.evidence,
                ));
            }
            self.whole_assigned.insert(slot_local_id(&slot));
            let new_object = SemanticExpression::new(
                SemanticExpressionKind::NewObject {
                    object_type: slot.ty.clone(),
                    arguments: Arc::from(vec![rewritten_values[0].clone()]),
                    parameter_types: Arc::from(vec![head.ty.clone()]),
                    members: Arc::from(vec![head.key.clone()]),
                    collection_items: Arc::from(Vec::new()),
                },
                TypeConstraint::ManagedValue {
                    ty: slot.ty.clone(),
                    evidence: statement.evidence.clone(),
                },
                statement.evidence.clone(),
            );
            return Some(Self::assign_stmt(
                slot.local.clone(),
                new_object,
                &statement.evidence,
            ));
        }
        let in_slot = Self::lanes_in_slot(statement, rewritten_values.len(), &slot);
        if relative == 0
            && (in_slot == values.len()
                || self.trailing_lanes_fit(statement, &rewritten_values, in_slot, offset))
            && let Some(whole) = Self::try_whole_stored_value(&rewritten_values[..in_slot], &slot)
            && self.wide_lanes_continue(statement, &rewritten_values, &slot, &whole, lookup)
            && self.completes_slot(statement, &slot, offset, &rewritten_values, &whole, lookup)
        {
            self.whole_assigned.insert(slot_local_id(&slot));
            let assigned = Self::assign_stmt(slot.local.clone(), whole, &statement.evidence);
            return if in_slot < values.len() {
                self.trailing_lanes(statement, &values, in_slot, assigned, output, lookup)
            } else {
                Some(assigned)
            };
        }
        if slot.is_scalar
            && relative == 0
            && matches!(store_name.as_ref(), "store.unknown" | "store.compound")
            && !rewritten_values.is_empty()
            && rewritten_values
                .iter()
                .all(|value| SemanticConstants::try_int64(value) == Some(0))
            && access_width as i64 > slot.size
            && let Some(zeroed) = self.zeroed_slots(offset, access_width)
            && !zeroed.is_empty()
            && (zeroed.len() > 1 || store_name.as_ref() == "store.compound")
        {
            for index in 0..zeroed.len().saturating_sub(1) {
                let target = &zeroed[index];
                let value = if target.is_scalar {
                    FrameVariableRecovery::stored_into_scalar(
                        &target.local.ty,
                        &rewritten_values[0],
                        target.size as i32,
                    )
                } else {
                    Self::default_expr(target.local.ty.clone(), &statement.evidence)
                };
                output.push(Self::assign_stmt(
                    target.local.clone(),
                    value,
                    &statement.evidence,
                ));
            }
            let last = zeroed.last().unwrap();
            let value = if last.is_scalar {
                FrameVariableRecovery::stored_into_scalar(
                    &last.local.ty,
                    &rewritten_values[0],
                    last.size as i32,
                )
            } else {
                Self::default_expr(last.local.ty.clone(), &statement.evidence)
            };
            return Some(Self::assign_stmt(
                last.local.clone(),
                value,
                &statement.evidence,
            ));
        }
        if slot.is_scalar
            && relative == 0
            && rewritten_values.len() == 1
            && self.multi_lane_loaded_starts.contains(&slot.start)
            && FrameVariableRecovery::stored_width(statement, &rewritten_values[0]) > slot.size
        {
            self.folded -= 1;
            let mut arguments = rewritten_values;
            arguments.extend(store_arguments[values.len()..].iter().cloned());
            return Some(Self::with_store_arguments(statement, arguments));
        }
        if slot.is_scalar
            && relative == 0
            && rewritten_values.len() == 1
            && store_name.as_ref() == "store.unknown"
        {
            return Some(Self::assign_stmt(
                slot.local.clone(),
                FrameVariableRecovery::stored_into_scalar(
                    &slot.local.ty,
                    &rewritten_values[0],
                    access_width,
                ),
                &statement.evidence,
            ));
        }
        if slot.is_scalar
            && relative == 0
            && rewritten_values.len() == 1
            && store_name.as_ref() == "store.compound"
            && SemanticConstants::try_int64(&rewritten_values[0]) == Some(0)
        {
            return Some(Self::assign_stmt(
                slot.local.clone(),
                FrameVariableRecovery::stored_into_scalar(
                    &slot.local.ty,
                    &rewritten_values[0],
                    slot.size as i32,
                ),
                &statement.evidence,
            ));
        }
        if !slot.is_scalar
            && relative == 0
            && rewritten_values.len() == 1
            && let TypeConstraint::ManagedValue {
                ty: written_type, ..
            } = &rewritten_values[0].ty
            && FrameVariableRecovery::same_type(written_type, &slot.ty)
            && self.completes_slot(
                statement,
                &slot,
                offset,
                &rewritten_values,
                &rewritten_values[0].clone(),
                lookup,
            )
        {
            self.whole_assigned.insert(slot_local_id(&slot));
            return Some(Self::assign_stmt(
                slot.local.clone(),
                rewritten_values[0].clone(),
                &statement.evidence,
            ));
        }
        if let Some(inside) = Self::lanes_on(statement, values.len(), &slot, relative)
            && inside < values.len()
        {
            return if self.trailing_lanes_fit(statement, &rewritten_values, inside, offset) {
                self.split_lanes(statement, &values, output, lookup)
            } else {
                self.split_lanes_keeping_mismatched(
                    statement,
                    &values,
                    &rewritten_values,
                    inside,
                    offset,
                    output,
                    lookup,
                )
            };
        }
        let compound_pair_lane: i64 = if store_name.as_ref() == "store.compound"
            && rewritten_values.len() == 2
            && access_width > 0
            && access_width % 2 == 0
        {
            (access_width / 2) as i64
        } else {
            0
        };
        if !slot.is_scalar
            && store_name.as_ref() == "store.compound"
            && rewritten_values.len() == 2
            && ((1..=8).contains(&compound_pair_lane)
                || (compound_pair_lane == 0
                    && rewritten_values
                        .iter()
                        .all(|value| FrameVariableRecovery::stored_width(statement, value) <= 8)))
        {
            let first = if compound_pair_lane > 0 {
                compound_pair_lane
            } else {
                FrameVariableRecovery::stored_width(statement, &rewritten_values[0])
            };
            let second = if compound_pair_lane > 0 {
                compound_pair_lane
            } else {
                FrameVariableRecovery::stored_width(statement, &rewritten_values[1])
            };
            output.push(Self::store_stmt(
                "store.unknown",
                vec![
                    rewritten_values[0].clone(),
                    slot.local.clone(),
                    Self::constant(relative, &statement.evidence),
                ],
                &statement.evidence,
                first as i32,
                1,
            ));
            return Some(Self::store_stmt(
                "store.unknown",
                vec![
                    rewritten_values[1].clone(),
                    slot.local.clone(),
                    Self::constant(relative + first, &statement.evidence),
                ],
                &statement.evidence,
                second as i32,
                1,
            ));
        }
        if relative == 0
            && rewritten_values.len() == 1
            && access_width as i64 > slot.size
            && let Some(tiled) =
                self.tiled_by_value_leaves(statement, &rewritten_values[0], offset, lookup)
            && tiled.len() >= 2
        {
            for index in 0..tiled.len() - 1 {
                output.push(tiled[index].clone());
            }
            return Some(tiled.last().unwrap().clone());
        }
        let mut arguments = rewritten_values;
        arguments.push(slot.local.clone());
        arguments.push(Self::constant(relative, &statement.evidence));
        Some(Self::with_store_arguments(statement, arguments))
    }

    /// C# `TiledByValueLeaves` (:8480)。
    ///
    /// NOTE(port): `AccessPathResolver` 在 Rust 侧持有 `Arc<dyn …>`，`lookup` 为借用形，
    /// 故用本地等价的带路径区间拆分（见 `pieces_with_path`）与填充判定（`is_padding_local`）。
    fn tiled_by_value_leaves(
        &mut self,
        store: &SemanticStatement,
        value: &SemanticExpression,
        offset: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<Vec<SemanticStatement>> {
        let lookup = lookup?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        if FrameVariableRecovery::is_type_parameter_key(owner) {
            return None;
        }
        let context = self.method.method.declaring_type.clone();
        let value_size = lookup.unboxed_instance_size(owner, Some(&context))?;
        let access_width = Self::store_access_width(store);
        if access_width as i64 > value_size as i64 {
            return None;
        }
        let end = offset + access_width as i64;
        let mut result: Vec<SemanticStatement> = Vec::new();
        let mut written: Vec<Slot> = Vec::new();
        let mut cursor = offset;
        while cursor < end {
            let covering = self.slot_at(cursor);
            let Some(covering) = covering else {
                let next = self
                    .static_slots
                    .iter()
                    .filter(|candidate| candidate.start > cursor && candidate.start < end)
                    .map(|candidate| candidate.start)
                    .min()
                    .unwrap_or(end);
                if !Self::is_padding_local(owner, cursor - offset, next - offset, lookup, &context)
                {
                    return None;
                }
                cursor = next;
                continue;
            };
            if covering.start == cursor
                && covering.end() > end
                && !covering.is_scalar
                && !covering.versioned
                && !written.is_empty()
                && let Some(tail) = Self::pieces_with_path(
                    owner,
                    cursor - offset,
                    (end - cursor) as i32,
                    lookup,
                    &context,
                )
                && !tail.is_empty()
                && tail.iter().all(|(piece_offset, piece_width, path)| {
                    !path.is_empty() && piece_offset + *piece_width as i64 <= end - offset
                })
            {
                for (piece_offset, piece_width, path) in &tail {
                    let projected = Self::projected(value, path, &store.evidence);
                    result.push(Self::store_stmt(
                        "store.unknown",
                        vec![
                            projected,
                            covering.local.clone(),
                            Self::constant(piece_offset - (cursor - offset), &store.evidence),
                        ],
                        &store.evidence,
                        *piece_width,
                        1,
                    ));
                }
                self.written_slots.insert(slot_local_id(&covering));
                break;
            }
            if covering.start != cursor || covering.end() > end || covering.versioned {
                if FrameVariableRecovery::trace_frame_enabled() {
                    eprintln!(
                        "[frame] 宽写不切 @{} 宽 {}：槽 {:?}@{}+{}（游标 {}，{:?}）",
                        offset,
                        access_width,
                        covering.ty,
                        covering.start,
                        covering.size,
                        cursor,
                        owner
                    );
                }
                return None;
            }
            let pieces = Self::pieces_with_path(
                owner,
                cursor - offset,
                covering.size as i32,
                lookup,
                &context,
            )?;
            if pieces.len() != 1 || pieces[0].1 as i64 != covering.size || pieces[0].2.is_empty() {
                if FrameVariableRecovery::trace_frame_enabled() {
                    eprintln!(
                        "[frame] 宽写不切 @{} 宽 {}：槽 {:?}@{}+{}（游标 {}，{:?}）",
                        offset,
                        access_width,
                        covering.ty,
                        covering.start,
                        covering.size,
                        cursor,
                        owner
                    );
                }
                return None;
            }
            let piece = &pieces[0];
            let leaf = piece.2.last().unwrap().ty.clone();
            let fits = if covering.is_scalar {
                match &leaf {
                    TypeConstraint::Float { width: bits, .. } => {
                        FrameVariableRecovery::is_float_primitive(&covering.ty)
                            && bits / 8 == covering.size as i32
                    }
                    TypeConstraint::Integer { width: bits, .. } => {
                        !FrameVariableRecovery::is_float_primitive(&covering.ty)
                            && bits / 8 == covering.size as i32
                    }
                    TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::NativePointer { .. } => {
                        !FrameVariableRecovery::is_float_primitive(&covering.ty)
                            && covering.size == 8
                    }
                    _ => false,
                }
            } else {
                matches!(&leaf, TypeConstraint::ManagedValue { ty: field_type, .. } if FrameVariableRecovery::same_type(field_type, &covering.ty))
            };
            if !fits {
                return None;
            }
            let projected = Self::projected(value, &piece.2, &store.evidence);
            result.push(Self::assign_stmt(
                covering.local.clone(),
                projected,
                &store.evidence,
            ));
            written.push(covering.clone());
            cursor = covering.end();
        }
        for target in &written {
            self.written_slots.insert(slot_local_id(target));
            if !target.is_scalar {
                self.whole_assigned.insert(slot_local_id(target));
            }
        }
        Some(result)
    }

    /// `TiledByValueLeaves` 内 `Projected` 局部函数 (:8584)。
    fn projected(
        value: &SemanticExpression,
        path: &[InstanceFieldBinding],
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let mut projected = value.clone();
        for binding in path {
            projected = SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: binding.key.clone(),
                    receiver: Some(Arc::new(projected)),
                    is_static: false,
                },
                binding.ty.clone(),
                evidence.clone(),
            );
        }
        projected
    }

    /// `AccessPathResolver.IsPadding` 的本地等价（`&dyn` lookup 形）。
    fn is_padding_local(
        owner: &TypeKey,
        start: i64,
        end: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        if let Some(size) = lookup.unboxed_instance_size(owner, Some(context))
            && end > size as i64
        {
            return false;
        }
        for offset in start..end {
            if lookup
                .find_instance_field(owner, offset, Some(context))
                .is_some()
                || !lookup
                    .instance_fields_at(owner, offset, Some(context))
                    .is_empty()
                || lookup
                    .find_enclosing_value_field(owner, offset, Some(context))
                    .is_some()
            {
                return false;
            }
        }
        true
    }

    /// `AccessPathResolver.PiecesInSpan` 的本地等价（带字段路径；单层展开、跨界值类型递归）。
    fn pieces_with_path(
        owner: &TypeKey,
        start: i64,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Vec<(i64, i32, Vec<InstanceFieldBinding>)>> {
        Self::pieces_with_path_depth(owner, start, width, lookup, context, 0)
    }

    fn pieces_with_path_depth(
        owner: &TypeKey,
        start: i64,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        depth: i32,
    ) -> Option<Vec<(i64, i32, Vec<InstanceFieldBinding>)>> {
        if depth > 6 || width <= 0 {
            return None;
        }
        let fields = lookup.complete_unboxed_instance_fields(owner, Some(context))?;
        if fields.is_empty() {
            return None;
        }
        let end = start + width as i64;
        let mut result: Vec<(i64, i32, Vec<InstanceFieldBinding>)> = Vec::new();
        for (offset, field) in &fields {
            let field_width =
                FrameVariableRecovery::zero_fill_field_bytes(&field.ty, lookup, Some(context))
                    .unwrap_or(0);
            let field_end = offset + field_width as i64;
            if field_end <= start || *offset >= end {
                continue;
            }
            if *offset >= start && field_end <= end {
                result.push((*offset, field_width, vec![field.clone()]));
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: inner, .. } = &field.ty
                && lookup.is_value_type(inner, Some(context)) == Some(true)
            {
                let from = (start - offset).max(0);
                let to = (end - offset).min(field_end - offset);
                let nested = Self::pieces_with_path_depth(
                    inner,
                    from,
                    (to - from) as i32,
                    lookup,
                    context,
                    depth + 1,
                )?;
                for (nested_offset, nested_width, nested_path) in nested {
                    let mut path = vec![field.clone()];
                    path.extend(nested_path);
                    result.push((offset + nested_offset, nested_width, path));
                }
                continue;
            }
            return None;
        }
        if result.is_empty() {
            None
        } else {
            Some(result)
        }
    }

    // ---- RewriteGeneric / 表达式改写族 (:8596-:9533) ----

    /// C# `RewriteGeneric` (:8596)。
    fn rewrite_generic(
        &mut self,
        statement: &SemanticStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                if let SemanticExpressionKind::Local {
                    id: addressed_id, ..
                } = &target.kind
                    && (self.out_of_bounds_anchors().contains(addressed_id)
                        || (self.resolver.is_address_definition(*addressed_id)
                            && self
                                .resolver
                                .try_offset(value)
                                .is_some_and(|address_offset| {
                                    self.versioned_slots
                                        .iter()
                                        .any(|slot| slot.contains(address_offset))
                                })))
                {
                    return statement.clone();
                }
                if let SemanticExpressionKind::Local { id: defined_id, .. } = &target.kind
                    && let Some(pair_origin) = self.try_pointer_pair_origin(value)
                {
                    self.pair_origins.insert(*defined_id, pair_origin);
                } else if let SemanticExpressionKind::Local { id: mixed_id, .. } = &target.kind
                    && let Some((origin, base, disp)) = self.try_mixed_pair_origin(value)
                {
                    self.mixed_pair_origins
                        .insert(*mixed_id, (origin, base, disp));
                }
                let new_target = if matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                    (**target).clone()
                } else {
                    self.rewrite_expression(target, lookup)
                };
                let new_value = self.rewrite_expression(value, lookup);
                if new_target == **target && new_value == **value {
                    statement.clone()
                } else {
                    Self::assign_stmt(new_target, new_value, &statement.evidence)
                }
            }
            SemanticStatementKind::Expression { value } => {
                let new_value = self.rewrite_expression(value, lookup);
                if new_value == **value {
                    statement.clone()
                } else {
                    SemanticStatement::new(
                        SemanticStatementKind::Expression {
                            value: Arc::new(new_value),
                        },
                        statement.evidence.clone(),
                    )
                }
            }
            SemanticStatementKind::Return {
                value: Some(returned),
            } => {
                let new_value = self.rewrite_expression(returned, lookup);
                if new_value == **returned {
                    statement.clone()
                } else {
                    SemanticStatement::new(
                        SemanticStatementKind::Return {
                            value: Some(Arc::new(new_value)),
                        },
                        statement.evidence.clone(),
                    )
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let new_value = self.rewrite_expression(value, lookup);
                if new_value == **value {
                    statement.clone()
                } else {
                    SemanticStatement::new(
                        SemanticStatementKind::Throw {
                            value: Arc::new(new_value),
                            runtime_raised: *runtime_raised,
                            is_rethrow: *is_rethrow,
                        },
                        statement.evidence.clone(),
                    )
                }
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                let rewritten = self.rewrite_arguments(arguments, lookup);
                if rewritten == arguments.to_vec() {
                    statement.clone()
                } else {
                    Self::with_store_arguments(statement, rewritten)
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let new_condition = self.rewrite_expression(condition, lookup);
                if new_condition == **condition {
                    statement.clone()
                } else {
                    SemanticStatement::new(
                        SemanticStatementKind::ConditionalBranch {
                            condition: Arc::new(new_condition),
                            true_block: *true_block,
                            false_block: *false_block,
                        },
                        statement.evidence.clone(),
                    )
                }
            }
            SemanticStatementKind::IndirectBranch { target } => {
                let new_target = self.rewrite_expression(target, lookup);
                if new_target == **target {
                    statement.clone()
                } else {
                    SemanticStatement::new(
                        SemanticStatementKind::IndirectBranch {
                            target: Arc::new(new_target),
                        },
                        statement.evidence.clone(),
                    )
                }
            }
            _ => statement.clone(),
        }
    }

    /// C# `LaterSlotInLoad` (:8676)。
    fn later_slot_in_load(&self, slot: &Slot, width: i32) -> bool {
        let end = slot.start + width as i64;
        self.slots
            .iter()
            .any(|other| other.start > slot.start && other.start < end)
    }

    /// C# `TryDereferencedAccess` (:8687)。
    fn try_dereferenced_access(&self, arguments: &[SemanticExpression]) -> Option<i64> {
        if arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &arguments[0].kind else {
            return None;
        };
        if name.as_ref() != "load.unknown" {
            return None;
        }
        let (cell_offset, width) =
            FrameVariableRecovery::try_load_access(&arguments[0], &self.resolver)?;
        if width != 8 {
            return None;
        }
        let pointed_id = *self.spills.get(&cell_offset)?;
        let pointed = self
            .slots
            .iter()
            .find(|slot| slot_local_id(slot) == pointed_id)?;
        let displacement = if arguments.len() == 2 {
            SemanticConstants::try_int64(&arguments[1])?
        } else {
            0
        };
        Some(pointed.start + displacement)
    }

    /// C# `DereferencedStore` (:8712)。
    fn dereferenced_store(&self, store: &SemanticStatement) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &store.kind else {
            return None;
        };
        let has_displacement = arguments.len() >= 3
            && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some();
        let address_index = arguments.len() - if has_displacement { 2 } else { 1 };
        if address_index < 1 {
            return None;
        }
        let offset = self.try_dereferenced_access(&arguments[address_index..])?;
        if self.slot_at(offset).is_none() {
            return None;
        }
        let mut new_arguments: Vec<SemanticExpression> = arguments[..address_index].to_vec();
        new_arguments.push(Self::frame_address(offset, &store.evidence));
        Some(Self::with_store_arguments(store, new_arguments))
    }

    /// C# `FrameAddress` (:8728)。
    fn frame_address(offset: i64, evidence: &EvidenceSet) -> SemanticExpression {
        let integer_ty = TypeConstraint::Integer {
            width: 64,
            signedness: Signedness::Unknown,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Unknown {
                        reason: Arc::from(format!("{LIVE_IN_PREFIX}sp#0")),
                        address: None,
                    },
                    integer_ty.clone(),
                    evidence.clone(),
                )),
                right: Arc::new(Self::constant(offset, evidence)),
            },
            integer_ty,
            evidence.clone(),
        )
    }

    /// C# `TryPointerPairPart` (:8740)。
    ///
    /// NOTE(port): `RegisterLanes.LaneBytes` 在 Rust 侧为 8（见 `StrandedReadSlots` 既有约定）。
    fn try_pointer_pair_part(&self, expression: &SemanticExpression) -> Option<SemanticExpression> {
        let (parent, lane, access_width) = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => (
                arguments[0].clone(),
                SemanticConstants::try_int64(&arguments[1])?,
                *access_width,
            ),
            _ => return None,
        };
        if let Some(origin) = self.try_pointer_pair_origin(&parent)
            && let Some(direct) = self.try_pointer_pair_lane(origin, 16, lane)
        {
            return Some(direct);
        }
        if let SemanticExpressionKind::Local { id, .. } = &parent.kind
            && let Some(origin) = self.pair_origins.get(id).copied()
            && let Some(saved) = self.try_pointer_pair_lane(origin, 16, lane)
        {
            return Some(saved);
        }
        const LANE_BYTES: i64 = 8;
        if matches!(lane, 0 | 1) && access_width == LANE_BYTES as i32 {
            let mixed = self.try_mixed_pair_origin(&parent).or_else(|| {
                if let SemanticExpressionKind::Local { id, .. } = &parent.kind {
                    self.mixed_pair_origins.get(id).cloned()
                } else {
                    None
                }
            });
            if let Some((origin, mixed_base, mixed_disp)) = mixed {
                let at = origin + lane * LANE_BYTES;
                let lane_value = if self.is_pointer_slot(at) {
                    self.slot_at(at)?.local.clone()
                } else {
                    let lane_disp = mixed_disp + lane * LANE_BYTES;
                    let load_args = if lane_disp == 0 {
                        vec![mixed_base]
                    } else {
                        vec![mixed_base, Self::constant(lane_disp, &expression.evidence)]
                    };
                    SemanticExpression::new(
                        SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                            name: Arc::from("load.unknown"),
                            arguments: Arc::from(load_args),
                            access: None,
                            is_slot_address: false,
                            access_width: LANE_BYTES as i32,
                            structure_return: None,
                            calls_resolved_method: false,
                            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                            usage_method: None,
                            usage_field: None,
                        },
                        expression.ty.clone(),
                        expression.evidence.clone(),
                    )
                };
                return Some(lane_value);
            }
        }
        None
    }

    /// C# `TryMixedPairOrigin` (:8803)。
    fn try_mixed_pair_origin(
        &self,
        expression: &SemanticExpression,
    ) -> Option<(i64, SemanticExpression, i64)> {
        let (load_base, load_disp) = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound" && matches!(arguments.len(), 1 | 2) => {
                let disp = if arguments.len() == 2 {
                    SemanticConstants::try_int64(&arguments[1])?
                } else {
                    0
                };
                (arguments[0].clone(), disp)
            }
            _ => return None,
        };
        let (origin, width) = FrameVariableRecovery::try_load_access(expression, &self.resolver)?;
        if width != 16 {
            return None;
        }
        const LANE_BYTES: i64 = 8;
        let first_is_slot = self.is_pointer_slot(origin);
        if first_is_slot == self.is_pointer_slot(origin + LANE_BYTES) {
            return None;
        }
        let other = if first_is_slot {
            origin + LANE_BYTES
        } else {
            origin
        };
        if self.slot_at(other).is_some() {
            return None;
        }
        Some((origin, load_base, load_disp))
    }

    /// C# `TryPointerPairOrigin` (:8834)。
    fn try_pointer_pair_origin(&self, expression: &SemanticExpression) -> Option<i64> {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound") => {}
            _ => return None,
        }
        let (origin, width) = FrameVariableRecovery::try_load_access(expression, &self.resolver)?;
        (self.try_pointer_pair_lane(origin, width, 0).is_some()
            && self.try_pointer_pair_lane(origin, width, 1).is_some())
        .then_some(origin)
    }

    /// C# `TryPointerPairLane` (:8848)。
    fn try_pointer_pair_lane(
        &self,
        load_offset: i64,
        width: i32,
        lane: i64,
    ) -> Option<SemanticExpression> {
        if width < 16 || !(0..=1).contains(&lane) {
            return None;
        }
        if !self.is_pointer_slot(load_offset) || !self.is_pointer_slot(load_offset + 8) {
            return None;
        }
        self.slot_at(load_offset + lane * 8).map(|slot| slot.local)
    }

    /// C# `IsPointerSlot` (:8863)。
    fn is_pointer_slot(&self, offset: i64) -> bool {
        self.slot_at(offset)
            .is_some_and(|slot| slot.is_scalar && slot.size == 8 && slot.start == offset)
    }

    /// C# `TryLaneNeighbourSlot` (:7311)。
    fn try_lane_neighbour_slot(
        &self,
        expression: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let (lane_base, address_delta, lane_read, lane_bytes, lane_width_known) =
            match &expression.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => {
                    let lane_index = SemanticConstants::try_int64(&arguments[1])?;
                    if !(0..=7).contains(&lane_index) {
                        return None;
                    }
                    let lane_bytes = if matches!(access_width, 4 | 8) {
                        *access_width as i64
                    } else {
                        4
                    };
                    (
                        arguments[0].clone(),
                        lane_bytes * lane_index,
                        true,
                        lane_bytes,
                        matches!(access_width, 4 | 8),
                    )
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && arguments.len() >= 2 =>
                {
                    let byte_offset = SemanticConstants::try_int64(&arguments[1])?;
                    (arguments[0].clone(), byte_offset, false, 4, false)
                }
                _ => return None,
            };
        let mut owner: Option<Slot> = None;
        let mut origin: Option<i64> = None;
        if let SemanticExpressionKind::Local { id, .. } = &lane_base.kind {
            owner = self.slot_of_local(*id);
            if let Some(owner_slot) = &owner {
                origin = Some(owner_slot.start);
            } else if let Some(definition) = self.resolver.try_definition(*id) {
                let loaded = if lane_read
                    && matches!(&definition.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                {
                    FrameVariableRecovery::try_load_access(definition, &self.resolver)
                        .map(|(loaded_offset, _)| loaded_offset)
                } else {
                    None
                };
                origin = loaded.or_else(|| self.resolver.try_offset(definition));
            }
        } else if let Some(direct) = self.resolver.try_offset(&lane_base) {
            origin = Some(direct);
        }
        let start = origin?;
        let address = start + address_delta;
        if lane_read
            && lane_width_known
            && let Some(exact) = self.slot_at(address)
            && exact.start == address
            && exact.end() - exact.start == lane_bytes
        {
            return Some(exact.local);
        }
        if owner.as_ref().is_some_and(|owner| owner.contains(address)) {
            return None;
        }
        if lane_read
            && let Some(enclosing) = self.slot_at(address)
            && !enclosing.is_scalar
            && !owner.as_ref().is_some_and(|o| Self::slot_eq(&enclosing, o))
            && !self
                .slot_at(start)
                .is_some_and(|at_start| Self::slot_eq(&enclosing, &at_start))
            && ((FrameVariableRecovery::type_byte_width(&expression.ty) == 4
                && matches!(
                    expression.ty,
                    TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
                ))
                || (matches!(expression.ty, TypeConstraint::Unknown { .. })
                    && matches!(
                        &expression.kind,
                        SemanticExpressionKind::RuntimeIntrinsic {
                            access_width: 4,
                            ..
                        }
                    )))
            && address + 4 <= enclosing.end()
        {
            return Some(SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("load.unknown"),
                    arguments: Arc::from(vec![
                        enclosing.local.clone(),
                        Self::constant(address - enclosing.start, &expression.evidence),
                    ]),
                    access: None,
                    is_slot_address: false,
                    access_width: 4,
                    structure_return: None,
                    calls_resolved_method: false,
                    float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                    argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                    usage_method: None,
                    usage_field: None,
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            ));
        }
        let candidate = self.slot_at(address)?;
        if candidate.start != address
            || !candidate.is_scalar
            || candidate.end() - candidate.start > 8
            || owner.as_ref().is_some_and(|o| Self::slot_eq(&candidate, o))
        {
            return None;
        }
        Some(candidate.local)
    }

    /// C# `RewriteExpression` (:8867)。
    fn rewrite_expression(
        &mut self,
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        if matches!(expression.kind, SemanticExpressionKind::Constant { .. }) {
            return expression.clone();
        }
        if let Some(pair_lane) = self.try_pointer_pair_part(expression) {
            self.folded += 1;
            return pair_lane;
        }
        let is_load = matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"));
        if is_load
            && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind
            && let Some(pointed_offset) = self.try_dereferenced_access(arguments)
            && self.slot_at(pointed_offset).is_some()
        {
            let mut through = expression.clone();
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut through.kind {
                *arguments = Arc::from(vec![Self::frame_address(
                    pointed_offset,
                    &expression.evidence,
                )]);
            }
            return self.rewrite_expression(&through, lookup);
        }
        if is_load
            && let Some((load_offset, width)) =
                FrameVariableRecovery::try_load_access(expression, &self.resolver)
        {
            if let Some(slot) = self.slot_at(load_offset) {
                self.folded += 1;
                let relative = load_offset - slot.start;
                if slot.is_scalar && relative == 0 && width as i64 <= slot.size {
                    return slot.local;
                }
                if slot.is_scalar
                    && relative == 0
                    && width as i64 > slot.size
                    && let Some(low) = self.try_pointer_pair_lane(load_offset, width, 0)
                {
                    return low;
                }
                if slot.is_scalar
                    && relative == 0
                    && matches!(slot.size, 1 | 2 | 4)
                    && width as i64 > slot.size
                    && width <= 8
                    && !self.later_slot_in_load(&slot, width)
                {
                    return slot.local;
                }
                if slot.is_scalar
                    && relative == 0
                    && FrameVariableRecovery::is_float_primitive(&slot.ty)
                    && width as i64 > slot.size
                    && width <= 16
                    && !self.later_slot_in_load(&slot, width)
                    && !self.vector_stored_starts.contains(&slot.start)
                    && !self.multi_lane_loaded_starts.contains(&slot.start)
                {
                    return slot.local;
                }
                if !slot.is_scalar && relative == 0 && width as i64 == slot.size {
                    return slot.local;
                }
                if !slot.is_scalar
                    && relative == 0
                    && slot.size > 0
                    && slot.size <= 8
                    && width as i64 >= slot.size
                    && !self.later_slot_in_load(&slot, width)
                {
                    return slot.local;
                }
                if slot.is_scalar
                    && (!FrameVariableRecovery::is_primitive(&slot.ty)
                        || self.later_slot_in_load(&slot, width)
                        || (width > 0
                            && relative + width as i64 > slot.size
                            && !(relative == 0
                                && FrameVariableRecovery::is_float_primitive(&slot.ty)
                                && self.vector_stored_starts.contains(&slot.start))))
                {
                    self.folded -= 1;
                    return expression.clone();
                }
                // 标量浮点槽被更宽的读命中、又因整条向量写过而没在上面直接收成槽局部：
                // 读回的仍是这颗槽的值（低 4 字节），`load.compound(槽局部, 0)` 没有哪一趟再收，
                // 直接给槽局部（高 lane 有人用时 multi_lane_loaded_starts 会挡住）。
                if slot.is_scalar
                    && relative == 0
                    && FrameVariableRecovery::is_float_primitive(&slot.ty)
                    && !self.multi_lane_loaded_starts.contains(&slot.start)
                {
                    return slot.local;
                }
                let mut load = expression.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut load.kind {
                    *arguments = Arc::from(vec![
                        slot.local.clone(),
                        Self::constant(relative, &expression.evidence),
                    ]);
                }
                return load;
            }
            if width == 8
                && let Some(spilled) = self.spills.get(&load_offset).copied()
                && let Some(pointed) = self
                    .slots
                    .iter()
                    .find(|candidate| slot_local_id(candidate) == spilled && !candidate.is_scalar)
            {
                self.folded += 1;
                return pointed.local.clone();
            }
            return expression.clone();
        }
        if let Some(offset) = self.resolver.try_offset(expression)
            && let Some(addressed) = self.slot_at(offset)
        {
            if addressed.is_scalar {
                return expression.clone();
            }
            self.folded += 1;
            let relative = offset - addressed.start;
            if relative == 0 {
                return addressed.local;
            }
            return SemanticExpression::new(
                SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("ptr.add"),
                    arguments: Arc::from(vec![
                        addressed.local.clone(),
                        Self::constant(relative, &expression.evidence),
                    ]),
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
                TypeConstraint::NativePointer {
                    pointee: None,
                    address_space: MemoryRegion::Stack,
                    evidence: expression.evidence.clone(),
                },
                expression.evidence.clone(),
            );
        }
        if let Some(lane_neighbour) = self.try_lane_neighbour_slot(expression) {
            self.folded += 1;
            return lane_neighbour;
        }
        if self.resolver.try_offset(expression).is_some() {
            return expression.clone();
        }
        match &expression.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let next = self.rewrite_expression(receiver, lookup);
                if next == **receiver {
                    expression.clone()
                } else {
                    let mut cloned = expression.clone();
                    if let SemanticExpressionKind::Field { receiver, .. } = &mut cloned.kind {
                        *receiver = Some(Arc::new(next));
                    }
                    cloned
                }
            }
            SemanticExpressionKind::Binary { .. } => self.rewrite_binary(expression, lookup),
            SemanticExpressionKind::Unary { operand, .. } => {
                let next = self.rewrite_expression(operand, lookup);
                if next == **operand {
                    expression.clone()
                } else {
                    let mut cloned = expression.clone();
                    if let SemanticExpressionKind::Unary { operand, .. } = &mut cloned.kind {
                        *operand = Arc::new(next);
                    }
                    cloned
                }
            }
            SemanticExpressionKind::Call { .. } => self.rewrite_call_parts(expression, lookup),
            SemanticExpressionKind::RuntimeIntrinsic { .. } => {
                self.rewrite_intrinsic(expression, lookup)
            }
            SemanticExpressionKind::NewObject { .. } => self.rewrite_new_object(expression, lookup),
            SemanticExpressionKind::NewArray { .. } => self.rewrite_new_array(expression, lookup),
            SemanticExpressionKind::Await { expression: inner } => {
                let next = self.rewrite_expression(inner, lookup);
                if next == **inner {
                    expression.clone()
                } else {
                    let mut cloned = expression.clone();
                    if let SemanticExpressionKind::Await { expression, .. } = &mut cloned.kind {
                        *expression = Arc::new(next);
                    }
                    cloned
                }
            }
            SemanticExpressionKind::ArrayElement { .. } => self.rewrite_element(expression, lookup),
            SemanticExpressionKind::Lambda { .. } => self.rewrite_lambda(expression, lookup),
            _ => expression.clone(),
        }
    }

    /// C# `RewriteIntrinsic` (:9043)。
    ///
    /// NOTE(port): C# 还看 `RuntimeIntrinsic.Operation is not null`；Rust IR 无该字段，
    /// 只按 `call.` 前缀触发 `BindScalarCallArguments`。
    fn rewrite_intrinsic(
        &mut self,
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let (name, arguments, structure_return) = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                structure_return,
                ..
            } => (name.clone(), arguments.to_vec(), structure_return.clone()),
            _ => return expression.clone(),
        };
        let mut rewritten = self.rewrite_arguments(&arguments, lookup);
        if name.as_ref().starts_with("call.") {
            rewritten = self.bind_scalar_call_arguments(&arguments, &rewritten);
        }
        let new_structure = structure_return
            .as_ref()
            .map(|pending| self.rewrite_expression(pending, lookup));
        let structure_unchanged = match (&structure_return, &new_structure) {
            (None, None) => true,
            (Some(original), Some(rewritten)) => rewritten == &**original,
            _ => false,
        };
        if rewritten == arguments && structure_unchanged {
            return expression.clone();
        }
        let mut cloned = expression.clone();
        if let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            structure_return,
            ..
        } = &mut cloned.kind
        {
            *arguments = Arc::from(rewritten);
            *structure_return = new_structure.map(Arc::new);
        }
        cloned
    }

    /// C# `RewriteNewObject` (:9059)。
    fn rewrite_new_object(
        &mut self,
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let (arguments, parameter_types, object_type) = match &expression.kind {
            SemanticExpressionKind::NewObject {
                arguments,
                parameter_types,
                object_type,
                ..
            } => (
                arguments.to_vec(),
                parameter_types.to_vec(),
                object_type.clone(),
            ),
            _ => return expression.clone(),
        };
        let rewritten_args = self.rewrite_arguments(&arguments, lookup);
        let rewritten_args = self.bind_scalar_call_arguments(&arguments, &rewritten_args);
        let rewritten_args = self.leading_field_arguments(
            &arguments,
            rewritten_args,
            &parameter_types,
            Some(&object_type),
            lookup,
        );
        if rewritten_args == arguments {
            expression.clone()
        } else {
            let mut cloned = expression.clone();
            if let SemanticExpressionKind::NewObject { arguments, .. } = &mut cloned.kind {
                *arguments = Arc::from(rewritten_args);
            }
            cloned
        }
    }

    /// C# `BindScalarCallArguments` (:9068)。
    fn bind_scalar_call_arguments(
        &mut self,
        original: &[SemanticExpression],
        rewritten: &[SemanticExpression],
    ) -> Vec<SemanticExpression> {
        let mut result = rewritten.to_vec();
        for index in 0..result.len() {
            if result[index] == original[index]
                && let Some(argument_offset) = self.resolver.try_offset(&original[index])
                && let Some(argument_slot) = self.slot_at(argument_offset)
                && argument_slot.is_scalar
                && argument_slot.start == argument_offset
            {
                self.folded += 1;
                result[index] = argument_slot.local;
            }
        }
        result
    }

    /// C# `RewriteBinary` (:9088)。
    fn rewrite_binary(
        &mut self,
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let (operator, left, right) = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => (operator.clone(), (**left).clone(), (**right).clone()),
            _ => return expression.clone(),
        };
        let dynamic_alloca = matches!(operator.as_ref(), "-" | "sub")
            && !matches!(right.kind, SemanticExpressionKind::Constant { .. })
            && matches!(left.kind, SemanticExpressionKind::Local { .. })
            && self.resolver.try_offset(&left).is_some();
        let new_left = if dynamic_alloca {
            left.clone()
        } else {
            self.rewrite_expression(&left, lookup)
        };
        let new_right = self.rewrite_expression(&right, lookup);
        if new_left == left && new_right == right {
            expression.clone()
        } else {
            let mut cloned = expression.clone();
            if let SemanticExpressionKind::Binary { left, right, .. } = &mut cloned.kind {
                *left = Arc::new(new_left);
                *right = Arc::new(new_right);
            }
            cloned
        }
    }

    /// C# `ZeroedSlots` (:9156)。
    fn zeroed_slots(&self, offset: i64, width: i32) -> Option<Vec<Slot>> {
        let mut covered: Vec<Slot> = Vec::new();
        let end = offset + width as i64;
        let mut position = offset;
        while position < end {
            if let Some(next) = self.slot_at(position) {
                if next.versioned || next.start != position || next.size <= 0 || next.end() > end {
                    return None;
                }
                position = next.end();
                covered.push(next);
                continue;
            }
            if self.slots.iter().any(|other| other.contains(position)) {
                return None;
            }
            position += 1;
        }
        Some(covered)
    }

    /// C# `CoveredScalarSlots` (:9186)。
    fn covered_scalar_slots(&self, offset: i64, width: i64) -> Option<Vec<Slot>> {
        let mut covered: Vec<Slot> = Vec::new();
        let mut start = offset;
        while start < offset + width {
            let next = self.slot_at(start)?;
            if !next.is_scalar || next.versioned || next.start != start || next.size <= 0 {
                return None;
            }
            start += next.size;
            covered.push(next);
        }
        (start == offset + width).then_some(covered)
    }

    /// C# `LaneSlots` (:9210)。
    fn lane_slots(
        &self,
        store: &SemanticStatement,
        values: &[SemanticExpression],
        offset: i64,
    ) -> Option<(Vec<Option<Vec<Slot>>>, i64)> {
        if values.is_empty() {
            return None;
        }
        let access_width = Self::store_access_width(store);
        let width: i64 = if access_width > 0 && access_width % values.len() as i32 == 0 {
            (access_width / values.len() as i32) as i64
        } else {
            FrameVariableRecovery::stored_width(store, &values[0])
        };
        if width <= 0
            || values.iter().any(|value| {
                access_width <= 0 && FrameVariableRecovery::stored_width(store, value) != width
            })
        {
            return None;
        }
        let mut lanes: Vec<Option<Vec<Slot>>> = Vec::with_capacity(values.len());
        for lane in 0..values.len() {
            let start = offset + lane as i64 * width;
            if let Some(lane_slot) = self.slot_at(start)
                && lane_slot.is_scalar
                && !lane_slot.versioned
                && lane_slot.start == start
                && (lane_slot.size == width
                    || (width == 16
                        && FrameVariableRecovery::is_float_primitive(&lane_slot.ty)
                        && lane_slot.size < width
                        && !self.later_slot_in_load(&lane_slot, width as i32)))
            {
                lanes.push(Some(vec![lane_slot]));
                continue;
            }
            if SemanticConstants::try_int64(&values[lane]) == Some(0)
                && let Some(zeroed) = self.covered_scalar_slots(start, width)
                && zeroed.len() > 1
            {
                lanes.push(Some(zeroed));
                continue;
            }
            if !self
                .slots
                .iter()
                .any(|slot| slot.start < start + width && start < slot.end())
            {
                lanes.push(None);
                continue;
            }
            return None;
        }
        Some((lanes, width))
    }

    /// C# `SplitLaneStore` (:9259)。
    fn split_lane_store(
        &mut self,
        store: &SemanticStatement,
        value_count: usize,
        rewritten_values: &[SemanticExpression],
        lane_slots: &[Option<Vec<Slot>>],
        lane_width: i64,
        output: &mut Vec<SemanticStatement>,
    ) -> SemanticStatement {
        let mut split: Vec<SemanticStatement> = Vec::with_capacity(lane_slots.len());
        for (lane, covering) in lane_slots.iter().enumerate() {
            match covering {
                None => {
                    split.push(Self::frame_lane_store(
                        store,
                        value_count,
                        &rewritten_values[lane],
                        lane as i64 * lane_width,
                        lane_width as i32,
                    ));
                }
                Some(covering_slots) => {
                    for lane_slot in covering_slots {
                        if SemanticConstants::try_int64(&rewritten_values[lane]) != Some(0) {
                            self.written_slots.insert(slot_local_id(lane_slot));
                        }
                        split.push(Self::assign_stmt(
                            lane_slot.local.clone(),
                            FrameVariableRecovery::stored_into_scalar(
                                &lane_slot.local.ty,
                                &rewritten_values[lane],
                                lane_slot.size as i32,
                            ),
                            &store.evidence,
                        ));
                    }
                }
            }
        }
        let last_index = split.len() - 1;
        output.extend(split[..last_index].iter().cloned());
        split[last_index].clone()
    }

    /// C# `RewriteCallParts` (:9315)。
    fn rewrite_call_parts(
        &mut self,
        call: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let (method, receiver, arguments, parameter_types, structure_return) = match &call.kind {
            SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                parameter_types,
                structure_return,
                ..
            } => (
                method.clone(),
                receiver.clone(),
                arguments.to_vec(),
                parameter_types.to_vec(),
                structure_return.clone(),
            ),
            _ => return call.clone(),
        };
        let mut new_receiver = receiver
            .as_ref()
            .map(|existing| self.rewrite_expression(existing, lookup));
        if let Some(frame_this) = &receiver
            && new_receiver
                .as_ref()
                .is_some_and(|new| new == frame_this.as_ref())
            && let Some(receiver_offset) = self.resolver.try_offset(frame_this)
            && let Some(receiver_slot) = self.slot_at(receiver_offset)
            && receiver_slot.is_scalar
            && receiver_slot.start == receiver_offset
            && FrameVariableRecovery::is_primitive(&receiver_slot.ty)
        {
            new_receiver = Some(receiver_slot.local.clone());
        }
        if let Some(original) = &receiver
            && let Some(this_offset) = self.resolver.try_offset(original)
            && let Some(this_slot) = self.slot_at(this_offset)
        {
            let id = slot_local_id(&this_slot);
            self.written_slots.insert(id);
        }
        let new_structure = structure_return
            .as_ref()
            .map(|slot| self.rewrite_expression(slot, lookup));
        let mut new_arguments = self.rewrite_arguments(&arguments, lookup);
        for index in 0..new_arguments.len() {
            if new_arguments[index] == arguments[index]
                && let Some(argument_offset) = self.resolver.try_offset(&arguments[index])
                && let Some(argument_slot) = self.slot_at(argument_offset)
                && argument_slot.is_scalar
                && argument_slot.start == argument_offset
            {
                new_arguments[index] = argument_slot.local;
            }
        }
        let declaring = method.as_ref().map(|m| m.declaring_type.clone());
        new_arguments = self.leading_field_arguments(
            &arguments,
            new_arguments,
            &parameter_types,
            declaring.as_ref(),
            lookup,
        );
        let new_parameter_types = self.by_ref_parameter_types(call, &new_arguments, lookup);
        let structure_unchanged = match (&structure_return, &new_structure) {
            (None, None) => true,
            (Some(original), Some(rewritten)) => rewritten == &**original,
            _ => false,
        };
        if new_receiver.as_ref() == receiver.as_deref()
            && structure_unchanged
            && new_arguments == arguments
            && new_parameter_types == parameter_types
        {
            return call.clone();
        }
        let mut cloned = call.clone();
        if let SemanticExpressionKind::Call {
            receiver,
            structure_return,
            arguments,
            parameter_types,
            ..
        } = &mut cloned.kind
        {
            *receiver = new_receiver.map(Arc::new);
            *structure_return = new_structure.map(Arc::new);
            *arguments = Arc::from(new_arguments);
            *parameter_types = Arc::from(new_parameter_types);
        }
        cloned
    }

    /// C# `ClosedParameter` (:9398)。
    fn closed_parameter(declared: &TypeConstraint, owner: Option<&TypeKey>) -> Option<TypeKey> {
        match declared {
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedReference { ty: Some(open), .. }
                if super::shared_generic_use_folding::SharedGenericUseFolding::is_type_parameter(open) =>
            {
                let owner = owner?;
                if !owner.is_constructed() {
                    return None;
                }
                let position = Self::type_parameter_position(&open.name)?;
                owner.generic_arguments.get(position).cloned()
            }
            _ => None,
        }
    }

    /// C# `TypeParameterPosition` (:9408)。
    fn type_parameter_position(name: &str) -> Option<usize> {
        if name == "T" {
            Some(0)
        } else if name.len() > 1 {
            name[1..].parse::<usize>().ok()
        } else {
            None
        }
    }

    /// C# `LeadingFieldArguments` (:9366)。
    fn leading_field_arguments(
        &self,
        original: &[SemanticExpression],
        rewritten: Vec<SemanticExpression>,
        parameter_types: &[TypeConstraint],
        declaring: Option<&TypeKey>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Vec<SemanticExpression> {
        let Some(lookup) = lookup else {
            return rewritten;
        };
        if parameter_types.is_empty() || original.len() != rewritten.len() {
            return rewritten;
        }
        let mut result = rewritten;
        for index in 0..result.len().min(parameter_types.len()) {
            let SemanticExpressionKind::Local { id: local_id, .. } = &result[index].kind else {
                continue;
            };
            let local_id = *local_id;
            let local = result[index].clone();
            let Some(offset) = self.resolver.try_offset(&original[index]) else {
                continue;
            };
            let Some(slot) = self.slot_at(offset) else {
                continue;
            };
            if slot.is_scalar || slot.start != offset || slot_local_id(&slot) != local_id {
                continue;
            }
            let Some(parameter) = Self::closed_parameter(&parameter_types[index], declaring) else {
                continue;
            };
            if FrameVariableRecovery::same_type(&parameter, &slot.ty) {
                continue;
            }
            let Some(field) = lookup.find_instance_field(&slot.ty, 0, None) else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: field_type, .. } = &field.ty else {
                continue;
            };
            if !FrameVariableRecovery::same_type(field_type, &parameter) {
                continue;
            }
            result[index] = SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: field.key.clone(),
                    receiver: Some(Arc::new(local.clone())),
                    is_static: false,
                },
                field.ty.clone(),
                local.evidence.clone(),
            );
        }
        result
    }

    /// C# `ByRefParameterTypes` (:9418)。
    fn by_ref_parameter_types(
        &mut self,
        call: &SemanticExpression,
        rewritten_arguments: &[SemanticExpression],
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Vec<TypeConstraint> {
        let (arguments, parameter_types) = match &call.kind {
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => (arguments.to_vec(), parameter_types.to_vec()),
            _ => return Vec::new(),
        };
        if arguments.is_empty() {
            return parameter_types;
        }
        let pointers = lookup.map(|lookup| {
            FrameVariableRecovery::declared_pointer_parameters(&Arc::new(call.clone()), lookup)
        });
        let mut builder: Option<Vec<TypeConstraint>> = None;
        for index in 0..arguments.len() {
            let Some(offset) = self.resolver.try_offset(&arguments[index]) else {
                continue;
            };
            let Some(slot) = self.slot_at(offset) else {
                continue;
            };
            if let Some(Some(declared_pointers)) = &pointers
                && declared_pointers.get(index).copied() == Some(true)
            {
                continue;
            }
            let existing = parameter_types.get(index);
            if matches!(existing, Some(TypeConstraint::ManagedByRef { .. })) {
                continue;
            }
            if matches!(
                existing,
                Some(
                    TypeConstraint::ManagedValue { .. }
                        | TypeConstraint::Integer { .. }
                        | TypeConstraint::Float { .. }
                )
            ) {
                continue;
            }
            if builder.is_none() {
                builder = Some(if parameter_types.is_empty() {
                    vec![TypeConstraint::unknown(call.evidence.clone()); arguments.len()]
                } else {
                    parameter_types.clone()
                });
            }
            let builder = builder.as_mut().unwrap();
            while builder.len() < arguments.len() {
                builder.push(TypeConstraint::unknown(call.evidence.clone()));
            }
            let direction = if self.written_slots.contains(&slot_local_id(&slot)) {
                ByRefDirection::Ref
            } else {
                ByRefDirection::Out
            };
            let referenced = matches!(
                rewritten_arguments.get(index).map(|arg| &arg.kind),
                Some(SemanticExpressionKind::Local { .. })
            )
            .then(|| slot.ty.clone());
            builder[index] = TypeConstraint::ManagedByRef {
                ty: referenced,
                evidence: call.evidence.clone(),
                direction,
                erased_reference: false,
            };
            let id = slot_local_id(&slot);
            self.written_slots.insert(id);
        }
        builder.unwrap_or(parameter_types)
    }

    /// C# `RewriteNewArray` (:9472)。
    fn rewrite_new_array(
        &mut self,
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let (length, extra_lengths, elements) = match &expression.kind {
            SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } => (
                (**length).clone(),
                extra_lengths.to_vec(),
                elements.to_vec(),
            ),
            _ => return expression.clone(),
        };
        let new_length = self.rewrite_expression(&length, lookup);
        let new_extra = self.rewrite_arguments(&extra_lengths, lookup);
        let new_elements = self.rewrite_arguments(&elements, lookup);
        if new_length == length && new_extra == extra_lengths && new_elements == elements {
            expression.clone()
        } else {
            let mut cloned = expression.clone();
            if let SemanticExpressionKind::NewArray {
                length,
                extra_lengths,
                elements,
                ..
            } = &mut cloned.kind
            {
                *length = Arc::new(new_length);
                *extra_lengths = Arc::from(new_extra);
                *elements = Arc::from(new_elements);
            }
            cloned
        }
    }

    /// C# `RewriteElement` (:9482)。
    fn rewrite_element(
        &mut self,
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let (array, index, second) = match &expression.kind {
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => ((**array).clone(), (**index).clone(), second.clone()),
            _ => return expression.clone(),
        };
        let new_array = self.rewrite_expression(&array, lookup);
        let new_index = self.rewrite_expression(&index, lookup);
        let new_second = second
            .as_ref()
            .map(|existing| self.rewrite_expression(existing, lookup));
        let second_unchanged = match (&second, &new_second) {
            (None, None) => true,
            (Some(original), Some(rewritten)) => rewritten == &**original,
            _ => false,
        };
        if new_array == array && new_index == index && second_unchanged {
            expression.clone()
        } else {
            let mut cloned = expression.clone();
            if let SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } = &mut cloned.kind
            {
                *array = Arc::new(new_array);
                *index = Arc::new(new_index);
                *second = new_second.map(Arc::new);
            }
            cloned
        }
    }

    /// C# `RewriteLambda` (:9492)。
    fn rewrite_lambda(
        &mut self,
        expression: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticExpression {
        let body = match &expression.kind {
            SemanticExpressionKind::Lambda { body, .. } => body.to_vec(),
            _ => return expression.clone(),
        };
        if body.is_empty() {
            return expression.clone();
        }
        let mut changed = false;
        let mut new_body: Vec<SemanticStatement> = Vec::with_capacity(body.len());
        for statement in &body {
            let next = self.rewrite_generic(statement, lookup);
            changed |= next != *statement;
            new_body.push(next);
        }
        if !changed {
            expression.clone()
        } else {
            let mut cloned = expression.clone();
            if let SemanticExpressionKind::Lambda { body, .. } = &mut cloned.kind {
                *body = Arc::from(new_body);
            }
            cloned
        }
    }

    /// C# `RewriteArguments` (:9511)。
    fn rewrite_arguments(
        &mut self,
        arguments: &[SemanticExpression],
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Vec<SemanticExpression> {
        arguments
            .iter()
            .map(|argument| self.rewrite_expression(argument, lookup))
            .collect()
    }
}

/// 把地址表达式折算到入口 sp 的偏移。C# `FrameAddressResolver` (FrameVariableRecovery.cs:5103)。
///
/// NOTE(port): ctor 未跑 `SolvePointers`（PointerFacts partial 尚未移植），
/// `_agreeing`/`_phis`/`_solved_cells` 恒空；`CollectAddressCells`/`CollectReusedCellLoads`
/// 已移植。
pub struct FrameAddressResolver {
    pub(crate) definitions: HashMap<i32, Arc<SemanticExpression>>,
    pub(crate) agreeing: HashMap<i32, i64>,
    pub(crate) phis: HashMap<i32, HashSet<i64>>,
    multi_assigned: Vec<(i32, Arc<SemanticExpression>)>,
    cache: std::cell::RefCell<HashMap<i32, Option<i64>>>,
    visiting: std::cell::RefCell<HashSet<i32>>,
    pub(crate) slot_roots: std::cell::RefCell<HashSet<i32>>,
    pub(crate) address_cells: HashMap<i64, i64>,
    pub(crate) address_loads: HashMap<usize, i64>,
    pub(crate) solved_cells: HashMap<i64, i64>,
    has_frame: bool,
}

/// NOTE(port): `FrameRewriter` 在 ctor 存一份 resolver（见其 doc），故手写 `Clone`
/// （`RefCell` 缓存按当前内容深拷贝；C# 为引用共享，resolver 在改写期间不被回写修改）。
impl Clone for FrameAddressResolver {
    fn clone(&self) -> Self {
        Self {
            definitions: self.definitions.clone(),
            agreeing: self.agreeing.clone(),
            phis: self.phis.clone(),
            multi_assigned: self.multi_assigned.clone(),
            cache: std::cell::RefCell::new(self.cache.borrow().clone()),
            visiting: std::cell::RefCell::new(self.visiting.borrow().clone()),
            slot_roots: std::cell::RefCell::new(self.slot_roots.borrow().clone()),
            address_cells: self.address_cells.clone(),
            address_loads: self.address_loads.clone(),
            solved_cells: self.solved_cells.clone(),
            has_frame: self.has_frame,
        }
    }
}

impl FrameAddressResolver {
    pub fn new(method: &SemanticMethod) -> Self {
        let mut counts: HashMap<i32, i32> = HashMap::new();
        let mut definitions: HashMap<i32, Arc<SemanticExpression>> = HashMap::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                *counts.entry(*id).or_default() += 1;
                definitions.insert(*id, value.clone());
            }
        }
        for (id, count) in &counts {
            if *count != 1 {
                definitions.remove(id);
            }
        }

        let mut resolver = Self {
            definitions,
            agreeing: HashMap::new(),
            phis: HashMap::new(),
            multi_assigned: Vec::new(),
            cache: Default::default(),
            visiting: Default::default(),
            slot_roots: Default::default(),
            address_cells: HashMap::new(),
            address_loads: HashMap::new(),
            solved_cells: HashMap::new(),
            has_frame: false,
        };
        resolver.collect_address_cells(method);
        resolver.cache.borrow_mut().clear();

        // 多次赋值的地址局部、select、经溢出格转手的地址：乐观的不动点（见 SolvePointers）。
        // 解出新的东西之后再收一遍帧格。
        resolver.solve_pointers(method, &counts);
        if !resolver.agreeing.is_empty() || !resolver.solved_cells.is_empty() {
            resolver.cache.borrow_mut().clear();
            resolver.address_cells.clear();
            resolver.address_loads.clear();
            resolver.collect_address_cells(method);
            for (cell, pointee) in &resolver.solved_cells {
                resolver.address_cells.entry(*cell).or_insert(*pointee);
            }
            resolver.cache.borrow_mut().clear();
        }

        resolver.has_frame = method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
            .any(|expression| {
                FrameVariableRecovery::is_stack_pointer(&expression)
                    || FramePointerAddressFolding::is_lost_stack_allocation(&expression)
            });
        resolver
    }

    pub fn has_frame(&self) -> bool {
        self.has_frame
    }

    /// 几条路上各是一个帧地址的 φ：它可能指的那些位移。
    pub fn phi_offsets(&self, expression: &SemanticExpression) -> Option<&HashSet<i64>> {
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => self.phis.get(id),
            _ => None,
        }
    }

    pub fn is_slot_root(&self, local_id: i32) -> bool {
        self.slot_roots.borrow().contains(&local_id)
    }

    /// 入口 sp 已收成普通长整数时，仍把「大结构体 memcpy 的同一基址」当成帧根。
    pub fn add_slot_root(&mut self, local_id: i32) {
        if self.slot_roots.borrow_mut().insert(local_id) {
            self.has_frame = true;
            self.cache.borrow_mut().remove(&local_id);
        }
    }

    pub fn is_address_definition(&self, local_id: i32) -> bool {
        match self.definitions.get(&local_id) {
            Some(definition) => self.try_offset(definition).is_some(),
            None => false,
        }
    }

    /// 整个方法里恰有一次赋值的局部的定义。
    pub fn try_definition(&self, local_id: i32) -> Option<&Arc<SemanticExpression>> {
        self.definitions.get(&local_id)
    }

    /// 地址表达式解析出的偏移就是**本帧**的偏移：基址部分必须是帧根（sp / 槽根），
    /// 或一个被 `sp + 0`/`sp` 定义的别名。C# `OnFrameRoot` (:5210)。
    pub fn on_frame_root(&self, expression: &SemanticExpression, _resolved: i64) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Unknown { reason, .. } => {
                FrameVariableRecovery::is_stack_pointer_live_in(reason)
            }
            SemanticExpressionKind::Local { .. } => self.is_frame_root_local(expression),
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub" | "|" | "or") => {
                self.on_frame_root(left, 0) || self.on_frame_root(right, 0)
            }
            SemanticExpressionKind::Unary { operand, .. } => self.on_frame_root(operand, 0),
            _ => false,
        }
    }

    fn is_frame_root_local(&self, local: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Local {
            id, preferred_name, ..
        } = &local.kind
        else {
            return false;
        };
        if self.slot_roots.borrow().contains(id)
            || FrameVariableRecovery::is_stack_pointer_name(preferred_name.as_deref())
        {
            return true;
        }
        let Some(definition) = self.definitions.get(id) else {
            return false;
        };
        match &definition.kind {
            SemanticExpressionKind::Local { .. } => self.is_frame_root_local(definition),
            SemanticExpressionKind::Unknown { reason, .. } => {
                FrameVariableRecovery::is_stack_pointer_live_in(reason)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
                ..
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub" | "|" | "or")
                && SemanticConstants::try_int64(right) == Some(0) =>
            {
                self.on_frame_root(left, 0)
            }
            _ => false,
        }
    }

    /// 把地址表达式折算到入口 sp 的偏移。C# `TryOffset` (:5247)。
    pub fn try_offset(&self, expression: &SemanticExpression) -> Option<i64> {
        match &expression.kind {
            SemanticExpressionKind::Unknown { reason, .. }
                if FrameVariableRecovery::is_stack_pointer_live_in(reason) =>
            {
                Some(0)
            }
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => {
                if self.slot_roots.borrow().contains(id) {
                    return Some(0);
                }
                if preferred_name
                    .as_ref()
                    .is_some_and(|name| FrameVariableRecovery::is_stack_pointer_name(Some(name)))
                    && !self.definitions.contains_key(id)
                {
                    return Some(0);
                }
                self.try_local(*id)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "cast"
                    | "sign_extend"
                    | "zero_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
            ) =>
            {
                self.try_offset(operand)
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(addend) = SemanticConstants::try_constant_int64(right)
                    .or_else(|| self.try_constant(right, 0))
                    && let Some(offset) = self.try_offset(left)
                {
                    return Some(offset + addend);
                }
                if let Some(addend) = SemanticConstants::try_constant_int64(left)
                    .or_else(|| self.try_constant(left, 0))
                    && let Some(offset) = self.try_offset(right)
                {
                    return Some(offset + addend);
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub") => {
                if let Some(subtrahend) = SemanticConstants::try_constant_int64(right)
                    .or_else(|| self.try_constant(right, 0))
                {
                    if let Some(offset) = self.try_offset(left) {
                        return Some(offset - subtrahend);
                    }
                    // live-in sp 丢成占位之后的开帧：`占位 - N`。
                    if FramePointerAddressFolding::is_lost_stack_allocation(expression) {
                        return Some(-subtrahend);
                    }
                }
                None
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "|" | "or") => {
                if let Some(bits) = SemanticConstants::try_constant_int64(right)
                    .or_else(|| self.try_constant(right, 0))
                    && let Some(offset) = self.try_offset(left)
                    && Self::or_is_add(offset, bits)
                {
                    return Some(offset + bits);
                }
                if let Some(bits) = SemanticConstants::try_constant_int64(left)
                    .or_else(|| self.try_constant(left, 0))
                    && let Some(offset) = self.try_offset(right)
                    && Self::or_is_add(offset, bits)
                {
                    return Some(offset + bits);
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                if let Some(delta) = SemanticConstants::try_constant_int64(&arguments[1])
                    .or_else(|| self.try_constant(&arguments[1], 0))
                    && let Some(offset) = self.try_offset(&arguments[0])
                {
                    return Some(offset + delta);
                }
                if let Some(delta) = SemanticConstants::try_constant_int64(&arguments[0])
                    .or_else(|| self.try_constant(&arguments[0], 0))
                    && let Some(offset) = self.try_offset(&arguments[1])
                {
                    return Some(offset + delta);
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.subtract" | "arm64.sub") && arguments.len() == 2 => {
                let minus = SemanticConstants::try_constant_int64(&arguments[1])
                    .or_else(|| self.try_constant(&arguments[1], 0))?;
                let offset = self.try_offset(&arguments[0])?;
                Some(offset - minus)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.address_writeback" | "arm64.store_writeback"
            ) && arguments.len() >= 2 =>
            {
                let shift = SemanticConstants::try_int64(&arguments[1])?;
                if let Some(offset) = self.try_offset(&arguments[0]) {
                    return Some(offset + shift);
                }
                // 入口 sp 丢成 default / 0 之后：`str xzr, [sp, #-N]!`。
                FramePointerAddressFolding::try_lost_stack_pointer(expression)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                && (*access_width == 0
                    || *access_width == 8
                    || (name.as_ref() == "load.compound" && *access_width == 16))
                && self
                    .try_address_cell(expression, name, arguments, 0)
                    .is_some() =>
            {
                self.try_address_cell(expression, name, arguments, 0)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "ssa.select" && arguments.len() == 3 => {
                let null_offset = self.try_offset(&arguments[1])?;
                let other = self.try_offset(&arguments[2])?;
                if other == null_offset {
                    Some(null_offset)
                } else {
                    None
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && arguments.len() == 2 => {
                let lane_index = SemanticConstants::try_int64(&arguments[1])?;
                if !(lane_index == 0 || lane_index == 1) {
                    return None;
                }
                let whole_definition;
                let whole = match &arguments[0].kind {
                    SemanticExpressionKind::Local { id, .. } => match self.definitions.get(id) {
                        Some(definition) => {
                            whole_definition = (**definition).clone();
                            &whole_definition as &SemanticExpression
                        }
                        None => &arguments[0],
                    },
                    _ => &arguments[0],
                };
                if !matches!(&whole.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                {
                    return None;
                }
                let SemanticExpressionKind::RuntimeIntrinsic {
                    name: whole_name,
                    arguments: whole_args,
                    ..
                } = &whole.kind
                else {
                    return None;
                };
                self.try_address_cell(whole, whole_name, whole_args, lane_index * 8)
            }
            _ => FramePointerAddressFolding::try_lost_stack_pointer(expression),
        }
    }

    fn or_is_add(offset: i64, bits: i64) -> bool {
        bits > 0 && bits < 16 && ((offset & 15) & bits) == 0
    }

    /// 求值编译期整型常量表达式（含单赋值局部）。C# `TryConstant` (:5380)。
    pub fn try_constant(&self, expression: &SemanticExpression, depth: i32) -> Option<i64> {
        if let Some(value) = SemanticConstants::try_constant_int64(expression) {
            return Some(value);
        }
        if depth >= 8 {
            return None;
        }
        match &expression.kind {
            SemanticExpressionKind::Local { id, .. } => {
                let defined = self.definitions.get(id)?;
                self.try_constant(defined, depth + 1)
            }
            SemanticExpressionKind::Unary {
                operator, operand, ..
            } if matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "sign_extend" | "truncate"
            ) && !matches!(expression.ty, TypeConstraint::Float { .. })
                && !matches!(operand.ty, TypeConstraint::Float { .. }) =>
            {
                let inner = self.try_constant(operand, depth + 1)?;
                if let TypeConstraint::Integer {
                    width, signedness, ..
                } = &expression.ty
                    && *width > 0
                    && *width < 64
                {
                    let sign_extend = operator.as_ref() == "sign_extend"
                        || (operator.as_ref() == "cast" && *signedness == Signedness::Signed);
                    Some(SemanticConstants::low_bits(inner, *width, sign_extend))
                } else {
                    Some(inner)
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let l = self.try_constant(left, depth + 1)?;
                let r = self.try_constant(right, depth + 1)?;
                match operator.as_ref() {
                    "+" | "add" => Some(l.wrapping_add(r)),
                    "-" | "sub" => Some(l.wrapping_sub(r)),
                    "*" | "mul" => Some(l.wrapping_mul(r)),
                    "<<" | "shl" if (0..64).contains(&r) => Some(l.wrapping_shl(r as u32)),
                    ">>" | "asr" if (0..64).contains(&r) => Some(l >> (r as u32)),
                    ">>u" | "lsr" if (0..64).contains(&r) => {
                        Some(((l as u64) >> (r as u32)) as i64)
                    }
                    "&" | "and" => Some(l & r),
                    "|" | "or" => Some(l | r),
                    "^" | "xor" => Some(l ^ r),
                    _ => None,
                }
            }
            _ => None,
        }
    }

    /// 记下帧上装着帧地址的格。C# `CollectAddressCells` (:5450)。
    fn collect_address_cells(&mut self, method: &SemanticMethod) {
        let mut writes: Vec<(i64, i64)> = Vec::new();
        let mut cells: Vec<(i64, i64)> = Vec::new();
        for statement in method.blocks.iter().flat_map(|b| b.statements.iter()) {
            let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind else {
                continue;
            };
            let Some((offset, values)) = FrameVariableRecovery::try_store_access(statement, self)
            else {
                continue;
            };
            if values.is_empty() {
                continue;
            }
            let lane = if *access_width > 0 && *access_width % values.len() as i32 == 0 {
                *access_width / values.len() as i32
            } else {
                8
            };
            writes.push((offset, offset + lane as i64 * values.len() as i64));
            for (index, value) in values.iter().enumerate() {
                if lane == 8
                    && let Some(pointee) = self.try_offset(value)
                {
                    cells.push((offset + index as i64 * 8, pointee));
                }
            }
        }

        let mut reused: HashSet<i64> = HashSet::new();
        for (cell, pointee) in &cells {
            let covering = writes
                .iter()
                .filter(|write| write.0 < cell + 8 && *cell < write.1)
                .count();
            if covering == 1 {
                self.address_cells.insert(*cell, *pointee);
            } else {
                reused.insert(*cell);
            }
        }

        if !reused.is_empty() {
            self.collect_reused_cell_loads(method, &reused);
        }
    }

    /// 写过不止一次的格：对每一次读，从读的位置往上找到达它的写。
    /// C# `CollectReusedCellLoads` (:5500)。`_address_loads` 按读节点 Arc 分配地址为键。
    fn collect_reused_cell_loads(&mut self, method: &SemanticMethod, reused: &HashSet<i64>) {
        if method.blocks.iter().any(|block| {
            block
                .statements
                .iter()
                .any(|s| matches!(s.kind, SemanticStatementKind::IndirectBranch { .. }))
        }) {
            return;
        }

        let blocks: IndexMap<i32, &SemanticBlock> =
            method.blocks.iter().map(|b| (b.id, b)).collect();
        let mut normal: HashMap<i32, Vec<i32>> = HashMap::new();
        let mut exceptional: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            for successor in SemanticReachability::statement_successors(block) {
                normal.entry(successor).or_default().push(block.id);
            }
            for successor in block.exception_successors.iter() {
                exceptional.entry(*successor).or_default().push(block.id);
            }
        }

        let mut unclear: HashSet<usize> = HashSet::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &node.kind
                    else {
                        continue;
                    };
                    if !matches!(name.as_ref(), "load.unknown" | "load.compound")
                        || !(arguments.len() == 1 || arguments.len() == 2)
                    {
                        continue;
                    }
                    let node_key = Arc::as_ptr(&node) as usize;
                    if unclear.contains(&node_key) {
                        continue;
                    }
                    let Some(mut cell) = self.try_offset(&arguments[0]) else {
                        continue;
                    };
                    let mut shift: i64 = 0;
                    if arguments.len() == 2 {
                        match SemanticConstants::try_int64(&arguments[1]) {
                            Some(d) => shift = d,
                            None => continue,
                        }
                    }
                    cell += shift;
                    if !reused.contains(&cell) {
                        continue;
                    }
                    // 同一个节点出现在两处：两处读到的得是同一个地址。
                    match Self::reaching(
                        &blocks,
                        &normal,
                        &exceptional,
                        method.entry_block_id,
                        block.id,
                        index,
                        cell,
                        self,
                    ) {
                        Some(pointee)
                            if self
                                .address_loads
                                .get(&node_key)
                                .is_none_or(|known| *known == pointee) =>
                        {
                            self.address_loads.insert(node_key, pointee);
                        }
                        _ => {
                            self.address_loads.remove(&node_key);
                            unclear.insert(node_key);
                        }
                    }
                }
            }
        }
    }

    fn reaching(
        blocks: &IndexMap<i32, &SemanticBlock>,
        normal: &HashMap<i32, Vec<i32>>,
        exceptional: &HashMap<i32, Vec<i32>>,
        entry_block_id: i32,
        from: i32,
        before: usize,
        cell: i64,
        resolver: &Self,
    ) -> Option<i64> {
        const UNCLEAR: i64 = i64::MIN;
        let mut found: Option<i64> = None;
        let mut seen: HashSet<(i32, bool)> = HashSet::new();
        let mut pending: Vec<(i32, usize, bool)> = vec![(from, before, false)];
        while let Some((id, limit, thrown)) = pending.pop() {
            let Some(block) = blocks.get(&id) else {
                return None;
            };
            let statements = &block.statements;
            let mut settled = false;
            for index in (0..limit.min(statements.len())).rev() {
                let Some(written) = Self::written(&statements[index], cell, resolver) else {
                    continue;
                };
                if written == UNCLEAR || found.is_some_and(|other| other != written) {
                    return None;
                }
                found = Some(written);
                settled = !thrown;
                if settled {
                    break;
                }
            }
            if settled {
                continue;
            }
            if id == entry_block_id {
                return None;
            }
            if let Some(preds) = normal.get(&id) {
                for predecessor in preds {
                    if seen.insert((*predecessor, false)) {
                        pending.push((*predecessor, usize::MAX, false));
                    }
                }
            }
            if let Some(preds) = exceptional.get(&id) {
                for predecessor in preds {
                    if seen.insert((*predecessor, true)) {
                        pending.push((*predecessor, usize::MAX, true));
                    }
                }
            }
        }
        found
    }

    /// 这一句对这一格做了什么：没碰（None）、写进了帧地址（那个地址）、说不清（Unclear）。
    fn written(statement: &SemanticStatement, cell: i64, resolver: &Self) -> Option<i64> {
        const UNCLEAR: i64 = i64::MIN;
        if let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind
            && let Some((offset, values)) =
                FrameVariableRecovery::try_store_access(statement, resolver)
            && !values.is_empty()
        {
            let lane = if *access_width > 0 && *access_width % values.len() as i32 == 0 {
                *access_width / values.len() as i32
            } else {
                8
            };
            if offset >= cell + 8 || cell >= offset + lane as i64 * values.len() as i64 {
                return None;
            }
            return if lane == 8 && (cell - offset) % 8 == 0 {
                resolver
                    .try_offset(&values[((cell - offset) / 8) as usize])
                    .or(Some(UNCLEAR))
            } else {
                Some(UNCLEAR)
            };
        }

        for node in SemanticExpressionWalk::all_statement(statement) {
            let operands: Vec<Arc<SemanticExpression>> = match &node.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    structure_return,
                    ..
                } => {
                    let mut ops: Vec<Arc<SemanticExpression>> =
                        arguments.iter().map(|a| Arc::new(a.clone())).collect();
                    if let Some(receiver) = receiver {
                        ops.push(receiver.clone());
                    }
                    if let Some(buffer) = structure_return {
                        ops.push(buffer.clone());
                    }
                    ops
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    structure_return,
                    ..
                } if name.starts_with("call.") => {
                    let mut ops: Vec<Arc<SemanticExpression>> =
                        arguments.iter().map(|a| Arc::new(a.clone())).collect();
                    if let Some(buffer) = structure_return {
                        ops.push(buffer.clone());
                    }
                    ops
                }
                _ => Vec::new(),
            };
            for operand in &operands {
                if resolver
                    .try_offset(operand)
                    .is_some_and(|passed| passed <= cell)
                {
                    return Some(UNCLEAR);
                }
            }
        }
        None
    }

    /// 这次读读的是一格装着帧地址的格：读出来的就是那个地址。C# `TryAddressCell` (:5656)。
    pub fn try_address_cell(
        &self,
        load: &SemanticExpression,
        name: &Arc<str>,
        arguments: &[SemanticExpression],
        lane_offset: i64,
    ) -> Option<i64> {
        let _ = name;
        if lane_offset == 0
            && let Some(pointee) = self
                .address_loads
                .get(&(load as *const SemanticExpression as usize))
        {
            return Some(*pointee);
        }
        if self.address_cells.is_empty() || arguments.is_empty() || arguments.len() > 2 {
            return None;
        }
        let mut cell = self.try_offset(&arguments[0])?;
        if arguments.len() == 2 {
            cell += SemanticConstants::try_int64(&arguments[1])?;
        }
        self.address_cells.get(&(cell + lane_offset)).copied()
    }

    /// C# `TryLocal` (:5684)。
    fn try_local(&self, id: i32) -> Option<i64> {
        if let Some(cached) = self.cache.borrow().get(&id) {
            return *cached;
        }
        if let Some(agreeing) = self.agreeing.get(&id) {
            self.cache.borrow_mut().insert(id, Some(*agreeing));
            return Some(*agreeing);
        }
        let definition = self.definitions.get(&id)?;
        if !self.visiting.borrow_mut().insert(id) {
            return None;
        }
        let resolved = self.try_offset(definition);
        self.visiting.borrow_mut().remove(&id);
        self.cache.borrow_mut().insert(id, resolved);
        resolved
    }
}
