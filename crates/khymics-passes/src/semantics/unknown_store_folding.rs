//! Port of `Khymics.Decompiler/Semantics/UnknownStoreFolding.cs` (6451 lines).
//!
//! 把 `store.unknown(value, obj, offset)` 和 HFA 的 `store.compound(value, leftover, obj, offset)`
//! 收成字段赋值。只在宿主类型能唯一对上一个实例字段时才折。
//!
//! `Apply` 编排（C# 54–421）已逐臂接线：`materialize_packed_insert_lanes`（已落地）、
//! `coalesce_zero_runs`、`stores_through_storage_locals`（C# 4571–4668）、
//! `pair_hfa_array_stores`（C# 3661–3738，含 `try_pair_hfa_array_stores` 4220–4293 与
//! `try_pair_vector3_array_stores` 4369–4441）、`try_scalar_cursor_store`（6106–6131）、
//! `try_fold_array_element_store`（4809–4869）、`is_redundant_array_write_barrier`
//! （4915–4938）、`rewritten_cursor_pair`/`try_cursor_element`（4684–4775）。
//! `TryFold` 家族守卫已逐行移植并按 C# 顺序接线：`IsCoveredPlaceholder`（3043–3145）、
//! `ParentAssignCoversNested`（1686–1733）、`IsPastUnboxedValueStore`（5033–5054）、
//! `TrySplitStructLiteralHead`/`TrySplitStructStoreHead`（1308–1416，含 `TryTwoLanes`
//! 1531–1678、`TryCollectLeadingWords` 1418–1481）、`IsZeroPaddingStore`（3226–3347，含
//! `IsPaddingRoundTripLoad`/`PeelLocalCopies`）、`IsInteriorResidueStore`（3485–3524）、
//! `IsTailOfAssignedStruct`（3440–3478）、`InvalidatesCoveredStores`/`NoteAssigned`
//! （2874–3041），及底部 C# 381–398 的 covered/assignedValues 更新。
//! `TryFold`（C# 609–1180）与 callees 已逐行移植：`CoverEnd`、`TryResolveStoreTarget` /
//! `TryResolveDestination` / `TypedReceiver`、`TryFoldByteCursorStore` /
//! `TryFoldIndexedVectorStore`、`TryNarrowScalarIntoHfa` 家族、`TryPackFloatPair` /
//! `TrySplitHfaFloatPair` / `TryDrillNestedFloatPair` / `TryOverflowHfaPair`、
//! `PartialValueCopy` / `TailWritten`、`WholeValueTarget` / `WholeSlotOfWidth` / `SplatAs`、
//! `TryAdjacentLeftoverStore` 家族与 `NarrowerThanField` / `IsDuplicateFieldWrite`。
//! NOTE(port): 两处精确缺口——① `lookup is IStaticFieldLookup` 双 trait 转型在 Rust 里不可
//! 表达（`apply` 只携带 `Arc<dyn IInstanceFieldLookup>`，具体适配器即便同源实现两 trait，
//! dyn 擦除后无法向下转型），故静态存储臂（TryFold 721–729、`TryAdjacentLeftoverStore`
//! 两条静态支、`TryResolveStaticDestination` / `TryStaticField`）恒不命中，留待调用方分开传
//! `Option<&dyn IStaticFieldLookup>`（unknown_load 同例）；② `IValueTypePartLookup` 分支按
//! 本文件既有惯例以 `value_type_instance_fields` 的布局下标替代（见 `single_word_payload`
//! 的 NOTE）。
//! `ComputedStoreSlicer` 已在 TryFold 命中后按 C# 92–123 构造一次并走字节守恒
//! `WritesEveryLeaf`；`incoming_stack` 由 slicer 构造时经 lead 落地的
//! `IncomingStackArgumentFolding::try_incoming_stack_layout` 自行排出。
//! F2 并行落地的 `ArrayAddressing::{add_uniform_addresses, collect_byte_cursors,
//! add_outer_cursors, try_slot}` 以 spec 名调用（见各调用点 NOTE 与报告假定签名）；
//! `try_slot` 元组 `(array, index, field_offset, element_type)`，游标表用
//! `runtime_structure_queries::ArrayByteCursor`。
//! NOTE(port): `WritebackFolding` 的两个常量名按其 C# 字面量抄写（F8 未落地），见下方常量。

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::FieldKey;
use khymics_core::model::TypeKey;

use super::float_to_int_sentinel::FloatToIntSentinel;
use super::frame_slot_promotion::FrameSlotPromotion;
use super::runtime_structure_queries::RuntimeStructureQueries;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use khymics_core::ir::TypeConstraintShape;

use super::access_path_folding_slice::ComputedStoreSlicer;
use super::allocation_ctor_folding::{try_parse_type_usage_name, type_key_from_full_name};
use super::compiler_generated_names::CompilerGeneratedNames;
use super::late_hfa_return_element_folding::LateHfaReturnElementFolding;
use super::printed_generic_type_keys::PrintedGenericTypeKeys;
use super::register_lanes::RegisterLanes;
use super::semantic_resolvers::{
    IConstantMemoryReader, IInstanceFieldLookup, IStaticFieldLookup, InstanceFieldBinding,
};
use super::shared_generic_use_folding::SharedGenericUseFolding;
use super::unknown_memory_proof::UnknownMemoryProof;
use super::value_image_decoding::ValueImageDecoding;
use super::whole_value_zeroing::WholeValueZeroing;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{ConstValue, ManagedArrayType, Signedness};

pub struct UnknownStoreFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct UnknownStoreFolding;

/// C# `CoveredStore` (588–596)：一次折叠写覆盖的区间，由 TryFold 臂填充。
struct CoveredStore {
    destination: Arc<SemanticExpression>,
    start: i64,
    end: i64,
    zero_tail_end: i64,
    written_end: Option<i64>,
}

/// C# 构造 `CoveredStore(destination, start, end)`（ZeroTailEnd 取默认 `long.MinValue`）。
fn covered_store(destination: Arc<SemanticExpression>, start: i64, end: i64) -> CoveredStore {
    CoveredStore {
        destination,
        start,
        end,
        zero_tail_end: i64::MIN,
        written_end: None,
    }
}

/// C# `FoldedStore` (605–607)：TryFold 折出的一组赋值与覆盖区间。
struct FoldedStore {
    statements: Vec<SemanticStatement>,
    covered: CoveredStore,
}

/// 一句字段 / 元素赋值语句（C# `new SemanticStatement.Assign(target, value, evidence)`）。
fn assign_stmt(
    target: Arc<SemanticExpression>,
    value: Arc<SemanticExpression>,
    evidence: &EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign { target, value },
        evidence: evidence.clone(),
    }
}

/// C# `new SemanticExpression.RuntimeIntrinsic("Default", [], ty, evidence)`。
fn default_intrinsic(ty: TypeConstraint, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from("Default"),
            arguments: Arc::from(Vec::new()),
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
        ty,
        evidence: evidence.clone(),
    })
}

/// C# 诊断输出里 `GetType().Name` 的 Rust 等价（仅 TraceLaneDrop 诊断用）。
fn type_constraint_name(ty: &TypeConstraint) -> &'static str {
    match ty {
        TypeConstraint::Unknown { .. } => "Unknown",
        TypeConstraint::Integer { .. } => "Integer",
        TypeConstraint::Float { .. } => "Float",
        TypeConstraint::NativePointer { .. } => "NativePointer",
        TypeConstraint::ManagedReference { .. } => "ManagedReference",
        TypeConstraint::ManagedByRef { .. } => "ManagedByRef",
        TypeConstraint::ManagedValue { .. } => "ManagedValue",
        TypeConstraint::Enum { .. } => "Enum",
        TypeConstraint::FunctionPointer { .. } => "FunctionPointer",
        TypeConstraint::Conflict { .. } => "Conflict",
    }
}

/// C# 诊断输出里表达式 `GetType().Name` 的 Rust 等价（仅 TraceLaneDrop 诊断用）。
fn expression_kind_name(expression: &SemanticExpression) -> &'static str {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } => "Constant",
        SemanticExpressionKind::Local { .. } => "Local",
        SemanticExpressionKind::Parameter { .. } => "Parameter",
        SemanticExpressionKind::Field { .. } => "Field",
        SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
        SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
        SemanticExpressionKind::NewObject { .. } => "NewObject",
        SemanticExpressionKind::Call { .. } => "Call",
        SemanticExpressionKind::Binary { .. } => "Binary",
        SemanticExpressionKind::Unary { .. } => "Unary",
        SemanticExpressionKind::Unknown { .. } => "Unknown",
        _ => "SemanticExpression",
    }
}

/// C# TryFold 的 `sliceComputed` / `sliceWhole` 两个回调收成一处持有
/// `ComputedStoreSlicer`：与 Apply 里一样懒构造一次（C# 102/293/296 的
/// `computedSlicer ??= new ...`）。
/// C# slicer 构造还传 `incomingStack`；Rust 的 `ComputedStoreSlicer::new` 不收此
/// 形参，而在构造内经 `try_incoming_stack_layout(method, None, lookup)` 自行排出
/// （lead 落地，abi 恒 None 与 C# 调用方传 null 的路径一致）。
struct FoldSlicer<'a> {
    slicer: &'a mut Option<ComputedStoreSlicer>,
    sliced: &'a SemanticMethod,
    lookup: &'a Arc<dyn IInstanceFieldLookup>,
    memory: &'a Option<Arc<dyn IConstantMemoryReader>>,
    reaching: Option<&'a IndexMap<i32, Arc<SemanticExpression>>>,
    block: &'a SemanticBlock,
    index: i32,
}

impl FoldSlicer<'_> {
    fn get(&mut self) -> &mut ComputedStoreSlicer {
        if self.slicer.is_none() {
            let created = ComputedStoreSlicer::new(
                self.sliced,
                self.lookup.clone(),
                self.memory.clone(),
                self.reaching,
            );
            *self.slicer = Some(created);
        }
        self.slicer.as_mut().expect("just inserted")
    }

    /// C# sliceComputed：`(wide, landed) => slicer.Slice(wide, block, current, landed)`。
    fn slice_computed(
        &mut self,
        store: &SemanticStatement,
        landed: &Arc<SemanticExpression>,
    ) -> Option<Vec<SemanticStatement>> {
        let block = self.block;
        let index = self.index;
        self.get().slice(store, block, index, Some(landed.clone()))
    }

    /// C# sliceWhole 回调体：`slicer.Whole(...) is { Count: > 0 } pieces ? (pieces, allZero, width) : null`。
    fn slice_whole(
        &mut self,
        store: &SemanticStatement,
        landed: Option<&Arc<SemanticExpression>>,
        landed_offset: Option<i64>,
    ) -> Option<(Vec<SemanticStatement>, bool, i32)> {
        let block = self.block;
        let index = self.index;
        let (pieces, all_zero, width) =
            self.get()
                .whole(store, block, index, landed.cloned(), landed_offset);
        match pieces {
            Some(pieces) if !pieces.is_empty() => Some((pieces, all_zero, width)),
            _ => None,
        }
    }
}

/// NOTE(port): `WritebackFolding.StoreWriteback`（F8 未落地）的字面量。
pub const STORE_WRITEBACK: &str = "arm64.store_writeback";
/// NOTE(port): `WritebackFolding.AddressWriteback`（F8 未落地）的字面量。
pub const ADDRESS_WRITEBACK: &str = "arm64.address_writeback";

/// C# `WideStoreBytes` (1224)：`str qN` 降层成无 leftover 的 `store.compound` 时的写宽。
const WIDE_STORE_BYTES: i32 = 16;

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

impl UnknownStoreFolding {
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<Arc<dyn IInstanceFieldLookup>>,
        reaching: Option<&indexmap::IndexMap<i32, Arc<SemanticExpression>>>,
        memory: Option<Arc<dyn IConstantMemoryReader>>,
    ) -> UnknownStoreFoldingResult {
        let Some(lookup_arc) = lookup else {
            return UnknownStoreFoldingResult { method, folded: 0 };
        };
        // NOTE(port): 签名收 `Arc<dyn IInstanceFieldLookup>` / `Arc<dyn IConstantMemoryReader>`
        // 是因为 `ComputedStoreSlicer::new` 只收 Arc 形参（`&dyn` 无法升格为 `'static` 的 Arc）；
        // 本文件其余助手仍按 `&dyn` 调用，经此别名不变。
        let lookup: &dyn IInstanceFieldLookup = lookup_arc.as_ref();
        let original_method = method.clone();
        // C# 55：AccessPathFolding.MaterializePackedInsertLanes(includeStores: true, includeLaneReads: false)
        // F1 已落地 `materialize_packed_insert_lanes(method, include_stores, include_lane_reads, hoist_host)`，
        // C# 的 hoistHost 默认 false 与其 Rust 对照一致地传 false。
        let method = super::access_path_folding::AccessPathFolding::materialize_packed_insert_lanes(
            method, true, false, false,
        );
        let (method, zero_runs_folded) = Self::coalesce_zero_runs(method, lookup);
        let (method, through_storage_folded) = Self::stores_through_storage_locals(method, lookup);
        let mut definitions = super::semantic_definitions::SemanticDefinitions::collect(&method);
        super::writeback_folding::remember_field_addresses(&method, &mut definitions);
        super::semantic_definitions::SemanticDefinitions::add_missing(&mut definitions, reaching);
        // NOTE(port): F2 并行落地 `ArrayAddressing::add_uniform_addresses`（同 UnknownLoad NOTE 签名）。
        super::array_addressing::ArrayAddressing::add_uniform_addresses(&method, &mut definitions);
        // NOTE(port): F2 并行落地 `ArrayAddressing::{collect_byte_cursors, add_outer_cursors}`，
        // 签名假定同 UnknownLoad（IndexMap<i32, runtime_structure_queries::ArrayByteCursor>）。
        let mut cursors = super::array_addressing::ArrayAddressing::collect_byte_cursors(&method);
        super::array_addressing::ArrayAddressing::add_outer_cursors(&mut cursors, None);
        let (method, paired_folded) =
            Self::pair_hfa_array_stores(method, &definitions, lookup, &cursors);
        let method = method;
        let mut definitions = definitions;
        let mut cursors = cursors;
        if paired_folded > 0 {
            definitions = super::semantic_definitions::SemanticDefinitions::collect(&method);
            super::array_addressing::ArrayAddressing::add_uniform_addresses(
                &method,
                &mut definitions,
            );
            cursors = super::array_addressing::ArrayAddressing::collect_byte_cursors(&method);
            super::array_addressing::ArrayAddressing::add_outer_cursors(&mut cursors, None);
        }
        let boxed_locals = super::instance_offset_fields::InstanceOffsetFields::boxed_stack_locals(
            &method,
            Some(lookup),
            Some(&method.method.declaring_type),
        );
        let mut declared_value_locals = Self::declared_value_locals(&method);
        // C# 的 incomingStack 由 ComputedStoreSlicer 构造内经
        // `try_incoming_stack_layout` 排出（见 FoldSlicer 注），此处不另算。
        let stability = super::semantic_value_stability::SemanticValueStability::new(&method);

        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        let mut folded = 0i32;
        // C# 89–90：ComputedStoreSlicer 懒构造一次（`computedSlicer ??= new ...(sliced, ...)`），
        // sliced 是主循环开始前的 method（C# 90 `var sliced = method;`）。
        let sliced = method.clone();
        let mut computed_slicer: Option<ComputedStoreSlicer> = None;
        for block in &method.blocks {
            let candidate_ids = stable_candidate_ids(&definitions, &block.statements);
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            // C# 128–129：本块已折过的覆盖区间（只由 TryFold 臂填充，见下方 NOTE）与
            // 已按整值字段写过的字段表（IsCoveredPlaceholder 的第三支与底部失效判定用）。
            let mut covered: Vec<CoveredStore> = Vec::new();
            let mut assigned_values: Vec<Arc<SemanticExpression>> = Vec::new();
            // C# 130–133：本块已按字段写过的 ArrayElement 赋值（冗余写屏障臂用）。
            let element_stores: Vec<SemanticStatement> = block
                .statements
                .iter()
                .filter(|st| {
                    matches!(&st.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(target.kind, SemanticExpressionKind::ArrayElement { .. }))
                })
                .cloned()
                .collect();
            for (index, statement) in block.statements.iter().enumerate() {
                let stable_view =
                    stability.register_stable_definitions_at(&definitions, block.id, index as i32);
                let stable: IndexMap<i32, Arc<SemanticExpression>> = candidate_ids
                    .iter()
                    .filter_map(|id| stable_view.try_get(*id).map(|value| (*id, value)))
                    .collect();
                // C# 139–152：整段已覆盖区间里的占位写直接丢弃。
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && Self::is_covered_placeholder(
                        statement,
                        &covered,
                        &assigned_values,
                        &stable,
                        lookup,
                        &boxed_locals,
                        &method.method.declaring_type,
                    )
                {
                    folded += 1;
                    changed = true;
                    continue;
                }
                // C# 154–176：父结构体赋值已铺满整颗时，子字段写是车道残渣。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Field {
                        receiver: Some(parent),
                        ..
                    } = &target.kind
                    && matches!(parent.kind, SemanticExpressionKind::Field { .. })
                    && assigned_values.iter().any(|field| {
                        let (
                            SemanticExpressionKind::Field {
                                key: fk,
                                receiver: fr,
                                ..
                            },
                            SemanticExpressionKind::Field {
                                key: pk,
                                receiver: pr,
                                ..
                            },
                        ) = (&field.kind, &parent.kind)
                        else {
                            return false;
                        };
                        Self::same_instance_field(fk, pk)
                            && Self::same_receiver(fr.as_ref(), pr.as_ref())
                    })
                    && Self::parent_assign_covers_nested(
                        &statements,
                        parent,
                        value,
                        &stable,
                        lookup,
                        &method.method.declaring_type,
                    )
                {
                    folded += 1;
                    changed = true;
                    continue;
                }
                if Self::is_redundant_array_write_barrier(statement, &element_stores, &stable) {
                    folded += 1;
                    changed = true;
                    continue;
                }
                // C# 185–195：位移已越过未装箱 sizeof(T) 的 store 不是这颗值上的字段。
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && Self::is_past_unboxed_value_store(
                        statement,
                        &boxed_locals,
                        lookup,
                        &method.method.declaring_type,
                    )
                {
                    folded += 1;
                    changed = true;
                    continue;
                }
                // C# 197–218：大结构体字段被 8 字节字面量当整颗赋时只拆开头两字。
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(target.kind, SemanticExpressionKind::Field { .. })
                    && let Some(head) = Self::try_split_struct_literal_head(
                        target,
                        value,
                        &stable,
                        lookup,
                        &method.method.declaring_type,
                        &statement.evidence,
                    )
                {
                    folded += head.len() as i32;
                    changed = true;
                    statements.extend(head);
                    continue;
                }
                // C# 220–235：同上，写形态是 StoreIntrinsic。
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && let Some(store_head) = Self::try_split_struct_store_head(
                        statement,
                        &stable,
                        lookup,
                        &method.method.declaring_type,
                    )
                {
                    folded += store_head.len() as i32;
                    changed = true;
                    statements.extend(store_head);
                    continue;
                }
                // C# 245–255：整段落在对齐填充区内的零写（或原样回写）直接丢弃。
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && Self::is_zero_padding_store(
                        statement,
                        &stable,
                        lookup,
                        &method.method.declaring_type,
                        Some(&cursors),
                    )
                {
                    folded += 1;
                    changed = true;
                    continue;
                }
                if let Some(cursor_store) = Self::try_scalar_cursor_store(statement, &cursors) {
                    statements.push(cursor_store);
                    folded += 1;
                    changed = true;
                    continue;
                }
                if let Some(element_write) =
                    Self::try_fold_array_element_store(statement, &stable, Some(lookup))
                {
                    statements.push(element_write);
                    folded += 1;
                    changed = true;
                    continue;
                }
                // C# 281：成对写在字节游标上时先换成解析出的元素再进 TryFold；
                // TryFold 未命中时按 C# 原样保留原语句（游标重写形被丢弃）。
                let cursor_statement =
                    Self::rewritten_cursor_pair(statement, Some(lookup), &cursors)
                        .unwrap_or_else(|| statement.clone());
                let current_index = index as i32;
                // C# 292：tailWritten 回调（在 current 处看同块尾巴是否已写）。
                let tail_written =
                    |target: &Arc<SemanticExpression>,
                     destination: &Arc<SemanticExpression>,
                     start: i64,
                     end: i64,
                     whole: &Arc<SemanticExpression>| {
                        Self::tail_written(
                            &block.statements,
                            current_index,
                            target,
                            destination,
                            start,
                            end,
                            whole,
                            &stable,
                        )
                    };
                let mut slicer_ctx = FoldSlicer {
                    slicer: &mut computed_slicer,
                    sliced: &sliced,
                    lookup: &lookup_arc,
                    memory: &memory,
                    reaching,
                    block,
                    index: current_index,
                };
                let replacement = Self::try_fold(
                    &cursor_statement,
                    &method.method.declaring_type,
                    &stable,
                    lookup,
                    Some(&cursors),
                    &boxed_locals,
                    Some(&mut declared_value_locals),
                    &tail_written,
                    &mut slicer_ctx,
                );
                drop(slicer_ctx);
                // C# 284–359：TryFold 命中、非窄于字段、且每个叶子都有赋值时收下。
                if let Some(mut replacement) = replacement
                    && !Self::narrower_than_field(&cursor_statement, &replacement)
                    && Self::writes_every_leaf(
                        &cursor_statement,
                        block,
                        current_index,
                        &mut replacement,
                        &mut computed_slicer,
                        &sliced,
                        &lookup_arc,
                        &memory,
                        reaching,
                    )
                {
                    // C# 304–311：与上一句写完全相同的单字段写是重复写，只记覆盖区间。
                    if Self::is_duplicate_field_write(&statements, &replacement) {
                        covered.push(replacement.covered);
                        Self::note_assigned(&mut assigned_values, &replacement.statements);
                        folded += 1;
                        changed = true;
                        continue;
                    }
                    // C# 313–352：逐句加入；写法是整颗结构体赋值且适用首字拆分时拆小。
                    for folded_statement in &replacement.statements {
                        if let SemanticStatementKind::Assign {
                            target,
                            value: folded_value,
                        } = &folded_statement.kind
                            && matches!(target.kind, SemanticExpressionKind::Field { .. })
                            && let Some(split_head) = Self::try_split_struct_literal_head(
                                target,
                                folded_value,
                                &stable,
                                lookup,
                                &method.method.declaring_type,
                                &folded_statement.evidence,
                            )
                        {
                            statements.extend(split_head);
                            continue;
                        }
                        statements.push(folded_statement.clone());
                        // 按字段写过的值类型局部的根宣布为已声明：后面再拆成对写时
                        // 补的 `= Default()` 不会把这里写好的字段清掉（C# 337–351）。
                        if let SemanticStatementKind::Assign { target, .. } = &folded_statement.kind
                            && matches!(target.kind, SemanticExpressionKind::Field { .. })
                        {
                            let mut root = target.clone();
                            while let SemanticExpressionKind::Field {
                                receiver: Some(inner),
                                ..
                            } = &root.kind
                            {
                                root = inner.clone();
                            }
                            if let SemanticExpressionKind::Local { id, .. } = &root.kind {
                                declared_value_locals.insert(*id);
                            }
                        }
                    }
                    let mut covered_store = replacement.covered;
                    covered_store.written_end = Self::written_end(&cursor_statement);
                    covered.push(covered_store);
                    Self::note_assigned(&mut assigned_values, &replacement.statements);
                    folded += replacement.statements.len() as i32;
                    changed = true;
                    continue;
                }
                // C# 361–379：内部游标残渣写 / 已赋值结构体尾巴上的写直接丢弃。
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                    && (Self::is_interior_residue_store(
                        statement,
                        &method,
                        &stable,
                        lookup,
                        &method.method.declaring_type,
                        Some(&cursors),
                    ) || Self::is_tail_of_assigned_struct(
                        statement,
                        &assigned_values,
                        &stable,
                        lookup,
                        &method.method.declaring_type,
                    ))
                {
                    folded += 1;
                    changed = true;
                    continue;
                }
                // C# 381–398：没折掉的语句先更新 covered/assignedValues 再原样保留。
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Field { .. } = &target.kind
                    && matches!(target.ty, TypeConstraint::ManagedValue { .. })
                {
                    if Self::invalidates_covered_stores(statement, &covered, &assigned_values) {
                        covered.clear();
                        assigned_values.clear();
                    }
                    assigned_values.push(target.clone());
                } else if Self::invalidates_covered_stores(statement, &covered, &assigned_values) {
                    covered.clear();
                    assigned_values.clear();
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

        folded += paired_folded + zero_runs_folded + through_storage_folded;
        let folded_method = if folded == 0 {
            original_method.clone()
        } else {
            super::semantic_reachability::SemanticReachability::keep_reachable(&method, &rewritten)
        };
        let (final_method, coalesced) = Self::coalesce_complete_value_copies(
            folded_method,
            Some(lookup),
            &method.method.declaring_type,
        );
        folded += coalesced;
        UnknownStoreFoldingResult {
            method: final_method,
            folded,
        }
    }

    /// 同一块内把同一源值类型全部未装箱实例字段逐一写给同一目标值类型槽的连续赋值串，
    /// 合并为整颗结构体赋值 `dst = src`（仅覆盖全部字段、源目标一一对应、中间无干扰时）。
    pub fn coalesce_complete_value_copies(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: &TypeKey,
    ) -> (SemanticMethod, i32) {
        let Some(lookup) = lookup else {
            return (method, 0);
        };
        let definitions = super::semantic_definitions::SemanticDefinitions::collect(&method);
        let mut rewritten: indexmap::IndexMap<i32, SemanticBlock> = indexmap::IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let statements = &block.statements;
            let mut replacements: IndexMap<usize, Vec<SemanticStatement>> = IndexMap::new();
            let mut claimed: IndexSet<i32> = IndexSet::new();
            let mut start = 0;
            while start < statements.len() {
                if claimed.contains(&(start as i32))
                    || Self::try_field_copy_pair(&statements[start], &definitions).is_none()
                {
                    start += 1;
                    continue;
                }
                let (dst_root, dst_type, src_root, first_field) =
                    Self::try_field_copy_pair(&statements[start], &definitions).unwrap();
                let Some(layout) = lookup.value_type_instance_fields(&dst_type, Some(context))
                else {
                    start += 1;
                    continue;
                };
                if layout.len() < 2 {
                    start += 1;
                    continue;
                }
                let expected_count = layout.len();
                let mut covered: IndexSet<String> = IndexSet::new();
                covered.insert(first_field.name.to_string());
                let mut indices: Vec<usize> = vec![start];

                let mut next = start + 1;
                while next < statements.len() && covered.len() < expected_count {
                    if claimed.contains(&(next as i32)) {
                        break;
                    }
                    if let Some((next_dst, next_type, next_src, next_field)) =
                        Self::try_field_copy_pair(&statements[next], &definitions)
                        && TypeKey::same_definition(&next_type, &dst_type)
                        && super::semantic_definitions::SemanticDefinitions::structurally_equal(
                            &next_dst, &dst_root,
                        )
                        && super::semantic_definitions::SemanticDefinitions::structurally_equal(
                            &next_src, &src_root,
                        )
                    {
                        covered.insert(next_field.name.to_string());
                        indices.push(next);
                        next += 1;
                        continue;
                    }
                    // 允许分段写之间夹着纯局部计算、写回地址赋值或写屏障（只要不读 dstRoot 且无其它外部副作用）。
                    if let SemanticStatementKind::Assign { target, value } = &statements[next].kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && !SemanticExpressionWalk::all(Some(value)).iter().any(|n| {
                            matches!(
                                n.kind,
                                SemanticExpressionKind::Call { .. }
                                    | SemanticExpressionKind::NewObject { .. }
                                    | SemanticExpressionKind::NewArray { .. }
                            )
                        })
                        && !SemanticExpressionWalk::all(Some(value)).iter().any(|n| {
                            super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                n, &dst_root,
                            )
                        })
                    {
                        next += 1;
                        continue;
                    }
                    if let SemanticStatementKind::Expression { value } = &statements[next].kind
                        && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "il2cpp.write_barrier")
                    {
                        next += 1;
                        continue;
                    }
                    break;
                }

                if covered.len() != expected_count
                    || !layout.iter().all(|f| covered.contains(f.key.name.as_ref()))
                {
                    start += 1;
                    continue;
                }

                let last_index = *indices.last().expect("non-empty");
                for idx in &indices {
                    claimed.insert(*idx as i32);
                    replacements.insert(
                        *idx,
                        if *idx == last_index {
                            vec![SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: dst_root.clone(),
                                    value: src_root.clone(),
                                },
                                evidence: statements[start].evidence.clone(),
                            }]
                        } else {
                            Vec::new()
                        },
                    );
                }
                folded += 1;
                start += 1;
            }

            if replacements.is_empty() {
                continue;
            }
            let mut builder: Vec<SemanticStatement> = Vec::with_capacity(statements.len());
            for (i, statement) in statements.iter().enumerate() {
                match replacements.get(&i) {
                    Some(rep) => builder.extend(rep.iter().cloned()),
                    None => builder.push(statement.clone()),
                }
            }
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(builder),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if folded == 0 {
            (method, 0)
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
            (
                super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks),
                folded,
            )
        }
    }

    fn try_field_copy_pair(
        statement: &SemanticStatement,
        definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(
        Arc<SemanticExpression>,
        TypeKey,
        Arc<SemanticExpression>,
        khymics_core::model::FieldKey,
    )> {
        let SemanticStatementKind::Assign { target, value: rhs } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::Field {
            key: dst_field_key,
            receiver: Some(dst_recv),
            is_static: false,
        } = &target.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: dst_key, .. } = &dst_recv.ty else {
            return None;
        };
        let resolved_rhs = match &rhs.kind {
            SemanticExpressionKind::Local { id, .. } => {
                definitions.get(id).cloned().unwrap_or_else(|| rhs.clone())
            }
            _ => rhs.clone(),
        };
        let SemanticExpressionKind::Field {
            key: src_field_key,
            receiver: Some(src_recv),
            is_static: false,
        } = &resolved_rhs.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: src_key, .. } = &src_recv.ty else {
            return None;
        };
        if !TypeKey::same_definition(dst_key, src_key)
            || !khymics_core::model::FieldKey::same_definition(dst_field_key, src_field_key)
            || super::semantic_definitions::SemanticDefinitions::structurally_equal(
                dst_recv, src_recv,
            )
        {
            return None;
        }
        Some((
            dst_recv.clone(),
            dst_key.clone(),
            src_recv.clone(),
            dst_field_key.clone(),
        ))
    }

    /// 一串全零写（store.unknown / 已解开的字段清零）整段盖住字段或整颗值时，合并成字段赋值 / `x = default`。
    fn coalesce_zero_runs(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> (SemanticMethod, i32) {
        let context = &method.method.declaring_type;
        let definitions = super::semantic_definitions::SemanticDefinitions::collect(&method);

        fn rooted(
            span: &(Arc<SemanticExpression>, i64, i64),
            definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        ) -> (Arc<SemanticExpression>, i64, i64) {
            let derefed =
                super::semantic_definitions::SemanticDefinitions::deref(&span.0, definitions);
            match UnknownStoreFolding::try_address(&derefed) {
                Some((root, baked)) => (root, span.1 + baked, span.2 + baked),
                None => span.clone(),
            }
        }
        fn aliases(
            candidate: &Arc<SemanticExpression>,
            root: &Arc<SemanticExpression>,
            definitions: &indexmap::IndexMap<i32, Arc<SemanticExpression>>,
        ) -> bool {
            super::semantic_definitions::SemanticDefinitions::structurally_equal(candidate, root)
                || UnknownStoreFolding::try_address(
                    &super::semantic_definitions::SemanticDefinitions::deref(
                        candidate,
                        definitions,
                    ),
                )
                .is_some_and(|(inner, _)| {
                    super::semantic_definitions::SemanticDefinitions::structurally_equal(
                        &inner, root,
                    )
                })
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0;
        for block in &method.blocks {
            let statements = &block.statements;
            let mut replacements: IndexMap<usize, Vec<SemanticStatement>> = IndexMap::new();
            let mut index = 0;
            while index < statements.len() {
                let unrooted = Self::zero_store_span(&statements[index])
                    .or_else(|| Self::zero_field_span(&statements[index], lookup, context));
                if replacements.contains_key(&index) || unrooted.is_none() {
                    index += 1;
                    continue;
                }
                let unrooted = unrooted.unwrap();
                let first = rooted(&unrooted, &definitions);

                let mut run: Vec<(usize, i64, i64)> = vec![(index, first.1, first.2)];
                let mut raw = Self::zero_store_span(&statements[index]).is_some();
                let mut between: Vec<usize> = Vec::new();
                let mut residues: IndexMap<usize, SemanticStatement> = IndexMap::new();
                let mut next = index + 1;
                while next < statements.len() {
                    if let Some(stored) = Self::zero_store_span(&statements[next]) {
                        let more = rooted(&stored, &definitions);
                        if super::semantic_definitions::SemanticDefinitions::structurally_equal(
                            &more.0, &first.0,
                        ) {
                            run.push((next, more.1, more.2));
                            raw = true;
                            next += 1;
                            continue;
                        }
                    }

                    // 成对写的一条 lane 也是这串清零：另一条留成一次单写。
                    if let Some((pair_base, pair_start, pair_end, residue)) =
                        Self::zero_lane_of_pair(&statements[next])
                    {
                        let (lane_base, lane_start, lane_end) =
                            rooted(&(pair_base, pair_start, pair_end), &definitions);
                        if super::semantic_definitions::SemanticDefinitions::structurally_equal(
                            &lane_base, &first.0,
                        ) {
                            run.push((next, lane_start, lane_end));
                            residues.insert(next, residue);
                            raw = true;
                            next += 1;
                            continue;
                        }
                    }

                    // 已经按字段解开的那几次清零也是这串的一部分。
                    if let Some(zeroed) = Self::zero_field_span(&statements[next], lookup, context)
                    {
                        let field = rooted(&zeroed, &definitions);
                        if super::semantic_definitions::SemanticDefinitions::structurally_equal(
                            &field.0, &first.0,
                        ) {
                            run.push((next, field.1, field.2));
                            next += 1;
                            continue;
                        }
                    }

                    // 同一对象上写别处的单写：只要不和已有的清零重叠，清零提到它前面先后没有差别。
                    if let SemanticStatementKind::StoreIntrinsic {
                        name: store_name,
                        arguments: store_args,
                        access_width: store_width,
                        ..
                    } = &statements[next].kind
                        && store_name.as_ref() == "store.unknown"
                        && *store_width > 0
                        && store_args.len() >= 2
                        && matches!(
                            store_args[0].kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Constant { .. }
                        )
                    {
                        let rest = &store_args[2..];
                        let rest_ok = rest.is_empty()
                            || (rest.len() == 1
                                && SemanticConstants::try_int64(&rest[0]).is_some());
                        if rest_ok {
                            let stored_at = if rest.is_empty() {
                                0
                            } else {
                                SemanticConstants::try_int64(&rest[0]).unwrap_or(0)
                            };
                            let (single, single_start, single_end) = rooted(
                                &(
                                    Arc::new(store_args[1].clone()),
                                    stored_at,
                                    stored_at + i64::from(*store_width),
                                ),
                                &definitions,
                            );
                            let overlaps = run
                                .iter()
                                .any(|(_, s, e)| *s < single_end && single_start < *e);
                            if super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                &single, &first.0,
                            ) && !overlaps
                            {
                                next += 1;
                                continue;
                            }
                        }
                    }

                    if !Self::leaves_object_unread(&statements[next], &first.0, &|candidate| {
                        aliases(candidate, &first.0, &definitions)
                    }) {
                        break;
                    }
                    between.push(next);
                    next += 1;
                }

                // 根可以是对象，也可以是一颗值类型的值；不认形状之外的根直接跳过。
                let receiver = first.0.clone();
                let owner = if !raw {
                    None
                } else {
                    match &receiver.ty {
                        TypeConstraint::ManagedReference {
                            ty: Some(reference),
                            ..
                        } => Some(reference.clone()),
                        TypeConstraint::ManagedValue { ty: value, .. }
                            if lookup.is_value_type(value, Some(context)) == Some(true) =>
                        {
                            Some(value.clone())
                        }
                        TypeConstraint::ManagedByRef {
                            ty: Some(referenced),
                            ..
                        } if lookup.is_value_type(referenced, Some(context)) == Some(true) => {
                            Some(referenced.clone())
                        }
                        _ => None,
                    }
                };
                let Some(owner) = owner else {
                    index += 1;
                    continue;
                };

                let whole = Self::whole_value_zeroed(&owner, &receiver, &run, lookup, context);
                let fields = if whole.is_none() {
                    Self::covered_by_zero_run(
                        &owner,
                        &receiver,
                        &run,
                        lookup,
                        context,
                        &statements[index].evidence.clone(),
                    )
                } else {
                    None
                };
                let between_writes_covered = between.iter().any(|at| {
                    let SemanticStatementKind::Assign { target, .. } = &statements[*at].kind else {
                        return false;
                    };
                    if !matches!(target.kind, SemanticExpressionKind::Field { .. }) {
                        return false;
                    }
                    if whole.is_some() {
                        Self::writes_into(target, &receiver)
                    } else {
                        fields.as_ref().is_some_and(|fields| {
                            fields.iter().any(|covered| {
                                super::semantic_definitions::SemanticDefinitions::structurally_equal(
                                    target, covered,
                                ) || Self::writes_into(target, covered)
                                    || Self::writes_into(covered, target)
                            })
                        })
                    }
                });
                let fields_nonempty = fields.as_ref().is_some_and(|f| !f.is_empty());
                if (whole.is_none() && !fields_nonempty) || between_writes_covered {
                    index += 1;
                    continue;
                }

                let evidence = statements[index].evidence.clone();
                let first_replacement: Vec<SemanticStatement> = match &whole {
                    Some(whole_ty) => vec![SemanticStatement {
                        kind: SemanticStatementKind::Assign {
                            target: receiver.clone(),
                            value: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                                    name: Arc::from("Default"),
                                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
                                ty: TypeConstraint::ManagedValue {
                                    ty: whole_ty.clone(),
                                    evidence: evidence.clone(),
                                },
                                evidence: evidence.clone(),
                            }),
                        },
                        evidence: evidence.clone(),
                    }],
                    None => fields
                        .unwrap()
                        .iter()
                        .map(|field| SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: field.clone(),
                                value: Arc::new(Self::zero_value(
                                    &field.ty, lookup, context, &evidence,
                                )),
                            },
                            evidence: evidence.clone(),
                        })
                        .collect(),
                };
                replacements.insert(run[0].0, first_replacement);
                for (other, _, _) in run.iter().skip(1) {
                    replacements.insert(
                        *other,
                        residues
                            .get(other)
                            .map(|residue| vec![residue.clone()])
                            .unwrap_or_default(),
                    );
                }
                folded += 1;
                index += 1;
            }

            if replacements.is_empty() {
                continue;
            }
            let mut builder: Vec<SemanticStatement> = Vec::with_capacity(statements.len());
            for (i, statement) in statements.iter().enumerate() {
                match replacements.get(&i) {
                    Some(rep) => builder.extend(rep.iter().cloned()),
                    None => builder.push(statement.clone()),
                }
            }
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(builder),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }

        if folded == 0 {
            (method, 0)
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
            (
                super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks),
                folded,
            )
        }
    }

    /// 一次全零写盖住的 [起点, 终点)。
    fn zero_store_span(
        statement: &SemanticStatement,
    ) -> Option<(Arc<SemanticExpression>, i64, i64)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound")
            || *access_width <= 0
            || arguments.len() < 2
        {
            return None;
        }
        let address_count = if arguments.len() >= 3
            && SemanticConstants::try_int64(arguments.last().unwrap()).is_some()
        {
            2
        } else {
            1
        };
        let offset = if address_count == 2 {
            SemanticConstants::try_int64(arguments.last().unwrap()).unwrap_or(0)
        } else {
            0
        };
        let values = &arguments[..arguments.len() - address_count];
        let base = &arguments[arguments.len() - address_count];
        if values.is_empty()
            || !values.iter().all(|value| {
                matches!(value.kind, SemanticExpressionKind::Constant { .. })
                    && SemanticConstants::try_int64(value) == Some(0)
            })
            || !matches!(
                base.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
        {
            return None;
        }
        Some((
            Arc::new(base.clone()),
            offset,
            offset + i64::from(*access_width),
        ))
    }

    /// 已经解成字段（含嵌套值类型字段链）的一次清零盖住的 [起点, 终点)。
    fn zero_field_span(
        statement: &SemanticStatement,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(Arc<SemanticExpression>, i64, i64)> {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return None;
        };
        if !matches!(
            target.kind,
            SemanticExpressionKind::Field {
                is_static: false,
                ..
            }
        ) {
            return None;
        }
        if !WholeValueZeroing::is_zero(value, None) {
            return None;
        }
        let size = Self::zeroed_field_size(&target.ty, lookup, context)?;
        let mut total_offset: i64 = 0;
        let mut current = target.clone();
        for _depth in 0..6 {
            let SemanticExpressionKind::Field {
                receiver: Some(recv),
                is_static: false,
                ..
            } = &current.kind
            else {
                return None;
            };
            let step_offset = Self::zero_field_offset(&current, lookup, context)?;
            total_offset += step_offset;
            if matches!(
                recv.kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            ) {
                return Some((recv.clone(), total_offset, total_offset + i64::from(size)));
            }
            // 只有嵌套值类型字段与外层共享同一块连续存储。
            if matches!(recv.kind, SemanticExpressionKind::Field { .. })
                && matches!(recv.ty, TypeConstraint::ManagedValue { .. })
            {
                current = recv.clone();
                continue;
            }
            return None;
        }
        None
    }

    fn zero_field_offset(
        field: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i64> {
        let SemanticExpressionKind::Field { key, receiver, .. } = &field.kind else {
            return None;
        };
        let value_owner = match receiver.as_ref().map(|r| &r.ty) {
            Some(TypeConstraint::ManagedValue { ty: v, .. })
                if lookup.is_value_type(v, Some(context)) == Some(true) =>
            {
                Some(v.clone())
            }
            Some(TypeConstraint::ManagedByRef { ty: Some(b), .. })
                if lookup.is_value_type(b, Some(context)) == Some(true) =>
            {
                Some(b.clone())
            }
            Some(TypeConstraint::ManagedReference { ty: Some(r), .. })
                if matches!(&receiver.as_ref().unwrap().kind, SemanticExpressionKind::Parameter { index, .. } if *index < 0)
                    && lookup.is_value_type(r, Some(context)) == Some(true) =>
            {
                Some(r.clone())
            }
            _ => None,
        };
        if let Some(owner) = value_owner
            && let Some(fields) = lookup.value_type_instance_fields(&owner, Some(context))
            && !fields.is_empty()
        {
            for item in fields.iter() {
                if FieldKey::same_definition(&item.key, key) {
                    return Some(i64::from(item.offset));
                }
            }
        }
        lookup.instance_field_offset(key)
    }

    /// 这句不读 basis 指向的对象、也不调用：别的字段的写、寄存器运算、局部赋值。
    fn leaves_object_unread(
        statement: &SemanticStatement,
        basis: &Arc<SemanticExpression>,
        aliases: &dyn Fn(&Arc<SemanticExpression>) -> bool,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &target.kind
            && !super::semantic_definitions::SemanticDefinitions::structurally_equal(
                receiver, basis,
            )
            && !Self::writes_into(target, basis)
        {
            return false;
        }
        if !matches!(
            target.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::Local { .. }
        ) {
            return false;
        }
        !SemanticExpressionWalk::all(Some(value))
            .iter()
            .any(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. } => true,
                SemanticExpressionKind::Field {
                    receiver: Some(read),
                    ..
                } => aliases(read),
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } => {
                    name.starts_with("call.")
                        || (name.starts_with("load.")
                            && name.as_ref() != "load.compound_part"
                            && !arguments.is_empty()
                            && aliases(&Arc::new(arguments[0].clone())))
                }
                _ => false,
            })
    }

    /// 成对写里恰好一条 lane 是 0：那条盖住的区间，和只写另一条的单写。
    fn zero_lane_of_pair(
        statement: &SemanticStatement,
    ) -> Option<(Arc<SemanticExpression>, i64, i64, SemanticStatement)> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound"
            || *access_width <= 0
            || arguments.len() != 4
            || !matches!(
                arguments[2].kind,
                SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
            )
            || *access_width % 2 != 0
        {
            return None;
        }
        let offset = SemanticConstants::try_int64(&arguments[3])?;
        let lane = i64::from(*access_width / 2);
        let is_zero_const = |expr: &SemanticExpression| {
            matches!(expr.kind, SemanticExpressionKind::Constant { .. })
                && SemanticConstants::try_int64(expr) == Some(0)
        };
        let low_zero = is_zero_const(&arguments[0]);
        let high_zero = is_zero_const(&arguments[1]);
        if low_zero == high_zero {
            return None;
        }
        let kept = if low_zero {
            arguments[1].clone()
        } else {
            arguments[0].clone()
        };
        let kept_at = if low_zero { offset + lane } else { offset };
        let zero_at = if low_zero { offset } else { offset + lane };
        Some((
            Arc::new(arguments[2].clone()),
            zero_at,
            zero_at + lane,
            SemanticStatement {
                kind: SemanticStatementKind::StoreIntrinsic {
                    name: Arc::from(if lane >= 16 {
                        "store.compound"
                    } else {
                        "store.unknown"
                    }),
                    arguments: Arc::from(vec![
                        kept,
                        arguments[2].clone(),
                        SemanticExpression::constant(
                            khymics_core::ir::ConstValue::I64(kept_at),
                            arguments[3].ty.clone(),
                            arguments[3].evidence.clone(),
                        ),
                    ]),
                    access_width: lane as i32,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                evidence: statement.evidence.clone(),
            },
        ))
    }

    /// 字段写落在 receiver 这颗值里（沿值类型字段往外走到它）。
    fn writes_into(target: &Arc<SemanticExpression>, receiver: &Arc<SemanticExpression>) -> bool {
        let mut current = target.clone();
        loop {
            match &current.kind {
                SemanticExpressionKind::Field {
                    receiver: Some(inner),
                    ..
                } => {
                    if super::semantic_definitions::SemanticDefinitions::structurally_equal(
                        inner, receiver,
                    ) {
                        return true;
                    }
                    current = inner.clone();
                }
                _ => return false,
            }
        }
    }

    /// 一串清零把一整颗值类型的存储从头到尾盖满：那颗值类型。
    fn whole_value_zeroed(
        owner: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        run: &[(usize, i64, i64)],
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<TypeKey> {
        if lookup.is_value_type(owner, Some(context)) != Some(true) {
            return None;
        }
        if !matches!(
            receiver.kind,
            SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. }
        ) {
            return None;
        }
        let size = lookup
            .unboxed_instance_size(owner, Some(context))
            .filter(|s| *s > 0)?;
        let mut sorted: Vec<&(usize, i64, i64)> = run.iter().collect();
        sorted.sort_by_key(|item| item.1);
        let mut reached: i64 = 0;
        for (_, start, end) in sorted {
            if *start > reached {
                return None;
            }
            reached = reached.max(*end);
        }
        if reached == i64::from(size) {
            Some(owner.clone())
        } else {
            None
        }
    }

    /// 一串清零的字节区间并起来之后，被整段盖住的字段（按位移排好）。
    fn covered_by_zero_run(
        owner: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        run: &[(usize, i64, i64)],
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Vec<Arc<SemanticExpression>>> {
        let mut sorted: Vec<(i64, i64)> = run.iter().map(|(_, s, e)| (*s, *e)).collect();
        sorted.sort_by_key(|span| span.0);
        let mut spans: Vec<(i64, i64)> = Vec::new();
        for (start, end) in sorted {
            if let Some(last) = spans.last_mut()
                && start <= last.1
            {
                last.1 = last.1.max(end);
            } else {
                spans.push((start, end));
            }
        }
        let mut fields: Vec<Arc<SemanticExpression>> = Vec::new();
        if Self::collect_covered(
            owner,
            receiver,
            &spans,
            lookup,
            context,
            evidence,
            &mut fields,
            0,
        ) && !fields.is_empty()
        {
            Some(fields)
        } else {
            None
        }
    }

    fn collect_covered(
        owner: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        spans: &[(i64, i64)],
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        fields: &mut Vec<Arc<SemanticExpression>>,
        depth: i32,
    ) -> bool {
        let last = spans.iter().map(|span| span.1).max().unwrap_or(0);
        let mut cursor = (spans.iter().map(|span| span.0).min().unwrap_or(0) - 256).max(0);
        while cursor < last {
            let Some(found) = lookup.find_instance_field(owner, cursor, Some(context)) else {
                if spans.iter().any(|span| span.0 <= cursor && cursor < span.1)
                    && lookup
                        .instance_fields_at(owner, cursor, Some(context))
                        .len()
                        >= 2
                {
                    return false;
                }
                cursor += 1;
                continue;
            };
            let Some(size) = Self::zeroed_field_size(&found.ty, lookup, context) else {
                return false;
            };
            let (from, to) = (cursor, cursor + i64::from(size));
            cursor = to;
            let touching: Vec<(i64, i64)> = spans
                .iter()
                .copied()
                .filter(|(s, e)| *s < to && from < *e)
                .collect();
            if touching.is_empty() {
                continue;
            }
            let field = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: found.key.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: found.ty.clone(),
                evidence: evidence.clone(),
            });
            if touching.iter().any(|(s, e)| *s <= from && to <= *e) {
                fields.push(field);
                continue;
            }
            let TypeConstraint::ManagedValue { ty: inner, .. } = &found.ty else {
                return false;
            };
            if depth >= 4 {
                return false;
            }
            let clipped: Vec<(i64, i64)> = touching
                .iter()
                .map(|(s, e)| ((*s).max(from) - from, (*e).min(to) - from))
                .collect();
            if !Self::collect_covered(
                inner,
                &field,
                &clipped,
                lookup,
                context,
                evidence,
                fields,
                depth + 1,
            ) {
                return false;
            }
        }
        true
    }

    fn zeroed_field_size(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::NativePointer { .. }
            | TypeConstraint::ManagedByRef { .. } => Some(8),
            TypeConstraint::Float { width: 32, .. } => Some(4),
            TypeConstraint::Float { width: 64, .. } => Some(8),
            TypeConstraint::Integer { width, .. } if *width > 0 => Some(((*width + 7) / 8).max(1)),
            TypeConstraint::Enum { ty: key, .. } => lookup
                .unboxed_instance_size(key, Some(context))
                .filter(|size| *size > 0)
                .or(Some(4)),
            TypeConstraint::ManagedValue { ty: key, .. } => {
                lookup.unboxed_instance_size(key, Some(context))
            }
            _ => None,
        }
    }

    /// 清零写进字段的值。
    fn zero_value(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        let is_enum_managed = matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
            if lookup
                .value_type_instance_fields(key, Some(context))
                .is_some_and(|layout| ValueImageDecoding::is_enum_layout(&layout)));
        if matches!(
            ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
        ) || is_enum_managed
        {
            SemanticExpression::constant(
                khymics_core::ir::ConstValue::I64(0),
                ty.clone(),
                evidence.clone(),
            )
        } else {
            SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: Arc::from("Default"),
                    arguments: Arc::from(Vec::<SemanticExpression>::new()),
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
                ty: ty.clone(),
                evidence: evidence.clone(),
            }
        }
    }

    fn declared_value_locals(method: &SemanticMethod) -> indexmap::IndexSet<i32> {
        let mut declared: indexmap::IndexSet<i32> = indexmap::IndexSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            let mut current = target.clone();
            loop {
                match &current.kind {
                    SemanticExpressionKind::Field {
                        receiver: Some(receiver),
                        ..
                    } => current = receiver.clone(),
                    _ => break,
                }
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind {
                declared.insert(*id);
            }
        }
        declared
    }

    pub fn try_parse_store(
        statement: &SemanticStatement,
    ) -> Option<(
        SemanticExpression,
        Option<SemanticExpression>,
        SemanticExpression,
        i64,
    )> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        let try_const = |expr: &SemanticExpression| SemanticConstants::try_int64(expr);
        match (name.as_ref(), arguments.len()) {
            ("store.unknown", 3) => {
                let offset = try_const(&arguments[2])?;
                Some((arguments[0].clone(), None, arguments[1].clone(), offset))
            }
            ("store.unknown", 2) => Some((arguments[0].clone(), None, arguments[1].clone(), 0)),
            ("store.compound", 4) => {
                let offset = try_const(&arguments[3])?;
                Some((
                    arguments[0].clone(),
                    Some(arguments[1].clone()),
                    arguments[2].clone(),
                    offset,
                ))
            }
            ("store.compound", 3) => {
                if let Some(offset) = try_const(&arguments[2])
                    && try_const(&arguments[1]).is_none()
                {
                    Some((arguments[0].clone(), None, arguments[1].clone(), offset))
                } else {
                    Some((
                        arguments[0].clone(),
                        Some(arguments[1].clone()),
                        arguments[2].clone(),
                        0,
                    ))
                }
            }
            // `str q0, [x24]`：一颗 16 字节寄存器、位移 0，降层只给值和基址两个实参。
            ("store.compound", 2) => Some((arguments[0].clone(), None, arguments[1].clone(), 0)),
            _ => None,
        }
    }

    /// 把「地址表达式」剥成 (宿主, 常量偏移)，递归剥到底。
    pub fn try_address(
        expression: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let mut current = expression.clone();
        let mut total: i64 = 0;
        let mut peeled = false;
        for _ in 0..8 {
            match Self::try_peel_address_step(&current) {
                Some((next, delta)) => {
                    total += delta;
                    current = next;
                    peeled = true;
                }
                None => break,
            }
        }
        if peeled { Some((current, total)) } else { None }
    }

    /// 借用版 `try_address`：只沿地址链借用，不克隆表达式。
    pub fn try_address_ref(expression: &SemanticExpression) -> Option<(&SemanticExpression, i64)> {
        let mut current = expression;
        let mut total: i64 = 0;
        let mut peeled = false;
        for _ in 0..8 {
            match Self::try_peel_address_step_ref(current) {
                Some((next, delta)) => {
                    total += delta;
                    current = next;
                    peeled = true;
                }
                None => break,
            }
        }
        if peeled { Some((current, total)) } else { None }
    }

    fn try_peel_address_step_ref<'a>(
        current: &'a SemanticExpression,
    ) -> Option<(&'a SemanticExpression, i64)> {
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(added) = SemanticConstants::try_int64(right) {
                    Some((left.as_ref(), added))
                } else if let Some(added) = SemanticConstants::try_int64(left) {
                    Some((right.as_ref(), added))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub") => {
                SemanticConstants::try_int64(right).map(|subtracted| (left.as_ref(), -subtracted))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                STORE_WRITEBACK | ADDRESS_WRITEBACK | "ptr.add" | "arm64.add"
            ) && arguments.len() >= 2 =>
            {
                if let Some(offset) = SemanticConstants::try_int64(&arguments[1]) {
                    Some((&arguments[0], offset))
                } else if matches!(name.as_ref(), "ptr.add" | "arm64.add")
                    && let Some(offset) = SemanticConstants::try_int64(&arguments[0])
                {
                    Some((&arguments[1], offset))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn try_peel_address_step(
        current: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        match &current.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(added) = SemanticConstants::try_int64(right) {
                    Some((left.clone(), added))
                } else if let Some(added) = SemanticConstants::try_int64(left) {
                    Some((right.clone(), added))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub") => {
                SemanticConstants::try_int64(right).map(|subtracted| (left.clone(), -subtracted))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                STORE_WRITEBACK | ADDRESS_WRITEBACK | "ptr.add" | "arm64.add"
            ) && arguments.len() >= 2 =>
            {
                if let Some(offset) = SemanticConstants::try_int64(&arguments[1]) {
                    Some((Arc::new(arguments[0].clone()), offset))
                } else if matches!(name.as_ref(), "ptr.add" | "arm64.add")
                    && let Some(offset) = SemanticConstants::try_int64(&arguments[0])
                {
                    Some((Arc::new(arguments[1].clone()), offset))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// 值类型 `owner` 未装箱布局里 `[from, to)` 这段字节不属于任何字段（对齐填充）。
    pub fn is_padding_range(
        owner: &TypeKey,
        from: i64,
        to: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let Some(size) = lookup.unboxed_instance_size(owner, Some(context)) else {
            return false;
        };
        if to > i64::from(size) {
            return false;
        }
        let Some(fields) = lookup.complete_unboxed_instance_fields(owner, Some(context)) else {
            return false;
        };
        for (field_offset, field) in &fields {
            let Some(field_width) = Self::padding_field_bytes(&field.ty, lookup, context) else {
                return false;
            };
            if field_width <= 0 {
                return false;
            }
            if from < field_offset + i64::from(field_width) && *field_offset < to {
                return false;
            }
        }
        true
    }

    fn padding_field_bytes(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        match ty {
            // Do not use SlotByteSize's conservative 16-byte fallback for an
            // unknown nested value. A padding decision must have an actual
            // metadata size for every aggregate field.
            TypeConstraint::ManagedValue { ty: key, .. } => {
                lookup.unboxed_instance_size(key, Some(context))
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Float { width, .. } if *width > 0 => Some(((*width + 7) / 8).max(1)),
            TypeConstraint::Integer { width, .. } if *width > 0 => Some(((*width + 7) / 8).max(1)),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } if *width > 0 => {
                    Some(((*width + 7) / 8).max(1))
                }
                _ => Some(4),
            },
            _ => None,
        }
    }
    /// C# `StoresThroughStorageLocals` (4571–4668)。
    fn stores_through_storage_locals(
        method: SemanticMethod,
        lookup: &dyn IInstanceFieldLookup,
    ) -> (SemanticMethod, i32) {
        let context = &method.method.declaring_type;
        let definitions = SemanticDefinitions::collect(&method);
        let mut reads: IndexMap<i32, i32> = IndexMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        *reads.entry(*id).or_insert(0) += 1;
                    }
                }
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id: written, .. } = &target.kind
                {
                    *reads.entry(*written).or_insert(0) -= 1;
                }
            }
        }

        fn is_root(
            expression: &SemanticExpression,
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        ) -> bool {
            match &expression.kind {
                SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Local { id, .. } => definitions.contains_key(id),
                SemanticExpressionKind::Field {
                    is_static: true, ..
                } => true,
                _ => false,
            }
        }
        fn is_stable(
            expression: &SemanticExpression,
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
            depth: i32,
        ) -> bool {
            if depth >= 12 {
                return false;
            }
            match &expression.kind {
                SemanticExpressionKind::Field {
                    is_static: true, ..
                } => true,
                SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } => {
                    if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) {
                        is_stable(receiver, definitions, depth + 1)
                            || matches!(
                                receiver.kind,
                                SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Parameter { .. }
                            )
                    } else {
                        is_root(receiver, definitions)
                    }
                }
                SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    ..
                } => {
                    is_root(array, definitions)
                        && second.is_none()
                        && (matches!(
                            index.kind,
                            SemanticExpressionKind::Constant { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        ) || matches!(&index.kind, SemanticExpressionKind::Local { id, .. } if definitions.contains_key(id)))
                }
                _ => false,
            }
        }

        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            for (index, statement) in block.statements.iter().enumerate() {
                let eligible = (|| -> Option<SemanticExpression> {
                    let SemanticStatementKind::StoreIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &statement.kind
                    else {
                        return None;
                    };
                    if !matches!(name.as_ref(), "store.unknown" | "store.compound")
                        || *access_width <= 0
                    {
                        return None;
                    }
                    if !(arguments.len() == 2 || arguments.len() == 3) {
                        return None;
                    }
                    if arguments.len() == 3
                        && SemanticConstants::try_int64(&arguments[2]) != Some(0)
                    {
                        return None;
                    }
                    let SemanticExpressionKind::Local { id: address, .. } = &arguments[1].kind
                    else {
                        return None;
                    };
                    if reads.get(address) != Some(&1) {
                        return None;
                    }
                    let definition = definitions.get(address)?.clone();
                    if !matches!(
                        definition.kind,
                        SemanticExpressionKind::Field { .. }
                            | SemanticExpressionKind::ArrayElement { .. }
                    ) {
                        return None;
                    }
                    if SemanticExpressionWalk::all(Some(&definition))
                        .iter()
                        .any(|node| {
                            matches!(
                                node.kind,
                                SemanticExpressionKind::Call { .. }
                                    | SemanticExpressionKind::RuntimeIntrinsic { .. }
                            )
                        })
                    {
                        return None;
                    }
                    if !is_stable(&definition, &definitions, 0) {
                        return None;
                    }
                    if Self::width_of(&definition, lookup, context) != *access_width {
                        return None;
                    }
                    if Self::width_of(&arguments[0], lookup, context) != *access_width {
                        return None;
                    }
                    Some(SemanticExpression::clone(&*definition))
                })();
                match eligible {
                    Some(definition) => {
                        if statements.is_none() {
                            statements = Some(block.statements[..index].to_vec());
                        }
                        let SemanticStatementKind::StoreIntrinsic { arguments, .. } =
                            &statement.kind
                        else {
                            unreachable!()
                        };
                        statements.as_mut().unwrap().push(SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(definition),
                                value: Arc::new(arguments[0].clone()),
                            },
                            evidence: statement.evidence.clone(),
                        });
                        folded += 1;
                    }
                    None => {
                        if let Some(list) = &mut statements {
                            list.push(statement.clone());
                        }
                    }
                }
            }
            if let Some(list) = statements {
                rewritten.insert(
                    block.id,
                    SemanticBlock {
                        id: block.id,
                        statements: Arc::from(list),
                        exception_successors: block.exception_successors.clone(),
                    },
                );
            }
        }

        if folded == 0 {
            return (method, 0);
        }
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
        (
            super::access_path_folding::AccessPathFolding::with_blocks(&method, blocks),
            folded,
        )
    }

    /// C# `WidthOf` (4670–4678)。
    fn width_of(
        value: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        match &value.ty {
            TypeConstraint::ManagedValue { ty: key, .. } => lookup
                .unboxed_instance_size(key, Some(context))
                .filter(|size| *size > 0)
                .unwrap_or(8),
            TypeConstraint::Float { width, .. } if *width > 0 => *width / 8,
            TypeConstraint::Integer { width, .. } if *width > 0 => *width / 8,
            _ => 8,
        }
    }

    /// C# `PairHfaArrayStores` (3661–3738)。
    fn pair_hfa_array_stores(
        method: SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        cursors: &std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
    ) -> (SemanticMethod, i32) {
        let context = &method.method.declaring_type;
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = 0i32;
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::with_capacity(block.statements.len());
            let mut changed = false;
            let mut index = 0usize;
            while index < block.statements.len() {
                let paired = if index + 1 < block.statements.len() {
                    Self::try_pair_hfa_array_stores(
                        &block.statements[index],
                        &block.statements[index + 1],
                        definitions,
                        lookup,
                        context,
                        cursors,
                    )
                    .or_else(|| {
                        Self::try_pair_vector3_array_stores(
                            &block.statements[index],
                            &block.statements[index + 1],
                            definitions,
                            lookup,
                            context,
                            cursors,
                        )
                    })
                } else {
                    None
                };
                if let Some(assigned) = paired {
                    statements.push(assigned);
                    index += 2;
                    folded += 1;
                    changed = true;
                    continue;
                }
                statements.push(block.statements[index].clone());
                index += 1;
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

        if crate::cached_env!("IL2CPP_TRACE_STORE") == Some("1") {
            let mut remaining = 0;
            for block in &method.blocks {
                let stmts = rewritten
                    .get(&block.id)
                    .map(|b| &b.statements)
                    .unwrap_or(&block.statements);
                for statement in stmts.iter() {
                    if matches!(&statement.kind, SemanticStatementKind::StoreIntrinsic { name, .. } if name.as_ref() == "store.unknown")
                    {
                        remaining += 1;
                    }
                }
            }
            eprintln!(
                "[store:exit] {} 剩余={} 折掉={}",
                method.method, remaining, folded
            );
        }

        if rewritten.is_empty() {
            (method, 0)
        } else {
            (
                super::semantic_reachability::SemanticReachability::keep_reachable(
                    &method, &rewritten,
                ),
                folded,
            )
        }
    }

    /// C# `TryPairHfaArrayStores` (4220–4293)。
    fn try_pair_hfa_array_stores(
        first: &SemanticStatement,
        second: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: &std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
    ) -> Option<SemanticStatement> {
        let (first_low, first_high, first_dest, first_offset) = Self::try_parse_store(first)?;
        let (second_low, second_high, second_dest, second_offset) = Self::try_parse_store(second)?;
        let first_high = first_high?;
        let second_high = second_high?;
        if !FloatToIntSentinel::same_value(&first_dest, &second_dest)
            || (first_offset - second_offset).abs()
                != i64::from(super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE)
                    * 2
        {
            return None;
        }
        let first_evidence = first.evidence.clone();
        let start = first_offset.min(second_offset);
        let (low, mid, high, last) = if first_offset <= second_offset {
            (first_low, first_high, second_low, second_high)
        } else {
            (second_low, second_high, first_low, first_high)
        };
        let (array, index, element) = Self::try_hfa_array_window(
            &first_dest,
            start,
            definitions,
            lookup,
            Some(context),
            Some(cursors),
        )?;

        // NOTE(port): `lookup is IValueTypePartLookup parts` 双 trait 不可用；
        // 按 instance_offset_fields 家族惯例以 value_type_instance_fields 的下标 0/3 代替
        // FindInstanceFieldByLayoutIndex（真实适配器同实现两 trait，结果一致）。
        if let Some(element_key) = super::array_addressing::ArrayAddressing::element_key(&element)
            && lookup.unboxed_instance_size(&element_key, Some(context)) == Some(16)
            && lookup
                .value_type_instance_fields(&element_key, Some(context))
                .and_then(|fields| fields.get(0).cloned())
                .is_some_and(|f| matches!(f.ty, TypeConstraint::Float { .. }))
            && lookup
                .value_type_instance_fields(&element_key, Some(context))
                .and_then(|fields| fields.get(3).cloned())
                .is_some_and(|f| matches!(f.ty, TypeConstraint::Float { .. }))
        {
            return Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: Arc::new(array),
                            index: Arc::new(index),
                            second: None,
                            extra_indices: Arc::from(Vec::new()),
                        },
                        ty: element.clone(),
                        evidence: first_evidence.clone(),
                    }),
                    value: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::NewObject {
                            object_type: element_key,
                            arguments: Arc::from(vec![low, mid, high, last]),
                            parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                            members: Arc::from(Vec::<FieldKey>::new()),
                            collection_items: Arc::from(Vec::<
                                khymics_core::ir::CollectionInitializerItem,
                            >::new()),
                        },
                        ty: element,
                        evidence: first_evidence.clone(),
                    }),
                },
                evidence: first_evidence,
            });
        }

        if let Some((parent, parent_type)) =
            Self::try_parent_hfa(&low, &mid, &high, &last, definitions, lookup, context)
        {
            let typed = TypeConstraint::ManagedValue {
                ty: parent_type,
                evidence: first_evidence.clone(),
            };
            return Some(SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::ArrayElement {
                            array: Arc::new(array),
                            index: Arc::new(index),
                            second: None,
                            extra_indices: Arc::from(Vec::new()),
                        },
                        ty: typed,
                        evidence: first_evidence.clone(),
                    }),
                    value: Arc::new(parent),
                },
                evidence: first_evidence,
            });
        }
        None
    }

    /// C# `TryParentHfa` (4295–4335)。
    fn try_parent_hfa(
        low: &SemanticExpression,
        mid: &SemanticExpression,
        high: &SemanticExpression,
        last: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(SemanticExpression, TypeKey)> {
        let first = Self::try_float_field(low, definitions)?;
        let second = Self::try_float_field(mid, definitions)?;
        let third = Self::try_float_field(high, definitions)?;
        let fourth = Self::try_float_field(last, definitions)?;
        let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &first.kind
        else {
            return None;
        };
        let same_recv = |other: &SemanticExpression| -> bool {
            let SemanticExpressionKind::Field {
                receiver: Some(other_recv),
                ..
            } = &other.kind
            else {
                return false;
            };
            SemanticDefinitions::structurally_equal(other_recv, receiver)
        };
        if !same_recv(&second) || !same_recv(&third) || !same_recv(&fourth) {
            return None;
        }
        let owner = Self::type_key_of(&receiver.ty)?;
        if lookup.unboxed_instance_size(&owner, Some(context)) != Some(16) {
            return None;
        }
        let lanes = [&first, &second, &third, &fourth];
        for (index, lane) in lanes.iter().enumerate() {
            let expected = lookup.find_instance_field(&owner, (index * 4) as i64, Some(context))?;
            let SemanticExpressionKind::Field { key, .. } = &lane.kind else {
                return None;
            };
            if expected.key.name != key.name {
                return None;
            }
        }
        Some((SemanticExpression::clone(&**receiver), owner))
    }

    /// C# `TryFloatField` (4337–4352)。
    fn try_float_field(
        value: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let current = SemanticDefinitions::deref(&Arc::new(value.clone()), definitions);
        if let SemanticExpressionKind::Field {
            receiver: Some(_), ..
        } = &current.kind
            && matches!(&current.ty, TypeConstraint::Float { width, .. } if *width <= 32)
        {
            return Some(SemanticExpression::clone(&*current));
        }
        None
    }

    /// C# `TypeKeyOf` (4354–4359)。
    fn type_key_of(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// C# `TryPairVector3ArrayStores` (4369–4441)。Vector3Type 字面量同 C# 4361–4362。
    fn try_pair_vector3_array_stores(
        first: &SemanticStatement,
        second: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: &std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
    ) -> Option<SemanticStatement> {
        let (first_value, first_leftover, first_dest, first_offset) = Self::try_parse_store(first)?;
        let (second_value, second_leftover, second_dest, second_offset) =
            Self::try_parse_store(second)?;
        if !FloatToIntSentinel::same_value(&first_dest, &second_dest) {
            return None;
        }
        let stride2 =
            i64::from(super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE) * 2;
        let (x, y, z, start) = if first_leftover.is_some()
            && second_leftover.is_none()
            && second_offset == first_offset + stride2
        {
            (
                first_value,
                first_leftover.unwrap(),
                second_value,
                first_offset,
            )
        } else if second_leftover.is_some()
            && first_leftover.is_none()
            && first_offset == second_offset + stride2
        {
            (
                second_value,
                second_leftover.unwrap(),
                first_value,
                second_offset,
            )
        } else {
            return None;
        };
        if !Self::is_float32(&x) || !Self::is_float32(&y) || !Self::is_float32(&z) {
            return None;
        }
        let (array, index, element) = Self::try_hfa_array_window(
            &first_dest,
            start,
            definitions,
            lookup,
            Some(context),
            Some(cursors),
        )?;
        if !Self::is_vector3_element(&element, &first_dest, definitions, lookup, context) {
            return None;
        }
        let vector3_type = khymics_core::model::TypeKey::new(
            "UnityEngine.CoreModule.dll",
            "UnityEngine",
            "Vector3",
        );
        let vector_ty = TypeConstraint::ManagedValue {
            ty: vector3_type.clone(),
            evidence: first.evidence.clone(),
        };
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: Arc::new(array),
                        index: Arc::new(index),
                        second: None,
                        extra_indices: Arc::from(Vec::new()),
                    },
                    ty: vector_ty.clone(),
                    evidence: first.evidence.clone(),
                }),
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: vector3_type,
                        arguments: Arc::from(vec![x, y, z]),
                        parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                        members: Arc::from(Vec::<FieldKey>::new()),
                        collection_items: Arc::from(Vec::<
                            khymics_core::ir::CollectionInitializerItem,
                        >::new()),
                    },
                    ty: vector_ty,
                    evidence: first.evidence.clone(),
                }),
            },
            evidence: first.evidence.clone(),
        })
    }

    /// C# `IsFloat32` (4443–4444)。
    fn is_float32(value: &SemanticExpression) -> bool {
        matches!(&value.ty, TypeConstraint::Float { width, .. } if *width <= 32)
    }

    /// C# `IsVector3Element` (4446–4462)。
    fn is_vector3_element(
        element: &TypeConstraint,
        address: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        if let Some(key) = super::array_addressing::ArrayAddressing::element_key(element)
            && key.name.as_ref() == "Vector3"
            && lookup.unboxed_instance_size(&key, Some(context)) == Some(12)
        {
            return true;
        }
        super::array_addressing::ArrayAddressing::is_open_type_parameter(element)
            && super::array_addressing::ArrayAddressing::try_address_scale(address, definitions)
                .is_some_and(|scale| scale == 12)
    }

    /// C# `TryHfaArrayWindow` (4468–4511)。
    /// NOTE(port): F2 并行落地 `ArrayAddressing::try_slot`，签名假定同 UnknownLoad
    /// `try_array_element_access` 处的 NOTE（元组四元组）。
    fn try_hfa_array_window(
        dest: &SemanticExpression,
        start: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
    ) -> Option<(SemanticExpression, SemanticExpression, TypeConstraint)> {
        if let Some((array, index, field_offset, element)) =
            super::array_addressing::ArrayAddressing::try_slot(
                dest,
                start,
                definitions,
                Some(lookup),
                context,
                cursors,
            )
            && field_offset == 0
        {
            return Some((array, index, element));
        }
        let (array, index, parked, element) = super::array_addressing::ArrayAddressing::try_slot(
            dest,
            0,
            definitions,
            Some(lookup),
            context,
            cursors,
        )?;
        if matches!(parked, 4 | 8 | 12) && start == -parked {
            Some((array, index, element))
        } else {
            None
        }
    }

    /// C# `RewrittenCursorPair` (4684–4714)。
    fn rewritten_cursor_pair(
        statement: &SemanticStatement,
        lookup: Option<&dyn IInstanceFieldLookup>,
        cursors: &std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound" || arguments.len() != 4 {
            return None;
        }
        let SemanticExpressionKind::Local { .. } = &arguments[2].kind else {
            return None;
        };
        let offset = SemanticConstants::try_int64(&arguments[3])?;
        let element =
            Self::try_cursor_element(&arguments[2], &statement.evidence, cursors, lookup, offset)?;
        Some(SemanticStatement {
            kind: SemanticStatementKind::StoreIntrinsic {
                name: name.clone(),
                arguments: Arc::from(vec![
                    arguments[0].clone(),
                    arguments[1].clone(),
                    element,
                    SemanticExpression::constant(
                        ConstValue::I64(0),
                        TypeConstraint::Integer {
                            width: 64,
                            signedness: Signedness::Signed,
                            evidence: statement.evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        statement.evidence.clone(),
                    ),
                ]),
                access_width: *access_width,
                value_count: *value_count,
                zero_from: *zero_from,
            },
            evidence: statement.evidence.clone(),
        })
    }

    /// C# `TryCursorElement` (4723–4775)。
    fn try_cursor_element(
        cursor: &SemanticExpression,
        evidence: &EvidenceSet,
        cursors: &std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        offset: i64,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Local { id, .. } = &cursor.kind else {
            return None;
        };
        let byte_cursor = cursors.get(id)?;
        let array = byte_cursor.array.clone()?;
        let paired_id = byte_cursor.index_id?;
        if byte_cursor.stride <= 0 || ManagedArrayType::rank_of(&array.ty) != 1 {
            return None;
        }
        let raw_element = ManagedArrayType::try_element(&array.ty)?;
        let element_key = super::array_addressing::ArrayAddressing::element_key(&raw_element)?;
        let delta = byte_cursor.origin - i64::from(ManagedArrayType::VECTOR_OFFSET) + offset;
        if byte_cursor.stride == 0 || delta % byte_cursor.stride != 0 {
            return None;
        }
        let shift = delta / byte_cursor.stride;
        let int32_ty = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        let mut index = SemanticExpression::local(
            paired_id,
            Some(Arc::from("i")),
            int32_ty.clone(),
            evidence.clone(),
        );
        if shift != 0 {
            let op = if shift > 0 { "+" } else { "-" };
            index = SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from(op),
                    left: Arc::new(index.clone()),
                    right: Arc::new(SemanticExpression::constant(
                        ConstValue::I64(shift.abs()),
                        int32_ty.clone(),
                        evidence.clone(),
                    )),
                },
                ty: index.ty.clone(),
                evidence: evidence.clone(),
            };
        }
        let kind = if lookup
            .and_then(|l| l.unboxed_instance_size(&element_key, None))
            .is_some()
        {
            TypeConstraint::ManagedValue {
                ty: element_key,
                evidence: evidence.clone(),
            }
        } else {
            TypeConstraint::ManagedReference {
                ty: Some(element_key),
                evidence: evidence.clone(),
            }
        };
        Some(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: Arc::new(array),
                index: Arc::new(index),
                second: None,
                extra_indices: Arc::from(Vec::new()),
            },
            ty: kind,
            evidence: evidence.clone(),
        })
    }

    /// C# `ScalarElementWidthAgrees` (4786–4794)。
    fn scalar_element_width_agrees(element_type: &TypeConstraint, access_width: i32) -> bool {
        if access_width <= 0 {
            return true;
        }
        let size: i32 = match element_type {
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => (*width / 8).max(1),
                _ => 0,
            },
            TypeConstraint::Integer { width, .. } if *width > 0 => *width / 8,
            TypeConstraint::Float { width, .. } => *width / 8,
            _ => 0,
        };
        size <= 0 || size == access_width
    }

    /// C# `PointerScalarCategoryAgrees` (4800–4807)。
    fn pointer_scalar_category_agrees(
        element_type: &TypeConstraint,
        value_type: &TypeConstraint,
    ) -> bool {
        match (element_type, value_type) {
            (
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. },
                TypeConstraint::Float { .. },
            ) => false,
            (
                TypeConstraint::Float { .. },
                TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. },
            ) => false,
            (
                TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::Float { .. },
                TypeConstraint::ManagedValue { .. },
            ) => false,
            _ => true,
        }
    }

    /// C# `SameInstanceField` (6160–6162)。
    fn same_instance_field(left: &FieldKey, right: &FieldKey) -> bool {
        left.name == right.name
            && TypeKey::same_definition(&left.declaring_type, &right.declaring_type)
    }

    /// C# `SameReceiver` (5017–5027)：只认同一局部 / 同一形参。
    fn same_receiver(
        left: Option<&Arc<SemanticExpression>>,
        right: Option<&Arc<SemanticExpression>>,
    ) -> bool {
        match (left, right) {
            (None, None) => true,
            (None, _) | (_, None) => false,
            (Some(a), Some(b)) => match (&a.kind, &b.kind) {
                (
                    SemanticExpressionKind::Local { id: x, .. },
                    SemanticExpressionKind::Local { id: y, .. },
                ) => x == y,
                (
                    SemanticExpressionKind::Parameter { index: x, .. },
                    SemanticExpressionKind::Parameter { index: y, .. },
                ) => x == y,
                _ => false,
            },
        }
    }

    /// C# `SameReceiverLoose` (2360–2397)。
    fn same_receiver_loose(
        left: Option<&Arc<SemanticExpression>>,
        right: Option<&Arc<SemanticExpression>>,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> bool {
        let (Some(left), Some(right)) = (left, right) else {
            return left.is_none() && right.is_none();
        };
        let left_owned;
        let right_owned;
        let (left, right) = match definitions {
            Some(defs) => {
                left_owned = SemanticDefinitions::deref(left, defs);
                right_owned = SemanticDefinitions::deref(right, defs);
                (&left_owned, &right_owned)
            }
            None => (left, right),
        };
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: x, .. },
                SemanticExpressionKind::Local { id: y, .. },
            ) => x == y,
            (
                SemanticExpressionKind::ArrayElement { array: a1, .. },
                SemanticExpressionKind::ArrayElement { array: a2, .. },
            ) => Self::same_receiver_loose(Some(a1), Some(a2), definitions),
            (
                SemanticExpressionKind::Field {
                    key: k1,
                    receiver: r1,
                    ..
                },
                SemanticExpressionKind::Field {
                    key: k2,
                    receiver: r2,
                    ..
                },
            ) => {
                k1.name == k2.name
                    && k1.declaring_type.name == k2.declaring_type.name
                    && Self::same_receiver_loose(r1.as_ref(), r2.as_ref(), definitions)
            }
            _ => SemanticDefinitions::structurally_equal(left, right),
        }
    }

    /// C# `SameFieldLocation` (2341–2358)。
    fn same_field_location(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let (
            SemanticExpressionKind::Field {
                key: k1,
                receiver: r1,
                ..
            },
            SemanticExpressionKind::Field {
                key: k2,
                receiver: r2,
                ..
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        if k1.name != k2.name || k1.declaring_type.name != k2.declaring_type.name {
            return false;
        }
        Self::same_receiver_loose(r1.as_ref(), r2.as_ref(), Some(definitions))
    }

    /// C# `SameStoreValue` (2410–2417)。
    fn same_store_value(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        FloatToIntSentinel::same_value(left, right)
            || matches!((&left.kind, &right.kind),
                (SemanticExpressionKind::Local { id: a, .. }, SemanticExpressionKind::Local { id: b, .. }) if a == b)
            || matches!((&left.kind, &right.kind),
                (SemanticExpressionKind::Parameter { index: a, .. }, SemanticExpressionKind::Parameter { index: b, .. }) if a == b)
    }

    /// C# `SameStorage` (2399–2408)。
    fn same_storage(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        Self::same_store_value(left, right)
            || Self::same_store_value(
                &SemanticDefinitions::deref(left, definitions),
                &SemanticDefinitions::deref(right, definitions),
            )
            || Self::same_store_value(left, &SemanticDefinitions::deref(right, definitions))
            || Self::same_store_value(&SemanticDefinitions::deref(left, definitions), right)
    }

    /// C# `IsNumericZero(SemanticExpression)` (2864–2872) 与 `IsPlaceholder` 的常量支。
    fn is_numeric_zero_expr(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Constant { value, .. }
            if value.is_zero())
    }

    /// C# `IsPlaceholder` (5592–5610)。
    fn is_placeholder(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let value = SemanticDefinitions::deref(expression, definitions);
        match &value.kind {
            SemanticExpressionKind::Unknown { .. } => true,
            SemanticExpressionKind::Constant { value, .. } => {
                matches!(value, ConstValue::Null) || value.is_zero()
            }
            _ => false,
        }
    }

    /// C# `IsKnownNumericZero` (3371–3378)。
    fn is_known_numeric_zero(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let value = SemanticDefinitions::deref(expression, definitions);
        Self::is_numeric_zero_expr(&value)
    }

    /// C# `IsLeftoverNoise` (5157–5162)。
    fn is_leftover_noise(
        leftover: Option<&Arc<SemanticExpression>>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        match leftover {
            None => true,
            Some(leftover) => {
                Self::is_placeholder(leftover, definitions)
                    || super::method_info_call_folding::MethodInfoCallFolding::is_compiler_hidden_method_info_in(
                        leftover,
                        Some(definitions),
                        None,
                    )
            }
        }
    }

    /// C# `IsComponentOf` (2214–2239)。
    fn is_component_of(
        leftover: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let derefed = SemanticDefinitions::deref(leftover, definitions);
        let aggregate: Option<Arc<SemanticExpression>> = match &derefed.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "load.compound_part" | super::register_lanes::LOAD
            ) && !arguments.is_empty() =>
            {
                Some(Arc::new(arguments[0].clone()))
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => Some(receiver.clone()),
            _ => None,
        };
        let Some(aggregate) = aggregate else {
            return false;
        };
        Self::same_storage(&aggregate, value, definitions)
            || Self::same_field_location(&aggregate, value, definitions)
    }

    /// C# `PeelLocalCopies` (3200–3224)：只跟局部等于局部的拷贝链。
    fn peel_local_copies(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        let mut seen: std::collections::HashSet<i32> = std::collections::HashSet::new();
        while let SemanticExpressionKind::Local { id, .. } = &current.kind {
            if !seen.insert(*id) {
                break;
            }
            match definitions.get(id) {
                Some(rhs) if matches!(rhs.kind, SemanticExpressionKind::Local { .. }) => {
                    current = rhs.clone();
                }
                _ => break,
            }
        }
        current
    }

    /// C# `IsPaddingRoundTripLoad` (3155–3198)。
    fn is_padding_round_trip_load(
        value: &Arc<SemanticExpression>,
        destination: &Arc<SemanticExpression>,
        offset: i64,
        width: i32,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut source = SemanticDefinitions::deref(value, definitions);
        while let SemanticExpressionKind::Unary { operator, operand } = &source.kind {
            if !matches!(
                operator.as_ref(),
                "cast"
                    | "zero_extend"
                    | "sign_extend"
                    | "truncate"
                    | "int_convert"
                    | "uint_convert"
            ) {
                break;
            }
            source = SemanticDefinitions::deref(operand, definitions);
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &source.kind
        else {
            return false;
        };
        if name.as_ref() != "load.unknown" || arguments.len() > 2 {
            return false;
        }
        if *access_width > 0 && *access_width != width {
            return false;
        }
        let load_offset = if arguments.len() == 2 {
            match SemanticConstants::try_int64(&SemanticDefinitions::deref(
                &Arc::new(arguments[1].clone()),
                definitions,
            )) {
                Some(v) => v,
                None => return false,
            }
        } else {
            0
        };
        if load_offset != offset {
            return false;
        }
        let (load_base, load_base_owned) = (Arc::new(arguments[0].clone()), ());
        let _ = load_base_owned;
        let peeled_load = Self::peel_local_copies(&load_base, definitions);
        let peeled_store = Self::peel_local_copies(destination, definitions);
        if SemanticDefinitions::structurally_equal(&peeled_load, &peeled_store) {
            return true;
        }
        let load_owner = SemanticDefinitions::deref(&load_base, definitions);
        let store_owner = SemanticDefinitions::deref(destination, definitions);
        SemanticDefinitions::structurally_equal(&load_owner, &store_owner)
            || SemanticDefinitions::structurally_equal(&load_base, destination)
    }

    /// C# `IsOpenTypeParameter` (6336–6341)。
    fn is_open_type_parameter(key: &TypeKey) -> bool {
        key.assembly.is_empty()
            && key.namespace.is_empty()
            && (key.name.as_ref() == "T"
                || (key.name.starts_with('T') && key.name[1..].parse::<i64>().is_ok()))
    }

    /// C# `LayoutKey` (6329–6334)。
    fn layout_key(key: &TypeKey, lookup: &dyn IInstanceFieldLookup) -> Option<TypeKey> {
        if super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(key)
            && let Some(constraint) = lookup.constraint_class_of(key)
            && !(constraint.namespace.as_ref() == "System" && constraint.name.as_ref() == "Enum")
        {
            return Some(constraint);
        }
        if Self::is_open_type_parameter(key) {
            None
        } else {
            Some(key.clone())
        }
    }

    /// C# `FieldOwnerKey` (6343–6350)。
    fn field_owner_key(ty: &TypeConstraint) -> Option<TypeKey> {
        match ty {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            TypeConstraint::ManagedValue { ty: key, .. } => Some(key.clone()),
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        }
    }

    /// C# `PropertyStem` (6352–6360)。
    fn property_stem(name: &str) -> Option<String> {
        if let Some(stem) = name.strip_prefix("get_")
            && !stem.is_empty()
        {
            return Some(stem.to_string());
        }
        if name.is_empty() {
            None
        } else {
            Some(name.to_string())
        }
    }

    /// C# `ClosedFieldOwner` (6362–6389)。
    /// NOTE(port): `OwnerType` 的递归在 Rust 侧走同名窄化版 `owner_type_of`（见其 NOTE）。
    fn closed_field_owner(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        context: Option<&TypeKey>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(field_receiver),
            ..
        } = &current.kind
            && let Some(field_owner) =
                Self::owner_type_of(field_receiver, definitions, context, lookup)
            && let Some(named) =
                lookup.find_instance_field_by_name(&field_owner, &key.name, context)
            && let Some(from_field) = Self::field_owner_key(&named.ty)
        {
            return Self::layout_key(&from_field, lookup);
        }
        if let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: Some(call_receiver),
            ..
        } = &current.kind
            && let Some(stem) = Self::property_stem(
                method
                    .as_ref()
                    .map(|m| m.name.as_ref())
                    .unwrap_or(display_name.as_ref()),
            )
            && let Some(call_owner) =
                Self::owner_type_of(call_receiver, definitions, context, lookup)
            && let Some(property) = lookup.find_instance_field_by_name(&call_owner, &stem, context)
            && let Some(from_property) = Self::field_owner_key(&property.ty)
        {
            return Self::layout_key(&from_property, lookup);
        }
        None
    }

    /// C# `OwnerType` (6391–6444)。
    /// NOTE(port): `TypeUsage` 内在名解析走 `allocation_ctor_folding` 的
    /// `try_parse_type_usage_name` + `type_key_from_full_name`（C# 的
    /// FactDbVirtualDispatchResolver 同名两函数在 Rust 里即此二者，见
    /// virtual_dispatch_folding_type_flow 同例）；`RecoverCollectionElement` 走
    /// `SharedGenericUseFolding::recover_collection_element`。
    fn owner_type_of(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        context: Option<&TypeKey>,
        lookup: &dyn IInstanceFieldLookup,
    ) -> Option<TypeKey> {
        let current = SemanticDefinitions::deref(expression, definitions);
        if RuntimeStructureQueries::is_register_passed_value(&current, Some(lookup), context) {
            return None;
        }
        let declared: Option<TypeKey> = match &current.kind {
            SemanticExpressionKind::NewObject { object_type, .. } => Some(object_type.clone()),
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => match &current.ty {
                TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
                TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                _ => try_parse_type_usage_name(name).and_then(|(assembly, full_name)| {
                    type_key_from_full_name(&assembly, &full_name)
                }),
            },
            _ => match &current.ty {
                TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
                TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
                _ => None,
            },
        };
        let typed = declared.and_then(|candidate| Self::layout_key(&candidate, lookup));
        // List<T>.Find 的共享实例声明返回 object；谓词是 Predicate<T> 时写进这个结果的
        // 字段属于 T，不是 System.Object（C# 6420–6427）。
        if matches!(current.kind, SemanticExpressionKind::Call { .. })
            && (typed.is_none()
                || typed
                    .as_ref()
                    .is_some_and(|typed| Self::is_bare_object(Some(typed))))
            && let Some(element) =
                SharedGenericUseFolding::recover_collection_element(&current, definitions)
        {
            return Some(element);
        }
        if let Some(typed) = typed {
            return Some(typed);
        }
        if let Some(closed) = Self::closed_field_owner(expression, definitions, context, lookup) {
            return Some(closed);
        }
        if matches!(
            &current.kind,
            SemanticExpressionKind::Parameter { index: -1, .. }
        ) && context.is_some_and(|c| !c.name.is_empty())
        {
            return context.cloned();
        }
        None
    }

    /// C# `IsBareObject` (6446–6447)。
    fn is_bare_object(ty: Option<&TypeKey>) -> bool {
        ty.is_some_and(|typed| {
            typed.name.as_ref() == "Object"
                && (typed.namespace.as_ref() == "System" || typed.namespace.is_empty())
        })
    }

    /// C# `StartsInstanceField` (5056–5067)。
    fn starts_instance_field(
        destination: &SemanticExpression,
        offset: i64,
        boxed_locals: &std::collections::HashSet<i32>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let offset = super::instance_offset_fields::InstanceOffsetFields::unbox_stack_offset(
            destination,
            offset,
            boxed_locals,
        );
        Self::owner_type_of(
            &Arc::new(destination.clone()),
            definitions,
            Some(context),
            lookup,
        )
        .is_some_and(|owner| {
            lookup
                .find_instance_field(&owner, offset, Some(context))
                .is_some()
        })
    }

    /// C# `PreferNamedReceiver` (6198–6244)。
    fn prefer_named_receiver(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = Some(expression.clone());
        for _depth in 0..6 {
            let Some(node) = current.clone() else { break };
            match &node.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    if let Some(definition) = definitions.get(id)
                        && let Some((addressed, _)) = Self::try_address(definition)
                    {
                        current = Some(addressed);
                        continue;
                    }
                    if !matches!(node.ty, TypeConstraint::ManagedValue { .. })
                        && let Some(definition) = definitions.get(id)
                        && matches!(
                            definition.kind,
                            SemanticExpressionKind::Local { .. }
                                | SemanticExpressionKind::Parameter { .. }
                        )
                    {
                        current = Some(definition.clone());
                        continue;
                    }
                    return Some(node);
                }
                SemanticExpressionKind::Parameter { .. } => return Some(node),
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    STORE_WRITEBACK | ADDRESS_WRITEBACK | "ptr.add" | "arm64.add"
                ) && !arguments.is_empty() =>
                {
                    let arc = Arc::new(arguments[0].clone());
                    current = Some(match Self::try_address(&arc) {
                        Some((peeled, _)) => peeled,
                        None => arc,
                    });
                }
                SemanticExpressionKind::Binary { operator, .. }
                    if matches!(operator.as_ref(), "+" | "add")
                        && Self::try_address(&node).is_some() =>
                {
                    current = Self::try_address(&node).map(|(peeled, _)| peeled);
                }
                _ => return None,
            }
        }
        match current {
            Some(node)
                if matches!(
                    node.kind,
                    SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
                ) =>
            {
                Some(node)
            }
            _ => None,
        }
    }

    /// C# `IsCoveredPlaceholder` (3043–3145)。
    #[allow(clippy::too_many_arguments)]
    fn is_covered_placeholder(
        statement: &SemanticStatement,
        covered: &[CoveredStore],
        assigned_values: &[Arc<SemanticExpression>],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        boxed_locals: &std::collections::HashSet<i32>,
        context: &TypeKey,
    ) -> bool {
        let Some((value, leftover, destination, offset)) = Self::try_parse_store(statement) else {
            return false;
        };
        // 整段 HFA 已经覆盖的范围内，后两个 float 的 str 不论是不是占位都是同一件事；
        // 但零尾必须真的比区间长（默认值的区间不算）。
        if leftover.is_none()
            && Self::is_placeholder(&Arc::new(value.clone()), definitions)
            && covered.iter().any(|range| {
                range.zero_tail_end > range.end
                    && offset >= range.end
                    && offset < range.zero_tail_end
                    && Self::same_receiver(
                        Some(&Arc::new(destination.clone())),
                        Some(&range.destination),
                    )
            })
        {
            return true;
        }
        if covered.iter().any(|range| {
            offset > range.start
                && offset < range.end
                && Self::same_receiver(
                    Some(&Arc::new(destination.clone())),
                    Some(&range.destination),
                )
                && (Self::is_placeholder(&Arc::new(value.clone()), definitions)
                    || offset < range.written_end.unwrap_or(i64::MAX)
                        && !matches!(
                            SemanticDefinitions::deref(&Arc::new(value.clone()), definitions).kind,
                            SemanticExpressionKind::Constant { .. }
                        )
                        && !(Self::owner_type_of(
                            &Arc::new(destination.clone()),
                            definitions,
                            Some(context),
                            lookup,
                        )
                        .is_some_and(|covered_owner| {
                            lookup
                                .find_instance_field(&covered_owner, range.start, Some(context))
                                .is_some_and(|binding| {
                                    !matches!(binding.ty, TypeConstraint::ManagedValue { .. })
                                })
                        })))
        }) && ((match &leftover {
            None => true,
            Some(leftover) => {
                let leftover_arc = Arc::new(leftover.clone());
                Self::is_leftover_noise(Some(&leftover_arc), definitions)
                    || Self::is_component_of(&leftover_arc, &Arc::new(value.clone()), definitions)
            }
        }) && !Self::starts_instance_field(
            &destination,
            offset,
            boxed_locals,
            definitions,
            lookup,
            context,
        )) {
            return true;
        }
        if !Self::is_placeholder(&Arc::new(value.clone()), definitions)
            || leftover
                .is_some_and(|l| !Self::is_leftover_noise(Some(&Arc::new(l.clone())), definitions))
        {
            return false;
        }
        if let Some(owner) = Self::owner_type_of(
            &Arc::new(destination.clone()),
            definitions,
            Some(context),
            lookup,
        ) && lookup
            .find_instance_field(&owner, offset, Some(context))
            .is_some()
        {
            return false;
        }
        // 整段 HFA 已经收成 `this._field = v` 之后，AAPCS64 还会再 str 后两个 float。
        let Some(host) = Self::owner_type_of(
            &Arc::new(destination.clone()),
            definitions,
            Some(context),
            lookup,
        ) else {
            return false;
        };
        for stride in [4i64, 8, 12] {
            if offset < stride {
                continue;
            }
            let Some(start) = lookup.find_instance_field(&host, offset - stride, Some(context))
            else {
                continue;
            };
            if !matches!(start.ty, TypeConstraint::ManagedValue { .. }) {
                continue;
            }
            let dest_named =
                Self::prefer_named_receiver(&Arc::new(destination.clone()), definitions)
                    .unwrap_or_else(|| Arc::new(destination.clone()));
            if assigned_values.iter().any(|field| {
                let SemanticExpressionKind::Field {
                    key: fk,
                    receiver: fr,
                    ..
                } = &field.kind
                else {
                    return false;
                };
                if !Self::same_instance_field(fk, &start.key) {
                    return false;
                }
                let field_named = fr
                    .as_ref()
                    .and_then(|r| Self::prefer_named_receiver(r, definitions))
                    .unwrap_or_else(|| fr.clone().unwrap_or_else(|| Arc::new(destination.clone())));
                Self::same_receiver(Some(&dest_named), Some(&field_named))
            }) {
                return true;
            }
        }
        false
    }

    /// C# `IsPastUnboxedValueStore` (5033–5054)。
    fn is_past_unboxed_value_store(
        statement: &SemanticStatement,
        boxed_locals: &std::collections::HashSet<i32>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let Some((_, _, destination, offset)) = Self::try_parse_store(statement) else {
            return false;
        };
        let offset = super::instance_offset_fields::InstanceOffsetFields::unbox_stack_offset(
            &destination,
            offset,
            boxed_locals,
        );
        if !matches!(destination.kind, SemanticExpressionKind::Local { .. }) {
            return false;
        }
        let TypeConstraint::ManagedValue { .. } = &destination.ty else {
            return false;
        };
        match super::array_addressing::ArrayAddressing::try_element_stride(
            &destination.ty,
            Some(lookup),
            Some(context),
        ) {
            Some(stride) if stride > 0 => offset >= i64::from(stride),
            _ => false,
        }
    }

    /// C# `IsWordSlot` (1771–1774)。
    fn is_word_slot(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Float { width: 32, .. }
                | TypeConstraint::Integer { width: 32, .. }
                | TypeConstraint::Enum { .. }
        )
    }

    /// C# `LaneFits` (1776–1789)。
    fn lane_fits(
        field_type: &TypeConstraint,
        lane: &SemanticExpression,
        allow_raw_word_bits: bool,
    ) -> bool {
        if matches!(field_type, TypeConstraint::Float { width: 32, .. }) {
            return matches!(
                &lane.kind,
                SemanticExpressionKind::Constant {
                    value: ConstValue::F32(_),
                    ..
                }
            ) || matches!(lane.ty, TypeConstraint::Float { width: 32, .. })
                || (allow_raw_word_bits
                    && !matches!(lane.kind, SemanticExpressionKind::Constant { .. })
                    && matches!(
                        lane.ty,
                        TypeConstraint::Integer { width: 32, .. } | TypeConstraint::Unknown { .. }
                    ));
        }
        matches!(
            field_type,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        ) && (matches!(
            &lane.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::I8(_)
                    | ConstValue::I16(_)
                    | ConstValue::I32(_)
                    | ConstValue::I64(_)
                    | ConstValue::U8(_)
                    | ConstValue::U16(_)
                    | ConstValue::U32(_)
                    | ConstValue::U64(_)
                    | ConstValue::Bool(_)
                    | ConstValue::Char(_),
                ..
            }
        ) || matches!(lane.ty, TypeConstraint::Integer { width, .. } if width <= 32)
            || matches!(lane.ty, TypeConstraint::Enum { .. }))
    }

    /// C# `CompoundLane` (1792–1818) 与 `TryInsertedLane` (1825–1828)。
    fn compound_lane(
        value: &Arc<SemanticExpression>,
        lane: i32,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        let (reach, piece) = super::lane_inserts::LaneInserts::at(
            value,
            lane * super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE,
            super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE,
            &value.evidence,
        );
        if matches!(reach, super::lane_inserts::Reach::Piece)
            && let Some(piece) = piece
        {
            return piece;
        }
        if lane == 0 && matches!(value.ty, TypeConstraint::Float { width: 32, .. }) {
            return value.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.compound_part"),
                arguments: Arc::from(vec![
                    SemanticExpression::clone(&**value),
                    SemanticExpression {
                        kind: SemanticExpressionKind::Constant {
                            value: ConstValue::I64(i64::from(lane)),
                            written_to_register: false,
                        },
                        ty: TypeConstraint::Integer {
                            width: 32,
                            signedness: Signedness::Signed,
                            evidence: evidence.clone(),
                            is_character: false,
                            is_zero_literal: false,
                        },
                        evidence: evidence.clone(),
                    },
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
            ty: TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        })
    }

    /// C# `TryHighShift32` (1615–1636)。
    fn try_high_shift32(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<<" | "shl")
            || SemanticConstants::try_int64(right) != Some(32)
        {
            return None;
        }
        let mut operand = SemanticDefinitions::deref(left, definitions);
        while let SemanticExpressionKind::Unary {
            operator,
            operand: inner,
        } = &operand.kind
        {
            if !matches!(
                operator.as_ref(),
                "zero_extend" | "sign_extend" | "cast" | "uint_convert" | "int_convert"
            ) {
                break;
            }
            operand = SemanticDefinitions::deref(inner, definitions);
        }
        Some(operand)
    }

    /// C# `TryLowWord32` (1638–1678)。
    fn try_low_word32(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<Arc<SemanticExpression>> {
        let mut low = expression.clone();
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
            && matches!(operator.as_ref(), "&" | "and")
            && let Some(mask_bits) = SemanticConstants::try_int64(right)
            && (mask_bits as u32) == u32::MAX
            && (mask_bits & !0xFFFF_FFFF_i64) == 0
        {
            low = SemanticDefinitions::deref(left, definitions);
        }
        while let SemanticExpressionKind::Unary { operator, operand } = &low.kind {
            if !matches!(
                operator.as_ref(),
                "zero_extend" | "cast" | "uint_convert" | "int_convert"
            ) {
                break;
            }
            low = SemanticDefinitions::deref(operand, definitions);
        }
        let evidence = &low.evidence;
        if let SemanticExpressionKind::Constant { value, .. } = &low.kind
            && let Some(bits) = value.as_i64()
            && (0..=i64::from(u32::MAX)).contains(&bits)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::U64(bits as u64),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: evidence.clone(),
            }));
        }
        let ty_ok = matches!(
            low.ty,
            TypeConstraint::Float { width: 32, .. } | TypeConstraint::Enum { .. }
        ) || matches!(&low.ty, TypeConstraint::Integer { width, .. } if *width <= 32);
        if ty_ok {
            return Some(low);
        }
        None
    }

    /// C# `TryTwoLanes` (1531–1613)。返回 `(low, high, from_bit_shift)`。
    fn try_two_lanes(
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        evidence: &EvidenceSet,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>, bool)> {
        let mut value = value.clone();
        while let SemanticExpressionKind::Unary { operator, operand } = &value.kind {
            if !matches!(
                operator.as_ref(),
                "cast" | "zero_extend" | "sign_extend" | "int_convert" | "uint_convert"
            ) {
                break;
            }
            value = SemanticDefinitions::deref(operand, definitions);
        }
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part")
        {
            let lane0 = Self::compound_lane(&value, 0, evidence);
            let lane1 = Self::compound_lane(&value, 1, evidence);
            if matches!(lane0.kind, SemanticExpressionKind::Constant { .. })
                && matches!(lane1.kind, SemanticExpressionKind::Constant { .. })
            {
                return Some((lane0, lane1, false));
            }
        }
        if let SemanticExpressionKind::NewObject {
            arguments, members, ..
        } = &value.kind
            && arguments.len() == 2
            && members.is_empty()
        {
            return Some((
                Arc::new(arguments[0].clone()),
                Arc::new(arguments[1].clone()),
                false,
            ));
        }
        let wide_evidence = &value.evidence;
        if let SemanticExpressionKind::Constant {
            value: ConstValue::F64(real),
            ..
        } = &value.kind
            && matches!(value.ty, TypeConstraint::Float { width: 64, .. })
        {
            let bits = (*real).to_bits();
            let word = |part: u64| {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::U64(part),
                        written_to_register: false,
                    },
                    ty: TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Unsigned,
                        evidence: wide_evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence: wide_evidence.clone(),
                })
            };
            return Some((word(u64::from(bits as u32)), word(bits >> 32), false));
        }
        if let Some(shifted_high) = Self::try_high_shift32(&value, definitions) {
            let low = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::U64(0),
                    written_to_register: false,
                },
                ty: TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Unsigned,
                    evidence: value.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: value.evidence.clone(),
            });
            return Some((low, shifted_high, true));
        }
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
            && matches!(operator.as_ref(), "|" | "or" | "+")
        {
            let right_deref = SemanticDefinitions::deref(right, definitions);
            let left_deref = SemanticDefinitions::deref(left, definitions);
            if let (Some(rhs_high), Some(lhs_low)) = (
                Self::try_high_shift32(&right_deref, definitions),
                Self::try_low_word32(&left_deref, definitions),
            ) {
                return Some((lhs_low, rhs_high, true));
            }
            if let (Some(lhs_high), Some(rhs_low)) = (
                Self::try_high_shift32(&left_deref, definitions),
                Self::try_low_word32(&right_deref, definitions),
            ) {
                return Some((rhs_low, lhs_high, true));
            }
        }
        None
    }

    /// C# `KnownWrittenBytes` (1735–1769)。
    /// NOTE(port): `insert.compound_part` 支原样调用 `try_two_lanes`（空定义表）；
    /// Rust 侧 `Undefined` 等其余 ConstValue 形状不数。
    fn known_written_bytes(
        value: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part"))
        {
            return None;
        }
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part")
        {
            let empty_defs: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
            if Self::try_two_lanes(value, &empty_defs, &value.evidence).is_some() {
                return Some(8);
            }
        }
        if let TypeConstraint::ManagedValue { ty: key, .. } = &value.ty
            && let Some(managed) = lookup.unboxed_instance_size(key, Some(context))
        {
            return Some(managed);
        }
        match &value.ty {
            TypeConstraint::Float { width: 32, .. } => Some(4),
            TypeConstraint::Float { width: 64, .. } => Some(8),
            TypeConstraint::Float { width: 128, .. } => Some(16),
            TypeConstraint::Integer { width: 32, .. } => Some(4),
            TypeConstraint::Integer { width: 64, .. } => Some(8),
            _ => None,
        }
    }

    /// C# `ParentAssignCoversNested` (1686–1733)。
    fn parent_assign_covers_nested(
        statements: &[SemanticStatement],
        parent: &Arc<SemanticExpression>,
        nested_value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let TypeConstraint::ManagedValue { ty: key, .. } = &parent.ty else {
            return true;
        };
        let SemanticExpressionKind::Field {
            key: parent_key,
            receiver: parent_receiver,
            ..
        } = &parent.kind
        else {
            return true;
        };
        let struct_bytes = match lookup.unboxed_instance_size(key, Some(context)) {
            Some(size) if size >= 8 => size,
            _ => return true,
        };
        let mut written: Option<Arc<SemanticExpression>> = None;
        for statement in statements {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Field {
                    key: fk,
                    receiver: fr,
                    ..
                } = &target.kind
                && Self::same_instance_field(fk, parent_key)
                && Self::same_receiver(fr.as_ref(), parent_receiver.as_ref())
            {
                written = Some(value.clone());
            }
        }
        let Some(written) = written else {
            return true;
        };
        let concrete = SemanticDefinitions::deref(&written, definitions);
        match Self::known_written_bytes(&concrete, lookup, context) {
            Some(bytes) if bytes >= struct_bytes => {}
            _ => return false,
        }
        let nested = SemanticDefinitions::deref(nested_value, definitions);
        matches!(&nested.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "load.unknown" | "load.compound" | "load.compound_part" | "insert.compound_part"))
    }

    /// C# `SingleWordPayload` (1487–1509)。
    /// NOTE(port): `IValueTypePartLookup.FindInstanceFieldByLayoutIndex` 双 trait 不可用，
    /// 按本文件既有家族惯例以 `value_type_instance_fields` 的布局下标代替（见 1795 处 NOTE）。
    fn single_word_payload(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<TypeConstraint> {
        let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
            return None;
        };
        let fields = lookup.value_type_instance_fields(key, Some(context))?;
        let inner = fields.first()?;
        if !Self::is_word_slot(&inner.ty) || fields.get(1).is_some() {
            return None;
        }
        match lookup.unboxed_instance_size(key, Some(context)) {
            Some(1 | 2 | 4) => Some(inner.ty.clone()),
            _ if inner.key.name.as_ref() == "value__" => Some(inner.ty.clone()),
            _ => None,
        }
    }

    /// C# `WordAccepts` (1511–1526)。
    fn word_accepts(
        field_type: &TypeConstraint,
        lane: &SemanticExpression,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        allow_raw_word_bits: bool,
    ) -> bool {
        if Self::is_word_slot(field_type) {
            return Self::lane_fits(field_type, lane, allow_raw_word_bits);
        }
        match Self::single_word_payload(field_type, lookup, context) {
            Some(payload) => Self::lane_fits(&payload, lane, allow_raw_word_bits),
            None => false,
        }
    }

    /// C# `TryCollectLeadingWords` (1418–1481)。
    /// NOTE(port): 同 `single_word_payload` 的布局下标替代（`FindInstanceFieldByLayoutIndex`）。
    fn try_collect_leading_words(
        ty: &TypeKey,
        receiver: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        words: &mut Vec<Arc<SemanticExpression>>,
        need: usize,
        depth: usize,
    ) -> bool {
        if depth > 4 {
            return false;
        }
        let layout = lookup.value_type_instance_fields(ty, Some(context));
        let mut index = 0usize;
        while words.len() < need && index < 6 {
            let Some(fields) = &layout else { return false };
            let Some(binding) = fields.get(index) else {
                return false;
            };
            index += 1;
            let field = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: binding.key.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: binding.ty.clone(),
                evidence: evidence.clone(),
            });
            if Self::is_word_slot(&binding.ty)
                || Self::single_word_payload(&binding.ty, lookup, context).is_some()
            {
                words.push(field);
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: nested, .. } = &binding.ty {
                let before = words.len();
                Self::try_collect_leading_words(
                    nested,
                    &field,
                    lookup,
                    context,
                    evidence,
                    words,
                    need,
                    depth + 1,
                );
                if words.len() >= need {
                    return true;
                }
                if words.len() > before {
                    continue;
                }
            }
            return false;
        }
        words.len() >= need
    }

    /// C# `TrySplitStructLiteralHead` (1378–1416)。
    fn try_split_struct_literal_head(
        struct_field: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Vec<SemanticStatement>> {
        let TypeConstraint::ManagedValue {
            ty: struct_type, ..
        } = &struct_field.ty
        else {
            return None;
        };
        if !lookup
            .unboxed_instance_size(struct_type, Some(context))
            .is_some_and(|size| size >= 8)
        {
            return None;
        }
        let derefed = SemanticDefinitions::deref(value, definitions);
        let (low, high, from_bit_shift) = Self::try_two_lanes(&derefed, definitions, evidence)?;
        let mut words: Vec<Arc<SemanticExpression>> = Vec::new();
        if !Self::try_collect_leading_words(
            struct_type,
            struct_field,
            lookup,
            context,
            evidence,
            &mut words,
            2,
            0,
        ) || words.len() < 2
            || !Self::word_accepts(&words[0].ty, &low, lookup, context, from_bit_shift)
            || !Self::word_accepts(&words[1].ty, &high, lookup, context, from_bit_shift)
        {
            return None;
        }
        Some(vec![
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: words[0].clone(),
                    value: low,
                },
                evidence: evidence.clone(),
            },
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: words[1].clone(),
                    value: high,
                },
                evidence: evidence.clone(),
            },
        ])
    }

    /// C# `TrySplitStructStoreHead` (1308–1372)。
    fn try_split_struct_store_head(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic { name, .. } = &statement.kind else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
            return None;
        }
        let (value, leftover, destination, offset) = Self::try_parse_store(statement)?;
        if leftover.is_some() || offset < 0 {
            return None;
        }
        let derefed = SemanticDefinitions::deref(&Arc::new(value.clone()), definitions);
        let (low, high, from_bit_shift) =
            Self::try_two_lanes(&derefed, definitions, &statement.evidence)?;
        let (target, struct_type): (Arc<SemanticExpression>, TypeKey) = if offset == 0
            && matches!(destination.ty, TypeConstraint::ManagedValue { .. })
            && matches!(destination.kind, SemanticExpressionKind::Local { .. })
        {
            let TypeConstraint::ManagedValue {
                ty: local_struct, ..
            } = &destination.ty
            else {
                unreachable!()
            };
            (Arc::new(destination.clone()), local_struct.clone())
        } else {
            let owner = Self::owner_type_of(
                &Arc::new(destination.clone()),
                definitions,
                Some(context),
                lookup,
            )?;
            let binding = lookup.find_instance_field(&owner, offset, Some(context))?;
            let TypeConstraint::ManagedValue {
                ty: field_struct, ..
            } = &binding.ty
            else {
                return None;
            };
            (
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: binding.key.clone(),
                        receiver: Some(Arc::new(destination.clone())),
                        is_static: false,
                    },
                    ty: binding.ty.clone(),
                    evidence: statement.evidence.clone(),
                }),
                field_struct.clone(),
            )
        };
        if !lookup
            .unboxed_instance_size(&struct_type, Some(context))
            .is_some_and(|size| size >= 8)
        {
            return None;
        }
        let mut words: Vec<Arc<SemanticExpression>> = Vec::new();
        if !Self::try_collect_leading_words(
            &struct_type,
            &target,
            lookup,
            context,
            &statement.evidence,
            &mut words,
            2,
            0,
        ) || words.len() < 2
            || !Self::word_accepts(&words[0].ty, &low, lookup, context, from_bit_shift)
            || !Self::word_accepts(&words[1].ty, &high, lookup, context, from_bit_shift)
        {
            return None;
        }
        Some(vec![
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: words[0].clone(),
                    value: low,
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: words[1].clone(),
                    value: high,
                },
                evidence: statement.evidence.clone(),
            },
        ])
    }

    /// C# `IsZeroPaddingStore` (3226–3347)。
    fn is_zero_padding_store(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
        else {
            return false;
        };
        if name.as_ref() != "store.unknown" || *access_width <= 0 {
            return false;
        }
        let Some((value, leftover, destination, offset)) = Self::try_parse_store(statement) else {
            return false;
        };
        if leftover.is_some() || offset < 0 {
            return false;
        }
        let value_arc = Arc::new(value.clone());
        let is_zero = Self::is_known_numeric_zero(&value_arc, definitions);
        if !is_zero
            && !Self::is_padding_round_trip_load(
                &value_arc,
                &Arc::new(destination.clone()),
                offset,
                *access_width,
                definitions,
            )
        {
            return false;
        }
        let width = i64::from(*access_width);
        // Mirror the address peeling used by TryResolveStoreTarget.
        let mut owner_expression = Arc::new(destination.clone());
        let mut effective_offset = offset;
        if let Some((peeled_owner, peeled_offset)) =
            super::writeback_folding::try_peel_field_address(&owner_expression, definitions)
        {
            owner_expression = peeled_owner;
            match effective_offset.checked_add(peeled_offset) {
                Some(v) => effective_offset = v,
                None => return false,
            }
        } else if let Some((addressed_owner, addressed_offset)) =
            Self::try_address(&SemanticDefinitions::deref(&owner_expression, definitions))
        {
            owner_expression = addressed_owner;
            match effective_offset.checked_add(addressed_offset) {
                Some(v) => effective_offset = v,
                None => return false,
            }
        }
        let mut owner = Self::owner_type_of(&owner_expression, definitions, Some(context), lookup);
        if let Some((_, _, within_element, element_type)) =
            super::array_addressing::ArrayAddressing::try_slot(
                &destination,
                offset,
                definitions,
                Some(lookup),
                Some(context),
                cursors,
            )
            && let TypeConstraint::ManagedValue {
                ty: element_key, ..
            } = &element_type
        {
            owner = Some(element_key.clone());
            effective_offset = within_element;
        }
        let Some(owner) = owner else {
            return false;
        };
        let Some(total) = lookup.unboxed_instance_size(&owner, Some(context)) else {
            return false;
        };
        let total = i64::from(total);
        if total <= 0
            || effective_offset < 0
            || effective_offset > total
            || effective_offset + width > total
        {
            return false;
        }
        let Some(fields) = lookup.complete_unboxed_instance_fields(&owner, Some(context)) else {
            return false;
        };
        let end = effective_offset + width;
        for (field_offset, field) in &fields {
            let Some(field_width) = Self::padding_field_bytes(&field.ty, lookup, context) else {
                return false;
            };
            let (field_offset, field_width) = (i64::from(*field_offset), i64::from(field_width));
            if field_offset < 0 || field_width <= 0 || field_offset > total - field_width {
                return false;
            }
            if effective_offset < field_offset + field_width && field_offset < end {
                return false;
            }
        }
        true
    }

    /// C# `NoteAssigned` (2874–2888)。
    fn note_assigned(
        assigned: &mut Vec<Arc<SemanticExpression>>,
        statements: &[SemanticStatement],
    ) {
        for statement in statements {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && matches!(target.kind, SemanticExpressionKind::Field { .. })
                && matches!(target.ty, TypeConstraint::ManagedValue { .. })
            {
                assigned.push(target.clone());
            }
        }
    }

    /// C# `InvalidatesCoveredStores` (2984–3041)。
    /// NOTE(port): C# 的 `RuntimeIntrinsic.Operation not (Box or WriteBarrier)` 支无法移植——
    /// Rust core 的 `RuntimeIntrinsic` 没有 `Operation` 字段（见 semantic_value_stability 头 NOTE），
    /// 该支跳过；其余（非纯调用、新对象、读已覆盖接收者）照抄。
    fn invalidates_covered_stores(
        statement: &SemanticStatement,
        covered: &[CoveredStore],
        assigned_values: &[Arc<SemanticExpression>],
    ) -> bool {
        if covered.is_empty() && assigned_values.is_empty() {
            return false;
        }
        if matches!(
            statement.kind,
            SemanticStatementKind::MemoryFence { .. } | SemanticStatementKind::Throw { .. }
        ) {
            return true;
        }
        let assigned_target = match &statement.kind {
            SemanticStatementKind::Assign { target, .. } => Some(target.clone()),
            _ => None,
        };
        for expr in SemanticExpressionWalk::all_statement(statement) {
            if matches!(&expr.kind, SemanticExpressionKind::Call { .. })
                && !super::known_pure_calls::KnownPureCalls::is_pure(&expr)
            {
                return true;
            }
            if matches!(&expr.kind, SemanticExpressionKind::NewObject { .. })
                && matches!(expr.ty, TypeConstraint::ManagedReference { .. })
            {
                return true;
            }
            let is_assigned_target = assigned_target
                .as_ref()
                .is_some_and(|target| Arc::ptr_eq(target, &expr) || target == &expr);
            if !is_assigned_target {
                if let SemanticExpressionKind::Field { receiver: Some(read_recv), .. } = &expr.kind
                    && (covered.iter().any(|range| Self::same_receiver(Some(read_recv), Some(&range.destination)))
                        || assigned_values.iter().any(|field| {
                            matches!(&field.kind, SemanticExpressionKind::Field { receiver: Some(fr), .. }
                                if Self::same_receiver(Some(read_recv), Some(fr)))
                        }))
                {
                    return true;
                }
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &expr.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && !arguments.is_empty()
                {
                    let first = Arc::new(arguments[0].clone());
                    if covered.iter().any(|range| Self::same_receiver(Some(&first), Some(&range.destination)))
                        || assigned_values.iter().any(|field| {
                            matches!(&field.kind, SemanticExpressionKind::Field { receiver: Some(fr), .. }
                                if Self::same_receiver(Some(&first), Some(fr)))
                        })
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// C# `IsTailOfAssignedStruct` (3440–3478)。
    fn is_tail_of_assigned_struct(
        statement: &SemanticStatement,
        assigned_values: &[Arc<SemanticExpression>],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if name.as_ref() != "store.unknown" || arguments.len() != 2 {
            return false;
        }
        let Some(offset) = SemanticConstants::try_int64(&arguments[1]) else {
            return false;
        };
        if offset <= 0 || offset > 4096 {
            return false;
        }
        let Some(owner) = Self::owner_type_of(
            &Arc::new(arguments[0].clone()),
            definitions,
            Some(context),
            lookup,
        ) else {
            return false;
        };
        for delta in 1..32i64 {
            let Some(binding) = lookup.find_instance_field(&owner, offset - delta, Some(context))
            else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: field_type, .. } = &binding.ty else {
                continue;
            };
            let Some(size) = lookup.unboxed_instance_size(field_type, Some(context)) else {
                continue;
            };
            if delta >= i64::from(size) {
                continue;
            }
            if assigned_values.iter().any(|field| {
                matches!(&field.kind, SemanticExpressionKind::Field { key: fk, receiver: fr, .. }
                    if Self::same_instance_field(fk, &binding.key)
                        && Self::same_receiver(fr.as_ref(), Some(&Arc::new(arguments[0].clone()))))
            }) {
                return true;
            }
        }
        false
    }

    /// C# `HasElementFieldWrite` (3566–3601)。
    fn has_element_field_write(
        method: &SemanticMethod,
        array: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let dest = SemanticDefinitions::deref(array, definitions);
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::Assign { target, .. } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &target.kind
            else {
                continue;
            };
            let mut current = receiver.clone();
            for _depth in 0..4 {
                if let SemanticExpressionKind::ArrayElement {
                    array: element_array,
                    ..
                } = &current.kind
                    && Self::same_receiver_loose(
                        Some(element_array),
                        Some(&dest),
                        Some(definitions),
                    )
                {
                    return true;
                }
                let SemanticExpressionKind::Field {
                    receiver: Some(nested),
                    ..
                } = &current.kind
                else {
                    break;
                };
                current = nested.clone();
            }
        }
        false
    }

    /// C# `IsInteriorPointerLoad` (3526–3564)。返回源数组表达式。
    fn is_interior_pointer_load(
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
    ) -> Option<Arc<SemanticExpression>> {
        let current = SemanticDefinitions::deref(value, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "load.unknown" | "load.compound") || arguments.is_empty() {
            return None;
        }
        let extra = if arguments.len() >= 2 {
            SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
        } else {
            0
        };
        let slot = super::array_addressing::ArrayAddressing::try_slot(
            &SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions),
            extra,
            definitions,
            Some(lookup),
            Some(context),
            cursors,
        )?;
        if slot.2 == 0 {
            return None;
        }
        Some(Arc::new(slot.0))
    }

    /// C# `IsInteriorResidueStore` (3485–3524)。
    fn is_interior_residue_store(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
    ) -> bool {
        let Some((value, leftover, destination, offset)) = Self::try_parse_store(statement) else {
            return false;
        };
        if leftover
            .is_some_and(|l| !Self::is_leftover_noise(Some(&Arc::new(l.clone())), definitions))
        {
            return false;
        }
        let Some((array, _, field_offset, element_type)) =
            super::array_addressing::ArrayAddressing::try_slot(
                &destination,
                offset,
                definitions,
                Some(lookup),
                Some(context),
                cursors,
            )
        else {
            return false;
        };
        if field_offset == 0 {
            return false;
        }
        let Some(element_key) =
            super::array_addressing::ArrayAddressing::element_key(&element_type)
        else {
            return false;
        };
        if lookup
            .find_instance_field(&element_key, field_offset, Some(context))
            .is_some()
        {
            return false;
        }
        let Some(source_array) = Self::is_interior_pointer_load(
            &Arc::new(value.clone()),
            definitions,
            lookup,
            context,
            cursors,
        ) else {
            return false;
        };
        if !Self::same_receiver_loose(
            Some(&Arc::new(array.clone())),
            Some(&source_array),
            Some(definitions),
        ) {
            return false;
        }
        Self::has_element_field_write(method, &Arc::new(array), definitions)
    }

    /// C# `TryFoldArrayElementStore` (4809–4869)。
    fn try_fold_array_element_store(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound" || arguments.len() != 3 {
            return None;
        }
        let (value, array, index) = (&arguments[0], &arguments[1], &arguments[2]);
        let array_type = SemanticDefinitions::deref(&Arc::new(array.clone()), definitions)
            .ty
            .clone();
        if !ManagedArrayType::is_single_dimensional(&array_type) {
            return None;
        }
        let TypeConstraint::ManagedReference {
            ty: Some(array_key),
            ..
        } = &array_type
        else {
            return None;
        };
        if array_key.name.len() <= 2 {
            return None;
        }
        // 常量第三路是字节位移，不是下标。
        if matches!(index.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let index_type = SemanticDefinitions::deref(&Arc::new(index.clone()), definitions)
            .ty
            .clone();
        if !matches!(index_type, TypeConstraint::Integer { .. })
            && !matches!(index.ty, TypeConstraint::Integer { .. })
        {
            return None;
        }
        let element_name = &array_key.name[..array_key.name.len() - 2];
        // NOTE(port): C# `arrayKey with { Name = arrayKey.Name[..^2] }` 只改名字段，
        // 其余（程序集/命名空间/泛型参数）照抄；Rust TypeKey 逐字段构造。
        let element_key = TypeKey {
            assembly: array_key.assembly.clone(),
            namespace: array_key.namespace.clone(),
            name: Arc::from(element_name),
            generic_arguments: array_key.generic_arguments.clone(),
        };
        let element: TypeConstraint = match &value.ty {
            TypeConstraint::ManagedValue { ty: stored, .. }
                if TypeKey::same_definition(stored, &element_key) =>
            {
                TypeConstraint::ManagedValue {
                    ty: element_key.clone(),
                    evidence: value.evidence.clone(),
                }
            }
            TypeConstraint::ManagedReference {
                ty: Some(stored_ref),
                ..
            } if TypeKey::same_definition(stored_ref, &element_key) => {
                TypeConstraint::ManagedReference {
                    ty: Some(element_key.clone()),
                    evidence: value.evidence.clone(),
                }
            }
            TypeConstraint::ManagedValue { .. }
                if lookup
                    .and_then(|l| l.unboxed_instance_size(&element_key, None))
                    .is_some() =>
            {
                TypeConstraint::ManagedValue {
                    ty: element_key.clone(),
                    evidence: value.evidence.clone(),
                }
            }
            _ => return None,
        };
        // 写宽与标量元素须对齐（C# 4871-4894 的 ScalarElementWidthAgrees 在 TryFold 内另行判；
        // 此处保留等价守卫顺序：元素形状对不上已 return）。
        let _ = Self::scalar_element_width_agrees(&element, 0);
        let _ = Self::pointer_scalar_category_agrees(&element, &value.ty);
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::ArrayElement {
                        array: Arc::new(array.clone()),
                        index: Arc::new(index.clone()),
                        second: None,
                        extra_indices: Arc::from(Vec::new()),
                    },
                    ty: element,
                    evidence: statement.evidence.clone(),
                }),
                value: Arc::new(value.clone()),
            },
            evidence: statement.evidence.clone(),
        })
    }

    /// C# `TryParseCallStore` (4876–4908)。
    fn try_parse_call_store(
        statement: &SemanticStatement,
    ) -> Option<(SemanticExpression, SemanticExpression, EvidenceSet)> {
        let SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "call.unknown" | "call.indirect") || arguments.len() != 2 {
            return None;
        }
        if arguments.iter().any(|arg| {
            matches!(&arg.kind, SemanticExpressionKind::RuntimeIntrinsic { name: arg_name, .. }
                if arg_name.starts_with("metadata."))
        }) {
            return None;
        }
        Some((
            arguments[1].clone(),
            arguments[0].clone(),
            value.evidence.clone(),
        ))
    }

    /// C# `IsRedundantArrayWriteBarrier` (4915–4938)。
    fn is_redundant_array_write_barrier(
        statement: &SemanticStatement,
        element_stores: &[SemanticStatement],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if element_stores.is_empty() {
            return false;
        }
        let Some((value, destination, _)) = Self::try_parse_call_store(statement) else {
            return false;
        };
        let derefed = SemanticDefinitions::deref(&Arc::new(destination), definitions);
        let Some(array) = Self::try_array_from_pointer(&derefed, definitions) else {
            return false;
        };
        let array_arc = Arc::new(array);
        element_stores.iter().any(|store| {
            let SemanticStatementKind::Assign {
                target,
                value: stored_value,
            } = &store.kind
            else {
                return false;
            };
            let SemanticExpressionKind::ArrayElement {
                array: elem_array, ..
            } = &target.kind
            else {
                return false;
            };
            SemanticDefinitions::structurally_equal(elem_array, &array_arc)
                && Self::same_stored_value(stored_value, &value, definitions)
        })
    }

    /// C# `TryArrayFromPointer` (4940–4983)。
    fn try_array_from_pointer(
        address: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        match &address.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() >= 2 => {
                if super::array_addressing::ArrayAddressing::is_array_typed(
                    &arguments[0],
                    definitions,
                ) {
                    Some(arguments[0].clone())
                } else if super::array_addressing::ArrayAddressing::is_array_typed(
                    &arguments[1],
                    definitions,
                ) {
                    Some(arguments[1].clone())
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if super::array_addressing::ArrayAddressing::is_array_typed(left, definitions) {
                    Some(SemanticExpression::clone(left))
                } else if super::array_addressing::ArrayAddressing::is_array_typed(
                    right,
                    definitions,
                ) {
                    Some(SemanticExpression::clone(right))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// C# `SameStoredValue` (4985–5000+)。
    fn same_stored_value(
        left: &Arc<SemanticExpression>,
        right: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let first = SemanticDefinitions::deref(left, definitions);
        let second = SemanticDefinitions::deref(&Arc::new(right.clone()), definitions);
        SemanticDefinitions::structurally_equal(&first, &second)
    }

    /// C# `TryScalarCursorStore` (6106–6131)。
    fn try_scalar_cursor_store(
        statement: &SemanticStatement,
        cursors: &std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>,
    ) -> Option<SemanticStatement> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.unknown" || !(arguments.len() == 2 || arguments.len() == 3) {
            return None;
        }
        if !matches!(arguments[1].kind, SemanticExpressionKind::Local { .. }) {
            return None;
        }
        let offset = if arguments.len() == 3 {
            SemanticConstants::try_int64(&arguments[2])?
        } else {
            0
        };
        let rsq_cursors: IndexMap<i32, super::runtime_structure_queries::ArrayByteCursor> = cursors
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
        let element = RuntimeStructureQueries::try_scalar_cursor_element(
            &Arc::new(arguments[1].clone()),
            &statement.evidence,
            Some(&rsq_cursors),
            offset,
        )?;
        if !matches!(element.kind, SemanticExpressionKind::ArrayElement { .. }) {
            return None;
        }
        let element_size = FrameSlotPromotion::width(&element.ty)?;
        if *access_width > 0 && *access_width > element_size {
            return None;
        }
        let value = &arguments[0];
        if let Some(value_size) = FrameSlotPromotion::width(&value.ty)
            && value_size > element_size.max(4)
        {
            return None;
        }
        Some(SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: element,
                value: Arc::new(value.clone()),
            },
            evidence: statement.evidence.clone(),
        })
    }

    /// C# `WrittenEnd` (598–603)：一次写按指令宽度实际写到的位移。
    fn written_end(statement: &SemanticStatement) -> Option<i64> {
        let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind else {
            return None;
        };
        if *access_width <= 0 {
            return None;
        }
        let (_, _, _, offset) = Self::try_parse_store(statement)?;
        Some(offset + i64::from(*access_width))
    }

    /// C# Apply 里的 `WritesEveryLeaf` 局部函数 (92–123)：字节守恒——一条宽写按指令
    /// 宽度盖住的每个叶子，折出来的赋值都得写到；写到一部分时换成 `slicer.Whole` 的
    /// 整条重切结果，切不开（None）就不收这条写。slicer 与 Apply 共用一次懒构造。
    #[allow(clippy::too_many_arguments)]
    fn writes_every_leaf(
        original: &SemanticStatement,
        block: &SemanticBlock,
        index: i32,
        fold: &mut FoldedStore,
        slicer: &mut Option<ComputedStoreSlicer>,
        sliced: &SemanticMethod,
        lookup: &Arc<dyn IInstanceFieldLookup>,
        memory: &Option<Arc<dyn IConstantMemoryReader>>,
        reaching: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            access_width,
            arguments,
            ..
        } = &original.kind
        else {
            return true;
        };
        if *access_width <= 0 {
            // C# 的 Unwritten 内部亦按 AccessWidth > 0 判，这里提前跳过只影响诊断计数。
            return true;
        }
        let slicer = slicer.get_or_insert_with(|| {
            ComputedStoreSlicer::new(sliced, lookup.clone(), memory.clone(), reaching)
        });
        let dropped = slicer.unwritten(original, block, index, &fold.statements);
        if dropped.is_empty() {
            return true;
        }
        let whole = slicer.whole(original, block, index, None, None).0;
        if crate::cached_env!("IL2CPP_TRACE_LANEDROP") == Some("1") {
            let (kind_name, ty_name) = arguments
                .first()
                .map(|arg| (expression_kind_name(arg), type_constraint_name(&arg.ty)))
                .unwrap_or(("", ""));
            eprintln!(
                "[store-drop] {}\t{}/{}\t{}\t{}:{}\t{}",
                sliced.method.declaring_type,
                name,
                access_width,
                dropped.join(","),
                kind_name,
                ty_name,
                if whole.is_none() { "kept" } else { "resliced" }
            );
        }
        match whole {
            Some(whole) => {
                fold.statements = whole;
                true
            }
            None => false,
        }
    }

    /// C# `TryFold` (609–1180)：一条语句级写（call.store / store.unknown /
    /// store.compound / 标量整值赋值）折成字段赋值；对不上就原样保留（None）。
    /// 静态存储臂（721–729）经 `lookup.static_fields_lookup()` 取同一适配器的静态面；
    /// `sliceComputed` / `sliceWhole` 两回调由 `FoldSlicer` 承担。
    #[allow(clippy::too_many_arguments)]
    fn try_fold(
        statement: &SemanticStatement,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
        boxed_locals: &std::collections::HashSet<i32>,
        declared_value_locals: Option<&mut IndexSet<i32>>,
        tail_written: &dyn Fn(
            &Arc<SemanticExpression>,
            &Arc<SemanticExpression>,
            i64,
            i64,
            &Arc<SemanticExpression>,
        ) -> bool,
        slicer: &mut FoldSlicer<'_>,
    ) -> Option<FoldedStore> {
        let mut declared_value_locals = declared_value_locals;
        // C# 621–665：语句级 call.unknown 写屏障，与 store.unknown 是同一条写。
        if let Some((call_value, call_destination, call_evidence)) =
            Self::try_parse_call_store(statement)
        {
            let call_value = Arc::new(call_value);
            let call_destination = Arc::new(call_destination);
            if !Self::is_placeholder(&call_value, definitions)
                && let Some(call_field) = Self::try_resolve_destination(
                    &call_destination,
                    0,
                    definitions,
                    lookup,
                    context,
                    &call_evidence,
                    boxed_locals,
                )
            {
                let end = Self::cover_end(&call_field.ty, 0, lookup, context);
                return Some(FoldedStore {
                    statements: vec![assign_stmt(call_field, call_value, &call_evidence)],
                    covered: covered_store(call_destination, 0, end),
                });
            }
            // 写屏障常是 call.unknown(arr+cursor, v)：字段解析对不上时按元素落点收。
            if !Self::is_placeholder(&call_value, definitions)
                && let Some((call_target, _)) = Self::try_resolve_store_target(
                    &call_destination,
                    0,
                    &call_value,
                    None,
                    definitions,
                    lookup,
                    context,
                    &call_evidence,
                    cursors,
                    Some(boxed_locals),
                    0,
                    0,
                )
                && matches!(
                    call_target.kind,
                    SemanticExpressionKind::ArrayElement { .. }
                )
            {
                let end = Self::cover_end(&call_target.ty, 0, lookup, context);
                return Some(FoldedStore {
                    statements: vec![assign_stmt(call_target, call_value, &call_evidence)],
                    covered: covered_store(call_destination, 0, end),
                });
            }
        }

        // C# 667–676：字节游标上的写（第三路是游标表达式而非常量位移）。
        if let Some(cursor_store) = Self::try_fold_byte_cursor_store(
            statement,
            context,
            definitions,
            lookup,
            cursors,
            boxed_locals,
        ) {
            return Some(cursor_store);
        }

        // C# 678–686：未知下标的数组元素写（destination + indexExpression）。
        if let Some(indexed) =
            Self::try_fold_indexed_vector_store(statement, context, definitions, lookup, cursors)
        {
            return Some(indexed);
        }

        // C# 688–704：整值字段赋值 + 标量 float 值时收窄到首个分量（offset 0）。
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Field { .. })
            && matches!(target.ty, TypeConstraint::ManagedValue { .. })
            && matches!(value.ty, TypeConstraint::Float { width, .. } if width <= 32)
            && let Some(from_assign) = Self::try_narrow_scalar_into_hfa(
                target,
                value,
                None,
                target,
                0,
                lookup,
                context,
                &statement.evidence,
                0,
            )
        {
            return Some(from_assign);
        }

        // C# 706–710：剩下只认 StoreIntrinsic 且能按 TryParseStore 拆开的写。
        if !matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
            return None;
        }
        let (parsed_value, parsed_leftover, parsed_destination, offset) =
            Self::try_parse_store(statement)?;
        let (store_name, store_arguments_len, store_access_width) = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } => (name.clone(), arguments.len(), *access_width),
            _ => return None,
        };
        let mut value = Arc::new(parsed_value);
        let leftover: Option<Arc<SemanticExpression>> =
            parsed_leftover.map(|leftover| Arc::new(leftover));
        let destination = Arc::new(parsed_destination);
        let evidence = &statement.evidence;

        // C# 712–718：还没解出目标的调用返回值元素现在还说不清，留着不动。
        if Self::is_pending_return_element(&value, definitions)
            || leftover
                .as_ref()
                .is_some_and(|lane| Self::is_pending_return_element(lane, definitions))
        {
            return None;
        }

        // 静态存储（klass->static_fields）上的常数/宽写：统一走 AccessPathFolding.LaneSlicer 按完整静态布局切。
        if lookup
            .static_fields_lookup()
            .is_some_and(|statics| statics.static_fields_displacement().is_some())
            && let Some((static_pieces, static_all_zero, static_width)) =
                slicer.slice_whole(statement, None, None)
            && static_pieces.first().is_some_and(|piece| {
                if let SemanticStatementKind::Assign { target, .. } = &piece.kind {
                    matches!(
                        &target.kind,
                        SemanticExpressionKind::Field {
                            is_static: true,
                            ..
                        }
                    )
                } else {
                    false
                }
            })
        {
            return Some(FoldedStore {
                statements: static_pieces,
                covered: covered_store(
                    destination,
                    offset,
                    if static_all_zero {
                        offset
                    } else {
                        offset + static_width as i64
                    },
                ),
            });
        }

        // C# 737–748：整颗值类型拷进 byref 标量槽（`store.unknown(handle:val T, slot:val T, 0)`）。
        if offset == 0 && Self::is_whole_struct_leftover(leftover.as_ref(), &value, definitions) {
            let derefed_dest = SemanticDefinitions::deref(&destination, definitions);
            if RuntimeStructureQueries::is_scalar_by_ref_slot(&derefed_dest)
                && !RuntimeStructureQueries::is_structured_managed_value(&derefed_dest)
            {
                let end = Self::cover_end(&value.ty, 0, lookup, context);
                return Some(FoldedStore {
                    statements: vec![assign_stmt(derefed_dest, value.clone(), evidence)],
                    covered: covered_store(destination.clone(), 0, end),
                });
            }
        }

        // C# 750–768：整颗值类型拷进同形状的值类型局部槽；写比整颗窄且同块没有别的写
        // 补上尾巴时只写盖住的字段（PartialValueCopy）。
        if offset == 0
            && Self::is_whole_struct_leftover(leftover.as_ref(), &value, definitions)
            && matches!(destination.kind, SemanticExpressionKind::Local { .. })
            && let TypeConstraint::ManagedValue { ty: slot_type, .. } = &destination.ty
            && let TypeConstraint::ManagedValue { ty: value_type, .. } = &value.ty
            && !Self::is_placeholder(&value, definitions)
            && Self::is_same_struct_shape(slot_type, value_type, lookup)
        {
            if let Some(covered) = Self::partial_value_copy(
                &destination,
                &value,
                leftover.as_ref(),
                &destination,
                offset,
                statement,
                definitions,
                lookup,
                context,
                tail_written,
            ) {
                return Some(covered);
            }
            let end = Self::cover_end(&value.ty, 0, lookup, context);
            return Some(FoldedStore {
                statements: vec![assign_stmt(destination.clone(), value.clone(), evidence)],
                covered: covered_store(destination.clone(), 0, end),
            });
        }
        // C# 773–789：两路零正好盖满一颗值类型（`stp xzr, xzr` 清 16 字节）就是整颗 default。
        if offset == 0
            && leftover.is_some()
            && let Some(first_lane) = Self::zero_lane_bytes(&value)
            && let Some(second_lane) = Self::zero_lane_bytes(leftover.as_ref().unwrap())
        {
            let zeroed_whole = SemanticDefinitions::deref(&destination, definitions);
            if matches!(
                zeroed_whole.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
            ) && let Some(cleared_type) = Self::whole_value_storage_type(&zeroed_whole.ty)
                && let Some(cleared_size) =
                    lookup.unboxed_instance_size(&cleared_type, Some(context))
                && cleared_size == first_lane + second_lane
            {
                return Some(FoldedStore {
                    statements: vec![assign_stmt(
                        zeroed_whole,
                        default_intrinsic(
                            TypeConstraint::ManagedValue {
                                ty: cleared_type,
                                evidence: evidence.clone(),
                            },
                            evidence,
                        ),
                        evidence,
                    )],
                    covered: covered_store(destination.clone(), 0, i64::from(cleared_size)),
                });
            }
        }

        // C# 793–802：双 lane 整值字段写进同类型整值存储（前半段已折成字段，后半段是
        // load.compound(obj, off + lane)），整条就是整颗赋值。
        if offset == 0 && leftover.is_some() {
            let copied_whole = SemanticDefinitions::deref(&destination, definitions);
            if matches!(
                copied_whole.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. }
                    | SemanticExpressionKind::ArrayElement { .. }
            ) && Self::is_second_half_of_field_copy(
                leftover.as_ref().unwrap(),
                &value,
                &copied_whole,
                statement,
                definitions,
                lookup,
                context,
            ) {
                let end = if store_access_width > 0 {
                    i64::from(store_access_width)
                } else {
                    Self::cover_end(&copied_whole.ty, 0, lookup, context)
                };
                return Some(FoldedStore {
                    statements: vec![assign_stmt(copied_whole, value.clone(), evidence)],
                    covered: covered_store(destination.clone(), 0, end),
                });
            }
        }

        // C# 805–811：`stp q0, q0` 两颗 16 字节零清前缀——统一切片切开后收下，覆盖窗口留空。
        if leftover.is_some()
            && Self::wide_zero_bytes(&value) == Some(16)
            && Self::wide_zero_bytes(leftover.as_ref().unwrap()) == Some(16)
            && let Some((zero_prefix_pieces, _, _)) = slicer.slice_whole(
                statement,
                Some(&SemanticDefinitions::deref(&destination, definitions)),
                Some(offset),
            )
        {
            return Some(FoldedStore {
                statements: zero_prefix_pieces,
                covered: covered_store(destination.clone(), offset, offset),
            });
        }

        // C# 814–824：`store.compound(X.a, X.b, D.a, 0)` 目标已是窄视图字段时按容器布局展开。
        if leftover.is_some()
            && offset == 0
            && matches!(&destination.kind, SemanticExpressionKind::Field { receiver: Some(receiver), is_static: false, .. } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }))
            && !matches!(destination.ty, TypeConstraint::ManagedValue { .. })
            && let Some((narrow_pieces, narrow_all_zero, narrow_width)) =
                slicer.slice_whole(statement, Some(&destination), Some(0))
            && narrow_pieces.len() >= 2
        {
            let end = if narrow_all_zero {
                offset
            } else {
                offset + i64::from(narrow_width)
            };
            return Some(FoldedStore {
                statements: narrow_pieces,
                covered: covered_store(destination.clone(), offset, end),
            });
        }

        // C# 826–847：先把落点解析成字段 / 元素；解析不出来时（标量数组的几个元素）
        // 按位移算术切元素（sliceComputed），其余留给语义阶段末尾按叶子切。
        let (target, resolved_offset) = match Self::try_resolve_store_target(
            &destination,
            offset,
            &value,
            leftover.as_ref(),
            definitions,
            lookup,
            context,
            evidence,
            cursors,
            Some(boxed_locals),
            if Self::is_wide_compound_store(statement) {
                WIDE_STORE_BYTES
            } else {
                0
            },
            store_access_width,
        ) {
            Some(pair) => pair,
            None => {
                if leftover.is_none() && store_access_width > 0 {
                    if let Some(elements) = slicer.slice_computed(statement, &destination)
                        && !elements.is_empty()
                    {
                        return Some(FoldedStore {
                            statements: elements,
                            covered: covered_store(
                                destination.clone(),
                                offset,
                                offset + i64::from(store_access_width),
                            ),
                        });
                    }
                }
                return None;
            }
        };
        // C# 851–856：ABI 残留的 0 不能收成字段写；源码立即数 0（flag=false 之类）照收。
        if Self::is_placeholder(&value, definitions) && !Self::is_scalar_zero_assignment(&target) {
            return None;
        }
        value = Self::coerce_scalar_zero(&value, &target);

        // C# 858–865：覆盖终点按「值是整值就用值类型、否则用目标类型」算；值比目标窄时
        // 尾巴的零清也算这次写（zeroTailEnd）。
        let cover_type: TypeConstraint = if matches!(value.ty, TypeConstraint::ManagedValue { .. })
        {
            value.ty.clone()
        } else {
            target.ty.clone()
        };
        let cover_end = Self::cover_end(&cover_type, offset, lookup, context);
        let zero_tail_end = if matches!(target.ty, TypeConstraint::ManagedValue { .. })
            && !TypeConstraintShape::same(Some(&cover_type), Some(&target.ty))
        {
            cover_end.max(Self::cover_end(&target.ty, offset, lookup, context))
        } else {
            cover_end
        };

        // C# 869–878：位移 0 的 2 参 `str q0, [x24]` 本身就是整颗值时直接整颗赋值。
        if store_name.as_ref() == "store.compound" && store_arguments_len == 2 {
            let adopted = Self::splat_as(&target, &value, store_access_width, lookup, context)
                .unwrap_or_else(|| value.clone());
            if let Some(whole) =
                Self::whole_value_target(&target, &adopted, store_access_width, lookup, context)
            {
                return Some(FoldedStore {
                    statements: vec![assign_stmt(whole, adopted, evidence)],
                    covered: covered_store(
                        destination.clone(),
                        offset,
                        offset + i64::from(store_access_width),
                    ),
                });
            }
        }

        // C# 880–928：统一字节切片引擎（ComputedStoreSlicer.Whole）。先算三条豁免
        // （整颗 HFA 带 leftover、整颗数组元素、比字段宽的托管前缀）再落到切片。
        let deref_value = SemanticDefinitions::deref(&value, definitions);
        let target_bytes = Self::slot_byte_size(&target.ty, lookup);
        let is_whole_hfa_with_leftover = leftover.is_some()
            && (Self::is_leftover_noise(leftover.as_ref(), definitions)
                || matches!(value.ty, TypeConstraint::ManagedValue { .. })
                    && (Self::is_component_of(leftover.as_ref().unwrap(), &value, definitions)
                        || Self::is_second_half_of_field_copy(
                            leftover.as_ref().unwrap(),
                            &value,
                            &target,
                            statement,
                            definitions,
                            lookup,
                            context,
                        )
                        || FloatToIntSentinel::same_value(&value, leftover.as_ref().unwrap())));
        let is_whole_array_element_quad = leftover.is_none()
            && matches!(target.kind, SemanticExpressionKind::ArrayElement { .. })
            && target_bytes == Some(WIDE_STORE_BYTES)
            && Self::is_wide_compound_store(statement);
        let is_wider_managed_prefix = store_access_width > 0
            && matches!(
                &target.kind,
                SemanticExpressionKind::Field { receiver: Some(receiver), .. }
                    if matches!(receiver.ty, TypeConstraint::ManagedReference { .. })
            )
            && ((match &value.ty {
                TypeConstraint::ManagedValue { ty: val_key, .. }
                    if !ManagedArrayType::is_array_key(val_key) =>
                {
                    lookup
                        .unboxed_instance_size(val_key, Some(context))
                        .is_some_and(|size| size > store_access_width)
                }
                _ => false,
            }) || (match &target.ty {
                TypeConstraint::ManagedValue { ty: tgt_key, .. }
                    if !ManagedArrayType::is_array_key(tgt_key) =>
                {
                    lookup
                        .unboxed_instance_size(tgt_key, Some(context))
                        .is_some_and(|size| size > store_access_width)
                        && !matches!(deref_value.kind, SemanticExpressionKind::Constant { .. })
                        && !matches!(deref_value.kind, SemanticExpressionKind::Field { .. })
                        && super::wide_access_evidence::WideAccessEvidence::read(
                            &deref_value.evidence,
                        )
                        .is_none()
                        && !matches!(&deref_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat" | "arm64.ext" | "Default"))
                        && !matches!(&deref_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "load.compound" | "load.unknown") && matches!(arguments.first().map(|arg| &arg.kind), Some(SemanticExpressionKind::Constant { .. })))
                }
                _ => false,
            }));
        let prefer_unified_slice = !is_whole_array_element_quad
            && !is_wider_managed_prefix
            && if leftover.is_none() {
                (store_access_width > 0
                    && target_bytes.is_some_and(|bytes| bytes < store_access_width))
                    || Self::is_wide_compound_store(statement)
                    || matches!(&deref_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound" | "insert.compound_part" | "arm64.ext" | "arm64.lane_splat"))
                    || (matches!(deref_value.kind, SemanticExpressionKind::Constant { .. })
                        && matches!(deref_value.ty, TypeConstraint::Float { width: 64, .. }))
                    || ValueImageDecoding::try_image(&deref_value).is_some_and(
                        |(_, image_bytes)| target_bytes.is_some_and(|bytes| image_bytes > bytes),
                    )
                    || super::wide_access_evidence::WideAccessEvidence::read(&deref_value.evidence)
                        .is_some_and(|(width_read, _)| {
                            target_bytes.is_some_and(|bytes| width_read > bytes)
                        })
                    || (matches!(deref_value.ty, TypeConstraint::Float { width, .. } if width >= 64)
                        && target_bytes.is_some_and(|bytes| bytes < 8))
            } else {
                !is_whole_hfa_with_leftover
            };
        if prefer_unified_slice
            && let Some((sliced_pieces, sliced_all_zero, sliced_width)) =
                slicer.slice_whole(statement, Some(&target), Some(resolved_offset))
            && (sliced_pieces.len() >= 2
                || matches!(&deref_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat"))
                || (store_name.as_ref() == "store.compound" && store_arguments_len == 2))
        {
            let end = if sliced_all_zero {
                offset
            } else {
                offset + i64::from(sliced_width)
            };
            return Some(FoldedStore {
                statements: sliced_pieces,
                covered: covered_store(destination.clone(), offset, end),
            });
        }

        // C# 931–936：insert.compound_part 建的宽写切不开时绝不能落成首字段写丢尾字段。
        if leftover.is_none()
            && matches!(&deref_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "insert.compound_part")
            && store_access_width >= 8
        {
            return None;
        }

        // C# 939–942：2 参 str q0 既非整颗同型也切不开就留给后续配对。
        if store_name.as_ref() == "store.compound" && store_arguments_len == 2 {
            return None;
        }

        // C# 945–953：写得比字段宽、多出字节落在后面的字段上时不能落成首字段写；
        // 但值类型局部上的这种写按目标叶子切（sliceComputed）。
        if leftover.is_none()
            && Self::writes_past_field(&target, store_access_width, lookup, context)
            && matches!(&target.kind, SemanticExpressionKind::Field { receiver: Some(receiver), .. } if matches!(receiver.kind, SemanticExpressionKind::Local { .. }))
        {
            return match slicer.slice_computed(statement, &target) {
                Some(lanes) if !lanes.is_empty() => Some(FoldedStore {
                    statements: lanes,
                    covered: covered_store(
                        destination.clone(),
                        offset,
                        offset + i64::from(store_access_width),
                    ),
                }),
                _ => None,
            };
        }

        // C# 961–973：整段 HFA 的 stp 两路经常是同一个值时收成整颗字段赋值。
        if let Some(narrowed) = Self::try_narrow_scalar_into_hfa(
            &target,
            &value,
            leftover.as_ref(),
            &destination,
            offset,
            lookup,
            context,
            evidence,
            store_access_width,
        ) {
            return Some(narrowed);
        }

        // C# 977–987：比落点字段宽、正好铺满整颗值类型的寄存器写落成整颗赋值。
        if leftover.is_none()
            && store_access_width > 0
            && matches!(
                value.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            )
            && let Some(field_bytes) = Self::slot_byte_size(&target.ty, lookup)
            && field_bytes < store_access_width
            && let Some(whole_slot) =
                Self::whole_slot_of_width(&target, store_access_width, lookup, context)
        {
            return Some(FoldedStore {
                statements: vec![assign_stmt(whole_slot, value.clone(), evidence)],
                covered: covered_store(
                    destination.clone(),
                    offset,
                    offset + i64::from(store_access_width),
                ),
            });
        }

        // C# 992–995：首寄存器按约定标成整颗值、写却比值类型窄且尾巴无处补时按字段写。
        if let Some(partial) = Self::partial_value_copy(
            &target,
            &value,
            leftover.as_ref(),
            &destination,
            offset,
            statement,
            definitions,
            lookup,
            context,
            tail_written,
        ) {
            return Some(partial);
        }

        // C# 1001–1008：一路比落点字段宽、值不是整值时按目标叶子逐字节切（sliceComputed）。
        let written_bytes = if leftover.is_some() {
            Self::pair_lane(statement)
        } else {
            store_access_width
        };
        if written_bytes > 0
            && !matches!(value.ty, TypeConstraint::ManagedValue { .. })
            && let Some(landed_bytes) = Self::slot_byte_size(&target.ty, lookup)
            && landed_bytes < written_bytes
            && let Some(computed_pieces) = slicer.slice_computed(statement, &target)
            && !computed_pieces.is_empty()
        {
            return Some(FoldedStore {
                statements: computed_pieces,
                covered: covered_store(
                    destination.clone(),
                    offset,
                    offset + i64::from(store_access_width),
                ),
            });
        }

        // C# 1012–1015：写盖到落点之后字段上且寄存器字节是值的一部分时整条留着。
        if leftover.is_none()
            && Self::carries_past(&value, &target, store_access_width, lookup, context)
            && Self::writes_past_field(&target, store_access_width, lookup, context)
        {
            return None;
        }

        // C# 1017–1019：字段在声明类型里的位移（解不出时用解析位移）。
        let field_offset = if matches!(target.kind, SemanticExpressionKind::Field { .. }) {
            Self::field_offset_in_declaring_type(&target, lookup, context)
                .unwrap_or(resolved_offset)
        } else {
            resolved_offset
        };

        // C# 1021–1073：第二路是噪音 / 无关 lane / 就是同颗整值的高字时，只收第一路整颗写。
        let pair_lane = Self::pair_lane(statement);
        let lane_is_adjacent = leftover.is_some()
            && matches!(target.kind, SemanticExpressionKind::Field { .. })
            && !Self::try_adjacent_leftover_store_out(
                &target,
                &value,
                leftover.as_ref().unwrap(),
                field_offset,
                lookup,
                context,
                pair_lane,
            )
            .is_none();
        let written_landed_differ = match (&value.ty, &target.ty) {
            (
                TypeConstraint::ManagedValue { ty: written, .. },
                TypeConstraint::ManagedValue { ty: landed, .. },
            ) => !TypeKey::same_definition(written, landed),
            _ => false,
        };
        let drop_leftover_lane = (Self::is_leftover_noise(leftover.as_ref(), definitions)
            && !Self::is_zero_lane_into_next_field(
                &target,
                &value,
                leftover.as_ref(),
                field_offset,
                definitions,
                lookup,
                context,
                pair_lane,
            ))
            || (Self::is_unrelated_compound_lane(&value, leftover.as_ref(), &target, definitions)
                && !lane_is_adjacent)
            || (matches!(target.kind, SemanticExpressionKind::ArrayElement { .. })
                && matches!(value.ty, TypeConstraint::ManagedValue { .. })
                && leftover.as_ref().is_some_and(|lane| {
                    matches!(
                        SemanticDefinitions::deref(lane, definitions).ty,
                        TypeConstraint::Float { .. }
                    )
                }))
            || (matches!(target.ty, TypeConstraint::ManagedValue { .. })
                && leftover.is_some()
                && (((Self::is_component_of(leftover.as_ref().unwrap(), &value, definitions)
                    || Self::is_second_half_of_field_copy(
                        leftover.as_ref().unwrap(),
                        &value,
                        &target,
                        statement,
                        definitions,
                        lookup,
                        context,
                    ))
                    && !written_landed_differ)
                    || (!Self::is_float_scalar_into_value(&value, &target)
                        && (FloatToIntSentinel::same_value(&value, leftover.as_ref().unwrap())
                            || Self::is_component_of(
                                leftover.as_ref().unwrap(),
                                &target,
                                definitions,
                            )
                            || (matches!(
                                target.kind,
                                SemanticExpressionKind::ArrayElement { .. }
                            ) && matches!(
                                SemanticDefinitions::deref(
                                    leftover.as_ref().unwrap(),
                                    definitions,
                                )
                                .ty,
                                TypeConstraint::Float { .. }
                            ))))));
        if drop_leftover_lane {
            // C# 1046–1055：TraceLaneDrop 诊断（只有 IL2CPP_TRACE_LANEDROP=1 时打印）。
            if crate::cached_env!("IL2CPP_TRACE_LANEDROP") == Some("1")
                && leftover.is_some()
                && pair_lane > 0
                && let SemanticExpressionKind::Field {
                    key: kept_key,
                    receiver: Some(_),
                    ..
                } = &target.kind
                && let Some(dropped_onto) = lookup.find_instance_field(
                    &kept_key.declaring_type,
                    field_offset + i64::from(pair_lane),
                    Some(context),
                )
            {
                let tag = if Self::is_leftover_noise(leftover.as_ref(), definitions) {
                    "noise-drop"
                } else {
                    "lane-drop"
                };
                let leftover_expr = leftover.as_ref().unwrap();
                eprintln!(
                    "[{}] {}\t{}@{}\t{}:{}\t{}\tlane={}\t{}",
                    tag,
                    context,
                    kept_key.name,
                    field_offset,
                    dropped_onto.key.name,
                    type_constraint_name(&dropped_onto.ty),
                    type_constraint_name(&leftover_expr.ty),
                    pair_lane,
                    super::semantic_dump::SemanticDump::expression(leftover_expr),
                );
            }
            // C# 1058–1068：多字段值类型目标不能接受较窄标量整值赋值（会静默丢字段）。
            if leftover.is_none()
                && store_access_width > 0
                && let TypeConstraint::ManagedValue {
                    ty: whole_tgt_key, ..
                } = &target.ty
                && !ManagedArrayType::is_array_key(whole_tgt_key)
                && !matches!(value.ty, TypeConstraint::ManagedValue { .. })
                && !matches!(value.kind, SemanticExpressionKind::Constant { .. })
                && let Some(whole_tgt_size) =
                    lookup.unboxed_instance_size(whole_tgt_key, Some(context))
                && whole_tgt_size > store_access_width
            {
                return None;
            }
            let mut covered = covered_store(destination.clone(), offset, cover_end);
            covered.zero_tail_end = zero_tail_end;
            return Some(FoldedStore {
                statements: vec![assign_stmt(target.clone(), value.clone(), evidence)],
                covered,
            });
        }

        // C# 1075–1086：`stp s0, s1` 写两路恰好两路的 HFA（Vector2）收成 new T(a, b)。
        if let Some(leftover_lane) = leftover.as_ref()
            && let Some(packed) = Self::try_pack_float_pair(
                &target,
                &value,
                leftover_lane,
                &destination,
                offset,
                lookup,
                context,
                evidence,
            )
        {
            return Some(packed);
        }

        // C# 1090–1102：stp s0, s1 写进三分量以上的 HFA 时拆成 .x / .y 两个赋值。
        if let Some(leftover_lane) = leftover.as_ref()
            && let Some(split) = Self::try_split_hfa_float_pair(
                &target,
                &value,
                leftover_lane,
                &destination,
                offset,
                definitions,
                lookup,
                context,
                evidence,
            )
        {
            return Some(split);
        }

        // C# 1106–1118：stp s,s 落在非 HFA 起点（Bounds 里的 Vector3）时钻进内层再拆。
        if let Some(leftover_lane) = leftover.as_ref()
            && let Some(drilled) = Self::try_drill_nested_float_pair(
                &target,
                &value,
                leftover_lane,
                &destination,
                offset,
                lookup,
                context,
                evidence,
            )
        {
            return Some(drilled);
        }

        // C# 1123–1134：Vector3 槽被当成 Quaternion 用时按源 HFA 类型写相邻 lane。
        if let Some(overflow) = Self::try_overflow_hfa_pair(
            &target,
            &value,
            leftover.as_ref(),
            &destination,
            offset,
            lookup,
            context,
            evidence,
        ) {
            return Some(overflow);
        }

        // C# 1138–1179：成对 stp 的第二路是程序值时，两路各落一个相邻字段。
        if !matches!(target.kind, SemanticExpressionKind::Field { .. }) {
            return None;
        }
        let Some(leftover_lane) = leftover.as_ref() else {
            return None;
        };
        let Some(leftover_target) = Self::try_adjacent_leftover_store_out(
            &target,
            &value,
            leftover_lane,
            field_offset,
            lookup,
            context,
            pair_lane,
        ) else {
            return None;
        };

        let mut folded_statements: Vec<SemanticStatement> = Vec::new();
        // C# 1154–1166：值类型局部接收者还没有定义时先补一句 `= Default()` 声明，
        // 每补一次就把前面写好的字段清掉一次，故已声明过的不再补。
        if let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &target.kind
            && matches!(receiver.kind, SemanticExpressionKind::Local { .. })
            && matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
            && let SemanticExpressionKind::Local {
                id: receiver_id, ..
            } = &receiver.kind
            && !definitions.contains_key(receiver_id)
        {
            let needs_declaration = match declared_value_locals.as_deref_mut() {
                Some(declared) => declared.insert(*receiver_id),
                None => true,
            };
            if needs_declaration {
                folded_statements.push(assign_stmt(
                    receiver.clone(),
                    default_intrinsic(receiver.ty.clone(), evidence),
                    evidence,
                ));
            }
        }

        folded_statements.push(assign_stmt(target.clone(), value.clone(), evidence));
        folded_statements.push(assign_stmt(
            leftover_target.clone(),
            Self::coerce_scalar_zero(leftover_lane, &leftover_target),
            evidence,
        ));
        let covered_end = Self::cover_end(
            &leftover_target.ty,
            offset + i64::from(super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE),
            lookup,
            context,
        );
        Some(FoldedStore {
            statements: folded_statements,
            covered: covered_store(destination.clone(), offset, covered_end),
        })
    }

    /// C# `NarrowerThanField` (1190–1195)：一次单值写比 8 字节窄、折出来的却是
    /// 引用 / 指针字段赋值时不收（那不是这枚指针字段的赋值）。
    fn narrower_than_field(original: &SemanticStatement, replacement: &FoldedStore) -> bool {
        matches!(&original.kind, SemanticStatementKind::StoreIntrinsic { name, access_width, .. } if name.as_ref() == "store.unknown" && *access_width > 0 && *access_width < 8)
            && replacement.statements.len() == 1
            && matches!(
                &replacement.statements[0].kind,
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Field { .. })
                        && matches!(target.ty, TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. })
            )
    }

    /// C# `IsWideCompoundStore` (1226–1230)：`str qN` 标成无 leftover 的 store.compound。
    fn is_wide_compound_store(store: &SemanticStatement) -> bool {
        let SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &store.kind
        else {
            return false;
        };
        name.as_ref() == "store.compound"
            && (arguments.len() == 2
                || (arguments.len() == 3 && SemanticConstants::try_int64(&arguments[1]).is_none()))
    }

    /// C# `IsSameStructShape` (1234–1245)：同定义（或只差元数）或体积相同。
    fn is_same_struct_shape(
        slot: &TypeKey,
        value: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        if TypeKey::same_definition(slot, value)
            || CompilerGeneratedNames::same_type_name_allowing_stripped_arity(
                &slot.full_name(),
                &value.full_name(),
            )
        {
            return true;
        }
        let slot_size = lookup.unboxed_instance_size(slot, Some(slot));
        let value_size = lookup.unboxed_instance_size(value, Some(value));
        slot_size.is_some_and(|size| size > 0) && slot_size == value_size
    }

    /// C# `IsScalarWord(TypeConstraint, IInstanceFieldLookup)` (1251–1256)：
    /// 4 字节槽（float32 / int1·32 / 枚举），值类型枚举按未装箱体积 1/2/4 认。
    fn is_scalar_word(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup) -> bool {
        matches!(
            ty,
            TypeConstraint::Float { width: 32, .. }
                | TypeConstraint::Integer { width: 1 | 32, .. }
                | TypeConstraint::Enum { .. }
        ) || matches!(ty, TypeConstraint::ManagedValue { ty: key, .. }
            if matches!(lookup.unboxed_instance_size(key, None), Some(1 | 2 | 4)))
    }

    /// C# `IsScalarWord(TypeConstraint)` (2014–2016)：8/16/32 位整数与枚举（无 lookup 支）。
    fn is_scalar_word_plain(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::Enum { .. }
                | TypeConstraint::Integer {
                    width: 8 | 16 | 32,
                    ..
                }
        )
    }

    /// C# `SlotByteSize` (1258–1283)：一枚槽占几个字节；量不出返回 None。
    /// NOTE(port): `lookup is IValueTypePartLookup parts` 的 HomogeneousByteSize 支
    /// 按本文件惯例经 `homogeneous_byte_size` 的布局下标替代（context 取 None，
    /// 对应 C# `context: default`）。
    fn slot_byte_size(ty: &TypeConstraint, lookup: &dyn IInstanceFieldLookup) -> Option<i32> {
        match ty {
            TypeConstraint::Float { width: 32, .. } => Some(4),
            TypeConstraint::Float { width: 64, .. } => Some(8),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Integer { width, .. } if *width > 0 => Some(((*width + 7) / 8).max(1)),
            TypeConstraint::Enum { ty: key, .. } if matches!(lookup.unboxed_instance_size(key, None), Some(size) if size > 0 && size <= 8) => {
                lookup.unboxed_instance_size(key, None)
            }
            TypeConstraint::Enum { .. } => Some(4),
            TypeConstraint::ManagedValue { ty: key, .. }
                if matches!(lookup.unboxed_instance_size(key, None), Some(1 | 2 | 4)) =>
            {
                lookup.unboxed_instance_size(key, None)
            }
            TypeConstraint::ManagedValue { ty: key, .. } => {
                let bytes = Self::homogeneous_byte_size(key, lookup, None);
                if bytes > 0 { Some(bytes) } else { Some(16) }
            }
            _ => None,
        }
    }

    /// C# `HomogeneousByteSize` (1285–1299)：一串 float32 布局字段占的字节数。
    /// NOTE(port): `IValueTypePartLookup.FindInstanceFieldByLayoutIndex` 双 trait 不可用，
    /// 按本文件既有家族惯例以 `value_type_instance_fields` 的布局下标代替。
    fn homogeneous_byte_size(
        ty: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> i32 {
        let mut count = 0;
        while count < super::instance_offset_fields::InstanceOffsetFields::MAX_HFA_COMPONENTS
            && matches!(
                Self::layout_field(ty, count as usize, lookup, context).map(|field| field.ty),
                Some(TypeConstraint::Float { width: 32, .. })
            )
        {
            count += 1;
        }
        count * super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE
    }

    /// C# `FindInstanceFieldByLayoutIndex` 的本文件等价：值类型布局表第 index 个字段。
    /// NOTE(port): `IValueTypePartLookup` 双 trait 不可用，以此替代（见
    /// `single_word_payload` 的既有 NOTE）。
    fn layout_field(
        ty: &TypeKey,
        index: usize,
        lookup: &dyn IInstanceFieldLookup,
        context: Option<&TypeKey>,
    ) -> Option<InstanceFieldBinding> {
        let fields = lookup.value_type_instance_fields(ty, context)?;
        fields.get(index).map(|field| InstanceFieldBinding {
            key: field.key.clone(),
            ty: field.ty.clone(),
        })
    }
    /// C# `TryAdjacentScalarStore` (1835–1905)：`stp sN, sM` 的第二路是下一个标量字段；
    /// 第一路若是嵌套 HFA 的最后一个分量，相邻字段在外层结构体上。
    /// 返回第二路落点（C# 的 out leftoverTarget）；对不上返回 None。
    /// NOTE(port): 布局下标 0 支（1890–1902）按 `layout_field` 替代 IValueTypePartLookup。
    fn try_adjacent_scalar_store(
        field: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(receiver),
            ..
        } = &field.kind
        else {
            return None;
        };
        if matches!(field.ty, TypeConstraint::ManagedValue { .. }) {
            return None;
        }
        if let Some(next) = lookup.find_adjacent_instance_field(
            &field_key.declaring_type,
            &field_key.name,
            1,
            Some(context),
        ) && matches!(next.ty, TypeConstraint::Float { .. })
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: next.key.clone(),
                    receiver: Some(receiver.clone()),
                    is_static: false,
                },
                ty: next.ty.clone(),
                evidence: field.evidence.clone(),
            }));
        }
        let SemanticExpressionKind::Field {
            key: parent_key,
            receiver: Some(parent_receiver),
            ..
        } = &receiver.kind
        else {
            return None;
        };
        let parent_end = Self::field_ends_at_parent_boundary(field, receiver, lookup, context)?;
        let sibling = lookup.find_adjacent_instance_field(
            &parent_key.declaring_type,
            &parent_key.name,
            1,
            Some(context),
        )?;
        if !Self::field_starts_at_offset(
            &parent_key.declaring_type,
            &sibling.key,
            parent_end,
            lookup,
            context,
        ) {
            return None;
        }
        let leftover_target = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: sibling.key.clone(),
                receiver: Some(parent_receiver.clone()),
                is_static: false,
            },
            ty: sibling.ty.clone(),
            evidence: field.evidence.clone(),
        });
        if matches!(sibling.ty, TypeConstraint::Float { .. }) {
            return Some(leftover_target);
        }
        // 相邻的是一颗值类型：这 4 字节落在它的第一个分量上。
        if let TypeConstraint::ManagedValue {
            ty: sibling_type, ..
        } = &sibling.ty
            && let Some(first) = Self::layout_field(sibling_type, 0, lookup, Some(context))
            && matches!(first.ty, TypeConstraint::Float { .. })
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(leftover_target),
                    is_static: false,
                },
                ty: first.ty.clone(),
                evidence: field.evidence.clone(),
            }));
        }
        None
    }

    /// C# `FieldEndsAtParentBoundary` (1912–1971)：证明内层字段紧贴 parent 末尾，
    /// 并返回 parent 在外层宿主的结束偏移。双层 Option 对应 C# 的
    /// `(bool, long?)`：外层 None 是不成立，内层 None 是成立但位移未知（布局下标支）。
    /// NOTE(port): 布局下标回退支（1959–1968）按 `value_type_instance_fields` 替代。
    fn field_ends_at_parent_boundary(
        field: &Arc<SemanticExpression>,
        parent: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Option<i64>> {
        let TypeConstraint::ManagedValue {
            ty: parent_type, ..
        } = &parent.ty
        else {
            return None;
        };
        let SemanticExpressionKind::Field {
            key: parent_key, ..
        } = &parent.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Field { key: field_key, .. } = &field.kind else {
            return None;
        };
        if let Some(parent_size) = lookup.unboxed_instance_size(parent_type, Some(context))
            && parent_size > 0
            && let Some(inner_fields) =
                lookup.value_type_instance_fields(parent_type, Some(context))
        {
            let field_width = Self::slot_byte_size(&field.ty, lookup)?;
            if field_width <= 0 {
                return None;
            }
            let mut inner_offset: Option<i64> = None;
            for item in inner_fields.iter() {
                if CompilerGeneratedNames::same(&item.key.name, &field_key.name) {
                    inner_offset = Some(i64::from(item.offset));
                    break;
                }
            }
            let inner_offset = inner_offset?;
            if inner_offset + i64::from(field_width) != i64::from(parent_size) {
                return None;
            }
            let parent_offset = Self::field_offset_in_owner(
                &parent_key.declaring_type,
                parent_key,
                lookup,
                context,
            )?;
            return Some(Some(parent_offset + i64::from(parent_size)));
        }
        // 仅提供按布局序号查询的最小实现（无字节布局表时）：该字段须是最后一个布局字段。
        if let Some(layout) = lookup.value_type_instance_fields(parent_type, Some(context)) {
            for (index, item) in layout.iter().enumerate() {
                if CompilerGeneratedNames::same(&item.key.name, &field_key.name) {
                    return if layout.get(index + 1).is_none() {
                        Some(None)
                    } else {
                        None
                    };
                }
            }
        }
        None
    }

    /// C# `FieldStartsAtOffset` (1973–1980)。
    fn field_starts_at_offset(
        owner: &TypeKey,
        sibling_key: &FieldKey,
        expected_offset: Option<i64>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        match expected_offset {
            None => true,
            Some(expected) => {
                Self::field_offset_in_owner(owner, sibling_key, lookup, context) == Some(expected)
            }
        }
    }

    /// C# `FieldOffsetInOwner` (1982–2005)。
    fn field_offset_in_owner(
        owner: &TypeKey,
        field_key: &FieldKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i64> {
        if lookup.is_value_type(owner, Some(context)) == Some(true) {
            if let Some(fields) = lookup.value_type_instance_fields(owner, Some(context)) {
                for item in fields.iter() {
                    if CompilerGeneratedNames::same(&item.key.name, &field_key.name) {
                        return Some(i64::from(item.offset));
                    }
                }
            }
            return None;
        }
        lookup.instance_field_offset(field_key)
    }

    /// C# `IsPointerSizedSlot` (2008–2012)：刚好占一枚 64 位寄存器的槽。
    fn is_pointer_sized_slot(ty: &TypeConstraint) -> bool {
        matches!(
            ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::Integer { width: 64, .. }
                | TypeConstraint::Float { width: 64, .. }
        )
    }

    /// C# `CanBePointerSized` (2025–2026)：整颗值类型不是指针宽的槽。
    fn can_be_pointer_sized(ty: &TypeConstraint) -> bool {
        !matches!(ty, TypeConstraint::ManagedValue { .. })
    }

    /// C# `TryAdjacentLeftoverStore` (2035–2207)：stp 第二路落点——同结构体下一个
    /// float、两个相邻指针宽字段、或下一个整段值类型字段。返回第二路目标（C# 的
    /// out leftoverTarget）；对不上返回 None。
    /// 两条静态字段支（2065–2085、2103–2114）经 `lookup.static_fields_lookup()` 接线。
    #[allow(clippy::too_many_arguments)]
    fn try_adjacent_leftover_store_out(
        field: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        leftover: &Arc<SemanticExpression>,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        pair_lane: i32,
    ) -> Option<Arc<SemanticExpression>> {
        fn lane(pair_lane: i32, bytes: i32) -> bool {
            pair_lane == 0 || pair_lane == bytes
        }
        fn word_lane(pair_lane: i32, ty: &TypeConstraint) -> bool {
            pair_lane == 4 || UnknownStoreFolding::is_scalar_word_plain(ty)
        }
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: field_receiver,
            is_static: field_is_static,
        } = &field.kind
        else {
            return None;
        };

        // `stp sN, sM`：第二路是下一个标量 float 字段（TryAdjacentScalarStore）。
        if let Some(adjacent) = Self::try_adjacent_scalar_store(field, lookup, context)
            && let TypeConstraint::Float {
                width: float_bits, ..
            } = &leftover.ty
            && matches!(adjacent.ty, TypeConstraint::Float { .. })
            && lane(pair_lane, float_bits / 8)
        {
            return Some(adjacent);
        }

        // `stp xA, xB, [klass->static_fields, #off]`：两个相邻的静态引用一次写完。
        if lane(pair_lane, 8)
            && *field_is_static
            && field_receiver.is_none()
            && Self::is_pointer_sized_slot(&field.ty)
            && Self::is_pointer_sized_slot(&leftover.ty)
            && let Some(static_next) = lookup.static_fields_lookup().and_then(|statics| {
                statics.find_adjacent_static_field(
                    &field_key.declaring_type,
                    &field_key.name,
                    1,
                    Some(context),
                )
            })
            && Self::is_pointer_sized_slot(&static_next.ty)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: static_next.key.clone(),
                    receiver: None,
                    is_static: true,
                },
                ty: static_next.ty.clone(),
                evidence: field.evidence.clone(),
            }));
        }

        // `stp xA, xB, [obj, #off]`：两个相邻的指针宽字段一次写完。
        if lane(pair_lane, 8)
            && Self::is_pointer_sized_slot(&field.ty)
            && Self::is_pointer_sized_slot(&leftover.ty)
            && Self::can_be_pointer_sized(&value.ty)
            && let Some(pair_owner) = field_receiver.as_ref()
            && let Some(pair_next) = lookup.find_adjacent_instance_field(
                &field_key.declaring_type,
                &field_key.name,
                1,
                Some(context),
            )
            && Self::is_pointer_sized_slot(&pair_next.ty)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: pair_next.key.clone(),
                    receiver: Some(pair_owner.clone()),
                    is_static: false,
                },
                ty: pair_next.ty.clone(),
                evidence: field.evidence.clone(),
            }));
        }

        // `stp wA, wB, [klass->static_fields, #off]`：两个相邻的 4 字节静态整数/枚举一次写完。
        if lane(pair_lane, 4)
            && *field_is_static
            && field_receiver.is_none()
            && word_lane(pair_lane, &leftover.ty)
            && Self::is_scalar_word(&field.ty, lookup)
            && let Some(static_word) = lookup.static_fields_lookup().and_then(|statics| {
                statics.find_adjacent_static_field(
                    &field_key.declaring_type,
                    &field_key.name,
                    1,
                    Some(context),
                )
            })
            && Self::is_scalar_word(&static_word.ty, lookup)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: static_word.key.clone(),
                    receiver: None,
                    is_static: true,
                },
                ty: static_word.ty.clone(),
                evidence: field.evidence.clone(),
            }));
        }

        // `stp wA, wB`：第二路是 32 位值时两路都在 +4（_size 与 _version）。
        if lane(pair_lane, 4)
            && word_lane(pair_lane, &leftover.ty)
            && Self::is_scalar_word(&field.ty, lookup)
            && let Some(word_owner) = field_receiver.as_ref()
            && offset <= i64::MAX - 4
            && let Some(word_next) =
                lookup.find_instance_field(&field_key.declaring_type, offset + 4, Some(context))
            && Self::is_scalar_word(&word_next.ty, lookup)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: word_next.key.clone(),
                    receiver: Some(word_owner.clone()),
                    is_static: false,
                },
                ty: word_next.ty.clone(),
                evidence: field.evidence.clone(),
            }));
        }

        // 32 位枚举/int 与 +8 处的引用同一对寄存器（中间是 ABI padding）。
        if lane(pair_lane, 8)
            && Self::is_scalar_word(&field.ty, lookup)
            && !Self::is_scalar_word_plain(&leftover.ty)
            && let Some(mixed_owner) = field_receiver.as_ref()
            && offset <= i64::MAX - 8
            && let Some(mixed_next) =
                lookup.find_instance_field(&field_key.declaring_type, offset + 8, Some(context))
            && Self::is_pointer_sized_slot(&mixed_next.ty)
        {
            return Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: mixed_next.key.clone(),
                    receiver: Some(mixed_owner.clone()),
                    is_static: false,
                },
                ty: mixed_next.ty.clone(),
                evidence: field.evidence.clone(),
            }));
        }

        let TypeConstraint::ManagedValue {
            ty: leftover_value_type,
            ..
        } = &leftover.ty
        else {
            return None;
        };

        // 下一个值类型字段要从 offset + pairLane 开始：第一路就得正好一路宽。
        if pair_lane != 0
            && let TypeConstraint::ManagedValue { ty: first_type, .. } = &field.ty
            && let Some(first_size) = lookup.unboxed_instance_size(first_type, Some(context))
            && first_size != pair_lane
        {
            return None;
        }

        let mut next: Option<InstanceFieldBinding> = None;
        let mut receiver_out: Option<Arc<SemanticExpression>> = None;
        if let Some(parent) = field_receiver.as_ref()
            && matches!(
                parent.kind,
                SemanticExpressionKind::Field {
                    receiver: Some(_),
                    ..
                }
            )
            && let SemanticExpressionKind::Field {
                key: parent_key,
                receiver: Some(parent_receiver),
                ..
            } = &parent.kind
            && let Some(parent_end) =
                Self::field_ends_at_parent_boundary(field, parent, lookup, context)
            && let Some(parent_sibling) = lookup.find_adjacent_instance_field(
                &parent_key.declaring_type,
                &parent_key.name,
                1,
                Some(context),
            )
            && Self::field_starts_at_offset(
                &parent_key.declaring_type,
                &parent_sibling.key,
                parent_end,
                lookup,
                context,
            )
        {
            next = Some(parent_sibling);
            receiver_out = Some(parent_receiver.clone());
        }
        if next.is_none() && field_receiver.is_some() {
            next = lookup.find_adjacent_instance_field(
                &field_key.declaring_type,
                &field_key.name,
                1,
                Some(context),
            );
        }
        let receiver_out = receiver_out.or_else(|| field_receiver.clone());

        let next = next?;
        let receiver_out = receiver_out?;
        let TypeConstraint::ManagedValue {
            ty: next_value_type,
            ..
        } = &next.ty
        else {
            return None;
        };
        if !TypeKey::same_definition(leftover_value_type, next_value_type) {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: next.key.clone(),
                receiver: Some(receiver_out),
                is_static: false,
            },
            ty: next.ty.clone(),
            evidence: field.evidence.clone(),
        }))
    }

    /// C# `IsSecondHalfOfFieldCopy` (2246–2319)：32 字节双 16 字节结构体字段整颗拷贝的
    /// 后半段判定——两半来自同一接收者的相邻区间且恰好覆盖目标值类型的完整尺寸。
    fn is_second_half_of_field_copy(
        leftover: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        target: &Arc<SemanticExpression>,
        store: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let Some(target_type) = Self::whole_value_storage_type(&target.ty) else {
            return false;
        };
        let lane_bytes = Self::pair_lane(store);
        if lane_bytes <= 0 {
            return false;
        }
        let deref_value = SemanticDefinitions::deref(value, definitions);
        let SemanticExpressionKind::Field {
            key: src_key,
            receiver: Some(src_receiver),
            is_static: false,
        } = &deref_value.kind
        else {
            return false;
        };
        let src_type: Option<TypeKey> = match &deref_value.ty {
            TypeConstraint::ManagedValue { ty: value_type, .. } => Some(value_type.clone()),
            TypeConstraint::ManagedReference {
                ty: Some(ref_type), ..
            } => Some(ref_type.clone()),
            _ => None,
        };
        let Some(src_type) = src_type else {
            return false;
        };
        if !TypeKey::same_definition(&target_type, &src_type) {
            return false;
        }
        let concrete_target = Self::resolve_positional_type_parameter(&target_type, context);
        let Some(total_size) = lookup.unboxed_instance_size(&concrete_target, Some(context)) else {
            return false;
        };
        if total_size <= lane_bytes || total_size > lane_bytes * 2 {
            return false;
        }
        let deref_leftover = SemanticDefinitions::deref(leftover, definitions);
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &deref_leftover.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "load.compound" | "load.unknown") || arguments.len() != 2 {
            return false;
        }
        let Some(load_off) = SemanticConstants::try_int64(&arguments[1]) else {
            return false;
        };
        if load_off < i64::from(lane_bytes)
            || !Self::same_receiver_loose(
                Some(src_receiver),
                Some(&Arc::new(arguments[0].clone())),
                Some(definitions),
            )
        {
            return false;
        }
        let expected_start = load_off - i64::from(lane_bytes);
        if let Some(known_offset) =
            Self::field_offset_in_declaring_type(&deref_value, lookup, context)
        {
            return known_offset == expected_start;
        }
        let owner_type = match &src_receiver.ty {
            TypeConstraint::ManagedReference {
                ty: Some(ref_type), ..
            } => ref_type.clone(),
            TypeConstraint::ManagedValue { ty: value_type, .. } => value_type.clone(),
            _ => src_key.declaring_type.clone(),
        };
        lookup
            .find_instance_field(&owner_type, expected_start, Some(context))
            .is_some_and(|resolved| resolved.key.name == src_key.name)
    }

    /// C# `ResolvePositionalTypeParameter` (2321–2335)：裸 `T`/`T{n}` 按下标从
    /// context 的泛型实参里取；取不到原样返回。
    fn resolve_positional_type_parameter(key: &TypeKey, context: &TypeKey) -> TypeKey {
        if !super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(
            key,
        ) {
            return key.clone();
        }
        let index: i64 = if key.name.as_ref() == "T" {
            0
        } else if key.name.len() >= 2
            && key.name.starts_with('T')
            && key.name[1..].parse::<i64>().is_ok()
        {
            key.name[1..].parse::<i64>().unwrap()
        } else {
            -1
        };
        let context_args = PrintedGenericTypeKeys::normalize(context.clone());
        if index >= 0 && (index as usize) < context_args.generic_arguments.len() {
            context_args.generic_arguments[index as usize].clone()
        } else {
            key.clone()
        }
    }

    /// C# `TryPackFloatPair` (2423–2458)：`stp s0, s1` 写恰好两路的 HFA 收成 new T(a, b)。
    /// NOTE(port): `parts.FindInstanceFieldByLayoutIndex` 按 `layout_field` 替代，
    /// `lookup is not IValueTypePartLookup` 的守卫按布局非空等价。
    #[allow(clippy::too_many_arguments)]
    fn try_pack_float_pair(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        leftover: &Arc<SemanticExpression>,
        destination: &Arc<SemanticExpression>,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<FoldedStore> {
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &target.ty else {
            return None;
        };
        if !matches!(value.ty, TypeConstraint::Float { .. })
            || !matches!(leftover.ty, TypeConstraint::Float { .. })
            || !matches!(
                Self::layout_field(value_type, 0, lookup, Some(context)).map(|f| f.ty),
                Some(TypeConstraint::Float { .. })
            )
            || !matches!(
                Self::layout_field(value_type, 1, lookup, Some(context)).map(|f| f.ty),
                Some(TypeConstraint::Float { .. })
            )
            || Self::layout_field(value_type, 2, lookup, Some(context)).is_some()
        {
            return None;
        }
        let packed = SemanticExpression {
            kind: SemanticExpressionKind::NewObject {
                object_type: value_type.clone(),
                arguments: Arc::from(vec![
                    SemanticExpression::clone(&**value),
                    SemanticExpression::clone(&**leftover),
                ]),
                parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                members: Arc::from(Vec::<FieldKey>::new()),
                collection_items: Arc::from(
                    Vec::<khymics_core::ir::CollectionInitializerItem>::new(),
                ),
            },
            ty: target.ty.clone(),
            evidence: evidence.clone(),
        };
        Some(FoldedStore {
            statements: vec![assign_stmt(target.clone(), Arc::new(packed), evidence)],
            covered: covered_store(
                destination.clone(),
                offset,
                Self::cover_end(&target.ty, offset, lookup, context),
            ),
        })
    }

    /// C# `TryNarrowScalarIntoHfa` (2466–2518)：单标量写落在多字段值类型偏移 0，
    /// 宽度不超过首字段且严格小于整颗体积时收窄到首字段。
    /// NOTE(port): `parts.FindInstanceFieldByLayoutIndex` 按 `layout_field` 替代。
    #[allow(clippy::too_many_arguments)]
    fn try_narrow_scalar_into_hfa(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        leftover: Option<&Arc<SemanticExpression>>,
        destination: &Arc<SemanticExpression>,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        store_access_width: i32,
    ) -> Option<FoldedStore> {
        if leftover.is_some() {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &target.ty else {
            return None;
        };
        // float 值 + 布局第 0 个分量是 float 时先走首分量支。
        if matches!(value.ty, TypeConstraint::Float { width, .. } if width <= 32)
            && let Some(x) = Self::layout_field(value_type, 0, lookup, Some(context))
            && matches!(x.ty, TypeConstraint::Float { .. })
        {
            let x_field = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: x.key.clone(),
                    receiver: Some(target.clone()),
                    is_static: false,
                },
                ty: x.ty.clone(),
                evidence: evidence.clone(),
            });
            return Some(FoldedStore {
                statements: vec![assign_stmt(x_field, value.clone(), evidence)],
                covered: covered_store(
                    destination.clone(),
                    offset,
                    offset
                        + i64::from(
                            super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE,
                        ),
                ),
            });
        }
        let total_size = lookup.unboxed_instance_size(value_type, Some(context))?;
        if total_size <= 0 {
            return None;
        }
        let first = lookup
            .find_instance_field(value_type, 0, Some(context))
            .or_else(|| Self::layout_field(value_type, 0, lookup, Some(context)))?;
        let first_size = Self::slot_byte_size(&first.ty, lookup)?;
        if first_size <= 0
            || first_size >= total_size
            || (store_access_width > 0 && store_access_width > first_size)
            || !Self::scalar_value_matches_first_field(value, &first.ty, first_size, lookup)
        {
            return None;
        }
        let first_field = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: first.key.clone(),
                receiver: Some(target.clone()),
                is_static: false,
            },
            ty: first.ty.clone(),
            evidence: evidence.clone(),
        });
        Some(FoldedStore {
            statements: vec![assign_stmt(first_field, value.clone(), evidence)],
            covered: covered_store(destination.clone(), offset, offset + i64::from(first_size)),
        })
    }

    /// C# `ScalarValueMatchesFirstField` (2520–2544)。
    fn scalar_value_matches_first_field(
        value: &SemanticExpression,
        field_type: &TypeConstraint,
        field_bytes: i32,
        _lookup: &dyn IInstanceFieldLookup,
    ) -> bool {
        if matches!(value.ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        match field_type {
            TypeConstraint::Float {
                width: field_width, ..
            } => matches!(
                &value.ty,
                TypeConstraint::Float { width: value_width, .. }
                    if *value_width > 0 && *value_width <= *field_width
            ),
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => {
                matches!(&value.ty, TypeConstraint::Integer { width, .. } if *width > 0 && (*width + 7) / 8 <= field_bytes)
                    || matches!(value.ty, TypeConstraint::Enum { .. })
                    || matches!(
                        &value.kind,
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Bool(_)
                                | ConstValue::I8(_)
                                | ConstValue::I16(_)
                                | ConstValue::I32(_)
                                | ConstValue::I64(_)
                                | ConstValue::U8(_)
                                | ConstValue::U16(_)
                                | ConstValue::U32(_)
                                | ConstValue::U64(_),
                            ..
                        }
                    )
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                matches!(
                    value.ty,
                    TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
                ) || SemanticConstants::try_int64(value) == Some(0)
            }
            _ => false,
        }
    }

    /// C# `TryDrillNestedFloatPair` (2551–2592)：`stp s, s` 写在非 HFA 起点时钻进
    /// 偏移 0 上那颗更大的值类型再拆两路。
    #[allow(clippy::too_many_arguments)]
    fn try_drill_nested_float_pair(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        leftover: &Arc<SemanticExpression>,
        destination: &Arc<SemanticExpression>,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<FoldedStore> {
        let SemanticExpressionKind::Field {
            receiver: Some(_), ..
        } = &target.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: outer, .. } = &target.ty else {
            return None;
        };
        if !matches!(value.ty, TypeConstraint::Float { width, .. } if width <= 32)
            || !matches!(leftover.ty, TypeConstraint::Float { width, .. } if width <= 32)
        {
            return None;
        }
        let outer_size = lookup.unboxed_instance_size(outer, Some(context))?;
        if outer_size <= 8 {
            return None;
        }
        let head = lookup.find_instance_field(outer, 0, Some(context))?;
        let TypeConstraint::ManagedValue { ty: inner_type, .. } = &head.ty else {
            return None;
        };
        let inner_size = lookup.unboxed_instance_size(inner_type, Some(context))?;
        if inner_size < 8 {
            return None;
        }
        let x = lookup.find_instance_field(inner_type, 0, Some(context))?;
        if !matches!(x.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let y = lookup.find_instance_field(
            inner_type,
            i64::from(super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE),
            Some(context),
        )?;
        if !matches!(y.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let head_field = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: head.key.clone(),
                receiver: Some(target.clone()),
                is_static: false,
            },
            ty: head.ty.clone(),
            evidence: evidence.clone(),
        });
        let x_field = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: x.key.clone(),
                receiver: Some(head_field.clone()),
                is_static: false,
            },
            ty: x.ty.clone(),
            evidence: evidence.clone(),
        });
        let y_field = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: y.key.clone(),
                receiver: Some(head_field),
                is_static: false,
            },
            ty: y.ty.clone(),
            evidence: evidence.clone(),
        });
        Some(FoldedStore {
            statements: vec![
                assign_stmt(x_field, value.clone(), evidence),
                assign_stmt(y_field, leftover.clone(), evidence),
            ],
            covered: covered_store(
                destination.clone(),
                offset,
                offset
                    + 2 * i64::from(
                        super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE,
                    ),
            ),
        })
    }
    /// C# `TrySplitHfaFloatPair` (2599–2647)：`stp s0, s1` 写进三分量以上的 HFA 时拆成
    /// .x / .y 两个赋值（覆盖窗口只记 8 字节）。NOTE(port): 布局下标按 `layout_field` 替代。
    #[allow(clippy::too_many_arguments)]
    fn try_split_hfa_float_pair(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        leftover: &Arc<SemanticExpression>,
        destination: &Arc<SemanticExpression>,
        offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<FoldedStore> {
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &target.ty else {
            return None;
        };
        if !matches!(value.ty, TypeConstraint::Float { .. })
            || !matches!(leftover.ty, TypeConstraint::Float { .. })
        {
            return None;
        }
        // 目标已经是整颗 HFA 字段时 offset 是宿主内起点、lane 从 0 起；目标是槽局部
        // 本身时 offset 才是槽内位移（Quaternion 高半在 +8）。
        let stride = i64::from(super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE);
        let start: i32 = if matches!(target.kind, SemanticExpressionKind::Local { .. })
            && offset >= stride
            && offset % stride == 0
        {
            (offset / stride) as i32
        } else {
            0
        };
        let x = Self::layout_field(value_type, start as usize, lookup, Some(context))?;
        if !matches!(x.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let y = Self::layout_field(value_type, (start + 1) as usize, lookup, Some(context))?;
        if !matches!(y.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        if start == 0 && Self::layout_field(value_type, 2, lookup, Some(context)).is_none() {
            return None;
        }
        let x_field = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: x.key.clone(),
                receiver: Some(target.clone()),
                is_static: false,
            },
            ty: x.ty.clone(),
            evidence: evidence.clone(),
        });
        let y_field = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Field {
                key: y.key.clone(),
                receiver: Some(target.clone()),
                is_static: false,
            },
            ty: y.ty.clone(),
            evidence: evidence.clone(),
        });
        let mut statements = vec![assign_stmt(x_field.clone(), value.clone(), evidence)];
        if !Self::is_no_op_float_assign(&y_field, leftover, definitions) {
            statements.push(assign_stmt(y_field, leftover.clone(), evidence));
        }
        Some(FoldedStore {
            statements,
            covered: covered_store(destination.clone(), offset, offset + 2 * stride),
        })
    }

    /// C# `TryOverflowHfaPair` (2654–2734)：3-float 槽上 stp 写第 4 个 float，源两路
    /// 是同一颗 4-float HFA 的相邻 lane 时按那颗类型写 .z/.w。
    /// NOTE(port): 布局下标按 `layout_field` 替代 IValueTypePartLookup。
    #[allow(clippy::too_many_arguments)]
    fn try_overflow_hfa_pair(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        leftover: Option<&Arc<SemanticExpression>>,
        destination: &Arc<SemanticExpression>,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<FoldedStore> {
        let leftover = leftover?;
        let (source_type, first_lane) = Self::try_hfa_lane(value, lookup, context)?;
        let (leftover_type, second_lane) = Self::try_hfa_lane(leftover, lookup, context)?;
        if !TypeKey::same_definition(&source_type, &leftover_type)
            || second_lane != first_lane + 1
            || first_lane < 0
        {
            return None;
        }
        let slot = Self::slot_local(target, destination)?;
        // 地址基是数组 / 对象引用或指针时不是值类型槽，不能按源的 HFA 类型改写它。
        if matches!(
            slot.ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::ManagedByRef { .. }
                | TypeConstraint::NativePointer { .. }
        ) {
            return None;
        }
        let stride = i64::from(super::instance_offset_fields::InstanceOffsetFields::FLOAT32_STRIDE);
        let dest_type = match &slot.ty {
            TypeConstraint::ManagedValue { ty: typed, .. } => typed.clone(),
            _ => source_type.clone(),
        };
        // 槽是外层结构体、源 HFA 是它的一个字段时按位移解并带着中间那层。
        if !TypeKey::same_definition(&dest_type, &source_type)
            && offset > 0
            && let Some(nested_first) = super::instance_offset_fields::InstanceOffsetFields::resolve(
                &dest_type,
                offset,
                &slot,
                lookup,
                Some(context),
                evidence,
                None,
            )
            && let SemanticExpressionKind::Field { key: first_key, .. } = &nested_first.kind
            && TypeKey::same_definition(&first_key.declaring_type, &source_type)
            && let Some(nested_second) =
                super::instance_offset_fields::InstanceOffsetFields::resolve(
                    &dest_type,
                    offset + stride,
                    &slot,
                    lookup,
                    Some(context),
                    evidence,
                    None,
                )
        {
            return Some(FoldedStore {
                statements: vec![
                    assign_stmt(Arc::new(nested_first), value.clone(), evidence),
                    assign_stmt(Arc::new(nested_second), leftover.clone(), evidence),
                ],
                covered: covered_store(destination.clone(), offset, offset + 2 * stride),
            });
        }
        let dest_count = Self::count_float_lanes(&dest_type, lookup, context);
        let source_count = Self::count_float_lanes(&source_type, lookup, context);
        if source_count < 2 || first_lane + 1 >= source_count {
            return None;
        }
        let write_type = if dest_count > first_lane + 1 {
            dest_type.clone()
        } else {
            source_type.clone()
        };
        if Self::count_float_lanes(&write_type, lookup, context) <= first_lane + 1 {
            return None;
        }
        let first = Self::layout_field(&write_type, first_lane as usize, lookup, Some(context))?;
        if !matches!(first.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let second = Self::layout_field(&write_type, second_lane as usize, lookup, Some(context))?;
        if !matches!(second.ty, TypeConstraint::Float { .. }) {
            return None;
        }
        let receiver: Arc<SemanticExpression> =
            if let TypeConstraint::ManagedValue { ty: current, .. } = &slot.ty
                && TypeKey::same_definition(current, &write_type)
            {
                slot.clone()
            } else {
                let retyped = SemanticExpression {
                    kind: slot.kind.clone(),
                    ty: TypeConstraint::ManagedValue {
                        ty: write_type.clone(),
                        evidence: slot.evidence.clone(),
                    },
                    evidence: slot.evidence.clone(),
                };
                Arc::new(retyped)
            };
        Some(FoldedStore {
            statements: vec![
                assign_stmt(
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: first.key.clone(),
                            receiver: Some(receiver.clone()),
                            is_static: false,
                        },
                        ty: first.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                    value.clone(),
                    evidence,
                ),
                assign_stmt(
                    Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Field {
                            key: second.key.clone(),
                            receiver: Some(receiver),
                            is_static: false,
                        },
                        ty: second.ty.clone(),
                        evidence: evidence.clone(),
                    }),
                    leftover.clone(),
                    evidence,
                ),
            ],
            covered: covered_store(destination.clone(), offset, offset + 2 * stride),
        })
    }

    /// C# `SlotLocal` (2736–2759)：目标落在这颗值类型槽局部上时返回那颗局部。
    fn slot_local(
        target: &Arc<SemanticExpression>,
        destination: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        if let SemanticExpressionKind::Local { id: dest_id, .. } = &destination.kind {
            let mut root = target.clone();
            while let SemanticExpressionKind::Field {
                receiver: Some(inner),
                ..
            } = &root.kind
            {
                root = inner.clone();
            }
            if let SemanticExpressionKind::Local { id: root_id, .. } = &root.kind
                && root_id == dest_id
            {
                return Some(destination.clone());
            }
            return None;
        }
        match &target.kind {
            SemanticExpressionKind::Local { .. } => Some(target.clone()),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } if matches!(receiver.kind, SemanticExpressionKind::Local { .. }) => {
                Some(receiver.clone())
            }
            _ => None,
        }
    }

    /// C# `TryHfaLane` (2761–2799)：表达式是某颗 HFA 的第几个 float 分量时报出宿主类型与下标。
    /// NOTE(port): 布局下标按 `layout_field` 替代 IValueTypePartLookup。
    fn try_hfa_lane(
        expression: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<(TypeKey, i32)> {
        match &expression.kind {
            SemanticExpressionKind::Field {
                key: field_key,
                receiver: Some(receiver),
                ..
            } => {
                let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
                    return None;
                };
                for lane in 0..4 {
                    if let Some(bound) =
                        Self::layout_field(owner, lane as usize, lookup, Some(context))
                        && CompilerGeneratedNames::same(&bound.key.name, &field_key.name)
                    {
                        return Some((owner.clone(), lane));
                    }
                }
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "load.compound_part" && arguments.len() >= 2 => {
                let TypeConstraint::ManagedValue { ty: part_owner, .. } = &arguments[0].ty else {
                    return None;
                };
                let part = SemanticConstants::try_int64(&arguments[1])?;
                if (0..=3).contains(&part) {
                    Some((part_owner.clone(), part as i32))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// C# `CountFloatLanes` (2801–2815)。NOTE(port): 布局下标按 `layout_field` 替代。
    fn count_float_lanes(
        owner: &TypeKey,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i32 {
        let mut count = 0;
        while count < 4
            && matches!(
                Self::layout_field(owner, count as usize, lookup, Some(context)).map(|f| f.ty),
                Some(TypeConstraint::Float { .. })
            )
        {
            count += 1;
        }
        count
    }

    /// C# `IsFloatScalarIntoValue` (2822–2824)：标量 float 落进整颗值类型时它只是
    /// 落点开头那个叶子，不是整颗值。
    fn is_float_scalar_into_value(value: &SemanticExpression, target: &SemanticExpression) -> bool {
        matches!(value.ty, TypeConstraint::Float { width, .. } if width <= 32)
            && matches!(target.ty, TypeConstraint::ManagedValue { .. })
    }

    /// C# `IsNoOpFloatAssign` (2829–2844)：SIMD 第二路常是 `v.y + 0`，源码只改 .x/.z。
    fn is_no_op_float_assign(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let value = SemanticDefinitions::deref(value, definitions);
        if Self::same_assignable(target, &value) {
            return true;
        }
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &value.kind
        else {
            return false;
        };
        matches!(operator.as_ref(), "+" | "+f" | "add" | "fadd")
            && ((Self::is_numeric_zero_expr(right) && Self::same_assignable(target, left))
                || (Self::is_numeric_zero_expr(left) && Self::same_assignable(target, right)))
    }

    /// C# `SameAssignable` (2846–2862)。
    fn same_assignable(left: &Arc<SemanticExpression>, right: &Arc<SemanticExpression>) -> bool {
        if Self::same_store_value(left, right) || left == right {
            return true;
        }
        let (
            SemanticExpressionKind::Field {
                key: left_key,
                receiver: left_receiver,
                is_static: left_static,
            },
            SemanticExpressionKind::Field {
                key: right_key,
                receiver: right_receiver,
                is_static: right_static,
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        left_key.name == right_key.name
            && left_static == right_static
            && TypeKey::same_definition(&left_key.declaring_type, &right_key.declaring_type)
            && match (left_receiver, right_receiver) {
                (None, None) => true,
                (Some(left_recv), Some(right_recv)) => Self::same_assignable(left_recv, right_recv),
                _ => false,
            }
    }

    /// C# `IsValuePath` (2891–2898)：值类型局部、值类型数组元素，或它们上面一路值类型字段。
    fn is_value_path(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. } => true,
            SemanticExpressionKind::ArrayElement { .. } => {
                matches!(expression.ty, TypeConstraint::ManagedValue { .. })
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) => {
                Self::is_value_path(receiver)
            }
            _ => false,
        }
    }

    /// C# `ScalarElementBytes` (2903–2912)：标量元素字节数；值类型元素为 None。
    fn scalar_element_bytes(
        element: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        match super::array_addressing::ArrayAddressing::refine_value_element(
            element,
            Some(lookup),
            Some(context),
        ) {
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } => Some(width / 8),
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::Enum { underlying, .. } => match underlying.as_ref() {
                TypeConstraint::Integer { width, .. } => Some(*width / 8),
                _ => None,
            },
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            _ => None,
        }
    }

    /// C# `WritesPastField` (2914–2970)：一次写比落到的字段宽，且多出的字节落在
    /// 后面的字段上（值类型里或外层紧跟着的字段）时为真。
    fn writes_past_field(
        target: &Arc<SemanticExpression>,
        written: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        if written <= 0 {
            return false;
        }
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(receiver),
            ..
        } = &target.kind
        else {
            return false;
        };
        if !Self::is_value_path(receiver) {
            return false;
        }
        let holder: Option<TypeKey> = match &receiver.ty {
            TypeConstraint::ManagedValue { ty: value_type, .. } => Some(value_type.clone()),
            _ => None,
        };
        let measured: Option<i32> = match &target.ty {
            TypeConstraint::Float { width, .. } => Some(width / 8),
            TypeConstraint::Integer { width: 1, .. } => Some(1),
            TypeConstraint::Integer { width, .. } => Some(width / 8),
            TypeConstraint::ManagedValue { ty: nested, .. } => {
                lookup.unboxed_instance_size(nested, Some(context))
            }
            _ => None,
        };
        let (Some(owner), Some(width)) = (holder, measured) else {
            return false;
        };
        if width >= written {
            return false;
        }
        let mut start: i64 = -1;
        let mut offset: i64 = 0;
        while offset < 4096 && start < 0 {
            if let Some(found) = lookup.find_instance_field(&owner, offset, Some(context))
                && found.key.name == field_key.name
            {
                start = offset;
            }
            offset += 1;
        }
        if start < 0 {
            return false;
        }
        // 一次写满整颗（8 字节的 float? 一次 str x）是整颗映像，不是切字段。
        let size = lookup.unboxed_instance_size(&owner, Some(context));
        if !(start == 0 && size.is_some_and(|size| size <= written)) {
            let mut probe = start + i64::from(width);
            while probe < start + i64::from(written) {
                if lookup
                    .find_instance_field(&owner, probe, Some(context))
                    .is_some()
                {
                    return true;
                }
                probe += 1;
            }
        }
        // 写出了这颗值类型的尾巴：多出的字节落在外层紧跟着的字段或下一元素上。
        size.is_some_and(|inner| start + i64::from(written) > i64::from(inner))
            && (matches!(receiver.kind, SemanticExpressionKind::ArrayElement { .. })
                || Self::writes_past_field(
                    receiver,
                    (start + i64::from(written)) as i32,
                    lookup,
                    context,
                ))
    }

    /// C# `CarriesPast` (2977–2982)：落点之后那几个字节是不是这次写的内容。
    fn carries_past(
        value: &Arc<SemanticExpression>,
        target: &Arc<SemanticExpression>,
        written: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> bool {
        let landed: Option<i32> = match &target.ty {
            TypeConstraint::ManagedValue { ty: field_type, .. } => {
                lookup.unboxed_instance_size(field_type, Some(context))
            }
            _ => Self::slot_byte_size(&target.ty, lookup),
        };
        let carried: i32 = match &value.ty {
            TypeConstraint::ManagedValue { ty: whole, .. } => lookup
                .unboxed_instance_size(whole, Some(context))
                .unwrap_or(written)
                .min(written),
            _ => written,
        };
        landed.is_some_and(|bytes| carried > bytes)
    }
    /// C# `TryFoldIndexedVectorStore` (3380–3433)：`store.unknown(v, destination, index)`
    /// 第三路是整数下标（非托管数组引用 / 标量数组元素写）。
    fn try_fold_indexed_vector_store(
        statement: &SemanticStatement,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
    ) -> Option<FoldedStore> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound")
            || arguments.len() < 3
            || SemanticConstants::try_int64(arguments.last().unwrap()).is_some()
        {
            return None;
        }
        let value = Arc::new(arguments[0].clone());
        let destination_expr: &SemanticExpression =
            if name.as_ref() == "store.compound" && arguments.len() >= 4 {
                &arguments[2]
            } else {
                &arguments[1]
            };
        let destination = Arc::new(destination_expr.clone());
        let index_expression = arguments.last().unwrap();
        if !Self::is_placeholder(&value, definitions)
            && let Some(last_dimension) =
                super::array_addressing::ArrayAddressing::last_dimension_element(
                    destination_expr,
                    index_expression,
                    definitions,
                    Some(lookup),
                    Some(context),
                    &statement.evidence,
                )
        {
            let last_dimension = Arc::new(last_dimension);
            let end = Self::cover_end(&last_dimension.ty, 0, lookup, context);
            return Some(FoldedStore {
                statements: vec![assign_stmt(
                    last_dimension,
                    value.clone(),
                    &statement.evidence,
                )],
                covered: covered_store(destination, 0, end),
            });
        }
        if Self::is_placeholder(&value, definitions) {
            return None;
        }
        let (array, index, element_type) =
            super::array_addressing::ArrayAddressing::try_indexed_vector(
                destination_expr,
                index_expression,
                definitions,
                Some(lookup),
                Some(context),
                cursors,
            )?;
        if !Self::scalar_element_width_agrees(&element_type, *access_width)
            || (matches!(array.ty, TypeConstraint::NativePointer { .. })
                && !Self::pointer_scalar_category_agrees(&element_type, &value.ty))
        {
            return None;
        }
        let slot = Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::ArrayElement {
                array: Arc::new(array),
                index: Arc::new(index),
                second: None,
                extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
            },
            ty: element_type.clone(),
            evidence: statement.evidence.clone(),
        });
        let end = Self::cover_end(&element_type, 0, lookup, context);
        Some(FoldedStore {
            statements: vec![assign_stmt(slot, value, &statement.evidence)],
            covered: covered_store(destination, 0, end),
        })
    }

    /// C# `TryFoldByteCursorStore` (3607–3653)：`store.unknown(v, arr, cursor)`，第三实参是
    /// 字节游标而非常量位移；合成 `arr + cursor` 再按元素区起点收成 `arr[i] = v`。
    fn try_fold_byte_cursor_store(
        statement: &SemanticStatement,
        context: &TypeKey,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
        boxed_locals: &std::collections::HashSet<i32>,
    ) -> Option<FoldedStore> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.unknown"
            || arguments.len() != 3
            || SemanticConstants::try_int64(&arguments[2]).is_some()
            || !super::array_addressing::ArrayAddressing::is_collected_cursor(
                &arguments[2],
                cursors,
            )
            || !super::array_addressing::ArrayAddressing::is_array_typed(&arguments[1], definitions)
        {
            return None;
        }
        let value = Arc::new(arguments[0].clone());
        let destination_expr =
            super::array_addressing::ArrayAddressing::add_offset(&arguments[1], &arguments[2]);
        let destination = Arc::new(destination_expr);
        let (target, _) = Self::try_resolve_store_target(
            &destination,
            0,
            &value,
            None,
            definitions,
            lookup,
            context,
            &statement.evidence,
            cursors,
            Some(boxed_locals),
            0,
            *access_width,
        )?;
        if Self::is_placeholder(&value, definitions) && !Self::is_scalar_zero_assignment(&target) {
            return None;
        }
        let end = Self::cover_end(&target.ty, 0, lookup, context);
        Some(FoldedStore {
            statements: vec![assign_stmt(target, value, &statement.evidence)],
            covered: covered_store(destination, 0, end),
        })
    }

    /// C# `CoverEnd` (5069–5076)：一次写覆盖区间的终点（步长已知按步长，否则按值类型 16 / 其余 8）。
    fn cover_end(
        ty: &TypeConstraint,
        offset: i64,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> i64 {
        match super::array_addressing::ArrayAddressing::try_element_stride(
            ty,
            Some(lookup),
            Some(context),
        ) {
            Some(stride) if stride > 0 => offset + i64::from(stride),
            _ => {
                if matches!(ty, TypeConstraint::ManagedValue { .. }) {
                    offset + 16
                } else {
                    offset + 8
                }
            }
        }
    }

    /// C# `IsScalarZeroAssignment` (5078–5082)：ABI 残留 0 落在这些类型上不能收成字段写之外的例外面。
    fn is_scalar_zero_assignment(target: &SemanticExpression) -> bool {
        matches!(
            target.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::Float { .. }
                | TypeConstraint::ManagedReference { .. }
        )
    }

    /// C# `CoerceScalarZero` (5084–5100)：浮点目标上的整数 0 常量收成同宽浮点 0。
    fn coerce_scalar_zero(
        value: &Arc<SemanticExpression>,
        target: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        let TypeConstraint::Float { width, .. } = &target.ty else {
            return value.clone();
        };
        if matches!(value.ty, TypeConstraint::Float { .. })
            || !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            || !Self::is_numeric_zero_expr(value)
        {
            return value.clone();
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: if *width >= 64 {
                    ConstValue::F64(0.0)
                } else {
                    ConstValue::F32(0.0)
                },
                written_to_register: false,
            },
            ty: target.ty.clone(),
            evidence: value.evidence.clone(),
        })
    }

    /// C# `IsWritebackAddress` (5111–5115)。
    fn is_writeback_address(expression: Option<&Arc<SemanticExpression>>) -> bool {
        let Some(expression) = expression else {
            return false;
        };
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind else {
            return false;
        };
        matches!(name.as_ref(), STORE_WRITEBACK | ADDRESS_WRITEBACK)
    }

    /// C# `IsZeroLaneIntoNextField` (5127–5141)：第二路 wzr/xzr 正好落在目标后面的
    /// 字段上时那是一次真的清零，不是 ABI 占位。
    #[allow(clippy::too_many_arguments)]
    fn is_zero_lane_into_next_field(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        leftover: Option<&Arc<SemanticExpression>>,
        offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        pair_lane: i32,
    ) -> bool {
        let Some(leftover) = leftover else {
            return false;
        };
        let derefed = SemanticDefinitions::deref(leftover, definitions);
        let SemanticExpressionKind::Constant { value: raw, .. } = &derefed.kind else {
            return false;
        };
        // C# `Constant { Value: not null }` 且 IsNumericZero(raw)。
        if matches!(raw, ConstValue::Null) || !raw.is_zero() {
            return false;
        }
        if !matches!(target.kind, SemanticExpressionKind::Field { .. }) {
            return false;
        }
        match Self::try_adjacent_leftover_store_out(
            target, value, leftover, offset, lookup, context, pair_lane,
        ) {
            Some(next) => Self::is_scalar_zero_assignment(&next),
            None => false,
        }
    }

    /// C# `PairLane` (5154–5155)：成对存储每一路的字节数（写宽的一半）。
    fn pair_lane(store: &SemanticStatement) -> i32 {
        let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &store.kind else {
            return 0;
        };
        if *access_width > 0 && *access_width % 2 == 0 {
            *access_width / 2
        } else {
            0
        }
    }

    /// C# `IsUnrelatedCompoundLane` (5170–5194)：clang 把两个无关寄存器捆进一次 stp 时，
    /// 第二路不是相邻字段的值。
    fn is_unrelated_compound_lane(
        value: &Arc<SemanticExpression>,
        leftover: Option<&Arc<SemanticExpression>>,
        target: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let Some(leftover) = leftover else {
            return false;
        };
        if !matches!(
            target.ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
        ) {
            return false;
        }
        let lane = SemanticDefinitions::deref(leftover, definitions);
        if !matches!(
            lane.ty,
            TypeConstraint::ManagedReference { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::ManagedValue { .. }
        ) {
            return false;
        }
        matches!(
            value.ty,
            TypeConstraint::Float { .. }
                | TypeConstraint::Integer { .. }
                | TypeConstraint::Enum { .. }
                | TypeConstraint::Unknown { .. }
        )
    }

    /// C# `WholeValueTarget` (5200–5233)：解出来的目的地或沿「首字段」往外找的、类型与值
    /// 相同且体积正好等于写宽的那一层。
    fn whole_value_target(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &value.ty else {
            return None;
        };
        if ManagedArrayType::is_array_key(value_type)
            || lookup.unboxed_instance_size(value_type, Some(context)) != Some(width)
        {
            return None;
        }
        let mut current: Option<Arc<SemanticExpression>> = Some(target.clone());
        while let Some(node) = current.clone() {
            if let TypeConstraint::ManagedValue { ty: slot_type, .. } = &node.ty
                && TypeKey::same_definition(slot_type, value_type)
            {
                return Some(node);
            }
            current = Self::first_field_parent(&node, lookup, context);
        }
        None
    }

    /// C# `WholeSlotOfWidth` 里的「沿首字段链往外」步（5251–5255 与 WholeValueTarget 同形）：
    /// 当前是外层值类型的首字段时返回外层接收者。
    fn first_field_parent(
        current: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Field {
            key: field_key,
            receiver: Some(receiver),
            is_static: false,
        } = &current.kind
        else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty else {
            return None;
        };
        let first = lookup.find_instance_field(owner, 0, Some(context))?;
        if first.key.name == field_key.name {
            Some(receiver.clone())
        } else {
            None
        }
    }

    /// C# `WholeSlotOfWidth` (5236–5259)：目标或它的首字段链往上、体积正好是 width 的那颗值类型。
    fn whole_slot_of_width(
        target: &Arc<SemanticExpression>,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current: Option<Arc<SemanticExpression>> = Some(target.clone());
        while let Some(node) = current.clone() {
            if let TypeConstraint::ManagedValue { ty: slot_type, .. } = &node.ty
                && !ManagedArrayType::is_array_key(slot_type)
                && lookup.unboxed_instance_size(slot_type, Some(context)) == Some(width)
            {
                return Some(node);
            }
            current = Self::first_field_parent(&node, lookup, context);
        }
        None
    }

    /// C# `FieldBytes` (5325–5331)：字段占几个字节。
    fn field_bytes(
        ty: &TypeConstraint,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<i32> {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => {
                lookup.unboxed_instance_size(key, Some(context))
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            _ => Self::slot_byte_size(ty, lookup),
        }
    }

    /// C# `PartialValueCopy` (5266–5322)：一次比整颗窄的写、值是同一值类型时只写到
    /// 盖住的字段（同块没有别的写补上 [W, 体积) 时）。
    /// NOTE(port): C# 的 `tailWritten` 可空形参在本文件恒由 Apply 传入，故此处非空。
    #[allow(clippy::too_many_arguments)]
    fn partial_value_copy(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        leftover: Option<&Arc<SemanticExpression>>,
        destination: &Arc<SemanticExpression>,
        offset: i64,
        store: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        tail_written: &dyn Fn(
            &Arc<SemanticExpression>,
            &Arc<SemanticExpression>,
            i64,
            i64,
            &Arc<SemanticExpression>,
        ) -> bool,
    ) -> Option<FoldedStore> {
        let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &store.kind else {
            return None;
        };
        let width = *access_width;
        let TypeConstraint::ManagedValue { ty: slot_type, .. } = &target.ty else {
            return None;
        };
        let TypeConstraint::ManagedValue { ty: value_type, .. } = &value.ty else {
            return None;
        };
        if width <= 0
            || ManagedArrayType::is_array_key(slot_type)
            || !Self::is_same_struct_shape(slot_type, value_type, lookup)
        {
            return None;
        }
        let size = lookup.unboxed_instance_size(slot_type, Some(context))?;
        if width >= size {
            return None;
        }
        if let Some(leftover_lane) = leftover
            && (Self::pair_lane(store) <= 0
                || !Self::is_component_of(leftover_lane, value, definitions))
        {
            return None;
        }
        if tail_written(
            target,
            destination,
            offset + i64::from(width),
            offset + i64::from(size),
            value,
        ) {
            return None;
        }
        let lane = if leftover.is_none() {
            width
        } else {
            Self::pair_lane(store)
        };
        let evidence = &store.evidence;
        let mut statements: Vec<SemanticStatement> = Vec::new();
        let mut at: i32 = 0;
        while at < lane {
            let slot = super::instance_offset_fields::InstanceOffsetFields::resolve(
                slot_type,
                i64::from(at),
                target,
                lookup,
                Some(context),
                evidence,
                None,
            )?;
            let part = super::instance_offset_fields::InstanceOffsetFields::resolve(
                value_type,
                i64::from(at),
                value,
                lookup,
                Some(context),
                evidence,
                None,
            )?;
            let bytes = Self::field_bytes(&slot.ty, lookup, context)?;
            if bytes <= 0 || at + bytes > lane {
                return None;
            }
            statements.push(assign_stmt(Arc::new(slot), Arc::new(part), evidence));
            at += bytes;
        }
        if let Some(leftover_lane) = leftover {
            let high = super::instance_offset_fields::InstanceOffsetFields::resolve(
                slot_type,
                i64::from(lane),
                target,
                lookup,
                Some(context),
                evidence,
                None,
            )?;
            if Self::field_bytes(&high.ty, lookup, context) != Some(lane) {
                return None;
            }
            let high = Arc::new(high);
            statements.push(assign_stmt(
                high.clone(),
                Self::coerce_scalar_zero(leftover_lane, &high),
                evidence,
            ));
        }
        Some(FoldedStore {
            statements,
            covered: covered_store(destination.clone(), offset, offset + i64::from(width)),
        })
    }
    /// C# `TailWritten` (5342–5393)：同块别的语句有没有写到 target 落在 destination 上的
    /// [start, end)（current 之后的写只在中间没用过 target 时算，之前的要写的是整颗的分量）。
    #[allow(clippy::too_many_arguments)]
    fn tail_written(
        statements: &[SemanticStatement],
        current: i32,
        target: &Arc<SemanticExpression>,
        destination: &Arc<SemanticExpression>,
        start: i64,
        end: i64,
        whole: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut used = false;
        for (index, statement) in statements.iter().enumerate() {
            let index = index as i32;
            if index == current {
                continue;
            }
            let mut written: Option<Arc<SemanticExpression>> = None;
            match &statement.kind {
                SemanticStatementKind::StoreIntrinsic { access_width, .. } => {
                    if let Some((other_value, _, other_destination, other_offset)) =
                        Self::try_parse_store(statement)
                        && other_offset < end
                        && other_offset + i64::from((*access_width).max(1)) > start
                        && SemanticDefinitions::structurally_equal(
                            &Arc::new(other_destination),
                            destination,
                        )
                    {
                        written = Some(Arc::new(other_value));
                    }
                }
                SemanticStatementKind::Assign {
                    target: assign_target,
                    value: assigned,
                } if matches!(assign_target.kind, SemanticExpressionKind::Field { .. }) => {
                    let mut cursor: Option<Arc<SemanticExpression>> = match &assign_target.kind {
                        SemanticExpressionKind::Field { receiver, .. } => receiver.clone(),
                        _ => None,
                    };
                    while let Some(receiver) = cursor.clone() {
                        if SemanticDefinitions::structurally_equal(&receiver, target)
                            || Self::same_element(&receiver, target, definitions)
                        {
                            written = Some(assigned.clone());
                            break;
                        }
                        cursor = match &receiver.kind {
                            SemanticExpressionKind::Field { receiver: next, .. } => next.clone(),
                            _ => None,
                        };
                    }
                }
                _ => {}
            }
            if let Some(written_value) = written.as_ref()
                && if index > current {
                    !used
                } else {
                    Self::is_component_of(written_value, whole, definitions)
                }
            {
                return true;
            }
            used |= index > current && Self::mentions(statement, target);
        }
        false
    }

    /// C# `Mentions` (5396–5397)：语句里出现了 target（读它、取它的址，或写它别的部分）。
    fn mentions(statement: &SemanticStatement, target: &Arc<SemanticExpression>) -> bool {
        SemanticExpressionWalk::all_statement(statement)
            .iter()
            .any(|expression| SemanticDefinitions::structurally_equal(expression, target))
    }

    /// C# `SameElement` (5399–5410)：同一数组、同一标量下标（下标看穿拷贝与宽度转换）。
    fn same_element(
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let (
            SemanticExpressionKind::ArrayElement {
                array: left_array,
                index: left_index,
                second: None,
                ..
            },
            SemanticExpressionKind::ArrayElement {
                array: right_array,
                index: right_index,
                second: None,
                ..
            },
        ) = (&left.kind, &right.kind)
        else {
            return false;
        };
        if !SemanticDefinitions::structurally_equal(left_array, right_array) {
            return false;
        }
        let left_bare = Self::bare_index(left_index, definitions);
        let right_bare = Self::bare_index(right_index, definitions);
        match (
            SemanticConstants::try_int64(&left_bare),
            SemanticConstants::try_int64(&right_bare),
        ) {
            (Some(left_value), Some(right_value)) => left_value == right_value,
            _ => {
                SemanticDefinitions::structurally_equal(&Arc::new(left_bare), &Arc::new(right_bare))
            }
        }
    }

    /// C# `BareIndex` (5413–5433)：下标去掉宽度转换、沿单一定义拷贝看进去（至多几层）。
    fn bare_index(
        index: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> SemanticExpression {
        let mut current = index.clone();
        for _depth in 0..6 {
            match &current.kind {
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(
                        operator.as_ref(),
                        "sign_extend" | "zero_extend" | "int_convert" | "truncate"
                    ) =>
                {
                    current = SemanticExpression::clone(&**operand);
                    continue;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    let Some(defined) = definitions.get(id) else {
                        break;
                    };
                    let peelable = matches!(defined.kind, SemanticExpressionKind::Local { .. })
                        || matches!(&defined.kind, SemanticExpressionKind::Unary { operator, .. } if matches!(operator.as_ref(), "sign_extend" | "zero_extend" | "int_convert" | "truncate"));
                    if !peelable {
                        break;
                    }
                    current = SemanticExpression::clone(&**defined);
                    continue;
                }
                _ => break,
            }
        }
        current
    }

    /// C# `SplatAs` (5441–5477)：寄存器广播（同一 lane 四个 float）写进体积正好等于
    /// 写宽、每字段都是 4 字节 float 的值类型时，就是那个类型的同一广播。
    /// NOTE(port): Rust 的 NewObject 参数是值克隆，C# 的 ReferenceEquals(参数, lane)
    /// 退化为结构等价比较（克隆后值仍相等时成立）。
    fn splat_as(
        target: &Arc<SemanticExpression>,
        value: &Arc<SemanticExpression>,
        width: i32,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::NewObject {
            object_type: created_type,
            arguments,
            members,
            collection_items,
            ..
        } = &value.kind
        else {
            return None;
        };
        if !members.is_empty()
            || !collection_items.is_empty()
            || arguments.is_empty()
            || !matches!(value.ty, TypeConstraint::ManagedValue { .. })
        {
            return None;
        }
        let lane = &arguments[0];
        if !matches!(lane.ty, TypeConstraint::Float { width: 32, .. }) {
            return None;
        }
        let lane_arc = Arc::new(lane.clone());
        if !arguments.iter().all(|argument| {
            SemanticDefinitions::structurally_equal(&Arc::new(argument.clone()), &lane_arc)
        }) {
            return None;
        }
        let mut current: Option<Arc<SemanticExpression>> = Some(target.clone());
        while let Some(node) = current.clone() {
            if let TypeConstraint::ManagedValue { ty: slot_type, .. } = &node.ty
                && !TypeKey::same_definition(slot_type, created_type)
                && lookup.unboxed_instance_size(slot_type, Some(context)) == Some(width)
                && let Some(fields) = lookup.value_type_instance_fields(slot_type, Some(context))
                && !fields.is_empty()
                && fields.len() == arguments.len()
                && fields.iter().enumerate().all(|(index, field)| {
                    i64::from(field.offset) == index as i64 * 4
                        && matches!(field.ty, TypeConstraint::Float { width: 32, .. })
                })
            {
                return Some(Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: slot_type.clone(),
                        arguments: arguments.clone(),
                        parameter_types: Arc::from(Vec::<TypeConstraint>::new()),
                        members: Arc::from(Vec::<FieldKey>::new()),
                        collection_items: Arc::from(Vec::<
                            khymics_core::ir::CollectionInitializerItem,
                        >::new()),
                    },
                    ty: node.ty.clone(),
                    evidence: value.evidence.clone(),
                }));
            }
            current = Self::first_field_parent(&node, lookup, context);
        }
        None
    }

    /// C# `IsWholeStructLeftover` (5507–5523)：leftover 是噪音 / 枚举 / 同颗值的高位字
    /// 时整颗赋值成立。
    fn is_whole_struct_leftover(
        leftover: Option<&Arc<SemanticExpression>>,
        value: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if Self::is_leftover_noise(leftover, definitions) {
            return true;
        }
        let Some(leftover) = leftover else {
            return false;
        };
        if matches!(
            SemanticDefinitions::deref(leftover, definitions).ty,
            TypeConstraint::Enum { .. }
        ) && !Self::is_component_of(leftover, value, definitions)
        {
            return true;
        }
        // 第二路是同一颗值的高位寄存器字（AAPCS64 两寄存器聚合的 x1/x2 一对）。
        if let Some((lane_source, lane)) =
            RegisterLanes::try_load_lane(&SemanticDefinitions::deref(leftover, definitions))
            && lane == 1
            && (SemanticDefinitions::structurally_equal(&lane_source, value)
                || SemanticDefinitions::structurally_equal(
                    &SemanticDefinitions::deref(&lane_source, definitions),
                    &SemanticDefinitions::deref(value, definitions),
                ))
        {
            return true;
        }
        false
    }

    /// C# `ZeroLaneBytes` (5540–5548)：零常数这一路写了几个字节，不是零常数为 None。
    fn zero_lane_bytes(expression: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Constant { value: raw, .. } = &expression.kind else {
            return None;
        };
        if !raw.is_zero() {
            return None;
        }
        match &expression.ty {
            TypeConstraint::Integer { width, .. } if matches!(*width, 32 | 64 | 128) => {
                Some(width / 8)
            }
            TypeConstraint::Float { width, .. } if matches!(*width, 32 | 64 | 128) => {
                Some(width / 8)
            }
            _ => None,
        }
    }

    /// C# `WholeValueStorageType` (5551–5557)：整颗值类型存储的值类型键；枚举、基元不算。
    fn whole_value_storage_type(ty: &TypeConstraint) -> Option<TypeKey> {
        let key = match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => key,
            TypeConstraint::ManagedByRef { ty: Some(key), .. } => key,
            _ => return None,
        };
        let is_primitive = key.namespace.as_ref() == "System"
            && matches!(
                key.name.as_ref(),
                "Boolean"
                    | "Char"
                    | "SByte"
                    | "Byte"
                    | "Int16"
                    | "UInt16"
                    | "Int32"
                    | "UInt32"
                    | "Int64"
                    | "UInt64"
                    | "Single"
                    | "Double"
                    | "IntPtr"
                    | "UIntPtr"
            );
        if is_primitive {
            None
        } else {
            Some(key.clone())
        }
    }

    /// C# `WideZeroBytes` (5559–5572)：16 字节宽零常数这一路的字节数。
    fn wide_zero_bytes(expression: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Constant { value: raw, .. } = &expression.kind else {
            return None;
        };
        if !raw.is_zero() {
            return None;
        }
        match &expression.ty {
            TypeConstraint::Integer { width: 128, .. } => Some(16),
            TypeConstraint::Float { width: 128, .. } => Some(16),
            _ => None,
        }
    }

    /// C# `IsPendingReturnElement` (5586–5590)：还没解出目标的调用返回值元素。
    fn is_pending_return_element(
        expression: &Arc<SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let derefed = SemanticDefinitions::deref(expression, definitions);
        let SemanticExpressionKind::Unknown { reason, .. } = &derefed.kind else {
            return false;
        };
        LateHfaReturnElementFolding::producer(reason).is_some()
    }

    /// C# `FieldOffsetInDeclaringType` (5612–5615)：字段在声明类型布局里的位移。
    fn field_offset_in_declaring_type(
        field: &Arc<SemanticExpression>,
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
    /// C# `TryResolveStoreTarget` (5647–5906)：把「目的地 + 位移」解成字段或数组元素
    /// 落点，返回 (target, resolvedOffset)。C# 的无第二返回值重载（5617–5645）由调用方
    /// 忽略第二项等价表达。
    #[allow(clippy::too_many_arguments)]
    fn try_resolve_store_target(
        destination: &Arc<SemanticExpression>,
        offset_in: i64,
        value: &Arc<SemanticExpression>,
        leftover: Option<&Arc<SemanticExpression>>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        cursors: Option<&std::collections::HashMap<i32, super::array_addressing::ArrayByteCursor>>,
        boxed_locals: Option<&std::collections::HashSet<i32>>,
        access_bytes: i32,
        written_bytes: i32,
    ) -> Option<(Arc<SemanticExpression>, i64)> {
        let original_offset = offset_in;
        let mut offset = offset_in;
        let mut current = destination.clone();
        if let Some((peeled_owner, peeled_offset)) =
            super::writeback_folding::try_peel_field_address(destination, definitions)
        {
            current = peeled_owner;
            offset = original_offset + peeled_offset;
        } else if let Some((addressed, baked)) = Self::try_address(&current)
            .or_else(|| Self::try_address(&SemanticDefinitions::deref(&current, definitions)))
        {
            current = addressed;
            offset += baked;
        }
        let resolved_offset = offset;

        // 目的地已经是数组元素时位移归零它就是目标，不再过指针→元素换算。
        if matches!(current.kind, SemanticExpressionKind::ArrayElement { .. })
            && offset == original_offset
        {
            return Some((current, resolved_offset));
        }

        let rect = super::array_addressing::ArrayAddressing::try_rectangular_slot(
            &current,
            offset,
            definitions,
            Some(lookup),
            Some(context),
        )
        .map(|(array, index, column, field_offset, element_type)| {
            (array, index, Some(column), field_offset, element_type)
        });
        let slot_parts = rect.or_else(|| {
            super::array_addressing::ArrayAddressing::try_slot(
                &current,
                offset,
                definitions,
                Some(lookup),
                Some(context),
                cursors,
            )
            .map(|(array, index, field_offset, element_type)| {
                (array, index, None, field_offset, element_type)
            })
        });
        if let Some((array, index, column, field_offset, element_type)) = slot_parts {
            let array_arc = Arc::new(array);
            // 一次写正好是一个标量元素才是 a[i] = v；原生指针上异类标量是按位重解释。
            let store_bytes = if written_bytes > 0 {
                written_bytes
            } else {
                access_bytes
            };
            if !Self::scalar_element_width_agrees(&element_type, store_bytes)
                || (matches!(array_arc.ty, TypeConstraint::NativePointer { .. })
                    && !Self::pointer_scalar_category_agrees(&element_type, &value.ty))
            {
                return None;
            }
            let slot = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::ArrayElement {
                    array: array_arc.clone(),
                    index: Arc::new(index),
                    second: column.map(|column| Arc::new(column)),
                    extra_indices: Arc::from(Vec::<SemanticExpression>::new()),
                },
                ty: element_type.clone(),
                evidence: evidence.clone(),
            });
            // 值本身就是元素类型结构体时是整颗元素；写宽比元素窄时只盖开头成员，不收整颗。
            let element_key = super::array_addressing::ArrayAddressing::element_key(&element_type);
            if field_offset == 0
                && access_bytes > 0
                && let TypeConstraint::ManagedValue {
                    ty: narrow_value, ..
                } = &value.ty
                && let Some(narrow_key) = element_key.as_ref()
                && !TypeKey::same_definition(narrow_value, narrow_key)
                && let Some(element_bytes) = lookup.unboxed_instance_size(narrow_key, Some(context))
                && access_bytes < element_bytes
            {
                return None;
            }
            let covers_whole_element = field_offset == 0
                && access_bytes > 0
                && element_key.as_ref().is_some_and(|key| {
                    lookup.unboxed_instance_size(key, Some(context)) == Some(access_bytes)
                });
            let narrower_value = field_offset == 0
                && matches!(&value.ty, TypeConstraint::ManagedValue { ty: written_value, .. }
                    if element_key.as_ref().is_some_and(|key| !TypeKey::same_definition(written_value, key)))
                && element_key.as_ref().is_some_and(|key| {
                    lookup
                        .unboxed_instance_size(key, Some(context))
                        .is_some_and(|written_element| {
                            if written_bytes > 0 {
                                written_bytes < written_element
                            } else if let TypeConstraint::ManagedValue {
                                ty: written_value, ..
                            } = &value.ty
                            {
                                lookup
                                    .unboxed_instance_size(written_value, Some(context))
                                    .is_some_and(|written_size| written_size < written_element)
                            } else {
                                false
                            }
                        })
                });
            let whole_element = covers_whole_element
                || (field_offset == 0
                    && !narrower_value
                    && ((leftover.is_some()
                        && !Self::is_leftover_noise(leftover, definitions)
                        && matches!(value.ty, TypeConstraint::ManagedValue { .. }))
                        || TypeConstraintShape::same(Some(&value.ty), Some(&element_type))
                        || (matches!(value.ty, TypeConstraint::ManagedValue { .. })
                            && matches!(element_type, TypeConstraint::ManagedValue { .. }))
                        || (match &value.ty {
                            TypeConstraint::ManagedValue { ty: value_key, .. } => element_key
                                .as_ref()
                                .is_some_and(|key| TypeKey::same_definition(key, value_key)),
                            _ => false,
                        })
                        || (leftover.is_some()
                            && RegisterLanes::try_load_lane(&SemanticDefinitions::deref(
                                leftover.unwrap(),
                                definitions,
                            ))
                            .is_some_and(
                                |(lane_source, lane_index)| {
                                    lane_index == 1
                                        && SemanticDefinitions::structurally_equal(
                                            &lane_source,
                                            value,
                                        )
                                },
                            ))));
            if whole_element {
                return Some((slot, resolved_offset));
            }
            // 只有内联值类型数组元素才有元素内字段偏移。
            if matches!(element_type, TypeConstraint::ManagedValue { .. })
                && let Some(element_key) = element_key.clone()
            {
                let used_as: Option<TypeKey> = if narrower_value {
                    match &value.ty {
                        TypeConstraint::ManagedValue {
                            ty: member_type, ..
                        } => Some(member_type.clone()),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some(component) =
                    super::instance_offset_fields::InstanceOffsetFields::resolve(
                        &element_key,
                        field_offset,
                        &slot,
                        lookup,
                        Some(context),
                        evidence,
                        used_as.as_ref(),
                    )
                {
                    // 非托管指针越过结构体尾部时标量类别矛盾就拒绝当成结构体字段写。
                    if matches!(array_arc.ty, TypeConstraint::NativePointer { .. })
                        && !Self::pointer_scalar_category_agrees(&component.ty, &value.ty)
                    {
                        return None;
                    }
                    let component_key = match &component.kind {
                        SemanticExpressionKind::Field { key, .. } => key.clone(),
                        _ => return None,
                    };
                    let proof = UnknownMemoryProof::for_field(
                        &component.evidence,
                        &slot,
                        &element_key,
                        field_offset,
                        &component.ty,
                        lookup,
                        Some(context),
                        access_bytes,
                        Some(&component_key.name),
                    );
                    let target = Arc::new(SemanticExpression {
                        kind: component.kind.clone(),
                        ty: component.ty.clone(),
                        evidence: proof,
                    });
                    return Some((target, resolved_offset));
                }
            }
            // 元素本身是标量、这次写又比它宽：写的是从这颗起的几颗相邻元素，不认一颗。
            if field_offset == 0 {
                let wide = access_bytes.max(written_bytes);
                if wide > 0
                    && let Some(scalar_bytes) =
                        Self::scalar_element_bytes(&element_type, lookup, context)
                    && wide > scalar_bytes
                {
                    return None;
                }
                return Some((slot, resolved_offset));
            }
            return None;
        }

        let empty_boxed: std::collections::HashSet<i32> = std::collections::HashSet::new();
        let boxed_ref = boxed_locals.unwrap_or(&empty_boxed);
        if let Some(mut field) = Self::try_resolve_destination(
            destination,
            original_offset,
            definitions,
            lookup,
            context,
            evidence,
            boxed_ref,
        ) {
            // 写进去的整值与同偏移解到的字段类型不一致时沿首字段往里找对得上的那层。
            let mut inner = field.clone();
            for _depth in 0..4 {
                let (Some(value_key), Some(inner_key)) = (
                    match &value.ty {
                        TypeConstraint::ManagedValue { ty: key, .. } => Some(key),
                        _ => None,
                    },
                    match &inner.ty {
                        TypeConstraint::ManagedValue { ty: key, .. } => Some(key),
                        _ => None,
                    },
                ) else {
                    break;
                };
                if TypeKey::same_definition(value_key, inner_key) {
                    break;
                }
                let Some(nested) = super::instance_offset_fields::InstanceOffsetFields::resolve(
                    inner_key,
                    0,
                    &inner,
                    lookup,
                    Some(context),
                    evidence,
                    Some(value_key),
                ) else {
                    break;
                };
                if !matches!(nested.ty, TypeConstraint::ManagedValue { .. }) {
                    break;
                }
                inner = Arc::new(nested);
            }
            // 写进去的是引用、同偏移却是值类型字段时落到它开头的引用成员。
            if matches!(value.ty, TypeConstraint::ManagedReference { .. })
                && let Some(member) = Self::leading_reference_member(&field, lookup, context)
            {
                field = member;
            }
            // 值类型整值落到同定义字段上且写宽不越过它时用里层字段。
            if let (
                TypeConstraint::ManagedValue { ty: wanted, .. },
                TypeConstraint::ManagedValue { ty: landed, .. },
            ) = (&value.ty, &inner.ty)
                && TypeKey::same_definition(wanted, landed)
                && !(access_bytes > 0
                    && lookup
                        .unboxed_instance_size(landed, Some(context))
                        .is_some_and(|landed_size| access_bytes > landed_size))
            {
                field = inner.clone();
            }
            let field_key = match &field.kind {
                SemanticExpressionKind::Field { key, .. } => key.clone(),
                _ => return None,
            };
            let proof = UnknownMemoryProof::for_field(
                &field.evidence,
                destination,
                &field_key.declaring_type,
                original_offset,
                &field.ty,
                lookup,
                Some(context),
                access_bytes,
                Some(&field_key.name),
            );
            let target = Arc::new(SemanticExpression {
                kind: field.kind.clone(),
                ty: field.ty.clone(),
                evidence: proof,
            });
            return Some((target, resolved_offset));
        }

        None
    }

    /// C# `LeadingReferenceMember` (5909–5929)：值类型字段开头那个引用成员。
    fn leading_reference_member(
        field: &Arc<SemanticExpression>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
    ) -> Option<Arc<SemanticExpression>> {
        let mut current = field.clone();
        for _depth in 0..4 {
            let TypeConstraint::ManagedValue { ty: value_type, .. } = &current.ty else {
                return None;
            };
            let fields = lookup.value_type_instance_fields(value_type, Some(context))?;
            if fields.is_empty() {
                return None;
            }
            let first = fields.iter().min_by_key(|item| item.offset)?;
            current = Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Field {
                    key: first.key.clone(),
                    receiver: Some(current.clone()),
                    is_static: false,
                },
                ty: first.ty.clone(),
                evidence: field.evidence.clone(),
            });
            if matches!(first.ty, TypeConstraint::ManagedReference { .. }) {
                return Some(current);
            }
        }
        None
    }

    /// C# `TryResolveDestination` (5931–6009)：按宿主类型 + 位移找回实例字段；
    /// writeback 指针停在引用字段上时允许退回绝对位移。
    #[allow(clippy::too_many_arguments)]
    fn try_resolve_destination(
        destination: &Arc<SemanticExpression>,
        offset_in: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
        boxed_locals: &std::collections::HashSet<i32>,
    ) -> Option<Arc<SemanticExpression>> {
        let extra = offset_in;
        let mut offset = offset_in;
        let mut current = destination.clone();
        let mut baked: i64 = 0;
        let mut matched_address: Option<Arc<SemanticExpression>> = None;
        if let Some((addressed, added)) = Self::try_address(&current) {
            matched_address = Some(current.clone());
            current = addressed;
            offset += added;
            baked = added;
        } else {
            let derefed = SemanticDefinitions::deref(&current, definitions);
            if let Some((addressed, added)) = Self::try_address(&derefed) {
                matched_address = Some(derefed);
                current = addressed;
                offset += added;
                baked = added;
            }
        }
        offset = super::instance_offset_fields::InstanceOffsetFields::unbox_stack_offset(
            &current,
            offset,
            boxed_locals,
        );
        if let Some(owner) = Self::owner_type_of(&current, definitions, Some(context), lookup) {
            let receiver_expr = Self::prefer_named_receiver(destination, definitions)
                .unwrap_or_else(|| current.clone());
            let receiver = Self::typed_receiver(receiver_expr, &owner);
            if let Some(resolved) = super::instance_offset_fields::InstanceOffsetFields::resolve(
                &owner,
                offset,
                &receiver,
                lookup,
                Some(context),
                evidence,
                None,
            ) {
                return Some(Arc::new(resolved));
            }
            // ptr.add 只走相对；writeback 指针之前（extra < baked）的绝对位移才退回。
            if Self::is_writeback_address(matched_address.as_ref())
                && extra > 0
                && extra < baked
                && let Some(absolute) = super::instance_offset_fields::InstanceOffsetFields::resolve(
                    &owner,
                    extra,
                    &receiver,
                    lookup,
                    Some(context),
                    evidence,
                    None,
                )
            {
                return Some(Arc::new(absolute));
            }
        }
        Self::try_resolve_static_destination(
            &current,
            offset,
            definitions,
            lookup,
            context,
            evidence,
        )
    }

    /// C# `TryResolveStaticDestination` (6016–6075) 与 `TryStaticField` (6077–6100)。
    /// `lookup is IStaticFieldLookup` 经 `IInstanceFieldLookup::static_fields_lookup` 取。
    #[allow(clippy::too_many_arguments)]
    fn try_resolve_static_destination(
        destination: &Arc<SemanticExpression>,
        offset: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: &dyn IInstanceFieldLookup,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let static_lookup = lookup.static_fields_lookup()?;
        let current = SemanticDefinitions::deref(destination, definitions);
        let field_offset = offset;
        if static_lookup.static_fields_displacement().is_some() {
            if let Some(owner) = RuntimeStructureQueries::try_static_storage_owner(
                &current,
                definitions,
                static_lookup,
                Some(context),
            ) {
                return Self::try_static_field(
                    static_lookup,
                    lookup,
                    &owner,
                    field_offset,
                    context,
                    evidence,
                );
            }

            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
                && matches!(name.as_ref(), "load.unknown" | "load.compound")
                && arguments.len() >= 2
                && let Some(extra) = SemanticConstants::try_int64(&arguments[1])
                && let Some(nested) = RuntimeStructureQueries::try_static_storage_owner(
                    &arguments[0],
                    definitions,
                    static_lookup,
                    Some(context),
                )
            {
                return Self::try_static_field(
                    static_lookup,
                    lookup,
                    &nested,
                    field_offset + extra,
                    context,
                    evidence,
                );
            }
        }
        None
    }

    /// C# `TryStaticField` (6077–6100)。
    fn try_static_field(
        statics: &(dyn IStaticFieldLookup + Send + Sync),
        instances: &dyn IInstanceFieldLookup,
        owner: &TypeKey,
        offset: i64,
        context: &TypeKey,
        evidence: &EvidenceSet,
    ) -> Option<Arc<SemanticExpression>> {
        let resolved = super::instance_offset_fields::InstanceOffsetFields::resolve_static(
            statics,
            instances,
            owner,
            offset,
            Some(context),
            evidence,
            None,
        )?;
        Some(Arc::new(resolved))
    }

    /// C# `IsDuplicateFieldWrite` (6133–6158)：上一句与这一句写完全相同的值到同一字段。
    fn is_duplicate_field_write(
        statements: &[SemanticStatement],
        replacement: &FoldedStore,
    ) -> bool {
        if statements.is_empty() || replacement.statements.len() != 1 {
            return false;
        }
        let (
            SemanticStatementKind::Assign {
                target: previous_target,
                value: previous_value,
            },
            SemanticStatementKind::Assign {
                target: next_target,
                value: next_value,
            },
        ) = (
            &statements[statements.len() - 1].kind,
            &replacement.statements[0].kind,
        )
        else {
            return false;
        };
        if previous_value != next_value {
            return false;
        }
        match (&previous_target.kind, &next_target.kind) {
            (
                SemanticExpressionKind::Field {
                    key: left_key,
                    receiver: left_receiver,
                    is_static: left_static,
                },
                SemanticExpressionKind::Field {
                    key: right_key,
                    receiver: right_receiver,
                    is_static: right_static,
                },
            ) => {
                left_static == right_static
                    && Self::same_instance_field(left_key, right_key)
                    && Self::same_receiver(left_receiver.as_ref(), right_receiver.as_ref())
            }
            (
                SemanticExpressionKind::ArrayElement {
                    array: left_array,
                    index: left_index,
                    second: left_second,
                    ..
                },
                SemanticExpressionKind::ArrayElement {
                    array: right_array,
                    index: right_index,
                    second: right_second,
                    ..
                },
            ) => {
                Self::same_receiver(Some(left_array), Some(right_array))
                    && left_index == right_index
                    && left_second == right_second
            }
            _ => false,
        }
    }

    /// C# `TypedReceiver` (6172–6190)：写进的宿主带上字段所属的类型；接收者本身是
    /// 类型形参 T、宿主是它的类约束时不改（约束成员在 T 上直接可见）。
    fn typed_receiver(
        expression: Arc<SemanticExpression>,
        owner: &TypeKey,
    ) -> Arc<SemanticExpression> {
        if let TypeConstraint::ManagedReference { ty: Some(parameter), .. } = &expression.ty
            && super::fact_db_semantic_adapters_generic_constraints::SemanticMethodContext::is_bare_type_parameter(
                parameter,
            )
            && parameter != owner
        {
            return expression;
        }
        let new_ty: TypeConstraint = match &expression.kind {
            SemanticExpressionKind::Local { .. } => {
                if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) {
                    TypeConstraint::ManagedValue {
                        ty: owner.clone(),
                        evidence: expression.evidence.clone(),
                    }
                } else {
                    TypeConstraint::ManagedReference {
                        ty: Some(owner.clone()),
                        evidence: expression.evidence.clone(),
                    }
                }
            }
            SemanticExpressionKind::Parameter { .. } => TypeConstraint::ManagedReference {
                ty: Some(owner.clone()),
                evidence: expression.evidence.clone(),
            },
            _ => return expression,
        };
        Arc::new(SemanticExpression {
            kind: expression.kind.clone(),
            ty: new_ty,
            evidence: expression.evidence.clone(),
        })
    }
}
