//! Port of `Khymics.Decompiler/Semantics/StackSlotForwarding.cs` (8352 lines).
//!
//! NOTE(port): body deferred — see module-level `apply` note. Public API surface
//! (result type + `Apply` signature) is ported faithfully from the C#; the heavy
//! folding logic lands once foundation (Wave 0) + cross-family helpers are wired
//! by the lead. Deferred public members in the C# original: StackSlotForwardingResult, OwnFrameReadFloors, ContainsKey, Occupies, Covered, OnlyPlaceholderWrites, TryGetValue, StoredAway, Blocks.

use std::cell::RefCell;
use std::sync::Arc;

use std::collections::{HashMap, HashSet};

use indexmap::IndexMap;

use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use crate::analysis::origins::origin_scope::OriginScope;
use crate::analysis::specialization::runtime_specializer::operation_match_key;

use super::float_to_int_sentinel::FloatToIntSentinel;
use super::frame_byte_intervals::FrameByteIntervals;
use super::frame_copy_propagation::FrameCopyPropagation;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::indirect_result_abi::IndirectResultAbi;
use super::origin_frame_nodes::OriginFrameNodes;
use super::origin_semantic_frame::OriginSemanticFrame;
use super::semantic_cfg::SemanticCfg;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_resolvers::IInstanceFieldLookup;
use super::semantic_value_stability::StatementWrites;
use super::stack_slot_forwarding_frame_addresses::{
    LinearFrameAddresses, disabled_linear_frame_allocation,
};
use super::stack_slot_forwarding_stability::{SpillStability, disabled_spill_value_stability};
use super::storage_regions::StorageRegion;
use super::wide_access_evidence::WideAccessEvidence;
/// C# `record StackSlotForwardingResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct StackSlotForwardingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct StackSlotForwarding;

thread_local! {
    /// `LinearFrameAddresses` 按定义表地址缓存的实例：构造它要克隆整张定义表，
    /// 而 `IsFrameAllocation` 原本每次调用都新建一份（每个局部一次 → O(n²)）。
    static LINEAR_FRAME_ADDRESS_CACHE:
        RefCell<HashMap<usize, std::rc::Rc<LinearFrameAddresses>>> =
        RefCell::new(HashMap::new());
}

/// unique 槽在某个程序点上，沿来路最后一次落在它上面的写是什么。C# `UniqueReach` (StackSlotForwarding.cs:3722)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniqueReach {
    /// 来路上没人写过。
    Untouched = 0,
    /// 最后一次写就是 unique 写。
    Unique = 1,
    /// 某条来路上最后一次写是别的东西。
    Other = 2,
    /// 所有写过的来路上，最后都是一次更宽的写把它整个盖住。
    Covered = 3,
}

/// 歧义槽在某个程序点上的到达值种类。C# `SpillReach` (StackSlotForwarding.cs:4430)。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SpillReach {
    None,
    Field,
    Other,
    Mixed,
}

impl StackSlotForwarding {
    /// C# `OwnFrameReadFloors` (StackSlotForwarding.cs:43)：每个基址局部上本方法
    /// 自己读过的最低位移（按 `try_load_location` 的口径，顺着单定义解到帧根）。
    pub fn own_frame_read_floors(method: &SemanticMethod) -> std::collections::HashMap<i32, i64> {
        let definitions = super::semantic_definitions::SemanticDefinitions::collect(method);
        let mut floors: std::collections::HashMap<i32, i64> = std::collections::HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                SemanticExpressionWalk::for_each_statement(statement, &mut |node| {
                    if matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.compound" | "load.unknown"))
                        && let Some((local, offset, _)) = Self::try_load_location(node, &definitions)
                        && floors.get(&local).is_none_or(|floor| offset < *floor)
                    {
                        floors.insert(local, offset);
                    }
                });
            }
        }
        floors
    }

    /// NOTE(port): C# `Apply` 建一个实例再进 `ApplyCore`（:28/:33）；Rust 用内部的
    /// `StackSlotForwardingWorker` 持有实例字段族（`t_tokenLanes` :6692 / `t_lookup`
    /// :6695 / `t_frameReads` :6698 / `t_piecewiseValueLocals` :6701 /
    /// `t_valueLocalStoreWidths` :6745 / `t_writtenOffsets` :6748 /
    /// `t_wholeStoredLocals` :6751），`StackSlotForwarding` 本体仍是静态命名空间。
    /// `t_rewrittenSlots`（:4217）沿用 F2i 的既定口径：显式参数传给
    /// `analyze_unique_availability`/`apply_unique_spill_transfer`。
    /// 依赖缺失的 `RuntimeIntrinsic.Operation` 字段的臂（`WriteBarrier` :5687、
    /// `MemoryBarrier` :2135）按名降级（`il2cpp.write_barrier` / `il2cpp.memory_barrier`），
    /// 各臂处有 NOTE(port)；`IL2CPP_TRACE_FRAME` 调试块沿本文件既有口径略去。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        bound_handed_out_reads: bool,
        own_read_floors: Option<&khymics_core::FxIndexMap<i32, i64>>,
    ) -> StackSlotForwardingResult {
        Self::clear_linear_frame_addresses();
        let mut worker = StackSlotForwardingWorker {
            lookup,
            frame_reads: None,
            piecewise_value_locals: None,
            value_local_store_widths: None,
            whole_stored_locals: None,
            written_offsets: None,
            token_lanes: RefCell::new(None),
        };
        worker.apply_core(method, bound_handed_out_reads, own_read_floors)
    }

    /// 这个局部是不是方法开头的 alloca 帧指针。C# `IsFrameAllocation` (StackSlotForwarding.cs:6240)。
    pub(crate) fn is_frame_allocation(
        local: &SemanticExpression,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> bool {
        let Some(definitions) = definitions else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return false;
        };
        let Some(definition) = definitions.get(id) else {
            return false;
        };
        Self::is_frame_allocation_shape(definition, definitions)
            || (!disabled_linear_frame_allocation()
                && Self::linear_frame_addresses(definitions).is_frame_derived(local))
    }

    /// `LinearFrameAddresses::of(definitions)` 的缓存版：构造它要克隆整张定义表，
    /// 原本每次 `is_frame_allocation` 都新建一份（每个局部一次 → O(n²)）。
    /// 按定义表地址缓存，在 `apply` 开始时清空。
    fn linear_frame_addresses(
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> std::rc::Rc<LinearFrameAddresses> {
        let key = definitions as *const IndexMap<i32, Arc<SemanticExpression>> as usize;
        LINEAR_FRAME_ADDRESS_CACHE.with(|cell| {
            let mut cache = cell.borrow_mut();
            cache
                .entry(key)
                .or_insert_with(|| std::rc::Rc::new(LinearFrameAddresses::of(definitions)))
                .clone()
        })
    }

    /// 定义表地址会被后来的方法复用：每趟开始先清空线性帧地址缓存。
    fn clear_linear_frame_addresses() {
        LINEAR_FRAME_ADDRESS_CACHE.with(|cell| cell.borrow_mut().clear());
    }

    fn is_frame_allocation_shape<'a>(
        definition: &'a SemanticExpression,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current: &'a SemanticExpression = definition;
        for _depth in 0..4 {
            if let SemanticExpressionKind::Unknown { reason, .. } = &current.kind
                && reason.contains("sp#")
            {
                return true;
            }
            if FramePointerAddressFolding::is_lost_stack_allocation(current)
                || FramePointerAddressFolding::is_frame_address(current)
            {
                return true;
            }
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &current.kind
                && matches!(operator.as_ref(), "-" | "+")
                && (matches!(left.kind, SemanticExpressionKind::Unknown { .. })
                    || matches!(right.kind, SemanticExpressionKind::Unknown { .. })
                    || matches!(left.kind, SemanticExpressionKind::Local { .. })
                    || matches!(right.kind, SemanticExpressionKind::Constant { .. }))
            {
                if let SemanticExpressionKind::Local { id, .. } = &left.kind
                    && let Some(nested_def) = definitions.get(id)
                {
                    current = nested_def.as_ref();
                    continue;
                }
                current = left.as_ref();
                continue;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(next_def) = definitions.get(id)
            {
                current = next_def.as_ref();
                continue;
            }
            break;
        }
        false
    }

    /// 槽的基址局部是不是本方法的帧指针。C# `IsFrameBase` (:7766)。
    pub(crate) fn is_frame_base(
        local: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        matches!(&local.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "sp")
            || Self::is_frame_allocation(local, Some(definitions))
    }

    /// 槽的基址局部是不是本方法的帧指针（带缓存）。C# `IsFrameSlot` (:1981)。
    pub(crate) fn is_frame_slot(
        slot: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        cache: &mut HashMap<i32, bool>,
    ) -> bool {
        if let Some(known) = cache.get(&slot.0) {
            return *known;
        }
        let probe = SemanticExpression::local(
            slot.0,
            None,
            TypeConstraint::unknown(Default::default()),
            Default::default(),
        );
        let frame = Self::is_frame_allocation(&probe, Some(definitions));
        cache.insert(slot.0, frame);
        frame
    }

    /// 一次读落在哪个帧槽：`(local, offset)`；经值局部转手的记 `via_value_local`。
    /// C# `TryLoadLocation` (:7619)；三参重载的布尔结果对应 `Some` 与否。
    pub(crate) fn try_load_location<'a>(
        expression: &'a SemanticExpression,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64, bool)> {
        let mut current: &'a SemanticExpression = expression;
        let mut extra: i64 = 0;
        let mut peeled = false;
        let mut via_value_local = false;
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
            {
                if !Self::is_frame_allocation(current, Some(definitions)) {
                    via_value_local = true;
                }
                current = definition.as_ref();
                continue;
            }

            // ldp 拆成 compound_part(load.compound(sp), 0/1)：下标 0 总是同一槽。
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &current.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && SemanticConstants::try_int64(&arguments[1]).is_some_and(|index| index >= 0)
            {
                let index = SemanticConstants::try_int64(&arguments[1]).unwrap_or(0);
                let pair_split = index == 0
                    || !matches!(current.ty, TypeConstraint::Float { width: 32, .. })
                    || Self::is_paired_compound_load(&arguments[0], definitions);
                if pair_split {
                    let stride = if *access_width > 0 {
                        *access_width as i64
                    } else {
                        Self::pair_lane_stride(&current.ty)
                    };
                    extra += index * stride;
                    current = &arguments[0];
                    peeled = true;
                    continue;
                }
            }

            break;
        }

        if peeled && let SemanticExpressionKind::Local { id, .. } = &current.kind {
            return Some((*id, extra, via_value_local));
        }

        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
        else {
            return None;
        };
        if !Self::is_load(name) || arguments.is_empty() {
            return None;
        }
        let SemanticExpressionKind::Local { id: slot_id, .. } = &arguments[0].kind else {
            return None;
        };

        // `addr = sp + 272; load.unknown(addr)` 和 `load.unknown(sp, 272)` 是同一槽。
        if let Some(address) = definitions.get(slot_id)
            && let Some((frame_local, displaced)) = Self::try_frame_plus(address, definitions)
        {
            let mut offset = displaced + extra;
            if arguments.len() >= 2 {
                offset += SemanticConstants::try_int64(&arguments[1])?;
            }
            return Some((frame_local, offset, via_value_local));
        }

        let mut offset = extra;
        if arguments.len() >= 2 {
            offset += SemanticConstants::try_int64(&arguments[1])?;
        }
        Some((*slot_id, offset, via_value_local))
    }

    fn try_frame_plus(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        let (left, right): (&SemanticExpression, &SemanticExpression) = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if operator.as_ref() == "+" => (left.as_ref(), right.as_ref()),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                (&arguments[0], &arguments[1])
            }
            _ => return None,
        };
        if SemanticConstants::try_int64(right).is_some()
            && matches!(&left.kind, SemanticExpressionKind::Local { .. })
            && Self::is_frame_base(left, definitions)
        {
            let SemanticExpressionKind::Local { id, .. } = &left.kind else {
                unreachable!()
            };
            return Some((*id, SemanticConstants::try_int64(right)?));
        }
        if SemanticConstants::try_int64(left).is_some()
            && matches!(&right.kind, SemanticExpressionKind::Local { .. })
            && Self::is_frame_base(right, definitions)
        {
            let SemanticExpressionKind::Local { id, .. } = &right.kind else {
                unreachable!()
            };
            return Some((*id, SemanticConstants::try_int64(left)?));
        }
        None
    }

    fn is_paired_compound_load<'a>(
        expression: &'a SemanticExpression,
        definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current: &'a SemanticExpression = expression;
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
            {
                current = definition.as_ref();
                continue;
            }
            break;
        }
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
    }

    /// `ldp w` 第二路隔 4 字节，`ldp x`/`ldp d` 隔 8，`ldp q` 隔 16。C# `PairLaneStride` (:7878)。
    fn pair_lane_stride(part_type: &TypeConstraint) -> i64 {
        match part_type {
            TypeConstraint::Float { width, .. } if *width == 32 => 4,
            TypeConstraint::Float { width, .. } if *width == 64 => 8,
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 64) => {
                (*width / 8) as i64
            }
            TypeConstraint::Integer { width, .. } if *width == 32 => 4,
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => 8,
            _ => 16,
        }
    }

    fn is_load(name: &str) -> bool {
        matches!(name, "load.unknown" | "load.compound")
    }

    pub(crate) const UNSIZED_STACK_ARGUMENT_BYTES: i64 = 128;

    /// C# `TryConstant` (:8311)。
    pub(crate) fn try_constant(expression: &SemanticExpression) -> Option<i64> {
        SemanticConstants::try_int64(expression)
    }

    /// C# `AlignDown` (:1766)。
    pub(crate) fn align_down(offset: i64) -> i64 {
        offset & !7
    }

    /// C# `AlignUp` (:1768)。
    pub(crate) fn align_up(offset: i64) -> i64 {
        (offset + 7) & !7
    }

    /// C# `IsZeroOrPlaceholder` (:8307)。
    pub(crate) fn is_zero_or_placeholder(expression: &SemanticExpression) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Unknown { .. })
            || super::frame_variable_recovery::FrameVariableRecovery::is_zero_placeholder(
                expression,
            )
    }

    /// C# `IsZeroConstant` (:2856) 在本文件的等价：常量 0。
    pub(crate) fn is_zero_constant(expression: &SemanticExpression) -> bool {
        SemanticConstants::try_int64(expression) == Some(0)
    }

    /// C# `WholeValueReadBytes` (:925)。
    pub(crate) fn whole_value_read_bytes(
        load: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&khymics_core::model::TypeKey>,
    ) -> i64 {
        let SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            access_width,
            ..
        } = &load.kind
        else {
            return 0;
        };
        if *access_width != 0 || arguments.len() != 1 {
            return 0;
        }
        let TypeConstraint::ManagedValue { ty, .. } = &arguments[0].ty else {
            return 0;
        };
        if !matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. }) {
            return 0;
        }
        lookup
            .and_then(|lookup| lookup.unboxed_instance_size(ty, context))
            .map_or(0, |size| size as i64)
    }

    /// C# `IsCoveredByUnknownCallBase` (:1007)。
    pub(crate) fn is_covered_by_unknown_call_base(slot: (i32, i64), bases: &[(i32, i64)]) -> bool {
        bases.iter().any(|call_base| {
            call_base.0 == slot.0 && call_base.1 <= slot.1 && slot.1 < call_base.1 + 256
        })
    }

    /// 把 `ptr.add`/`ptr.subtract`/`arm64.add` 形态先改写成 `+`/`-` 二元式（C# TryAddressSlot/TryOffsetPlusConstant 同式）。
    fn pointer_binary(expression: &SemanticExpression) -> SemanticExpression {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && matches!(name.as_ref(), "ptr.add" | "ptr.subtract" | "arm64.add")
            && arguments.len() == 2
        {
            return SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from(if name.as_ref() == "ptr.subtract" {
                        "-"
                    } else {
                        "+"
                    }),
                    left: Arc::new(arguments[0].clone()),
                    right: Arc::new(arguments[1].clone()),
                },
                expression.ty.clone(),
                expression.evidence.clone(),
            );
        }
        expression.clone()
    }

    /// C# `TryOffsetPlusConstant` (:6142)：`x + c` / `c + x` / `x - c`，x 是任意表达式。
    /// 返回 `(inner, offset)`。
    pub(crate) fn try_offset_plus_constant(
        expression: &SemanticExpression,
    ) -> Option<(SemanticExpression, i64)> {
        let expression = Self::pointer_binary(expression);
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "-") {
            return None;
        }
        if let Some(offset) = Self::try_constant(right) {
            return Some((
                (**left).clone(),
                if operator.as_ref() == "-" {
                    -offset
                } else {
                    offset
                },
            ));
        }
        if operator.as_ref() == "+"
            && let Some(offset) = Self::try_constant(left)
        {
            return Some(((**right).clone(), offset));
        }
        None
    }

    /// C# `TryLocalPlusConstant` (:6184)。
    /// 返回 `(local 表达式, offset)`。
    pub(crate) fn try_local_plus_constant(
        expression: &SemanticExpression,
    ) -> Option<(SemanticExpression, i64)> {
        let (inner, offset) = Self::try_offset_plus_constant(expression)?;
        if matches!(&inner.kind, SemanticExpressionKind::Local { .. }) {
            Some((inner, offset))
        } else {
            None
        }
    }

    /// C# `IsDirectFrameRoot` (:6117)。
    pub(crate) fn is_direct_frame_root(
        local: &SemanticExpression,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> bool {
        let SemanticExpressionKind::Local {
            id, preferred_name, ..
        } = &local.kind
        else {
            return false;
        };
        if preferred_name
            .as_ref()
            .is_some_and(|name| name.as_ref() == "sp")
        {
            return true;
        }
        let Some(definitions) = definitions else {
            return false;
        };
        let Some(definition) = definitions.get(id) else {
            return false;
        };
        if FramePointerAddressFolding::is_lost_stack_allocation(definition) {
            return true;
        }
        matches!(&definition.kind, SemanticExpressionKind::Unknown { reason, .. } if reason.contains("sp#"))
    }

    /// C# `TryAddressSlot` (:5951)：实参里的栈地址 `sp`、`sp+N`、`ptr.add(sp, N)`。
    /// 返回 `(local, offset)`。
    pub(crate) fn try_address_slot(
        expression: &SemanticExpression,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Option<(i32, i64)> {
        let mut current = expression.clone();
        let mut seen: HashSet<i32> = HashSet::new();
        for _depth in 0..64 {
            if let Some(definitions) = definitions
                && let SemanticExpressionKind::Local { id, .. } = &current.kind
                && seen.insert(*id)
                && let Some(definition) = definitions.get(id)
                && matches!(
                    definition.kind,
                    SemanticExpressionKind::Binary { .. }
                        | SemanticExpressionKind::RuntimeIntrinsic { .. }
                        | SemanticExpressionKind::Local { .. }
                )
            {
                current = (**definition).clone();
                continue;
            }
            break;
        }
        let current = Self::pointer_binary(&current);

        if let SemanticExpressionKind::Local { id, .. } = &current.kind {
            // 裸局部只有在类型就是指针 / byref 时才是「交出整槽」；帧指针本身不算。
            if matches!(
                current.ty,
                TypeConstraint::NativePointer { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedByRef { .. }
            ) {
                if Self::is_frame_allocation(&current, definitions) {
                    return None;
                }
                return Some((*id, 0));
            }
            return None;
        }

        // clang 知道低 4 位是零时用 orr 代替 add：剥回帧分配根后只要偏移低 4 位与 bits 不相交就等价于 +bits。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
            && operator.as_ref() == "|"
        {
            let (aligned_expr, bits_expr): (&SemanticExpression, &SemanticExpression) =
                if matches!(&left.kind, SemanticExpressionKind::Local { .. }) {
                    (left, right)
                } else {
                    (right, left)
                };
            if matches!(&aligned_expr.kind, SemanticExpressionKind::Local { .. })
                && let Some(bits) = Self::try_constant(bits_expr)
                && (0..16).contains(&bits)
                && bits > 0
                && Self::is_frame_allocation(aligned_expr, definitions)
            {
                let mut or_frame = aligned_expr.clone();
                let mut or_offset: i64 = 0;
                for _depth in 0..6 {
                    if definitions.is_none() || Self::is_direct_frame_root(&or_frame, definitions) {
                        break;
                    }
                    let Some(inner) = definitions.and_then(|defs| {
                        let SemanticExpressionKind::Local { id, .. } = &or_frame.kind else {
                            return None;
                        };
                        defs.get(id).map(|definition| (**definition).clone())
                    }) else {
                        break;
                    };
                    let Some((inner_local, inner_offset)) = Self::try_local_plus_constant(&inner)
                    else {
                        break;
                    };
                    or_frame = inner_local;
                    or_offset += inner_offset;
                }
                if or_offset & bits == 0 {
                    let SemanticExpressionKind::Local { id, .. } = &or_frame.kind else {
                        return None;
                    };
                    return Some((*id, or_offset + bits));
                }
            }
            return None;
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &current.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "-") {
            return None;
        }
        let mut offset: i64 = 0;
        let mut frame_side: Option<SemanticExpression> = None;
        if let Some(value) = Self::try_constant(right) {
            offset = value;
            frame_side = Some((**left).clone());
        } else if operator.as_ref() == "+"
            && let Some(value) = Self::try_constant(left)
        {
            offset = value;
            frame_side = Some((**right).clone());
        }
        if operator.as_ref() == "-" {
            offset = -offset;
        }
        // 地址链内联成一棵树：`4 + (80 + sp)` 是帧上 sp+84 那一格。
        for _depth in 0..6 {
            let Some(side) = frame_side.clone() else {
                break;
            };
            if matches!(&side.kind, SemanticExpressionKind::Local { .. }) {
                break;
            }
            let Some((inner, delta)) = Self::try_offset_plus_constant(&side) else {
                break;
            };
            frame_side = Some(inner);
            offset += delta;
        }
        let mut frame = frame_side?;
        let mut frame_id = match &frame.kind {
            SemanticExpressionKind::Local { id, .. } => *id,
            _ => return None,
        };
        // 地址分两步算时继续沿"局部 + 常数"往下剥，直到落在帧分配根局部上。
        let mut seen_frames: HashSet<i32> = HashSet::new();
        for _depth in 0..64 {
            if definitions.is_none() || Self::is_direct_frame_root(&frame, definitions) {
                break;
            }
            if !seen_frames.insert(frame_id) {
                break;
            }
            let Some(inner) = definitions
                .and_then(|defs| defs.get(&frame_id).map(|definition| (**definition).clone()))
            else {
                break;
            };
            let Some((inner_local, inner_offset)) = Self::try_local_plus_constant(&inner) else {
                break;
            };
            frame = inner_local;
            offset += inner_offset;
            frame_id = match &frame.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => break,
            };
        }
        Some((frame_id, offset))
    }

    /// C# `TrySlotAddress` (:5891)：`local ± c` 且 (local, offset) 在 slots 表里。
    pub(crate) fn try_slot_address(
        expression: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
    ) -> Option<(i32, i64)> {
        let converted = if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "ptr.add" | "ptr.subtract") && arguments.len() == 2)
        {
            Self::pointer_binary(expression)
        } else {
            expression.clone()
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &converted.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "-") {
            return None;
        }
        let (local_expr, mut offset) = if matches!(&left.kind, SemanticExpressionKind::Local { .. })
            && let Some(value) = Self::try_constant(right)
        {
            ((**left).clone(), value)
        } else if operator.as_ref() == "+"
            && matches!(&right.kind, SemanticExpressionKind::Local { .. })
            && let Some(value) = Self::try_constant(left)
        {
            ((**right).clone(), value)
        } else {
            return None;
        };
        if operator.as_ref() == "-" {
            offset = -offset;
        }
        let SemanticExpressionKind::Local { id, .. } = &local_expr.kind else {
            return None;
        };
        let slot = (*id, offset);
        slots.contains_key(&slot).then_some(slot)
    }

    /// C# `TryLoadBase` (:1771)：load 的基址归到 (帧局部, 位移)。
    pub(crate) fn try_load_base(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        if let Some(slot) = Self::try_address_slot(expression, Some(definitions)) {
            return Some(slot);
        }
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            return Some((*id, 0));
        }
        None
    }

    /// C# `ResolvedSlot` (:4605)。
    pub(crate) fn resolved_slot(
        slot: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> (i32, i64) {
        let probe = SemanticExpression::local(
            slot.0,
            None,
            TypeConstraint::unknown(Default::default()),
            Default::default(),
        );
        match Self::try_load_base(&probe, definitions) {
            Some((local, offset)) => (local, offset + slot.1),
            None => slot,
        }
    }

    /// C# `HandedOutAddresses` (:941)。`doomed` 按 (block, index) 语句位置给（C# 按语句引用身份）。
    ///
    /// NOTE(port): C# 的 `RuntimeOperation.Box` 臂依赖 core 缺失的 `RuntimeIntrinsic.Operation`，
    /// 该臂略去（`call.*` 臂照常）。
    pub(crate) fn handed_out_addresses(
        method: &SemanticMethod,
        doomed: &HashSet<(i32, usize)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i64)> {
        let mut used: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if doomed.contains(&(block.id, index)) {
                    continue;
                }
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                {
                    for item in SemanticExpressionWalk::all(Some(value)) {
                        if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                            used.insert(*id);
                        }
                    }
                } else {
                    for root in SemanticExpressionWalk::roots(statement) {
                        for item in SemanticExpressionWalk::all(Some(&root)) {
                            if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                                used.insert(*id);
                            }
                        }
                    }
                }
            }
        }

        let mut result: Vec<(i32, i64)> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let is_doomed = doomed.contains(&(block.id, index));
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    && used.contains(id)
                    && !is_doomed
                    && let Some(slot) = Self::try_address_slot(value, Some(definitions))
                {
                    result.push(slot);
                }
                if is_doomed {
                    continue;
                }
                // 前向代入已经把单用的 `x = sp + off` 直接代进了调用位置：这类帧地址同样是交出去的格。
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let operands: Vec<SemanticExpression> = match &expression.kind {
                        SemanticExpressionKind::Call {
                            receiver,
                            arguments,
                            ..
                        } => {
                            let mut collected: Vec<SemanticExpression> = Vec::new();
                            if let Some(receiver) = receiver {
                                collected.push((**receiver).clone());
                            }
                            collected.extend(arguments.iter().cloned());
                            collected
                        }
                        SemanticExpressionKind::NewObject {
                            arguments, members, ..
                        } if members.is_empty() => arguments.to_vec(),
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref().starts_with("call.") => arguments.to_vec(),
                        _ => Vec::new(),
                    };
                    for operand in &operands {
                        if let Some(slot) = Self::try_address_slot(operand, Some(definitions)) {
                            result.push(slot);
                        } else if matches!(&operand.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "sp")
                        {
                            let SemanticExpressionKind::Local { id, .. } = &operand.kind else {
                                unreachable!()
                            };
                            result.push((*id, 0));
                        }
                    }
                }
            }
        }
        result
    }

    /// C# `HandedOutUnknownCallBases` (:1010)。
    pub(crate) fn handed_out_unknown_call_bases(
        method: &SemanticMethod,
        doomed: &HashSet<(i32, usize)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i64)> {
        let mut result: Vec<(i32, i64)> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if doomed.contains(&(block.id, index)) {
                    continue;
                }
                for expression in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } = &expression.kind
                    else {
                        continue;
                    };
                    if !name.as_ref().starts_with("call.") {
                        continue;
                    }
                    for operand in arguments.iter() {
                        if let Some(slot) = Self::try_address_slot(operand, Some(definitions)) {
                            result.push(slot);
                        } else if matches!(&operand.kind, SemanticExpressionKind::Local { preferred_name: Some(name), .. } if name.as_ref() == "sp")
                        {
                            let SemanticExpressionKind::Local { id, .. } = &operand.kind else {
                                unreachable!()
                            };
                            result.push((*id, 0));
                        }
                    }
                }
            }
        }
        result
    }

    /// C# `BlockReadsOf` (:1046)：语句里按 16 字节以上整块读帧的那几次，返回 (local, 起, 止)。
    pub(crate) fn block_reads_of(
        statement: &khymics_core::ir::SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i64, i64)> {
        let mut result: Vec<(i32, i64, i64)> = Vec::new();
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &expression.kind
                && Self::is_load(name)
                && !arguments.is_empty()
            {
                let width = if *access_width > 0 {
                    *access_width as i64
                } else if name.as_ref() == "load.compound" {
                    16
                } else {
                    0
                };
                if width >= 16
                    && let Some((local, mut offset)) =
                        Self::try_load_base(&arguments[0], definitions)
                {
                    if arguments.len() >= 2
                        && let Some(displacement) = Self::try_constant(&arguments[1])
                    {
                        offset += displacement;
                    }
                    result.push((local, offset, offset + width));
                }
            }
        }
        result
    }

    /// C# `ReadsOf` (:1067)：一条语句里出现的帧读 (local, offset)。
    pub(crate) fn reads_of(
        statement: &khymics_core::ir::SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i64)> {
        let mut result: Vec<(i32, i64)> = Vec::new();
        for expression in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
                && !arguments.is_empty()
                && (Self::is_load(name) || name.as_ref() == "load.compound_part")
                && let Some((local, mut offset)) = Self::try_load_base(&arguments[0], definitions)
            {
                if arguments.len() >= 2
                    && let Some(displacement) = Self::try_constant(&arguments[1])
                {
                    offset += displacement;
                }
                result.push((local, offset));
            }
        }
        result
    }

    /// C# `RemainingFrameReads` (:4624)：当前语句表里还没被替换掉的帧读。
    pub(crate) fn remaining_frame_reads(
        method: &SemanticMethod,
        rewritten: &HashMap<i32, khymics_core::ir::SemanticBlock>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i64)> {
        let mut reads: Vec<(i32, i64)> = Vec::new();
        for block in &method.blocks {
            let statements = rewritten
                .get(&block.id)
                .map(|updated| &updated.statements)
                .unwrap_or(&block.statements);
            for statement in statements.iter() {
                reads.extend(Self::reads_of(statement, definitions));
            }
        }
        reads
    }

    /// C# `HasUnboundOutgoingArguments` (:1604)。
    ///
    /// NOTE(port): C# 的 `lookup as IMethodReturnTypeLookup` 取声明形参 types 一臂在 Rust 里
    /// 无 trait-object downcast，该臂略去（只看调用上已挂的 ParameterTypes）。
    pub(crate) fn has_unbound_outgoing_arguments(
        call: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> bool {
        let _ = lookup;
        if super::stack_argument_binding::StackArgumentBinding::has_pending_stack_arguments(call) {
            return true;
        }
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        parameter_types.is_empty() && !arguments.is_empty()
            || (parameter_types.len() > 8 && arguments.len() < parameter_types.len())
    }

    /// C# `BlockAccess` (:1620)：常数体积的整块内存操作。返回 (source, size)。
    pub(crate) fn block_access(
        intrinsic: &SemanticExpression,
    ) -> Option<(Option<SemanticExpression>, i64)> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return None;
        };
        if arguments.len() < 3 {
            return None;
        }
        let size = Self::try_constant(&arguments[2])?;
        if size <= 0 {
            return None;
        }
        match name.as_ref() {
            "call.memcpy" | "memcpy" | "call.memmove" | "memmove" => {
                Some((Some(arguments[1].clone()), size))
            }
            "call.memset" | "memset" => Some((None, size)),
            _ => None,
        }
    }

    /// C# `IsPureBlockSource` (:1671)。
    pub(crate) fn is_pure_block_source(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => receiver
                .as_ref()
                .is_none_or(|receiver| Self::is_pure_block_source(receiver)),
            SemanticExpressionKind::ArrayElement { array, index, .. } => {
                Self::is_pure_block_source(array) && Self::is_pure_block_source(index)
            }
            SemanticExpressionKind::Unary { operand, .. } => Self::is_pure_block_source(operand),
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_pure_block_source(left) && Self::is_pure_block_source(right)
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "arm64.add" | "ptr.subtract" | "arm64.sub"
            ) =>
            {
                arguments
                    .iter()
                    .all(|argument| Self::is_pure_block_source(argument))
            }
            _ => false,
        }
    }

    /// C# `BlockSourceSlot` (:1684)。
    pub(crate) fn block_source_slot(
        source: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        if let Some(slot) = Self::try_address_slot(source, Some(definitions)) {
            return Some(Self::resolved_slot(slot, definitions));
        }
        if matches!(source.kind, SemanticExpressionKind::Local { .. })
            && Self::is_frame_allocation(source, Some(definitions))
        {
            let SemanticExpressionKind::Local { id, .. } = &source.kind else {
                unreachable!()
            };
            return Some((*id, 0));
        }
        None
    }

    /// C# `TryDeadBlockWrite` (:1635)。返回 `(slot, size)`。
    pub(crate) fn try_dead_block_write(
        statement: &khymics_core::ir::SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<((i32, i64), i64)> {
        let khymics_core::ir::SemanticStatementKind::Expression { value } = &statement.kind else {
            return None;
        };
        let (source, block_size) = Self::block_access(value)?;
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &value.kind else {
            return None;
        };
        match &source {
            None => {
                if Self::try_constant(&arguments[1]).is_none() {
                    return None;
                }
            }
            Some(source) => {
                if !Self::is_pure_block_source(source) {
                    return None;
                }
            }
        }
        Self::block_source_slot(&arguments[0], definitions).map(|slot| (slot, block_size))
    }

    /// C# `IsOutArgument` (:1706)。
    pub(crate) fn is_out_argument(call: &SemanticExpression, index: usize) -> bool {
        let SemanticExpressionKind::Call {
            parameter_types, ..
        } = &call.kind
        else {
            return false;
        };
        parameter_types.get(index).is_some_and(|parameter| {
            matches!(
                parameter,
                TypeConstraint::ManagedByRef {
                    direction: khymics_core::ir::ByRefDirection::Out,
                    ..
                }
            )
        })
    }

    /// C# `TryParameterReadBytes` (:1731)：形参是值类型 / in / ref 时被调方读的字节数（out 不读）。
    pub(crate) fn try_parameter_read_bytes(
        parameter: &TypeConstraint,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&khymics_core::model::TypeKey>,
    ) -> Option<i64> {
        let key: Option<khymics_core::model::TypeKey> = match parameter {
            TypeConstraint::ManagedByRef {
                direction: khymics_core::ir::ByRefDirection::Out,
                ..
            } => return None,
            TypeConstraint::ManagedByRef {
                ty: Some(by_ref), ..
            } => Some(by_ref.clone()),
            TypeConstraint::ManagedByRef { .. } => None,
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            _ => return None,
        };
        if let Some(sized) = &key
            && let Some(measured) =
                lookup.and_then(|lookup| lookup.unboxed_instance_size(sized, context))
            && measured > 0
        {
            return Some(measured as i64);
        }
        Some(32)
    }

    /// C# `TryCalleeReadBytes` (:1716)。
    pub(crate) fn try_callee_read_bytes(
        call: &SemanticExpression,
        index: usize,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&khymics_core::model::TypeKey>,
    ) -> Option<i64> {
        let SemanticExpressionKind::Call {
            parameter_types, ..
        } = &call.kind
        else {
            return None;
        };
        parameter_types
            .get(index)
            .and_then(|parameter| Self::try_parameter_read_bytes(parameter, lookup, context))
    }

    /// C# `SeedStackPointerLocals` (:1798)。
    pub(crate) fn seed_stack_pointer_locals(method: &SemanticMethod) -> HashMap<i32, bool> {
        let mut frame: HashMap<i32, bool> = HashMap::new();
        let mut assigned: HashSet<i32> = HashSet::new();
        let mut seen: HashSet<i32> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let khymics_core::ir::SemanticStatementKind::Assign { target, value } =
                &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned.insert(*id);
                // __cxa_allocate_exception 给出的是这次 throw 私有的一块内存：和帧槽一样可以转发。
                if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref().ends_with("__cxa_allocate_exception"))
                {
                    frame.insert(*id, true);
                }
            }
            for local in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::Local {
                    id, preferred_name, ..
                } = &local.kind
                {
                    seen.insert(*id);
                    if preferred_name
                        .as_ref()
                        .is_some_and(|name| name.as_ref() == "sp")
                    {
                        frame.insert(*id, true);
                    }
                }
            }
        }
        // 整个方法里从没被赋值的局部只可能是入口活跃的寄存器（帧指针那一类）。
        for id in seen.difference(&assigned) {
            frame.entry(*id).or_insert(true);
        }
        frame
    }

    /// C# `MayWriteFrame` (:1887)。
    pub(crate) fn may_write_frame(
        statement: &khymics_core::ir::SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_locals: &mut HashMap<i32, bool>,
        multi_def_frame_locals: Option<&HashSet<i32>>,
    ) -> bool {
        let khymics_core::ir::SemanticStatementKind::StoreIntrinsic {
            name, arguments, ..
        } = &statement.kind
        else {
            return false;
        };
        if !matches!(name.as_ref(), "store.unknown" | "store.compound") {
            return false;
        }
        let Some(destination_index) = super::async_await_plan::store_destination_index(arguments)
        else {
            return false;
        };
        if destination_index >= arguments.len() {
            return false;
        }
        Self::may_address_frame(
            &arguments[destination_index],
            definitions,
            frame_locals,
            multi_def_frame_locals,
            0,
        )
    }

    /// C# `MayAddressFrame` (:1907)。
    pub(crate) fn may_address_frame(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_locals: &mut HashMap<i32, bool>,
        multi_def_frame_locals: Option<&HashSet<i32>>,
        depth: i32,
    ) -> bool {
        if depth >= 8 {
            return false;
        }
        match &expression.kind {
            SemanticExpressionKind::Local {
                id, preferred_name, ..
            } => {
                if preferred_name
                    .as_ref()
                    .is_some_and(|name| matches!(name.as_ref(), "sp" | "wsp" | "fp" | "x29"))
                    || Self::is_frame_slot((*id, 0), definitions, frame_locals)
                    || multi_def_frame_locals.is_some_and(|multi| multi.contains(id))
                {
                    return true;
                }
                definitions.get(id).is_some_and(|defined| {
                    Self::may_address_frame(
                        defined,
                        definitions,
                        frame_locals,
                        multi_def_frame_locals,
                        depth + 1,
                    )
                })
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                Self::may_address_frame(
                    left,
                    definitions,
                    frame_locals,
                    multi_def_frame_locals,
                    depth + 1,
                ) || Self::may_address_frame(
                    right,
                    definitions,
                    frame_locals,
                    multi_def_frame_locals,
                    depth + 1,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "ptr.add" | "ptr.sub" | "ptr.subtract" | "arm64.add"
            ) && arguments.len() == 2 =>
            {
                Self::may_address_frame(
                    &arguments[0],
                    definitions,
                    frame_locals,
                    multi_def_frame_locals,
                    depth + 1,
                ) || Self::may_address_frame(
                    &arguments[1],
                    definitions,
                    frame_locals,
                    multi_def_frame_locals,
                    depth + 1,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "cselect" | "ssa.select") && arguments.len() == 3 => {
                Self::may_address_frame(
                    &arguments[1],
                    definitions,
                    frame_locals,
                    multi_def_frame_locals,
                    depth + 1,
                ) || Self::may_address_frame(
                    &arguments[2],
                    definitions,
                    frame_locals,
                    multi_def_frame_locals,
                    depth + 1,
                )
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.store_writeback" | "arm64.load_writeback" | "arm64.address_writeback"
            ) && !arguments.is_empty() =>
            {
                Self::may_address_frame(
                    &arguments[0],
                    definitions,
                    frame_locals,
                    multi_def_frame_locals,
                    depth + 1,
                )
            }
            SemanticExpressionKind::Unknown { reason, .. }
                if reason.contains("sp#0") || reason.contains("x29#0") =>
            {
                true
            }
            _ => false,
        }
    }

    /// C# `CollectMultiDefFrameLocals` (:1844)。
    pub(crate) fn collect_multi_def_frame_locals(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_locals: &mut HashMap<i32, bool>,
    ) -> HashSet<i32> {
        let mut result: HashSet<i32> = HashSet::new();
        let mut all_assigns: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let khymics_core::ir::SemanticStatementKind::Assign { target, value } =
                &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                all_assigns.entry(*id).or_default().push((**value).clone());
            }
        }
        // 不动点传播：若某局部任一定义可达帧指针，则该局部可能指向帧内存。
        let mut changed = true;
        while changed {
            changed = false;
            for (id, values) in &all_assigns {
                if result.contains(id) {
                    continue;
                }
                if values.iter().any(|value| {
                    Self::may_address_frame(value, definitions, frame_locals, Some(&result), 0)
                }) {
                    result.insert(*id);
                    changed = true;
                }
            }
        }
        result
    }

    /// C# `KillAllFrameSlots` (:1956)。
    pub(crate) fn kill_all_frame_slots(
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        available: &mut HashMap<(i32, i64), UniqueReach>,
        unique: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_locals: &mut HashMap<i32, bool>,
    ) {
        let keys: Vec<(i32, i64)> = slots.keys().copied().collect();
        for slot in keys {
            if Self::is_frame_slot(slot, definitions, frame_locals) {
                slots.remove(&slot);
            }
        }
        for slot in unique.keys() {
            if Self::is_frame_slot(*slot, definitions, frame_locals) {
                available.insert(*slot, UniqueReach::Other);
            }
        }
    }

    /// C# `NormalPredecessors` (:2386)（异常边不算正常前驱）。
    pub(crate) fn normal_predecessors(method: &SemanticMethod) -> HashMap<i32, Vec<i32>> {
        let mut predecessors: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            for successor in
                super::semantic_reachability::SemanticReachability::statement_successors(block)
            {
                predecessors.entry(successor).or_default().push(block.id);
            }
        }
        predecessors
    }

    /// C# `UniqueNormalPredecessors` (:2408)。
    pub(crate) fn unique_normal_predecessors(
        predecessors: &HashMap<i32, Vec<i32>>,
        method: &SemanticMethod,
    ) -> HashMap<i32, i32> {
        let mut exception_targets: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            exception_targets.extend(block.exception_successors.iter().copied());
        }
        let mut unique: HashMap<i32, i32> = HashMap::new();
        for (block, list) in predecessors {
            if list.len() == 1 && !exception_targets.contains(block) && list[0] != *block {
                unique.insert(*block, list[0]);
            }
        }
        unique
    }

    /// C# `InheritFrameSlots` (:2433)。
    pub(crate) fn inherit_frame_slots(
        reaching: &HashMap<(i32, i64), SemanticExpression>,
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        inherited: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_locals: &mut HashMap<i32, bool>,
    ) {
        for (slot, value) in reaching {
            // 只带帧上的槽：堆对象上的写跨块之后可能已被别的调用改掉。
            if Self::is_frame_slot(*slot, definitions, frame_locals)
                && (Self::is_stable_spill_value(value, definitions)
                    || matches!(value.kind, SemanticExpressionKind::Local { .. }))
            {
                slots.insert(*slot, value.clone());
                inherited.insert(*slot);
            }
        }
    }

    /// C# `ReversePostOrder` (:2887)。
    pub(crate) fn reverse_post_order(
        method: &SemanticMethod,
    ) -> Vec<khymics_core::ir::SemanticBlock> {
        let blocks: HashMap<i32, &khymics_core::ir::SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut visited: HashSet<i32> = HashSet::new();
        let mut order: Vec<khymics_core::ir::SemanticBlock> = Vec::new();
        // 迭代化递归 DFS：(block_id, 已展开子节点)。
        let visit = |start: i32,
                     visited: &mut HashSet<i32>,
                     order: &mut Vec<khymics_core::ir::SemanticBlock>| {
            let mut stack: Vec<(i32, bool)> = vec![(start, false)];
            while let Some((id, expanded)) = stack.pop() {
                if expanded {
                    if let Some(block) = blocks.get(&id) {
                        order.push((*block).clone());
                    }
                    continue;
                }
                if !visited.insert(id) {
                    continue;
                }
                let Some(block) = blocks.get(&id) else {
                    continue;
                };
                stack.push((id, true));
                let mut successors =
                    super::semantic_reachability::SemanticReachability::successors(block);
                successors.extend(block.exception_successors.iter().copied());
                for successor in successors.into_iter().rev() {
                    stack.push((successor, false));
                }
            }
        };
        visit(method.entry_block_id, &mut visited, &mut order);
        for block in &method.blocks {
            visit(block.id, &mut visited, &mut order);
        }
        order.reverse();
        order
    }

    /// C# `IsStableSpillValue` (:2923)。
    pub(crate) fn is_stable_spill_value(
        value: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        match &value.kind {
            SemanticExpressionKind::Local { id, .. } => {
                !matches!(value.ty, TypeConstraint::ManagedByRef { .. })
                    && definitions.contains_key(id)
            }
            SemanticExpressionKind::Parameter { .. } => {
                !super::by_ref_parameter_access_folding::ByRefParameterAccessFolding::is_by_ref(value)
            }
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if name.as_ref() == "ssa.select" =>
            {
                arguments
                    .iter()
                    .all(|argument| Self::is_stable_spill_value(argument, definitions))
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup")
                    && arguments.len() == 1 =>
            {
                Self::is_stable_spill_value(&arguments[0], definitions)
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(
                    name.as_ref(),
                    "insert.compound_part" | "load.compound_part"
                ) || name.as_ref() == super::register_lanes::LOAD =>
            {
                arguments
                    .iter()
                    .all(|argument| Self::is_stable_spill_value(argument, definitions))
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if super::semantic_value_stability::SemanticValueStability::is_register_only_arm64_intrinsic(name) =>
            {
                arguments
                    .iter()
                    .all(|argument| Self::is_stable_spill_value(argument, definitions))
            }
            SemanticExpressionKind::NewObject { object_type, arguments, .. }
                if matches!(object_type.namespace.as_ref(), "UnityEngine" | "Unity.Mathematics" | "System.Numerics")
                    && matches!(object_type.name.as_ref(), "Vector2" | "Vector3" | "Vector4" | "Quaternion")
                    && arguments
                        .iter()
                        .all(|argument| Self::is_stable_spill_value(argument, definitions)) =>
            {
                true
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_stable_spill_value(left, definitions)
                    && Self::is_stable_spill_value(right, definitions)
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                Self::is_stable_spill_value(operand, definitions)
            }
            SemanticExpressionKind::Call { .. } if Self::is_pure_math_call(value) => {
                let SemanticExpressionKind::Call { receiver, arguments, .. } = &value.kind else {
                    unreachable!()
                };
                receiver
                    .as_ref()
                    .is_none_or(|receiver| Self::is_stable_spill_value(receiver, definitions))
                    && arguments
                        .iter()
                        .all(|argument| Self::is_stable_spill_value(argument, definitions))
            }
            _ => false,
        }
    }

    /// C# `IsPureMathCall` (:2963)。
    pub(crate) fn is_pure_math_call(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        let name: &str = method
            .as_ref()
            .map_or(display_name.as_ref(), |key| key.name.as_ref());
        if !matches!(
            name,
            "Min" | "Max" | "Clamp" | "Clamp01" | "Abs" | "Sqrt" | "Sin" | "Cos" | "Sign"
        ) {
            return false;
        }
        let Some(method_key) = method else {
            return false;
        };
        let declaring = &method_key.declaring_type;
        matches!(
            declaring.namespace.as_ref(),
            "UnityEngine" | "System" | "Unity.Mathematics"
        ) && matches!(declaring.name.as_ref(), "Mathf" | "Math" | "MathF" | "math")
    }

    /// C# `PromotableFrameValue` (:4611)。
    pub(crate) fn promotable_frame_value(value: &SemanticExpression) -> bool {
        match &value.ty {
            TypeConstraint::Float { width, .. } => *width > 0,
            TypeConstraint::Integer {
                width, signedness, ..
            } => {
                *width > 0
                    && (matches!(
                        signedness,
                        khymics_core::ir::Signedness::Signed
                            | khymics_core::ir::Signedness::Unsigned
                    ) || *width <= 32)
            }
            TypeConstraint::ManagedValue { ty, .. } => !ty.name.is_empty(),
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => !ty.name.is_empty(),
            TypeConstraint::Enum { ty, .. } => !ty.name.is_empty(),
            _ => false,
        }
    }
}

impl StackSlotForwarding {
    /// C# `CollectAssignments` (StackSlotForwarding.cs:3592)。
    pub(crate) fn collect_assignments(
        method: &SemanticMethod,
    ) -> HashMap<i32, Vec<SemanticExpression>> {
        let mut assigns: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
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
            assigns.entry(*id).or_default().push((**value).clone());
        }
        assigns
    }

    /// C# `StoreBaseIndex` (:5517)。
    pub(crate) fn store_base_index(arguments: &[SemanticExpression]) -> usize {
        arguments.len()
            - if arguments.len() >= 3
                && Self::try_constant(&arguments[arguments.len() - 1]).is_some()
            {
                2
            } else {
                1
            }
    }

    /// C# `CollectSpills` (:5150)。
    pub(crate) fn collect_spills(
        statement: &SemanticStatement,
    ) -> Vec<((i32, i64), SemanticExpression)> {
        let mut spills: Vec<((i32, i64), SemanticExpression)> = Vec::new();
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return spills;
        };
        if name.as_ref() == "store.unknown" && matches!(arguments.len(), 2 | 3) {
            let mut unknown_offset: i64 = 0;
            if arguments.len() == 3 {
                match Self::try_constant(&arguments[2]) {
                    Some(value) => unknown_offset = value,
                    None => return spills,
                }
            }
            let SemanticExpressionKind::Local { id, .. } = &arguments[1].kind else {
                return spills;
            };
            let value = if *access_width == 4 {
                Self::four_byte_lane(&arguments[0])
            } else {
                arguments[0].clone()
            };
            spills.push(((*id, unknown_offset), value));
            return spills;
        }

        if name.as_ref() != "store.compound" || !matches!(arguments.len(), 2 | 3 | 4) {
            return spills;
        }
        let compound: &[SemanticExpression] = arguments;
        let mut local_id: Option<i32> = None;
        let mut local_ty: Option<TypeConstraint> = None;
        let mut leftover: Option<SemanticExpression> = None;
        let mut offset: i64 = 0;
        if compound.len() == 4
            && let SemanticExpressionKind::Local { id, .. } = &compound[2].kind
            && let Some(value) = Self::try_constant(&compound[3])
        {
            local_id = Some(*id);
            local_ty = Some(compound[2].ty.clone());
            leftover = Some(compound[1].clone());
            offset = value;
        } else if compound.len() == 3
            && let SemanticExpressionKind::Local { id, .. } = &compound[1].kind
            && let Some(value) = Self::try_constant(&compound[2])
        {
            local_id = Some(*id);
            local_ty = Some(compound[1].ty.clone());
            offset = value;
        } else if compound.len() == 2
            && let SemanticExpressionKind::Local { id, .. } = &compound[1].kind
        {
            local_id = Some(*id);
            local_ty = Some(compound[1].ty.clone());
        } else if compound.len() == 3
            && let SemanticExpressionKind::Local { id, .. } = &compound[2].kind
        {
            local_id = Some(*id);
            local_ty = Some(compound[2].ty.clone());
            leftover = Some(compound[1].clone());
        }
        let Some(local) = local_id else {
            return spills;
        };
        if matches!(
            local_ty,
            Some(TypeConstraint::ManagedValue { .. } | TypeConstraint::ManagedReference { .. })
        ) {
            return spills;
        }

        if Self::is_zero_or_placeholder(&compound[0]) {
            if let Some(leftover_value) = &leftover
                && !Self::is_zero_or_placeholder(leftover_value)
            {
                if let Some(swapped_stride) =
                    Self::try_placeholder_pair_stride(&compound[0], leftover_value)
                {
                    spills.push(((local, offset), compound[0].clone()));
                    let second =
                        if swapped_stride == 4 && Self::is_interior_aggregate(leftover_value) {
                            Self::extract_float_lane(leftover_value, 0)
                        } else {
                            leftover_value.clone()
                        };
                    spills.push(((local, offset + swapped_stride), second));
                } else if let Some(instruction_stride) =
                    Self::try_instruction_pair_stride(statement)
                {
                    spills.push(((local, offset), compound[0].clone()));
                    let second = if instruction_stride == 4 {
                        Self::four_byte_lane(leftover_value)
                    } else {
                        leftover_value.clone()
                    };
                    spills.push(((local, offset + instruction_stride), second));
                } else {
                    spills.push(((local, offset), leftover_value.clone()));
                }
            } else {
                spills.push(((local, offset), compound[0].clone()));
                if let Some(leftover_value) = &leftover
                    && let Some(zero_stride) = Self::try_pair_stride(&compound[0], leftover_value)
                {
                    spills.push(((local, offset + zero_stride), leftover_value.clone()));
                }
            }
            return spills;
        }

        if leftover.is_none()
            || leftover
                .as_ref()
                .is_some_and(|value| Self::is_zero_or_placeholder(value))
        {
            let first_value = match Self::try_instruction_pair_stride(statement) {
                Some(single_stride) if single_stride == 4 => Self::four_byte_lane(&compound[0]),
                _ => compound[0].clone(),
            };
            spills.push(((local, offset), first_value));
            if let Some(leftover_value) = &leftover
                && let Some(component) = Self::try_hfa_register_tail(&compound[0], leftover_value)
            {
                spills.push(((local, offset + 16), component));
            }
            return spills;
        }

        let leftover_value = leftover.expect("leftover present");
        let stride = match Self::try_instruction_pair_stride(statement)
            .or_else(|| Self::try_pair_stride(&compound[0], &leftover_value))
        {
            Some(stride) => stride,
            None => {
                spills.push(((local, offset), compound[0].clone()));
                return spills;
            }
        };
        let first = if stride == 4 {
            Self::four_byte_lane(&compound[0])
        } else {
            compound[0].clone()
        };
        let second = if stride == 4 {
            Self::four_byte_lane(&leftover_value)
        } else {
            leftover_value
        };
        spills.push(((local, offset), first));
        spills.push(((local, offset + stride), second));
        spills
    }

    /// C# `FourByteLane` (:5300)。
    pub(crate) fn four_byte_lane(value: &SemanticExpression) -> SemanticExpression {
        if Self::is_interior_aggregate(value) && !Self::is_zero_or_placeholder(value) {
            return Self::extract_float_lane(value, 0);
        }
        if !matches!(value.kind, SemanticExpressionKind::Constant { .. })
            && !Self::is_zero_or_placeholder(value)
            && matches!(value.ty, TypeConstraint::Integer { width, .. } if width > 32)
        {
            return SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: Arc::new(value.clone()),
                },
                TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Unknown,
                    evidence: value.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                value.evidence.clone(),
            );
        }
        value.clone()
    }

    /// C# `TryInstructionPairStride` (:5322)。
    pub(crate) fn try_instruction_pair_stride(statement: &SemanticStatement) -> Option<i64> {
        for item in statement.evidence.items() {
            if item.rule_id.as_ref() == "abi.pair-stride"
                && let Ok(stride) = item.note.parse::<i64>()
                && matches!(stride, 4 | 8 | 16)
            {
                return Some(stride);
            }
        }
        None
    }

    /// C# `TryHfaRegisterTail` (:6308)。
    pub(crate) fn try_hfa_register_tail(
        first: &SemanticExpression,
        leftover: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let TypeConstraint::ManagedValue { ty: key, .. } = &first.ty else {
            return None;
        };
        let index = Self::try_live_in_vector_register(leftover)?;
        let count: i32 = match key.name.as_ref() {
            "Vector2" => 2,
            "Vector3" => 3,
            "Vector4" | "Quaternion" => 4,
            _ => 0,
        };
        if index < 1 || index >= count {
            return None;
        }
        let name: &str = match index {
            1 => "y",
            2 => "z",
            3 => "w",
            _ => return None,
        };
        Some(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: FieldKey::new(key.clone(), name),
                receiver: Some(Arc::new(first.clone())),
                is_static: false,
            },
            TypeConstraint::Float {
                width: 32,
                evidence: first.evidence.clone(),
            },
            first.evidence.clone(),
        ))
    }

    /// C# `TryLiveInVectorRegister` (:6353)。
    pub(crate) fn try_live_in_vector_register(expression: &SemanticExpression) -> Option<i32> {
        let SemanticExpressionKind::Unknown { reason, .. } = &expression.kind else {
            return None;
        };
        let marker = "live-in v";
        let start = reason.find(marker)? + marker.len();
        let mut end = start;
        for ch in reason[start..].chars() {
            if ch.is_ascii_digit() {
                end += ch.len_utf8();
            } else {
                break;
            }
        }
        if end == start {
            return None;
        }
        reason[start..end].parse::<i32>().ok()
    }

    /// C# `TryPairStride` (:6383)。
    pub(crate) fn try_pair_stride(
        first: &SemanticExpression,
        second: &SemanticExpression,
    ) -> Option<i64> {
        if let (
            TypeConstraint::Float {
                width: first_width, ..
            },
            TypeConstraint::Float {
                width: second_width,
                ..
            },
        ) = (&first.ty, &second.ty)
        {
            if *first_width <= 32
                && *second_width <= 32
                && (Self::is_vector_component(first) || Self::is_vector_component(second))
            {
                return Some(4);
            }
            if Self::is_field_component(first) && Self::is_field_component(second) {
                let stride = (*first_width).max(*second_width) as i64 / 8;
                return matches!(stride, 4 | 8).then_some(stride);
            }
            if *first_width >= 64 && *second_width >= 64 {
                let stride = (*first_width).max(*second_width) as i64 / 8;
                return matches!(stride, 8 | 16).then_some(stride);
            }
        }
        if Self::is_simd_register(first) && Self::is_simd_register(second) {
            return Some(16);
        }
        if Self::is_float32_scalar(first) && Self::is_interior_aggregate(second) {
            return Some(4);
        }
        if matches!(first.ty, TypeConstraint::ManagedValue { .. })
            && matches!(second.ty, TypeConstraint::ManagedValue { .. })
        {
            return Some(16);
        }
        if Self::is_gpr_value(first) && Self::is_gpr_value(second) {
            return Some(8);
        }
        None
    }

    /// C# `TryPlaceholderPairStride` (:6455)。
    pub(crate) fn try_placeholder_pair_stride(
        first: &SemanticExpression,
        leftover: &SemanticExpression,
    ) -> Option<i64> {
        if Self::is_simd_register(first)
            && (matches!(leftover.ty, TypeConstraint::Float { width, .. } if width <= 32)
                || matches!(&leftover.ty, TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() == "Vector2"))
        {
            return Some(16);
        }
        if Self::is_simd_register(first) && Self::is_quad_slot_value(leftover) {
            return Some(16);
        }
        if Self::is_integer_zero(first)
            && matches!(
                leftover.ty,
                TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. }
            )
        {
            return Some(8);
        }
        Self::try_swapped_scalar_stride(leftover)
    }

    /// C# `IsIntegerZero` (:6490)。
    pub(crate) fn is_integer_zero(expression: &SemanticExpression) -> bool {
        if !matches!(&expression.kind, SemanticExpressionKind::Constant { .. }) {
            return false;
        }
        matches!(
            expression.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::Unknown { .. }
        ) && Self::try_constant(expression) == Some(0)
    }

    /// C# `TrySwappedScalarStride` (:6500)。
    pub(crate) fn try_swapped_scalar_stride(leftover: &SemanticExpression) -> Option<i64> {
        if let TypeConstraint::Float { width, .. } = &leftover.ty {
            let stride = (*width as i64 / 8).max(4);
            return matches!(stride, 4 | 8 | 16).then_some(stride);
        }
        if matches!(&leftover.ty, TypeConstraint::ManagedValue { ty, .. }
            if matches!(ty.name.as_ref(), "Vector2" | "Vector3" | "Vector4" | "Quaternion"))
        {
            return Some(4);
        }
        None
    }

    /// C# `IsFloat32Scalar` (:6521)。
    pub(crate) fn is_float32_scalar(expression: &SemanticExpression) -> bool {
        matches!(expression.ty, TypeConstraint::Float { width, .. } if width <= 32)
    }

    /// C# `IsInteriorAggregate` (:7605)。
    pub(crate) fn is_interior_aggregate(stored: &SemanticExpression) -> bool {
        Self::is_packed_simd_value(stored)
            || matches!(&stored.ty, TypeConstraint::ManagedValue { ty, .. }
                if matches!(ty.name.as_ref(), "Vector2" | "Vector3" | "Vector4" | "Quaternion"))
    }

    /// C# `IsPackedSimdValue` (:7906)。
    pub(crate) fn is_packed_simd_value(expression: &SemanticExpression) -> bool {
        (matches!(expression.ty, TypeConstraint::Unknown { .. })
            || matches!(expression.ty, TypeConstraint::Float { width, .. } if width >= 64))
            && !Self::is_general_register_value(expression)
    }

    /// C# `IsGeneralRegisterValue` (:7910)。
    pub(crate) fn is_general_register_value(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Local {
                preferred_name: Some(name),
                ..
            } => {
                let bytes = name.as_bytes();
                bytes.len() >= 2 && matches!(bytes[0], b'x' | b'w') && bytes[1].is_ascii_digit()
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.as_ref() == "load.unknown"
            }
            _ => false,
        }
    }

    /// C# `ExtractFloatLane` (:7919)。
    pub(crate) fn extract_float_lane(value: &SemanticExpression, index: i64) -> SemanticExpression {
        if index == 0 && matches!(value.ty, TypeConstraint::Float { width: 32, .. }) {
            return value.clone();
        }
        let evidence = value.evidence.clone();
        let lane = SemanticExpression::new(
            SemanticExpressionKind::Constant {
                value: ConstValue::I64(index),
                written_to_register: false,
            },
            TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence.clone(),
        );
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.compound_part"),
                arguments: Arc::from(vec![value.clone(), lane]),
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
            TypeConstraint::Float {
                width: 32,
                evidence: evidence.clone(),
            },
            evidence,
        )
    }

    /// C# `IsSimdRegister` (:7062)。
    pub(crate) fn is_simd_register(expression: &SemanticExpression) -> bool {
        matches!(expression.ty, TypeConstraint::Unknown { .. })
            || matches!(expression.ty, TypeConstraint::Float { width, .. } if width >= 64)
    }

    /// C# `IsQuadSlotValue` (:7066)。
    pub(crate) fn is_quad_slot_value(expression: &SemanticExpression) -> bool {
        matches!(expression.ty, TypeConstraint::Float { width, .. } if width >= 128)
            || matches!(&expression.ty, TypeConstraint::ManagedValue { ty, .. }
                if matches!(ty.name.as_ref(), "Quaternion" | "Vector3" | "Vector4" | "Color"))
    }

    /// C# `IsFieldComponent` (:7077)。
    pub(crate) fn is_field_component(expression: &SemanticExpression) -> bool {
        matches!(&expression.kind, SemanticExpressionKind::Field { .. })
            && matches!(expression.ty, TypeConstraint::Float { .. })
    }

    /// C# `IsGprValue` (:7057)。
    pub(crate) fn is_gpr_value(expression: &SemanticExpression) -> bool {
        matches!(
            expression.ty,
            TypeConstraint::Integer { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::ManagedReference { .. }
        )
    }

    /// C# `IsVectorName` (:7123)。
    pub(crate) fn is_vector_name(name: &str) -> bool {
        matches!(name, "Vector2" | "Vector3" | "Vector4" | "Quaternion")
    }

    /// C# `IsVectorComponent` (:7083)。
    pub(crate) fn is_vector_component(expression: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::Field { key, .. } = &expression.kind
            && matches!(expression.ty, TypeConstraint::Float { .. })
            && Self::is_vector_name(&key.declaring_type.name)
        {
            return true;
        }
        let mut current = expression.clone();
        for _depth in 0..4 {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &current.kind
            else {
                return false;
            };
            if name.as_ref() != "load.compound_part" || arguments.is_empty() {
                return false;
            }
            let host = &arguments[0];
            if matches!(&host.ty, TypeConstraint::ManagedValue { ty, .. } if Self::is_vector_name(&ty.name))
            {
                return true;
            }
            if let SemanticExpressionKind::Field { key, .. } = &host.kind
                && matches!(host.ty, TypeConstraint::Float { .. })
                && Self::is_vector_name(&key.declaring_type.name)
            {
                return true;
            }
            current = host.clone();
        }
        false
    }
}

impl StackSlotForwarding {
    /// C# `SameSpillValue` (:8234)。
    pub(crate) fn same_spill_value(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        FloatToIntSentinel::same_value(left, right)
            || match (&left.kind, &right.kind) {
                (
                    SemanticExpressionKind::Local { id: a, .. },
                    SemanticExpressionKind::Local { id: b, .. },
                ) => a == b,
                _ => false,
            }
    }

    /// C# `Origins` (:8286)。
    pub(crate) fn origins(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> Vec<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && !definitions.contains_key(id)
            && let Some(values) = assignments.get(id)
            && !values.is_empty()
        {
            return values.clone();
        }
        vec![expression.clone()]
    }

    /// C# `IsReloadOfSlot` (:8250)。
    pub(crate) fn is_reload_of_slot(
        value: &SemanticExpression,
        slot: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        held: Option<&SemanticExpression>,
        assigned_in_block: Option<&HashMap<i32, SemanticExpression>>,
    ) -> bool {
        let origins: Vec<SemanticExpression> = if let SemanticExpressionKind::Local { id, .. } =
            &value.kind
            && let Some(reaching) = assigned_in_block.and_then(|map| map.get(id))
        {
            vec![reaching.clone()]
        } else {
            Self::origins(value, definitions, assignments)
        };
        let mut reload = false;
        for origin in &origins {
            if let Some((local, offset, _)) = Self::try_load_location(origin, definitions)
                && local == slot.0
                && offset == slot.1
            {
                reload = true;
            } else if held.is_none_or(|held| !Self::same_spill_value(origin, held)) {
                return false;
            }
        }
        reload
    }

    /// C# `FrameReads(SemanticExpression)` (:2316，表达式版重载，与 :5812 的方法版同名)。
    /// 返回 `(local, offset, width)`。
    pub(crate) fn value_frame_reads(
        value: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i64, i64)> {
        let mut result: Vec<(i32, i64, i64)> = Vec::new();
        SemanticExpressionWalk::for_each_ref(value, &mut |node| {
            if matches!(&node.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.compound" | "load.unknown"))
                && let Some((local, offset, _)) = Self::try_load_location(node, definitions)
            {
                let width = FrameByteIntervals::conservative_load_width(node, None, None) as i64;
                result.push((local, offset, width));
            }
        });
        result
    }

    /// C# `BareValueReceiverSlot` (:2336)。
    pub(crate) fn bare_value_receiver_slot(
        call: &SemanticExpression,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<(i32, i64)> {
        let SemanticExpressionKind::Call {
            receiver, method, ..
        } = &call.kind
        else {
            return None;
        };
        let receiver = receiver.as_ref()?;
        let SemanticExpressionKind::Local { id, .. } = &receiver.kind else {
            return None;
        };
        if Self::try_address_slot(receiver, definitions).is_some() {
            return None;
        }
        let owner = &method.as_ref()?.declaring_type;
        if lookup?.is_value_type(owner, context) != Some(true) {
            return None;
        }
        let size = lookup?.unboxed_instance_size(owner, context)?;
        if size <= 0 {
            return None;
        }
        Some((*id, size as i64))
    }

    /// C# `BareByRefArgumentSlot` (:2360)。
    pub(crate) fn bare_by_ref_argument_slot(
        call: &SemanticExpression,
        index: usize,
        definitions: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> Option<(i32, i64)> {
        let SemanticExpressionKind::Call {
            parameter_types,
            arguments,
            ..
        } = &call.kind
        else {
            return None;
        };
        let parameter = parameter_types.get(index)?;
        let TypeConstraint::ManagedByRef { ty: referent, .. } = parameter else {
            return None;
        };
        let frame = arguments.get(index)?;
        let SemanticExpressionKind::Local { id, .. } = &frame.kind else {
            return None;
        };
        if Self::try_address_slot(frame, definitions).is_some() {
            return None;
        }
        if !Self::is_frame_allocation(frame, definitions) {
            return None;
        }
        let extent = referent
            .as_ref()
            .and_then(|referent| {
                lookup.and_then(|lookup| lookup.unboxed_instance_size(referent, context))
            })
            .filter(|size| *size > 0)
            .map_or(Self::UNSIZED_STACK_ARGUMENT_BYTES, |size| size as i64);
        Some((*id, extent))
    }

    /// C# `StoreWidth` (:1998)。
    pub(crate) fn store_width(
        value: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> i64 {
        if IndirectResultAbi::is_pointer_to_caller_copy(value, lookup) {
            return 8;
        }
        match &value.ty {
            TypeConstraint::ManagedValue { ty, .. } => lookup
                .and_then(|lookup| lookup.unboxed_instance_size(ty, context))
                .filter(|size| *size > 0)
                .map_or(32, |size| (size as i64).max(8)),
            TypeConstraint::Integer { width, .. } if *width > 0 => ((*width as i64) / 8).max(1),
            TypeConstraint::Float { width, .. } if *width > 0 => ((*width as i64) / 8).max(1),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            _ => 32,
        }
    }

    /// C# `KillWidth` (:2014)。
    pub(crate) fn kill_width(
        statement: &SemanticStatement,
        value: &SemanticExpression,
        offset: i64,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> i64 {
        let measured = Self::store_width(value, lookup, context);
        let SemanticStatementKind::StoreIntrinsic {
            name, access_width, ..
        } = &statement.kind
        else {
            return measured;
        };
        let spill_count = Self::collect_spills(statement).len();
        if *access_width > 0 && spill_count == 1 {
            return *access_width as i64;
        }
        if spill_count == 2 {
            if let Some(stride) = Self::try_instruction_pair_stride(statement) {
                return stride;
            }
            if *access_width > 0 && access_width % 2 == 0 {
                return (*access_width / 2) as i64;
            }
        }
        let instruction: i64 = match name.as_ref() {
            "store.unknown" if !Self::width_is_measured(value, lookup, context) => 8,
            "store.unknown" | "store.compound" => 16,
            _ => measured,
        };
        if !matches!(value.ty, TypeConstraint::Float { width, .. } if width >= 128) {
            return measured.min(instruction);
        }
        Self::aligned_store_width(measured.min(instruction), offset)
    }

    /// C# `AlignedStoreWidth` (:2071)。
    pub(crate) fn aligned_store_width(width: i64, offset: i64) -> i64 {
        if offset < 0 || !matches!(width, 2 | 4 | 8 | 16) || offset % width == 0 {
            return width;
        }
        for candidate in [8_i64, 4, 2, 1] {
            if candidate < width && offset % candidate == 0 {
                return candidate;
            }
        }
        1
    }

    /// C# `WidthIsMeasured` (:2089)。
    pub(crate) fn width_is_measured(
        value: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> bool {
        match &value.ty {
            TypeConstraint::Integer { width, .. } if *width > 0 => true,
            TypeConstraint::Float { width, .. } if *width > 0 => true,
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => true,
            TypeConstraint::ManagedValue { ty, .. } => lookup
                .and_then(|lookup| lookup.unboxed_instance_size(ty, context))
                .is_some_and(|size| size > 0),
            _ => false,
        }
    }

    /// C# `SpillWidth` (:4250)。
    pub(crate) fn spill_width(
        statement: Option<&SemanticStatement>,
        value: &SemanticExpression,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> i64 {
        if let Some(written) = Self::instruction_spill_width(statement) {
            return written;
        }
        if IndirectResultAbi::is_pointer_to_caller_copy(value, lookup) {
            return 8;
        }
        match &value.ty {
            TypeConstraint::ManagedValue { ty, .. } => {
                if let Some(size) = lookup
                    .and_then(|lookup| lookup.unboxed_instance_size(ty, context))
                    .filter(|size| *size > 0)
                {
                    return (size as i64).max(4);
                }
            }
            TypeConstraint::Integer { width, .. } if *width > 0 => {
                return ((*width as i64) / 8).max(1);
            }
            TypeConstraint::Float { width, .. } if *width > 0 => {
                return ((*width as i64) / 8).max(1);
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                return 8;
            }
            _ => {}
        }
        match statement.map(|statement| &statement.kind) {
            Some(SemanticStatementKind::StoreIntrinsic {
                name, access_width, ..
            }) if name.as_ref() == "store.compound" => statement
                .and_then(Self::try_instruction_pair_stride)
                .unwrap_or(16),
            Some(SemanticStatementKind::StoreIntrinsic {
                name, access_width, ..
            }) if name.as_ref() == "store.unknown" && *access_width > 0 => *access_width as i64,
            _ => 8,
        }
    }

    /// C# `InstructionSpillWidth` (:4278)。
    pub(crate) fn instruction_spill_width(statement: Option<&SemanticStatement>) -> Option<i64> {
        let statement = statement?;
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if !matches!(name.as_ref(), "store.compound" | "store.unknown") || *access_width <= 0 {
            return None;
        }
        let divisor = if arguments.len() == 4
            || (arguments.len() == 3
                && matches!(&arguments[2].kind, SemanticExpressionKind::Local { .. }))
        {
            2
        } else {
            1
        };
        Some(*access_width as i64 / divisor)
    }

    /// C# `WebSources` (:1491)。
    pub(crate) fn web_sources(
        web: i32,
        webs: &HashMap<i32, Vec<SemanticExpression>>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<SemanticExpression> {
        let mut start = web;
        for _depth in 0..8 {
            if webs.contains_key(&start) {
                break;
            }
            let Some(definition) = definitions.get(&start) else {
                break;
            };
            let SemanticExpressionKind::Local { id, .. } = &definition.kind else {
                break;
            };
            start = *id;
        }
        if !webs.contains_key(&start) {
            return Vec::new();
        }
        let mut sources: Vec<SemanticExpression> = Vec::new();
        let mut visited: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = vec![start];
        while let Some(id) = pending.pop() {
            if !visited.insert(id) {
                continue;
            }
            if visited.len() > 256 {
                return Vec::new();
            }
            let Some(values) = webs.get(&id) else {
                continue;
            };
            for value in values {
                let mut current = value.clone();
                for _depth in 0..8 {
                    let SemanticExpressionKind::Local { id: local_id, .. } = &current.kind else {
                        break;
                    };
                    if webs.contains_key(local_id) {
                        break;
                    }
                    let Some(definition) = definitions.get(local_id) else {
                        break;
                    };
                    if !matches!(definition.kind, SemanticExpressionKind::Local { .. }) {
                        break;
                    }
                    current = (**definition).clone();
                }
                if let SemanticExpressionKind::Local { id: nested, .. } = &current.kind
                    && webs.contains_key(nested)
                {
                    pending.push(*nested);
                } else {
                    sources.push(value.clone());
                }
            }
        }
        sources
    }

    /// NOTE(port): C# 用引用相等（`ReferenceEqualityComparer`）建集合；Rust 的 `Walk`
    /// 会为 store 实参新建 `Arc`，这里改为值相等集合（式子值相同时同效，重复式子可能
    /// 略宽）。
    /// C# `FrameBasePositions` (:1559)。
    pub(crate) fn frame_base_positions(
        statement: &SemanticStatement,
        spills: &[((i32, i64), SemanticExpression)],
    ) -> HashSet<SemanticExpression> {
        let mut bases: HashSet<SemanticExpression> = HashSet::new();
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                for argument in arguments.iter() {
                    if matches!(argument.kind, SemanticExpressionKind::Local { .. })
                        && !spills
                            .iter()
                            .any(|(_, spill_value)| spill_value == argument)
                    {
                        bases.insert(argument.clone());
                    }
                }
            }
            SemanticStatementKind::Assign { target, .. } => {
                let mut root: SemanticExpression = (**target).clone();
                while let SemanticExpressionKind::Field {
                    receiver: Some(receiver),
                    ..
                } = &root.kind
                {
                    root = (**receiver).clone();
                }
                bases.insert(root);
            }
            _ => {}
        }
        for node in SemanticExpressionWalk::all_statement(statement) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &node.kind
                && !arguments.is_empty()
                && (Self::is_load(name) || name.as_ref() == "load.compound_part")
                && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
            {
                bases.insert(arguments[0].clone());
            }
        }
        bases
    }
}

impl StackSlotForwarding {
    /// C# `StillReadThroughAPointer` (:670)。`remaining` 在 Rust 侧是
    /// `OriginFrameNodes::pointer_form_reads` 的 `OperationMatchKey` 集（C# 为
    /// `HashSet<SsaOperation>` 引用集），按值身份比对。
    pub(crate) fn still_read_through_a_pointer(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        remaining: &HashSet<
            crate::analysis::specialization::runtime_specializer::OperationMatchKey,
        >,
    ) -> bool {
        if remaining.is_empty() {
            return false;
        }
        let Some(facts) = OriginScope::current() else {
            return false;
        };
        let Some(types) = OriginScope::current_types() else {
            return false;
        };
        let Some(store) = OriginFrameNodes::store_operation(&facts, statement) else {
            return false;
        };
        let frame = OriginSemanticFrame::for_frame(&facts, &types, method);
        frame
            .indirect_readers_of(&store)
            .iter()
            .any(|operation| remaining.contains(&operation_match_key(operation)))
    }

    /// C# `RemoveDeadFrameStores` (:685)。`rewritten` 是调用方持有的块改写表；
    /// `forwarded` 参数在 C# 原式里未被使用（仅签名携带）。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn remove_dead_frame_stores(
        working: &SemanticMethod,
        rewritten: &mut HashMap<i32, SemanticBlock>,
        _forwarded: &HashSet<(i32, i64)>,
        frame_locals: &mut HashMap<i32, bool>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        bound_handed_out_reads: bool,
        escaped: &EscapedFrameSlots,
        own_read_floors: Option<&khymics_core::FxIndexMap<i32, i64>>,
    ) -> i32 {
        let mut blocks: HashMap<i32, SemanticBlock> = HashMap::new();
        for block in &working.blocks {
            let updated = rewritten
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.clone());
            blocks.insert(block.id, updated);
        }
        let mut candidates: HashMap<i32, i64> = HashMap::new();
        fn add_candidate_range(candidates: &mut HashMap<i32, i64>, slot: (i32, i64), span: i64) {
            let end = slot.1 + span;
            candidates
                .entry(slot.0)
                .and_modify(|existing| *existing = (*existing).max(end))
                .or_insert(end);
        }
        for statement in blocks.values().flat_map(|block| block.statements.iter()) {
            for (slot, _) in Self::collect_spills(statement) {
                if Self::is_frame_slot(slot, definitions, frame_locals) {
                    add_candidate_range(&mut candidates, slot, 64);
                    let resolved = Self::resolved_slot(slot, definitions);
                    if resolved != slot {
                        add_candidate_range(&mut candidates, resolved, 64);
                    }
                }
            }
            if let Some((block_slot, block_size)) =
                Self::try_dead_block_write(statement, definitions)
                && Self::is_frame_slot(block_slot, definitions, frame_locals)
            {
                let span = block_size.max(64);
                add_candidate_range(&mut candidates, block_slot, span);
                let resolved = Self::resolved_slot(block_slot, definitions);
                if resolved != block_slot {
                    add_candidate_range(&mut candidates, resolved, span);
                }
            }
        }
        if candidates.is_empty() {
            return 0;
        }

        let mut lowest_read: HashMap<i32, i64> = HashMap::new();
        fn note_local(
            lowest_read: &mut HashMap<i32, i64>,
            candidates: &HashMap<i32, i64>,
            local: i32,
            offset: i64,
        ) {
            if candidates.contains_key(&local) {
                lowest_read
                    .entry(local)
                    .and_modify(|floor| *floor = (*floor).min(offset))
                    .or_insert(offset);
            }
        }
        for node in blocks
            .values()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            match &node.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.compound" | "load.unknown") => {
                    if let Some((read_local, read_offset, _)) =
                        Self::try_load_location(&node, definitions)
                    {
                        note_local(&mut lowest_read, &candidates, read_local, read_offset);
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref().starts_with("call.") => {
                    for argument in arguments.iter() {
                        if let Some((handed_local, handed_offset)) =
                            Self::try_address_slot(argument, Some(definitions))
                        {
                            note_local(&mut lowest_read, &candidates, handed_local, handed_offset);
                        }
                    }
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    structure_return,
                    ..
                } => {
                    let mut handed: Vec<SemanticExpression> = Vec::new();
                    if let Some(receiver) = receiver {
                        handed.push((**receiver).clone());
                    }
                    handed.extend(arguments.iter().cloned());
                    if let Some(buffer) = structure_return {
                        handed.push((**buffer).clone());
                    }
                    for argument in &handed {
                        if let Some((handed_local, handed_offset)) =
                            Self::try_address_slot(argument, Some(definitions))
                        {
                            note_local(&mut lowest_read, &candidates, handed_local, handed_offset);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(floors) = own_read_floors {
            for (local, floor) in floors {
                note_local(&mut lowest_read, &candidates, *local, *floor);
            }
        }

        let mut groups: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        for statement in blocks.values().flat_map(|block| block.statements.iter()) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                groups.entry(*id).or_default().push((**value).clone());
            }
        }
        let address_webs: HashMap<i32, Vec<SemanticExpression>> = groups
            .into_iter()
            .filter(|(id, values)| values.len() > 1 && !definitions.contains_key(id))
            .collect();
        let block_list: Vec<SemanticBlock> = blocks.values().cloned().collect();
        let successors =
            super::semantic_reachability::SemanticReachability::liveness_successors(&block_list);

        // NOTE(port): C# 用 Lazy 只在真要问时才算经指针读集；这里提前算一次（结果相同，
        // 只是无候选死写时多算一趟）。
        let pointer_reads = match OriginScope::current() {
            Some(facts) => OriginFrameNodes::pointer_form_reads(&facts, working),
            None => HashSet::default(),
        };

        let mut live_in: HashMap<i32, HashSet<(i32, i64)>> =
            blocks.keys().map(|id| (*id, HashSet::new())).collect();
        let mut order = Self::reverse_post_order(working);
        order.reverse();
        let mut changed = true;
        let mut guard: usize = 0;
        while changed && guard < blocks.len() * 4 + 4 {
            guard += 1;
            changed = false;
            for ordered in &order {
                let Some(block) = blocks.get(&ordered.id) else {
                    continue;
                };
                let mut live: HashSet<(i32, i64)> = HashSet::new();
                if let Some(block_successors) = successors.get(&block.id) {
                    for successor in block_successors {
                        if let Some(incoming) = live_in.get(successor) {
                            live.extend(incoming.iter().copied());
                        }
                    }
                }
                for index in (0..block.statements.len()).rev() {
                    let mut dead_store: Option<bool> = None;
                    Self::transfer_backward(
                        &block.statements[index],
                        &mut live,
                        &candidates,
                        definitions,
                        lookup,
                        context,
                        bound_handed_out_reads,
                        &mut dead_store,
                        Some(&address_webs),
                        Some(&lowest_read),
                    );
                }
                let previous = live_in.get(&block.id).cloned().unwrap_or_default();
                if previous != live {
                    live_in.insert(block.id, live);
                    changed = true;
                }
            }
        }

        let mut removed: i32 = 0;
        let block_ids: Vec<i32> = blocks.keys().copied().collect();
        for block_id in block_ids {
            let Some(block) = blocks.get(&block_id).cloned() else {
                continue;
            };
            let mut live: HashSet<(i32, i64)> = HashSet::new();
            if let Some(block_successors) = successors.get(&block.id) {
                for successor in block_successors {
                    if let Some(incoming) = live_in.get(successor) {
                        live.extend(incoming.iter().copied());
                    }
                }
            }
            let mut dead: HashSet<usize> = HashSet::new();
            for index in (0..block.statements.len()).rev() {
                let statement = &block.statements[index];
                let spills = Self::collect_spills(statement);
                let spill_candidate = !spills.is_empty()
                    && spills
                        .iter()
                        .all(|(slot, _)| candidates.contains_key(&slot.0))
                    && !spills.iter().any(|(slot, _)| {
                        escaped.stored_away(*slot)
                            || escaped.stored_away(Self::resolved_slot(*slot, definitions))
                    })
                    && (bound_handed_out_reads
                        || !spills
                            .iter()
                            .any(|(_, value)| Self::is_zero_or_placeholder(value)))
                    && !Self::still_read_through_a_pointer(statement, working, &pointer_reads);
                let block_write_candidate = spills.is_empty()
                    && bound_handed_out_reads
                    && Self::try_dead_block_write(statement, definitions).is_some_and(
                        |(block_write_slot, _)| {
                            candidates.contains_key(&block_write_slot.0)
                                && !escaped.stored_away(block_write_slot)
                                && !escaped
                                    .stored_away(Self::resolved_slot(block_write_slot, definitions))
                                && !Self::still_read_through_a_pointer(
                                    statement,
                                    working,
                                    &pointer_reads,
                                )
                        },
                    );
                let candidate = spill_candidate || block_write_candidate;
                let mut dead_store: Option<bool> = None;
                Self::transfer_backward(
                    statement,
                    &mut live,
                    &candidates,
                    definitions,
                    lookup,
                    context,
                    bound_handed_out_reads,
                    &mut dead_store,
                    Some(&address_webs),
                    Some(&lowest_read),
                );
                if candidate && dead_store == Some(true) {
                    dead.insert(index);
                }
            }
            if dead.is_empty() {
                continue;
            }
            let kept: Vec<SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !dead.contains(index))
                .map(|(_, statement)| statement.clone())
                .collect();
            removed += dead.len() as i32;
            rewritten.insert(
                block.id,
                SemanticBlock {
                    id: block.id,
                    statements: Arc::from(kept),
                    exception_successors: block.exception_successors.clone(),
                },
            );
        }
        removed
    }

    /// NOTE(port): C# 的 `RuntimeOperation.Box` 臂 (:1163) 依赖 core 缺失的
    /// `RuntimeIntrinsic.Operation` 字段，略去（其余臂照常）。`dead_store` 对应 C#
    /// 的 `Action<bool>? deadStore` 回调：`Some(true)` 表示这次写全死。
    /// C# `TransferBackward` (:1096)。
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn transfer_backward(
        statement: &SemanticStatement,
        live: &mut HashSet<(i32, i64)>,
        candidates: &HashMap<i32, i64>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        bound_handed_out_reads: bool,
        dead_store: &mut Option<bool>,
        address_webs: Option<&HashMap<i32, Vec<SemanticExpression>>>,
        lowest_read: Option<&HashMap<i32, i64>>,
    ) {
        fn mark_live(
            live: &mut HashSet<(i32, i64)>,
            candidates: &HashMap<i32, i64>,
            local: i32,
            start: i64,
            end: i64,
        ) {
            let limit = candidates
                .get(&local)
                .copied()
                .map_or(end, |candidate_end| end.min(candidate_end));
            let mut cell = StackSlotForwarding::align_down(start);
            while cell < limit {
                live.insert((local, cell));
                cell += 8;
            }
        }
        fn web_slots(
            address: &SemanticExpression,
            address_webs: Option<&HashMap<i32, Vec<SemanticExpression>>>,
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
            candidates: &HashMap<i32, i64>,
        ) -> Vec<(i32, i64)> {
            let SemanticExpressionKind::Local { id, .. } = &address.kind else {
                return Vec::new();
            };
            let Some(webs) = address_webs else {
                return Vec::new();
            };
            let values = StackSlotForwarding::web_sources(*id, webs, definitions);
            if values.is_empty() {
                return Vec::new();
            }
            let mut slots: Vec<(i32, i64)> = Vec::new();
            for value in &values {
                if let Some((local, offset)) =
                    StackSlotForwarding::try_address_slot(value, Some(definitions))
                    && candidates.contains_key(&local)
                {
                    slots.push((local, offset));
                }
            }
            for value in &values {
                if let SemanticExpressionKind::Local { id: root, .. } = &value.kind
                    && candidates.contains_key(root)
                    && slots.iter().any(|slot| slot.0 == *root)
                {
                    slots.push((*root, 0));
                }
            }
            slots
        }
        fn mark_outgoing_arguments(
            live: &mut HashSet<(i32, i64)>,
            candidates: &HashMap<i32, i64>,
            lowest_read: Option<&HashMap<i32, i64>>,
        ) {
            for local in candidates.keys() {
                let bound = lowest_read
                    .and_then(|map| map.get(local).copied())
                    .unwrap_or(i64::MAX);
                mark_live(
                    live,
                    candidates,
                    *local,
                    0,
                    if bound == i64::MAX {
                        bound
                    } else {
                        StackSlotForwarding::align_down(bound)
                    },
                );
            }
        }

        let spills = Self::collect_spills(statement);
        if !spills.is_empty() {
            let mut all_dead = true;
            for (written, value) in &spills {
                let width = Self::kill_width(statement, value, written.1, lookup, context);
                let resolved = Self::resolved_slot(*written, definitions);
                let slot_list: Vec<(i32, i64)> = if resolved == *written {
                    vec![*written]
                } else {
                    vec![*written, resolved]
                };
                for slot in slot_list {
                    if !candidates.contains_key(&slot.0) {
                        continue;
                    }
                    let start = slot.1;
                    let end = slot.1 + width;
                    let mut cell = Self::align_down(start);
                    while cell < end {
                        if live.contains(&(slot.0, cell)) {
                            all_dead = false;
                        }
                        cell += 8;
                    }
                    let mut cell = Self::align_up(start);
                    while cell + 8 <= end {
                        live.remove(&(slot.0, cell));
                        cell += 8;
                    }
                }
            }
            *dead_store = Some(all_dead);
        }

        let bases = Self::frame_base_positions(statement, &spills);
        for expression in SemanticExpressionWalk::all_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(expression.ty, TypeConstraint::ManagedValue { .. })
                        && candidates.contains_key(id)
                        && !bases.contains(&*expression) =>
                {
                    mark_live(live, candidates, *id, 0, i64::MAX);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if !arguments.is_empty()
                    && (Self::is_load(name) || name.as_ref() == "load.compound_part") =>
                {
                    let load_span =
                        (FrameByteIntervals::conservative_load_width(&expression, lookup, context)
                            as i64)
                            .max(Self::whole_value_read_bytes(&expression, lookup, context));
                    if let Some((load_local, mut load_offset)) =
                        Self::try_load_base(&arguments[0], definitions)
                        && candidates.contains_key(&load_local)
                    {
                        if arguments.len() >= 2
                            && let Some(displacement) = Self::try_constant(&arguments[1])
                        {
                            load_offset += displacement;
                        }
                        mark_live(
                            live,
                            candidates,
                            load_local,
                            load_offset,
                            load_offset + load_span,
                        );
                    }
                    if let SemanticExpressionKind::Local { id: raw_base, .. } = &arguments[0].kind
                        && candidates.contains_key(raw_base)
                        && Self::try_load_base(&arguments[0], definitions)
                            .is_none_or(|(resolved_base, _)| resolved_base != *raw_base)
                    {
                        let raw_offset = if arguments.len() >= 2 {
                            Self::try_constant(&arguments[1]).unwrap_or(0)
                        } else {
                            0
                        };
                        mark_live(
                            live,
                            candidates,
                            *raw_base,
                            raw_offset,
                            raw_offset + load_span,
                        );
                    }
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    ..
                } => {
                    for (index, address) in arguments.iter().enumerate() {
                        if let Some((local, offset)) =
                            Self::try_address_slot(address, Some(definitions))
                            && candidates.contains_key(&local)
                        {
                            if !bound_handed_out_reads {
                                mark_live(live, candidates, local, offset, i64::MAX);
                            } else if !Self::is_out_argument(&expression, index) {
                                let end = Self::try_callee_read_bytes(
                                    &expression,
                                    index,
                                    lookup,
                                    context,
                                )
                                .map_or(i64::MAX, |measured| offset + measured);
                                mark_live(live, candidates, local, offset, end);
                            }
                        } else if let SemanticExpressionKind::Local { id: frame, .. } =
                            &address.kind
                            && candidates.contains_key(frame)
                            && let Some(bytes) =
                                Self::try_callee_read_bytes(&expression, index, lookup, context)
                        {
                            mark_live(live, candidates, *frame, 0, bytes);
                        } else {
                            for (web_local, web_offset) in
                                web_slots(address, address_webs, definitions, candidates)
                            {
                                let end = if !bound_handed_out_reads {
                                    i64::MAX
                                } else if Self::is_out_argument(&expression, index) {
                                    web_offset
                                } else {
                                    Self::try_callee_read_bytes(&expression, index, lookup, context)
                                        .map_or(i64::MAX, |web_bytes| web_offset + web_bytes)
                                };
                                mark_live(live, candidates, web_local, web_offset, end);
                            }
                        }
                        let _ = parameter_types;
                    }
                    if let Some(receiver) = receiver {
                        if let Some((receiver_local, receiver_offset)) =
                            Self::try_address_slot(receiver, Some(definitions))
                            && candidates.contains_key(&receiver_local)
                        {
                            mark_live(live, candidates, receiver_local, receiver_offset, i64::MAX);
                        } else if let Some((bare_local, bare_extent)) =
                            Self::bare_value_receiver_slot(
                                &expression,
                                Some(definitions),
                                lookup,
                                context,
                            )
                            && candidates.contains_key(&bare_local)
                        {
                            mark_live(live, candidates, bare_local, 0, bare_extent);
                        } else {
                            for (web_local, web_offset) in
                                web_slots(receiver, address_webs, definitions, candidates)
                            {
                                mark_live(live, candidates, web_local, web_offset, i64::MAX);
                            }
                        }
                    }
                    if Self::has_unbound_outgoing_arguments(&expression, lookup) {
                        mark_outgoing_arguments(live, candidates, lowest_read);
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    members,
                    ..
                } if members.is_empty() => {
                    for (index, argument) in arguments.iter().enumerate() {
                        let measured_read = parameter_types.get(index).and_then(|parameter| {
                            Self::try_parameter_read_bytes(parameter, lookup, context)
                        });
                        if let Some((local, offset)) =
                            Self::try_address_slot(argument, Some(definitions))
                            && candidates.contains_key(&local)
                        {
                            let end = if bound_handed_out_reads {
                                offset + measured_read.unwrap_or(Self::UNSIZED_STACK_ARGUMENT_BYTES)
                            } else {
                                i64::MAX
                            };
                            mark_live(live, candidates, local, offset, end);
                        } else if let SemanticExpressionKind::Local { id: frame, .. } =
                            &argument.kind
                            && candidates.contains_key(frame)
                            && let Some(bytes) = measured_read
                        {
                            mark_live(live, candidates, *frame, 0, bytes);
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if Self::block_access(&expression).is_some() => {
                    let (source, size) = Self::block_access(&expression).expect("block access");
                    let mut block_write_dead = false;
                    if let Some((written_block_slot, written_block_size)) =
                        Self::try_dead_block_write(statement, definitions)
                    {
                        let mut is_frame_target = false;
                        block_write_dead = true;
                        let resolved_block_slot =
                            Self::resolved_slot(written_block_slot, definitions);
                        let slot_list: Vec<(i32, i64)> =
                            if resolved_block_slot == written_block_slot {
                                vec![written_block_slot]
                            } else {
                                vec![written_block_slot, resolved_block_slot]
                            };
                        for slot in slot_list {
                            if !candidates.contains_key(&slot.0) {
                                continue;
                            }
                            is_frame_target = true;
                            let start = slot.1;
                            let end = slot.1 + written_block_size;
                            let mut cell = Self::align_down(start);
                            while cell < end {
                                if live.contains(&(slot.0, cell)) {
                                    block_write_dead = false;
                                }
                                cell += 8;
                            }
                            let mut cell = Self::align_up(start);
                            while cell + 8 <= end {
                                live.remove(&(slot.0, cell));
                                cell += 8;
                            }
                        }
                        if !is_frame_target {
                            block_write_dead = false;
                        }
                        *dead_store = Some(block_write_dead);
                    }
                    if !block_write_dead
                        && let Some(source_expr) = &source
                        && let Some((source_local, source_offset)) =
                            Self::block_source_slot(source_expr, definitions)
                        && candidates.contains_key(&source_local)
                    {
                        mark_live(
                            live,
                            candidates,
                            source_local,
                            source_offset,
                            source_offset + size,
                        );
                    }
                    let _ = name;
                    let _ = arguments;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if !name.as_ref().starts_with("load.")
                    && !name.as_ref().starts_with("store.")
                    && !name.as_ref().starts_with("ptr.")
                    && !name.as_ref().starts_with("arm64.")
                    && !name.as_ref().starts_with("metadata.") =>
                {
                    for argument in arguments.iter() {
                        if let Some((local, offset)) =
                            Self::try_address_slot(argument, Some(definitions))
                            && candidates.contains_key(&local)
                        {
                            let end = if bound_handed_out_reads {
                                offset + Self::UNSIZED_STACK_ARGUMENT_BYTES
                            } else {
                                i64::MAX
                            };
                            mark_live(live, candidates, local, offset, end);
                        } else if name.as_ref().starts_with("call.")
                            && matches!(&argument.kind, SemanticExpressionKind::Local { preferred_name: Some(preferred), id, .. } if preferred.as_ref() == "sp" && candidates.contains_key(id))
                        {
                            let SemanticExpressionKind::Local { id: frame_root, .. } =
                                &argument.kind
                            else {
                                unreachable!()
                            };
                            let end = if bound_handed_out_reads {
                                Self::UNSIZED_STACK_ARGUMENT_BYTES
                            } else {
                                i64::MAX
                            };
                            mark_live(live, candidates, *frame_root, 0, end);
                        } else {
                            for (web_local, web_offset) in
                                web_slots(argument, address_webs, definitions, candidates)
                            {
                                let end = if bound_handed_out_reads {
                                    web_offset + Self::UNSIZED_STACK_ARGUMENT_BYTES
                                } else {
                                    i64::MAX
                                };
                                mark_live(live, candidates, web_local, web_offset, end);
                            }
                        }
                    }
                    if FrameCopyPropagation::may_read_stack_arguments(&expression) {
                        mark_outgoing_arguments(live, candidates, lowest_read);
                    }
                }
                _ => {}
            }
        }
    }
}

impl StackSlotForwarding {
    const STORED_REACH: i64 = 256;

    /// C# `CollectByRefEscapedLocals` (:3001)。
    pub(crate) fn collect_byref_escaped_locals(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> EscapedFrameSlots {
        let cfg = SemanticCfg::build(method, None);
        let mut handed_out_sites: HashMap<i32, Vec<(i32, i32)>> = HashMap::new();
        let mut read_back_sites: HashMap<i32, Vec<(i32, i32)>> = HashMap::new();
        let mut stored_targets: Vec<((i32, i64), Option<(i32, i64)>)> = Vec::new();
        let mut suffix_from: HashMap<i32, i64> = HashMap::new();
        let mut ranges: Vec<(i32, i64, i64)> = Vec::new();
        let definitions = SemanticDefinitions::collect(method);
        let context_owned = method.method.declaring_type.clone();
        let context: Option<&TypeKey> = Some(&context_owned);

        fn add_site(
            into: &mut HashMap<i32, Vec<(i32, i32)>>,
            local: i32,
            block_id: i32,
            statement_index: i32,
        ) {
            into.entry(local)
                .or_default()
                .push((block_id, statement_index));
        }
        fn mark(
            expression: &SemanticExpression,
            into: &mut HashMap<i32, Vec<(i32, i32)>>,
            block_id: i32,
            statement_index: i32,
        ) {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => {
                    add_site(into, *id, block_id, statement_index);
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if matches!(operator.as_ref(), "+" | "-") => {
                    mark(left, into, block_id, statement_index);
                    mark(right, into, block_id, statement_index);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.as_ref().starts_with("ptr.") || name.as_ref() == "arm64.add" => {
                    for argument in arguments.iter() {
                        mark(argument, into, block_id, statement_index);
                    }
                }
                _ => {}
            }
        }

        // Visit / Inspect 以自由函数递归实现，状态经参数包传递（C# 为闭包局部函数）。
        struct EscapeVisitor<'a> {
            handed_out_sites: &'a mut HashMap<i32, Vec<(i32, i32)>>,
            read_back_sites: &'a mut HashMap<i32, Vec<(i32, i32)>>,
            stored_targets: &'a mut Vec<((i32, i64), Option<(i32, i64)>)>,
            suffix_from: &'a mut HashMap<i32, i64>,
            ranges: &'a mut Vec<(i32, i64, i64)>,
            definitions: &'a IndexMap<i32, Arc<SemanticExpression>>,
            lookup: Option<&'a dyn IInstanceFieldLookup>,
            context: Option<&'a TypeKey>,
            current_block_id: i32,
            current_statement_index: i32,
        }
        impl EscapeVisitor<'_> {
            fn mark_address(&mut self, expression: &SemanticExpression) {
                if let Some((local, offset)) =
                    StackSlotForwarding::try_address_slot(expression, Some(self.definitions))
                {
                    add_site(
                        self.handed_out_sites,
                        local,
                        self.current_block_id,
                        self.current_statement_index,
                    );
                    self.suffix_from
                        .entry(local)
                        .and_modify(|start| *start = (*start).min(offset))
                        .or_insert(offset);
                    return;
                }
                if let SemanticExpressionKind::Local {
                    id, preferred_name, ..
                } = &expression.kind
                    && !matches!(
                        preferred_name.as_ref().map(|name| name.as_ref()),
                        Some("sp" | "wsp")
                    )
                    && !StackSlotForwarding::is_frame_allocation(expression, Some(self.definitions))
                {
                    add_site(
                        self.handed_out_sites,
                        *id,
                        self.current_block_id,
                        self.current_statement_index,
                    );
                    self.suffix_from.insert(*id, 0);
                }
            }

            fn mark_structure_return(
                &mut self,
                expression: &SemanticExpression,
                returned: &TypeConstraint,
            ) {
                if let TypeConstraint::ManagedValue { ty: key, .. } = returned
                    && let Some(size) = self
                        .lookup
                        .and_then(|lookup| lookup.unboxed_instance_size(key, self.context))
                        .filter(|size| *size > 0)
                    && let Some((local, offset)) =
                        StackSlotForwarding::try_address_slot(expression, Some(self.definitions))
                {
                    self.ranges.push((local, offset, offset + size as i64));
                    return;
                }
                self.mark_address(expression);
            }

            fn mark_reload(&mut self, expression: &SemanticExpression) {
                mark(
                    expression,
                    self.read_back_sites,
                    self.current_block_id,
                    self.current_statement_index,
                );
            }

            fn visit(&mut self, statement: &SemanticStatement) {
                match &statement.kind {
                    SemanticStatementKind::Assign { target, value } => {
                        if !matches!(target.kind, SemanticExpressionKind::Local { .. }) {
                            self.inspect(target);
                        }
                        self.inspect(value);
                    }
                    SemanticStatementKind::Expression { value } => self.inspect(value),
                    SemanticStatementKind::Return { value: Some(value) } => self.inspect(value),
                    SemanticStatementKind::Throw { value, .. } => self.inspect(value),
                    SemanticStatementKind::IndirectBranch { target } => self.inspect(target),
                    SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                        for argument in arguments.iter() {
                            self.inspect(argument);
                        }
                        for value in StackSlotForwarding::stored_values(statement) {
                            if let Some((local, offset)) = StackSlotForwarding::try_address_slot(
                                &value,
                                Some(self.definitions),
                            ) {
                                let holder =
                                    StackSlotForwarding::holder_slot(statement, self.definitions);
                                self.stored_targets.push(((local, offset), holder));
                                if let SemanticExpressionKind::Local { id, .. } = &value.kind
                                    && *id != local
                                {
                                    self.stored_targets.push(((*id, 0), holder));
                                }
                            }
                        }
                    }
                    SemanticStatementKind::ConditionalBranch { condition, .. } => {
                        self.inspect(condition)
                    }
                    _ => {}
                }
            }

            fn inspect(&mut self, expression: &SemanticExpression) {
                match &expression.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        structure_return,
                        arguments,
                        ..
                    } => {
                        if let Some(receiver) = receiver {
                            if let Some((bare_local, bare_extent)) =
                                StackSlotForwarding::bare_value_receiver_slot(
                                    expression,
                                    Some(self.definitions),
                                    self.lookup,
                                    self.context,
                                )
                            {
                                self.ranges.push((bare_local, 0, bare_extent));
                            } else {
                                self.mark_address(receiver);
                            }
                            self.inspect(receiver);
                        }
                        if let Some(structure_return) = structure_return {
                            self.mark_structure_return(structure_return, &expression.ty);
                            self.inspect(structure_return);
                        }
                        for (index, argument) in arguments.iter().enumerate() {
                            if let Some((bare_local, bare_extent)) =
                                StackSlotForwarding::bare_by_ref_argument_slot(
                                    expression,
                                    index,
                                    Some(self.definitions),
                                    self.lookup,
                                    self.context,
                                )
                            {
                                self.ranges.push((bare_local, 0, bare_extent));
                            } else {
                                self.mark_address(argument);
                            }
                            self.inspect(argument);
                        }
                    }
                    SemanticExpressionKind::NewObject { arguments, .. } => {
                        for argument in arguments.iter() {
                            self.mark_address(argument);
                            self.inspect(argument);
                        }
                    }
                    SemanticExpressionKind::NewArray {
                        length,
                        extra_lengths,
                        elements,
                        ..
                    } => {
                        self.inspect(length);
                        for extra in extra_lengths.iter() {
                            self.inspect(extra);
                        }
                        for element in elements.iter() {
                            self.inspect(element);
                        }
                    }
                    SemanticExpressionKind::AddressOf { target } => {
                        self.mark_address(target);
                        self.inspect(target);
                    }
                    SemanticExpressionKind::Dereference { pointer } => {
                        self.mark_reload(pointer);
                        self.inspect(pointer);
                    }
                    SemanticExpressionKind::Await { expression: inner } => self.inspect(inner),
                    SemanticExpressionKind::StackAlloc { count, .. } => self.inspect(count),
                    SemanticExpressionKind::Lambda { .. } => {
                        for inner in expression.body_statements() {
                            self.visit(inner);
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        structure_return,
                        ..
                    } => {
                        let is_load = name.as_ref().starts_with("load.");
                        let passthrough = is_load
                            || name.as_ref().starts_with("store.")
                            || name.as_ref().starts_with("ptr.");
                        if is_load && !arguments.is_empty() {
                            self.mark_reload(&arguments[0]);
                        }
                        for argument in arguments.iter() {
                            if !passthrough {
                                self.mark_address(argument);
                            }
                            self.inspect(argument);
                        }
                        if let Some(unresolved_return) = structure_return {
                            self.mark_address(unresolved_return);
                            self.inspect(unresolved_return);
                        }
                    }
                    SemanticExpressionKind::Binary { left, right, .. } => {
                        self.inspect(left);
                        self.inspect(right);
                    }
                    SemanticExpressionKind::Unary { operand, .. } => self.inspect(operand),
                    SemanticExpressionKind::Field {
                        receiver: Some(target),
                        ..
                    } => self.inspect(target),
                    SemanticExpressionKind::ArrayElement {
                        array,
                        index,
                        second,
                        extra_indices,
                    } => {
                        self.inspect(array);
                        self.inspect(index);
                        if let Some(trailing) = second {
                            self.inspect(trailing);
                        }
                        for extra in extra_indices.iter() {
                            self.inspect(extra);
                        }
                    }
                    _ => {}
                }
            }
        }

        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let mut visitor = EscapeVisitor {
                    handed_out_sites: &mut handed_out_sites,
                    read_back_sites: &mut read_back_sites,
                    stored_targets: &mut stored_targets,
                    suffix_from: &mut suffix_from,
                    ranges: &mut ranges,
                    definitions: &definitions,
                    lookup,
                    context,
                    current_block_id: block.id,
                    current_statement_index: index as i32,
                };
                visitor.visit(statement);
            }
        }

        let mut locals: HashSet<i32> = HashSet::new();
        for (local_id, outs) in &handed_out_sites {
            let Some(reads) = read_back_sites.get(local_id) else {
                continue;
            };
            let mut reached = false;
            'outer: for (out_block, out_idx) in outs {
                for (read_block, read_idx) in reads {
                    if cfg.can_reach_statement_after(
                        *out_block,
                        *out_idx,
                        *read_block,
                        *read_idx,
                        true,
                    ) {
                        reached = true;
                        break 'outer;
                    }
                }
            }
            if reached {
                locals.insert(*local_id);
            }
        }

        let stored_ranges = Self::stored_ranges(method, &stored_targets, &definitions);
        ranges.extend(stored_ranges.iter().copied());
        EscapedFrameSlots {
            locals,
            suffix_from,
            ranges,
            stored: Some(stored_ranges),
        }
    }

    /// C# `StoredValues` (:3585)。
    pub(crate) fn stored_values(statement: &SemanticStatement) -> Vec<SemanticExpression> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return Vec::new();
        };
        if arguments.len() < 2 {
            return Vec::new();
        }
        if arguments.len() >= 3 && Self::try_constant(&arguments[arguments.len() - 1]).is_some() {
            arguments[..arguments.len() - 2].to_vec()
        } else {
            arguments[..arguments.len() - 1].to_vec()
        }
    }

    /// C# `HolderSlot` (:3363)。
    pub(crate) fn holder_slot(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind else {
            return None;
        };
        if arguments.len() < 3 {
            return None;
        }
        let displacement = Self::try_constant(&arguments[arguments.len() - 1])?;
        let (local, offset) = Self::try_base_slot(&arguments[arguments.len() - 2], definitions)?;
        Some((local, offset + displacement))
    }

    /// C# `TryBaseSlot` (:3373)。
    pub(crate) fn try_base_slot(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(i32, i64)> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
            let Some(defined) = definitions.get(id) else {
                return Some((*id, 0));
            };
            return match Self::try_address_slot(defined, Some(definitions)) {
                Some(slot) => Some(slot),
                None => Some((*id, 0)),
            };
        }
        Self::try_address_slot(expression, Some(definitions))
    }

    /// C# `StoredRanges` (:3402)。
    pub(crate) fn stored_ranges(
        method: &SemanticMethod,
        targets: &[((i32, i64), Option<(i32, i64)>)],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i64, i64)> {
        let mut result: Vec<(i32, i64, i64)> = Vec::new();
        if targets.is_empty() {
            return result;
        }
        let statements: Vec<SemanticStatement> = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter().cloned())
            .collect();
        let handed = Self::handed_frame_addresses(&statements, definitions);
        for (target, holder) in targets {
            let extent = match holder {
                Some(slot)
                    if !handed.iter().any(|address| {
                        address.0 == slot.0
                            && address.1 <= slot.1
                            && slot.1 < address.1 + Self::STORED_REACH
                    }) =>
                {
                    Self::dereference_extent(&statements, *slot, definitions)
                }
                _ => Self::STORED_REACH,
            };
            result.push((target.0, target.1, target.1 + extent));
        }
        result
    }

    /// C# `HandedFrameAddresses` (:3431)。
    pub(crate) fn handed_frame_addresses(
        statements: &[SemanticStatement],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(i32, i64)> {
        fn hand(
            handed: &mut Vec<(i32, i64)>,
            argument: &SemanticExpression,
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        ) {
            if let Some(slot) = StackSlotForwarding::try_address_slot(argument, Some(definitions)) {
                handed.push(slot);
            }
        }
        let mut handed: Vec<(i32, i64)> = Vec::new();
        for statement in statements {
            for expression in SemanticExpressionWalk::all_statement(statement) {
                match &expression.kind {
                    SemanticExpressionKind::Call {
                        receiver,
                        structure_return,
                        arguments,
                        ..
                    } => {
                        if let Some(receiver) = receiver {
                            hand(&mut handed, receiver, definitions);
                        }
                        if let Some(structure_return) = structure_return {
                            hand(&mut handed, structure_return, definitions);
                        }
                        for argument in arguments.iter() {
                            hand(&mut handed, argument, definitions);
                        }
                    }
                    SemanticExpressionKind::NewObject { arguments, .. } => {
                        for argument in arguments.iter() {
                            hand(&mut handed, argument, definitions);
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        structure_return,
                        ..
                    } if !name.as_ref().starts_with("load.")
                        && !name.as_ref().starts_with("ptr.")
                        && !name.as_ref().starts_with("il2cpp.write_barrier")
                        && expression.runtime_operation()
                            != Some(super::runtime_operations::RuntimeOperation::WriteBarrier) =>
                    {
                        for argument in arguments.iter() {
                            hand(&mut handed, argument, definitions);
                        }
                        if let Some(unresolved_return) = structure_return {
                            hand(&mut handed, unresolved_return, definitions);
                        }
                    }
                    _ => {}
                }
            }
        }
        handed
    }

    /// C# `DereferenceExtent` (:3495)。
    pub(crate) fn dereference_extent(
        statements: &[SemanticStatement],
        holder: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> i64 {
        fn is_holder_load(
            expression: &SemanticExpression,
            holder: (i32, i64),
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        ) -> bool {
            let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &expression.kind
            else {
                return false;
            };
            if !name.as_ref().starts_with("load.") || !matches!(arguments.len(), 1 | 2) {
                return false;
            }
            let Some((local, offset)) =
                StackSlotForwarding::try_base_slot(&arguments[0], definitions)
            else {
                return false;
            };
            if local != holder.0 {
                return false;
            }
            let displacement = if arguments.len() == 2 {
                match StackSlotForwarding::try_constant(&arguments[1]) {
                    Some(value) => value,
                    None => return false,
                }
            } else {
                0
            };
            offset + displacement == holder.1
        }
        fn is_pointer(
            expression: &SemanticExpression,
            holder: (i32, i64),
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        ) -> bool {
            if is_holder_load(expression, holder, definitions) {
                return true;
            }
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && let Some(defined) = definitions.get(id)
            {
                return is_holder_load(defined, holder, definitions);
            }
            false
        }
        fn use_expr(
            expression: &SemanticExpression,
            as_base: bool,
            displacement: i64,
            width: i64,
            holder: (i32, i64),
            definitions: &IndexMap<i32, Arc<SemanticExpression>>,
            extent: &mut i64,
            other: &mut bool,
        ) {
            if is_pointer(expression, holder, definitions) {
                if as_base {
                    *extent = (*extent).max(displacement + width);
                } else {
                    *other = true;
                }
                return;
            }
            match &expression.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } if name.as_ref().starts_with("load.") && matches!(arguments.len(), 1 | 2) => {
                    let at = if arguments.len() == 2 {
                        StackSlotForwarding::try_constant(&arguments[1]).unwrap_or(0)
                    } else {
                        0
                    };
                    let width = if *access_width > 0 {
                        *access_width as i64
                    } else {
                        16
                    };
                    use_expr(
                        &arguments[0],
                        true,
                        at,
                        width,
                        holder,
                        definitions,
                        extent,
                        other,
                    );
                    if arguments.len() == 2 {
                        use_expr(
                            &arguments[1],
                            false,
                            0,
                            0,
                            holder,
                            definitions,
                            extent,
                            other,
                        );
                    }
                    return;
                }
                SemanticExpressionKind::Local { .. } => return,
                _ => {}
            }
            for child in SemanticExpressionWalk::children(expression) {
                use_expr(&child, false, 0, 0, holder, definitions, extent, other);
            }
        }

        let mut extent: i64 = 0;
        let mut other = false;
        for statement in statements {
            match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && is_holder_load(value, holder, definitions) =>
                {
                    continue;
                }
                SemanticStatementKind::StoreIntrinsic {
                    arguments,
                    access_width,
                    ..
                } if arguments.len() >= 3 => {
                    let width = if arguments.len() > 3 {
                        2 * (*access_width as i64).max(1)
                    } else if *access_width > 0 {
                        *access_width as i64
                    } else {
                        16
                    };
                    let displacement =
                        StackSlotForwarding::try_constant(&arguments[arguments.len() - 1])
                            .unwrap_or(0);
                    use_expr(
                        &arguments[arguments.len() - 2],
                        true,
                        displacement,
                        width,
                        holder,
                        definitions,
                        &mut extent,
                        &mut other,
                    );
                    for value in &arguments[..arguments.len() - 2] {
                        use_expr(
                            value,
                            false,
                            0,
                            0,
                            holder,
                            definitions,
                            &mut extent,
                            &mut other,
                        );
                    }
                    continue;
                }
                _ => {}
            }
            for root in SemanticExpressionWalk::roots(statement) {
                use_expr(
                    &root,
                    false,
                    0,
                    0,
                    holder,
                    definitions,
                    &mut extent,
                    &mut other,
                );
            }
        }
        if other || extent == 0 {
            Self::STORED_REACH
        } else {
            extent
        }
    }
}

impl StackSlotForwarding {
    /// C# `CollectUniqueSpills` (:3620)。返回 `(unique, field_backed)`。
    pub(crate) fn collect_unique_spills(
        method: &SemanticMethod,
        escaped: &EscapedFrameSlots,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
    ) -> (
        HashMap<(i32, i64), SemanticExpression>,
        HashMap<(i32, i64), SemanticExpression>,
    ) {
        let definitions = SemanticDefinitions::collect(method);
        let mut spills: HashMap<(i32, i64), SemanticExpression> = HashMap::new();
        let mut ambiguous: HashSet<(i32, i64)> = HashSet::new();
        let mut frame_locals = Self::seed_stack_pointer_locals(method);
        let mut written: HashSet<(i32, i64)> = HashSet::new();
        let mut field_backed: HashMap<(i32, i64), SemanticExpression> = HashMap::new();
        let mut current_block_id: Option<i32> = None;
        let mut assigned_in_block: HashMap<i32, SemanticExpression> = HashMap::new();
        for block in &method.blocks {
            if current_block_id != Some(block.id) {
                current_block_id = Some(block.id);
                assigned_in_block.clear();
            }
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigned_in_block.insert(*id, (**value).clone());
                }
                for (slot, value) in Self::collect_spills(statement) {
                    written.insert(slot);
                    if escaped.blocks(slot)
                        || !Self::is_frame_slot(slot, &definitions, &mut frame_locals)
                    {
                        continue;
                    }
                    if let Some(existing) = spills.get(&slot).cloned() {
                        if Self::is_zero_or_placeholder(&existing)
                            && !Self::is_zero_or_placeholder(&value)
                        {
                            spills.insert(slot, value);
                            continue;
                        }
                        if !Self::is_zero_or_placeholder(&existing)
                            && Self::is_zero_or_placeholder(&value)
                        {
                            continue;
                        }
                        if Self::same_spill_value(&existing, &value) {
                            continue;
                        }
                        if Self::is_reload_of_slot(
                            &value,
                            slot,
                            &definitions,
                            assignments,
                            Some(&existing),
                            Some(&assigned_in_block),
                        ) {
                            continue;
                        }
                        if Self::is_reload_of_slot(
                            &existing,
                            slot,
                            &definitions,
                            assignments,
                            Some(&value),
                            None,
                        ) {
                            spills.insert(slot, value);
                            continue;
                        }
                        ambiguous.insert(slot);
                        continue;
                    }
                    spills.insert(slot, value);
                }
            }
        }

        for slot in ambiguous {
            spills.remove(&slot);
            if let Some(field) = Self::try_field_backed_spill(method, slot, &definitions) {
                field_backed.insert(slot, field);
            }
        }

        let spill_keys: Vec<(i32, i64)> = spills.keys().copied().collect();
        for slot in spill_keys {
            let Some(value) = spills.get(&slot).cloned() else {
                continue;
            };
            let reads = Self::value_frame_reads(&value, &definitions);
            let hit = reads.iter().any(|(read_local, read_offset, _)| {
                written.iter().any(|other| {
                    other.0 == *read_local
                        && other.1 < *read_offset + 16
                        && *read_offset < other.1 + 16
                })
            });
            if hit {
                spills.remove(&slot);
            }
        }
        (spills, field_backed)
    }

    /// C# `TryFieldBackedSpill` (:4352)。
    pub(crate) fn try_field_backed_spill(
        method: &SemanticMethod,
        slot: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let mut recovered: Option<SemanticExpression> = None;
        let mut matched: i32 = 0;
        for block in &method.blocks {
            let mut stores: Vec<(SemanticExpression, SemanticExpression)> = Vec::new();
            let mut spilled: Vec<SemanticExpression> = Vec::new();
            for statement in block.statements.iter() {
                if let Some((stored, location)) = Self::try_instance_store(statement, definitions) {
                    stores.push((location, stored));
                }
                for (found, value) in Self::collect_spills(statement) {
                    if found == slot {
                        spilled.push(value);
                    }
                }
            }
            for value in &spilled {
                let Some(location) = Self::try_matching_instance_store(&stores, value, definitions)
                else {
                    continue;
                };
                matched += 1;
                let Some(current) = &recovered else {
                    recovered = Some(location);
                    continue;
                };
                if !Self::same_recovered_location(current, &location) {
                    if matches!(location.kind, SemanticExpressionKind::Field { .. })
                        && !matches!(current.kind, SemanticExpressionKind::Field { .. })
                    {
                        recovered = Some(location);
                        continue;
                    }
                    if matches!(current.kind, SemanticExpressionKind::Field { .. })
                        && !matches!(location.kind, SemanticExpressionKind::Field { .. })
                    {
                        continue;
                    }
                    return None;
                }
            }
        }

        if let Some(recovered_value) = &recovered
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &recovered_value.kind
            && name.as_ref() == "load.unknown"
            && !arguments.is_empty()
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && *id == slot.0
        {
            if arguments.len() < 2
                || Self::try_constant(&arguments[1]).is_some_and(|offset| offset == slot.1)
            {
                return None;
            }
        }
        if matched >= 2 { recovered } else { None }
    }

    /// C# `TryInstanceStore` (:5014)。返回 `(value, recovered)`。
    pub(crate) fn try_instance_store(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(SemanticExpression, SemanticExpression)> {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && matches!(target.kind, SemanticExpressionKind::Field { .. })
        {
            return Some(((**value).clone(), (**target).clone()));
        }
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if arguments.len() < 2 || name.as_ref() != "store.unknown" {
            return None;
        }
        let value = arguments[0].clone();
        let address = &arguments[1];
        if matches!(address.kind, SemanticExpressionKind::Local { .. })
            && Self::is_frame_allocation(address, Some(definitions))
        {
            return None;
        }
        // C# recovered 是 load.unknown(address[, 位移])，不含被存值（arguments[0]）。
        let recovered_arguments: Vec<SemanticExpression> = if arguments.len() >= 3 {
            vec![arguments[1].clone(), arguments[2].clone()]
        } else {
            vec![arguments[1].clone()]
        };
        let recovered = SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("load.unknown"),
                arguments: Arc::from(recovered_arguments),
                access: None,
                is_slot_address: false,
                access_width: *access_width,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            value.ty.clone(),
            statement.evidence.clone(),
        );
        Some((value, recovered))
    }

    /// C# `TryMatchingInstanceStore` (:5061)。
    pub(crate) fn try_matching_instance_store(
        stores: &[(SemanticExpression, SemanticExpression)],
        spilled: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        for (location, stored) in stores {
            if Self::same_or_defined(spilled, stored, definitions) {
                return Some(location.clone());
            }
        }
        None
    }

    /// C# `SameRecoveredLocation` (:5080)。
    pub(crate) fn same_recovered_location(
        left: &SemanticExpression,
        right: &SemanticExpression,
    ) -> bool {
        if matches!(left.kind, SemanticExpressionKind::Field { .. })
            && matches!(right.kind, SemanticExpressionKind::Field { .. })
            && Self::same_field(left, right)
        {
            return true;
        }
        if let (
            SemanticExpressionKind::RuntimeIntrinsic {
                name: left_name,
                arguments: left_args,
                ..
            },
            SemanticExpressionKind::RuntimeIntrinsic {
                name: right_name,
                arguments: right_args,
                ..
            },
        ) = (&left.kind, &right.kind)
            && left_name.as_ref() == "load.unknown"
            && right_name.as_ref() == "load.unknown"
            && left_args.len() == right_args.len()
            && !left_args.is_empty()
            && Self::same_address(&left_args[0], &right_args[0])
        {
            return left_args.len() < 2 || left_args[1] == right_args[1];
        }
        false
    }

    /// C# `SameAddress` (:5093)。
    pub(crate) fn same_address(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        Self::same_spill_value(left, right)
            || match (&left.kind, &right.kind) {
                (
                    SemanticExpressionKind::Parameter { index: a, .. },
                    SemanticExpressionKind::Parameter { index: b, .. },
                ) => a == b,
                _ => false,
            }
    }

    /// C# `SameOrDefined` (:5099)。`Deref`/`StructurallyEqual` 的 Rust 签名收 `&Arc`，
    /// 这里包一层临时 `Arc`。
    pub(crate) fn same_or_defined(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if Self::same_spill_value(left, right) || left == right {
            return true;
        }
        let left_arc = Arc::new(left.clone());
        let right_arc = Arc::new(right.clone());
        if SemanticDefinitions::structurally_equal(&left_arc, &right_arc) {
            return true;
        }
        let a = SemanticDefinitions::deref(&left_arc, definitions);
        let b = SemanticDefinitions::deref(&right_arc, definitions);
        Self::same_spill_value(&a, &b) || a == b || SemanticDefinitions::structurally_equal(&a, &b)
    }

    /// C# `SameField` (:5118)。
    pub(crate) fn same_field(left: &SemanticExpression, right: &SemanticExpression) -> bool {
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
        if left_key.name != right_key.name
            || left_static != right_static
            || left_key.declaring_type != right_key.declaring_type
        {
            return false;
        }
        match (left_receiver, right_receiver) {
            (None, None) => true,
            (Some(left_param), Some(right_param)) => match (&left_param.kind, &right_param.kind) {
                (
                    SemanticExpressionKind::Parameter { index: a, .. },
                    SemanticExpressionKind::Parameter { index: b, .. },
                ) => a == b,
                (
                    SemanticExpressionKind::Local { id: a, .. },
                    SemanticExpressionKind::Local { id: b, .. },
                ) => a == b,
                _ => false,
            },
            _ => false,
        }
    }

    /// C# `SpillConsumed` (:5130)。
    pub(crate) fn spill_consumed(
        statement: &SemanticStatement,
        consumed: &HashSet<(i32, i64)>,
    ) -> bool {
        let spills = Self::collect_spills(statement);
        if spills.is_empty()
            || spills
                .iter()
                .any(|(_, value)| Self::is_zero_or_placeholder(value))
        {
            return false;
        }
        spills.iter().any(|(slot, _)| consumed.contains(slot))
    }
}

impl StackSlotForwarding {
    /// C# `AnalyzeReachingSpills` (:4666)。
    pub(crate) fn analyze_reaching_spills(
        method: &SemanticMethod,
        tracked: &HashSet<(i32, i64)>,
        field_backed: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> HashMap<i32, HashMap<(i32, i64), SpillReach>> {
        let mut predecessors: HashMap<i32, Vec<i32>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in &method.blocks {
            for successor in super::semantic_reachability::SemanticReachability::successors(block) {
                if let Some(list) = predecessors.get_mut(&successor) {
                    list.push(block.id);
                }
            }
        }

        let none_map = |tracked: &HashSet<(i32, i64)>| -> HashMap<(i32, i64), SpillReach> {
            tracked
                .iter()
                .map(|slot| (*slot, SpillReach::None))
                .collect()
        };
        let mut incoming: HashMap<i32, HashMap<(i32, i64), SpillReach>> = method
            .blocks
            .iter()
            .map(|block| (block.id, none_map(tracked)))
            .collect();
        let mut outgoing: HashMap<i32, HashMap<(i32, i64), SpillReach>> = method
            .blocks
            .iter()
            .map(|block| (block.id, none_map(tracked)))
            .collect();

        let mut changed = true;
        let mut guard: usize = 0;
        while changed && guard < method.blocks.len() * 4 {
            guard += 1;
            changed = false;
            for block in &method.blocks {
                let joined = Self::join_preds(
                    predecessors.get(&block.id).cloned().unwrap_or_default(),
                    &outgoing,
                    tracked,
                );
                let previous_incoming = incoming.get(&block.id).cloned().unwrap_or_default();
                if !Self::same_reach_spill(&joined, &previous_incoming, tracked) {
                    incoming.insert(block.id, joined.clone());
                    changed = true;
                }
                let mut next = Self::copy_reach(&joined, tracked);
                let stores = Self::collect_block_instance_stores(block, definitions);
                for statement in block.statements.iter() {
                    Self::apply_spills(
                        statement,
                        &mut next,
                        tracked,
                        &stores,
                        field_backed,
                        definitions,
                    );
                }
                let previous_outgoing = outgoing.get(&block.id).cloned().unwrap_or_default();
                if !Self::same_reach_spill(&next, &previous_outgoing, tracked) {
                    outgoing.insert(block.id, next);
                    changed = true;
                }
            }
        }
        incoming
    }

    /// C# `JoinPreds` (:4728)。
    pub(crate) fn join_preds(
        preds: Vec<i32>,
        outgoing: &HashMap<i32, HashMap<(i32, i64), SpillReach>>,
        tracked: &HashSet<(i32, i64)>,
    ) -> HashMap<(i32, i64), SpillReach> {
        if preds.is_empty() {
            return tracked
                .iter()
                .map(|slot| (*slot, SpillReach::None))
                .collect();
        }
        let first = outgoing.get(&preds[0]).cloned().unwrap_or_else(|| {
            tracked
                .iter()
                .map(|slot| (*slot, SpillReach::None))
                .collect()
        });
        let mut joined = Self::copy_reach(&first, tracked);
        for predecessor in &preds[1..] {
            let Some(reach) = outgoing.get(predecessor) else {
                continue;
            };
            for slot in tracked {
                let left = joined.get(slot).copied().unwrap_or(SpillReach::None);
                let right = reach.get(slot).copied().unwrap_or(SpillReach::None);
                joined.insert(*slot, Self::join_reach(left, right));
            }
        }
        joined
    }

    /// C# `JoinReach` (:4760)。
    pub(crate) fn join_reach(left: SpillReach, right: SpillReach) -> SpillReach {
        if left == right {
            left
        } else {
            SpillReach::Mixed
        }
    }

    /// C# `SameReach(...SpillReach...)` (:4763)。
    pub(crate) fn same_reach_spill(
        left: &HashMap<(i32, i64), SpillReach>,
        right: &HashMap<(i32, i64), SpillReach>,
        tracked: &HashSet<(i32, i64)>,
    ) -> bool {
        tracked.iter().all(|slot| {
            left.get(slot).copied().unwrap_or(SpillReach::None)
                == right.get(slot).copied().unwrap_or(SpillReach::None)
        })
    }

    /// C# `CopyReach` (:4779)。
    pub(crate) fn copy_reach(
        source: &HashMap<(i32, i64), SpillReach>,
        tracked: &HashSet<(i32, i64)>,
    ) -> HashMap<(i32, i64), SpillReach> {
        tracked
            .iter()
            .map(|slot| (*slot, source.get(slot).copied().unwrap_or(SpillReach::None)))
            .collect()
    }

    /// C# `CollectBlockInstanceStores` (:4786)。
    pub(crate) fn collect_block_instance_stores(
        block: &SemanticBlock,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Vec<(SemanticExpression, SemanticExpression)> {
        let mut stores: Vec<(SemanticExpression, SemanticExpression)> = Vec::new();
        for statement in block.statements.iter() {
            if let Some((stored, location)) = Self::try_instance_store(statement, definitions) {
                stores.push((location, stored));
            }
        }
        stores
    }

    /// C# `ApplySpills` (:4802)。
    pub(crate) fn apply_spills(
        statement: &SemanticStatement,
        reach: &mut HashMap<(i32, i64), SpillReach>,
        tracked: &HashSet<(i32, i64)>,
        stores: &[(SemanticExpression, SemanticExpression)],
        field_backed: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        for (slot, value) in Self::collect_spills(statement) {
            if !tracked.contains(&slot) {
                continue;
            }
            let classified = Self::classify_spill(slot, &value, stores, field_backed, definitions);
            reach.insert(slot, classified);
        }
    }

    /// C# `ClassifySpill` (:4821)。
    pub(crate) fn classify_spill(
        slot: (i32, i64),
        value: &SemanticExpression,
        stores: &[(SemanticExpression, SemanticExpression)],
        field_backed: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> SpillReach {
        let Some(field) = field_backed.get(&slot) else {
            return SpillReach::Other;
        };
        let Some(location) = Self::try_matching_instance_store(stores, value, definitions) else {
            return SpillReach::Other;
        };
        if !Self::same_recovered_location(&location, field) {
            return SpillReach::Other;
        }
        SpillReach::Field
    }
}

impl StackSlotForwarding {
    /// C# `AnalyzeUniqueAvailability` (:3849)。
    /// NOTE(port): C# 的实例字段 `t_rewrittenSlots` 改为显式参数 `rewritten_slots`。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn analyze_unique_availability(
        method: &SemanticMethod,
        unique: &HashMap<(i32, i64), SemanticExpression>,
        rewritten_slots: &HashMap<(i32, i64), i64>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        stability: Option<&SpillStability>,
        frame_locals: &mut HashMap<i32, bool>,
        multi_def_frame_locals: &HashSet<i32>,
    ) -> HashMap<i32, HashMap<(i32, i64), UniqueReach>> {
        let mut incoming: HashMap<i32, HashMap<(i32, i64), UniqueReach>> = HashMap::new();
        if unique.is_empty() && rewritten_slots.is_empty() {
            return incoming;
        }

        let mut predecessors: HashMap<i32, Vec<(i32, bool)>> = method
            .blocks
            .iter()
            .map(|block| (block.id, Vec::new()))
            .collect();
        for block in &method.blocks {
            for successor in
                super::semantic_reachability::SemanticReachability::statement_successors(block)
            {
                if let Some(list) = predecessors.get_mut(&successor)
                    && !list.contains(&(block.id, false))
                {
                    list.push((block.id, false));
                }
            }
            for handler in block.exception_successors.iter().copied() {
                if let Some(list) = predecessors.get_mut(&handler)
                    && !list.contains(&(block.id, true))
                {
                    list.push((block.id, true));
                }
            }
        }

        let mut held_by: HashMap<i32, Vec<(i32, i64)>> = HashMap::new();
        for (slot, value) in unique {
            SemanticExpressionWalk::for_each_ref(value, &mut |node| {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind
                    && !definitions.contains_key(id)
                {
                    held_by.entry(*id).or_default().push(*slot);
                }
            });
        }

        let order = Self::reverse_post_order(method);
        let dominators = Self::compute_dominators(method, &order, &predecessors);
        let local_def_blocks = Self::collect_local_def_blocks(method);
        let mut outgoing: HashMap<i32, HashMap<(i32, i64), UniqueReach>> = HashMap::new();
        let caller_written: HashSet<(i32, i64)> = unique
            .keys()
            .copied()
            .filter(|slot| Self::is_caller_written(*slot, definitions))
            .collect();
        // SpillStability::mark_changed 收 Arc 值表：包一层（同一批 Arc 跨调用复用）。
        let unique_arcs: HashMap<(i32, i64), Arc<SemanticExpression>> = unique
            .iter()
            .map(|(slot, value)| (*slot, Arc::new(value.clone())))
            .collect();

        let mut changed = true;
        let mut guard: usize = 0;
        while changed && guard < method.blocks.len() * 4 + 4 {
            guard += 1;
            changed = false;
            for block in &order {
                let mut joined: HashMap<(i32, i64), UniqueReach> = HashMap::new();
                if block.id == method.entry_block_id {
                    for slot in &caller_written {
                        joined.insert(*slot, UniqueReach::Other);
                    }
                }
                let mut merged_any = block.id == method.entry_block_id;
                let block_predecessors = predecessors.get(&block.id).cloned().unwrap_or_default();
                for (predecessor, is_exception) in &block_predecessors {
                    let reaching: HashMap<(i32, i64), UniqueReach>;
                    if *is_exception {
                        let Some(pred_in) = incoming.get(predecessor).cloned() else {
                            continue;
                        };
                        let mut reaching_map = pred_in.clone();
                        if let Some(pred_out) = outgoing.get(predecessor).cloned() {
                            for (slot, out_reach) in &pred_out {
                                let in_reach =
                                    pred_in.get(slot).copied().unwrap_or(UniqueReach::Untouched);
                                if *out_reach != in_reach {
                                    reaching_map.insert(*slot, UniqueReach::Other);
                                }
                            }
                        }
                        reaching = reaching_map;
                    } else {
                        let Some(out) = outgoing.get(predecessor).cloned() else {
                            continue;
                        };
                        reaching = out;
                    }

                    if !merged_any {
                        for (slot, reach) in &reaching {
                            joined.insert(*slot, *reach);
                        }
                        merged_any = true;
                        continue;
                    }

                    let all_keys: HashSet<(i32, i64)> =
                        joined.keys().chain(reaching.keys()).copied().collect();
                    for slot in all_keys {
                        let left = joined.get(&slot).copied().unwrap_or(UniqueReach::Untouched);
                        let right = reaching
                            .get(&slot)
                            .copied()
                            .unwrap_or(UniqueReach::Untouched);
                        if left == right {
                            joined.insert(slot, left);
                        } else if !*is_exception
                            && ((left == UniqueReach::Unique && right == UniqueReach::Untouched)
                                || (left == UniqueReach::Untouched && right == UniqueReach::Unique))
                            && !caller_written.contains(&slot)
                            && unique.get(&slot).is_some_and(|unique_val| {
                                Self::value_dominates_block(
                                    unique_val,
                                    block.id,
                                    &dominators,
                                    &local_def_blocks,
                                )
                            })
                        {
                            joined.insert(slot, UniqueReach::Unique);
                        } else {
                            joined.insert(slot, UniqueReach::Other);
                        }
                    }
                }

                incoming.insert(block.id, joined.clone());
                let mut next = joined.clone();
                let mut assigned_in_block: HashMap<i32, SemanticExpression> = HashMap::new();
                for (index, statement) in block.statements.iter().enumerate() {
                    if matches!(statement.kind, SemanticStatementKind::MemoryFence { .. }) {
                        for key in unique.keys() {
                            next.insert(*key, UniqueReach::Other);
                        }
                        continue;
                    }
                    if let SemanticStatementKind::Assign { target, value } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        assigned_in_block.insert(*id, (**value).clone());
                    }

                    let spills = Self::collect_spills(statement);
                    if !spills.is_empty() {
                        Self::apply_unique_spill_transfer(
                            statement,
                            &spills,
                            &mut next,
                            unique,
                            rewritten_slots,
                            definitions,
                            assignments,
                            lookup,
                            context,
                            &assigned_in_block,
                        );
                    } else if Self::may_write_frame(
                        statement,
                        definitions,
                        frame_locals,
                        Some(multi_def_frame_locals),
                    ) {
                        let keys: Vec<(i32, i64)> = unique.keys().copied().collect();
                        for slot in keys {
                            if Self::is_frame_slot(slot, definitions, frame_locals) {
                                next.insert(slot, UniqueReach::Other);
                            }
                        }
                    }

                    for node in SemanticExpressionWalk::all_statement(statement) {
                        if let SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } = &node.kind
                            && matches!(
                                name.as_ref(),
                                "call.memcpy"
                                    | "memcpy"
                                    | "call.memmove"
                                    | "memmove"
                                    | "call.memset"
                                    | "memset"
                            )
                            && !arguments.is_empty()
                        {
                            let destination = &arguments[0];
                            if let Some((dst_local, dst_offset)) =
                                Self::try_address_slot(destination, Some(definitions))
                            {
                                let keys: Vec<(i32, i64)> = unique.keys().copied().collect();
                                for slot in keys {
                                    if slot.0 == dst_local && slot.1 >= dst_offset {
                                        next.insert(slot, UniqueReach::Other);
                                    }
                                }
                            } else if let SemanticExpressionKind::Local { id, .. } =
                                &destination.kind
                            {
                                let keys: Vec<(i32, i64)> = unique.keys().copied().collect();
                                for slot in keys {
                                    if slot.0 == *id {
                                        next.insert(slot, UniqueReach::Other);
                                    }
                                }
                            }
                        }
                    }

                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && let Some(stale) = held_by.get(id).cloned()
                    {
                        for slot in stale {
                            next.insert(slot, UniqueReach::Other);
                        }
                    }

                    if let Some(stability) = stability {
                        let writes = stability.writes_at(block.id, index as i32);
                        stability.mark_changed(&writes, &unique_arcs, &mut next, None);
                    }
                }

                let previous = outgoing.get(&block.id).cloned();
                if previous.is_none_or(|previous| !Self::same_reach_unique(&previous, &next)) {
                    outgoing.insert(block.id, next);
                    changed = true;
                }
            }
        }
        incoming
    }

    /// C# `ComputeDominators` (:3748)。
    pub(crate) fn compute_dominators(
        method: &SemanticMethod,
        order: &[SemanticBlock],
        predecessors: &HashMap<i32, Vec<(i32, bool)>>,
    ) -> HashMap<i32, HashSet<i32>> {
        let all: HashSet<i32> = order.iter().map(|block| block.id).collect();
        let mut dominators: HashMap<i32, HashSet<i32>> =
            order.iter().map(|block| (block.id, all.clone())).collect();
        if dominators.contains_key(&method.entry_block_id) {
            dominators.insert(
                method.entry_block_id,
                HashSet::from([method.entry_block_id]),
            );
        }
        let mut changed = true;
        while changed {
            changed = false;
            for block in order {
                if block.id == method.entry_block_id {
                    continue;
                }
                let Some(preds) = predecessors.get(&block.id) else {
                    continue;
                };
                if preds.is_empty() {
                    continue;
                }
                let mut merged: Option<HashSet<i32>> = None;
                for (pred_id, _) in preds {
                    let Some(pred_dom) = dominators.get(pred_id) else {
                        continue;
                    };
                    match &mut merged {
                        None => merged = Some(pred_dom.clone()),
                        Some(current) => {
                            current.retain(|id| pred_dom.contains(id));
                        }
                    }
                }
                let mut merged = merged.unwrap_or_default();
                merged.insert(block.id);
                if dominators.get(&block.id) != Some(&merged) {
                    dominators.insert(block.id, merged);
                    changed = true;
                }
            }
        }
        dominators
    }

    /// C# `CollectLocalDefBlocks` (:3804)。
    pub(crate) fn collect_local_def_blocks(method: &SemanticMethod) -> HashMap<i32, HashSet<i32>> {
        let mut map: HashMap<i32, HashSet<i32>> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    map.entry(*id).or_default().insert(block.id);
                }
            }
        }
        map
    }

    /// C# `ValueDominatesBlock` (:3826)。
    pub(crate) fn value_dominates_block(
        value: &SemanticExpression,
        target_block: i32,
        dominators: &HashMap<i32, HashSet<i32>>,
        local_def_blocks: &HashMap<i32, HashSet<i32>>,
    ) -> bool {
        let Some(dom_set) = dominators.get(&target_block) else {
            return false;
        };
        let mut dominates = true;
        SemanticExpressionWalk::for_each_ref(value, &mut |node| {
            if dominates
                && let SemanticExpressionKind::Local { id, .. } = &node.kind
                && let Some(def_blocks) = local_def_blocks.get(id)
                && !def_blocks
                    .iter()
                    .any(|def_block| *def_block != target_block && dom_set.contains(def_block))
            {
                dominates = false;
            }
        });
        dominates
    }

    /// C# `IsCallerWritten` (:4098)。
    pub(crate) fn is_caller_written(
        slot: (i32, i64),
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        definitions.get(&slot.0).is_some_and(|defined| {
            FramePointerAddressFolding::stack_allocation_offset(defined, definitions, 0)
                .is_some_and(|allocation| allocation + slot.1 >= 0)
        })
    }

    /// C# `SameReach(...UniqueReach...)` (:4105)。
    pub(crate) fn same_reach_unique(
        left: &HashMap<(i32, i64), UniqueReach>,
        right: &HashMap<(i32, i64), UniqueReach>,
    ) -> bool {
        let keys: HashSet<(i32, i64)> = left.keys().chain(right.keys()).copied().collect();
        keys.iter().all(|slot| {
            left.get(slot).copied().unwrap_or(UniqueReach::Untouched)
                == right.get(slot).copied().unwrap_or(UniqueReach::Untouched)
        })
    }

    /// NOTE(port): C# 是实例方法，读实例字段 `t_rewrittenSlots`；Rust 改为显式参数
    /// `rewritten_slots`。`ReferenceEquals(value, expected)` 一臂靠值相等近似
    /// （槽表里的值与 unique 表同一来源时值相等必然同源；同值不同源时 C# 走
    /// `SameSpillValue`，结果相同）。
    /// C# `ApplyUniqueSpillTransfer` (:4125)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply_unique_spill_transfer(
        statement: &SemanticStatement,
        spills: &[((i32, i64), SemanticExpression)],
        reach: &mut HashMap<(i32, i64), UniqueReach>,
        unique: &HashMap<(i32, i64), SemanticExpression>,
        rewritten_slots: &HashMap<(i32, i64), i64>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        assigned_in_block: &HashMap<i32, SemanticExpression>,
    ) {
        for (slot, value) in spills {
            let width = Self::spill_width(Some(statement), value, lookup, context);
            for (tracked, expected) in unique {
                if tracked.0 != slot.0 {
                    continue;
                }
                if tracked == slot {
                    if Self::is_zero_or_placeholder(value) {
                        reach.insert(*slot, UniqueReach::Other);
                    } else if Self::same_spill_value(value, expected) {
                        reach.insert(*slot, UniqueReach::Unique);
                    } else if !Self::is_reload_of_slot(
                        value,
                        *slot,
                        definitions,
                        assignments,
                        Some(expected),
                        Some(assigned_in_block),
                    ) {
                        reach.insert(*slot, UniqueReach::Other);
                    }
                    continue;
                }
                if spills.iter().any(|(other_slot, _)| other_slot == tracked) {
                    continue;
                }
                let tracked_width = Self::spill_width(None, expected, lookup, context);
                if slot.1 < tracked.1 + tracked_width && tracked.1 < slot.1 + width {
                    let covered = slot.1 <= tracked.1
                        && tracked.1 + tracked_width <= slot.1 + width
                        && !Self::is_zero_or_placeholder(value);
                    reach.insert(
                        *tracked,
                        if covered {
                            UniqueReach::Covered
                        } else {
                            UniqueReach::Other
                        },
                    );
                }
            }

            if rewritten_slots.is_empty() {
                continue;
            }
            for (tracked, tracked_width) in rewritten_slots {
                if tracked.0 != slot.0 {
                    continue;
                }
                if tracked == slot {
                    reach.insert(*tracked, UniqueReach::Other);
                } else if !spills.iter().any(|(other_slot, _)| other_slot == tracked)
                    && slot.1 < tracked.1 + tracked_width
                    && tracked.1 < slot.1 + width
                {
                    let covered = slot.1 <= tracked.1
                        && tracked.1 + tracked_width <= slot.1 + width
                        && !Self::is_zero_or_placeholder(value);
                    reach.insert(
                        *tracked,
                        if covered {
                            UniqueReach::Covered
                        } else {
                            UniqueReach::Other
                        },
                    );
                }
            }
        }
    }

    /// C# `RewrittenSlots` (:4219)。
    pub(crate) fn rewritten_slots(
        method: &SemanticMethod,
        unique: &HashMap<(i32, i64), SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
    ) -> HashMap<(i32, i64), i64> {
        let mut widths: HashMap<(i32, i64), i64> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for (slot, value) in Self::collect_spills(statement) {
                if unique.contains_key(&slot) || Self::is_zero_or_placeholder(&value) {
                    continue;
                }
                let width = Self::spill_width(Some(statement), &value, lookup, context);
                widths
                    .entry(slot)
                    .and_modify(|current| *current = (*current).max(width))
                    .or_insert(width);
            }
        }
        widths
    }
}

/// 被调用方可能改写过的帧槽。C# `EscapedFrameSlots` (StackSlotForwarding.cs:8323)。
#[derive(Clone, Debug, Default)]
pub(crate) struct EscapedFrameSlots {
    pub locals: HashSet<i32>,
    pub suffix_from: HashMap<i32, i64>,
    pub ranges: Vec<(i32, i64, i64)>,
    pub stored: Option<Vec<(i32, i64, i64)>>,
}

impl EscapedFrameSlots {
    /// 地址被存进内存的那段：之后任何时候都可能经那根指针被读，上面的写都不是死写。
    pub(crate) fn stored_away(&self, slot: (i32, i64)) -> bool {
        self.stored.as_ref().is_some_and(|ranges| {
            ranges
                .iter()
                .any(|range| range.0 == slot.0 && slot.1 >= range.1 && slot.1 < range.2)
        })
    }

    pub(crate) fn blocks(&self, slot: (i32, i64)) -> bool {
        if self.locals.contains(&slot.0)
            && slot.1 >= self.suffix_from.get(&slot.0).copied().unwrap_or(0)
        {
            return true;
        }
        self.ranges
            .iter()
            .any(|range| range.0 == slot.0 && slot.1 >= range.1 && slot.1 < range.2)
    }
}

/// unique 表在某个程序点上的可见部分。C# `AvailableUniqueSpills` (StackSlotForwarding.cs:4288)。
#[derive(Debug)]
pub(crate) struct AvailableUniqueSpills {
    unique: Arc<HashMap<(i32, i64), SemanticExpression>>,
    // NOTE(port): C# 里 reach 与 ApplyCore 的 `available` 字典是同一对象（`SpillStability.MarkChanged`
    // 改 `available` 时这里立即可见）；Rust 用共享的 Arc<RefCell<..>> 复刻这份别名。
    reach: Arc<std::cell::RefCell<HashMap<(i32, i64), UniqueReach>>>,
    blocked: Arc<std::cell::RefCell<HashSet<(i32, i64)>>>,
}

impl AvailableUniqueSpills {
    #[allow(dead_code)]
    pub(crate) fn new(
        unique: Arc<HashMap<(i32, i64), SemanticExpression>>,
        reach: HashMap<(i32, i64), UniqueReach>,
        blocked: Arc<std::cell::RefCell<HashSet<(i32, i64)>>>,
    ) -> Self {
        Self {
            unique,
            reach: Arc::new(std::cell::RefCell::new(reach)),
            blocked,
        }
    }

    /// 与 `ApplyCore` 的 `available` 表共享同一份 reach（见结构体上的 NOTE(port)）。
    pub(crate) fn new_shared(
        unique: Arc<HashMap<(i32, i64), SemanticExpression>>,
        reach: Arc<std::cell::RefCell<HashMap<(i32, i64), UniqueReach>>>,
        blocked: Arc<std::cell::RefCell<HashSet<(i32, i64)>>>,
    ) -> Self {
        Self {
            unique,
            reach,
            blocked,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn keys(&self) -> Vec<(i32, i64)> {
        let reach = self.reach.borrow();
        self.unique
            .keys()
            .filter(|key| {
                reach.get(*key).copied().unwrap_or(UniqueReach::Untouched) == UniqueReach::Unique
            })
            .copied()
            .collect()
    }

    #[allow(dead_code)]
    pub(crate) fn values(&self) -> Vec<SemanticExpression> {
        self.keys()
            .iter()
            .map(|key| self.unique[key].clone())
            .collect()
    }

    #[allow(dead_code)]
    pub(crate) fn count(&self) -> usize {
        self.keys().len()
    }

    pub(crate) fn contains_key(&self, key: (i32, i64)) -> bool {
        self.try_get_value(key).is_some()
    }

    /// 这一位移上有过溅写，哪怕当前读点把它当成占位、不能拿来替换。
    pub(crate) fn occupies(&self, key: (i32, i64)) -> bool {
        self.unique.contains_key(&key)
            || self
                .reach
                .borrow()
                .get(&key)
                .copied()
                .unwrap_or(UniqueReach::Untouched)
                == UniqueReach::Other
    }

    /// 此刻这一位移上的字节属于一次盖住它的更宽的写。
    pub(crate) fn covered(&self, key: (i32, i64)) -> bool {
        self.reach
            .borrow()
            .get(&key)
            .copied()
            .unwrap_or(UniqueReach::Untouched)
            == UniqueReach::Covered
    }

    /// 这一位移上整方法只有清零 / 占位写（表里留下的就是那颗 0）。
    pub(crate) fn only_placeholder_writes(&self, key: (i32, i64)) -> bool {
        self.unique
            .get(&key)
            .is_some_and(|raw| StackSlotForwarding::is_zero_or_placeholder(raw))
    }

    pub(crate) fn try_get_value(&self, key: (i32, i64)) -> Option<SemanticExpression> {
        let value = self.unique.get(&key)?.clone();
        // 来路上至少有一条写过才算数。所有来路都没写过（Untouched）时这次读在 unique 写之前。
        if self
            .reach
            .borrow()
            .get(&key)
            .copied()
            .unwrap_or(UniqueReach::Untouched)
            == UniqueReach::Unique
        {
            Some(value)
        } else {
            self.blocked.borrow_mut().insert(key);
            None
        }
    }

    #[allow(dead_code)]
    pub(crate) fn blocked(&self) -> HashSet<(i32, i64)> {
        self.blocked.borrow().clone()
    }
}

/// C# `StackSlotForwarding` 实例字段族（:6692–6751）：一趟 `Apply` 持有一份，
/// `ApplyCore` 开头按原样填好。NOTE(port): `t_tokenLanes` 在 `Rewrite` 里被
/// `RememberSpannedLanes` 写、被 `TryReload`/`FirstRegisterLane` 读，故走 `RefCell`；
/// 其余字段在 `ApplyCore` 开头一次赋值、之后只读。`t_rewrittenSlots`（:4217）不在此：
/// 它在 F2i 已改成显式参数（见 `analyze_unique_availability` 上的 NOTE(port)）。
struct StackSlotForwardingWorker<'a> {
    /// C# `t_lookup` (:6695)。
    lookup: Option<&'a dyn IInstanceFieldLookup>,
    /// C# `t_frameReads` (:6698)：本趟方法里按「局部 + 常量位移」读过的位置。
    frame_reads: Option<HashMap<i32, HashSet<i64>>>,
    /// C# `t_piecewiseValueLocals` (:6701)：被分段写过的值类型局部 → 体积。
    piecewise_value_locals: Option<HashMap<i32, i32>>,
    /// C# `t_valueLocalStoreWidths` (:6745)：值类型局部每个位移被写过的最窄指令宽度。
    value_local_store_widths: Option<HashMap<(i32, i64), i32>>,
    /// C# `t_wholeStoredLocals` (:6751)：只被整颗写进内存过的值类型局部。
    whole_stored_locals: Option<HashSet<i32>>,
    /// C# `t_writtenOffsets` (:6748)：整方法里有过非占位写的 (帧局部, 位移)。
    written_offsets: Option<HashSet<(i32, i64)>>,
    /// C# `t_tokenLanes` (:6692)：宽读令牌跨几次写读到的各段，按读内字节位移记。
    token_lanes: RefCell<Option<HashMap<i32, HashMap<i64, SemanticExpression>>>>,
}

impl StackSlotForwarding {
    /// C# `FrameReads(SemanticMethod)` (:5812，方法版，与 :2316 的表达式版同名重载）：
    /// 每个基址局部上按「局部 + 常量位移」读过的位置。
    pub(crate) fn frame_reads_of_method(method: &SemanticMethod) -> HashMap<i32, HashSet<i64>> {
        let mut reads: HashMap<i32, HashSet<i64>> = HashMap::new();
        for node in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &node.kind
                && matches!(name.as_ref(), "load.unknown" | "load.compound")
                && !arguments.is_empty()
                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { .. })
                && (arguments.len() == 1
                    || (arguments.len() == 2 && Self::try_constant(&arguments[1]).is_some()))
            {
                let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind else {
                    unreachable!()
                };
                let offset = if arguments.len() == 2 {
                    Self::try_constant(&arguments[1]).unwrap_or(0)
                } else {
                    0
                };
                reads.entry(*id).or_default().insert(offset);
            }
        }
        reads
    }

    /// C# `PartOnlyTokens` (:6626)：只被同一块里的 `compound_part(令牌, k)` 读的宽读令牌
    /// （赋值一次，读都在赋值所在的块里）：令牌 → 块号。
    pub(crate) fn part_only_tokens(method: &SemanticMethod) -> HashMap<i32, i32> {
        fn visit(
            node: &SemanticExpression,
            block_id: i32,
            assigned_in: &HashMap<i32, i32>,
            invalid: &mut HashSet<i32>,
        ) {
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &node.kind
                && name.as_ref() == "load.compound_part"
                && arguments.len() == 2
                && let SemanticExpressionKind::Local { id: part_id, .. } = &arguments[0].kind
                && SemanticConstants::try_int64(&arguments[1]).is_some()
                && let Some(home) = assigned_in.get(part_id).copied()
            {
                if home != block_id {
                    invalid.insert(*part_id);
                }
                return;
            }
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && assigned_in.contains_key(id)
            {
                invalid.insert(*id);
                return;
            }
            for child in SemanticExpressionWalk::children(node) {
                visit(&child, block_id, assigned_in, invalid);
            }
        }

        let mut assigned_in: HashMap<i32, i32> = HashMap::new();
        let mut assignments: HashMap<i32, i32> = HashMap::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                *assignments.entry(*id).or_insert(0) += 1;
                if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
                {
                    assigned_in.insert(*id, block.id);
                }
            }
        }

        let mut invalid: HashSet<i32> = assigned_in
            .keys()
            .filter(|id| assignments.get(id).copied().unwrap_or(0) != 1)
            .copied()
            .collect();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for root in SemanticExpressionWalk::roots(statement) {
                    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                        && Arc::ptr_eq(&root, target)
                    {
                        continue;
                    }
                    visit(&root, block.id, &assigned_in, &mut invalid);
                }
            }
        }

        assigned_in
            .into_iter()
            .filter(|(id, _)| !invalid.contains(id))
            .collect()
    }

    /// C# `PiecewiseValueLocals` (:6709)。
    pub(crate) fn piecewise_value_locals(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HashMap<i32, i32> {
        fn is_value_local(expression: &SemanticExpression) -> bool {
            matches!(expression.ty, TypeConstraint::ManagedValue { .. })
        }
        fn local_id(expression: &SemanticExpression) -> Option<i32> {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            }
        }

        let mut locals: HashMap<i32, i32> = HashMap::new();
        let mut add = |local: &SemanticExpression| {
            let SemanticExpressionKind::Local { id, .. } = &local.kind else {
                return;
            };
            let size = if let TypeConstraint::ManagedValue { ty, .. } = &local.ty {
                lookup
                    .and_then(|lookup| {
                        lookup.unboxed_instance_size(ty, Some(&method.method.declaring_type))
                    })
                    .unwrap_or(0)
            } else {
                0
            };
            locals.insert(*id, size);
        };
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            match &statement.kind {
                SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "store.unknown"
                    && arguments.len() == 3
                    && local_id(&arguments[1]).is_some()
                    && is_value_local(&arguments[1])
                    && Self::try_constant(&arguments[2]).is_some_and(|offset| offset != 0) =>
                {
                    add(&arguments[1]);
                }
                SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "store.compound"
                    && arguments.len() == 3
                    && local_id(&arguments[1]).is_some()
                    && is_value_local(&arguments[1])
                    && Self::try_constant(&arguments[2]).is_some_and(|offset| offset != 0) =>
                {
                    add(&arguments[1]);
                }
                SemanticStatementKind::StoreIntrinsic {
                    name, arguments, ..
                } if name.as_ref() == "store.compound"
                    && arguments.len() == 4
                    && local_id(&arguments[2]).is_some()
                    && is_value_local(&arguments[2])
                    && Self::try_constant(&arguments[3]).is_some_and(|offset| offset != 0) =>
                {
                    add(&arguments[2]);
                }
                SemanticStatementKind::Assign { target, .. } => {
                    if let SemanticExpressionKind::Field {
                        is_static: false,
                        receiver: Some(receiver),
                        ..
                    } = &target.kind
                        && matches!(&receiver.kind, SemanticExpressionKind::Local { .. })
                        && is_value_local(receiver)
                    {
                        add(receiver);
                    }
                }
                _ => {}
            }
        }
        locals
    }

    /// C# `WholeStoredLocals` (:6759)。
    pub(crate) fn whole_stored_locals(
        method: &SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> HashSet<i32> {
        let mut whole: HashSet<i32> = HashSet::new();
        let mut partial: HashSet<i32> = HashSet::new();
        let Some(lookup) = lookup else {
            return whole;
        };
        let context = method.method.declaring_type.clone();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
            else {
                continue;
            };
            if !matches!(name.as_ref(), "store.unknown" | "store.compound") || arguments.is_empty()
            {
                continue;
            }
            let stored = &arguments[0];
            let SemanticExpressionKind::Local { id, .. } = &stored.kind else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty, .. } = &stored.ty else {
                continue;
            };
            let Some(size) = lookup.unboxed_instance_size(ty, Some(&context)) else {
                continue;
            };
            if size <= 16 {
                continue;
            }
            if *access_width >= size {
                whole.insert(*id);
            } else {
                partial.insert(*id);
            }
        }
        whole.retain(|id| !partial.contains(id));
        whole
    }

    /// C# `WrittenOffsets` (:6785)。
    pub(crate) fn written_offsets(method: &SemanticMethod) -> HashSet<(i32, i64)> {
        let mut written: HashSet<(i32, i64)> = HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            for (slot, value) in Self::collect_spills(statement) {
                if !Self::is_zero_or_placeholder(&value) {
                    written.insert(slot);
                }
            }
        }
        written
    }

    /// C# `ValueLocalStoreWidths` (:6808)。
    pub(crate) fn value_local_store_widths(method: &SemanticMethod) -> HashMap<(i32, i64), i32> {
        fn value_local_id(expression: &SemanticExpression) -> Option<i32> {
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(expression.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    Some(*id)
                }
                _ => None,
            }
        }

        let mut widths: HashMap<(i32, i64), i32> = HashMap::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
            else {
                continue;
            };
            if !matches!(name.as_ref(), "store.unknown" | "store.compound") || *access_width <= 0 {
                continue;
            }
            let is_compound = name.as_ref() == "store.compound";
            let target: Option<(i32, i64, i32)> = if arguments.len() == 2 {
                value_local_id(&arguments[1]).map(|id| (id, 0, *access_width))
            } else if arguments.len() == 3 {
                if let Some(id) = value_local_id(&arguments[1])
                    && let Some(displacement) = Self::try_constant(&arguments[2])
                {
                    Some((id, displacement, *access_width))
                } else if is_compound && let Some(id) = value_local_id(&arguments[2]) {
                    Some((id, 0, 2 * (*access_width)))
                } else {
                    None
                }
            } else if arguments.len() == 4 && is_compound {
                if let Some(id) = value_local_id(&arguments[2])
                    && let Some(displacement) = Self::try_constant(&arguments[3])
                {
                    Some((id, displacement, 2 * (*access_width)))
                } else {
                    None
                }
            } else {
                None
            };
            let Some((id, offset, width)) = target else {
                continue;
            };
            widths
                .entry((id, offset))
                .and_modify(|known| *known = (*known).min(width))
                .or_insert(width);
        }
        widths
    }

    /// C# `KillHandedOutSlots` (:2108) 的内层 `KillRange`（:2270）。
    fn kill_range(
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        local: i32,
        offset: i64,
        extent: Option<i64>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        let snapshot: Vec<((i32, i64), SemanticExpression)> = slots
            .iter()
            .map(|(slot, value)| (*slot, value.clone()))
            .collect();
        for (slot, stored_value) in snapshot {
            if slot.0 != local {
                continue;
            }
            let slot_width = Self::store_width(&stored_value, lookup, context);
            if slot.1 + slot_width > offset && extent.is_none_or(|extent| slot.1 < offset + extent)
            {
                slots.remove(&slot);
            }
        }
        Self::drop_slots_reading(slots, local, offset, extent, definitions);
    }

    /// C# `KillHandedOutSlots` (:2108) 的内层 `Kill`（:2254）。
    fn kill_address(
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        address: &SemanticExpression,
        extent: Option<i64>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        if let Some((local, offset)) = Self::try_address_slot(address, Some(definitions)) {
            Self::kill_range(slots, local, offset, extent, lookup, context, definitions);
            return;
        }
        if let SemanticExpressionKind::Local { id, .. } = &address.kind {
            Self::kill_range(slots, *id, 0, extent, lookup, context, definitions);
        }
    }

    /// C# `KillHandedOutSlots` (:2108) 的内层 `UnknownArgumentExtent`（:2216）。
    fn unknown_argument_extent(
        address: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> i64 {
        let mut extent = Self::UNSIZED_STACK_ARGUMENT_BYTES;
        let Some((local, offset)) = Self::try_address_slot(address, Some(definitions)) else {
            return extent;
        };
        if let Some(stored) = slots.get(&(local, offset)) {
            extent = extent.max(Self::spill_width(None, stored, lookup, context));
        }
        let mut ordered: Vec<((i32, i64), &SemanticExpression)> = slots
            .iter()
            .filter(|(slot, _)| slot.0 == local && slot.1 >= offset)
            .map(|(slot, value)| (*slot, value))
            .collect();
        ordered.sort_by_key(|(slot, _)| slot.1);
        let mut contiguous_end = offset;
        for (slot, value) in ordered {
            if slot.1 <= contiguous_end + 16 {
                let end = slot.1 + Self::store_width(value, lookup, context);
                if end > contiguous_end {
                    contiguous_end = end;
                }
            } else {
                break;
            }
        }
        extent.max(contiguous_end - offset)
    }

    /// C# `KillHandedOutSlots` (:2108)。
    /// NOTE(port): 堆槽作废谓词里的 `Operation == RuntimeOperation.MemoryBarrier` 一臂
    /// 靠名字 `il2cpp.memory_barrier` 降级（core 无 `Operation` 字段）。
    pub(crate) fn kill_handed_out_slots(
        statement: &SemanticStatement,
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        lookup: Option<&dyn IInstanceFieldLookup>,
        context: Option<&TypeKey>,
        frame_locals: &mut HashMap<i32, bool>,
    ) {
        if slots.is_empty() {
            return;
        }
        let clears_all = matches!(statement.kind, SemanticStatementKind::MemoryFence { .. })
            || matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(&target.kind, SemanticExpressionKind::Dereference { .. })
                    || matches!((&target.kind, &target.ty), (SemanticExpressionKind::Local { .. }, TypeConstraint::ManagedByRef { .. })));
        if clears_all {
            slots.clear();
            return;
        }

        let kills_heap_slots =
            SemanticExpressionWalk::all_statement(statement)
                .iter()
                .any(|expression| match &expression.kind {
                    SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. } => true,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                        name.as_ref().starts_with("call.")
                            || name.as_ref() == "il2cpp.memory_barrier"
                            || expression.runtime_operation()
                                == Some(super::runtime_operations::RuntimeOperation::MemoryBarrier)
                            || FrameByteIntervals::is_volatile_or_acquire_load(expression)
                    }
                    _ => false,
                });
        if kills_heap_slots {
            let keys: Vec<(i32, i64)> = slots.keys().copied().collect();
            for slot in keys {
                if !Self::is_frame_slot(slot, definitions, frame_locals) {
                    slots.remove(&slot);
                }
            }
        }

        for expression in SemanticExpressionWalk::all_statement(statement) {
            match &expression.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    structure_return,
                    ..
                } => {
                    if let Some((bare_local, bare_extent)) = Self::bare_value_receiver_slot(
                        &expression,
                        Some(definitions),
                        lookup,
                        context,
                    ) {
                        Self::kill_range(
                            slots,
                            bare_local,
                            0,
                            Some(bare_extent),
                            lookup,
                            context,
                            definitions,
                        );
                    } else if let Some(receiver) = receiver {
                        Self::kill_address(slots, receiver, None, lookup, context, definitions);
                    }
                    if let Some(structure_return) = structure_return {
                        let extent = if let TypeConstraint::ManagedValue { ty, .. } = &expression.ty
                        {
                            lookup
                                .and_then(|lookup| lookup.unboxed_instance_size(ty, context))
                                .filter(|size| *size > 0)
                                .map(|size| size as i64)
                        } else {
                            None
                        };
                        Self::kill_address(
                            slots,
                            structure_return,
                            extent,
                            lookup,
                            context,
                            definitions,
                        );
                    }
                    for index in 0..arguments.len() {
                        if let Some((bare_local, bare_extent)) = Self::bare_by_ref_argument_slot(
                            &expression,
                            index,
                            Some(definitions),
                            lookup,
                            context,
                        ) {
                            Self::kill_range(
                                slots,
                                bare_local,
                                0,
                                Some(bare_extent),
                                lookup,
                                context,
                                definitions,
                            );
                            continue;
                        }
                        Self::kill_address(
                            slots,
                            &arguments[index],
                            None,
                            lookup,
                            context,
                            definitions,
                        );
                    }
                }
                SemanticExpressionKind::NewObject { arguments, .. } => {
                    for argument in arguments.iter() {
                        Self::kill_address(slots, argument, None, lookup, context, definitions);
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    structure_return,
                    ..
                } if !name.as_ref().starts_with("load.")
                    && !name.as_ref().starts_with("store.")
                    && !name.as_ref().starts_with("ptr.")
                    && !name.as_ref().starts_with("arm64.")
                    && !name.as_ref().starts_with("metadata.") =>
                {
                    for argument in arguments.iter() {
                        let extent = Self::unknown_argument_extent(
                            argument,
                            slots,
                            lookup,
                            context,
                            definitions,
                        );
                        Self::kill_address(
                            slots,
                            argument,
                            Some(extent),
                            lookup,
                            context,
                            definitions,
                        );
                    }
                    if let Some(unresolved_return) = structure_return {
                        Self::kill_address(
                            slots,
                            unresolved_return,
                            None,
                            lookup,
                            context,
                            definitions,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    /// C# `DropSlotsReading` (:2297)。
    pub(crate) fn drop_slots_reading(
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        local: i32,
        offset: i64,
        extent: Option<i64>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) {
        let snapshot: Vec<((i32, i64), SemanticExpression)> = slots
            .iter()
            .map(|(slot, value)| (*slot, value.clone()))
            .collect();
        for (slot, value) in snapshot {
            let reads_slot = Self::value_frame_reads(&value, definitions).iter().any(
                |(read_local, read_offset, read_width)| {
                    *read_local == local
                        && read_offset + read_width > offset
                        && extent.is_none_or(|extent| *read_offset < offset + extent)
                },
            );
            if reads_slot {
                slots.remove(&slot);
            }
        }
    }

    /// C# `DropSlotsHolding` (:2859)。
    pub(crate) fn drop_slots_holding(
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        inherited: &HashSet<(i32, i64)>,
        local_id: i32,
    ) {
        let stale: Vec<(i32, i64)> = slots
            .iter()
            .filter(|(slot, value)| {
                inherited.contains(slot)
                    && matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            })
            .map(|(slot, _)| *slot)
            .collect();
        for slot in stale {
            slots.remove(&slot);
        }
    }

    /// C# `KillOverwrittenSlots` (:6592)。
    pub(crate) fn kill_overwritten_slots(
        statement: &SemanticStatement,
        spills: &[((i32, i64), SemanticExpression)],
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        slot_widths: &mut HashMap<(i32, i64), i32>,
    ) {
        let SemanticStatementKind::StoreIntrinsic { access_width, .. } = &statement.kind else {
            return;
        };
        if *access_width <= 0 || spills.is_empty() {
            return;
        }
        let width = *access_width as i64;
        let local = spills[0].0.0;
        let write_start = spills.iter().map(|(slot, _)| slot.1).min().unwrap_or(0);
        let write_end = write_start + width;
        let keys: Vec<(i32, i64)> = slots.keys().copied().collect();
        for key in keys {
            if key.0 != local || spills.iter().any(|(slot, _)| *slot == key) {
                continue;
            }
            let key_width = slot_widths.get(&key).copied().unwrap_or(8) as i64;
            if key.1 < write_end && key.1 + key_width > write_start {
                slots.remove(&key);
                slot_widths.remove(&key);
            }
        }
    }
}
impl StackSlotForwarding {
    /// C# `InheritAgreedFrameSlots` (:2457)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn inherit_agreed_frame_slots(
        predecessors: &[i32],
        outgoing: &HashMap<i32, HashMap<(i32, i64), SemanticExpression>>,
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        inherited: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_locals: &mut HashMap<i32, bool>,
        method: &SemanticMethod,
        stability: Option<&SpillStability>,
    ) {
        if predecessors.len() < 2
            || predecessors
                .iter()
                .any(|predecessor| *predecessor < 0 || !outgoing.contains_key(predecessor))
        {
            return;
        }
        let blocks: HashMap<i32, SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block.clone()))
            .collect();
        let first_entries: Vec<((i32, i64), SemanticExpression)> = outgoing[&predecessors[0]]
            .iter()
            .map(|(slot, value)| (*slot, value.clone()))
            .collect();
        for (slot, value) in first_entries {
            if !Self::is_frame_slot(slot, definitions, frame_locals) {
                continue;
            }
            let mut agreed = true;
            for predecessor in &predecessors[1..] {
                let other = outgoing[predecessor].get(&slot);
                if !other.is_some_and(|other| Self::same_spill_value(&value, other)) {
                    agreed = false;
                    break;
                }
            }
            if agreed
                && (Self::is_stable_spill_value(&value, definitions)
                    || matches!(value.kind, SemanticExpressionKind::Local { .. }))
            {
                slots.insert(slot, value.clone());
                inherited.insert(slot);
                continue;
            }
            if let Some(phi) = Self::agreed_phi_local(slot, predecessors, outgoing, &blocks) {
                slots.insert(slot, phi);
                inherited.insert(slot);
                continue;
            }
            if let Some(selected) = Self::try_branch_select(
                slot,
                predecessors,
                outgoing,
                &blocks,
                definitions,
                stability,
            ) {
                slots.insert(slot, selected);
                inherited.insert(slot);
            }
        }
    }

    /// C# `TryBranchSelect` (:2527)。
    pub(crate) fn try_branch_select(
        slot: (i32, i64),
        predecessors: &[i32],
        outgoing: &HashMap<i32, HashMap<(i32, i64), SemanticExpression>>,
        blocks: &HashMap<i32, SemanticBlock>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: Option<&SpillStability>,
    ) -> Option<SemanticExpression> {
        if predecessors.len() != 2 {
            return None;
        }
        let left = outgoing.get(&predecessors[0])?.get(&slot)?.clone();
        let right = outgoing.get(&predecessors[1])?.get(&slot)?.clone();
        if Self::same_spill_value(&left, &right)
            || !Self::is_stable_spill_value(&left, definitions)
            || !Self::is_stable_spill_value(&right, definitions)
        {
            return None;
        }
        let mut branch: Option<SemanticStatement> = None;
        for block in blocks.values() {
            if block.id == predecessors[0] || block.id == predecessors[1] {
                continue;
            }
            for statement in block.statements.iter() {
                let SemanticStatementKind::ConditionalBranch {
                    true_block,
                    false_block,
                    ..
                } = &statement.kind
                else {
                    continue;
                };
                if true_block == false_block {
                    continue;
                }
                let targets_arms = (*true_block == predecessors[0]
                    && *false_block == predecessors[1])
                    || (*true_block == predecessors[1] && *false_block == predecessors[0]);
                if !targets_arms {
                    continue;
                }
                if branch.is_some() {
                    return None;
                }
                branch = Some(statement.clone());
            }
        }
        let branch = branch?;
        let SemanticStatementKind::ConditionalBranch {
            condition,
            true_block,
            false_block,
        } = &branch.kind
        else {
            return None;
        };
        if !Self::is_stable_spill_value(condition, definitions) {
            return None;
        }
        if let Some(stability) = stability {
            let arm_blocks = [
                blocks[&predecessors[0]].clone(),
                blocks[&predecessors[1]].clone(),
            ];
            if !stability.survives_blocks(condition, &arm_blocks) {
                return None;
            }
        }
        let when_true = outgoing[true_block].get(&slot)?.clone();
        let when_false = outgoing[false_block].get(&slot)?.clone();
        let ty = if matches!(when_true.ty, TypeConstraint::ManagedValue { .. }) {
            when_true.ty.clone()
        } else if matches!(when_false.ty, TypeConstraint::ManagedValue { .. }) {
            when_false.ty.clone()
        } else if matches!(
            when_true.ty,
            TypeConstraint::Float { .. } | TypeConstraint::Integer { .. }
        ) {
            when_true.ty.clone()
        } else {
            when_false.ty.clone()
        };
        Some(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("ssa.select"),
                arguments: Arc::from([
                    SemanticExpression::clone(condition.as_ref()),
                    when_true,
                    when_false,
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
            ty,
            branch.evidence.clone(),
        ))
    }

    /// C# `AgreedPhiLocal` (:2786)。
    pub(crate) fn agreed_phi_local(
        slot: (i32, i64),
        predecessors: &[i32],
        outgoing: &HashMap<i32, HashMap<(i32, i64), SemanticExpression>>,
        blocks: &HashMap<i32, SemanticBlock>,
    ) -> Option<SemanticExpression> {
        let first_value = outgoing.get(&predecessors[0])?.get(&slot)?.clone();
        let first = blocks.get(&predecessors[0])?;
        let mut candidates: Vec<SemanticExpression> = Vec::new();
        for statement in first.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            candidates.retain(|candidate| {
                !matches!(&candidate.kind, SemanticExpressionKind::Local { id: cid, .. } if cid == id)
            });
            if Self::spill_matches(value, &first_value) {
                candidates.push(SemanticExpression::clone(target.as_ref()));
            }
        }
        for candidate in candidates {
            let SemanticExpressionKind::Local {
                id: candidate_id, ..
            } = &candidate.kind
            else {
                continue;
            };
            let mut matched = true;
            for predecessor in &predecessors[1..] {
                let Some(other) = outgoing.get(predecessor).and_then(|m| m.get(&slot)) else {
                    matched = false;
                    break;
                };
                let Some(block) = blocks.get(predecessor) else {
                    matched = false;
                    break;
                };
                if !Self::last_assign_matches(block, *candidate_id, other) {
                    matched = false;
                    break;
                }
            }
            if matched {
                return Some(candidate);
            }
        }
        None
    }

    /// C# `LastAssignMatches` (:2836)。
    pub(crate) fn last_assign_matches(
        block: &SemanticBlock,
        local_id: i32,
        expected: &SemanticExpression,
    ) -> bool {
        let mut last: Option<SemanticExpression> = None;
        let mut seen = false;
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
            {
                seen = true;
                last = Some(SemanticExpression::clone(value.as_ref()));
            }
        }
        seen && last.is_some_and(|last| Self::spill_matches(&last, expected))
    }

    /// C# `SpillMatches` (:2853)。
    pub(crate) fn spill_matches(value: &SemanticExpression, expected: &SemanticExpression) -> bool {
        Self::same_spill_value(value, expected)
            || (Self::is_zero_constant(value) && Self::is_zero_constant(expected))
    }

    /// C# `ProjectVectorSelectLanes(SemanticMethod)` (:2607)。无改动时返回 `None`
    /// （对应 C# 的引用相等回路）。
    pub(crate) fn project_vector_select_lanes(method: &SemanticMethod) -> Option<SemanticMethod> {
        let definitions = SemanticDefinitions::collect(method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut changed = false;
            let statements: Vec<SemanticStatement> = block
                .statements
                .iter()
                .map(|statement| {
                    Self::project_vector_select_statement(statement, &definitions, &mut changed)
                })
                .collect();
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
        if rewritten.is_empty() {
            None
        } else {
            Some(
                super::semantic_reachability::SemanticReachability::keep_reachable(
                    method, &rewritten,
                ),
            )
        }
    }

    /// C# `ProjectVectorSelectLanes(SemanticStatement, ..)` (:2635)。
    fn project_vector_select_statement(
        statement: &SemanticStatement,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        changed: &mut bool,
    ) -> SemanticStatement {
        let mut kind = statement.kind.clone();
        match &mut kind {
            SemanticStatementKind::Assign { value, .. } => {
                let new_value = Self::project_vector_select_expression(value, definitions, changed);
                *value = Arc::new(new_value);
            }
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => {
                let new_value = Self::project_vector_select_expression(value, definitions, changed);
                *value = Arc::new(new_value);
            }
            SemanticStatementKind::Expression { value } => {
                let new_value = Self::project_vector_select_expression(value, definitions, changed);
                *value = Arc::new(new_value);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                *arguments = Self::project_many(arguments, definitions, changed);
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                let new_condition =
                    Self::project_vector_select_expression(condition, definitions, changed);
                *condition = Arc::new(new_condition);
            }
            _ => {}
        }
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    /// C# `ProjectVectorSelectLanes(SemanticExpression, ..)` (:2666)。
    fn project_vector_select_expression(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        changed: &mut bool,
    ) -> SemanticExpression {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let Some(index) = SemanticConstants::try_int64(&arguments[1])
            && (0..=3).contains(&index)
        {
            let source = SemanticDefinitions::deref(&Arc::new(arguments[0].clone()), definitions);
            if let Some(select) = Self::vector_select(&source)
                && let Some(component) = Self::vector_lane(&select, index as i32)
            {
                *changed = true;
                return component;
            }
        }

        let mut kind = expression.kind.clone();
        match &mut kind {
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left = Self::project_vector_select_expression(left, definitions, changed);
                let new_right = Self::project_vector_select_expression(right, definitions, changed);
                *left = Arc::new(new_left);
                *right = Arc::new(new_right);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let new_operand =
                    Self::project_vector_select_expression(operand, definitions, changed);
                *operand = Arc::new(new_operand);
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let new_receiver =
                    Self::project_vector_select_expression(receiver, definitions, changed);
                *receiver = Arc::new(new_receiver);
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let new_receiver = receiver.as_ref().map(|receiver| {
                    Self::project_vector_select_expression(receiver, definitions, changed)
                });
                if let (Some(receiver), Some(new_receiver)) = (receiver.as_mut(), new_receiver) {
                    *receiver = Arc::new(new_receiver);
                }
                *arguments = Self::project_many(arguments, definitions, changed);
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                *arguments = Self::project_many(arguments, definitions, changed);
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                *arguments = Self::project_many(arguments, definitions, changed);
            }
            _ => {}
        }
        SemanticExpression {
            kind,
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }
    }

    /// C# `ProjectMany` (:2721)。
    fn project_many(
        expressions: &Arc<[SemanticExpression]>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        changed: &mut bool,
    ) -> Arc<[SemanticExpression]> {
        Arc::from(
            expressions
                .iter()
                .map(|expression| {
                    Self::project_vector_select_expression(expression, definitions, changed)
                })
                .collect::<Vec<_>>(),
        )
    }

    /// C# `VectorSelect` (:2735)。
    fn vector_select(expression: &SemanticExpression) -> Option<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "ssa.select"
            && arguments.len() == 3
            && let (Some(left), Some(right)) = (
                Self::vector_key(&arguments[1]),
                Self::vector_key(&arguments[2]),
            )
            && left.name == right.name
        {
            return Some(expression.clone());
        }
        None
    }

    /// C# `VectorKey` (:2747)。
    fn vector_key(expression: &SemanticExpression) -> Option<TypeKey> {
        if let TypeConstraint::ManagedValue { ty, .. } = &expression.ty
            && matches!(
                ty.name.as_ref(),
                "Vector2" | "Vector3" | "Vector4" | "Quaternion"
            )
        {
            return Some(ty.clone());
        }
        None
    }

    /// C# `VectorLane` (:2753)。
    fn vector_lane(select: &SemanticExpression, lane: i32) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &select.kind else {
            return None;
        };
        if arguments.len() < 3 {
            return None;
        }
        let key = Self::vector_key(&arguments[1]).or_else(|| Self::vector_key(&arguments[2]))?;
        let name = match (key.name.as_ref(), lane) {
            ("Vector2", 0) | ("Vector3", 0) | ("Vector4", 0) | ("Quaternion", 0) => "x",
            ("Vector2", 1) | ("Vector3", 1) | ("Vector4", 1) | ("Quaternion", 1) => "y",
            ("Vector3", 2) | ("Vector4", 2) | ("Quaternion", 2) => "z",
            ("Vector4", 3) | ("Quaternion", 3) => "w",
            _ => return None,
        };
        Some(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: FieldKey::new(key, name),
                receiver: Some(Arc::new(select.clone())),
                is_static: false,
            },
            TypeConstraint::Float {
                width: 32,
                evidence: select.evidence.clone(),
            },
            select.evidence.clone(),
        ))
    }
}
impl StackSlotForwarding {
    /// C# `ForwardFieldBackedLoads` (:4442)。
    pub(crate) fn forward_field_backed_loads(
        method: &SemanticMethod,
        field_backed: &HashMap<(i32, i64), SemanticExpression>,
    ) -> StackSlotForwardingResult {
        if field_backed.is_empty() {
            return StackSlotForwardingResult {
                method: method.clone(),
                folded: 0,
            };
        }
        let definitions = SemanticDefinitions::collect(method);
        let tracked: HashSet<(i32, i64)> = field_backed.keys().copied().collect();
        let incoming = Self::analyze_reaching_spills(method, &tracked, field_backed, &definitions);
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut folded: i32 = 0;
        for block in &method.blocks {
            let incoming_reach = incoming.get(&block.id).cloned().unwrap_or_default();
            let mut reach = Self::copy_reach(&incoming_reach, &tracked);
            let stores = Self::collect_block_instance_stores(block, &definitions);
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let next = Self::rewrite_field_loads_statement(
                    statement,
                    &reach,
                    field_backed,
                    &definitions,
                    &mut folded,
                );
                changed |= next != *statement;
                statements.push(next);
                Self::apply_spills(
                    statement,
                    &mut reach,
                    &tracked,
                    &stores,
                    field_backed,
                    &definitions,
                );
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
        folded += Self::drop_field_backed_stores(
            method,
            &mut rewritten,
            &tracked,
            field_backed,
            &definitions,
        );
        if folded == 0 {
            StackSlotForwardingResult {
                method: method.clone(),
                folded: 0,
            }
        } else {
            let rewritten_index: IndexMap<i32, SemanticBlock> = rewritten.into_iter().collect();
            StackSlotForwardingResult {
                method: super::semantic_reachability::SemanticReachability::keep_reachable(
                    method,
                    &rewritten_index,
                ),
                folded,
            }
        }
    }

    /// C# `DropFieldBackedStores` (:4493)。
    pub(crate) fn drop_field_backed_stores(
        method: &SemanticMethod,
        rewritten: &mut HashMap<i32, SemanticBlock>,
        tracked: &HashSet<(i32, i64)>,
        field_backed: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> i32 {
        let still_read = Self::remaining_frame_reads(method, rewritten, definitions);
        let mut dropped: i32 = 0;
        for block in &method.blocks {
            let source = rewritten
                .get(&block.id)
                .cloned()
                .unwrap_or_else(|| block.clone());
            let stores = Self::collect_block_instance_stores(&source, definitions);
            let mut kept: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in source.statements.iter() {
                let mut field_store = false;
                for (slot, value) in Self::collect_spills(statement) {
                    if tracked.contains(&slot)
                        && Self::classify_spill(slot, &value, &stores, field_backed, definitions)
                            == SpillReach::Field
                    {
                        field_store = true;
                        break;
                    }
                }
                if field_store && !Self::spills_still_read(statement, &still_read, definitions) {
                    dropped += 1;
                    changed = true;
                    continue;
                }
                kept.push(statement.clone());
            }
            if changed {
                rewritten.insert(
                    source.id,
                    SemanticBlock::with_exception_successors(
                        source.id,
                        kept,
                        source.exception_successors.clone(),
                    ),
                );
            }
        }
        dropped
    }

    /// C# `SpillsStillRead` (:4645)。
    pub(crate) fn spills_still_read(
        statement: &SemanticStatement,
        still_read: &[(i32, i64)],
        _definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        for (slot, _) in Self::collect_spills(statement) {
            for (local, offset) in still_read {
                if *local == slot.0 && *offset < slot.1 + 16 && slot.1 < *offset + 16 {
                    return true;
                }
            }
        }
        false
    }

    /// C# `IsWorthKeeping` (:4570)。
    pub(crate) fn is_worth_keeping(
        statement: &SemanticStatement,
        still_read: &[(i32, i64)],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        stability: Option<&SpillStability>,
    ) -> bool {
        for (slot, value) in Self::collect_spills(statement) {
            let went_stale = stability.is_some_and(|stability| stability.went_stale(slot));
            if !Self::promotable_frame_value(&value) && !went_stale {
                continue;
            }
            let resolved = Self::resolved_slot(slot, definitions);
            for (local, offset) in still_read {
                if (*local == slot.0 && *offset < slot.1 + 16 && slot.1 < *offset + 16)
                    || (*local == resolved.0
                        && *offset < resolved.1 + 16
                        && resolved.1 < *offset + 16)
                {
                    return true;
                }
            }
        }
        false
    }

    /// C# `RewriteFieldLoads(SemanticStatement, ..)` (:4838)。
    pub(crate) fn rewrite_field_loads_statement(
        statement: &SemanticStatement,
        reach: &HashMap<(i32, i64), SpillReach>,
        field_backed: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        folded: &mut i32,
    ) -> SemanticStatement {
        let mut kind = statement.kind.clone();
        match &mut kind {
            SemanticStatementKind::Assign { value, .. } => {
                let new_value =
                    Self::rewrite_field_loads(value, reach, field_backed, definitions, folded);
                *value = Arc::new(new_value);
            }
            SemanticStatementKind::Expression { value } => {
                let new_value =
                    Self::rewrite_field_loads(value, reach, field_backed, definitions, folded);
                *value = Arc::new(new_value);
            }
            SemanticStatementKind::Return {
                value: Some(value), ..
            } => {
                let new_value =
                    Self::rewrite_field_loads(value, reach, field_backed, definitions, folded);
                *value = Arc::new(new_value);
            }
            SemanticStatementKind::Throw { value, .. } => {
                let new_value =
                    Self::rewrite_field_loads(value, reach, field_backed, definitions, folded);
                *value = Arc::new(new_value);
            }
            SemanticStatementKind::ConditionalBranch { condition, .. } => {
                let new_condition =
                    Self::rewrite_field_loads(condition, reach, field_backed, definitions, folded);
                *condition = Arc::new(new_condition);
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                let basis = Self::store_base_index(arguments);
                *arguments = Self::rewrite_field_load_arguments(
                    arguments,
                    reach,
                    field_backed,
                    definitions,
                    true,
                    folded,
                    basis,
                );
            }
            _ => {}
        }
        SemanticStatement {
            kind,
            evidence: statement.evidence.clone(),
        }
    }

    /// C# `RewriteFieldLoadArguments` (:4906)。
    pub(crate) fn rewrite_field_load_arguments(
        arguments: &Arc<[SemanticExpression]>,
        reach: &HashMap<(i32, i64), SpillReach>,
        field_backed: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        address: bool,
        folded: &mut i32,
        address_index: usize,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        Arc::from(
            arguments
                .iter()
                .enumerate()
                .map(|(index, argument)| {
                    if address && index == address_index {
                        argument.clone()
                    } else {
                        Self::rewrite_field_loads(
                            argument,
                            reach,
                            field_backed,
                            definitions,
                            folded,
                        )
                    }
                })
                .collect::<Vec<_>>(),
        )
    }

    /// C# `RewriteFieldLoads(SemanticExpression, ..)` (:4939)。
    pub(crate) fn rewrite_field_loads(
        expression: &SemanticExpression,
        reach: &HashMap<(i32, i64), SpillReach>,
        field_backed: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        folded: &mut i32,
    ) -> SemanticExpression {
        if let Some((local, offset, _)) = Self::try_load_location(expression, definitions)
            && let Some(field) = field_backed.get(&(local, offset))
            && reach.get(&(local, offset)).copied() == Some(SpillReach::Field)
        {
            *folded += 1;
            return field.clone();
        }

        let mut kind = expression.kind.clone();
        match &mut kind {
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let new_receiver = receiver.as_ref().map(|receiver| {
                    Self::rewrite_field_loads(receiver, reach, field_backed, definitions, folded)
                });
                if let (Some(receiver), Some(new_receiver)) = (receiver.as_mut(), new_receiver) {
                    *receiver = Arc::new(new_receiver);
                }
                *arguments = Self::rewrite_field_load_arguments(
                    arguments,
                    reach,
                    field_backed,
                    definitions,
                    false,
                    folded,
                    1,
                );
            }
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } => {
                let new_receiver =
                    Self::rewrite_field_loads(receiver, reach, field_backed, definitions, folded);
                *receiver = Arc::new(new_receiver);
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left =
                    Self::rewrite_field_loads(left, reach, field_backed, definitions, folded);
                let new_right =
                    Self::rewrite_field_loads(right, reach, field_backed, definitions, folded);
                *left = Arc::new(new_left);
                *right = Arc::new(new_right);
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let new_operand =
                    Self::rewrite_field_loads(operand, reach, field_backed, definitions, folded);
                *operand = Arc::new(new_operand);
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                *arguments = Self::rewrite_field_load_arguments(
                    arguments,
                    reach,
                    field_backed,
                    definitions,
                    false,
                    folded,
                    1,
                );
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                let address = Self::is_load(name) || Self::is_pointer_arithmetic(name);
                *arguments = Self::rewrite_field_load_arguments(
                    arguments,
                    reach,
                    field_backed,
                    definitions,
                    address,
                    folded,
                    1,
                );
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let new_array =
                    Self::rewrite_field_loads(array, reach, field_backed, definitions, folded);
                let new_index =
                    Self::rewrite_field_loads(index, reach, field_backed, definitions, folded);
                let new_second = second.as_ref().map(|trailing| {
                    Self::rewrite_field_loads(trailing, reach, field_backed, definitions, folded)
                });
                *array = Arc::new(new_array);
                *index = Arc::new(new_index);
                if let (Some(second), Some(new_second)) = (second.as_mut(), new_second) {
                    *second = Arc::new(new_second);
                }
            }
            _ => {}
        }
        SemanticExpression {
            kind,
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }
    }

    /// C# `SameBlockSlots` (:7128)。NOTE(port): C# 返回空字典或原表；Rust 用 `None`
    /// 表示空表（`via_value_local` 时），各消费方按空表处理。
    pub(crate) fn same_block_slots<'a>(
        via_value_local: bool,
        slots: &'a HashMap<(i32, i64), SemanticExpression>,
    ) -> Option<&'a HashMap<(i32, i64), SemanticExpression>> {
        if via_value_local { None } else { Some(slots) }
    }

    /// C# `TryTakeSlot` (:8131)。
    pub(crate) fn try_take_slot(
        slot: (i32, i64),
        slots: Option<&HashMap<(i32, i64), SemanticExpression>>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
    ) -> Option<SemanticExpression> {
        if let Some(slots) = slots
            && let Some(value) = slots.get(&slot)
        {
            if Self::is_zero_or_placeholder(value) {
                return None;
            }
            used_same_block.insert(slot);
            return Some(value.clone());
        }
        let value = unique.try_get_value(slot)?;
        if Self::is_zero_or_placeholder(&value) {
            return None;
        }
        consumed_unique.insert(slot);
        Some(value)
    }

    /// C# `PeekSlot` (:8111)。
    pub(crate) fn peek_slot(
        slot: (i32, i64),
        slots: Option<&HashMap<(i32, i64), SemanticExpression>>,
        unique: &AvailableUniqueSpills,
    ) -> Option<SemanticExpression> {
        if let Some(slots) = slots
            && let Some(value) = slots.get(&slot)
            && !Self::is_zero_or_placeholder(value)
        {
            return Some(value.clone());
        }
        match unique.try_get_value(slot) {
            Some(value) if !Self::is_zero_or_placeholder(&value) => Some(value),
            _ => None,
        }
    }

    /// C# `HasNeighborSpill` (:8093)。
    pub(crate) fn has_neighbor_spill(
        slot: (i32, i64),
        delta: i64,
        slots: Option<&HashMap<(i32, i64), SemanticExpression>>,
        unique: &AvailableUniqueSpills,
    ) -> bool {
        let neighbor = (slot.0, slot.1 + delta);
        if slots.is_some_and(|slots| slots.contains_key(&neighbor)) {
            return true;
        }
        unique.occupies(neighbor)
    }

    /// C# `SpansAnotherSpill` (:6553)。
    pub(crate) fn spans_another_spill(
        low: &SemanticExpression,
        slot: (i32, i64),
        load_width: i64,
        slots: Option<&HashMap<(i32, i64), SemanticExpression>>,
        unique: &AvailableUniqueSpills,
    ) -> bool {
        for delta in 1..load_width {
            if !Self::has_neighbor_spill(slot, delta, slots, unique) {
                continue;
            }
            let neighbor = (slot.0, slot.1 + delta);
            let is_lane = Self::peek_slot(neighbor, slots, unique)
                .is_some_and(|other| Self::is_lane_of(&other, low));
            if !is_lane {
                if !slots.is_some_and(|slots| slots.contains_key(&neighbor))
                    && (unique.only_placeholder_writes(neighbor) || unique.covered(neighbor))
                {
                    continue;
                }
                return true;
            }
        }
        false
    }

    /// C# `IsLaneOf` (:6967)。NOTE(port):
    /// C# 的 `ReferenceEquals(lane, whole)` 在 Rust 里按结构相等近似。
    pub(crate) fn is_lane_of(lane: &SemanticExpression, whole: &SemanticExpression) -> bool {
        if lane == whole {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &lane.kind
            && matches!(
                name.as_ref(),
                "load.compound_part" | super::register_lanes::LOAD
            )
            && arguments.len() == 2
        {
            let source = &arguments[0];
            return source == whole
                || matches!((&source.kind, &whole.kind), (SemanticExpressionKind::Local { id: a, .. }, SemanticExpressionKind::Local { id: b, .. }) if a == b);
        }
        false
    }

    /// C# `IsWideCompoundLoad` (:6527)。
    pub(crate) fn is_wide_compound_load(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let mut current = expression.clone();
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
            {
                current = SemanticExpression::clone(definition.as_ref());
                continue;
            }
            break;
        }
        matches!(&current.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
    }

    /// C# `DefiningRead` (:8183)。
    pub(crate) fn defining_read(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let mut current = expression.clone();
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
            {
                current = SemanticExpression::clone(definition.as_ref());
                continue;
            }
            break;
        }
        match &current.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. } => Some(current),
            _ => None,
        }
    }

    /// C# `TryTakeLane` (:7797)。
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn try_take_lane(
        slot: (i32, i64),
        index: i64,
        part_type: &TypeConstraint,
        slots: Option<&HashMap<(i32, i64), SemanticExpression>>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        lane_width: i32,
    ) -> Option<SemanticExpression> {
        let stored = Self::try_take_slot(slot, slots, unique, consumed_unique, used_same_block);
        if let Some(stored_ref) = stored.as_ref()
            && matches!(part_type, TypeConstraint::Float { width, .. } if *width == 32)
            && Self::is_packed_simd_value(stored_ref)
        {
            return Some(Self::extract_float_lane(stored_ref, index));
        }
        if index == 0 {
            let stored = stored?;
            return Some(
                if matches!(lane_width, 0 | 4)
                    && matches!(part_type, TypeConstraint::Float { width, .. } if *width == 32)
                    && Self::is_splat(&stored)
                {
                    Self::extract_float_lane(&stored, 0)
                } else {
                    stored
                },
            );
        }
        if lane_width > 0 {
            return Self::try_take_slot(
                (slot.0, slot.1 + index * lane_width as i64),
                slots,
                unique,
                consumed_unique,
                used_same_block,
            );
        }
        if let Some(stored_ref) = stored.as_ref()
            && let Some(stride) = Self::try_pair_stride(stored_ref, stored_ref)
            && stride > 0
            && let Some(value) = Self::try_take_slot(
                (slot.0, slot.1 + index * stride),
                slots,
                unique,
                consumed_unique,
                used_same_block,
            )
        {
            return Some(value);
        }
        for width in Self::pair_lane_widths(part_type) {
            if let Some(value) = Self::try_take_slot(
                (slot.0, slot.1 + index * width),
                slots,
                unique,
                consumed_unique,
                used_same_block,
            ) {
                return Some(value);
            }
        }
        None
    }

    /// C# `PairLaneWidths` (:7889)。
    fn pair_lane_widths(part_type: &TypeConstraint) -> Vec<i64> {
        match part_type {
            TypeConstraint::Integer { width, .. } if *width == 32 => vec![4],
            TypeConstraint::Float { width, .. } if *width == 32 => vec![4],
            TypeConstraint::Integer { width, .. } if *width == 64 => vec![8],
            TypeConstraint::Float { width, .. } if *width == 64 => vec![8],
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => vec![8],
            _ => vec![4, 8, 16],
        }
    }

    /// C# `KeepsAddress` (:8214)。
    pub(crate) fn keeps_address(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        matches!(expression.kind, SemanticExpressionKind::Local { .. })
            && (matches!(
                expression.ty,
                TypeConstraint::NativePointer { .. }
                    | TypeConstraint::ManagedReference { .. }
                    | TypeConstraint::ManagedByRef { .. }
            ) || Self::is_frame_allocation(expression, Some(definitions)))
    }

    /// C# `IsPointerArithmetic` (:8230)。
    pub(crate) fn is_pointer_arithmetic(name: &str) -> bool {
        matches!(
            name,
            "ptr.add"
                | "ptr.subtract"
                | "ptr.offset"
                | "arm64.store_writeback"
                | "arm64.address_writeback"
        )
    }

    /// C# `IsAddressOffset` (:8201)。
    pub(crate) fn is_address_offset(
        expression: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
    ) -> bool {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return false;
        };
        matches!(operator.as_ref(), "+" | "-")
            && ((matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if Self::has_slot(slots, *id)))
                || (matches!(&right.kind, SemanticExpressionKind::Local { id, .. } if Self::has_slot(slots, *id))))
            && (matches!(left.kind, SemanticExpressionKind::Constant { .. })
                || matches!(right.kind, SemanticExpressionKind::Constant { .. }))
    }

    /// C# `HasSlot` (:8209)。
    pub(crate) fn has_slot(slots: &HashMap<(i32, i64), SemanticExpression>, local: i32) -> bool {
        slots.keys().any(|slot| slot.0 == local)
    }

    /// C# `MatchesForwardedLane` (:7387)。
    pub(crate) fn matches_forwarded_lane(
        direct: &SemanticExpression,
        agreed_lane: &SemanticExpression,
        index: i64,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if Self::same_origin_value(direct, agreed_lane, definitions) {
            return true;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &agreed_lane.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && Self::try_constant(&arguments[1]) == Some(index)
        {
            return Self::same_origin_value(direct, &arguments[0], definitions);
        }
        false
    }

    /// C# `SameOriginValue` (:7402)。
    pub(crate) fn same_origin_value(
        direct: &SemanticExpression,
        forwarded: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        if Self::same_spill_value(direct, forwarded) {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &forwarded.kind
            && let Some(forwarded_def) = definitions.get(id)
            && (Self::same_spill_value(direct, forwarded_def)
                || Self::same_slot_read(direct, forwarded_def, definitions))
        {
            return true;
        }
        if let SemanticExpressionKind::Local { id, .. } = &direct.kind
            && let Some(direct_def) = definitions.get(id)
            && (Self::same_spill_value(direct_def, forwarded)
                || Self::same_slot_read(direct_def, forwarded, definitions))
        {
            return true;
        }
        false
    }

    /// C# `SameSlotRead` (:7416)。
    pub(crate) fn same_slot_read(
        left: &SemanticExpression,
        right: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        match (
            Self::try_load_location(left, definitions),
            Self::try_load_location(right, definitions),
        ) {
            (Some((left_slot, left_offset, _)), Some((right_slot, right_offset, _))) => {
                left_slot == right_slot && left_offset == right_offset
            }
            _ => false,
        }
    }

    /// C# `KnownWidth` (:7010)。
    pub(crate) fn known_width(value: &SemanticExpression) -> Option<i64> {
        if let SemanticExpressionKind::Local {
            preferred_name: Some(name),
            ..
        } = &value.kind
        {
            let bytes = name.as_bytes();
            if bytes.len() >= 2
                && bytes[0] == b'v'
                && bytes[1..].iter().all(|byte| byte.is_ascii_digit())
            {
                return None;
            }
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &value.kind
        {
            if name.as_ref() == "load.compound" {
                return Some(if *access_width > 0 {
                    *access_width as i64
                } else {
                    16
                });
            }
            if name.as_ref() == "load.compound_part" {
                if *access_width > 0 {
                    return Some(*access_width as i64);
                }
                return match &value.ty {
                    TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => {
                        Some((*width / 8) as i64)
                    }
                    TypeConstraint::Integer { width, .. } if *width > 1 && *width % 8 == 0 => {
                        Some((*width / 8) as i64)
                    }
                    _ => None,
                };
            }
        }
        if matches!(value.kind, SemanticExpressionKind::Field { .. })
            && let Some((read_width, _)) = WideAccessEvidence::read(&value.evidence)
        {
            return Some(read_width as i64);
        }
        match &value.ty {
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            TypeConstraint::Integer { width, .. } if *width > 1 && *width % 8 == 0 => {
                Some((*width / 8) as i64)
            }
            _ => None,
        }
    }

    /// C# `CompoundLoadWidth` (:6979)。
    pub(crate) fn compound_load_width(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> i64 {
        let mut current = expression.clone();
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
            {
                current = SemanticExpression::clone(definition.as_ref());
                continue;
            }
            break;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, access_width, ..
        } = &current.kind
            && name.as_ref() == "load.compound"
        {
            if *access_width > 0 {
                return *access_width as i64;
            }
            return match &current.ty {
                TypeConstraint::Float { width, .. } if *width > 0 && *width <= 64 => {
                    (*width / 8) as i64
                }
                TypeConstraint::Integer { width, .. } if *width > 0 && *width <= 64 => {
                    (*width / 8) as i64
                }
                _ => 16,
            };
        }
        0
    }

    /// C# `ScalarRegisterWidth` (:6893)。
    pub(crate) fn scalar_register_width(ty: &TypeConstraint) -> Option<i64> {
        match ty {
            TypeConstraint::Float { width, .. } if *width > 0 && *width <= 64 => {
                Some((*width / 8) as i64)
            }
            TypeConstraint::Integer { width, .. } if *width > 1 && *width <= 64 => {
                Some((*width / 8) as i64)
            }
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => {
                Some(8)
            }
            _ => None,
        }
    }

    /// C# `IsNarrowScalar` (:7034)。
    pub(crate) fn is_narrow_scalar(value: &SemanticExpression) -> bool {
        matches!(value.ty, TypeConstraint::Float { width, .. } if width <= 32)
            || matches!(value.ty, TypeConstraint::Integer { width, .. } if width <= 32)
    }

    /// C# `FloatLaneOfAggregate` (:7038)。
    pub(crate) fn float_lane_of_aggregate(
        stored: &SemanticExpression,
        loaded: &TypeConstraint,
    ) -> SemanticExpression {
        let loaded_is_float_lane =
            matches!(loaded, TypeConstraint::Float { width, .. } if *width <= 32);
        let stored_is_float_lane =
            matches!(&stored.ty, TypeConstraint::Float { width, .. } if *width <= 32);
        if loaded_is_float_lane && Self::is_interior_aggregate(stored) && !stored_is_float_lane {
            Self::extract_float_lane(stored, 0)
        } else {
            stored.clone()
        }
    }

    /// C# `IsSplat` (:7053)。
    pub(crate) fn is_splat(stored: &SemanticExpression) -> bool {
        if let SemanticExpressionKind::NewObject { arguments, .. } = &stored.kind
            && matches!(stored.ty, TypeConstraint::ManagedValue { .. })
            && arguments.len() >= 2
        {
            let head = Arc::new(arguments[0].clone());
            return arguments.iter().all(|argument| {
                SemanticDefinitions::structurally_equal(&Arc::new(argument.clone()), &head)
            });
        }
        false
    }

    /// C# `IsWholeValueOf` (:6902)。
    pub(crate) fn is_whole_value_of(value: &SemanticExpression, whole_type: &TypeKey) -> bool {
        if let TypeConstraint::ManagedValue { ty, .. } = &value.ty
            && TypeKey::same_definition(ty, whole_type)
        {
            return true;
        }
        if let SemanticExpressionKind::NewObject { object_type, .. } = &value.kind
            && TypeKey::same_definition(object_type, whole_type)
        {
            return true;
        }
        false
    }

    /// C# `PrimitiveBits` (:5867)。
    pub(crate) fn primitive_bits(ty: &TypeKey) -> Option<i32> {
        if ty.namespace.as_ref() != "System" || ty.is_constructed() {
            return None;
        }
        match ty.name.as_ref() {
            "Boolean" | "SByte" | "Byte" => Some(8),
            "Char" | "Int16" | "UInt16" => Some(16),
            "Int32" | "UInt32" | "Single" => Some(32),
            "Int64" | "UInt64" | "Double" | "IntPtr" | "UIntPtr" => Some(64),
            _ => None,
        }
    }

    /// C# `AcceptsValueType` (:7998)。
    pub(crate) fn accepts_value_type(call: &SemanticExpression, index: usize) -> bool {
        let SemanticExpressionKind::Call {
            parameter_types,
            display_name,
            arguments,
            ..
        } = &call.kind
        else {
            return false;
        };
        if !parameter_types.is_empty() && index < parameter_types.len() {
            return matches!(parameter_types[index], TypeConstraint::ManagedValue { .. });
        }
        matches!(display_name.as_ref(), "op_Implicit" | "op_Explicit") && arguments.len() == 1
    }

    /// C# `TryAssembledElement` (:8009)。
    pub(crate) fn try_assembled_element(
        local: i32,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        used_same_block: &mut HashSet<(i32, i64)>,
    ) -> Option<SemanticExpression> {
        let mut found: Option<SemanticExpression> = None;
        let mut matched: Vec<(i32, i64)> = Vec::new();
        let mut saw_base = false;
        for (slot, value) in slots.iter() {
            if slot.0 != local {
                continue;
            }
            let Some(host) = Self::element_host(value, definitions) else {
                continue;
            };
            if let Some(existing) = &found {
                if *existing != host {
                    return None;
                }
            } else {
                found = Some(host);
            }
            matched.push(*slot);
            if slot.1 == 0 {
                saw_base = true;
            }
        }
        let found = found?;
        if !saw_base {
            return None;
        }
        for slot in matched {
            used_same_block.insert(slot);
        }
        Some(found)
    }

    /// C# `ElementHost` (:8057)。
    pub(crate) fn element_host(
        value: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        let mut seen: HashSet<i32> = HashSet::new();
        let mut current = value.clone();
        for _depth in 0..8 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && seen.insert(*id)
                && let Some(defined) = definitions.get(id)
            {
                current = SemanticExpression::clone(defined.as_ref());
                continue;
            }
            let derefed = SemanticDefinitions::deref(&Arc::new(current.clone()), definitions);
            current = SemanticExpression::clone(derefed.as_ref());
            match &current.kind {
                SemanticExpressionKind::ArrayElement { .. }
                    if matches!(current.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    return Some(current.clone());
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.compound" | "load.compound_part")
                    && !arguments.is_empty() =>
                {
                    current = arguments[0].clone();
                    continue;
                }
                _ => return None,
            }
        }
        None
    }
}
impl<'a> StackSlotForwardingWorker<'a> {
    /// C# `Rewrite(SemanticStatement, ..)` (:5338)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_statement(
        &self,
        statement: &SemanticStatement,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        folded: &mut i32,
    ) -> SemanticStatement {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind {
            if self.remember_spanned_lanes(
                statement,
                slots,
                unique,
                consumed_unique,
                used_same_block,
                definitions,
            ) {
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && let Some(own_lane) = self.first_register_lane(target, target)
                {
                    *folded += 1;
                    let mut kind = statement.kind.clone();
                    if let SemanticStatementKind::Assign { value, .. } = &mut kind {
                        *value = Arc::new(own_lane);
                    }
                    return SemanticStatement {
                        kind,
                        evidence: statement.evidence.clone(),
                    };
                }
                return statement.clone();
            }
            if matches!(target.kind, SemanticExpressionKind::Local { .. })
                && matches!(value.kind, SemanticExpressionKind::Local { .. })
                && let Some(lane) = self.first_register_lane(target, value)
            {
                *folded += 1;
                let mut kind = statement.kind.clone();
                if let SemanticStatementKind::Assign { value, .. } = &mut kind {
                    *value = Arc::new(lane);
                }
                return SemanticStatement {
                    kind,
                    evidence: statement.evidence.clone(),
                };
            }
        }

        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                let new_value = self.rewrite_expression(
                    value,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                );
                SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: target.clone(),
                        value: Arc::new(new_value),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Expression { value } => {
                let new_value = self.rewrite_expression(
                    value,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                );
                SemanticStatement {
                    kind: SemanticStatementKind::Expression {
                        value: Arc::new(new_value),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Return { value: Some(value) } => {
                let new_value = self.rewrite_expression(
                    value,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                );
                SemanticStatement {
                    kind: SemanticStatementKind::Return {
                        value: Some(Arc::new(new_value)),
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => {
                let new_value = self.rewrite_expression(
                    value,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                );
                SemanticStatement {
                    kind: SemanticStatementKind::Throw {
                        value: Arc::new(new_value),
                        runtime_raised: *runtime_raised,
                        is_rethrow: *is_rethrow,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::ConditionalBranch {
                condition,
                true_block,
                false_block,
            } => {
                let new_condition = self.rewrite_expression(
                    condition,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                );
                SemanticStatement {
                    kind: SemanticStatementKind::ConditionalBranch {
                        condition: Arc::new(new_condition),
                        true_block: *true_block,
                        false_block: *false_block,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                value_count,
                zero_from,
            } => {
                let new_arguments = self.rewrite_store(
                    arguments,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    folded,
                );
                SemanticStatement {
                    kind: SemanticStatementKind::StoreIntrinsic {
                        name: name.clone(),
                        arguments: new_arguments,
                        access_width: *access_width,
                        value_count: *value_count,
                        zero_from: *zero_from,
                    },
                    evidence: statement.evidence.clone(),
                }
            }
            _ => statement.clone(),
        }
    }

    /// C# `RewriteStore` (:5438)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_store(
        &self,
        arguments: &Arc<[SemanticExpression]>,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let basis = StackSlotForwarding::store_base_index(arguments);
        Arc::from(
            arguments
                .iter()
                .enumerate()
                .map(|(index, argument)| {
                    self.rewrite_expression(
                        argument,
                        slots,
                        unique,
                        consumed_unique,
                        used_same_block,
                        definitions,
                        assignments,
                        index == basis,
                        folded,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }

    /// C# `RewriteSpilledReads` (:5474)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_spilled_reads(
        &self,
        arguments: &Arc<[SemanticExpression]>,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if arguments.is_empty() {
            return arguments.clone();
        }
        let basis = StackSlotForwarding::store_base_index(arguments);
        Arc::from(
            arguments
                .iter()
                .enumerate()
                .map(|(index, argument)| {
                    if index < basis
                        && matches!(argument.kind, SemanticExpressionKind::Local { .. })
                    {
                        argument.clone()
                    } else {
                        self.rewrite_expression(
                            argument,
                            slots,
                            unique,
                            consumed_unique,
                            used_same_block,
                            definitions,
                            assignments,
                            index == basis,
                            folded,
                        )
                    }
                })
                .collect::<Vec<_>>(),
        )
    }

    /// C# `Rewrite(ImmutableArray<SemanticExpression>, ..)` (:5520)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_many(
        &self,
        expressions: &Arc<[SemanticExpression]>,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        address: bool,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        if expressions.is_empty() {
            return expressions.clone();
        }
        Arc::from(
            expressions
                .iter()
                .map(|expression| {
                    self.rewrite_expression(
                        expression,
                        slots,
                        unique,
                        consumed_unique,
                        used_same_block,
                        definitions,
                        assignments,
                        address,
                        folded,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }

    /// C# `Rewrite(SemanticExpression, ..)` (:5554)。
    /// NOTE(port): `Operation == RuntimeOperation.WriteBarrier` 臂按名
    /// `il2cpp.write_barrier` 降级（core 无 `Operation` 字段）。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_expression(
        &self,
        expression: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        address: bool,
        folded: &mut i32,
    ) -> SemanticExpression {
        if let Some(reloaded) = self.try_reload(
            expression,
            slots,
            unique,
            consumed_unique,
            used_same_block,
            definitions,
            assignments,
            &mut HashSet::new(),
            0,
        ) {
            *folded += 1;
            return reloaded;
        }

        if !address
            && let SemanticExpressionKind::Local {
                id, preferred_name, ..
            } = &expression.kind
            && !matches!(
                preferred_name.as_ref().map(|name| name.as_ref()),
                Some("sp" | "wsp" | "fp" | "x29")
            )
            && !StackSlotForwarding::keeps_address(expression, definitions)
            && !self.is_low_piece_of_piecewise_local(expression, slots, unique)
            && let Some(spilled) = StackSlotForwarding::try_take_slot(
                (*id, 0),
                Some(slots),
                unique,
                consumed_unique,
                used_same_block,
            )
        {
            *folded += 1;
            return spilled;
        }

        if matches!(expression.kind, SemanticExpressionKind::Binary { .. })
            && StackSlotForwarding::is_address_offset(expression, slots)
        {
            return expression.clone();
        }

        match &expression.kind {
            SemanticExpressionKind::Call { receiver, .. } => {
                let new_receiver = receiver.as_ref().map(|nested| {
                    Arc::new(
                        self.try_forward_slot_address(
                            nested,
                            expression,
                            slots,
                            unique,
                            consumed_unique,
                            used_same_block,
                            folded,
                        )
                        .unwrap_or_else(|| {
                            self.rewrite_expression(
                                nested,
                                slots,
                                unique,
                                consumed_unique,
                                used_same_block,
                                definitions,
                                assignments,
                                false,
                                folded,
                            )
                        }),
                    )
                });
                let new_arguments = self.rewrite_call_arguments(
                    expression,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    folded,
                );
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    ..
                } = &mut kind
                {
                    *receiver = new_receiver;
                    *arguments = new_arguments;
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::Field { receiver, .. } => {
                let new_receiver = receiver.as_ref().map(|receiver| {
                    Arc::new(self.rewrite_expression(
                        receiver,
                        slots,
                        unique,
                        consumed_unique,
                        used_same_block,
                        definitions,
                        assignments,
                        false,
                        folded,
                    ))
                });
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::Field { receiver, .. } = &mut kind {
                    *receiver = new_receiver;
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                let new_left = Arc::new(self.rewrite_expression(
                    left,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                ));
                let new_right = Arc::new(self.rewrite_expression(
                    right,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                ));
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::Binary { left, right, .. } = &mut kind {
                    *left = new_left;
                    *right = new_right;
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::Unary { operand, .. } => {
                let new_operand = Arc::new(self.rewrite_expression(
                    operand,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                ));
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::Unary { operand, .. } = &mut kind {
                    *operand = new_operand;
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let new_arguments = self.rewrite_many(
                    arguments,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                );
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::NewObject { arguments, .. } = &mut kind {
                    *arguments = new_arguments;
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "il2cpp.write_barrier"
                || expression.runtime_operation()
                    == Some(super::runtime_operations::RuntimeOperation::WriteBarrier))
                && !arguments.is_empty() =>
            {
                let first = self.rewrite_expression(
                    &arguments[0],
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    true,
                    folded,
                );
                let rest = self.rewrite_many(
                    &Arc::from(arguments[1..].to_vec()),
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                );
                let mut new_arguments = Vec::with_capacity(arguments.len());
                new_arguments.push(first);
                new_arguments.extend(rest.iter().cloned());
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut kind {
                    *arguments = Arc::from(new_arguments);
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } => {
                let address = StackSlotForwarding::is_load(name)
                    || StackSlotForwarding::is_pointer_arithmetic(name);
                let new_arguments = self.rewrite_many(
                    arguments,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    address,
                    folded,
                );
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &mut kind {
                    *arguments = new_arguments;
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                ..
            } => {
                let new_array = Arc::new(self.rewrite_expression(
                    array,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                ));
                let new_index = Arc::new(self.rewrite_expression(
                    index,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    false,
                    folded,
                ));
                let new_second = second.as_ref().map(|trailing| {
                    Arc::new(self.rewrite_expression(
                        trailing,
                        slots,
                        unique,
                        consumed_unique,
                        used_same_block,
                        definitions,
                        assignments,
                        false,
                        folded,
                    ))
                });
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::ArrayElement {
                    array,
                    index,
                    second,
                    ..
                } = &mut kind
                {
                    *array = new_array;
                    *index = new_index;
                    *second = new_second;
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            SemanticExpressionKind::Lambda { body, .. } => {
                let new_body = self.rewrite_lambda(
                    body,
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    folded,
                );
                let mut kind = expression.kind.clone();
                if let SemanticExpressionKind::Lambda { body, .. } = &mut kind {
                    *body = new_body;
                }
                SemanticExpression {
                    kind,
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                }
            }
            _ => expression.clone(),
        }
    }

    /// C# `RewriteLambda` (:5752)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_lambda(
        &self,
        body: &Arc<[SemanticStatement]>,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        folded: &mut i32,
    ) -> Arc<[SemanticStatement]> {
        if body.is_empty() {
            return body.clone();
        }
        Arc::from(
            body.iter()
                .map(|statement| {
                    self.rewrite_statement(
                        statement,
                        slots,
                        unique,
                        consumed_unique,
                        used_same_block,
                        definitions,
                        assignments,
                        folded,
                    )
                })
                .collect::<Vec<_>>(),
        )
    }

    /// C# `TrySlotAddress` (:5891) 去掉「必须在表里」那一环的形状部分
    /// （`TryForwardSlotAddress` 的 unique 臂按 `AvailableUniqueSpills.ContainsKey` 判）。
    fn slot_address_of(expression: &SemanticExpression) -> Option<(i32, i64)> {
        let converted = if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "ptr.add" | "ptr.subtract") && arguments.len() == 2)
        {
            StackSlotForwarding::pointer_binary(expression)
        } else {
            expression.clone()
        };
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &converted.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "+" | "-") {
            return None;
        }
        let (local_expr, mut offset) = if matches!(&left.kind, SemanticExpressionKind::Local { .. })
            && let Some(value) = StackSlotForwarding::try_constant(right)
        {
            (SemanticExpression::clone(left.as_ref()), value)
        } else if operator.as_ref() == "+"
            && matches!(&right.kind, SemanticExpressionKind::Local { .. })
            && let Some(value) = StackSlotForwarding::try_constant(left)
        {
            (SemanticExpression::clone(right.as_ref()), value)
        } else {
            return None;
        };
        if operator.as_ref() == "-" {
            offset = -offset;
        }
        let SemanticExpressionKind::Local { id, .. } = &local_expr.kind else {
            return None;
        };
        Some((*id, offset))
    }

    /// C# `TryForwardSlotAddress` (:5790)。
    #[allow(clippy::too_many_arguments)]
    fn try_forward_slot_address(
        &self,
        expression: &SemanticExpression,
        call: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        folded: &mut i32,
    ) -> Option<SemanticExpression> {
        let mut candidate: Option<((i32, i64), SemanticExpression)> = None;
        if let Some(slot) = StackSlotForwarding::try_slot_address(expression, slots)
            && let Some(peeked) = StackSlotForwarding::peek_slot(slot, Some(slots), unique)
        {
            candidate = Some((slot, peeked));
        }
        if candidate.is_none()
            && let Some(slot) = Self::slot_address_of(expression)
            && unique.contains_key(slot)
            && let Some(peeked) = StackSlotForwarding::peek_slot(slot, Some(slots), unique)
        {
            candidate = Some((slot, peeked));
        }
        let (slot, peeked) = candidate?;
        if self.is_whole_receiver_value(&peeked, call)
            && !self.has_raw_reads_inside(slot, &peeked)
            && let Some(value) = StackSlotForwarding::try_take_slot(
                slot,
                Some(slots),
                unique,
                consumed_unique,
                used_same_block,
            )
        {
            *folded += 1;
            return Some(value);
        }
        None
    }

    /// C# `RewriteCallArguments` (:7943)。
    #[allow(clippy::too_many_arguments)]
    fn rewrite_call_arguments(
        &self,
        call: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        folded: &mut i32,
    ) -> Arc<[SemanticExpression]> {
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return Arc::from(Vec::<SemanticExpression>::new());
        };
        if arguments.is_empty() {
            return arguments.clone();
        }
        let mut result: Vec<SemanticExpression> = Vec::with_capacity(arguments.len());
        for (index, argument) in arguments.iter().enumerate() {
            if StackSlotForwarding::accepts_value_type(call, index) {
                if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                    && let Some(element) = StackSlotForwarding::try_assembled_element(
                        *id,
                        slots,
                        definitions,
                        used_same_block,
                    )
                {
                    *folded += 1;
                    result.push(element);
                    continue;
                }
                if let SemanticExpressionKind::Local {
                    id,
                    preferred_name: Some(name),
                    ..
                } = &argument.kind
                    && matches!(name.as_ref(), "sp" | "wsp" | "fp" | "x29")
                    && !StackSlotForwarding::keeps_address(argument, definitions)
                    && !self.is_low_piece_of_piecewise_local(argument, slots, unique)
                    && let Some(copied) = StackSlotForwarding::try_take_slot(
                        (*id, 0),
                        Some(slots),
                        unique,
                        consumed_unique,
                        used_same_block,
                    )
                {
                    *folded += 1;
                    result.push(copied);
                    continue;
                }
            }
            result.push(self.rewrite_expression(
                argument,
                slots,
                unique,
                consumed_unique,
                used_same_block,
                definitions,
                assignments,
                false,
                folded,
            ));
        }
        Arc::from(result)
    }

    /// C# `RememberSpannedLanes` (:6913)。
    #[allow(clippy::too_many_arguments)]
    fn remember_spanned_lanes(
        &self,
        statement: &SemanticStatement,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return false;
        };
        let SemanticExpressionKind::Local { id: token_id, .. } = &target.kind else {
            return false;
        };
        if !matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound")
            || !definitions.contains_key(token_id)
        {
            return false;
        }
        let Some((slot_id, offset, via_value_local)) =
            StackSlotForwarding::try_load_location(value, definitions)
        else {
            return false;
        };
        if via_value_local {
            return false;
        }
        let width = StackSlotForwarding::compound_load_width(value, definitions);
        if width <= 0 {
            return false;
        }
        let Some(low) = StackSlotForwarding::peek_slot((slot_id, offset), Some(slots), unique)
        else {
            return false;
        };
        let spans = StackSlotForwarding::spans_another_spill(
            &low,
            (slot_id, offset),
            width,
            Some(slots),
            unique,
        );
        let low_is_narrow =
            StackSlotForwarding::known_width(&low).is_some_and(|low_width| low_width < width);
        if !spans && !low_is_narrow {
            return false;
        }
        let mut bytes: HashMap<i64, SemanticExpression> = HashMap::new();
        let mut delta: i64 = 0;
        while delta < width {
            if let Some(value) = StackSlotForwarding::try_take_slot(
                (slot_id, offset + delta),
                Some(slots),
                unique,
                consumed_unique,
                used_same_block,
            ) {
                bytes.insert(delta, value);
            }
            delta += 4;
        }
        self.token_lanes
            .borrow_mut()
            .get_or_insert_with(HashMap::new)
            .insert(*token_id, bytes);
        true
    }

    /// C# `FirstRegisterLane` (:6951)。
    fn first_register_lane(
        &self,
        register: &SemanticExpression,
        token: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::Local {
            preferred_name: Some(name),
            ..
        } = &register.kind
        else {
            return None;
        };
        let bytes = name.as_bytes();
        if bytes.len() < 2
            || !matches!(bytes[0], b'x' | b'w')
            || !bytes[1..].iter().all(|byte| byte.is_ascii_digit())
        {
            return None;
        }
        let SemanticExpressionKind::Local { id: token_id, .. } = &token.kind else {
            return None;
        };
        let lanes = self.token_lanes.borrow();
        let low = lanes.as_ref()?.get(token_id)?.get(&0)?.clone();
        let expected = if bytes[0] == b'x' { 8 } else { 4 };
        if StackSlotForwarding::known_width(&low) == Some(expected) {
            Some(low)
        } else {
            None
        }
    }

    /// C# `IsLowPieceOfPiecewiseLocal` (:6846)。
    fn is_low_piece_of_piecewise_local(
        &self,
        local: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
    ) -> bool {
        let TypeConstraint::ManagedValue { ty: whole_type, .. } = &local.ty else {
            return false;
        };
        let SemanticExpressionKind::Local { id, .. } = &local.kind else {
            return false;
        };
        self.piecewise_value_locals
            .as_ref()
            .is_some_and(|locals| locals.contains_key(id))
            && StackSlotForwarding::peek_slot((*id, 0), Some(slots), unique)
                .is_some_and(|low| !StackSlotForwarding::is_whole_value_of(&low, whole_type))
    }

    /// C# `IsWholeReadOfPiecewiseLocal` (:6859)；C# 的两个 out 参数合成返回值。
    fn is_whole_read_of_piecewise_local(
        &self,
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<(TypeKey, i32)> {
        let mut current = expression.clone();
        for _depth in 0..4 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(definition) = definitions.get(id)
            {
                current = SemanticExpression::clone(definition.as_ref());
                continue;
            }
            break;
        }
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == "load.compound"
            && arguments.len() == 1
            && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
            && let TypeConstraint::ManagedValue { ty, .. } = &arguments[0].ty
            && let Some(size) = self
                .piecewise_value_locals
                .as_ref()
                .and_then(|locals| locals.get(id).copied())
        {
            return Some((ty.clone(), size));
        }
        None
    }

    /// C# `StoredWidth` (:6840)。
    fn stored_width(&self, local: i32, offset: i64) -> Option<i64> {
        self.value_local_store_widths
            .as_ref()
            .and_then(|widths| widths.get(&(local, offset)).copied())
            .map(|width| width as i64)
    }

    /// C# `WrittenWithin` (:6799)。
    fn written_within(&self, slot: (i32, i64), load_width: i64) -> bool {
        self.written_offsets.as_ref().is_some_and(|written| {
            written
                .iter()
                .any(|other| other.0 == slot.0 && other.1 > slot.1 && other.1 < slot.1 + load_width)
        })
    }

    /// C# `HasRawReadsInside` (:5836)。
    fn has_raw_reads_inside(&self, slot: (i32, i64), value: &SemanticExpression) -> bool {
        let TypeConstraint::ManagedValue { ty, .. } = &value.ty else {
            return false;
        };
        let Some(size) = self
            .lookup
            .and_then(|lookup| lookup.unboxed_instance_size(ty, None))
        else {
            return false;
        };
        self.frame_reads.as_ref().is_some_and(|reads| {
            reads.get(&slot.0).is_some_and(|offsets| {
                offsets
                    .iter()
                    .any(|offset| *offset >= slot.1 && *offset < slot.1 + size as i64)
            })
        })
    }

    /// C# `IsWholeReceiverValue` (:5853)。
    fn is_whole_receiver_value(
        &self,
        value: &SemanticExpression,
        call: &SemanticExpression,
    ) -> bool {
        let SemanticExpressionKind::Call { method, .. } = &call.kind else {
            return false;
        };
        let Some(method) = method else {
            return true;
        };
        let owner = &method.declaring_type;
        match &value.ty {
            TypeConstraint::ManagedValue { ty, .. } => TypeKey::same_definition(ty, owner),
            TypeConstraint::Integer { width, .. } => StackSlotForwarding::primitive_bits(owner)
                .is_some_and(|bits| {
                    bits == *width || (bits == 8 && *width == 1 && owner.name.as_ref() == "Boolean")
                }),
            TypeConstraint::Float { width, .. } => {
                StackSlotForwarding::primitive_bits(owner).is_some_and(|bits| bits == *width)
                    && matches!(owner.name.as_ref(), "Single" | "Double")
            }
            TypeConstraint::Enum { ty, .. } => {
                TypeKey::same_definition(ty, owner)
                    || (owner.namespace.as_ref() == "System"
                        && matches!(owner.name.as_ref(), "Enum" | "ValueType" | "Object")
                        && !owner.is_constructed())
            }
            TypeConstraint::ManagedReference {
                ty: Some(referenced),
                ..
            } => self.is_sole_reference_field(owner, referenced),
            _ => false,
        }
    }

    /// C# `IsSoleReferenceField` (:5884)。
    fn is_sole_reference_field(&self, owner: &TypeKey, referenced: &TypeKey) -> bool {
        let Some(lookup) = self.lookup else {
            return false;
        };
        lookup.is_value_type(owner, None) == Some(true)
            && lookup.unboxed_instance_size(owner, None) == Some(8)
            && lookup.find_instance_field(owner, 0, None).is_some_and(|binding| {
                matches!(&binding.ty, TypeConstraint::ManagedReference { ty: Some(field), .. } if TypeKey::same_definition(field, referenced))
            })
    }

    /// C# `LeadingField` (:8168)。
    fn leading_field(
        &self,
        value: &SemanticExpression,
        ty: &TypeKey,
        width: i32,
    ) -> Option<SemanticExpression> {
        let fields = self.lookup?.value_type_instance_fields(ty, None)?;
        let leading: Vec<_> = fields.iter().filter(|field| field.offset == 0).collect();
        if leading.len() != 1 {
            return None;
        }
        let leading = leading[0];
        let field_width: i32 = match &leading.ty {
            TypeConstraint::Integer { width, .. } if *width == 1 => 1,
            TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                *width / 8
            }
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => *width / 8,
            TypeConstraint::Enum { underlying, .. } => match &**underlying {
                TypeConstraint::Integer { width, .. } if matches!(width, 8 | 16 | 32 | 64) => {
                    *width / 8
                }
                _ => 0,
            },
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            _ => 0,
        };
        if field_width != width {
            return None;
        }
        Some(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: leading.key.clone(),
                receiver: Some(Arc::new(value.clone())),
                is_static: false,
            },
            leading.ty.clone(),
            value.evidence.clone(),
        ))
    }
}
impl<'a> StackSlotForwardingWorker<'a> {
    /// C# `TryReload` (:7133)。
    #[allow(clippy::too_many_arguments)]
    fn try_reload(
        &self,
        expression: &SemanticExpression,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        assignments: &HashMap<i32, Vec<SemanticExpression>>,
        visiting_locals: &mut HashSet<i32>,
        depth: i32,
    ) -> Option<SemanticExpression> {
        if depth >= 16 {
            return None;
        }

        if let SemanticExpressionKind::Local {
            id: versioned_id, ..
        } = &expression.kind
            && !definitions.contains_key(versioned_id)
            && assignments
                .get(versioned_id)
                .is_some_and(|versions| versions.len() > 1)
        {
            return None;
        }

        if let SemanticExpressionKind::Local { id: aliased_id, .. } = &expression.kind
            && let Some(aliased_definition) = definitions.get(aliased_id)
            && matches!(&aliased_definition.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound_part")
            && !matches!(
                aliased_definition.ty,
                TypeConstraint::Float { width: 32, .. } | TypeConstraint::Integer { width: 32, .. }
            )
            && visiting_locals.insert(*aliased_id)
        {
            let result = self.try_reload(
                aliased_definition,
                slots,
                unique,
                consumed_unique,
                used_same_block,
                definitions,
                assignments,
                visiting_locals,
                depth + 1,
            );
            visiting_locals.remove(aliased_id);
            if result.is_some() {
                return result;
            }
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &expression.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
            && let Some(index) = StackSlotForwarding::try_constant(&arguments[1])
            && index >= 0
        {
            if let SemanticExpressionKind::Local { id: token_id, .. } = &arguments[0].kind {
                let lane_bytes: i64 = if *access_width > 0 {
                    *access_width as i64
                } else {
                    match &expression.ty {
                        TypeConstraint::Float { width, .. } if *width == 32 => 4,
                        TypeConstraint::Integer { width, .. } if *width == 32 => 4,
                        TypeConstraint::Float { width, .. } if *width == 64 => 8,
                        TypeConstraint::Integer { width, .. } if *width == 64 => 8,
                        TypeConstraint::Integer { width, .. } if *width == 16 => 2,
                        TypeConstraint::Integer { width, .. } if *width == 8 => 1,
                        _ => 0,
                    }
                };
                if lane_bytes > 0 {
                    let hit = {
                        let lanes = self.token_lanes.borrow();
                        lanes
                            .as_ref()
                            .and_then(|lanes| lanes.get(token_id))
                            .and_then(|bytes| bytes.get(&(index * lane_bytes)))
                            .cloned()
                    };
                    if let Some(spanned_lane) = hit {
                        return Some(spanned_lane);
                    }
                }
            }

            let part_origins =
                StackSlotForwarding::origins(&arguments[0], definitions, assignments);
            if part_origins.len() == 1 {
                if let Some((part_slot, part_offset, via_value_local)) =
                    StackSlotForwarding::try_load_location(&part_origins[0], definitions)
                    && let Some(lane) = StackSlotForwarding::try_take_lane(
                        (part_slot, part_offset),
                        index,
                        &expression.ty,
                        StackSlotForwarding::same_block_slots(via_value_local, slots),
                        unique,
                        consumed_unique,
                        used_same_block,
                        *access_width,
                    )
                {
                    return Some(lane);
                }
            } else if part_origins.len() > 1 {
                let mut temp_consumed: HashSet<(i32, i64)> = HashSet::new();
                let mut temp_used: HashSet<(i32, i64)> = HashSet::new();
                let mut agreed_lane: Option<SemanticExpression> = None;
                let mut direct_origins: Vec<SemanticExpression> = Vec::new();
                let mut all_agreed = true;
                for origin in &part_origins {
                    let lane = StackSlotForwarding::try_load_location(origin, definitions)
                        .and_then(|(part_slot, part_offset, via_value_local)| {
                            StackSlotForwarding::try_take_lane(
                                (part_slot, part_offset),
                                index,
                                &expression.ty,
                                StackSlotForwarding::same_block_slots(via_value_local, slots),
                                unique,
                                &mut temp_consumed,
                                &mut temp_used,
                                *access_width,
                            )
                        });
                    match lane {
                        Some(lane) => {
                            if agreed_lane.is_none() {
                                agreed_lane = Some(lane);
                            } else if !StackSlotForwarding::same_spill_value(
                                agreed_lane.as_ref().unwrap(),
                                &lane,
                            ) {
                                all_agreed = false;
                                break;
                            }
                        }
                        None => direct_origins.push(origin.clone()),
                    }
                }
                if all_agreed
                    && let Some(agreed_lane) = agreed_lane
                    && direct_origins.iter().all(|direct| {
                        StackSlotForwarding::matches_forwarded_lane(
                            direct,
                            &agreed_lane,
                            index,
                            definitions,
                        )
                    })
                {
                    consumed_unique.extend(temp_consumed);
                    used_same_block.extend(temp_used);
                    return Some(agreed_lane);
                }
            }

            if let SemanticExpressionKind::Local { id: frame_id, .. } = &arguments[0].kind
                && let Some(from_frame) = StackSlotForwarding::try_take_lane(
                    (*frame_id, 0),
                    index,
                    &expression.ty,
                    Some(slots),
                    unique,
                    consumed_unique,
                    used_same_block,
                    0,
                )
            {
                return Some(from_frame);
            }

            if index == 0 {
                let mut fresh_visiting: HashSet<i32> = HashSet::new();
                return self.try_reload(
                    &arguments[0],
                    slots,
                    unique,
                    consumed_unique,
                    used_same_block,
                    definitions,
                    assignments,
                    &mut fresh_visiting,
                    0,
                );
            }
        }

        if let SemanticExpressionKind::Local { id: spanned_id, .. } = &expression.kind
            && self
                .token_lanes
                .borrow()
                .as_ref()
                .is_some_and(|lanes| lanes.contains_key(spanned_id))
        {
            return None;
        }

        let expr_origins = StackSlotForwarding::origins(expression, definitions, assignments);
        if expr_origins.len() == 1 {
            return self.try_resolve_origin_reload(
                &expr_origins[0],
                &expression.ty,
                slots,
                unique,
                consumed_unique,
                used_same_block,
                definitions,
            );
        }

        if expr_origins.len() > 1 {
            let mut temp_consumed: HashSet<(i32, i64)> = HashSet::new();
            let mut temp_used: HashSet<(i32, i64)> = HashSet::new();
            let mut agreed: Option<SemanticExpression> = None;
            let mut any_reloaded = false;
            let mut direct_origins: Vec<SemanticExpression> = Vec::new();
            for origin in &expr_origins {
                let resolved = self.try_resolve_origin_reload(
                    origin,
                    &expression.ty,
                    slots,
                    unique,
                    &mut temp_consumed,
                    &mut temp_used,
                    definitions,
                );
                match resolved {
                    None => direct_origins.push(origin.clone()),
                    Some(resolved) => {
                        any_reloaded = true;
                        if agreed.is_none() {
                            agreed = Some(resolved);
                        } else if !StackSlotForwarding::same_spill_value(
                            agreed.as_ref().unwrap(),
                            &resolved,
                        ) {
                            return None;
                        }
                    }
                }
            }
            if any_reloaded
                && let Some(agreed) = agreed
                && direct_origins.iter().all(|direct| {
                    StackSlotForwarding::same_origin_value(direct, &agreed, definitions)
                })
            {
                consumed_unique.extend(temp_consumed);
                used_same_block.extend(temp_used);
                return Some(agreed);
            }
        }

        None
    }

    /// C# `TryResolveOriginReload` (:7425)。
    #[allow(clippy::too_many_arguments)]
    fn try_resolve_origin_reload(
        &self,
        origin: &SemanticExpression,
        expression_type: &TypeConstraint,
        slots: &HashMap<(i32, i64), SemanticExpression>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<SemanticExpression> {
        if let Some((whole_type, whole_size)) =
            self.is_whole_read_of_piecewise_local(origin, definitions)
            && let Some((piece_slot, piece_offset, piece_via)) =
                StackSlotForwarding::try_load_location(origin, definitions)
            && let Some(piece) = StackSlotForwarding::peek_slot(
                (piece_slot, piece_offset),
                StackSlotForwarding::same_block_slots(piece_via, slots),
                unique,
            )
            && !StackSlotForwarding::is_whole_value_of(&piece, &whole_type)
            && self
                .stored_width(piece_slot, piece_offset)
                .or_else(|| StackSlotForwarding::scalar_register_width(&piece.ty))
                .is_some_and(|piece_width| piece_width < whole_size as i64)
        {
            return None;
        }

        if let Some((slot_id, offset, via_value_local)) =
            StackSlotForwarding::try_load_location(origin, definitions)
            && let Some(peeked) = StackSlotForwarding::peek_slot(
                (slot_id, offset),
                StackSlotForwarding::same_block_slots(via_value_local, slots),
                unique,
            )
            && StackSlotForwarding::is_wide_compound_load(origin, definitions)
        {
            let load_width = StackSlotForwarding::compound_load_width(origin, definitions);
            let same_block = StackSlotForwarding::same_block_slots(via_value_local, slots);
            let narrow_with_neighbor = StackSlotForwarding::is_narrow_scalar(&peeked)
                && (StackSlotForwarding::has_neighbor_spill(
                    (slot_id, offset),
                    4,
                    same_block,
                    unique,
                ) || StackSlotForwarding::has_neighbor_spill(
                    (slot_id, offset),
                    8,
                    same_block,
                    unique,
                ) || self.written_within((slot_id, offset), load_width));
            if StackSlotForwarding::known_width(&peeked)
                .is_some_and(|peeked_width| peeked_width < load_width)
                || narrow_with_neighbor
                || StackSlotForwarding::spans_another_spill(
                    &peeked,
                    (slot_id, offset),
                    load_width,
                    same_block,
                    unique,
                )
            {
                return None;
            }
        }

        if let Some(wide_read) = StackSlotForwarding::defining_read(origin, definitions)
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name: wide_name,
                access_width: wide_width,
                ..
            } = &wide_read.kind
            && *wide_width > 4
            && StackSlotForwarding::is_load(wide_name)
            && let Some((slot_id, offset, via_value_local)) =
                StackSlotForwarding::try_load_location(origin, definitions)
            && let Some(low_write) = StackSlotForwarding::peek_slot(
                (slot_id, offset),
                StackSlotForwarding::same_block_slots(via_value_local, slots),
                unique,
            )
            && StackSlotForwarding::spans_another_spill(
                &low_write,
                (slot_id, offset),
                *wide_width as i64,
                StackSlotForwarding::same_block_slots(via_value_local, slots),
                unique,
            )
        {
            return None;
        }

        if let Some((slot_id, offset, via_value_local)) =
            StackSlotForwarding::try_load_location(origin, definitions)
            && let Some(narrow_read) = StackSlotForwarding::defining_read(origin, definitions)
            && let SemanticExpressionKind::RuntimeIntrinsic {
                name: narrow_name,
                access_width: narrow_width,
                ..
            } = &narrow_read.kind
            && *narrow_width > 0
            && *narrow_width < super::register_lanes::LANE_BYTES
            && StackSlotForwarding::is_load(narrow_name)
            && let Some(wider) = StackSlotForwarding::peek_slot(
                (slot_id, offset),
                StackSlotForwarding::same_block_slots(via_value_local, slots),
                unique,
            )
            && let TypeConstraint::ManagedValue { ty: wider_type, .. } = &wider.ty
            && let Some(wider_bytes) = self
                .lookup
                .and_then(|lookup| lookup.unboxed_instance_size(wider_type, None))
            && *narrow_width < wider_bytes
        {
            if let Some(narrowed) = self.leading_field(&wider, wider_type, *narrow_width)
                && StackSlotForwarding::try_take_slot(
                    (slot_id, offset),
                    StackSlotForwarding::same_block_slots(via_value_local, slots),
                    unique,
                    consumed_unique,
                    used_same_block,
                )
                .is_some()
            {
                return Some(narrowed);
            }
            return None;
        }

        if let Some((slot_id, offset, via_value_local)) =
            StackSlotForwarding::try_load_location(origin, definitions)
            && StackSlotForwarding::is_wide_compound_load(origin, definitions)
            && let Some(whole_held) = StackSlotForwarding::peek_slot(
                (slot_id, offset),
                StackSlotForwarding::same_block_slots(via_value_local, slots),
                unique,
            )
            && let (
                SemanticExpressionKind::Local { id: held_id, .. },
                TypeConstraint::ManagedValue { ty: held_type, .. },
            ) = (&whole_held.kind, &whole_held.ty)
            && self
                .whole_stored_locals
                .as_ref()
                .is_some_and(|locals| locals.contains(held_id))
            && let Some(held_bytes) = self
                .lookup
                .and_then(|lookup| lookup.unboxed_instance_size(held_type, None))
            && StackSlotForwarding::compound_load_width(origin, definitions) < held_bytes as i64
        {
            return None;
        }

        if let Some((slot_id, offset, via_value_local)) =
            StackSlotForwarding::try_load_location(origin, definitions)
            && let Some(value) = StackSlotForwarding::try_take_slot(
                (slot_id, offset),
                StackSlotForwarding::same_block_slots(via_value_local, slots),
                unique,
                consumed_unique,
                used_same_block,
            )
        {
            return Some(
                if StackSlotForwarding::is_wide_compound_load(origin, definitions) {
                    value
                } else {
                    StackSlotForwarding::float_lane_of_aggregate(&value, expression_type)
                },
            );
        }

        if let Some((slot_id, offset, via_value_local)) =
            StackSlotForwarding::try_load_location(origin, definitions)
            && !StackSlotForwarding::is_wide_compound_load(origin, definitions)
            && let Some(interior) = self.try_take_interior(
                slot_id,
                offset,
                expression_type,
                StackSlotForwarding::same_block_slots(via_value_local, slots),
                unique,
                consumed_unique,
                used_same_block,
            )
        {
            return Some(interior);
        }

        None
    }

    /// C# `TryTakeInterior` (:7556)。
    #[allow(clippy::too_many_arguments)]
    fn try_take_interior(
        &self,
        local: i32,
        offset: i64,
        loaded: &TypeConstraint,
        slots: Option<&HashMap<(i32, i64), SemanticExpression>>,
        unique: &AvailableUniqueSpills,
        consumed_unique: &mut HashSet<(i32, i64)>,
        used_same_block: &mut HashSet<(i32, i64)>,
    ) -> Option<SemanticExpression> {
        if !matches!(loaded, TypeConstraint::Float { width, .. } if *width <= 32)
            && !matches!(loaded, TypeConstraint::Unknown { .. })
        {
            return None;
        }
        if self
            .written_offsets
            .as_ref()
            .is_some_and(|written| written.contains(&(local, offset)))
        {
            return None;
        }
        for delta in [4_i64, 8, 12] {
            if offset < delta {
                break;
            }
            if self.written_within((local, offset - delta), delta + 4) {
                continue;
            }
            let Some(stored) = StackSlotForwarding::try_take_slot(
                (local, offset - delta),
                slots,
                unique,
                consumed_unique,
                used_same_block,
            ) else {
                continue;
            };
            if !StackSlotForwarding::is_interior_aggregate(&stored) {
                continue;
            }
            if StackSlotForwarding::known_width(&stored)
                .is_some_and(|stored_width| stored_width < delta + 4)
            {
                continue;
            }
            return Some(StackSlotForwarding::extract_float_lane(&stored, delta / 4));
        }
        None
    }

    /// `SpillStability.DropChanged` 对值表 `slots` 的适配。
    /// NOTE(port): `drop_changed` 按 `Arc` 分配地址缓存依赖，入参是 Arc 值表；
    /// 这里每次重包一层 Arc（依赖按调用重算，结果相同），删键同步回值表。
    fn stability_drop_changed(
        stability: &SpillStability,
        writes: &StatementWrites,
        slots: &mut HashMap<(i32, i64), SemanticExpression>,
        unchanged_local: Option<i32>,
    ) {
        stability.drop_changed_values(writes, slots, unchanged_local);
    }
}
impl<'a> StackSlotForwardingWorker<'a> {
    /// C# `ApplyCore` (:61)。
    /// NOTE(port): 待删语句的身份——C# 按语句引用相等（`ReferenceEqualityComparer`），
    /// Rust 按 (块号, 语句下标) 记（与 `handed_out_addresses` 既有口径一致）。
    fn apply_core(
        &mut self,
        method: SemanticMethod,
        bound_handed_out_reads: bool,
        own_read_floors: Option<&khymics_core::FxIndexMap<i32, i64>>,
    ) -> StackSlotForwardingResult {
        let lookup = self.lookup;
        self.token_lanes = RefCell::new(None);
        self.frame_reads = Some(StackSlotForwarding::frame_reads_of_method(&method));
        self.piecewise_value_locals =
            Some(StackSlotForwarding::piecewise_value_locals(&method, lookup));
        self.value_local_store_widths =
            Some(StackSlotForwarding::value_local_store_widths(&method));
        self.whole_stored_locals = Some(StackSlotForwarding::whole_stored_locals(&method, lookup));
        self.written_offsets = Some(StackSlotForwarding::written_offsets(&method));
        let part_only_tokens = StackSlotForwarding::part_only_tokens(&method);
        let escaped = StackSlotForwarding::collect_byref_escaped_locals(&method, lookup);
        let assignments = StackSlotForwarding::collect_assignments(&method);
        let (mut unique, field_backed) =
            StackSlotForwarding::collect_unique_spills(&method, &escaped, &assignments);
        if !disabled_spill_value_stability() {
            unique.retain(|_, value| SpillStability::is_reevaluable(value));
        }

        let field_forward = StackSlotForwarding::forward_field_backed_loads(&method, &field_backed);
        let field_folded = field_forward.folded;
        let working = if field_folded == 0 {
            method
        } else {
            field_forward.method
        };
        let definitions = SemanticDefinitions::collect(&working);
        let context = working.method.declaring_type.clone();
        let rewritten_slots =
            StackSlotForwarding::rewritten_slots(&working, &unique, lookup, Some(&context));
        let mut rewritten: HashMap<i32, SemanticBlock> = HashMap::new();
        let mut consumed_unique: HashSet<(i32, i64)> = HashSet::new();
        let mut used_same_block: HashSet<(i32, i64)> = HashSet::new();
        let mut unique_folded: i32 = 0;
        let normal_predecessors = StackSlotForwarding::normal_predecessors(&working);
        let unique_predecessor =
            StackSlotForwarding::unique_normal_predecessors(&normal_predecessors, &working);
        let mut outgoing_slots: HashMap<i32, HashMap<(i32, i64), SemanticExpression>> =
            HashMap::new();
        let mut forwarded_across_blocks: HashSet<(i32, i64)> = HashSet::new();
        let mut pending_drops: Vec<(i32, usize, SemanticStatement)> = Vec::new();
        let mut frame_locals = StackSlotForwarding::seed_stack_pointer_locals(&working);
        for phi in StackSlotForwarding::exclusive_frame_phis(&working, &frame_locals) {
            frame_locals.insert(phi, true);
        }
        let stability: Option<SpillStability> = if disabled_spill_value_stability() {
            None
        } else {
            Some(SpillStability::new(
                &working,
                definitions.clone(),
                frame_locals.clone(),
            ))
        };
        let unique_arcs: HashMap<(i32, i64), Arc<SemanticExpression>> = unique
            .iter()
            .map(|(slot, value)| (*slot, Arc::new(value.clone())))
            .collect();
        let multi_def_frame_locals = StackSlotForwarding::collect_multi_def_frame_locals(
            &working,
            &definitions,
            &mut frame_locals,
        );
        let unique_availability = StackSlotForwarding::analyze_unique_availability(
            &working,
            &unique,
            &rewritten_slots,
            &definitions,
            &assignments,
            lookup,
            Some(&context),
            stability.as_ref(),
            &mut frame_locals,
            &multi_def_frame_locals,
        );
        let blocked_unique: Arc<RefCell<HashSet<(i32, i64)>>> =
            Arc::new(RefCell::new(HashSet::new()));
        let unique_shared: Arc<HashMap<(i32, i64), SemanticExpression>> = Arc::new(unique);

        for block in StackSlotForwarding::reverse_post_order(&working) {
            let mut statements: Option<Vec<SemanticStatement>> = None;
            let mut slots: HashMap<(i32, i64), SemanticExpression> = HashMap::new();
            let mut slot_widths: HashMap<(i32, i64), i32> = HashMap::new();
            let mut consumed: HashSet<(i32, i64)> = HashSet::new();
            let mut changed = false;
            let available: Arc<RefCell<HashMap<(i32, i64), UniqueReach>>> = Arc::new(RefCell::new(
                unique_availability
                    .get(&block.id)
                    .cloned()
                    .unwrap_or_default(),
            ));
            let visible_unique = AvailableUniqueSpills::new_shared(
                unique_shared.clone(),
                available.clone(),
                blocked_unique.clone(),
            );
            let mut inherited: HashSet<(i32, i64)> = HashSet::new();
            if let Some(predecessor) = unique_predecessor.get(&block.id).copied() {
                if let Some(reaching) = outgoing_slots.get(&predecessor) {
                    StackSlotForwarding::inherit_frame_slots(
                        reaching,
                        &mut slots,
                        &mut inherited,
                        &definitions,
                        &mut frame_locals,
                    );
                }
            } else if let Some(predecessors) = normal_predecessors.get(&block.id) {
                StackSlotForwarding::inherit_agreed_frame_slots(
                    predecessors,
                    &outgoing_slots,
                    &mut slots,
                    &mut inherited,
                    &definitions,
                    &mut frame_locals,
                    &working,
                    stability.as_ref(),
                );
            }

            let mut assigned_in_block: HashMap<i32, SemanticExpression> = HashMap::new();
            for (statement_index, statement) in block.statements.iter().enumerate() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    assigned_in_block.insert(*id, SemanticExpression::clone(value.as_ref()));
                }

                let writes = match &stability {
                    Some(stability) => stability.writes_at(block.id, statement_index as i32),
                    None => StatementWrites::nothing(),
                };
                if let Some(stab) = &stability
                    && writes.memory == StorageRegion::ANY
                    && stab.writes_before_slot_read(statement, &slots)
                {
                    Self::stability_drop_changed(stab, &writes, &mut slots, None);
                    stab.mark_changed(
                        &writes,
                        &unique_arcs,
                        &mut *available.borrow_mut(),
                        None,
                    );
                }

                if matches!(statement.kind, SemanticStatementKind::MemoryFence { .. }) {
                    slots.clear();
                    slot_widths.clear();
                    {
                        let mut avail = available.borrow_mut();
                        for key in unique_shared.keys() {
                            avail.insert(*key, UniqueReach::Other);
                        }
                    }
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..statement_index].iter().cloned());
                        prefix
                    });
                    out.push(statement.clone());
                    continue;
                }

                let spills = StackSlotForwarding::collect_spills(statement);
                if !spills.is_empty() {
                    used_same_block.clear();
                    StackSlotForwarding::kill_overwritten_slots(
                        statement,
                        &spills,
                        &mut slots,
                        &mut slot_widths,
                    );
                    for (slot, _) in &spills {
                        StackSlotForwarding::drop_slots_reading(
                            &mut slots,
                            slot.0,
                            slot.1,
                            Some(16),
                            &definitions,
                        );
                    }
                    let stored = if let SemanticStatementKind::StoreIntrinsic {
                        name,
                        arguments,
                        access_width,
                        value_count,
                        zero_from,
                    } = &statement.kind
                    {
                        let new_arguments = self.rewrite_spilled_reads(
                            arguments,
                            &slots,
                            &visible_unique,
                            &mut consumed_unique,
                            &mut used_same_block,
                            &definitions,
                            &assignments,
                            &mut unique_folded,
                        );
                        SemanticStatement {
                            kind: SemanticStatementKind::StoreIntrinsic {
                                name: name.clone(),
                                arguments: new_arguments,
                                access_width: *access_width,
                                value_count: *value_count,
                                zero_from: *zero_from,
                            },
                            evidence: statement.evidence.clone(),
                        }
                    } else {
                        statement.clone()
                    };
                    let per_lane_width: i32 =
                        if let SemanticStatementKind::StoreIntrinsic { access_width, .. } =
                            &statement.kind
                            && *access_width > 0
                        {
                            (*access_width / (spills.len().max(1) as i32)).max(1)
                        } else {
                            8
                        };
                    for (slot, value) in &spills {
                        slot_widths.insert(*slot, per_lane_width);
                        let rewritten_value = self.rewrite_expression(
                            value,
                            &slots,
                            &visible_unique,
                            &mut consumed_unique,
                            &mut used_same_block,
                            &definitions,
                            &assignments,
                            false,
                            &mut unique_folded,
                        );
                        slots.insert(*slot, rewritten_value);
                        if let Some(stab) = &stability
                            && slots
                                .get(slot)
                                .is_some_and(|value| !SpillStability::is_reevaluable(value))
                        {
                            let _ = stab;
                            slots.remove(slot);
                        }
                    }
                    for key in &used_same_block {
                        consumed.insert(*key);
                    }
                    let stored_changed = stored != *statement;
                    changed |= stored_changed;
                    if stored_changed || statements.is_some() {
                        let out = statements.get_or_insert_with(|| {
                            let mut prefix = Vec::with_capacity(block.statements.len());
                            prefix.extend(block.statements[..statement_index].iter().cloned());
                            prefix
                        });
                        out.push(stored);
                    }
                    StackSlotForwarding::kill_handed_out_slots(
                        statement,
                        &mut slots,
                        &definitions,
                        lookup,
                        Some(&context),
                        &mut frame_locals,
                    );
                    StackSlotForwarding::apply_unique_spill_transfer(
                        statement,
                        &spills,
                        &mut *available.borrow_mut(),
                        &unique_shared,
                        &rewritten_slots,
                        &definitions,
                        &assignments,
                        lookup,
                        Some(&context),
                        &assigned_in_block,
                    );
                    if let Some(stab) = &stability {
                        Self::stability_drop_changed(stab, &writes, &mut slots, None);
                        stab.mark_changed(
                            &writes,
                            &unique_arcs,
                            &mut *available.borrow_mut(),
                            None,
                        );
                    }
                    continue;
                }

                used_same_block.clear();
                let next = self.rewrite_statement(
                    statement,
                    &slots,
                    &visible_unique,
                    &mut consumed_unique,
                    &mut used_same_block,
                    &definitions,
                    &assignments,
                    &mut unique_folded,
                );
                for key in &used_same_block {
                    consumed.insert(*key);
                }
                StackSlotForwarding::kill_handed_out_slots(
                    statement,
                    &mut slots,
                    &definitions,
                    lookup,
                    Some(&context),
                    &mut frame_locals,
                );
                if StackSlotForwarding::may_write_frame(
                    statement,
                    &definitions,
                    &mut frame_locals,
                    Some(&multi_def_frame_locals),
                ) {
                    StackSlotForwarding::kill_all_frame_slots(
                        &mut slots,
                        &mut *available.borrow_mut(),
                        &unique_shared,
                        &definitions,
                        &mut frame_locals,
                    );
                    slot_widths.clear();
                }
                if let SemanticStatementKind::Assign { target, .. } = &next.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    StackSlotForwarding::drop_slots_holding(&mut slots, &inherited, *id);
                    StackSlotForwarding::drop_slots_keyed_by(&mut slots, &mut inherited, *id);
                }
                if let Some(stab) = &stability {
                    let reloaded = match &next.kind {
                        SemanticStatementKind::Assign { target, value } if matches!((&target.kind, &value.as_ref().kind), (SemanticExpressionKind::Local { id: kept, .. }, SemanticExpressionKind::Local { id: same, .. }) if kept == same) => {
                            if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                Some(*id)
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    Self::stability_drop_changed(stab, &writes, &mut slots, reloaded);
                    stab.mark_changed(
                        &writes,
                        &unique_arcs,
                        &mut *available.borrow_mut(),
                        reloaded,
                    );
                }
                let next_changed = next != *statement;
                changed |= next_changed;
                if next_changed || statements.is_some() {
                    let out = statements.get_or_insert_with(|| {
                        let mut prefix = Vec::with_capacity(block.statements.len());
                        prefix.extend(block.statements[..statement_index].iter().cloned());
                        prefix
                    });
                    out.push(next);
                }
            }

            {
                let spanned_tokens: HashSet<i32> = self
                    .token_lanes
                    .borrow()
                    .as_ref()
                    .map(|lanes| lanes.keys().copied().collect())
                    .unwrap_or_default();
                if !spanned_tokens.is_empty() {
                    let statements = statements
                        .get_or_insert_with(|| block.statements.iter().cloned().collect());
                    for index in (0..statements.len()).rev() {
                        let token_id = match &statements[index].kind {
                            SemanticStatementKind::Assign { target, value }
                                if matches!(&target.kind, SemanticExpressionKind::Local { .. })
                                    && matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "load.compound") =>
                            {
                                if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                                    Some(*id)
                                } else {
                                    None
                                }
                            }
                            _ => None,
                        };
                        let Some(token_id) = token_id else {
                            continue;
                        };
                        if !spanned_tokens.contains(&token_id)
                            || part_only_tokens.get(&token_id) != Some(&block.id)
                        {
                            continue;
                        }
                        let still_read_elsewhere = statements
                            .iter()
                            .enumerate()
                            .filter(|(at, _)| *at != index)
                            .any(|(_, other)| {
                                SemanticExpressionWalk::any_statement(other, &mut |item| {
                                    matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == token_id)
                                })
                            });
                        if !still_read_elsewhere {
                            statements.remove(index);
                            changed = true;
                        }
                    }
                }
            }

            outgoing_slots.insert(block.id, std::mem::take(&mut slots));
            let mut consumed_here: HashSet<(i32, i64)> = HashSet::new();
            for slot in &consumed {
                if !StackSlotForwarding::is_frame_slot(*slot, &definitions, &mut frame_locals) {
                    continue;
                }
                if !inherited.contains(slot) {
                    consumed_here.insert(*slot);
                } else if unique_shared.contains_key(slot) {
                    consumed_unique.insert(*slot);
                } else {
                    forwarded_across_blocks.insert(*slot);
                }
            }
            if !consumed_here.is_empty() {
                let current: &[SemanticStatement] = match &statements {
                    Some(statements) => &statements[..],
                    None => &block.statements[..],
                };
                for (index, statement) in current.iter().enumerate() {
                    if StackSlotForwarding::spill_consumed(statement, &consumed_here) {
                        pending_drops.push((block.id, index, statement.clone()));
                    }
                }
            }
            if changed {
                let statements =
                    statements.unwrap_or_else(|| block.statements.iter().cloned().collect());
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
        consumed_unique.retain(|slot| !blocked_unique.borrow().contains(slot));

        if !consumed_unique.is_empty() {
            for block in &working.blocks {
                let source: &SemanticBlock = rewritten.get(&block.id).unwrap_or(block);
                for (index, statement) in source.statements.iter().enumerate() {
                    if StackSlotForwarding::spill_consumed(statement, &consumed_unique) {
                        pending_drops.push((block.id, index, statement.clone()));
                    }
                }
            }
        }

        if !pending_drops.is_empty() {
            let rewritten_index: IndexMap<i32, &SemanticBlock> =
                rewritten.iter().map(|(id, block)| (*id, block)).collect();
            let provisioned = super::semantic_reachability::SemanticReachability::keep_reachable(
                &working,
                &rewritten_index,
            );
            let doomed: HashSet<(i32, usize)> = pending_drops
                .iter()
                .map(|(id, index, _)| (*id, *index))
                .collect();
            let mut still_read: Vec<(i32, i64)> = Vec::new();
            let mut still_read_whole: Vec<(i32, i64, i64)> = Vec::new();
            for block in &provisioned.blocks {
                for (index, statement) in block.statements.iter().enumerate() {
                    if !doomed.contains(&(block.id, index)) {
                        still_read.extend(StackSlotForwarding::reads_of(statement, &definitions));
                        still_read_whole
                            .extend(StackSlotForwarding::block_reads_of(statement, &definitions));
                    }
                }
            }
            let handed_out: HashSet<(i32, i64)> =
                StackSlotForwarding::handed_out_addresses(&provisioned, &doomed, &definitions)
                    .into_iter()
                    .collect();
            let unknown_call_bases: Vec<(i32, i64)> = if bound_handed_out_reads {
                Vec::new()
            } else {
                StackSlotForwarding::handed_out_unknown_call_bases(
                    &provisioned,
                    &doomed,
                    &definitions,
                )
            };
            let mut touched: HashMap<i32, Vec<usize>> = HashMap::new();
            let mut dropped: i32 = 0;
            for (block_id, stmt_index, statement) in &pending_drops {
                let spills = StackSlotForwarding::collect_spills(statement);
                let whole_read_keeps = spills.iter().any(|(slot, value)| {
                    if StackSlotForwarding::is_zero_or_placeholder(value) {
                        return false;
                    }
                    let resolved = StackSlotForwarding::resolved_slot(*slot, &definitions);
                    still_read_whole.iter().any(|(local, start, end)| {
                        (*local == slot.0 && *start <= slot.1 && slot.1 < *end)
                            || (*local == resolved.0 && *start <= resolved.1 && resolved.1 < *end)
                    })
                });
                let keep = StackSlotForwarding::is_worth_keeping(
                    statement,
                    &still_read,
                    &definitions,
                    stability.as_ref(),
                ) || spills.iter().any(|(slot, _)| {
                    handed_out.contains(slot)
                        || handed_out
                            .contains(&StackSlotForwarding::resolved_slot(*slot, &definitions))
                }) || (!unknown_call_bases.is_empty()
                    && spills.iter().any(|(slot, _)| {
                        StackSlotForwarding::is_covered_by_unknown_call_base(
                            *slot,
                            &unknown_call_bases,
                        ) || StackSlotForwarding::is_covered_by_unknown_call_base(
                            StackSlotForwarding::resolved_slot(*slot, &definitions),
                            &unknown_call_bases,
                        )
                    }))
                    || whole_read_keeps;
                if keep {
                    continue;
                }
                touched.entry(*block_id).or_default().push(*stmt_index);
                dropped += 1;
            }
            for block in &working.blocks {
                if let Some(list) = touched.get(&block.id) {
                    let source = rewritten
                        .get(&block.id)
                        .cloned()
                        .unwrap_or_else(|| block.clone());
                    let doomed_indices: HashSet<usize> = list.iter().copied().collect();
                    let kept: Vec<SemanticStatement> = source
                        .statements
                        .iter()
                        .enumerate()
                        .filter(|(index, _)| !doomed_indices.contains(index))
                        .map(|(_, statement)| statement.clone())
                        .collect();
                    rewritten.insert(
                        block.id,
                        SemanticBlock::with_exception_successors(
                            source.id,
                            kept,
                            source.exception_successors.clone(),
                        ),
                    );
                }
            }
            unique_folded += dropped;
        }

        unique_folded += StackSlotForwarding::remove_dead_frame_stores(
            &working,
            &mut rewritten,
            &forwarded_across_blocks,
            &mut frame_locals,
            &definitions,
            lookup,
            Some(&context),
            bound_handed_out_reads,
            &escaped,
            own_read_floors,
        );

        let folded = field_folded + unique_folded;
        if folded == 0 {
            return StackSlotForwardingResult {
                method: working,
                folded: 0,
            };
        }
        let result_method = if unique_folded == 0 {
            working
        } else {
            let rewritten_index: IndexMap<i32, SemanticBlock> = rewritten
                .iter()
                .map(|(id, block)| (*id, block.clone()))
                .collect();
            super::semantic_reachability::SemanticReachability::keep_reachable(
                &working,
                &rewritten_index,
            )
        };
        let final_method = StackSlotForwarding::project_vector_select_lanes(&result_method)
            .unwrap_or(result_method);
        StackSlotForwardingResult {
            method: final_method,
            folded,
        }
    }
}
