//! Port of `Khymics.Decompiler/Semantics/FrameCopyPropagation.cs` (5861 lines).
//!
//! `MayReadStackArguments`/`LowestFrameRead`/`FrameHolders`/`DropDeadFrameStores`
//! 已按 C# 原式落地。
//!
//! NOTE(port): F2k 已按 C# 原式落地 `Step`/`Visit`/`VisitEffects`/`NoteRead`/
//! `Normalize`/`Resolve`/`MakeSource` 簇（FrameCopyPropagation.cs:708-2911），
//! 含其依赖的 `Shape`/`FrameOffset`/`Width`/`IsFrameAddress`、以及提前落地的
//! Rewrite 区小助手 `WholeSource`(:3687)/`KlassToken`(:3322)/`KlassType`(:3394)/
//! `BoxedSize`(:3377)/`BoxBytes`(:3390)/`PrimitiveSize`(:3423)/`ReturnSize`(:5792)/
//! `Transportable`(:5760)+`EnsureMutationSets`(:5390)/`LoadedWidth`(:5812)/
//! `NaturalWidth`(:5827)/`ValueWidth`(:5747)。F2m 已按 C# 原式落地
//! `CoalescedCopies` 簇（:2145-2424）与 `Rewrite`（:2912-5859）全区（含其全部
//! 辅助方法）；`apply` 已接线到真实 `Rewrite`（仍保留 `DropDeadFrameStores`
//! 组合，与 C# :68-75 一致）。`Trace` 分支略去（F2j 约定）。各字典的身份键
//! 选择逐字段注在 `Analysis` 定义处；表达式计划表以 `expr_key` 为键存、末尾
//! 换成 `(Arc, Arc)` 结构键喂 `SemanticReachability::replace_by_reference`
//! （见 `rewrite` 末尾 NOTE）。
//! Param `jumpTables: JumpTableRegistry?` 按 C# 原式在 `apply` 签名上，
//! `Run` 里经 `SemanticJumpTables::targets` 并入后继。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind, Signedness,
    TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::access_path_facts::AccessPathFacts;
use super::address_form::AddressForm;
use super::allocation_ctor_folding::try_parse_type_usage_name;
use super::by_ref_parameter_access_folding::ByRefParameterAccessFolding;
use super::frame_byte_intervals::FrameByteIntervals;
use super::frame_pointer_address_folding::FramePointerAddressFolding;
use super::fully_shared_generic_abi::FullySharedGenericAbi;
use super::known_pure_calls::KnownPureCalls;
use super::lane_inserts::LaneInserts;
use super::proposal_verifier::ProposalVerifier;
use super::register_lanes::{LANE_BYTES, LOAD};
use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_definitions::SemanticDefinitions;
use super::semantic_dump::SemanticDump;
use super::semantic_flow::SemanticFlow;
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

use super::semantic_jump_tables::SemanticJumpTables;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{AbiTypeKeys, IInstanceFieldLookup};
use super::stack_argument_binding::StackArgumentBinding;
use super::storage_regions::{StorageRegion, StorageRegions};
use super::wide_access_evidence::WideAccessEvidence;
/// C# `record FrameCopyPropagationResult(SemanticMethod Method, int Folded)`.
#[derive(Debug)]
pub struct FrameCopyPropagationResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub struct FrameCopyPropagation;

impl FrameCopyPropagation {
    /// 这次调用可能经被调方的入口 sp 读调用方出参区里的栈传实参。
    /// C# `MayReadStackArguments` (FrameCopyPropagation.cs:91)。
    ///
    /// NOTE(port): C# 第一臂「已认运行时 helper（Operation 非 null）且实参 ≤4」在 Rust
    /// 里无对应信息（core 的 RuntimeIntrinsic 没有 Operation 字段），其余 `call.*`
    /// （RegisterOnlyHelpers 除外）保守地都算可能读——覆盖面比 C# 略大，不会漏判。
    pub fn may_read_stack_arguments(expression: &SemanticExpression) -> bool {
        const REGISTER_ONLY_HELPERS: &[&str] = &[
            "call.memcpy",
            "call.memmove",
            "call.memset",
            "call.modf",
            "call.modff",
            "call.exp2",
            "call.exp2f",
            "call.sincos",
            "call.sincosf",
            "call.box",
            "call.unbox",
            "call.__cxa_begin_catch",
            "call.__cxa_end_catch",
        ];
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                name.starts_with("call.") && !REGISTER_ONLY_HELPERS.contains(&name.as_ref())
            }
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => {
                (!parameter_types.is_empty() && arguments.len() < parameter_types.len())
                    || StackArgumentBinding::has_pending_stack_arguments(expression)
            }
            _ => false,
        }
    }

    /// 方法自己的局部在帧上的最低偏移（改写之前）。C# `LowestFrameRead` (:106)。
    pub fn lowest_frame_read(
        method: &SemanticMethod,
        known: Option<&IndexMap<i32, Arc<SemanticExpression>>>,
    ) -> Option<i64> {
        let owned_definitions;
        let definitions = match known {
            Some(definitions) => definitions,
            None => {
                owned_definitions = SemanticDefinitions::collect(method);
                &owned_definitions
            }
        };
        let mut lowest: Option<i64> = None;
        let note = |parts: &[SemanticExpression], lowest: &mut Option<i64>| {
            let mut address = AddressForm::zero();
            for part in parts {
                address = address.plus(&AddressForm::of(&Arc::new(part.clone()), definitions));
            }
            if address.is_frame() && lowest.is_none_or(|current| address.constant < current) {
                *lowest = Some(address.constant);
            }
        };
        for node in method
            .blocks
            .iter()
            .flat_map(|b| b.statements.iter())
            .flat_map(SemanticExpressionWalk::all_statement)
        {
            match &node.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                    note(arguments, &mut lowest);
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if name.starts_with("call.") => {
                    for argument in arguments.iter() {
                        note(std::slice::from_ref(argument), &mut lowest);
                    }
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    structure_return,
                    ..
                } => {
                    if let Some(receiver) = receiver {
                        note(std::slice::from_ref(&**receiver), &mut lowest);
                    }
                    for argument in arguments.iter() {
                        note(std::slice::from_ref(argument), &mut lowest);
                    }
                    if let Some(buffer) = structure_return {
                        note(std::slice::from_ref(&**buffer), &mut lowest);
                    }
                }
                _ => {}
            }
        }
        lowest
    }

    /// C# `FrameHolders` (FrameCopyPropagation.cs:157)：赋过栈地址、却不止赋一次的局部。
    fn frame_holders(
        method: &SemanticMethod,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> std::collections::HashSet<i32> {
        let mut holders = std::collections::HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            if let khymics_core::ir::SemanticStatementKind::Assign { target, value } =
                &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && !definitions.contains_key(id)
                && !matches!(value.kind, SemanticExpressionKind::Constant { .. })
                && AddressForm::of(value, definitions).is_frame()
            {
                holders.insert(*id);
            }
        }
        holders
    }

    fn frame_of(
        parts: &[SemanticExpression],
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> Option<i64> {
        let mut address = AddressForm::zero();
        for part in parts {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), definitions));
        }
        address.is_frame().then_some(address.constant)
    }

    fn is_frame_address(
        expression: &SemanticExpression,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
    ) -> bool {
        !matches!(expression.kind, SemanticExpressionKind::Constant { .. })
            && AddressForm::of(&Arc::new(expression.clone()), definitions).is_frame()
    }

    /// C# `Scan` (:349，`DropDeadFrameStores` 内)：记下栈上的读；发现栈地址被当成值用就返回 false。
    ///
    /// NOTE(port): C# 的 `RuntimeOperation.WriteBarrier/MemoryBarrier` 臂依赖 core 缺失的
    /// `RuntimeIntrinsic.Operation` 字段，该臂略去（按名匹配的写屏障臂照常）。
    fn scan_frame_copy(
        expression: &SemanticExpression,
        assigned_to_local: bool,
        definitions: &IndexMap<i32, Arc<SemanticExpression>>,
        frame_holders: &std::collections::HashSet<i32>,
        reads: &mut Vec<(i64, i64)>,
    ) -> bool {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                if let Some(frame) = Self::frame_of(arguments, definitions) {
                    let width = if *access_width > 0 {
                        *access_width as i64
                    } else if name.as_ref() == "load.compound" {
                        32
                    } else {
                        0
                    };
                    if width <= 0 {
                        return false;
                    }
                    reads.push((frame, frame + width));
                    return true;
                }
            }
            SemanticExpressionKind::Lambda { .. } => {
                for child in SemanticExpressionWalk::children(expression) {
                    if !Self::scan_frame_copy(&child, false, definitions, frame_holders, reads) {
                        return false;
                    }
                }
                return true;
            }
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(
                    name.as_ref(),
                    "il2cpp.write_barrier" | "il2cpp.memory_barrier"
                ) =>
            {
                return true;
            }
            _ => {}
        }
        let holder = matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if frame_holders.contains(id));
        if !assigned_to_local && (Self::is_frame_address(expression, definitions) || holder) {
            return false;
        }
        if assigned_to_local && Self::is_frame_address(expression, definitions) {
            return true;
        }
        for child in SemanticExpressionWalk::children(expression) {
            if !Self::scan_frame_copy(&child, false, definitions, frame_holders, reads) {
                return false;
            }
        }
        true
    }

    /// C# `DropDeadFrameStores` (:171)：栈上的写没有任何栈上的读与它的字节重叠、且栈地址
    /// 从未被当成值交出去时删掉。返回 `(method, removed)`；形状不明或地址交出去时整体不删。
    pub(crate) fn drop_dead_frame_stores(
        method: &SemanticMethod,
        lowest_local: Option<i64>,
    ) -> (SemanticMethod, i32) {
        let definitions = SemanticDefinitions::collect(method);
        // 调用时的 sp：可能带栈传实参的调用读 [sp, 本方法最低的局部)。
        let call_sp = FramePointerAddressFolding::body_stack_pointer(&definitions);
        let outgoing_end = match call_sp {
            Some(_) => lowest_local.unwrap_or(i64::MAX),
            None => 0,
        };
        let frame_holders = Self::frame_holders(method, &definitions);
        let mut reads: Vec<(i64, i64)> = Vec::new();
        let mut stores: std::collections::HashMap<(i32, usize), (i64, i64)> =
            std::collections::HashMap::new();
        let mut frame_pointer_stores: std::collections::HashSet<(i32, usize)> =
            std::collections::HashSet::new();
        // 结果没人用的读（等着 DCE 收掉）不算读。
        let mut used: std::collections::HashSet<i32> = std::collections::HashSet::new();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            let nodes: Vec<Arc<SemanticExpression>> = match &statement.kind {
                khymics_core::ir::SemanticStatementKind::Assign { target, value }
                    if matches!(&target.kind, SemanticExpressionKind::Local { .. }) =>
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

        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                for node in SemanticExpressionWalk::all_statement(statement) {
                    let mut handled = false;
                    if let SemanticExpressionKind::Call { arguments, .. } = &node.kind
                        && StackArgumentBinding::has_pending_stack_arguments(&node)
                    {
                        handled = true;
                        for argument in arguments.iter() {
                            if let Some((offset, size, tail_call)) =
                                StackArgumentBinding::is_placeholder(argument)
                                && let Some(at) =
                                    StackArgumentBinding::call_stack_pointer(tail_call, call_sp)
                            {
                                reads.push((
                                    at + offset as i64,
                                    at + offset as i64 + (size.max(1) as i64),
                                ));
                            }
                        }
                    } else if let SemanticExpressionKind::NewObject { arguments, .. } = &node.kind
                        && arguments.iter().any(|argument| {
                            StackArgumentBinding::is_placeholder(argument).is_some()
                        })
                    {
                        handled = true;
                        for argument in arguments.iter() {
                            if let Some((offset, size, tail_call)) =
                                StackArgumentBinding::is_placeholder(argument)
                                && let Some(at) =
                                    StackArgumentBinding::call_stack_pointer(tail_call, call_sp)
                            {
                                reads.push((
                                    at + offset as i64,
                                    at + offset as i64 + (size.max(1) as i64),
                                ));
                            }
                        }
                    } else if let Some(sp) = call_sp
                        && Self::may_read_stack_arguments(&node)
                    {
                        handled = true;
                        if outgoing_end > sp {
                            reads.push((sp, outgoing_end));
                        } else {
                            reads.push((sp, i64::MAX));
                        }
                    }
                    let _ = handled;
                }

                if let khymics_core::ir::SemanticStatementKind::StoreIntrinsic {
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                {
                    let address_count = if arguments.len() >= 3
                        && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
                    {
                        2
                    } else {
                        1
                    };
                    if arguments.len() > address_count
                        && let Some(frame) = Self::frame_of(
                            &arguments[arguments.len() - address_count..],
                            &definitions,
                        )
                    {
                        if *access_width <= 0 {
                            return (method.clone(), 0);
                        }
                        stores.insert((block.id, index), (frame, frame + *access_width as i64));
                        let mut stores_pure_frame_pointer = false;
                        for value in &arguments[..arguments.len() - address_count] {
                            if Self::frame_of(std::slice::from_ref(value), &definitions).is_some() {
                                // 把纯帧地址溅出到另一块帧槽：目标整方法无人读取时这次溅出就是死写。
                                stores_pure_frame_pointer = true;
                                continue;
                            }
                            if !Self::scan_frame_copy(
                                value,
                                false,
                                &definitions,
                                &frame_holders,
                                &mut reads,
                            ) {
                                return (method.clone(), 0);
                            }
                        }
                        if stores_pure_frame_pointer {
                            frame_pointer_stores.insert((block.id, index));
                        }
                        continue;
                    }
                }

                if let khymics_core::ir::SemanticStatementKind::Assign { target, value } =
                    &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                        && !used.contains(id)
                        && let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } =
                            &value.kind
                        && arguments.iter().all(|argument| {
                            matches!(
                                argument.kind,
                                SemanticExpressionKind::Constant { .. }
                                    | SemanticExpressionKind::Local { .. }
                                    | SemanticExpressionKind::Unknown { .. }
                                    | SemanticExpressionKind::Binary { .. }
                            )
                        })
                    {
                        continue;
                    }
                    if !Self::scan_frame_copy(value, true, &definitions, &frame_holders, &mut reads)
                    {
                        return (method.clone(), 0);
                    }
                    continue;
                }

                for root in SemanticExpressionWalk::roots(statement) {
                    if !Self::scan_frame_copy(
                        &root,
                        false,
                        &definitions,
                        &frame_holders,
                        &mut reads,
                    ) {
                        return (method.clone(), 0);
                    }
                }
            }
        }

        // 若任何保存了帧地址的帧槽曾被读回，该帧地址可能经间接路径访问其它帧槽，必须保守放弃。
        for pointer_store in &frame_pointer_stores {
            let range = stores[pointer_store];
            if reads
                .iter()
                .any(|read| read.0 < range.1 && range.0 < read.1)
            {
                return (method.clone(), 0);
            }
        }

        let dead: std::collections::HashSet<(i32, usize)> = stores
            .iter()
            .filter(|(_, range)| {
                !reads
                    .iter()
                    .any(|read| read.0 < range.1 && range.0 < read.1)
            })
            .map(|(site, _)| *site)
            .collect();
        if dead.is_empty() {
            return (method.clone(), 0);
        }
        let mut blocks: IndexMap<i32, khymics_core::ir::SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let kept: Vec<khymics_core::ir::SemanticStatement> = block
                .statements
                .iter()
                .enumerate()
                .filter(|(index, _)| !dead.contains(&(block.id, *index)))
                .map(|(_, statement)| statement.clone())
                .collect();
            if kept.len() != block.statements.len() {
                blocks.insert(
                    block.id,
                    khymics_core::ir::SemanticBlock::with_exception_successors(
                        block.id,
                        kept,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        let removed = dead.len() as i32;
        (
            SemanticReachability::keep_reachable(method, &blocks),
            removed,
        )
    }

    /// C# `Apply`（:54-76）：`Run` → `Rewrite`，`forwardOnly` 时直接返回改写结果，
    /// 否则再跑 `DropDeadFrameStores` 并把删掉的数加进 `Folded`。
    /// `DropDeadFrameStores` 已按原式落地（上）。
    pub fn apply(
        method: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
        forward_only: bool,
        jump_tables: Option<&JumpTableRegistry>,
        drop_dead_stores: bool,
    ) -> FrameCopyPropagationResult {
        let rewritten = {
            let mut analysis = Analysis::new(&method, lookup, forward_only, jump_tables);
            if !analysis.run() {
                return FrameCopyPropagationResult { method, folded: 0 };
            }
            analysis.rewrite()
        };
        if forward_only && !(drop_dead_stores && rewritten.folded > 0) {
            return rewritten;
        }
        let lowest = Self::lowest_frame_read(&method, None);
        let (dropped, removed) = Self::drop_dead_frame_stores(&rewritten.method, lowest);
        FrameCopyPropagationResult {
            method: dropped,
            folded: rewritten.folded + removed,
        }
    }
}

/// C# `record Source(SemanticExpression Value, string Key, int Width, bool Constant, ulong Bits)`（:35）。
///
/// NOTE(port): C# 的 `Source` 是 class，字节来源按对象引用相等比较。Rust 里来源
/// 以 `Arc<FrameSource>` 共享，`ByteSource::same_as` 按「Arc 同一分配 或 Key 相等」
/// 判同——与 C# `SameAs`（`ReferenceEquals` 或 `Key` 相等，:44-46）一致；以
/// `Arc::as_ptr` 为键的字典也由此得到稳定的对象身份（克隆 `Arc` 不换分配）。
#[allow(dead_code)]
#[derive(Debug)]
struct FrameSource {
    value: SemanticExpression,
    key: String,
    width: i32,
    constant: bool,
    bits: u64,
}

/// C# `readonly record struct ByteSource(Source? Value, int Index)`（:38-47）。
#[allow(dead_code)]
#[derive(Clone, Debug)]
struct ByteSource {
    value: Option<Arc<FrameSource>>,
    index: i32,
}

#[allow(dead_code)]
impl ByteSource {
    fn conflict() -> Self {
        Self {
            value: None,
            index: -1,
        }
    }

    fn is_conflict(&self) -> bool {
        self.value.is_none()
    }

    /// C# `SameAs`（:44-46）：下标相等，且来源是同一对象（`Arc` 同分配）或键相等。
    fn same_as(&self, other: &ByteSource) -> bool {
        self.index == other.index
            && match (&self.value, &other.value) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a.key == b.key,
                _ => false,
            }
    }
}

/// C# `record StoreShape(...)`（:537-541）：一次写的形状。
#[allow(dead_code)]
#[derive(Clone, Debug)]
struct StoreShape {
    values: Vec<SemanticExpression>,
    lane_width: i32,
    address: Vec<SemanticExpression>,
    frame: Option<i64>,
}

/// C# `record FrameRegion(Address, Index, Frame, Size, Type, Copy)`（:1887）。
#[allow(dead_code)]
#[derive(Debug)]
struct FrameRegion {
    address: SemanticExpression,
    index: i32,
    frame: i64,
    size: i32,
    ty: TypeKey,
    copy: bool,
}

/// C# `record Snapshot(Source, Local Holder, Address, Size)`（:1890）。
#[allow(dead_code)]
#[derive(Debug)]
struct Snapshot {
    source: Arc<FrameSource>,
    holder: SemanticExpression,
    address: SemanticExpression,
    size: i32,
}

/// 栈帧逐字节状态：帧位移 → 该字节的来源。对应 C# `Dictionary<long, ByteSource>`。
type FrameState = IndexMap<i64, ByteSource>;

/// 表达式节点身份键：方法自身存储里 `&SemanticExpression` 的地址。语句存在
/// `Arc<[SemanticStatement]>` 切片、子表达式存在 `Arc<SemanticExpression>` 或
/// `Arc<[SemanticExpression]>` 切片里，`&T` 在整个 `Analysis` 生命周期内稳定——
/// 前提是遍历走引用（`all_refs`），不能走 `SemanticExpressionWalk`（它对切片
/// 元素逐个 `Arc::new(clone)`，地址每次都变）。
fn expr_key(expression: &SemanticExpression) -> usize {
    expression as *const SemanticExpression as usize
}

fn stmt_key(statement: &SemanticStatement) -> usize {
    statement as *const SemanticStatement as usize
}

/// `Source` 身份键：`Arc<FrameSource>` 分配地址（C# `ReferenceEqualityComparer`
/// 对 `Source` class 的等价物）。
#[allow(dead_code)]
fn source_key(source: &Arc<FrameSource>) -> usize {
    Arc::as_ptr(source) as usize
}

/// 按引用前序遍历一棵表达式（镜像 `SemanticExpressionWalk::children` 的子节点
/// 顺序，但返回 `&T` 而非克隆的 `Arc`）。
fn children_refs<'a>(expression: &'a SemanticExpression) -> Vec<&'a SemanticExpression> {
    let mut result: Vec<&SemanticExpression> = Vec::new();
    match &expression.kind {
        SemanticExpressionKind::Field { receiver, .. } => {
            if let Some(receiver) = receiver {
                result.push(receiver);
            }
        }
        SemanticExpressionKind::Binary { left, right, .. } => {
            result.push(left);
            result.push(right);
        }
        SemanticExpressionKind::Unary { operand, .. } => result.push(operand),
        SemanticExpressionKind::Call {
            receiver,
            structure_return,
            hidden_method_info,
            arguments,
            ..
        } => {
            if let Some(receiver) = receiver {
                result.push(receiver);
            }
            if let Some(structure_return) = structure_return {
                result.push(structure_return);
            }
            if let Some(hidden_method_info) = hidden_method_info {
                result.push(hidden_method_info);
            }
            result.extend(arguments.iter());
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            arguments,
            structure_return,
            float_registers,
            ..
        } => {
            result.extend(arguments.iter());
            if let Some(structure_return) = structure_return {
                result.push(structure_return);
            }
            result.extend(float_registers.iter());
        }
        SemanticExpressionKind::NewObject { arguments, .. } => {
            result.extend(arguments.iter());
        }
        SemanticExpressionKind::NewArray {
            length,
            extra_lengths,
            elements,
            ..
        } => {
            result.push(length);
            result.extend(extra_lengths.iter());
            result.extend(elements.iter());
        }
        SemanticExpressionKind::Lambda { .. } => {
            for statement in expression.body_statements() {
                result.extend(roots_refs(statement));
            }
        }
        SemanticExpressionKind::Await { expression } => result.push(expression),
        SemanticExpressionKind::ArrayElement {
            array,
            index,
            second,
            extra_indices,
        } => {
            result.push(array);
            result.push(index);
            if let Some(second) = second {
                result.push(second);
            }
            result.extend(extra_indices.iter());
        }
        SemanticExpressionKind::StackAlloc { count, .. } => result.push(count),
        SemanticExpressionKind::Dereference { pointer } => result.push(pointer),
        SemanticExpressionKind::AddressOf { target } => result.push(target),
        _ => {}
    }
    result
}

/// 语句直接持有的表达式（镜像 `SemanticExpressionWalk::roots`，返回 `&T`）。
fn roots_refs(statement: &SemanticStatement) -> Vec<&SemanticExpression> {
    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => vec![target, value],
        SemanticStatementKind::Expression { value } => vec![value],
        SemanticStatementKind::Return {
            value: Some(value), ..
        } => vec![value],
        SemanticStatementKind::Throw {
            value,
            is_rethrow: false,
            ..
        } => vec![value],
        SemanticStatementKind::StoreIntrinsic { arguments, .. } => arguments.iter().collect(),
        SemanticStatementKind::ConditionalBranch { condition, .. } => vec![condition],
        SemanticStatementKind::IndirectBranch { target } => vec![target],
        _ => Vec::new(),
    }
}

fn all_refs<'a>(
    roots: impl IntoIterator<Item = &'a SemanticExpression>,
) -> Vec<&'a SemanticExpression> {
    let mut result = Vec::new();
    let mut stack: Vec<&SemanticExpression> = roots.into_iter().collect();
    stack.reverse();
    while let Some(current) = stack.pop() {
        result.push(current);
        for child in children_refs(current).into_iter().rev() {
            stack.push(child);
        }
    }
    result
}

/// 一条语句里全部表达式节点（前序），对应 C# `SemanticExpressionWalk.All(statement)`。
fn all_statement_refs(statement: &SemanticStatement) -> Vec<&SemanticExpression> {
    all_refs(roots_refs(statement))
}

/// C# `private sealed class Analysis`（:410-5859）。字段按 C# 声明顺序；
/// 身份键选择逐字段注明。`#[allow(dead_code)]`：`Rewrite`（:2912）停点之前
/// 未被引用面用到的字段只声明未使用。
#[allow(dead_code)]
struct Analysis<'a> {
    method: &'a SemanticMethod,
    definitions: IndexMap<i32, Arc<SemanticExpression>>,
    assignment_counts: HashMap<i32, i32>,
    /// `_loads`（:415）：键为读节点在方法存储里的 `&T` 地址（`expr_key`）。
    loads: HashMap<usize, Vec<ByteSource>>,
    /// `_readSources`（:418）：同上。
    read_sources: HashMap<usize, Arc<FrameSource>>,
    /// `_readValues`（:424）：同上。
    read_values: HashMap<usize, Vec<ByteSource>>,
    /// `_readOrigins`（:427）：键为 `Source` 的 `Arc` 地址（`source_key`）。
    read_origins: HashMap<usize, (i64, SemanticExpression, i64)>,
    /// `_origins`（:433）：键为读节点 `&T` 地址；值里的基址为拥有的克隆
    /// （C# 持表达式引用，Rust 无生命周期存储时只以克隆保存，同值）。
    origins: HashMap<usize, (SemanticExpression, i64)>,
    /// `_atOrigin`（:440）：读节点 `&T` 地址集合。
    at_origin: HashSet<usize>,
    /// `_kept`（:446）：键为 `Source` 的 `Arc` 地址；值为留底局部表达式克隆。
    kept: HashMap<usize, SemanticExpression>,
    /// `_aliases`（:452）：C# 本就是值键 `(string, int)`，结构键直接对应。
    aliases: HashMap<(String, i32), ByteSource>,
    /// `_boxed`（:455）：键为 box 节点 `&T` 地址。
    boxed: HashMap<usize, Vec<ByteSource>>,
    /// `_laneSources`（:456）：C# **未**指定 `ReferenceEqualityComparer`
    /// （默认按记录结构相等）——键取语句结构克隆加 lane，结构键。
    lane_sources: HashMap<(SemanticStatement, i32), Arc<FrameSource>>,
    /// `_stores`（:457）：语句键取 `(块号, 语句下标)` 位置键（与 `_positions`
    /// 的值集合同源，`Analysis` 迭代时下标现成），不取裸 `&T` 地址。
    stores: HashMap<(i32, usize), StoreShape>,
    /// `_positions`（:458）：语句键取 `&T` 地址（`stmt_key`），值为位置键。
    positions: HashMap<usize, (i32, usize)>,
    /// `_writers`（:459）：键为 `Source` 的 `Arc` 地址；值为写语句的位置键
    /// （需要语句本体时按位置回方法存储取，`Rewrite` 落地处用）。
    writers: HashMap<usize, (i32, usize)>,
    predecessors: Option<IndexMap<i32, Vec<i32>>>,
    all_predecessors: Option<IndexMap<i32, Vec<i32>>>,
    assigned_parameters: HashSet<i32>,
    /// `_fakeBoxes`（:465）：键为调用节点 `&T` 地址。
    fake_boxes: HashMap<usize, (Arc<FrameSource>, Vec<ByteSource>)>,
    frame_holders: Option<HashSet<i32>>,
    merged_fake_box: bool,
    /// `_sretResults`（:470）：语句位置键。
    sret_results: HashMap<(i32, usize), (i64, i32)>,
    /// `_sites`（:471）：键为表达式节点 `&T` 地址，值为语句位置键。
    sites: HashMap<usize, (i32, usize)>,
    /// `_current`（:472）：当前语句的位置键。
    current: Option<(i32, usize)>,
    folded: i32,
    lookup: Option<&'a (dyn IInstanceFieldLookup + 'a)>,
    forward_only: bool,
    /// `_jumpTables`（:501）。
    jump_tables: Option<&'a JumpTableRegistry>,
    /// `_returnHolders`（:491）：语句位置键 → 补的局部表达式。
    return_holders: HashMap<(i32, usize), SemanticExpression>,
    handed_out_holders: HashSet<i32>,
    frame_escaped_indirectly: bool,
    next_local: i32,
    /// `_blockLoads`（:651）：局部 id → 最近一次读节点 `&T` 地址。
    block_loads: HashMap<i32, usize>,
    /// `_byValueArguments`（:1893）：键为调用节点 `&T` 地址；值第二元为 C# 的
    /// `TypeKey`（F2j 声明为 `TypeConstraint`，本轮按 C# 原式改为 `TypeKey`）。
    by_value_arguments: HashMap<usize, HashMap<i32, (Vec<ByteSource>, TypeKey)>>,
    /// `_stackArguments`（:1896）：同上。
    stack_arguments: HashMap<usize, HashMap<i32, (Vec<ByteSource>, TypeKey)>>,
    body_stack_pointer: Option<i64>,
    body_stack_pointer_known: bool,
    /// `_snapshots`（:1937）：语句位置键。
    snapshots: HashMap<(i32, usize), HashMap<i64, Snapshot>>,
    /// `_storeBytes`（:1940）：语句位置键。
    store_bytes: HashMap<(i32, usize), Vec<ByteSource>>,
    epoch: i32,
    /// `_heapReadEpochs`（:1949）：表达式节点 `&T` 地址。
    heap_read_epochs: HashMap<usize, i32>,
    heap_address_locals: HashSet<i32>,
    /// `_siteEpochs`（:1955）：表达式节点 `&T` 地址。
    site_epochs: HashMap<usize, i32>,
    /// `_readSourceSet`（:3684 起 Rewrite 辅助区声明，`NoteRead` :1211 置空）：
    /// 读立来源的 `source_key` 集合缓存；`None` 表示未建/已失效。
    read_source_set: Option<HashSet<usize>>,
    /// `_throughFrame`（:2715）：最近一次 `Bytes` 是否经过栈上读。
    through_frame: bool,
    /// `_mutatedValueLocals`/`_addressTakenLocals`/`_mutatedParameters`（:5386-5388）：
    /// `EnsureMutationSets` 懒建；`Transportable`（Step 期 `Resolve`/`Bytes` 用到）需要。
    mutated_value_locals: Option<HashSet<i32>>,
    address_taken_locals: Option<HashSet<i32>>,
    mutated_parameters: Option<HashSet<i32>>,
    /// `_blocksById`（:3684）：块号 → 方法里的块引用，懒建。
    blocks_by_id: Option<HashMap<i32, &'a SemanticBlock>>,
    /// `_upperLaneLocals`（:3728）：被当成整颗宽值用过的局部集合，懒建。
    upper_lane_locals: Option<HashSet<i32>>,
    /// `_localUses`（:4441）：局部 id → 每处出现（语句位置键、套在它外面的表达式克隆；
    /// 直接挂在语句上时为 `None`），懒建。父表达式以克隆存（C# 持引用），
    /// 需要「就是那次抽取」的判等按结构相等做（见 `local_feeds_raw_store_or_struct`）。
    local_uses: Option<HashMap<i32, Vec<((i32, usize), Option<SemanticExpression>)>>>,
    // NOTE(port): `MakeSource` 后备键
    // `RuntimeHelpers(value)`（:2907）按结构键（`Debug` 转储）落地（见 `make_source`），
    // `_laneSources` 的 `RuntimeHelpers(statement)`（:2685）与 sret 来源的
    // `RuntimeHelpers(statement)`（:735）按位置键落地（见 `step`/`resolve`）。
}

impl<'a> Analysis<'a> {
    /// C# 构造函数（:503-534）。
    fn new(
        method: &'a SemanticMethod,
        lookup: Option<&'a (dyn IInstanceFieldLookup + 'a)>,
        forward_only: bool,
        jump_tables: Option<&'a JumpTableRegistry>,
    ) -> Self {
        let definitions = SemanticDefinitions::collect(method);
        let mut assignment_counts: HashMap<i32, i32> = HashMap::new();
        let mut assigned_parameters: HashSet<i32> = HashSet::new();
        let mut positions: HashMap<usize, (i32, usize)> = HashMap::new();
        let mut highest = 0;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                positions.insert(stmt_key(statement), (block.id, index));
                if let SemanticStatementKind::Assign { target, .. } = &statement.kind {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        *assignment_counts.entry(*id).or_insert(0) += 1;
                    } else if let SemanticExpressionKind::Parameter { index, .. } = &target.kind {
                        assigned_parameters.insert(*index);
                    }
                }
                for item in all_statement_refs(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &item.kind {
                        highest = highest.max(*id);
                    }
                }
            }
        }
        Self {
            method,
            definitions,
            assignment_counts,
            loads: HashMap::new(),
            read_sources: HashMap::new(),
            read_values: HashMap::new(),
            read_origins: HashMap::new(),
            origins: HashMap::new(),
            at_origin: HashSet::new(),
            kept: HashMap::new(),
            aliases: HashMap::new(),
            boxed: HashMap::new(),
            lane_sources: HashMap::new(),
            stores: HashMap::new(),
            positions,
            writers: HashMap::new(),
            predecessors: None,
            all_predecessors: None,
            assigned_parameters,
            fake_boxes: HashMap::new(),
            frame_holders: None,
            merged_fake_box: false,
            sret_results: HashMap::new(),
            sites: HashMap::new(),
            current: None,
            folded: 0,
            lookup,
            forward_only,
            jump_tables,
            return_holders: HashMap::new(),
            handed_out_holders: HashSet::new(),
            frame_escaped_indirectly: false,
            next_local: highest + 1,
            block_loads: HashMap::new(),
            by_value_arguments: HashMap::new(),
            stack_arguments: HashMap::new(),
            body_stack_pointer: None,
            body_stack_pointer_known: false,
            snapshots: HashMap::new(),
            store_bytes: HashMap::new(),
            epoch: 0,
            heap_read_epochs: HashMap::new(),
            heap_address_locals: HashSet::new(),
            site_epochs: HashMap::new(),
            read_source_set: None,
            through_frame: false,
            mutated_value_locals: None,
            address_taken_locals: None,
            mutated_parameters: None,
            blocks_by_id: None,
            upper_lane_locals: None,
            local_uses: None,
        }
    }

    /// C# `Run()`（:544-645）：做到不动点；没有任何栈上读写时返回假。
    /// C# 的 `Trace` 诊断分支略去（纯诊断输出；`SemanticDump` 未移植）。
    fn run(&mut self) -> bool {
        let method = self.method;
        let blocks: IndexMap<i32, &SemanticBlock> = method
            .blocks
            .iter()
            .map(|block| (block.id, block))
            .collect();
        let mut any_frame = false;
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                    let shape = self.shape(statement);
                    if let Some(shape) = shape {
                        any_frame |= shape.frame.is_some();
                        self.stores.insert((block.id, index), shape);
                    }
                }
            }
        }

        // 没有显式写也可能有栈帧活动：sret 由被调方写栈、装箱读栈、显式的栈上读。
        for block in &method.blocks {
            for statement in block.statements.iter() {
                for expression in all_statement_refs(statement) {
                    let frame_active = match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                            self.frame_offset(arguments).is_some()
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if (name.as_ref() == "call.box"
                            || expression.runtime_operation()
                                == Some(RuntimeOperation::Box))
                            && arguments.len() >= 2 =>
                        {
                            self.is_frame_address(&arguments[1])
                        }
                        SemanticExpressionKind::Call {
                            structure_return: Some(buffer),
                            ..
                        } => {
                            matches!(buffer.kind, SemanticExpressionKind::Local { .. })
                                || self.is_frame_address(buffer)
                        }
                        _ => false,
                    };
                    if frame_active {
                        any_frame = true;
                    }
                }
            }
        }
        if !any_frame {
            return false;
        }

        // switch 跳转表的 case 目标也是后继。认不出的间接分支意味着有前驱看不见，
        // 合并会把别的路上的字节当成这里的，整方法不做。
        let ids: indexmap::IndexSet<i32> = method.blocks.iter().map(|block| block.id).collect();
        let mut jumps: HashMap<i32, Vec<i32>> = HashMap::new();
        for block in &method.blocks {
            let Some(targets) = SemanticJumpTables::targets(block, self.jump_tables, &ids) else {
                return false;
            };
            if !targets.is_empty() {
                jumps.insert(block.id, targets);
            }
        }
        let jumps_of = |block: &SemanticBlock| jumps.get(&block.id).cloned().unwrap_or_default();
        let order = SemanticFlow::reverse_post_order(method, Some(&jumps_of));
        let predecessors = SemanticFlow::predecessors(method, false, Some(&jumps_of));
        self.predecessors = Some(predecessors.clone());
        self.all_predecessors = Some(SemanticFlow::predecessors(method, true, Some(&jumps_of)));
        let handlers: HashSet<i32> = method
            .blocks
            .iter()
            .flat_map(|block| block.exception_successors.iter().copied())
            .collect();
        let mut exits: HashMap<i32, FrameState> = HashMap::new();
        self.frame_escaped_indirectly = false;
        let mut changed = true;
        for _round in 0..32 {
            if !changed {
                break;
            }
            changed = false;
            let escaped_before = self.frame_escaped_indirectly;
            for id in &order {
                let pred_list: Vec<i32> = predecessors.get(id).cloned().unwrap_or_default();
                let mut state = if handlers.contains(id)
                    || *id == method.entry_block_id && pred_list.is_empty()
                {
                    FrameState::default()
                } else {
                    let incoming: Vec<&FrameState> = pred_list
                        .iter()
                        .filter_map(|predecessor| exits.get(predecessor))
                        .collect();
                    Self::merge(&incoming, pred_list.len() as i32)
                };
                self.block_loads.clear();
                self.epoch += 1;
                let Some(block) = blocks.get(id) else {
                    continue;
                };
                for statement in block.statements.iter() {
                    self.step(statement, &mut state);
                    self.note_block_load(statement);
                }
                match exits.get(id) {
                    Some(previous) if Self::same(previous, &state) => {}
                    _ => {
                        exits.insert(*id, state);
                        changed = true;
                    }
                }
            }
            if !escaped_before && self.frame_escaped_indirectly {
                changed = true;
            }
        }

        // 块内到达定义只在走块的时候成立：改写阶段不能拿最后一块的残留去解别处的局部。
        self.block_loads.clear();
        !changed
    }

    /// C# `NoteBlockLoad`（:653-668）。
    fn note_block_load(&mut self, statement: &SemanticStatement) {
        let SemanticStatementKind::Assign { target, value } = &statement.kind else {
            return;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return;
        };
        let tracked = match &value.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound") =>
            {
                self.loads.contains_key(&expr_key(value))
            }
            _ => false,
        };
        if tracked {
            self.block_loads.insert(*id, expr_key(value));
        } else {
            self.block_loads.remove(id);
        }
    }

    /// C# `Merge`（:676-701）：每个字节在所有已算到的前驱上来源一致才保留。
    fn merge(incoming: &[&FrameState], _expected: i32) -> FrameState {
        let Some(first) = incoming.first() else {
            return FrameState::default();
        };
        let mut merged: FrameState = (*first).clone();
        for other in &incoming[1..] {
            for key in merged.keys().cloned().collect::<Vec<_>>() {
                merged.insert(
                    key,
                    match other.get(&key) {
                        Some(next) if merged[&key].same_as(next) => merged[&key].clone(),
                        _ => ByteSource::conflict(),
                    },
                );
            }
            for key in other.keys() {
                if !merged.contains_key(key) {
                    merged.insert(*key, ByteSource::conflict());
                }
            }
        }
        merged
    }

    /// C# `Same`（:703-705）。
    fn same(left: &FrameState, right: &FrameState) -> bool {
        left.len() == right.len()
            && left
                .iter()
                .all(|(key, value)| right.get(key).is_some_and(|other| value.same_as(other)))
    }

    /// 按位置键取语句（`_writers`/`_sites`/`_current` 存位置键时的回取）。
    fn statement_at(&self, position: (i32, usize)) -> Option<&'a SemanticStatement> {
        self.method
            .blocks
            .iter()
            .find(|block| block.id == position.0)
            .and_then(|block| block.statements.get(position.1))
    }

    fn current_statement(&self) -> Option<&'a SemanticStatement> {
        self.current
            .and_then(|position| self.statement_at(position))
    }

    /// C# `_lookup?.UnboxedInstanceSize(owner, _method.Method.DeclaringType)`。
    fn unboxed_size(&self, owner: &TypeKey) -> Option<i32> {
        self.lookup
            .map(|lookup| {
                lookup.unboxed_instance_size(owner, Some(&self.method.method.declaring_type))
            })
            .flatten()
    }

    /// C# `Step`（:708-898）。
    fn step(&mut self, statement: &SemanticStatement, state: &mut FrameState) {
        self.current = self.positions.get(&stmt_key(statement)).copied();
        let current = self.current;

        // AAPCS64 sret：x8 指向的栈格由被调方整颗写入返回的结构体。
        let sret_assign = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => match (&target.kind, &value.kind) {
                (
                    SemanticExpressionKind::Local { id, .. },
                    SemanticExpressionKind::Call {
                        structure_return: Some(buffer),
                        arguments,
                        receiver,
                        ..
                    },
                ) => {
                    if let TypeConstraint::ManagedValue { ty: returned, .. } = &target.ty {
                        self.frame_offset(std::slice::from_ref(&**buffer))
                            .map(|buffer_frame| {
                                (
                                    *id,
                                    returned.clone(),
                                    buffer_frame,
                                    arguments.clone(),
                                    receiver.clone(),
                                    (**value).clone(),
                                    (**target).clone(),
                                )
                            })
                    } else {
                        None
                    }
                }
                _ => None,
            },
            _ => None,
        };
        if let Some((
            result_id,
            returned,
            buffer_frame,
            sret_arguments,
            sret_receiver,
            sret_call,
            result_expr,
        )) = sret_assign
            && let Some(size) = self.unboxed_size(&returned)
            && size > 0
            && !self.passes_frame(&sret_arguments, sret_receiver.as_deref(), None)
        {
            if let Some(receiver) = &sret_receiver {
                self.visit(receiver, state);
            }
            for argument in sret_arguments.iter() {
                self.visit(argument, state);
            }

            if self.frame_escaped_indirectly && !KnownPureCalls::is_pure(&sret_call) {
                state.clear();
            }

            if size <= 512 {
                // NOTE(port): 来源键 `RuntimeHelpers(statement)`（:735）按位置键落地。
                let key = format!(
                    "{}{}:{}",
                    if self.assignment_counts.get(&result_id).copied().unwrap_or(0) == 1 {
                        format!("L{}", result_id)
                    } else {
                        format!("R{:?}", current)
                    },
                    "",
                    size
                );
                let whole = Arc::new(FrameSource {
                    value: result_expr,
                    key,
                    width: size,
                    constant: false,
                    bits: 0,
                });
                if let Some(position) = current {
                    self.writers.insert(source_key(&whole), position);
                    self.sret_results.insert(position, (buffer_frame, size));
                }
                for index in 0..size {
                    state.insert(
                        buffer_frame + index as i64,
                        ByteSource {
                            value: Some(whole.clone()),
                            index,
                        },
                    );
                }
            } else {
                let end_frame = buffer_frame.wrapping_add(size as i64);
                let keys: Vec<i64> = state
                    .keys()
                    .copied()
                    .filter(|key| *key >= buffer_frame && *key < end_frame)
                    .collect();
                for key in keys {
                    state.shift_remove(&key);
                }
            }

            self.epoch += 1;
            return;
        }

        // 结果经 StructureReturn 写回栈槽、调用本身没赋给谁：那几个字节就是这次调用的结果。
        let expr_call = match &statement.kind {
            SemanticStatementKind::Expression { value } => match &value.kind {
                SemanticExpressionKind::Call {
                    structure_return: Some(buffer),
                    arguments,
                    receiver,
                    ..
                } => self
                    .frame_offset(std::slice::from_ref(&**buffer))
                    .map(|ret_frame| {
                        (
                            ret_frame,
                            arguments.clone(),
                            receiver.clone(),
                            (**value).clone(),
                            value.ty.clone(),
                            value.evidence.clone(),
                        )
                    }),
                _ => None,
            },
            _ => None,
        };
        if let Some((
            ret_frame,
            returning_arguments,
            returning_receiver,
            returning_call,
            returning_ty,
            returning_evidence,
        )) = expr_call
        {
            let ret_size = self.return_size(&returning_ty);
            if ret_size > 0
                && !self.passes_frame(&returning_arguments, returning_receiver.as_deref(), None)
            {
                if let Some(receiver) = &returning_receiver {
                    self.visit(receiver, state);
                }
                for argument in returning_arguments.iter() {
                    self.visit(argument, state);
                }

                if self.frame_escaped_indirectly && !KnownPureCalls::is_pure(&returning_call) {
                    state.clear();
                }

                if ret_size <= 512 {
                    if let Some(position) = current
                        && !self.return_holders.contains_key(&position)
                    {
                        let holder = SemanticExpression::local(
                            self.next_local,
                            None,
                            returning_ty.clone(),
                            returning_evidence.clone(),
                        );
                        self.next_local += 1;
                        let holder_id = match &holder.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        self.assignment_counts.insert(holder_id, 1);
                        self.return_holders.insert(position, holder);
                    }
                    let holder =
                        current.and_then(|position| self.return_holders.get(&position).cloned());
                    if let (Some(position), Some(holder)) = (current, holder) {
                        let holder_id = match &holder.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!(),
                        };
                        let call_result = Arc::new(FrameSource {
                            value: holder,
                            key: format!("L{}:{}", holder_id, ret_size),
                            width: ret_size,
                            constant: false,
                            bits: 0,
                        });
                        self.writers.insert(source_key(&call_result), position);
                        for index in 0..ret_size {
                            state.insert(
                                ret_frame + index as i64,
                                ByteSource {
                                    value: Some(call_result.clone()),
                                    index,
                                },
                            );
                        }
                    }
                } else {
                    let end_ret = ret_frame.wrapping_add(ret_size as i64);
                    let keys: Vec<i64> = state
                        .keys()
                        .copied()
                        .filter(|key| *key >= ret_frame && *key < end_ret)
                        .collect();
                    for key in keys {
                        state.shift_remove(&key);
                    }
                }

                self.epoch += 1;
                return;
            }
        }

        if matches!(statement.kind, SemanticStatementKind::MemoryFence { .. }) {
            self.epoch += 1;
            if self.frame_escaped_indirectly {
                state.clear();
            }
            return;
        }

        for root in roots_refs(statement) {
            self.visit(root, state);
        }

        let shape = current.and_then(|position| self.stores.get(&position).cloned());
        if let Some(shape) = &shape
            && let Some(frame) = shape.frame
        {
            let mut written: Vec<ByteSource> =
                Vec::with_capacity(shape.values.len() * shape.lane_width.max(0) as usize);
            for (lane, value) in shape.values.iter().enumerate() {
                // NOTE(port): `Resolve` 按方法存储里的原节点取键（`_loads` 等以
                // `expr_key` 为键），故用语句里原始实参引用而非 `shape` 克隆值。
                let original_value = match &statement.kind {
                    SemanticStatementKind::StoreIntrinsic { arguments, .. }
                        if lane < arguments.len() =>
                    {
                        &arguments[lane]
                    }
                    _ => value,
                };
                let bytes = self.resolve(original_value, shape.lane_width, statement, lane as i32);
                for (index, byte) in bytes.iter().enumerate() {
                    state.insert(
                        frame + (lane as i64 * shape.lane_width as i64) + index as i64,
                        byte.clone(),
                    );
                    written.push(byte.clone());
                }
            }
            if let Some(position) = current {
                self.store_bytes.insert(position, written);
            }
        } else if let Some(shape) = &shape
            && self.touches_frame(&shape.address)
        {
            // 写地址含帧指针 φ / 算不出固定帧偏移：整片作废。
            state.clear();
        } else if let Some(shape) = &shape {
            // 写到帧外。
            if shape
                .values
                .iter()
                .any(|value| self.touches_frame(std::slice::from_ref(value)))
            {
                self.frame_escaped_indirectly = true;
            }
            if self.frame_escaped_indirectly && !Self::is_known_non_frame_heap_store(&shape.address)
            {
                state.clear();
            }
            let mut written: Vec<ByteSource> =
                Vec::with_capacity(shape.values.len() * shape.lane_width.max(0) as usize);
            for (lane, value) in shape.values.iter().enumerate() {
                // NOTE(port): `Resolve` 按方法存储里的原节点取键（`_loads` 等以
                // `expr_key` 为键），故用语句里原始实参引用而非 `shape` 克隆值。
                let original_value = match &statement.kind {
                    SemanticStatementKind::StoreIntrinsic { arguments, .. }
                        if lane < arguments.len() =>
                    {
                        &arguments[lane]
                    }
                    _ => value,
                };
                let bytes = self.resolve(original_value, shape.lane_width, statement, lane as i32);
                written.extend(bytes);
            }
            if let Some(position) = current {
                self.store_bytes.insert(position, written);
            }
        } else if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
            && self.touches_frame(arguments)
        {
            self.frame_escaped_indirectly = true;
            state.clear();
        }

        let assign_target_deref_or_byref = matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                if matches!(target.kind, SemanticExpressionKind::Dereference { .. })
                    || matches!(target.ty, TypeConstraint::ManagedByRef { .. })
                        && matches!(target.kind, SemanticExpressionKind::Local { .. }));
        if assign_target_deref_or_byref {
            self.epoch += 1;
            if self.frame_escaped_indirectly {
                state.clear();
            }
        }

        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && !matches!(target.kind, SemanticExpressionKind::Local { .. })
            && self.touches_frame(std::slice::from_ref(&**value))
        {
            self.frame_escaped_indirectly = true;
        }

        // 写到帧外（字段、元素、认不出地址的写）：堆换一个纪元。
        let heap_store_bump = match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                let shape_frame_null = shape.as_ref().is_none_or(|s| s.frame.is_none());
                let touches_shape_address = shape
                    .as_ref()
                    .is_some_and(|s| self.touches_frame(&s.address));
                let touches_store_args_no_shape = shape.is_none() && self.touches_frame(arguments);
                shape_frame_null && !touches_shape_address && !touches_store_args_no_shape
            }
            SemanticStatementKind::Assign { target, .. } => {
                !matches!(target.kind, SemanticExpressionKind::Local { .. })
            }
            _ => false,
        };
        if heap_store_bump {
            self.epoch += 1;
        } else if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let SemanticExpressionKind::Local { id, .. } = &target.kind
            && self.heap_address_locals.contains(id)
        {
            self.epoch += 1;
        }
    }

    /// C# `IsKnownNonFrameHeapStore`（:900-901）。
    fn is_known_non_frame_heap_store(address: &[SemanticExpression]) -> bool {
        !address.is_empty() && matches!(address[0].ty, TypeConstraint::ManagedReference { .. })
    }

    /// C# `Visit`（:904-947）：后序先求值子表达式。
    fn visit(&mut self, expression: &SemanticExpression, state: &mut FrameState) {
        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
            for inner in expression.body_statements() {
                if roots_refs(inner)
                    .iter()
                    .any(|r| self.touches_frame(std::slice::from_ref(*r)))
                {
                    self.frame_escaped_indirectly = true;
                    break;
                }
            }
            return;
        }

        for child in children_refs(expression) {
            self.visit(child, state);
        }

        let is_heap_load = matches!(&expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && self.frame_offset(arguments).is_none());
        let is_field_read = matches!(
            &expression.kind,
            SemanticExpressionKind::Field {
                receiver: Some(_),
                is_static: false,
                ..
            }
        );
        if is_field_read || is_heap_load {
            let key = expr_key(expression);
            self.heap_read_epochs.insert(key, self.epoch);
            if is_heap_load {
                for atom in all_refs(std::iter::once(expression)) {
                    if let SemanticExpressionKind::Local { id, .. } = &atom.kind
                        && self.assignment_counts.get(id).copied().unwrap_or(0) > 1
                    {
                        self.heap_address_locals.insert(*id);
                    }
                }
            }
        }

        self.visit_effects(expression, state);
        if !Self::leaves_heap_alone(expression) && !self.packed_hfa(expression) {
            self.epoch += 1;
        }
    }

    /// C# `VisitEffects`（:949-1062）。Trace 分支略去（F2j 约定）。
    ///
    /// NOTE(port): C# 以 `RuntimeOperation.Box/WriteBarrier/MemoryBarrier` 命中的臂
    /// 在 core 无 `Operation` 字段，按 F2j 既有降级以名匹配（`call.box` /
    /// `il2cpp.write_barrier` / `il2cpp.memory_barrier`）；覆盖面略有差异，见文件头。
    fn visit_effects(&mut self, expression: &SemanticExpression, state: &mut FrameState) {
        if !self.forward_only
            && matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && StackArgumentBinding::has_pending_stack_arguments(expression)
        {
            let call = expression;
            self.note_stack_arguments(call, state);
        }

        // 栈上的读。
        let load_frame = match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                let width = Self::load_width(expression);
                if width > 0 {
                    self.frame_offset(arguments).map(|frame| (frame, width))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((frame, width)) = load_frame {
            let mut bytes: Vec<ByteSource> = Vec::with_capacity(width as usize);
            for index in 0..width {
                bytes.push(
                    state
                        .get(&(frame + index as i64))
                        .cloned()
                        .unwrap_or_else(ByteSource::conflict),
                );
            }
            if let Some(position) = self.current {
                self.sites.insert(expr_key(expression), position);
            }
            self.note_origin(expression, frame, &bytes, state);
            self.note_read(expression, frame, &bytes, state);
        } else if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.as_ref() == "call.box"
            && arguments.len() >= 2
            && let Some(data) = self.frame_offset(std::slice::from_ref(&arguments[1]))
        {
            // Box(klass, void* data)：只读 data 指向的字节。
            let mut bytes: Vec<ByteSource> = Vec::with_capacity(16);
            for index in 0..16 {
                bytes.push(
                    state
                        .get(&(data + index))
                        .cloned()
                        .unwrap_or_else(ByteSource::conflict),
                );
            }
            let normalized = self.normalize(bytes);
            self.boxed.insert(expr_key(expression), normalized);
            if let Some(position) = self.current {
                self.sites.insert(expr_key(expression), position);
            }
            let key = expr_key(expression);
            let epoch = self.epoch;
            self.site_epochs.insert(key, epoch);
        } else if matches!(
            expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { .. } | SemanticExpressionKind::Call { .. }
        ) && expression
            .evidence
            .items()
            .iter()
            .any(|note| note.rule_id.as_ref() == "abi.sret-frame")
        {
            // 经被省略的 x8 往栈上写 sret 结果：整片作废。
            state.clear();
        } else if let SemanticExpressionKind::Call {
            receiver,
            arguments,
            structure_return,
            ..
        } = &expression.kind
            && self.passes_frame(arguments, receiver.as_deref(), structure_return.as_deref())
        {
            if self.may_return_or_construct_frame_view(expression)
                || self.passes_frame_to_native_pointer(expression)
            {
                self.frame_escaped_indirectly = true;
            }
            let may_write_below_floor = self.may_write_below_floor(expression);
            let receiver_ref = receiver.as_deref();
            self.note_fake_box(expression, receiver_ref, state);
            if may_write_below_floor || !self.step_bounded_call(expression, state) {
                let mut escaped_args: Vec<&SemanticExpression> = arguments.iter().collect();
                if let Some(receiver) = receiver_ref {
                    escaped_args.push(receiver);
                }
                if let Some(buffer) = structure_return.as_deref() {
                    escaped_args.push(buffer);
                }
                self.clobber_escaped(&escaped_args, state, may_write_below_floor);
            }
        } else if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
            && name.starts_with("call.")
            && name.as_ref() != "call.box"
            && name.as_ref() != "il2cpp.write_barrier"
            && name.as_ref() != "il2cpp.memory_barrier"
            && self.passes_frame(arguments, None, None)
        {
            let first = arguments.first();
            self.note_fake_box(expression, first, state);
            if !self.step_bounded_memory_intrinsic(expression, state) {
                let args: Vec<&SemanticExpression> = arguments.iter().collect();
                self.clobber_escaped(&args, state, false);
            }
        } else if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && name.as_ref() == "il2cpp.write_barrier"
        {
            // 写屏障只登记地址，不读栈内容。
        } else if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &expression.kind
            && name.as_ref() == "il2cpp.memory_barrier"
        {
            self.epoch += 1;
            if self.frame_escaped_indirectly {
                state.clear();
            }
        } else if let SemanticExpressionKind::NewObject { arguments, .. } = &expression.kind
            && self.passes_frame(arguments, None, None)
        {
            self.frame_escaped_indirectly = true;
            let args: Vec<&SemanticExpression> = arguments.iter().collect();
            self.clobber_escaped(&args, state, false);
        } else if let SemanticExpressionKind::AddressOf { target } = &expression.kind
            && self.touches_frame(std::slice::from_ref(&**target))
        {
            self.frame_escaped_indirectly = true;
        }

        // 寄存器用完之后实参放在出参区：被调方经栈地址写回那几格。
        if matches!(expression.kind, SemanticExpressionKind::Call { .. })
            && StackArgumentBinding::has_pending_stack_arguments(expression)
            && self.passes_frame_on_stack(expression, state)
        {
            state.clear();
        }

        if self.frame_escaped_indirectly {
            let opaque_call = matches!(expression.kind, SemanticExpressionKind::Call { .. })
                && !KnownPureCalls::is_pure(expression);
            let call_intrinsic = matches!(&expression.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("call.")
                        && name.as_ref() != "call.box"
                        && name.as_ref() != "il2cpp.write_barrier");
            let barrier = matches!(
                expression.kind,
                SemanticExpressionKind::RuntimeIntrinsic { .. }
            ) && FrameByteIntervals::is_volatile_or_acquire_load(expression);
            if opaque_call || call_intrinsic || barrier {
                state.clear();
            }
        }
    }

    /// C# `MayReturnOrConstructFrameView`（:1064-1083）。
    fn may_return_or_construct_frame_view(&mut self, call: &SemanticExpression) -> bool {
        if FrameByteIntervals::call_may_retain_frame_pointer(call, self.lookup) {
            return true;
        }
        if let TypeConstraint::ManagedValue { ty, .. } = &call.ty
            && ty.name.starts_with("ByReference")
        {
            return true;
        }
        if let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &call.kind
            && matches!(
                method.declaring_type.name.as_ref(),
                "Unsafe" | "MemoryMarshal" | "MemoryExtensions"
            )
        {
            return true;
        }
        false
    }

    /// C# `StepBoundedMemoryIntrinsic`（:1090-1177）：有界 memcpy/memmove/memset 精确建模。
    fn step_bounded_memory_intrinsic(
        &mut self,
        intrinsic: &SemanticExpression,
        state: &mut FrameState,
    ) -> bool {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &intrinsic.kind
        else {
            return false;
        };
        if arguments.len() < 3 {
            return false;
        }
        let derefed_len =
            SemanticDefinitions::deref(&Arc::new(arguments[2].clone()), &self.definitions);
        let Some(raw_length) = SemanticConstants::try_int64(&derefed_len) else {
            return false;
        };
        if !(1..=512).contains(&raw_length) {
            return false;
        }
        let length = raw_length as i32;
        let intrinsic_evidence = intrinsic.evidence.clone();

        if matches!(name.as_ref(), "call.memcpy" | "call.memmove") {
            let Some(dst_offset) = self.frame_offset(std::slice::from_ref(&arguments[0])) else {
                return false;
            };
            if let Some(src_offset) = self.frame_offset(std::slice::from_ref(&arguments[1])) {
                let mut snapshot: Vec<ByteSource> = Vec::with_capacity(length as usize);
                for index in 0..length {
                    let byte = state
                        .get(&(src_offset + index as i64))
                        .cloned()
                        .unwrap_or_else(ByteSource::conflict);
                    if let Some(source) = &byte.value
                        && let SemanticExpressionKind::Local { id, .. } = &source.value.kind
                        && self.return_holders.values().any(|holder| {
                            matches!(&holder.kind, SemanticExpressionKind::Local { id: hid, .. } if hid == id)
                        })
                    {
                        self.handed_out_holders.insert(*id);
                    }
                    snapshot.push(byte);
                }
                for (index, byte) in snapshot.iter().enumerate() {
                    if byte.is_conflict() {
                        state.shift_remove(&(dst_offset + index as i64));
                    } else {
                        state.insert(dst_offset + index as i64, byte.clone());
                    }
                }
                return true;
            }
            for index in 0..length {
                state.shift_remove(&(dst_offset + index as i64));
            }
            return true;
        }

        if name.as_ref() == "call.memset"
            && let Some(memset_offset) = self.frame_offset(std::slice::from_ref(&arguments[0]))
        {
            let derefed_fill =
                SemanticDefinitions::deref(&Arc::new(arguments[1].clone()), &self.definitions);
            if SemanticConstants::try_int64(&derefed_fill) == Some(0) {
                let zero_expr = SemanticExpression::constant(
                    ConstValue::I64(0),
                    TypeConstraint::Integer {
                        width: 64,
                        signedness: Signedness::Signed,
                        evidence: intrinsic_evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    intrinsic_evidence,
                );
                let zero_source = Arc::new(FrameSource {
                    value: zero_expr,
                    key: "0:8".to_string(),
                    width: 8,
                    constant: true,
                    bits: 0,
                });
                for index in 0..length {
                    state.insert(
                        memset_offset + index as i64,
                        ByteSource {
                            value: Some(zero_source.clone()),
                            index: index & 7,
                        },
                    );
                }
            } else {
                for index in 0..length {
                    state.shift_remove(&(memset_offset + index as i64));
                }
            }
            return true;
        }

        false
    }

    /// C# `NoteStackArguments`（:1906-1935）。
    fn note_stack_arguments(&mut self, call: &SemanticExpression, state: &FrameState) {
        if !self.body_stack_pointer_known {
            self.body_stack_pointer =
                FramePointerAddressFolding::body_stack_pointer(&self.definitions);
            self.body_stack_pointer_known = true;
        }
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return;
        };
        let call_key = expr_key(call);
        for (index, argument) in arguments.iter().enumerate() {
            let Some((offset, size, tail_call)) = StackArgumentBinding::is_placeholder(argument)
            else {
                continue;
            };
            let TypeConstraint::ManagedValue { ty: arg_type, .. } = &argument.ty else {
                continue;
            };
            if size <= 0 {
                continue;
            }
            let Some(sp) =
                StackArgumentBinding::call_stack_pointer(tail_call, self.body_stack_pointer)
            else {
                continue;
            };
            let bytes: Vec<ByteSource> = (0..size)
                .map(|position| {
                    state
                        .get(&(sp + offset as i64 + position as i64))
                        .cloned()
                        .unwrap_or_else(ByteSource::conflict)
                })
                .collect();
            let normalized = self.normalize(bytes);
            self.stack_arguments
                .entry(call_key)
                .or_default()
                .insert(index as i32, (normalized, arg_type.clone()));
            if let Some(position) = self.current {
                self.sites.insert(call_key, position);
            }
            let epoch = self.epoch;
            self.site_epochs.insert(call_key, epoch);
        }
    }

    /// C# `LeavesHeapAlone`（:1958-1971）。
    fn leaves_heap_alone(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Parameter { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Unknown { .. }
            | SemanticExpressionKind::Binary { .. }
            | SemanticExpressionKind::Unary { .. }
            | SemanticExpressionKind::Field { .. }
            | SemanticExpressionKind::ArrayElement { .. } => true,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                if FrameByteIntervals::is_volatile_or_acquire_load(expression) {
                    return false;
                }
                if name.as_ref() == "il2cpp.memory_barrier" {
                    return false;
                }
                // NOTE(port): `Operation: MemoryBarrier` 臂按名 `il2cpp.memory_barrier` 降级（同上）。
                name.starts_with("load.")
                    || name.starts_with("metadata.")
                    || matches!(
                        name.as_ref(),
                        "ssa.select"
                            | "insert.compound_part"
                            | "ptr.add"
                            | "ptr.subtract"
                            | "unknown"
                    )
                    || name.as_ref() == StackArgumentBinding::PLACEHOLDER_NAME
                    || Self::pure_register_operation(name)
            }
            _ => false,
        }
    }

    /// C# `PackedHfa`（:1977-1984）。
    fn packed_hfa(&self, expression: &SemanticExpression) -> bool {
        let SemanticExpressionKind::NewObject {
            arguments,
            members,
            collection_items,
            ..
        } = &expression.kind
        else {
            return false;
        };
        if !matches!(expression.ty, TypeConstraint::ManagedValue { .. })
            || !members.is_empty()
            || !collection_items.is_empty()
        {
            return false;
        }
        let Some(lookup) = self.lookup else {
            return false;
        };
        let layout = lookup.classify(&expression.ty);
        if !layout.is_homogeneous_floating_aggregate()
            || layout.homogeneous_element_count as usize != arguments.len()
        {
            return false;
        }
        KnownPureCalls::is_pure(expression)
            || expression.evidence.items().iter().any(|item| {
                let rule = item.rule_id.to_ascii_lowercase();
                rule.contains("hfa") || rule.contains("abi") || rule.contains("register-value")
            })
    }

    /// C# `PureRegisterOperation`（:1990-2005）。
    fn pure_register_operation(name: &str) -> bool {
        const PURE_MNEMONICS: &[&str] = &[
            "fmin",
            "fmax",
            "fminnm",
            "fmaxnm",
            "fabs",
            "fneg",
            "fsqrt",
            "sqrt",
            "fabd",
            "fadd",
            "faddp",
            "fsub",
            "fmul",
            "fnmul",
            "fmla",
            "fmls",
            "dup",
            "lane_splat",
            "ext",
            "ins",
            "zip1",
            "zip2",
            "uzp1",
            "uzp2",
            "trn1",
            "trn2",
            "rev64",
            "bsl",
            "bit",
            "bif",
            "bfi",
            "bfxil",
            "ubfx",
            "sbfx",
            "ubfiz",
            "sbfiz",
            "add",
            "sub",
            "mul",
            "madd",
            "smaddl",
            "umaddl",
            "smulh",
            "smull",
            "umull",
            "and",
            "orr",
            "eor",
            "bic",
            "mvn",
            "neg",
            "abs",
            "lsl",
            "ror",
            "umin",
            "umax",
            "smin",
            "smax",
            "min",
            "max",
            "cmp",
            "exp2",
        ];
        let Some(rest) = name.strip_prefix("arm64.") else {
            return false;
        };
        let mnemonic = rest.split('.').next().unwrap_or(rest);
        mnemonic == "condition"
            || mnemonic == "nzcv"
            || PURE_MNEMONICS.contains(&mnemonic)
            || mnemonic.starts_with("frint")
            || mnemonic.starts_with("fcvt")
            || mnemonic.starts_with("fcm")
    }

    /// C# `HeapAddress`（:2016-2029）。
    fn heap_address(&self, parts: &[SemanticExpression]) -> Option<AddressForm> {
        let mut address = AddressForm::zero();
        for part in parts {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), &self.definitions));
        }
        if address.is_constant()
            || address.terms.contains_key(AddressForm::FRAME_ATOM)
            || !address.terms.keys().all(|key| {
                address
                    .atoms
                    .get(key)
                    .is_some_and(|atom| self.stable_address(atom))
            })
        {
            return None;
        }
        Some(address)
    }

    /// C# `StableAddress`（:2257-2263）。
    fn stable_address(&self, address: &SemanticExpression) -> bool {
        match &address.kind {
            SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Parameter { .. } => {
                true
            }
            SemanticExpressionKind::Local { id, .. } => {
                self.assignment_counts.get(id).copied().unwrap_or(0) <= 1
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add" | "-" | "sub") => {
                self.stable_address(left) && self.stable_address(right)
            }
            _ => false,
        }
    }

    /// C# `HeapOrigin`（:2032-2068）。剥局部后的纪元键见 `heap_origin_same_epoch` 说明。
    fn heap_origin(&self, value: &SemanticExpression, nesting: i32) -> Option<(AddressForm, i32)> {
        let mut current: SemanticExpression = value.clone();
        let mut current_key = expr_key(value);
        for _depth in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let id = *id;
            if self.assignment_counts.get(&id).copied().unwrap_or(0) != 1 {
                break;
            }
            let defined = self.definitions.get(&id)?;
            current_key = Arc::as_ptr(defined) as usize;
            current = (**defined).clone();
        }

        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &current.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
        {
            let lane = SemanticConstants::try_int64(&arguments[1]);
            if let Some(lane) = lane
                && (lane == 0 || *access_width > 0)
                && nesting < 4
            {
                return self
                    .heap_origin(&arguments[0], nesting + 1)
                    .map(|read| (read.0.offset(lane * *access_width as i64), read.1));
            }
            return None;
        }

        let epoch = *self.heap_read_epochs.get(&current_key)?;
        let address = match &current.kind {
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                key,
                ..
            } => self.heap_field_address(receiver, key, 0),
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                self.heap_address(arguments)
            }
            _ => None,
        }?;
        Some((address, epoch))
    }

    /// C# `HeapFieldAddress`（:2073-2083）。
    fn heap_field_address(
        &self,
        receiver: &SemanticExpression,
        key: &FieldKey,
        depth: i32,
    ) -> Option<AddressForm> {
        if let SemanticExpressionKind::Field {
            receiver: Some(outer),
            is_static: false,
            key: outer_key,
            ..
        } = &receiver.kind
            && let TypeConstraint::ManagedValue { ty: owner, .. } = &receiver.ty
        {
            if depth < 4
                && let Some(inner) = self.value_field_offset(owner, key)
                && let Some(start) = self.heap_field_address(outer, outer_key, depth + 1)
            {
                return Some(start.offset(inner as i64));
            }
            return None;
        }
        let offset = self.lookup?.instance_field_offset(key)?;
        self.heap_address(std::slice::from_ref(receiver))
            .map(|address| address.offset(offset))
    }

    /// C# `HeapValue`（:2089-2137）。
    fn heap_value(
        &self,
        bytes: &[ByteSource],
        ty: &TypeKey,
        site_epoch: i32,
    ) -> Option<SemanticExpression> {
        let mut start: Option<AddressForm> = None;
        for (position, byte) in bytes.iter().enumerate() {
            if byte.is_conflict() {
                return None;
            }
            let source = byte.value.as_ref()?;
            if source.constant {
                return None;
            }
            let origin = self.heap_origin(&source.value, 0)?;
            if origin.1 != site_epoch {
                return None;
            }
            let first = origin.0.offset(byte.index as i64 - position as i64);
            match &start {
                None => start = Some(first),
                Some(existing) if !existing.same_as(&first) => return None,
                _ => {}
            }
        }
        let start = start?;
        let (_key, root, offset) = start.try_single_base()?;

        if offset == 0
            && let TypeConstraint::ManagedValue { ty: whole, .. } = &root.ty
            && TypeKey::same_definition(whole, ty)
            && self.unboxed_size(whole) == Some(bytes.len() as i32)
        {
            return Some((*root).clone());
        }

        let TypeConstraint::ManagedReference {
            ty: Some(owner), ..
        } = &root.ty
        else {
            return None;
        };
        let field = self.lookup?.find_instance_field(
            owner,
            offset,
            Some(&self.method.method.declaring_type),
        )?;
        let TypeConstraint::ManagedValue { ty: field_type, .. } = &field.ty else {
            return None;
        };
        if !TypeKey::same_definition(field_type, ty)
            || self.unboxed_size(field_type) != Some(bytes.len() as i32)
        {
            return None;
        }
        Some(SemanticExpression::new(
            SemanticExpressionKind::Field {
                key: field.key.clone(),
                receiver: Some(root.clone()),
                is_static: false,
            },
            field.ty.clone(),
            root.evidence.clone(),
        ))
    }

    /// C# `StepBoundedCall`（:2426-2509）。
    fn step_bounded_call(&mut self, call: &SemanticExpression, state: &mut FrameState) -> bool {
        let SemanticExpressionKind::Call {
            method,
            receiver,
            arguments,
            parameter_types,
            structure_return,
            ..
        } = &call.kind
        else {
            return false;
        };
        if let Some(buffer) = structure_return
            && self.is_frame_address(buffer)
        {
            return false;
        }

        let mut regions: Vec<FrameRegion> = Vec::new();
        if let Some(receiver_expr) = receiver
            && self.is_frame_address(receiver_expr)
        {
            let Some(method_key) = method else {
                return false;
            };
            let Some(self_region) =
                self.region(receiver_expr, -1, &method_key.declaring_type.clone(), false)
            else {
                return false;
            };
            // ECMA-335 基元不可变：只读，不作废也不造新值。
            if !Self::is_cli_primitive(&method_key.declaring_type) {
                regions.push(self_region);
            }
        }

        let parameters: &[TypeConstraint] = parameter_types;
        for (index, argument) in arguments.iter().enumerate() {
            if !self.is_frame_address(argument) {
                continue;
            }
            let mut region: Option<FrameRegion> = None;
            if index < parameters.len() {
                match &parameters[index] {
                    TypeConstraint::ManagedByRef {
                        ty: Some(referenced),
                        ..
                    } if !(referenced.namespace.as_ref() == "System"
                        && referenced.name.as_ref() == "Byte"
                        && !matches!(method, Some(m) if m.declaring_type.namespace.as_ref() == "System" && m.declaring_type.name.as_ref() == "Byte")) =>
                    {
                        region = self.region(argument, index as i32, referenced, false);
                    }
                    TypeConstraint::ManagedValue { ty: copied, .. } => {
                        region = self
                            .region(argument, index as i32, copied, true)
                            .filter(|copy| copy.size > 16);
                    }
                    _ => {}
                }
            }
            let Some(region) = region else {
                return false;
            };
            regions.push(region);
        }

        // 两段重叠时按无界处理。
        for (left_index, left) in regions.iter().enumerate() {
            for (right_index, right) in regions.iter().enumerate() {
                if left_index != right_index
                    && left.frame < right.frame + right.size as i64
                    && right.frame < left.frame + left.size as i64
                {
                    return false;
                }
            }
        }

        let call_key = expr_key(call);
        for copy in regions.iter().filter(|region| region.copy) {
            let bytes: Vec<ByteSource> = (0..copy.size)
                .map(|index| {
                    state
                        .get(&(copy.frame + index as i64))
                        .cloned()
                        .unwrap_or_else(ByteSource::conflict)
                })
                .collect();
            let normalized = self.normalize(bytes);
            self.by_value_arguments
                .entry(call_key)
                .or_default()
                .insert(copy.index, (normalized, copy.ty.clone()));
            if let Some(position) = self.current {
                self.sites.insert(call_key, position);
            }
            let epoch = self.epoch;
            self.site_epochs.insert(call_key, epoch);
        }

        for region in &regions {
            let written = if region.copy {
                None
            } else {
                self.snapshot_of(call, region)
            };
            for index in 0..region.size {
                state.insert(
                    region.frame + index as i64,
                    match &written {
                        None => ByteSource::conflict(),
                        Some(source) => ByteSource {
                            value: Some(source.clone()),
                            index,
                        },
                    },
                );
            }
        }

        true
    }

    /// C# `IsGenericDefinition`（:2515-2519）。
    fn is_generic_definition(ty: &TypeKey) -> bool {
        !ty.generic_arguments.is_empty()
            || ty.name.contains('`')
            || ty.namespace.contains('`')
            || (ty.name.ends_with('>') && ty.name.find('<').is_some_and(|at| at > 0))
    }

    /// C# `IsCliPrimitive`（:2522-2526）。
    fn is_cli_primitive(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && ty.generic_arguments.is_empty()
            && matches!(
                ty.name.as_ref(),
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
            )
    }

    /// C# `Region`（:2529-2549）。
    fn region(
        &mut self,
        address: &SemanticExpression,
        index: i32,
        ty: &TypeKey,
        copy: bool,
    ) -> Option<FrameRegion> {
        let frame = self.frame_offset(std::slice::from_ref(address))?;
        let value_type = self.lookup.and_then(|lookup| {
            lookup.is_value_type(ty, Some(&self.method.method.declaring_type))
        })?;
        if value_type
            && ty.generic_arguments.is_empty()
            && (ty.name.contains('`')
                || (ty.name.contains('<')
                    && !ty.name.contains("<object")
                    && !ty.name.starts_with('<')))
        {
            return None;
        }
        let size = if value_type {
            self.unboxed_size(ty).unwrap_or(0)
        } else {
            8
        };
        if size > 0 && (value_type || !copy) {
            Some(FrameRegion {
                address: address.clone(),
                index,
                frame,
                size,
                ty: ty.clone(),
                copy,
            })
        } else {
            None
        }
    }

    /// C# `SnapshotOf`（:2555-2593；Trace 分支略去）。
    fn snapshot_of(
        &mut self,
        call: &SemanticExpression,
        region: &FrameRegion,
    ) -> Option<Arc<FrameSource>> {
        let current = self.current?;
        let whole_is_call =
            self.current_statement()
                .is_some_and(|statement| match &statement.kind {
                    SemanticStatementKind::Expression { value } => {
                        expr_key(value) == expr_key(call)
                    }
                    SemanticStatementKind::Assign { target, value } => {
                        matches!(target.kind, SemanticExpressionKind::Local { .. })
                            && expr_key(value) == expr_key(call)
                    }
                    _ => false,
                });
        if !whole_is_call
            || Self::is_generic_definition(&region.ty)
            || self.lookup.and_then(|lookup| {
                lookup.is_value_type(&region.ty, Some(&self.method.method.declaring_type))
            }) != Some(true)
        {
            return None;
        }

        let holder_id = self.next_local;
        let existing = self.snapshots.get(&current).and_then(|by_frame| {
            by_frame
                .get(&region.frame)
                .map(|snapshot| snapshot.source.clone())
        });
        if let Some(source) = existing {
            return Some(source);
        }
        let holder = SemanticExpression::local(
            holder_id,
            None,
            TypeConstraint::ManagedValue {
                ty: region.ty.clone(),
                evidence: call.evidence.clone(),
            },
            call.evidence.clone(),
        );
        self.next_local += 1;
        self.assignment_counts.insert(holder_id, 1);
        let source = Arc::new(FrameSource {
            value: holder.clone(),
            key: format!("M{}:{}", holder_id, region.size),
            width: region.size,
            constant: false,
            bits: 0,
        });
        self.writers.insert(source_key(&source), current);
        let snapshot = Snapshot {
            source: source.clone(),
            holder,
            address: region.address.clone(),
            size: region.size,
        };
        self.snapshots
            .entry(current)
            .or_default()
            .insert(region.frame, snapshot);
        Some(source)
    }

    /// 按 `expr_key` 在方法存储里找节点引用（`_blockLoads` 只存键时回取，`Bytes` 用）。
    fn find_expr_ref_by_key(&self, key: usize) -> Option<&'a SemanticExpression> {
        for block in &self.method.blocks {
            for statement in block.statements.iter() {
                for node in all_statement_refs(statement) {
                    if expr_key(node) == key {
                        return Some(node);
                    }
                }
            }
        }
        None
    }

    /// C# `Resolve`（:2668-2702）。
    ///
    /// NOTE(port): `_laneSources` 后备键 `"S" + RuntimeHelpers(statement) + ":" + lane`
    /// （:2685）按位置键落地为 `"S{block}:{index}:{lane}"`。
    fn resolve(
        &mut self,
        value: &SemanticExpression,
        width: i32,
        statement: &SemanticStatement,
        lane: i32,
    ) -> Vec<ByteSource> {
        if let Some(traced) = self.stored_bytes(value, width) {
            return traced;
        }
        let actual_width = self.whole_width(value);
        let tail_type_ok = match &value.ty {
            TypeConstraint::Float { width, .. } => matches!(width, 32 | 64),
            TypeConstraint::Integer { width, .. } => *width <= 64,
            TypeConstraint::Enum { .. } => true,
            _ => false,
        };
        let has_untracked_tail = width > actual_width
            && actual_width > 0
            && tail_type_ok
            && WideAccessEvidence::read(&value.evidence).is_none();
        let source_width = if has_untracked_tail {
            actual_width
        } else {
            actual_width.max(width)
        };
        let lane_key = (statement.clone(), lane);
        let source = match self.lane_sources.get(&lane_key).cloned() {
            Some(source) => source,
            None => {
                let position = self.positions.get(&stmt_key(statement)).copied();
                let fallback = format!("S{:?}:{}", position, lane);
                let source = self.make_source(value, source_width, Some(fallback));
                self.lane_sources.insert(lane_key, source.clone());
                if let Some(position) = position {
                    let key = source_key(&source);
                    self.writers.insert(key, position);
                }
                source
            }
        };
        if has_untracked_tail {
            let mut result: Vec<ByteSource> = Vec::with_capacity(width.max(0) as usize);
            for index in 0..actual_width {
                result.push(ByteSource {
                    value: Some(source.clone()),
                    index,
                });
            }
            return result;
        }
        (0..width)
            .map(|index| ByteSource {
                value: Some(source.clone()),
                index,
            })
            .collect()
    }

    /// C# `StoredBytes`（:2708-2710）。
    fn stored_bytes(&mut self, value: &SemanticExpression, width: i32) -> Option<Vec<ByteSource>> {
        if let Some(bytes) = self.bytes(value, width, 0) {
            return Some(bytes);
        }
        let whole = self.whole_width(value);
        if whole > width
            && let Some(wider) = self.bytes(value, whole, 0)
        {
            return Some(wider[..width as usize].to_vec());
        }
        None
    }

    /// C# `Bytes`（:2718-2804）。`_throughFrame` 副作用照原式（`through_frame` 字段）。
    fn bytes(
        &mut self,
        value: &SemanticExpression,
        width: i32,
        depth: i32,
    ) -> Option<Vec<ByteSource>> {
        if depth > 8 {
            return None;
        }
        if let Some(constant) = Self::constant_source(value, width) {
            return Some(
                (0..width)
                    .map(|index| ByteSource {
                        value: Some(constant.clone()),
                        index,
                    })
                    .collect(),
            );
        }

        // 多处赋值、但每处都是同一个常量 / 单赋值：追定义。
        if let SemanticExpressionKind::Local { id, .. } = &value.kind {
            let id = *id;
            let defined = self.definitions.get(&id).cloned();
            if let Some(defined) = defined {
                let count = self.assignment_counts.get(&id).copied().unwrap_or(0);
                if count == 1 || matches!(defined.kind, SemanticExpressionKind::Constant { .. }) {
                    return self.bytes(&defined, width, depth + 1);
                }
            }
            if self.assignment_counts.get(&id).copied().unwrap_or(0) > 1
                && let Some(&latest_key) = self.block_loads.get(&id)
                && let Some(latest) = self.find_expr_ref_by_key(latest_key)
            {
                return self.bytes(latest, width, depth + 1);
            }
        }

        // 读到没来源字节的那次读：读出来的值自己就是来源。
        if matches!(&value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound"))
        {
            let key = expr_key(value);
            if let Some(own) = self.read_values.get(&key).cloned()
                && own.len() as i32 == width
            {
                if !self.aliases.is_empty()
                    && own.iter().any(|item| {
                        item.value.as_ref().is_some_and(|source| {
                            self.aliases.contains_key(&(source.key.clone(), item.index))
                        })
                    })
                {
                    self.through_frame = true;
                }
                return Some(own);
            }
            if let Some(loaded) = self.loads.get(&key).cloned()
                && loaded.len() as i32 == width
            {
                self.through_frame = true;
                return Some(loaded);
            }
        }

        // lane 抽取：整颗读的第 lane 段。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width: _,
            ..
        } = &value.kind
            && name.as_ref() == "load.compound_part"
            && arguments.len() == 2
        {
            let lane = SemanticConstants::try_int64(&arguments[1])?;
            let whole_ref: &SemanticExpression = &arguments[0];
            let total = self.whole_width(whole_ref);
            if total > 0 && (lane + 1) * width as i64 <= total as i64 {
                let all = match self.bytes(whole_ref, total, depth + 1) {
                    Some(all) => Some(all),
                    None => self.whole_value_bytes(whole_ref, total),
                };
                if let Some(all) = all {
                    let start = (lane as usize) * width.max(0) as usize;
                    return Some(
                        all.iter()
                            .skip(start)
                            .take(width.max(0) as usize)
                            .cloned()
                            .collect(),
                    );
                }
            }
            return None;
        }

        // 按地址传的大结构体形参/局部上的一次读：从位移起。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && matches!(name.as_ref(), "load.unknown" | "load.compound")
            && !arguments.is_empty()
            && matches!(arguments[0].ty, TypeConstraint::ManagedValue { .. })
            && matches!(
                arguments[0].kind,
                SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
            )
        {
            let TypeConstraint::ManagedValue { ty: holder, .. } = arguments[0].ty.clone() else {
                return None;
            };
            let start: i64 = if arguments.len() == 1 {
                0
            } else if arguments.len() == 2 {
                match SemanticConstants::try_int64(&arguments[1]) {
                    Some(at) => at,
                    None => -1,
                }
            } else {
                -1
            };
            if start >= 0 && Self::load_width(value) == width {
                let held = self.value_size(&arguments[0], &holder);
                if held > 0 && start + width as i64 <= held as i64 {
                    let owned = match self.bytes(&arguments[0], held, depth + 1) {
                        Some(owned) => Some(owned),
                        None => self.whole_value_bytes(&arguments[0], held),
                    };
                    if let Some(owned) = owned {
                        return Some(
                            owned
                                .iter()
                                .skip(start as usize)
                                .take(width.max(0) as usize)
                                .cloned()
                                .collect(),
                        );
                    }
                }
            }
            return None;
        }

        // 值类型字段（宽读-in-证据或类型宽度与写宽一致）。
        if let SemanticExpressionKind::Field {
            key,
            receiver: Some(whole),
            is_static: false,
        } = &value.kind
            && let TypeConstraint::ManagedValue { ty: owner, .. } = &whole.ty
        {
            let owner = owner.clone();
            let whole_clone: SemanticExpression = (**whole).clone();
            if let Some(offset) = self.value_field_offset(&owner, key) {
                let width_matches = ProposalVerifier::width_of(&value.ty) == width
                    || WideAccessEvidence::read(&value.evidence)
                        .is_some_and(|(wide, _)| wide == width);
                if width_matches {
                    let total = self.value_size(&whole_clone, &owner);
                    if total > 0 && offset + width <= total {
                        let all = match self.bytes(&whole_clone, total, depth + 1) {
                            Some(all) => Some(all),
                            None => self.whole_value_bytes(&whole_clone, total),
                        };
                        if let Some(all) = all {
                            return Some(
                                all.iter()
                                    .skip(offset as usize)
                                    .take(width.max(0) as usize)
                                    .cloned()
                                    .collect(),
                            );
                        }
                    }
                }
            }
            return None;
        }

        // lane 插入：基底照旧，lane 处换插入值。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "insert.compound_part"
            && arguments.len() == 3
        {
            let Some(lane) = SemanticConstants::try_int64(&arguments[1]) else {
                return None;
            };
            let recorded = LaneInserts::unit_bytes(&arguments[2]);
            let lane_width = if recorded > 0 {
                recorded
            } else {
                ProposalVerifier::width_of(&arguments[2].ty)
            };
            if lane_width <= 0 || (lane + 1) * lane_width as i64 > width as i64 {
                return None;
            }
            let basis_ref: &SemanticExpression = &arguments[0];
            let inserted_ref: &SemanticExpression = &arguments[2];
            let Some(mut replaced) = self.bytes(basis_ref, width, depth + 1) else {
                return None;
            };
            let inserted_clone = inserted_ref.clone();
            let part = self
                .bytes(inserted_ref, lane_width, depth + 1)
                .unwrap_or_else(|| {
                    if Self::has_wider_float_operand(&inserted_clone, lane_width) {
                        vec![ByteSource::conflict(); lane_width as usize]
                    } else {
                        let source = self.make_source(&inserted_clone, lane_width, None);
                        (0..lane_width)
                            .map(|position| ByteSource {
                                value: Some(source.clone()),
                                index: position,
                            })
                            .collect()
                    }
                });
            let base = (lane as usize) * lane_width as usize;
            for position in 0..lane_width as usize {
                if base + position < replaced.len() && position < part.len() {
                    replaced[base + position] = part[position].clone();
                }
            }
            return Some(replaced);
        }

        None
    }

    /// C# `ValueSize`（:2807-2810）。
    fn value_size(&self, whole: &SemanticExpression, owner: &TypeKey) -> i32 {
        let width = self.whole_width(whole);
        if width > 0 {
            return width;
        }
        match self.unboxed_size(owner) {
            Some(size) if size > 0 && size <= 256 => size,
            _ => 0,
        }
    }

    /// C# `ValueFieldOffset`（:2813-2817）。
    fn value_field_offset(&self, owner: &TypeKey, key: &FieldKey) -> Option<i32> {
        let fields = self.lookup.and_then(|lookup| {
            lookup.value_type_instance_fields(owner, Some(&self.method.method.declaring_type))
        })?;
        let mut found: Option<i32> = None;
        let mut count = 0usize;
        for field in fields.iter() {
            if field.key.name == key.name {
                found = Some(field.offset);
                count += 1;
            }
        }
        (count == 1).then_some(found).flatten()
    }

    /// C# `WholeValueBytes`（:2823-2832）。
    fn whole_value_bytes(
        &mut self,
        whole: &SemanticExpression,
        total: i32,
    ) -> Option<Vec<ByteSource>> {
        if !matches!(
            whole.kind,
            SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Local { .. }
        ) || !self.transportable(whole)
        {
            return None;
        }
        let source = self.make_source(whole, total, None);
        Some(
            (0..total)
                .map(|index| ByteSource {
                    value: Some(source.clone()),
                    index,
                })
                .collect(),
        )
    }

    /// C# `HasWiderFloatOperand`（:2835-2840）。
    fn has_wider_float_operand(value: &SemanticExpression, lane_width: i32) -> bool {
        all_refs(std::iter::once(value)).iter().any(|item| {
            (matches!(item.kind,
                SemanticExpressionKind::Local { .. }
                    | SemanticExpressionKind::Parameter { .. }
                    | SemanticExpressionKind::Field { .. })
                || matches!(&item.kind,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if matches!(name.as_ref(), "load.unknown" | "load.compound")))
                && matches!(&item.ty, TypeConstraint::Float { width, .. } if *width > lane_width * 8)
        })
    }

    /// C# `WholeWidth`（:2842-2863）。
    fn whole_width(&self, value: &SemanticExpression) -> i32 {
        let mut current: SemanticExpression = value.clone();
        for _depth in 0..8 {
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } => match self.definitions.get(id) {
                    Some(defined) => {
                        current = (**defined).clone();
                        continue;
                    }
                    None => {}
                },
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "load.unknown" | "load.compound") =>
                {
                    return Self::load_width(&current);
                }
                _ => {}
            }
            return match &current.ty {
                TypeConstraint::ManagedValue { ty, .. } => match self.unboxed_size(ty) {
                    Some(size) if size > 0 && size <= 16 => size,
                    _ => 0,
                },
                _ => 0,
            };
        }
        0
    }

    /// C# `Constant`（:2866-2899）。
    fn constant_source(value: &SemanticExpression, width: i32) -> Option<Arc<FrameSource>> {
        if width > 16 {
            return None;
        }
        let const_value_bits: u64 = match &value.kind {
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            } => 0,
            SemanticExpressionKind::Constant {
                value: ConstValue::Bool(flag),
                ..
            } => {
                if *flag {
                    1
                } else {
                    0
                }
            }
            SemanticExpressionKind::Constant {
                value: ConstValue::F32(single),
                ..
            } => single.to_bits() as u64,
            SemanticExpressionKind::Constant {
                value: ConstValue::F64(real),
                ..
            } => {
                if matches!(&value.ty, TypeConstraint::Float { width: 32, .. }) || width == 4 {
                    (*real as f32).to_bits() as u64
                } else {
                    real.to_bits()
                }
            }
            SemanticExpressionKind::Constant { .. } => SemanticConstants::try_int64(value)? as u64,
            _ => return None,
        };
        if width > 8 && const_value_bits != 0 {
            return None;
        }
        let mask = if width >= 8 {
            u64::MAX
        } else {
            (1u64 << (width * 8)) - 1
        };
        let masked = const_value_bits & mask;
        Some(Arc::new(FrameSource {
            value: value.clone(),
            key: format!("C{}:{}", masked, width),
            width,
            constant: true,
            bits: masked,
        }))
    }

    /// C# `MakeSource`（:2901-2910）。
    ///
    /// NOTE(port): 后备键 `"X" + RuntimeHelpers(value)`（:2907）无 `RuntimeHelpers`
    /// 等价物，按 F2j 约定取结构键（`Debug` 转储，含 kind/ty/evidence 的确定转储）；
    /// 同一表达式的多次调用键稳定，不同但结构相等的表达式键相同——与 C# 按对象
    /// 身份分键有别，属已知近似（`_laneSources` 新来源本就以语句+lane 为键复用）。
    fn make_source(
        &self,
        value: &SemanticExpression,
        width: i32,
        fallback_key: Option<String>,
    ) -> Arc<FrameSource> {
        let base = match &value.kind {
            SemanticExpressionKind::Local { id, .. }
                if self.assignment_counts.get(id).copied().unwrap_or(0) == 1 =>
            {
                format!("L{}", id)
            }
            SemanticExpressionKind::Parameter { index, .. } => format!("P{}", index),
            _ => fallback_key.unwrap_or_else(|| format!("X{:?}", value)),
        };
        Arc::new(FrameSource {
            value: value.clone(),
            key: format!("{}:{}", base, width),
            width,
            constant: false,
            bits: 0,
        })
    }

    /// C# `WholeSource`（:3687-3700，Rewrite 辅助区小助手，Step 期 `Normalize` 用到）。
    fn whole_source(bytes: &[ByteSource]) -> Option<Arc<FrameSource>> {
        if bytes.is_empty() || bytes.iter().any(|item| item.is_conflict()) {
            return None;
        }
        let first = bytes[0].value.clone().unwrap();
        if first.constant || first.width as usize != bytes.len() {
            return None;
        }
        let all = bytes.iter().enumerate().all(|(position, item)| {
            item.value
                .as_ref()
                .is_some_and(|source| Arc::ptr_eq(source, &first) || source.key == first.key)
                && item.index == position as i32
        });
        all.then_some(first)
    }

    /// C# `Transportable`（:5760-5789）。
    fn transportable(&mut self, value: &SemanticExpression) -> bool {
        match &value.kind {
            SemanticExpressionKind::Constant { .. } => true,
            SemanticExpressionKind::Parameter { index, .. } => {
                !self.assigned_parameters.contains(index)
                    && !ByRefParameterAccessFolding::is_by_ref(value)
                    && !self.is_mutated_parameter(*index)
            }
            SemanticExpressionKind::Local { id, .. } => {
                self.assignment_counts.get(id).copied().unwrap_or(0) == 1
                    && !matches!(value.ty, TypeConstraint::ManagedByRef { .. })
                    && !self.is_mutated_value_local(*id)
            }
            SemanticExpressionKind::Field {
                receiver: Some(holder),
                is_static: false,
                ..
            } if matches!(holder.ty, TypeConstraint::ManagedValue { .. }) => {
                let holder_local_mutated = matches!(&holder.kind,
                    SemanticExpressionKind::Local { id, .. } if self.is_mutated_value_local(*id));
                self.transportable(holder) && !holder_local_mutated
            }
            SemanticExpressionKind::NewObject {
                arguments,
                collection_items,
                ..
            } => {
                matches!(value.ty, TypeConstraint::ManagedValue { .. })
                    && collection_items.is_empty()
                    && arguments.iter().all(|arg| self.transportable(arg))
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                self.transportable(left) && self.transportable(right)
            }
            SemanticExpressionKind::Unary { operand, .. } => self.transportable(operand),
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(
                name.as_ref(),
                "arm64.lane_splat" | "arm64.dup" | "load.compound_part" | "insert.compound_part"
            ) || name.as_ref() == super::register_lanes::LOAD =>
            {
                arguments.iter().all(|arg| self.transportable(arg))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.as_ref() == "runtime.methodinfo" && arguments.is_empty() => true,
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if name.starts_with("metadata.") => {
                arguments.iter().all(|arg| self.transportable(arg))
            }
            _ => false,
        }
    }

    /// C# `LoadedWidth`（:5812-5825）。
    #[allow(dead_code)]
    fn loaded_width(&self, value: &SemanticExpression) -> i32 {
        let mut current: SemanticExpression = value.clone();
        for _depth in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let id = *id;
            if self.assignment_counts.get(&id).copied().unwrap_or(0) != 1 {
                break;
            }
            match self.definitions.get(&id) {
                Some(defined) => current = (**defined).clone(),
                None => break,
            }
        }
        if matches!(&current.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound"))
        {
            Self::load_width(&current)
        } else {
            0
        }
    }

    /// C# `NaturalWidth`（:5827-5835）。
    fn natural_width(&self, value: &SemanticExpression) -> i32 {
        match &value.ty {
            TypeConstraint::ManagedValue { ty, .. } => {
                return self.unboxed_size(ty).unwrap_or(-1);
            }
            TypeConstraint::Float { width, .. } | TypeConstraint::Integer { width, .. }
                if *width > 64 =>
            {
                return -1;
            }
            _ => {}
        }
        if matches!(&value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "insert.compound_part" | "arm64.lane_splat" | "arm64.dup"))
        {
            return -1;
        }
        if matches!(value.ty, TypeConstraint::Unknown { .. }) {
            return 0;
        }
        ProposalVerifier::width_of(&value.ty)
    }

    /// C# `ValueWidth`（:5747-5758）。
    #[allow(dead_code)]
    fn value_width(&self, value: &SemanticExpression) -> i32 {
        let whole = self.whole_width(value);
        if whole > 0 {
            return whole;
        }
        let defined: SemanticExpression = match &value.kind {
            SemanticExpressionKind::Local { id, .. } => self
                .definitions
                .get(id)
                .map(|definition| (**definition).clone())
                .unwrap_or_else(|| value.clone()),
            _ => value.clone(),
        };
        if matches!(defined.kind, SemanticExpressionKind::Field { .. })
            && let Some((wide, _offset)) = WideAccessEvidence::read(&defined.evidence)
        {
            return wide;
        }
        self.natural_width(value)
    }

    /// C# `EnsureMutationSets`（:5390-5578）+ `IsMutatedValueLocal`/`IsAddressTakenLocal`/`IsMutatedParameter`（:5581-5597）。
    fn ensure_mutation_sets(&mut self) {
        if self.mutated_value_locals.is_some() {
            return;
        }
        let mut mutated: HashSet<i32> = HashSet::new();
        let mut address_taken: HashSet<i32> = HashSet::new();
        let mut mutated_params: HashSet<i32> = HashSet::new();
        for block in &self.method.blocks {
            for statement in block.statements.iter() {
                self.scan_mutation_statement(
                    statement,
                    false,
                    &mut mutated,
                    &mut address_taken,
                    &mut mutated_params,
                );
            }
        }
        self.mutated_value_locals = Some(mutated);
        self.address_taken_locals = Some(address_taken);
        self.mutated_parameters = Some(mutated_params);
    }

    fn scan_mutation_statement(
        &self,
        statement: &SemanticStatement,
        inside_lambda: bool,
        mutated: &mut HashSet<i32>,
        address_taken: &mut HashSet<i32>,
        mutated_params: &mut HashSet<i32>,
    ) {
        if inside_lambda {
            match &statement.kind {
                SemanticStatementKind::Assign { target, .. } => {
                    if let SemanticExpressionKind::Local { id, .. } = &target.kind {
                        mutated.insert(*id);
                        address_taken.insert(*id);
                    } else if let SemanticExpressionKind::Parameter { index, .. } = &target.kind {
                        mutated_params.insert(*index);
                    }
                }
                _ => {}
            }
        }
        match &statement.kind {
            SemanticStatementKind::Assign { target, .. }
                if !matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
            {
                // NoteMutatedRoot：剥字段接收者链。
                let mut current: &SemanticExpression = target;
                loop {
                    match &current.kind {
                        SemanticExpressionKind::Field {
                            receiver: Some(receiver),
                            ..
                        } => {
                            current = receiver;
                        }
                        _ => break,
                    }
                }
                match &current.kind {
                    SemanticExpressionKind::Local { id, .. } => {
                        mutated.insert(*id);
                    }
                    SemanticExpressionKind::Parameter { index, .. } => {
                        mutated_params.insert(*index);
                    }
                    _ => {}
                }
            }
            SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                let address_count = if arguments.len() >= 3
                    && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
                {
                    2
                } else {
                    1
                };
                if arguments.len() >= address_count {
                    for addr in &arguments[arguments.len() - address_count..] {
                        for node in all_refs(std::iter::once(addr)) {
                            match &node.kind {
                                SemanticExpressionKind::Local { id, .. } => {
                                    mutated.insert(*id);
                                }
                                SemanticExpressionKind::Parameter { index, .. } => {
                                    mutated_params.insert(*index);
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            _ => {}
        }

        for node in all_statement_refs(statement) {
            match &node.kind {
                SemanticExpressionKind::AddressOf { target } => {
                    for inner in all_refs(std::iter::once(target.as_ref())) {
                        match &inner.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                mutated.insert(*id);
                                address_taken.insert(*id);
                            }
                            SemanticExpressionKind::Parameter { index, .. } => {
                                mutated_params.insert(*index);
                            }
                            _ => {}
                        }
                    }
                }
                SemanticExpressionKind::Unary { operator, operand }
                    if matches!(operator.as_ref(), "&" | "ref" | "out" | "addr") =>
                {
                    for inner in all_refs(std::iter::once(operand.as_ref())) {
                        match &inner.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                mutated.insert(*id);
                                address_taken.insert(*id);
                            }
                            SemanticExpressionKind::Parameter { index, .. } => {
                                mutated_params.insert(*index);
                            }
                            _ => {}
                        }
                    }
                }
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    structure_return,
                    ..
                } => {
                    if let Some(receiver_expr) = receiver
                        && let SemanticExpressionKind::Local { id, .. } = &receiver_expr.kind
                        && let TypeConstraint::ManagedValue { ty: recv_type, .. } =
                            &receiver_expr.ty
                        && !Self::is_cli_primitive(recv_type)
                    {
                        mutated.insert(*id);
                    } else if let Some(receiver_expr) = receiver
                        && let SemanticExpressionKind::Parameter { index, .. } = &receiver_expr.kind
                        && let TypeConstraint::ManagedValue { ty: recv_type, .. } =
                            &receiver_expr.ty
                        && !Self::is_cli_primitive(recv_type)
                    {
                        mutated_params.insert(*index);
                    }
                    if let Some(sret) = structure_return {
                        for inner in all_refs(std::iter::once(sret.as_ref())) {
                            match &inner.kind {
                                SemanticExpressionKind::Local { id, .. } => {
                                    mutated.insert(*id);
                                }
                                SemanticExpressionKind::Parameter { index, .. } => {
                                    mutated_params.insert(*index);
                                }
                                _ => {}
                            }
                        }
                    }
                    if !parameter_types.is_empty() {
                        for i in 0..arguments.len().min(parameter_types.len()) {
                            if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. }) {
                                for inner in all_refs(std::iter::once(&arguments[i])) {
                                    match &inner.kind {
                                        SemanticExpressionKind::Local { id, .. } => {
                                            mutated.insert(*id);
                                        }
                                        SemanticExpressionKind::Parameter { index, .. } => {
                                            mutated_params.insert(*index);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } if !parameter_types.is_empty() => {
                    for i in 0..arguments.len().min(parameter_types.len()) {
                        if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. }) {
                            for inner in all_refs(std::iter::once(&arguments[i])) {
                                match &inner.kind {
                                    SemanticExpressionKind::Local { id, .. } => {
                                        mutated.insert(*id);
                                    }
                                    SemanticExpressionKind::Parameter { index, .. } => {
                                        mutated_params.insert(*index);
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "call.memcpy" | "call.memmove" | "call.memset"
                ) && !arguments.is_empty() =>
                {
                    for inner in all_refs(std::iter::once(&arguments[0])) {
                        match &inner.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                mutated.insert(*id);
                            }
                            SemanticExpressionKind::Parameter { index, .. } => {
                                mutated_params.insert(*index);
                            }
                            _ => {}
                        }
                    }
                }
                SemanticExpressionKind::Lambda { .. } => {
                    for inner in node.body_statements() {
                        self.scan_mutation_statement(
                            inner,
                            true,
                            mutated,
                            address_taken,
                            mutated_params,
                        );
                    }
                }
                _ => {}
            }
        }
    }

    fn is_mutated_value_local(&mut self, local_id: i32) -> bool {
        self.ensure_mutation_sets();
        self.mutated_value_locals
            .as_ref()
            .is_some_and(|set| set.contains(&local_id))
    }

    #[allow(dead_code)]
    fn is_address_taken_local(&mut self, local_id: i32) -> bool {
        self.ensure_mutation_sets();
        self.address_taken_locals
            .as_ref()
            .is_some_and(|set| set.contains(&local_id))
    }

    fn is_mutated_parameter(&mut self, parameter_index: i32) -> bool {
        self.ensure_mutation_sets();
        self.mutated_parameters
            .as_ref()
            .is_some_and(|set| set.contains(&parameter_index))
    }

    /// C# `PassesFrame`（:2595-2598）。
    fn passes_frame(
        &mut self,
        arguments: &[SemanticExpression],
        receiver: Option<&SemanticExpression>,
        structure_return: Option<&SemanticExpression>,
    ) -> bool {
        if receiver.is_some_and(|expr| self.is_frame_address(expr)) {
            return true;
        }
        if structure_return.is_some_and(|expr| self.is_frame_address(expr)) {
            return true;
        }
        let mut index = 0;
        while index < arguments.len() {
            if self.is_frame_address(&arguments[index]) {
                return true;
            }
            index += 1;
        }
        false
    }

    /// C# `TouchesFrame`（:2600-2602）。
    fn touches_frame(&mut self, arguments: &[SemanticExpression]) -> bool {
        if arguments.is_empty() {
            return false;
        }
        let mut index = 0;
        while index < arguments.len() {
            let nodes = all_refs(std::iter::once(&arguments[index]));
            for node in nodes {
                if self.is_frame_address(node) {
                    return true;
                }
            }
            index += 1;
        }
        false
    }

    /// C# `ReturnSize`（:5792-5800）。
    fn return_size(&self, ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::ManagedValue { ty: value, .. } => self.unboxed_size(value).unwrap_or(0),
            TypeConstraint::ManagedReference { .. } | TypeConstraint::NativePointer { .. } => 8,
            TypeConstraint::Integer { width: 1, .. } => 1,
            TypeConstraint::Integer { width, .. } if *width % 8 == 0 => width / 8,
            TypeConstraint::Float { width, .. } if matches!(width, 32 | 64) => width / 8,
            _ => 0,
        }
    }

    /// C# `NoteRead`（:1184-1242）。
    fn note_read(
        &mut self,
        load: &SemanticExpression,
        frame: i64,
        bytes: &[ByteSource],
        state: &mut FrameState,
    ) {
        let load_key = expr_key(load);
        let existing_read = self.read_sources.get(&load_key).cloned();
        if let Some(read) = &existing_read {
            for index in 0..read.width {
                self.aliases.remove(&(read.key.clone(), index));
            }
        }
        self.read_values.remove(&load_key);
        if !bytes.iter().any(|item| item.is_conflict()) {
            let load_key2 = load_key;
            let normalized = self.normalize(bytes.to_vec());
            self.loads.insert(load_key2, normalized);
            return;
        }
        self.loads.insert(load_key, bytes.to_vec());

        // 只有「直接赋给局部且值就是这次读」才给局部立来源。
        let holder = self
            .current_statement()
            .and_then(|statement| match &statement.kind {
                SemanticStatementKind::Assign { target, value }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && expr_key(value) == load_key =>
                {
                    Some((**target).clone())
                }
                _ => None,
            });
        let Some(holder) = holder else {
            return;
        };
        let load_arguments = match &load.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments.clone(),
            _ => Arc::from(Vec::<SemanticExpression>::new()),
        };

        let read = match existing_read {
            Some(read) => read,
            None => {
                // NOTE(port): 后备键 `"F" + RuntimeHelpers(load)`（:1209）以 `expr_key`
                // （方法存储节点地址）代替 `RuntimeHelpers` 哈希，见 `make_source` 说明。
                let read =
                    self.make_source(&holder, bytes.len() as i32, Some(format!("F{}", load_key)));
                self.read_sources.insert(load_key, read.clone());
                self.read_source_set = None;
                if load_arguments.len() == 1 {
                    self.read_origins
                        .insert(source_key(&read), (frame, load_arguments[0].clone(), 0));
                } else if load_arguments.len() == 2
                    && let Some(displacement) = SemanticConstants::try_int64(&load_arguments[1])
                {
                    self.read_origins.insert(
                        source_key(&read),
                        (frame, load_arguments[0].clone(), displacement),
                    );
                }
                read
            }
        };

        if let Some(position) = self.current {
            let key = source_key(&read);
            self.writers.insert(key, position);
        }
        let mut own: Vec<ByteSource> = Vec::with_capacity(bytes.len());
        for (index, byte) in bytes.iter().enumerate() {
            let own_byte = ByteSource {
                value: Some(read.clone()),
                index: index as i32,
            };
            if byte.is_conflict() {
                state.insert(frame + index as i64, own_byte.clone());
            } else if !byte.same_as(&own_byte) {
                self.aliases
                    .insert((read.key.clone(), index as i32), byte.clone());
            }
            own.push(own_byte);
        }
        self.read_values.insert(load_key, own);
    }

    /// C# `NoteOrigin`（:1248-1296）。
    fn note_origin(
        &mut self,
        load: &SemanticExpression,
        frame: i64,
        bytes: &[ByteSource],
        state: &FrameState,
    ) {
        let load_key = expr_key(load);
        self.origins.remove(&load_key);
        self.at_origin.remove(&load_key);
        if self.read_origins.is_empty() || bytes.is_empty() {
            return;
        }
        let mut origin: Option<(i64, SemanticExpression, i64)> = None;
        for (index, byte) in bytes.iter().enumerate() {
            let Some(source) = &byte.value else {
                return;
            };
            let Some(born) = self.read_origins.get(&source_key(source)).cloned() else {
                return;
            };
            let start = (
                born.0 + byte.index as i64 - index as i64,
                born.1,
                born.2 + byte.index as i64 - index as i64,
            );
            match &origin {
                None => origin = Some(start),
                Some(found) if found.0 != start.0 => return,
                _ => {}
            }
        }
        let Some(found) = origin else {
            return;
        };
        if found.0 == frame {
            self.at_origin.insert(load_key);
            return;
        }
        for (index, byte) in bytes.iter().enumerate() {
            match state.get(&(found.0 + index as i64)) {
                Some(held) if self.same_byte(held, byte) => {}
                _ => return,
            }
        }
        self.origins.insert(load_key, (found.1, found.2));
    }

    /// C# `Root`（:1299-1307）：顺别名找最早的名字。
    fn root(&self, mut item: ByteSource) -> ByteSource {
        for _depth in 0..8 {
            let Some(source) = &item.value else {
                break;
            };
            match self.aliases.get(&(source.key.clone(), item.index)) {
                Some(earlier) => item = earlier.clone(),
                None => break,
            }
        }
        item
    }

    /// C# `SameByte`（:1310-1313）。
    fn same_byte(&self, left: &ByteSource, right: &ByteSource) -> bool {
        !left.is_conflict()
            && !right.is_conflict()
            && (left.same_as(right)
                || (!self.aliases.is_empty()
                    && self.root(left.clone()).same_as(&self.root(right.clone()))))
    }

    /// C# `Normalize`（:1319-1387）。
    fn normalize(&mut self, bytes: Vec<ByteSource>) -> Vec<ByteSource> {
        if bytes.is_empty() || bytes.iter().any(|item| item.is_conflict()) {
            return bytes;
        }
        if let Some(unified) = self.normalize_same_epoch_heap(&bytes) {
            return unified;
        }
        if let Some(unified) = self.normalize_same_origin_overlap(&bytes) {
            return unified;
        }
        if self.aliases.is_empty() {
            return bytes;
        }

        let mut tried: HashSet<String> = HashSet::new();
        for pass in 0..2 {
            for position in 0..bytes.len() {
                let named = if pass == 0 {
                    self.root(bytes[position].clone())
                } else {
                    bytes[position].clone()
                };
                let Some(candidate) = &named.value else {
                    continue;
                };
                if candidate.constant
                    || named.index != position as i32
                    || candidate.width as usize != bytes.len()
                    || !tried.insert(candidate.key.clone())
                {
                    continue;
                }
                let candidate = candidate.clone();
                let mut whole = true;
                for index in 0..bytes.len() {
                    let expected = ByteSource {
                        value: Some(candidate.clone()),
                        index: index as i32,
                    };
                    if !self.same_byte(&bytes[index], &expected) {
                        whole = false;
                        break;
                    }
                }
                if whole {
                    return (0..bytes.len())
                        .map(|index| ByteSource {
                            value: Some(candidate.clone()),
                            index: index as i32,
                        })
                        .collect();
                }
            }
        }

        let mut joined: Option<Vec<ByteSource>> = None;
        for position in 1..bytes.len() {
            let previous = joined
                .as_ref()
                .map(|current| current[position - 1].clone())
                .unwrap_or_else(|| bytes[position - 1].clone());
            let Some(source) = &previous.value else {
                continue;
            };
            if source.constant || previous.index + 1 >= source.width {
                continue;
            }
            let next = ByteSource {
                value: Some(source.clone()),
                index: previous.index + 1,
            };
            if !bytes[position].same_as(&next) && self.same_byte(&bytes[position], &next) {
                joined.get_or_insert_with(|| bytes.clone())[position] = next;
            }
        }
        joined.unwrap_or(bytes)
    }

    /// C# `NormalizeSameEpochHeap`（:1393-1453）。
    fn normalize_same_epoch_heap(&mut self, bytes: &[ByteSource]) -> Option<Vec<ByteSource>> {
        if self.heap_read_epochs.is_empty() || Self::whole_source(bytes).is_some() {
            return None;
        }
        let mut start: Option<AddressForm> = None;
        let mut epoch: i32 = -1;
        let mut candidates: Vec<Arc<FrameSource>> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for (position, byte) in bytes.iter().enumerate() {
            let Some(source) = &byte.value else {
                return None;
            };
            if source.constant {
                return None;
            }
            let Some(origin) = self.heap_origin_same_epoch(&source.value) else {
                return None;
            };
            if epoch < 0 {
                epoch = origin.1;
            } else if origin.1 != epoch {
                return None;
            }
            let first = origin.0.offset(byte.index as i64 - position as i64);
            match &start {
                None => start = Some(first),
                Some(existing) if !existing.same_as(&first) => return None,
                _ => {}
            }
            if source.width as usize == bytes.len() && seen.insert(source.key.clone()) {
                candidates.push(source.clone());
            }
        }
        let start = start?;
        for candidate in &candidates {
            if let Some(origin) = self.heap_origin_same_epoch(&candidate.value)
                && origin.1 == epoch
                && origin.0.same_as(&start)
            {
                return Some(
                    (0..bytes.len())
                        .map(|index| ByteSource {
                            value: Some(candidate.clone()),
                            index: index as i32,
                        })
                        .collect(),
                );
            }
        }
        None
    }

    /// C# `NormalizeSameOriginOverlap`（:1461-1663）。
    fn normalize_same_origin_overlap(&mut self, bytes: &[ByteSource]) -> Option<Vec<ByteSource>> {
        if bytes.len() < 2
            || Self::whole_source(bytes).is_some()
            || !matches!(&bytes[0].value, Some(source) if !source.constant)
            || bytes[0].index != 0
        {
            return None;
        }
        let primary = bytes[0].value.clone().unwrap();
        if primary.width as usize != bytes.len() {
            return None;
        }
        let mut split = 1usize;
        while split < bytes.len() {
            match &bytes[split].value {
                Some(current)
                    if current.key == primary.key && bytes[split].index == split as i32 =>
                {
                    split += 1;
                }
                _ => break,
            }
        }
        if split >= bytes.len() {
            return None;
        }
        let Some(tail) = bytes[split].value.clone().filter(|source| !source.constant) else {
            return None;
        };
        if tail.key == primary.key {
            return None;
        }
        let tail_start = bytes[split].index;
        let tail_len = (bytes.len() - split) as i32;
        for index in split..bytes.len() {
            let Some(item) = &bytes[index].value else {
                return None;
            };
            if item.key != tail.key || bytes[index].index != tail_start + (index - split) as i32 {
                return None;
            }
        }

        let loc_a = self.unwrap_copied_local(&primary.value)?;
        let loc_b = self.unwrap_copied_local(&tail.value)?;
        if loc_a == loc_b {
            return None;
        }
        let (loc_a_id, loc_b_id) = (loc_a, loc_b);

        let mut defs_a: HashMap<i32, (usize, SemanticExpression)> = HashMap::new();
        let mut defs_b: HashMap<i32, (usize, SemanticExpression)> = HashMap::new();
        for block in &self.method.blocks {
            for (idx, stmt) in block.statements.iter().enumerate() {
                let SemanticStatementKind::Assign { target, value } = &stmt.kind else {
                    continue;
                };
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    continue;
                };
                if *id == loc_a_id {
                    if defs_a.insert(block.id, (idx, (**value).clone())).is_some() {
                        return None;
                    }
                } else if *id == loc_b_id {
                    if defs_b.insert(block.id, (idx, (**value).clone())).is_some() {
                        return None;
                    }
                }
            }
        }
        if defs_a.is_empty() || defs_a.len() != defs_b.len() {
            return None;
        }

        let method_blocks: Vec<(i32, usize)> = self
            .method
            .blocks
            .iter()
            .map(|block| (block.id, block.statements.len()))
            .collect();
        for (block_id, (def_a_index, def_a_value)) in &defs_a {
            let Some((def_b_index, def_b_value)) = defs_b.get(block_id) else {
                return None;
            };
            let Some(load_a) = self.unwrap_single_load(def_a_value) else {
                return None;
            };
            let Some(load_b) = self.unwrap_single_load(def_b_value) else {
                return None;
            };
            let load_a_args = match &load_a.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments.clone(),
                _ => return None,
            };
            let load_b_args = match &load_b.kind {
                SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments.clone(),
                _ => return None,
            };
            if Self::load_width(&load_a) < bytes.len() as i32
                || Self::load_width(&load_b) < tail_start + tail_len
            {
                return None;
            }
            let mut is_frame = false;
            let mut frame_a: i64 = 0;
            if let (Some(f_a), Some(f_b)) = (
                self.frame_offset(&load_a_args),
                self.frame_offset(&load_b_args),
            ) {
                if f_b + tail_start as i64 != f_a + split as i64 {
                    return None;
                }
                is_frame = true;
                frame_a = f_a;
            } else if let (Some(h_a), Some(h_b)) = (
                self.heap_address(&load_a_args),
                self.heap_address(&load_b_args),
            ) {
                if !h_a
                    .offset(split as i64)
                    .same_as(&h_b.offset(tail_start as i64))
                {
                    return None;
                }
            } else {
                return None;
            }

            let Some(block) = self
                .method
                .blocks
                .iter()
                .find(|block| block.id == *block_id)
            else {
                return None;
            };
            let _ = method_blocks;
            let lo = (*def_a_index).min(*def_b_index);
            let hi = (*def_a_index).max(*def_b_index);
            for mid in (lo + 1)..hi {
                let mid_stmt = &block.statements[mid];
                let has_call = all_statement_refs(mid_stmt).iter().any(|node| {
                    matches!(
                        node.kind,
                        SemanticExpressionKind::Call { .. }
                            | SemanticExpressionKind::NewObject { .. }
                            | SemanticExpressionKind::NewArray { .. }
                    ) || matches!(&node.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if name.starts_with("call."))
                });
                if has_call {
                    return None;
                }
                if matches!(mid_stmt.kind, SemanticStatementKind::StoreIntrinsic { .. }) {
                    if !is_frame {
                        return None;
                    }
                    let mid_pos = self.positions.get(&stmt_key(mid_stmt)).copied();
                    let Some(mid_shape) = mid_pos.and_then(|pos| self.stores.get(&pos)) else {
                        return None;
                    };
                    let Some(mid_frame) = mid_shape.frame else {
                        return None;
                    };
                    let mid_end =
                        mid_frame + (mid_shape.values.len() as i64 * mid_shape.lane_width as i64);
                    if mid_frame < frame_a + bytes.len() as i64 && frame_a < mid_end {
                        return None;
                    }
                } else if !is_frame
                    && matches!(&mid_stmt.kind, SemanticStatementKind::Assign { target, .. }
                        if !matches!(target.kind, SemanticExpressionKind::Local { .. }))
                {
                    return None;
                }
            }
        }

        Some(
            (0..bytes.len())
                .map(|index| ByteSource {
                    value: Some(primary.clone()),
                    index: index as i32,
                })
                .collect(),
        )
    }

    /// `NormalizeSameOriginOverlap` 局部函数 `UnwrapCopiedLocal`（:1616-1638）：返回局部号。
    fn unwrap_copied_local(&self, expr: &SemanticExpression) -> Option<i32> {
        let mut current: SemanticExpression = expr.clone();
        for _depth in 0..6 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return None;
            };
            let id = *id;
            if self.assignment_counts.get(&id).copied().unwrap_or(0) == 1
                && let Some(defined) = self.definitions.get(&id)
                && matches!(defined.kind, SemanticExpressionKind::Local { .. })
            {
                current = (**defined).clone();
                continue;
            }
            return Some(id);
        }
        None
    }

    /// `NormalizeSameOriginOverlap` 局部函数 `UnwrapSingleLoad`（:1640-1662）。
    fn unwrap_single_load(&self, expr: &SemanticExpression) -> Option<SemanticExpression> {
        let mut current: SemanticExpression = expr.clone();
        for _depth in 0..6 {
            if matches!(&current.kind,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(name.as_ref(), "load.unknown" | "load.compound"))
            {
                return Some(current);
            }
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                return None;
            };
            let id = *id;
            if self.assignment_counts.get(&id).copied().unwrap_or(0) == 1
                && let Some(defined) = self.definitions.get(&id)
            {
                current = (**defined).clone();
                continue;
            }
            return None;
        }
        None
    }

    /// C# `HeapOriginSameEpoch`（:1669-1699）。
    ///
    /// NOTE(port): 剥局部后在定义表达式上的纪元键取定义 `Arc` 地址
    /// （`Arc::as_ptr`），与 `heap_read_epochs` 以方法存储节点地址入表对应同一
    /// 分配（定义表持有同一 `Arc` 克隆）。
    fn heap_origin_same_epoch(&self, value: &SemanticExpression) -> Option<(AddressForm, i32)> {
        let mut current: SemanticExpression = value.clone();
        let mut current_key = expr_key(value);
        for _depth in 0..8 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let id = *id;
            if self.assignment_counts.get(&id).copied().unwrap_or(0) != 1 {
                break;
            }
            let defined = self.definitions.get(&id)?;
            current_key = Arc::as_ptr(defined) as usize;
            current = (**defined).clone();
        }
        let epoch = *self.heap_read_epochs.get(&current_key)?;
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &current.kind else {
            return None;
        };
        let mut address = AddressForm::zero();
        for part in arguments.iter() {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), &self.definitions));
        }
        if address.is_constant() || address.terms.contains_key(AddressForm::FRAME_ATOM) {
            return None;
        }
        Some((address, epoch))
    }

    /// C# `MayWriteBelowFloor`（:1708-1710）。
    fn may_write_below_floor(&mut self, call: &SemanticExpression) -> bool {
        let raw_pointer_owner = matches!(&call.kind,
            SemanticExpressionKind::Call { method: Some(method), .. }
                if matches!(method.declaring_type.name.as_ref(), "Unsafe" | "MemoryMarshal" | "MemoryExtensions"));
        raw_pointer_owner || self.passes_frame_to_native_pointer(call)
    }

    /// C# `PassesFrameToNativePointer`（:1712-1728）。
    fn passes_frame_to_native_pointer(&mut self, call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &call.kind
        else {
            return false;
        };
        if parameter_types.is_empty() {
            return false;
        }
        let mut index = 0;
        while index < arguments.len() && index < parameter_types.len() {
            if matches!(parameter_types[index], TypeConstraint::NativePointer { .. })
                && self.is_frame_address(&arguments[index])
            {
                return true;
            }
            index += 1;
        }
        false
    }

    /// C# `NoteHandedOutHolders`（:479-488）。
    fn note_handed_out_holders(&mut self, state: &FrameState, floor: i64) {
        for (key, source) in state.iter() {
            if *key >= floor
                && let Some(value) = &source.value
                && let SemanticExpressionKind::Local { id, .. } = &value.value.kind
            {
                self.handed_out_holders.insert(*id);
            }
        }
    }

    /// C# `ClobberEscaped`（:1730-1807）。
    fn clobber_escaped(
        &mut self,
        arguments: &[&SemanticExpression],
        state: &mut FrameState,
        may_write_below_floor: bool,
    ) {
        if may_write_below_floor {
            let snapshot: FrameState = state.clone();
            self.note_handed_out_holders(&snapshot, i64::MIN);
            state.clear();
            return;
        }
        let mut lowest: Option<i64> = None;
        for argument in arguments {
            if !self.is_frame_address(argument) {
                continue;
            }
            let Some(offset) = self.frame_offset(std::slice::from_ref(*argument)) else {
                let snapshot: FrameState = state.clone();
                self.note_handed_out_holders(&snapshot, i64::MIN);
                state.clear();
                return;
            };
            lowest = Some(lowest.map_or(offset, |current| current.min(offset)));
        }
        if let Some(handed) = lowest {
            let snapshot: FrameState = state.clone();
            self.note_handed_out_holders(&snapshot, handed);
        }
        let Some(mut floor) = lowest else {
            return;
        };

        // 逃逸是传递的：交出去的那片里存着的帧地址，继续向下放宽下界。
        loop {
            let mut widened = false;
            let entries: Vec<(i64, ByteSource)> =
                state.iter().map(|(k, v)| (*k, v.clone())).collect();
            for (key, source) in &entries {
                if *key < floor {
                    continue;
                }
                let Some(held) = &source.value else {
                    continue;
                };
                if !self.is_frame_address(&held.value) {
                    continue;
                }
                let Some(inner) = self.frame_offset(std::slice::from_ref(&held.value)) else {
                    state.clear();
                    return;
                };
                if inner < floor {
                    floor = inner;
                    widened = true;
                    break;
                }
            }
            if !widened {
                break;
            }
        }

        let keys: Vec<i64> = state.keys().copied().filter(|key| *key >= floor).collect();
        for key in keys {
            state.shift_remove(&key);
        }
    }

    /// C# `PassesFrameOnStack`（:1812-1840）。
    fn passes_frame_on_stack(&mut self, call: &SemanticExpression, state: &FrameState) -> bool {
        if !self.body_stack_pointer_known {
            self.body_stack_pointer =
                FramePointerAddressFolding::body_stack_pointer(&self.definitions);
            self.body_stack_pointer_known = true;
        }
        let SemanticExpressionKind::Call { arguments, .. } = &call.kind else {
            return false;
        };
        for argument in arguments.iter() {
            let Some((offset, size, tail_call)) = StackArgumentBinding::is_placeholder(argument)
            else {
                continue;
            };
            let Some(sp) =
                StackArgumentBinding::call_stack_pointer(tail_call, self.body_stack_pointer)
            else {
                continue;
            };
            for position in 0..size.max(1) {
                if let Some(source) = state.get(&(sp + offset as i64 + position as i64))
                    && let Some(value) = &source.value
                    && self.is_frame_address(&value.value)
                {
                    return true;
                }
            }
        }
        false
    }

    /// C# `NoteFakeBox`（:1847-1884）。`BoxBytes`/`KlassType` 见本批下方小助手。
    fn note_fake_box(
        &mut self,
        call: &SemanticExpression,
        receiver: Option<&SemanticExpression>,
        state: &FrameState,
    ) {
        if let Some(receiver_expr) = receiver
            && let SemanticExpressionKind::Local { id, .. } = &receiver_expr.kind
        {
            // C# `(_frameHolders ??= FrameHolders(...)).Contains(holder)`：刚算出也判包含。
            if self.frame_holders.is_none() {
                let holders = FrameCopyPropagation::frame_holders(self.method, &self.definitions);
                self.frame_holders = Some(holders);
            }
            let contains = self
                .frame_holders
                .as_ref()
                .is_some_and(|holders| holders.contains(id));
            if contains {
                self.merged_fake_box = true;
                return;
            }
        }
        let Some(receiver_expr) = receiver else {
            return;
        };
        let Some(box_frame) = self.frame_offset(std::slice::from_ref(receiver_expr)) else {
            return;
        };
        for index in 0..8i64 {
            let klass_ok = state
                .get(&(box_frame + index))
                .is_some_and(|byte| !byte.is_conflict());
            let sentinel = state.get(&(box_frame + 8 + index));
            let sentinel_ok = sentinel.is_some_and(|byte| {
                byte.value.as_ref().is_some_and(|source| {
                    source.constant && ((source.bits >> (byte.index as u32 * 8)) & 0xFF) == 0xFF
                })
            });
            if !klass_ok || !sentinel_ok {
                return;
            }
        }
        let klass_source = state.get(&box_frame).and_then(|byte| byte.value.clone());
        let Some(klass_source) = klass_source else {
            return;
        };
        let box_size = self.box_bytes(self.klass_type(&klass_source.value));
        let mut value: Vec<ByteSource> = Vec::with_capacity(box_size.max(0) as usize);
        for index in 0..box_size {
            value.push(
                state
                    .get(&(box_frame + 16 + index as i64))
                    .cloned()
                    .unwrap_or_else(ByteSource::conflict),
            );
        }
        let call_key = expr_key(call);
        self.fake_boxes.insert(call_key, (klass_source, value));
        if let Some(position) = self.current {
            self.sites.insert(call_key, position);
        }
        let epoch = self.epoch;
        self.site_epochs.insert(call_key, epoch);
    }

    /// C# `KlassToken`（:3322-3342，Rewrite 区小助手，`NoteFakeBox` 经 `KlassType` 用到）。
    ///
    /// NOTE(port): `Operation: MetadataInit` 臂按名降级
    /// （`RuntimeOperation::try_parse_intrinsic(name) == MetadataInit`）。
    fn klass_token(&self, klass: &SemanticExpression) -> SemanticExpression {
        let mut current: SemanticExpression = klass.clone();
        for _depth in 0..6 {
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && let Some(defined) = self.definitions.get(id)
            {
                current = (**defined).clone();
                continue;
            }
            if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &current.kind
                && current.runtime_operation() == Some(RuntimeOperation::MetadataInit)
                && !arguments.is_empty()
            {
                current = arguments[0].clone();
                continue;
            }
            break;
        }
        current
    }

    /// C# `KlassType`（:3394-3402）。
    fn klass_type(&self, klass: &SemanticExpression) -> Option<TypeKey> {
        let token = self.klass_token(klass);
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            is_slot_address,
            ..
        } = &token.kind
            && name.starts_with("metadata.type:")
            && !*is_slot_address
            && let TypeConstraint::ManagedReference {
                ty: Some(boxed), ..
            } = &token.ty
        {
            return Some(boxed.clone());
        }
        None
    }

    /// C# `PrimitiveSize`（:3423-3430）。
    fn primitive_size(name: &str) -> Option<i32> {
        match name {
            "Boolean" | "Byte" | "SByte" => Some(1),
            "Int16" | "UInt16" | "Char" => Some(2),
            "Int32" | "UInt32" | "Single" => Some(4),
            "Int64" | "UInt64" | "Double" | "IntPtr" | "UIntPtr" => Some(8),
            _ => None,
        }
    }

    /// C# `BoxedSize`（:3377-3380）。
    fn boxed_size(&self, boxed: &TypeKey) -> i32 {
        if boxed.namespace.as_ref() == "System"
            && let Some(known) = Self::primitive_size(&boxed.name)
        {
            return known;
        }
        self.unboxed_size(boxed).unwrap_or(0)
    }

    /// C# `BoxBytes`（:3390-3391）。
    fn box_bytes(&self, klass: Option<TypeKey>) -> i32 {
        match &klass {
            Some(boxed) => {
                let size = self.boxed_size(boxed);
                if size > 16 && size <= 256 { size } else { 16 }
            }
            None => 16,
        }
    }

    /// C# `IsFrameAddress`（:2604-2607）。
    fn is_frame_address(&mut self, expression: &SemanticExpression) -> bool {
        if matches!(expression.kind, SemanticExpressionKind::Constant { .. }) {
            return false;
        }
        if self.frame_holders.is_none() {
            let holders = FrameCopyPropagation::frame_holders(self.method, &self.definitions);
            self.frame_holders = Some(holders);
        }
        AddressForm::of(&Arc::new(expression.clone()), &self.definitions).is_frame()
            || matches!(&expression.kind, SemanticExpressionKind::Local { id, .. }
                if self.frame_holders.as_ref().is_some_and(|h| h.contains(id)))
    }

    /// C# `FrameOffset`（:2610-2624）。
    fn frame_offset(&self, parts: &[SemanticExpression]) -> Option<i64> {
        if parts.is_empty() {
            return None;
        }
        let mut address = AddressForm::zero();
        for part in parts {
            address = address.plus(&AddressForm::of(&Arc::new(part.clone()), &self.definitions));
        }
        address.is_frame().then_some(address.constant)
    }

    /// C# `Width`（:2626-2629）。
    #[allow(dead_code)]
    fn load_width(expression: &SemanticExpression) -> i32 {
        match &expression.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, access_width, ..
            } => {
                if *access_width > 0 {
                    *access_width
                } else if name.as_ref() == "load.compound" {
                    16
                } else {
                    ProposalVerifier::width_of(&expression.ty)
                }
            }
            _ => 0,
        }
    }

    /// C# `Shape`（:2635-2662）：值在前、地址（基址 + 常数位移）在后。
    fn shape(&self, statement: &SemanticStatement) -> Option<StoreShape> {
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
        let address_count = match statement.known_address_start() {
            Some(start) => arguments.len() - start as usize,
            None => {
                if arguments.len() >= 3
                    && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
                {
                    2
                } else {
                    1
                }
            }
        };
        let value_count = arguments.len() as i32 - address_count as i32;
        if value_count <= 0 || *access_width % value_count != 0 {
            return None;
        }
        let value_count = value_count as usize;
        let address = &arguments[arguments.len() - address_count..];
        Some(StoreShape {
            values: arguments[..value_count].to_vec(),
            lane_width: *access_width / value_count as i32,
            address: address.to_vec(),
            frame: self.frame_offset(address),
        })
    }

    // ---- Rewrite 区构造小助手（C# 散在 :2200/:3033/:3964 等处的表达式写法） ----

    fn int_type(width: i32, signedness: Signedness, evidence: &EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width,
            signedness,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn const_i64(value: i64, ty: TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
        SemanticExpression::constant(ConstValue::I64(value), ty, evidence.clone())
    }

    fn runtime_intrinsic(
        name: &str,
        arguments: Vec<SemanticExpression>,
        ty: TypeConstraint,
        evidence: &EvidenceSet,
        access_width: i32,
    ) -> SemanticExpression {
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from(name),
                arguments: Arc::from(arguments),
                access: None,
                is_slot_address: false,
                access_width,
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

    fn store_statement(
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

    /// `_blocksById`（:3684）懒建后按块号取块。
    fn block_by_id(&mut self, block_id: i32) -> Option<&'a SemanticBlock> {
        if self.blocks_by_id.is_none() {
            let method = self.method;
            self.blocks_by_id = Some(
                method
                    .blocks
                    .iter()
                    .map(|block| (block.id, block))
                    .collect(),
            );
        }
        self.blocks_by_id
            .as_ref()
            .and_then(|map| map.get(&block_id).copied())
    }

    fn block_by_id_ref(&self, block_id: i32) -> Option<&'a SemanticBlock> {
        self.method.blocks.iter().find(|block| block.id == block_id)
    }

    /// C# `CoalescedCopies`（:2145-2242；Trace 分支略去）。
    fn coalesced_copies(&mut self) -> HashMap<(i32, usize), Vec<SemanticStatement>> {
        let method = self.method;
        let mut plans: HashMap<(i32, usize), Vec<SemanticStatement>> = HashMap::new();
        for block in &method.blocks {
            let mut groups: IndexMap<(String, String, i64), Vec<usize>> = IndexMap::new();
            for index in 0..block.statements.len() {
                let position = (block.id, index);
                let Some(bytes) = self.store_bytes.get(&position) else {
                    continue;
                };
                let Some(shape) = self.stores.get(&position).cloned() else {
                    continue;
                };
                let Some((destination, dest_position, _)) = self.destination(&shape) else {
                    continue;
                };
                let Some((source, first)) = Self::copied_part(bytes) else {
                    continue;
                };
                let key = (
                    source.key.clone(),
                    destination,
                    dest_position - first as i64,
                );
                groups.entry(key).or_default().push(index);
            }

            for ((_, destination_key, start), members) in groups {
                if members.len() < 2 {
                    continue;
                }
                let on_frame = destination_key == "\u{1}frame";
                let first_position = (block.id, members[0]);
                let Some((source, _)) = self
                    .store_bytes
                    .get(&first_position)
                    .and_then(|bytes| Self::copied_part(bytes))
                else {
                    continue;
                };
                let size = source.width;
                let mut covered = vec![false; size.max(0) as usize];
                let mut inside = true;
                for member in &members {
                    let member_position = (block.id, *member);
                    let Some(shape) = self.stores.get(&member_position).cloned() else {
                        inside = false;
                        break;
                    };
                    let Some((_, dest_position, _)) = self.destination(&shape) else {
                        inside = false;
                        break;
                    };
                    let offset = dest_position - start;
                    let length = self
                        .store_bytes
                        .get(&member_position)
                        .map(|bytes| bytes.len())
                        .unwrap_or(0) as i64;
                    if offset < 0 || offset + length > size as i64 {
                        inside = false;
                        break;
                    }
                    for slot in covered
                        .iter_mut()
                        .skip(offset as usize)
                        .take(length as usize)
                    {
                        *slot = true;
                    }
                }

                let last_index = *members.last().unwrap();
                let last_position = (block.id, last_index);
                let mut head_position: Option<(i32, usize)> = None;
                for member in &members {
                    let member_position = (block.id, *member);
                    let at_start = self.stores.get(&member_position).and_then(|shape| {
                        self.destination(shape)
                            .and_then(|(_, position, _)| (position == start).then_some(()))
                    });
                    if at_start.is_some() {
                        head_position = Some(member_position);
                        break;
                    }
                }
                // 帧外按剥掉常数位移之后的基址写：地址形状可以各不相同。
                let address: Vec<SemanticExpression> = match head_position {
                    None => Vec::new(),
                    Some(head) => {
                        let head_shape = self.stores.get(&head).cloned();
                        let root = head_shape.as_ref().and_then(|shape| {
                            if on_frame {
                                None
                            } else {
                                self.destination(shape).and_then(|(_, _, root)| root)
                            }
                        });
                        match root {
                            Some(root) => {
                                let evidence = root.evidence.clone();
                                vec![
                                    root.clone(),
                                    Self::const_i64(
                                        start,
                                        Self::int_type(64, Signedness::Unknown, &evidence),
                                        &evidence,
                                    ),
                                ]
                            }
                            None => head_shape.map(|shape| shape.address).unwrap_or_default(),
                        }
                    }
                };

                let natural = self.natural_width(&source.value);
                let still = self.still_holds(&source, Some(last_position));
                let transportable = self.transportable(&source.value.clone());
                let quiet = if on_frame {
                    self.quiet_between(block, &members, start, size)
                } else {
                    self.quiet_off_frame(block, &members)
                };
                if !inside
                    || !covered.iter().all(|item| *item)
                    || head_position.is_none()
                    || !matches!(source.value.ty, TypeConstraint::ManagedValue { .. })
                    || (natural != 0 && natural != size)
                    || !(transportable || still)
                    || !address.iter().all(|part| self.stable_address(part))
                    || !quiet
                    || (on_frame && self.read_in_pieces(&source, start, size))
                {
                    continue;
                }

                for member in &members {
                    plans.insert((block.id, *member), Vec::new());
                }
                let last_evidence = self
                    .statement_at(last_position)
                    .map(|statement| statement.evidence.clone())
                    .unwrap_or_else(EvidenceSet::empty);
                let mut arguments: Vec<SemanticExpression> = vec![source.value.clone()];
                arguments.extend(address);
                plans.insert(
                    last_position,
                    vec![Self::store_statement(
                        "store.unknown",
                        arguments,
                        &last_evidence,
                        size,
                        1,
                    )],
                );
                self.folded += 1;
            }
        }
        plans
    }

    /// C# `ReadInPieces`（:2248-2254）。
    fn read_in_pieces(&self, source: &Arc<FrameSource>, start: i64, size: i32) -> bool {
        self.loads.iter().any(|(load_key, bytes)| {
            let Some(load) = self.find_expr_ref_by_key(*load_key) else {
                return false;
            };
            let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
                return false;
            };
            let Some(read) = self.frame_offset(arguments) else {
                return false;
            };
            read < start + size as i64
                && start < read + bytes.len() as i64
                && bytes.iter().any(|item| {
                    !item.is_conflict()
                        && item.value.as_ref().is_some_and(|value| {
                            Arc::ptr_eq(value, source) || value.key == source.key
                        })
                })
                && Self::whole_source(bytes).is_none()
        })
    }

    /// C# `Destination`（:2274-2309）。帧外写给出剥完常数位移的基址（第三元）。
    fn destination(&self, shape: &StoreShape) -> Option<(String, i64, Option<SemanticExpression>)> {
        if let Some(frame) = shape.frame {
            return Some(("\u{1}frame".to_string(), frame, None));
        }
        let (mut basis, mut offset): (SemanticExpression, i64) = match shape.address.len() {
            1 => (shape.address[0].clone(), 0),
            2 => match SemanticConstants::try_int64(&shape.address[1]) {
                Some(constant) => (shape.address[0].clone(), constant),
                None => return None,
            },
            _ => return None,
        };
        for _guard in 0..4 {
            let peeled = Self::constant_step(&basis).or_else(|| {
                if let SemanticExpressionKind::Local { id, .. } = &basis.kind
                    && self.assignment_counts.get(id).copied().unwrap_or(0) <= 1
                    && let Some(held) = self.definitions.get(id)
                {
                    Self::constant_step(held)
                } else {
                    None
                }
            });
            match peeled {
                Some((next, step)) => {
                    basis = next;
                    offset += step;
                }
                None => break,
            }
        }
        Some((SemanticDump::expression(&basis), offset, Some(basis)))
    }

    /// C# `ConstantStep`（:2312-2329）：`ptr.add(c,b)`/`ptr.add(b,c)`/`b+c`/`b-c` 里的 b 与带符号 c。
    fn constant_step(address: &SemanticExpression) -> Option<(SemanticExpression, i64)> {
        match &address.kind {
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "ptr.add" | "arm64.add") && arguments.len() == 2 => {
                if let Some(before) = SemanticConstants::try_int64(&arguments[0]) {
                    Some((arguments[1].clone(), before))
                } else if let Some(after) = SemanticConstants::try_int64(&arguments[1]) {
                    Some((arguments[0].clone(), after))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add") => {
                if let Some(after) = SemanticConstants::try_int64(right) {
                    Some((SemanticExpression::clone(&**left), after))
                } else if let Some(before) = SemanticConstants::try_int64(left) {
                    Some((SemanticExpression::clone(&**right), before))
                } else {
                    None
                }
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "-" | "sub") => SemanticConstants::try_int64(right)
                .map(|after| (SemanticExpression::clone(&**left), -after)),
            _ => None,
        }
    }

    /// C# `QuietOffFrame`（:2335-2361）。
    fn quiet_off_frame(&mut self, block: &SemanticBlock, members: &[usize]) -> bool {
        let group: HashSet<usize> = members.iter().copied().collect();
        for index in members[0]..=*members.last().unwrap() {
            let statement = &block.statements[index];
            if !group.contains(&index)
                && matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
            {
                return false;
            }
            for expression in all_statement_refs(statement) {
                match &expression.kind {
                    SemanticExpressionKind::Call { .. }
                    | SemanticExpressionKind::NewObject { .. }
                    | SemanticExpressionKind::NewArray { .. } => return false,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.starts_with("call.") =>
                    {
                        return false;
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                        && self.frame_offset(arguments).is_none() =>
                    {
                        return false;
                    }
                    _ => {}
                }
            }
        }
        true
    }

    /// C# `CopiedPart`（:2364-2382）。
    fn copied_part(bytes: &[ByteSource]) -> Option<(Arc<FrameSource>, i32)> {
        if bytes.is_empty() || bytes[0].is_conflict() {
            return None;
        }
        let source = bytes[0].value.clone()?;
        if source.constant {
            return None;
        }
        for (index, item) in bytes.iter().enumerate() {
            if item.is_conflict()
                || item.index != bytes[0].index + index as i32
                || !item
                    .value
                    .as_ref()
                    .is_some_and(|value| Arc::ptr_eq(value, &source) || value.key == source.key)
            {
                return None;
            }
        }
        Some((source, bytes[0].index))
    }

    /// C# `QuietBetween`（:2385-2417）。
    fn quiet_between(
        &mut self,
        block: &SemanticBlock,
        members: &[usize],
        start: i64,
        size: i32,
    ) -> bool {
        let group: HashSet<usize> = members.iter().copied().collect();
        for index in members[0]..=*members.last().unwrap() {
            let statement = &block.statements[index];
            if !group.contains(&index)
                && let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind
            {
                let position = (block.id, index);
                let hits = match self.stores.get(&position) {
                    Some(shape) => match shape.frame {
                        Some(other) => {
                            other < start + size as i64
                                && start
                                    < other + (shape.values.len() as i64 * shape.lane_width as i64)
                        }
                        None => self.touches_frame(arguments),
                    },
                    None => self.touches_frame(arguments),
                };
                if hits {
                    return false;
                }
            }
            for expression in all_statement_refs(statement) {
                match &expression.kind {
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if matches!(name.as_ref(), "load.unknown" | "load.compound") => {
                        if let Some(read) = self.frame_offset(arguments)
                            && read < start + size as i64
                            && start < read + Self::load_width(expression).max(1) as i64
                        {
                            return false;
                        }
                    }
                    SemanticExpressionKind::Call {
                        arguments: call_arguments,
                        receiver,
                        structure_return,
                        ..
                    } => {
                        let passes = self.passes_frame(
                            call_arguments,
                            receiver.as_deref(),
                            structure_return.as_deref(),
                        );
                        if passes {
                            return false;
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic {
                        name, arguments, ..
                    } if name.starts_with("call.") => {
                        if self.passes_frame(arguments, None, None) {
                            return false;
                        }
                    }
                    _ => {}
                }
            }
        }
        true
    }

    /// 按 `Arc` 分配地址找来源（`_kept` 只以键存来源时回取其值用）。
    fn source_by_key(&self, key: usize) -> Option<Arc<FrameSource>> {
        let pools: Vec<&HashMap<usize, Vec<ByteSource>>> = vec![&self.loads, &self.read_values];
        for pool in pools {
            for bytes in pool.values() {
                for item in bytes {
                    if let Some(source) = &item.value
                        && source_key(source) == key
                    {
                        return Some(source.clone());
                    }
                }
            }
        }
        for bytes in self.store_bytes.values() {
            for item in bytes {
                if let Some(source) = &item.value
                    && source_key(source) == key
                {
                    return Some(source.clone());
                }
            }
        }
        self.read_sources
            .values()
            .find(|source| source_key(source) == key)
            .cloned()
            .or_else(|| {
                self.lane_sources
                    .values()
                    .find(|source| source_key(source) == key)
                    .cloned()
            })
    }

    /// 重建一个 Call 表达式（`call with { ... }` 的 Rust 写法）。
    fn call_with(
        call: &SemanticExpression,
        receiver: Option<Option<Arc<SemanticExpression>>>,
        arguments: Option<Vec<SemanticExpression>>,
        structure_return: Option<Option<Arc<SemanticExpression>>>,
        ty: Option<TypeConstraint>,
    ) -> SemanticExpression {
        let SemanticExpressionKind::Call {
            method,
            display_name,
            receiver: old_receiver,
            arguments: old_arguments,
            dispatch,
            parameter_types,
            structure_return: old_structure,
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
        } = &call.kind
        else {
            return call.clone();
        };
        SemanticExpression::new(
            SemanticExpressionKind::Call {
                method: method.clone(),
                display_name: display_name.clone(),
                receiver: receiver.unwrap_or_else(|| old_receiver.clone()),
                arguments: Arc::from(arguments.unwrap_or_else(|| (**old_arguments).to_vec())),
                dispatch: *dispatch,
                parameter_types: parameter_types.clone(),
                structure_return: structure_return.unwrap_or_else(|| old_structure.clone()),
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
            ty.unwrap_or_else(|| call.ty.clone()),
            call.evidence.clone(),
        )
    }

    fn intrinsic_with_arguments(
        expression: &SemanticExpression,
        arguments: Vec<SemanticExpression>,
        access_width: Option<i32>,
    ) -> SemanticExpression {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name,
            access,
            is_slot_address,
            access_width: old_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
            ..
        } = &expression.kind
        else {
            return expression.clone();
        };
        SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: name.clone(),
                arguments: Arc::from(arguments),
                access: access.clone(),
                is_slot_address: *is_slot_address,
                access_width: access_width.unwrap_or(*old_width),
                structure_return: structure_return.clone(),
                calls_resolved_method: *calls_resolved_method,
                float_registers: float_registers.clone(),
                argument_registers: argument_registers.clone(),
                usage_method: usage_method.clone(),
                usage_field: usage_field.clone(),
            },
            expression.ty.clone(),
            expression.evidence.clone(),
        )
    }

    /// C# `Rewrite`（:2912-3310；Trace 分支略去，`Report` 为空操作）。
    ///
    /// NOTE(port): 结尾的 `SemanticReachability.ReplaceByReference` 按结构相等查找
    /// 计划表（Rust 版 `replace_by_reference` 的键是 `(Arc, Arc)` 值对），计划键
    /// 由 `expr_key` 回取方法存储里的原节点克隆成 `Arc`——结构全等的另一处同形
    /// 读节点也会一并被换，与 C# 按对象引用替换有别（同
    /// `OriginFrameReadLanding` 的既有近似）。语句计划按 `(块号, 下标)` 位置键。
    fn rewrite(&mut self) -> FrameCopyPropagationResult {
        let method = self.method;
        let mut expression_plans: HashMap<usize, SemanticExpression> = HashMap::new();

        let loads_snapshot: Vec<(usize, Vec<ByteSource>)> = self
            .loads
            .iter()
            .map(|(key, bytes)| (*key, bytes.clone()))
            .collect();
        for (load_key, bytes) in &loads_snapshot {
            let Some(load_owned) = self
                .find_expr_ref_by_key(*load_key)
                .map(|load| load.clone())
            else {
                continue;
            };
            if let Some(replacement) = self.forward(*load_key, &load_owned, bytes) {
                expression_plans.insert(*load_key, replacement);
            } else if let Some(constructed) =
                self.reconstruct_value_load(*load_key, &load_owned, bytes)
            {
                expression_plans.insert(*load_key, constructed);
                self.folded += 1;
            }
        }

        // 只按 lane 取用的帧读：每条被取用的 lane 只看它自己那几个字节。
        let lane_demands = self.lane_demands();
        for demand in &lane_demands {
            if expression_plans.contains_key(&demand.load_key)
                || expression_plans.contains_key(&demand.extract_key)
            {
                continue;
            }
            let Some(lane) = self.forward_lane(
                &demand.extract,
                &demand.load,
                demand.load_key,
                demand.start,
                demand.width,
                demand.site,
            ) else {
                continue;
            };
            expression_plans.insert(demand.extract_key, lane);
            self.folded += 1;
        }

        // 按字段名取用的帧读。
        for demand in &self.field_demands() {
            if expression_plans.contains_key(&demand.load_key)
                || expression_plans.contains_key(&demand.extract_key)
            {
                continue;
            }
            let Some(value) = self.forward_slice(
                &demand.extract.ty.clone(),
                &demand.extract.evidence.clone(),
                &demand.load,
                demand.load_key,
                demand.start,
                demand.width,
                demand.site,
            ) else {
                continue;
            };
            if !Self::same_category(&value.ty, &demand.extract.ty) {
                continue;
            }
            expression_plans.insert(demand.extract_key, value);
            self.folded += 1;
        }

        // 按字节位移截断取用的帧读。
        for demand in &self.bit_slice_demands() {
            if expression_plans.contains_key(&demand.load_key)
                || expression_plans.contains_key(&demand.extract_key)
            {
                continue;
            }
            let Some(value) = self.forward_slice(
                &demand.extract.ty.clone(),
                &demand.extract.evidence.clone(),
                &demand.load,
                demand.load_key,
                demand.start,
                demand.width,
                demand.site,
            ) else {
                continue;
            };
            if !Self::same_category(&value.ty, &demand.extract.ty) {
                continue;
            }
            expression_plans.insert(demand.extract_key, value);
            self.folded += 1;
        }

        // 一次多寄存器读里只剩一条 lane 还在取：那条收成窄读、取用处换成承载局部。
        #[allow(clippy::type_complexity)]
        let mut narrowed: Vec<(
            (i32, usize),
            SemanticStatement,
            Vec<(usize, SemanticExpression)>,
        )> = Vec::new();
        {
            let mut group_order: Vec<usize> = Vec::new();
            let mut groups: HashMap<usize, Vec<LaneDemand>> = HashMap::new();
            for demand in lane_demands.iter().cloned() {
                if !groups.contains_key(&demand.load_key) {
                    group_order.push(demand.load_key);
                }
                groups.entry(demand.load_key).or_default().push(demand);
            }
            for load_key in group_order {
                let demands = groups.remove(&load_key).unwrap_or_default();
                let Some(pair) = self.find_expr_ref_by_key(load_key).map(|e| e.clone()) else {
                    continue;
                };
                let remaining: Vec<LaneDemand> = demands
                    .iter()
                    .filter(|demand| !expression_plans.contains_key(&demand.extract_key))
                    .cloned()
                    .collect();
                let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: pair_arguments,
                    ..
                } = &pair.kind
                else {
                    continue;
                };
                if expression_plans.contains_key(&load_key)
                    || remaining.is_empty()
                    || remaining.len() == demands.len()
                    || {
                        let mut distinct: Vec<(i32, i32)> = Vec::new();
                        for demand in &remaining {
                            let pair = (demand.start, demand.width);
                            if !distinct.contains(&pair) {
                                distinct.push(pair);
                            }
                        }
                        distinct.len() != 1
                    }
                    || pair_arguments.len() < 1
                    || pair_arguments.len() > 2
                    || self.frame_offset(pair_arguments).is_none()
                {
                    continue;
                }
                let Some(site) = self.sites.get(&load_key).copied() else {
                    continue;
                };
                let Some(holding) = self.statement_at(site).cloned() else {
                    continue;
                };
                let (holder_owned, held_key) = match &holding.kind {
                    SemanticStatementKind::Assign { target, value }
                        if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                    {
                        ((**target).clone(), expr_key(value))
                    }
                    _ => continue,
                };
                let SemanticExpressionKind::Local { id: holder_id, .. } = &holder_owned.kind else {
                    continue;
                };
                let holder_id = *holder_id;
                if held_key != load_key
                    || self.assignment_counts.get(&holder_id).copied().unwrap_or(0) != 1
                {
                    continue;
                }
                let holder_uses = method
                    .blocks
                    .iter()
                    .flat_map(|block| block.statements.iter())
                    .flat_map(all_statement_refs)
                    .filter(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == holder_id)
                    })
                    .count();
                if holder_uses != demands.len() + 1 {
                    continue;
                }
                let mut displacement: i64 = 0;
                if pair_arguments.len() == 2 {
                    match SemanticConstants::try_int64(&pair_arguments[1]) {
                        Some(value) => displacement = value,
                        None => continue,
                    }
                }
                let lane_start = remaining[0].start;
                let lane_width = remaining[0].width;
                if let Some(read) = self.loads.get(&load_key)
                    && lane_start >= 0
                    && (lane_start + lane_width) as usize <= read.len()
                {
                    let slice = &read[lane_start as usize..(lane_start + lane_width) as usize];
                    let all_conflict = slice.iter().all(|item| item.is_conflict());
                    let all_same = !slice.is_empty()
                        && slice.iter().all(|item| !item.is_conflict())
                        && slice.iter().enumerate().all(|(position, item)| {
                            item.value.as_ref().is_some_and(|value| {
                                value.key
                                    == slice[0]
                                        .value
                                        .as_ref()
                                        .map(|first| first.key.clone())
                                        .unwrap_or_default()
                                    && item.index == slice[0].index + position as i32
                            })
                        });
                    if !all_conflict && !all_same {
                        continue;
                    }
                }
                let first_extract = remaining[0].extract.clone();
                let mut lane_holder = holder_owned.clone();
                lane_holder.ty = first_extract.ty.clone();
                let narrow_load = Self::runtime_intrinsic(
                    "load.unknown",
                    vec![
                        pair_arguments[0].clone(),
                        Self::const_i64(
                            displacement + lane_start as i64,
                            Self::int_type(64, Signedness::Signed, &first_extract.evidence),
                            &first_extract.evidence,
                        ),
                    ],
                    first_extract.ty.clone(),
                    &first_extract.evidence,
                    lane_width,
                );
                let narrow = SemanticStatement::new(
                    SemanticStatementKind::Assign {
                        target: Arc::new(lane_holder),
                        value: Arc::new(narrow_load),
                    },
                    holding.evidence.clone(),
                );
                let uses: Vec<(usize, SemanticExpression)> = remaining
                    .iter()
                    .map(|demand| {
                        let mut lane = holder_owned.clone();
                        lane.ty = demand.extract.ty.clone();
                        (demand.extract_key, lane)
                    })
                    .collect();
                narrowed.push((site, narrow, uses));
            }
        }

        // 装箱载荷。
        if !self.forward_only {
            let boxed_snapshot: Vec<(usize, Vec<ByteSource>)> = self
                .boxed
                .iter()
                .map(|(key, bytes)| (*key, bytes.clone()))
                .collect();
            for (box_key, bytes) in &boxed_snapshot {
                let Some(box_expr) = self.find_expr_ref_by_key(*box_key).map(|e| e.clone()) else {
                    continue;
                };
                let klass = self.boxed_klass(&box_expr);
                if let Some(wide) = &klass
                    && self.boxed_size(wide) > bytes.len() as i32
                {
                    continue;
                }
                let site = self.sites.get(box_key).copied();
                let access = klass
                    .as_ref()
                    .map(|boxed| Self::boxed_access(boxed, &box_expr.evidence));
                let boxed_clean = self.boxed_bytes(klass.clone(), bytes);
                let payload = self
                    .payload(&boxed_clean, site, access.as_ref())
                    .or_else(|| {
                        klass.as_ref().and_then(|value_type| {
                            let epoch = self.site_epochs.get(box_key).copied()?;
                            self.heap_value(&boxed_clean, value_type, epoch)
                        })
                    });
                let Some(payload) = payload else {
                    continue;
                };
                let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &box_expr.kind
                else {
                    continue;
                };
                if arguments.len() < 2 {
                    continue;
                }
                let mut new_arguments = (**arguments).to_vec();
                new_arguments[1] = payload;
                expression_plans.insert(
                    *box_key,
                    Self::intrinsic_with_arguments(&box_expr, new_arguments, None),
                );
                self.folded += 1;
            }
        }

        // 假装箱对象上的调用就是值本身上的调用。
        if !self.merged_fake_box {
            let fake_snapshot: Vec<(usize, (Arc<FrameSource>, Vec<ByteSource>))> = self
                .fake_boxes
                .iter()
                .map(|(key, value)| (*key, value.clone()))
                .collect();
            for (fake_key, (klass_source, bytes)) in &fake_snapshot {
                let Some(fake_expr) = self.find_expr_ref_by_key(*fake_key).map(|e| e.clone())
                else {
                    continue;
                };
                let site = self.sites.get(fake_key).copied();
                let payload = self.payload(bytes, site, None).or_else(|| {
                    self.klass_type(&klass_source.value).and_then(|value_type| {
                        let epoch = self.site_epochs.get(fake_key).copied()?;
                        self.heap_value(bytes, &value_type, epoch)
                    })
                });
                let Some(payload) = payload else {
                    continue;
                };
                let Some(boxed) = self.as_boxed_type(&payload, klass_source) else {
                    continue;
                };
                let replaced = match &fake_expr.kind {
                    SemanticExpressionKind::Call { .. } => {
                        Self::call_with(&fake_expr, Some(Some(Arc::new(boxed))), None, None, None)
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                        let mut new_arguments = (**arguments).to_vec();
                        if new_arguments.is_empty() {
                            continue;
                        }
                        new_arguments[0] = boxed;
                        Self::intrinsic_with_arguments(&fake_expr, new_arguments, None)
                    }
                    _ => continue,
                };
                expression_plans.insert(*fake_key, replaced);
                self.folded += 1;
            }
        }

        // 超过 16 字节的按值实参。
        if !self.forward_only {
            let snapshot: Vec<(usize, Vec<(i32, (Vec<ByteSource>, TypeKey))>)> = self
                .by_value_arguments
                .iter()
                .map(|(key, args)| {
                    let mut entries: Vec<(i32, (Vec<ByteSource>, TypeKey))> = args
                        .iter()
                        .map(|(index, value)| (*index, value.clone()))
                        .collect();
                    entries.sort_by_key(|(index, _)| *index);
                    (*key, entries)
                })
                .collect();
            for (call_key, arguments) in &snapshot {
                let Some(call_expr) = self.find_expr_ref_by_key(*call_key).map(|e| e.clone())
                else {
                    continue;
                };
                for (index, (bytes, ty)) in arguments {
                    let site = self.sites.get(call_key).copied();
                    let value = Self::whole_source(bytes)
                        .filter(|whole| {
                            (self.transportable(&whole.value.clone())
                                || self.still_holds(whole, site))
                                && matches!(&whole.value.ty, TypeConstraint::ManagedValue { ty: carried, .. } if TypeKey::same_definition(carried, ty))
                        })
                        .map(|whole| whole.value.clone())
                        .or_else(|| {
                            self.heap_value(
                                bytes,
                                ty,
                                self.site_epochs.get(call_key).copied().unwrap_or(-1),
                            )
                        });
                    let Some(value) = value else {
                        continue;
                    };
                    let basis_owned = expression_plans
                        .get(call_key)
                        .cloned()
                        .unwrap_or_else(|| call_expr.clone());
                    let SemanticExpressionKind::Call {
                        arguments: basis_arguments,
                        ..
                    } = &basis_owned.kind
                    else {
                        continue;
                    };
                    if *index < 0 || *index as usize >= basis_arguments.len() {
                        continue;
                    }
                    let mut new_arguments = (**basis_arguments).to_vec();
                    new_arguments[*index as usize] = value;
                    expression_plans.insert(
                        *call_key,
                        Self::call_with(&basis_owned, None, Some(new_arguments), None, None),
                    );
                    self.folded += 1;
                }
            }
        }

        // 栈传的结构体实参。
        {
            let snapshot: Vec<(usize, Vec<(i32, (Vec<ByteSource>, TypeKey))>)> = self
                .stack_arguments
                .iter()
                .map(|(key, args)| {
                    let mut entries: Vec<(i32, (Vec<ByteSource>, TypeKey))> = args
                        .iter()
                        .map(|(index, value)| (*index, value.clone()))
                        .collect();
                    entries.sort_by_key(|(index, _)| *index);
                    (*key, entries)
                })
                .collect();
            for (call_key, arguments) in &snapshot {
                let Some(call_expr) = self.find_expr_ref_by_key(*call_key).map(|e| e.clone())
                else {
                    continue;
                };
                for (index, (bytes, ty)) in arguments {
                    let site = self.sites.get(call_key).copied();
                    let value = Self::whole_source(bytes)
                        .filter(|whole| {
                            (self.transportable(&whole.value.clone())
                                || self.still_holds(whole, site))
                                && matches!(&whole.value.ty, TypeConstraint::ManagedValue { ty: carried, .. } if TypeKey::same_definition(carried, ty))
                        })
                        .map(|whole| whole.value.clone())
                        .or_else(|| {
                            self.heap_value(
                                bytes,
                                ty,
                                self.site_epochs.get(call_key).copied().unwrap_or(-1),
                            )
                        })
                        .or_else(|| {
                            if bytes.first().is_some_and(|byte| {
                                !byte.is_conflict() && byte.index != 0
                            }) {
                                let access = TypeConstraint::ManagedValue {
                                    ty: ty.clone(),
                                    evidence: call_expr.evidence.clone(),
                                };
                                self.payload(bytes, site, Some(&access)).filter(|field| {
                                    matches!(&field.ty, TypeConstraint::ManagedValue { ty: sliced, .. } if TypeKey::same_definition(sliced, ty))
                                })
                            } else {
                                None
                            }
                        });
                    let Some(value) = value else {
                        continue;
                    };
                    let basis_owned = expression_plans
                        .get(call_key)
                        .cloned()
                        .unwrap_or_else(|| call_expr.clone());
                    let SemanticExpressionKind::Call {
                        arguments: basis_arguments,
                        ..
                    } = &basis_owned.kind
                    else {
                        continue;
                    };
                    if *index < 0 || *index as usize >= basis_arguments.len() {
                        continue;
                    }
                    let mut new_arguments = (**basis_arguments).to_vec();
                    new_arguments[*index as usize] = value;
                    expression_plans.insert(
                        *call_key,
                        Self::call_with(&basis_owned, None, Some(new_arguments), None, None),
                    );
                    self.folded += 1;
                }
            }
        }

        let mut statement_plans: HashMap<(i32, usize), Vec<SemanticStatement>> =
            if self.forward_only {
                HashMap::new()
            } else {
                self.coalesced_copies()
            };
        for (site, narrow, uses) in narrowed {
            if statement_plans.contains_key(&site) {
                continue;
            }
            statement_plans.insert(site, vec![narrow]);
            for (extract_key, lane) in uses {
                expression_plans.insert(extract_key, lane);
                self.folded += 1;
            }
        }

        if !self.forward_only {
            let stores_snapshot: Vec<((i32, usize), StoreShape)> = self
                .stores
                .iter()
                .map(|(position, shape)| (*position, shape.clone()))
                .collect();
            for (position, shape) in &stores_snapshot {
                if statement_plans.contains_key(position) {
                    continue;
                }
                let Some(statement) = self.statement_at(*position).cloned() else {
                    continue;
                };
                if let Some(pieces) = self.split(&statement, shape) {
                    statement_plans.insert(*position, pieces);
                }
            }
        }

        // sret 已经写进一个结构体局部：那就是给它赋值。
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                let position = (block.id, index);
                let SemanticStatementKind::Expression { value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Call {
                    structure_return: Some(buffer),
                    ..
                } = &value.kind
                else {
                    continue;
                };
                let SemanticExpressionKind::Local { .. } = &buffer.kind else {
                    continue;
                };
                let holder = (**buffer).clone();
                let call = (**value).clone();
                let type_ok = match &holder.ty {
                    TypeConstraint::ManagedValue {
                        ty: holder_type, ..
                    } => {
                        matches!(call.ty, TypeConstraint::Unknown { .. })
                            || matches!(&call.ty, TypeConstraint::ManagedValue { ty: returned, .. } if TypeKey::same_definition(returned, holder_type))
                    }
                    _ => {
                        !matches!(call.ty, TypeConstraint::Unknown { .. })
                            && TypeConstraintShape::same(Some(&call.ty), Some(&holder.ty))
                    }
                };
                if !type_ok || statement_plans.contains_key(&position) {
                    continue;
                }
                let new_call =
                    Self::call_with(&call, None, None, Some(None), Some(holder.ty.clone()));
                statement_plans.insert(
                    position,
                    vec![SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(holder),
                            value: Arc::new(new_call),
                        },
                        statement.evidence.clone(),
                    )],
                );
                self.folded += 1;
            }
        }

        // 缓冲区里再没有没换掉的读时摘掉 StructureReturn（只在 forwardOnly）。
        if self.forward_only {
            let snapshot: Vec<((i32, usize), (i64, i32))> = self
                .sret_results
                .iter()
                .map(|(position, value)| (*position, *value))
                .collect();
            for (position, (frame, size)) in &snapshot {
                let Some(statement) = self.statement_at(*position).cloned() else {
                    continue;
                };
                let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                    continue;
                };
                let SemanticExpressionKind::Call {
                    structure_return: Some(_),
                    ..
                } = &value.kind
                else {
                    continue;
                };
                if statement_plans.contains_key(position) {
                    continue;
                }
                let target_is_handed_out = matches!(&target.kind,
                    SemanticExpressionKind::Local { id, .. } if self.handed_out_holders.contains(id));
                if target_is_handed_out {
                    continue;
                }
                let still_read = self.loads.iter().any(|(load_key, _bytes)| {
                    if expression_plans.contains_key(load_key) {
                        return false;
                    }
                    let Some(load) = self.find_expr_ref_by_key(*load_key) else {
                        return false;
                    };
                    let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind
                    else {
                        return false;
                    };
                    match self.frame_offset(arguments) {
                        Some(start) => {
                            start < *frame + *size as i64
                                && *frame < start + Self::load_width(load) as i64
                        }
                        None => false,
                    }
                });
                if still_read {
                    continue;
                }
                let new_call = Self::call_with(value, None, None, Some(None), None);
                statement_plans.insert(
                    *position,
                    vec![SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: target.clone(),
                            value: Arc::new(new_call),
                        },
                        statement.evidence.clone(),
                    )],
                );
                self.folded += 1;
            }
        }

        // 前递用到了调用结果的局部：那条调用落成对它的赋值。
        if !self.return_holders.is_empty() {
            let mut used: HashSet<i32> = HashSet::new();
            for value in expression_plans.values() {
                for node in all_refs(std::iter::once(value)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        used.insert(*id);
                    }
                }
            }
            for pieces in statement_plans.values() {
                for statement in pieces {
                    for node in all_statement_refs(statement) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            used.insert(*id);
                        }
                    }
                }
            }
            let holders_snapshot: Vec<((i32, usize), SemanticExpression)> = self
                .return_holders
                .iter()
                .map(|(position, holder)| (*position, holder.clone()))
                .collect();
            for (position, holder) in &holders_snapshot {
                let SemanticExpressionKind::Local { id: holder_id, .. } = &holder.kind else {
                    continue;
                };
                if !used.contains(holder_id) {
                    continue;
                }
                let Some(statement) = self.statement_at(*position).cloned() else {
                    continue;
                };
                let SemanticStatementKind::Expression { value } = &statement.kind else {
                    continue;
                };
                if !matches!(value.kind, SemanticExpressionKind::Call { .. }) {
                    continue;
                }
                let still_read = self.handed_out_holders.contains(holder_id)
                    || self.loads.iter().any(|(load_key, bytes)| {
                        !expression_plans.contains_key(load_key)
                            && bytes.iter().any(|item| {
                                matches!(&item.value, Some(source) if matches!(&source.value.kind, SemanticExpressionKind::Local { id, .. } if *id == *holder_id))
                            })
                    });
                let new_call = if still_read {
                    (**value).clone()
                } else {
                    Self::call_with(value, None, None, Some(None), None)
                };
                statement_plans.insert(
                    *position,
                    vec![SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(holder.clone()),
                            value: Arc::new(new_call),
                        },
                        statement.evidence.clone(),
                    )],
                );
            }
        }

        // 用到了被调方留下的那颗值：调用之后读一次整段，落成快照局部。
        if !self.snapshots.is_empty() {
            let mut referenced: HashSet<i32> = HashSet::new();
            for value in expression_plans.values() {
                for node in all_refs(std::iter::once(value)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        referenced.insert(*id);
                    }
                }
            }
            for pieces in statement_plans.values() {
                for statement in pieces {
                    for node in all_statement_refs(statement) {
                        if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                            referenced.insert(*id);
                        }
                    }
                }
            }
            let snapshots_snapshot: Vec<((i32, usize), Vec<Snapshot>)> = self
                .snapshots
                .iter()
                .map(|(position, by_frame)| {
                    (
                        *position,
                        by_frame
                            .values()
                            .map(|snapshot| Snapshot {
                                source: snapshot.source.clone(),
                                holder: snapshot.holder.clone(),
                                address: snapshot.address.clone(),
                                size: snapshot.size,
                            })
                            .collect(),
                    )
                })
                .collect();
            for (position, by_frame) in &snapshots_snapshot {
                let taken: Vec<&Snapshot> = by_frame
                    .iter()
                    .filter(|snapshot| {
                        matches!(&snapshot.holder.kind, SemanticExpressionKind::Local { id, .. } if referenced.contains(id))
                    })
                    .collect();
                if taken.is_empty() {
                    continue;
                }
                let statement = self.statement_at(*position).cloned();
                let Some(statement) = statement else {
                    continue;
                };
                let mut pieces = statement_plans
                    .get(position)
                    .cloned()
                    .unwrap_or_else(|| vec![statement.clone()]);
                for snapshot in taken {
                    pieces.push(SemanticStatement::new(
                        SemanticStatementKind::Assign {
                            target: Arc::new(snapshot.holder.clone()),
                            value: Arc::new(self.snapshot_read(snapshot)),
                        },
                        statement.evidence.clone(),
                    ));
                }
                statement_plans.insert(*position, pieces);
            }
        }

        // 用到了留底的局部：在读出那颗值的语句后面赋一次。
        if !self.kept.is_empty() {
            let mut referenced: HashSet<i32> = HashSet::new();
            for value in expression_plans.values() {
                for node in all_refs(std::iter::once(value)) {
                    if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                        referenced.insert(*id);
                    }
                }
            }
            let kept_snapshot: Vec<(usize, SemanticExpression)> = self
                .kept
                .iter()
                .map(|(key, kept)| (*key, kept.clone()))
                .collect();
            for (source_key_value, kept) in &kept_snapshot {
                let SemanticExpressionKind::Local { id: kept_id, .. } = &kept.kind else {
                    continue;
                };
                if !referenced.contains(kept_id) {
                    continue;
                }
                let Some(reader_position) = self.writers.get(source_key_value).copied() else {
                    continue;
                };
                let Some(source) = self.source_by_key(*source_key_value) else {
                    continue;
                };
                let Some(reader) = self.statement_at(reader_position).cloned() else {
                    continue;
                };
                let mut pieces = statement_plans
                    .get(&reader_position)
                    .cloned()
                    .unwrap_or_else(|| vec![reader.clone()]);
                pieces.push(SemanticStatement::new(
                    SemanticStatementKind::Assign {
                        target: Arc::new(kept.clone()),
                        value: Arc::new(source.value.clone()),
                    },
                    reader.evidence.clone(),
                ));
                statement_plans.insert(reader_position, pieces);
            }
        }

        if expression_plans.is_empty() && statement_plans.is_empty() {
            return FrameCopyPropagationResult {
                method: method.clone(),
                folded: 0,
            };
        }

        let mut blocks: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            if !block
                .statements
                .iter()
                .enumerate()
                .any(|(index, _)| statement_plans.contains_key(&(block.id, index)))
            {
                continue;
            }
            let mut statements: Vec<SemanticStatement> = Vec::new();
            for (index, statement) in block.statements.iter().enumerate() {
                match statement_plans.get(&(block.id, index)) {
                    Some(replacement) => statements.extend(replacement.iter().cloned()),
                    None => statements.push(statement.clone()),
                }
            }
            blocks.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    statements,
                    block.exception_successors.clone(),
                ),
            );
        }

        let mut rewritten = if blocks.is_empty() {
            method.clone()
        } else {
            SemanticReachability::keep_reachable(method, &blocks)
        };
        if !expression_plans.is_empty() {
            let plan: Vec<(Arc<SemanticExpression>, Arc<SemanticExpression>)> = expression_plans
                .iter()
                .filter_map(|(key, value)| {
                    self.find_expr_ref_by_key(*key)
                        .map(|original| (Arc::new(original.clone()), Arc::new(value.clone())))
                })
                .collect();
            rewritten = SemanticReachability::replace_by_reference(&rewritten, &plan);
        }

        FrameCopyPropagationResult {
            method: rewritten,
            folded: self.folded,
        }
    }

    /// C# `AsBoxedType`（:3344-3365）。
    fn as_boxed_type(
        &self,
        value: &SemanticExpression,
        klass: &Arc<FrameSource>,
    ) -> Option<SemanticExpression> {
        let token = self.klass_token(&klass.value);
        let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &token.kind else {
            return Some(value.clone());
        };
        let Some((assembly, full_name)) = try_parse_type_usage_name(name) else {
            return Some(value.clone());
        };
        if matches!(
            value.ty,
            TypeConstraint::Enum { .. } | TypeConstraint::ManagedValue { .. }
        ) {
            return Some(value.clone());
        }
        let (namespace, type_name) = match full_name.rfind('.') {
            Some(dot) => (
                full_name[..dot].to_string(),
                full_name[dot + 1..].to_string(),
            ),
            None => (String::new(), full_name.clone()),
        };
        let boxed = TypeKey::new(assembly, namespace, type_name);
        let Some(lookup) = self.lookup else {
            return Some(value.clone());
        };
        let Some(field) =
            lookup.find_instance_field(&boxed, 0, Some(&self.method.method.declaring_type))
        else {
            return Some(value.clone());
        };
        if field.key.name.as_ref() != "value__" {
            return Some(value.clone());
        }
        let TypeConstraint::Integer { .. } = &field.ty else {
            return Some(value.clone());
        };
        let ty = TypeConstraint::Enum {
            ty: boxed,
            underlying: Box::new(field.ty.clone()),
            evidence: value.evidence.clone(),
        };
        if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
            let mut constant = value.clone();
            constant.ty = ty;
            Some(constant)
        } else {
            Some(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(value.clone()),
                },
                ty,
                value.evidence.clone(),
            ))
        }
    }

    /// C# `BoxedBytes`（:3371-3375）。
    fn boxed_bytes(&self, klass: Option<TypeKey>, bytes: &[ByteSource]) -> Vec<ByteSource> {
        let size = klass
            .as_ref()
            .map(|boxed| self.boxed_size(boxed))
            .unwrap_or(0);
        if size > 0 && size <= 16 && (size as usize) <= bytes.len() {
            bytes[..size as usize].to_vec()
        } else {
            bytes.to_vec()
        }
    }

    /// C# `BoxedKlass`（:3386-3387）。
    fn boxed_klass(&self, box_expr: &SemanticExpression) -> Option<TypeKey> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &box_expr.kind else {
            return None;
        };
        arguments.first().and_then(|klass| self.klass_type(klass))
    }

    /// C# `BoxedAccess`（:3405-3421）。
    fn boxed_access(boxed: &TypeKey, evidence: &EvidenceSet) -> TypeConstraint {
        if boxed.namespace.as_ref() == "System" {
            match boxed.name.as_ref() {
                "Single" => {
                    return TypeConstraint::Float {
                        width: 32,
                        evidence: evidence.clone(),
                    };
                }
                "Double" => {
                    return TypeConstraint::Float {
                        width: 64,
                        evidence: evidence.clone(),
                    };
                }
                "Boolean" | "Byte" => {
                    return Self::int_type(8, Signedness::Unsigned, evidence);
                }
                "SByte" => return Self::int_type(8, Signedness::Signed, evidence),
                "Int16" => return Self::int_type(16, Signedness::Signed, evidence),
                "UInt16" | "Char" => {
                    return Self::int_type(16, Signedness::Unsigned, evidence);
                }
                "Int32" => return Self::int_type(32, Signedness::Signed, evidence),
                "UInt32" => return Self::int_type(32, Signedness::Unsigned, evidence),
                "Int64" | "IntPtr" => {
                    return Self::int_type(64, Signedness::Signed, evidence);
                }
                "UInt64" | "UIntPtr" => {
                    return Self::int_type(64, Signedness::Unsigned, evidence);
                }
                _ => {}
            }
        }
        TypeConstraint::ManagedValue {
            ty: boxed.clone(),
            evidence: evidence.clone(),
        }
    }

    /// C# `Payload`（:3436-3482）。
    fn payload(
        &mut self,
        bytes: &[ByteSource],
        site: Option<(i32, usize)>,
        access: Option<&TypeConstraint>,
    ) -> Option<SemanticExpression> {
        if bytes.is_empty() || bytes[0].is_conflict() {
            return None;
        }
        let source = bytes[0].value.clone()?;
        if bytes[0].index != 0 {
            if !source.constant
                && (self.transportable(&source.value.clone()) || self.still_holds(&source, site))
            {
                return self.field_at(
                    &source.value.clone(),
                    bytes[0].index,
                    bytes,
                    &source,
                    access,
                );
            }
            return None;
        }
        if source.width > bytes.len() as i32 {
            if !source.constant
                && (self.transportable(&source.value.clone()) || self.still_holds(&source, site))
                && let Some(leading) =
                    self.field_at(&source.value.clone(), 0, bytes, &source, access)
                && self.field_width(&leading.ty) == bytes.len() as i32
            {
                return Some(leading);
            }
            return None;
        }
        if access.is_some() && source.width < bytes.len() as i32 {
            return None;
        }
        for index in 0..source.width.max(0) as usize {
            let item = &bytes[index.min(bytes.len() - 1)];
            if item.is_conflict()
                || item.index != index as i32
                || !item
                    .value
                    .as_ref()
                    .is_some_and(|value| Arc::ptr_eq(value, &source) || value.key == source.key)
            {
                return None;
            }
        }
        if source.constant
            || self.transportable(&source.value.clone())
            || self.still_holds(&source, site)
        {
            Some(source.value.clone())
        } else {
            None
        }
    }

    /// C# `FieldAt`（:3488-3528）。
    ///
    /// NOTE(port): 给了访问类型时的 `AccessPathResolver.ResolveValueField` 需要
    /// `Arc<dyn IInstanceFieldLookup>`，本处只有 `&dyn` 查找——按精确字段命中
    /// 近似（同 `register_word_field_folding::resolve_value_field_shim` 的既有处理）。
    fn field_at(
        &self,
        value: &SemanticExpression,
        from: i32,
        bytes: &[ByteSource],
        source: &Arc<FrameSource>,
        access: Option<&TypeConstraint>,
    ) -> Option<SemanticExpression> {
        let lookup = self.lookup?;
        let TypeConstraint::ManagedValue { ty: owner, .. } = &value.ty else {
            return None;
        };
        let context = &self.method.method.declaring_type;
        let (field_expr, width): (SemanticExpression, i32) = if access.is_some()
            && let Some(direct) = lookup.find_instance_field(owner, from as i64, Some(context))
            && self.field_width(&direct.ty) == bytes.len() as i32
        {
            (
                SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: direct.key.clone(),
                        receiver: Some(Arc::new(value.clone())),
                        is_static: false,
                    },
                    direct.ty.clone(),
                    value.evidence.clone(),
                ),
                bytes.len() as i32,
            )
        } else if let Some(direct) = lookup.find_instance_field(owner, from as i64, Some(context))
            && ProposalVerifier::width_of(&direct.ty) > 0
            && ProposalVerifier::width_of(&direct.ty) <= bytes.len() as i32
        {
            let direct_width = ProposalVerifier::width_of(&direct.ty);
            (
                SemanticExpression::new(
                    SemanticExpressionKind::Field {
                        key: direct.key.clone(),
                        receiver: Some(Arc::new(value.clone())),
                        is_static: false,
                    },
                    direct.ty.clone(),
                    value.evidence.clone(),
                ),
                direct_width,
            )
        } else {
            return None;
        };
        for index in 0..width.max(0) as usize {
            let item = &bytes[index];
            if item.is_conflict()
                || item.index != from + index as i32
                || !item
                    .value
                    .as_ref()
                    .is_some_and(|value| Arc::ptr_eq(value, source) || value.key == source.key)
            {
                return None;
            }
        }
        Some(field_expr)
    }

    /// C# `FieldWidth`（:3530-3533）。
    fn field_width(&self, ty: &TypeConstraint) -> i32 {
        match ty {
            TypeConstraint::ManagedValue { ty: key, .. } => self.unboxed_size(key).unwrap_or(0),
            _ => ProposalVerifier::width_of(ty),
        }
    }

    /// C# `StillHolds`（:3540-3597）。
    fn still_holds(&mut self, source: &Arc<FrameSource>, site: Option<(i32, usize)>) -> bool {
        let Some(site) = site else {
            return false;
        };
        let SemanticExpressionKind::Local { id: local_id, .. } = &source.value.kind else {
            return false;
        };
        let local_id = *local_id;
        if self.all_predecessors.is_none() || self.is_address_taken_local(local_id) {
            return false;
        }
        let Some(from) = self.writers.get(&source_key(source)).copied() else {
            return false;
        };
        let mut visited: HashSet<i32> = HashSet::new();
        let mut pending: Vec<(i32, i32, bool)> = vec![(site.0, site.1 as i32, false)];
        while let Some((block_id, end, whole)) = pending.pop() {
            if whole && !visited.insert(block_id) {
                continue;
            }
            let Some(block) = self.block_by_id(block_id) else {
                return false;
            };
            let mut reached = false;
            let mut index = end - 1;
            while index >= 0 && !reached {
                if block_id == from.0 && index as usize == from.1 {
                    reached = true;
                } else if Self::statement_mutates_local(&block.statements[index as usize], local_id)
                {
                    return false;
                }
                index -= 1;
            }
            if reached {
                continue;
            }
            let predecessors = self
                .all_predecessors
                .as_ref()
                .and_then(|map| map.get(&block_id))
                .cloned()
                .unwrap_or_default();
            if predecessors.is_empty() {
                return false;
            }
            for predecessor in predecessors {
                let length = self
                    .block_by_id_ref(predecessor)
                    .map(|block| block.statements.len() as i32)
                    .unwrap_or(0);
                pending.push((predecessor, length, true));
            }
        }
        true
    }

    /// C# `StatementMutatesLocal`（:3599-3682）。
    fn statement_mutates_local(statement: &SemanticStatement, local_id: i32) -> bool {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
        {
            return true;
        }
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && !matches!(target.kind, SemanticExpressionKind::Local { .. })
        {
            let mut current: &SemanticExpression = target;
            while let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &current.kind
            {
                current = receiver;
            }
            if let SemanticExpressionKind::Local { id, .. } = &current.kind
                && *id == local_id
                && matches!(current.ty, TypeConstraint::ManagedValue { .. })
            {
                return true;
            }
        } else if let SemanticStatementKind::StoreIntrinsic { arguments, .. } = &statement.kind {
            let address_count = if arguments.len() >= 3
                && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
            {
                2
            } else {
                1
            };
            if arguments.len() >= address_count {
                for address in &arguments[arguments.len() - address_count..] {
                    for node in all_refs(std::iter::once(address)) {
                        if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                            && matches!(node.ty, TypeConstraint::ManagedValue { .. })
                        {
                            return true;
                        }
                    }
                }
            }
        }
        for node in all_statement_refs(statement) {
            match &node.kind {
                SemanticExpressionKind::Call {
                    receiver,
                    arguments,
                    parameter_types,
                    structure_return,
                    ..
                } => {
                    if let Some(receiver_expr) = receiver
                        && matches!(&receiver_expr.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                        && let TypeConstraint::ManagedValue { ty: recv_type, .. } =
                            &receiver_expr.ty
                        && !Self::is_cli_primitive(recv_type)
                    {
                        return true;
                    }
                    if let Some(sret) = structure_return
                        && matches!(&sret.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    {
                        return true;
                    }
                    if !parameter_types.is_empty() {
                        for i in 0..arguments.len().min(parameter_types.len()) {
                            if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                && all_refs(std::iter::once(&arguments[i])).iter().any(|item| {
                                    matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                                })
                            {
                                return true;
                            }
                        }
                    }
                }
                SemanticExpressionKind::NewObject {
                    arguments,
                    parameter_types,
                    ..
                } => {
                    if !parameter_types.is_empty() {
                        for i in 0..arguments.len().min(parameter_types.len()) {
                            if matches!(parameter_types[i], TypeConstraint::ManagedByRef { .. })
                                && all_refs(std::iter::once(&arguments[i])).iter().any(|item| {
                                    matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                                })
                            {
                                return true;
                            }
                        }
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    structure_return,
                    ..
                } if matches!(name.as_ref(), "call.memcpy" | "call.memmove" | "call.memset")
                    && !arguments.is_empty() =>
                {
                    if all_refs(std::iter::once(&arguments[0])).iter().any(|item| {
                        matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id)
                    }) {
                        return true;
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    structure_return: Some(sret),
                    ..
                } if matches!(&sret.kind, SemanticExpressionKind::Local { id, .. } if *id == local_id) =>
                {
                    return true;
                }
                _ => {}
            }
        }
        false
    }

    /// C# `SnapshotRead`（:3706-3726）。
    fn snapshot_read(&self, snapshot: &Snapshot) -> SemanticExpression {
        let mut address = snapshot.address.clone();
        if let SemanticExpressionKind::Local { id, .. } = &address.kind
            && self.assignment_counts.get(id).copied().unwrap_or(0) == 1
            && let Some(defined) = self.definitions.get(id)
        {
            address = (**defined).clone();
        }
        let parts: Vec<SemanticExpression> = match &address.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add")
                && SemanticConstants::try_int64(right).is_some() =>
            {
                vec![(**left).clone(), (**right).clone()]
            }
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "+" | "add")
                && SemanticConstants::try_int64(left).is_some() =>
            {
                vec![(**right).clone(), (**left).clone()]
            }
            _ => {
                vec![
                    snapshot.address.clone(),
                    Self::const_i64(
                        0,
                        Self::int_type(64, Signedness::Signed, &snapshot.holder.evidence),
                        &snapshot.holder.evidence,
                    ),
                ]
            }
        };
        Self::runtime_intrinsic(
            "load.unknown",
            parts,
            snapshot.holder.ty.clone(),
            &snapshot.holder.evidence,
            snapshot.size,
        )
    }

    /// C# `IsPureScalarFloatSpill`（:3730-3759）。
    fn is_pure_scalar_float_spill(&self, value: &SemanticExpression) -> bool {
        let mut current: SemanticExpression = value.clone();
        for _depth in 0..8 {
            if WideAccessEvidence::read(&current.evidence).is_some() {
                return false;
            }
            match &current.kind {
                SemanticExpressionKind::Local { id, .. } if self.definitions.contains_key(id) => {
                    let id = *id;
                    current = (**self.definitions.get(&id).unwrap()).clone();
                    continue;
                }
                SemanticExpressionKind::Field { .. }
                | SemanticExpressionKind::ArrayElement { .. } => return false,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if matches!(
                        name.as_ref(),
                        "load.unknown"
                            | "load.compound"
                            | "insert.compound_part"
                            | "arm64.lane_splat"
                            | "arm64.dup"
                    ) =>
                {
                    return false;
                }
                SemanticExpressionKind::Parameter { .. }
                | SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Binary { .. }
                | SemanticExpressionKind::Unary { .. }
                | SemanticExpressionKind::Call { .. } => {
                    return matches!(current.ty, TypeConstraint::Float { width: 32 | 64, .. });
                }
                _ => return false,
            }
        }
        false
    }

    /// C# `HasNoUpperLaneConsumer`（:3761-3781）。
    fn has_no_upper_lane_consumer(&mut self, load: &SemanticExpression) -> bool {
        if matches!(load.ty, TypeConstraint::ManagedValue { .. }) {
            return false;
        }
        if let Some(site) = self.sites.get(&expr_key(load)).copied()
            && let Some(statement) = self.statement_at(site)
            && let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. })
        {
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                unreachable!()
            };
            if matches!(target.ty, TypeConstraint::ManagedValue { .. }) {
                return false;
            }
            if self.upper_lane_locals.is_none() {
                self.upper_lane_locals = Some(self.collect_upper_lane_locals());
            }
            return !self
                .upper_lane_locals
                .as_ref()
                .is_some_and(|set| set.contains(target_id));
        }
        matches!(load.ty, TypeConstraint::Float { width: 32 | 64, .. })
    }

    /// C# `CollectUpperLaneLocals`（:3783-3814）。
    fn collect_upper_lane_locals(&self) -> HashSet<i32> {
        let method = self.method;
        let mut upper: HashSet<i32> = HashSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::StoreIntrinsic {
                    arguments,
                    access_width,
                    ..
                } = &statement.kind
                    && *access_width > 8
                {
                    for argument in arguments.iter() {
                        if let SemanticExpressionKind::Local { id, .. } = &argument.kind {
                            upper.insert(*id);
                        }
                    }
                }
                for expression in all_statement_refs(statement) {
                    match &expression.kind {
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "load.compound_part"
                            && arguments.len() == 2
                            && matches!(
                                &arguments[0].kind,
                                SemanticExpressionKind::Local { id: _, .. }
                            ) =>
                        {
                            let lane = SemanticConstants::try_int64(&arguments[1]);
                            if lane != Some(0)
                                && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                            {
                                upper.insert(*id);
                            }
                        }
                        SemanticExpressionKind::RuntimeIntrinsic {
                            name, arguments, ..
                        } if name.as_ref() == "insert.compound_part"
                            && !arguments.is_empty()
                            && matches!(
                                &arguments[0].kind,
                                SemanticExpressionKind::Local { id: _, .. }
                            ) =>
                        {
                            if let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind {
                                upper.insert(*id);
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        upper
    }

    /// C# `IsReadSource`（:4438-4439）。集合以 `source_key` 缓存（`read_source_set`）。
    fn is_read_source(&mut self, source: &Arc<FrameSource>) -> bool {
        if self.read_source_set.is_none() {
            self.read_source_set = Some(self.read_sources.values().map(source_key).collect());
        }
        self.read_source_set
            .as_ref()
            .is_some_and(|set| set.contains(&source_key(source)))
    }

    /// C# `CopiedOnly`（:4566-4579）。
    fn copied_only(&mut self, load_key: usize, load: &SemanticExpression) -> bool {
        let Some(site) = self.sites.get(&load_key).copied() else {
            return false;
        };
        let Some(statement) = self.statement_at(site).cloned() else {
            return false;
        };
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. } => self
                .stores
                .get(&site)
                .is_some_and(|shape| shape.values.iter().any(|value| value == load)),
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && expr_key(value) == load_key =>
            {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    return false;
                };
                let id = *id;
                self.held_only_to_be_stored(id, 0)
            }
            _ => false,
        }
    }

    /// C# `Forward`（:3817-4076）。
    fn forward(
        &mut self,
        load_key: usize,
        load: &SemanticExpression,
        bytes: &[ByteSource],
    ) -> Option<SemanticExpression> {
        if bytes.is_empty() || bytes.iter().any(|item| item.is_conflict()) {
            return None;
        }
        let first = bytes[0].value.clone()?;
        if self.at_origin.contains(&load_key) {
            return None;
        }
        let site = self.sites.get(&load_key).copied();
        let whole_from_first = bytes.iter().enumerate().all(|(position, item)| {
            item.value
                .as_ref()
                .is_some_and(|value| Arc::ptr_eq(value, &first) || value.key == first.key)
                && item.index == position as i32
        });
        let load_name = match &load.kind {
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.clone(),
            _ => return None,
        };

        if whole_from_first
            && first.width as usize == bytes.len()
            && !first.constant
            && Self::same_category(&first.value.ty, &load.ty)
            && (self.transportable(&first.value.clone()) || self.still_holds(&first, site))
        {
            let natural = self.natural_width(&first.value);
            let natural_ok = natural == 0
                || natural == bytes.len() as i32
                || (natural > bytes.len() as i32
                    && self.loaded_width(&first.value) == bytes.len() as i32)
                || (bytes.len() == 16
                    && load_name.as_ref() == "load.compound"
                    && matches!(first.value.ty, TypeConstraint::Float { width: 32 | 64, .. })
                    && self.is_pure_scalar_float_spill(&first.value)
                    && self.has_no_upper_lane_consumer(load));
            if natural_ok {
                self.folded += 1;
                return Some(first.value.clone());
            }
        }

        // 那颗值只剩帧上这一份：读出它的语句后留一个只赋值一次的局部。
        if whole_from_first
            && first.width as usize == bytes.len()
            && !first.constant
            && let SemanticExpressionKind::Local { id: carrier_id, .. } = &first.value.kind
        {
            let carrier_id = *carrier_id;
            let carrier = first.value.clone();
            let is_read = self
                .read_sources
                .values()
                .any(|read| Arc::ptr_eq(read, &first));
            let reader = self.writers.get(&source_key(&first)).copied();
            let reader_is_carrier = reader.is_some_and(|position| {
                self.statement_at(position).is_some_and(|statement| {
                    matches!(&statement.kind, SemanticStatementKind::Assign { target, .. }
                        if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == carrier_id))
                })
            });
            if !self.transportable(&carrier)
                && is_read
                && reader_is_carrier
                && Self::same_category(&carrier.ty, &load.ty)
            {
                let key = source_key(&first);
                if !self.kept.contains_key(&key) {
                    let kept_id = self.next_local;
                    let kept = SemanticExpression::local(
                        kept_id,
                        None,
                        carrier.ty.clone(),
                        carrier.evidence.clone(),
                    );
                    self.next_local += 1;
                    self.assignment_counts.insert(kept_id, 1);
                    self.kept.insert(key, kept);
                }
                let kept = self.kept.get(&key).cloned().unwrap();
                self.folded += 1;
                return Some(kept);
            }
        }

        if bytes.iter().any(|item| {
            item.value
                .as_ref()
                .is_some_and(|value| self.is_read_source(value))
        }) && self.copied_only(load_key, load)
        {
            return None;
        }

        if let Some((base, displacement)) = self.origins.get(&load_key).cloned()
            && self.stable_address(&base)
            && bytes.iter().all(|item| {
                item.value
                    .as_ref()
                    .is_some_and(|value| self.is_read_source(value))
            })
        {
            self.folded += 1;
            let moved = Self::intrinsic_with_arguments(
                load,
                vec![
                    base,
                    Self::const_i64(
                        displacement,
                        Self::int_type(64, Signedness::Signed, &load.evidence),
                        &load.evidence,
                    ),
                ],
                None,
            );
            return Some(moved);
        }

        // 结构体值中间的一段恰好是一个字段。
        let contiguous_from_first = bytes.iter().enumerate().all(|(position, item)| {
            item.value
                .as_ref()
                .is_some_and(|value| Arc::ptr_eq(value, &first) || value.key == first.key)
                && item.index == bytes[0].index + position as i32
        });
        if !first.constant
            && matches!(first.value.ty, TypeConstraint::ManagedValue { .. })
            && (bytes[0].index != 0 || bytes.len() as i32 != first.width)
            && contiguous_from_first
            && (self.transportable(&first.value.clone()) || self.still_holds(&first, site))
        {
            if let Some(piece) = self.field_piece(
                &first.value,
                bytes[0].index,
                bytes.len() as i32,
                &load.evidence,
            ) && Self::same_category(&piece.ty, &load.ty)
            {
                self.folded += 1;
                return Some(piece);
            }
            if load_name.as_ref() == "load.compound"
                && bytes.len() >= 8
                && (bytes.len() as i32) < first.width
                && !Self::layout_varies_with_shared(&first.value)
                && matches!(first.value.kind, SemanticExpressionKind::Local { .. })
                && self.transportable(&first.value.clone())
            {
                let local_id = match &first.value.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                if !self.is_mutated_value_local(local_id) {
                    self.folded += 1;
                    return Some(Self::intrinsic_with_arguments(
                        load,
                        vec![
                            first.value.clone(),
                            Self::const_i64(
                                bytes[0].index as i64,
                                Self::int_type(64, Signedness::Signed, &load.evidence),
                                &load.evidence,
                            ),
                        ],
                        None,
                    ));
                }
            }
        }

        // 一次宽读里的一条 lane。
        if !first.constant
            && bytes.len() > 0
            && bytes[0].index % bytes.len() as i32 == 0
            && matches!(bytes.len(), 4 | 8)
            && first.width > bytes.len() as i32
            && contiguous_from_first
            && let SemanticExpressionKind::Local { id: wide_id, .. } = &first.value.kind
        {
            let wide_id = *wide_id;
            let wide_is_load = self.definitions.get(&wide_id).is_some_and(|defined| {
                matches!(&defined.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if matches!(name.as_ref(), "load.compound" | "load.unknown"))
            });
            if self.assignment_counts.get(&wide_id).copied().unwrap_or(0) == 1
                && wide_is_load
                && self.transportable(&first.value.clone())
            {
                self.folded += 1;
                let lane_ty = if matches!(load.ty, TypeConstraint::Unknown { .. }) {
                    Self::int_type(bytes.len() as i32 * 8, Signedness::Unknown, &load.evidence)
                } else {
                    load.ty.clone()
                };
                return Some(Self::runtime_intrinsic(
                    "load.compound_part",
                    vec![
                        first.value.clone(),
                        Self::const_i64(
                            (bytes[0].index / bytes.len() as i32) as i64,
                            Self::int_type(32, Signedness::Signed, &load.evidence),
                            &load.evidence,
                        ),
                    ],
                    lane_ty,
                    &load.evidence,
                    0,
                ));
            }
        }

        if let Some(stored) = self.stored_value_read_back(load_key, load, bytes) {
            self.folded += 1;
            return Some(stored);
        }

        // 一颗基元标量按字节切片读回。
        if !first.constant
            && load_name.as_ref() == "load.unknown"
            && !matches!(load.ty, TypeConstraint::Float { .. })
            && matches!(bytes.len(), 1 | 2 | 4)
            && (bytes.len() as i32) < first.width
            && bytes[0].index >= 0
            && bytes[0].index + bytes.len() as i32 <= first.width
            && contiguous_from_first
            && (self.transportable(&first.value.clone()) || self.still_holds(&first, site))
            && (matches!(first.value.ty, TypeConstraint::Float { width: 32 | 64, .. })
                || matches!(&first.value.ty, TypeConstraint::Integer { width, .. } if *width >= 16))
        {
            let bit_carrier: SemanticExpression = match &first.value.ty {
                TypeConstraint::Float { width: 32, .. } => SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("bit_cast"),
                        operand: Arc::new(first.value.clone()),
                    },
                    Self::int_type(32, Signedness::Signed, &load.evidence),
                    load.evidence.clone(),
                ),
                TypeConstraint::Float { width: 64, .. } => SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("bit_cast"),
                        operand: Arc::new(first.value.clone()),
                    },
                    Self::int_type(64, Signedness::Signed, &load.evidence),
                    load.evidence.clone(),
                ),
                _ => first.value.clone(),
            };
            let bit_shift = bytes[0].index * 8;
            let shifted = if bit_shift == 0 {
                bit_carrier.clone()
            } else {
                SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from(">>u"),
                        left: Arc::new(bit_carrier.clone()),
                        right: Arc::new(Self::const_i64(
                            bit_shift as i64,
                            Self::int_type(32, Signedness::Signed, &load.evidence),
                            &load.evidence,
                        )),
                    },
                    bit_carrier.ty.clone(),
                    load.evidence.clone(),
                )
            };
            let slice_type =
                Self::int_type(bytes.len() as i32 * 8, Signedness::Unsigned, &load.evidence);
            let sliced = SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: Arc::new(shifted),
                },
                slice_type,
                load.evidence.clone(),
            );
            self.folded += 1;
            return Some(sliced);
        }

        // 16 字节全零。
        if bytes.len() > 8
            && bytes.iter().all(|item| {
                item.value.as_ref().is_some_and(|value| {
                    value.constant
                        && ((value.bits.wrapping_shr(item.index.max(0) as u32 * 8)) & 0xFF) == 0
                })
            })
        {
            self.folded += 1;
            return Some(Self::const_i64(
                0,
                Self::int_type(bytes.len() as i32 * 8, Signedness::Unknown, &load.evidence),
                &load.evidence,
            ));
        }

        if bytes
            .iter()
            .all(|item| item.value.as_ref().is_some_and(|value| value.constant))
            && bytes.len() <= 8
        {
            let mut bits: u64 = 0;
            for (position, item) in bytes.iter().enumerate() {
                let source = item.value.as_ref().unwrap();
                let octet = source.bits.wrapping_shr(item.index.max(0) as u32 * 8) & 0xFF;
                bits |= octet << (position * 8);
            }
            self.folded += 1;
            return Some(Self::constant_of(
                bits,
                bytes.len() as i32,
                &load.ty,
                &load.evidence,
            ));
        }

        if matches!(load_name.as_ref(), "load.compound" | "load.unknown")
            && matches!(bytes.len(), 4 | 8 | 16)
            && let Some(coalesced) = self.coalesce_contiguous_loads(load_key, load, bytes)
        {
            self.folded += 1;
            return Some(coalesced);
        }

        if load_name.as_ref() == "load.unknown"
            && matches!(bytes.len(), 2 | 4 | 8)
            && matches!(
                load.ty,
                TypeConstraint::Unknown { .. } | TypeConstraint::Integer { .. }
            )
            && !self.feeds_raw_store_or_struct(load_key, load)
            && let Some(composed) = self.compose_integer_pieces(load_key, load, bytes)
        {
            self.folded += 1;
            return Some(composed);
        }

        None
    }

    /// C# `CoalesceContiguousLoads`（:4082-4211）。
    fn coalesce_contiguous_loads(
        &mut self,
        load_key: usize,
        load: &SemanticExpression,
        bytes: &[ByteSource],
    ) -> Option<SemanticExpression> {
        let runs = self.runs(bytes);
        if runs.len() < 2 {
            return None;
        }
        let site_position = self.sites.get(&load_key).copied()?;
        let block = self.block_by_id_ref(site_position.0)?.clone();
        let mut base_address: Option<AddressForm> = None;
        let mut first_chunk_load: Option<SemanticExpression> = None;
        let mut first_load_index: i32 = -1;
        let mut earliest_index = site_position.1 as i32;

        for run in &runs {
            if run.source.constant
                || self.is_read_source(&run.source)
                || run.source_start != 0
                || run.length != run.source.width
                || !matches!(run.length, 1 | 2 | 4 | 8)
            {
                return None;
            }
            let (chunk_load, load_index) =
                Self::try_find_same_block_load(&block, site_position.1, &run.source.value)?;
            let (chunk_width, chunk_argument_count, chunk_arguments) = match &chunk_load.kind {
                SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } => {
                    let width = if *access_width > 0 {
                        *access_width
                    } else if name.as_ref() == "load.compound" {
                        16
                    } else {
                        0
                    };
                    (width, arguments.len(), (**arguments).to_vec())
                }
                _ => return None,
            };
            if chunk_width != run.length || !(1..=2).contains(&chunk_argument_count) {
                return None;
            }
            let mut address = AddressForm::zero();
            for argument in &chunk_arguments {
                address = address.plus(&AddressForm::of(
                    &Arc::new(argument.clone()),
                    &self.definitions,
                ));
            }
            if address.is_frame() || address.is_constant() {
                return None;
            }
            match &base_address {
                None => {
                    if run.start != 0 {
                        return None;
                    }
                    base_address = Some(address);
                    first_chunk_load = Some(chunk_load);
                    first_load_index = load_index as i32;
                }
                Some(base) => {
                    if address.try_distance(base) != Some(run.start as i64) {
                        return None;
                    }
                }
            }
            if (load_index as i32) < earliest_index {
                earliest_index = load_index as i32;
            }
        }

        let first_chunk_load = first_chunk_load?;
        if first_load_index < 0 {
            return None;
        }
        let chunk_arguments = match &first_chunk_load.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => arguments.clone(),
            _ => return None,
        };
        let mut address_locals: HashSet<i32> = HashSet::new();
        for argument in chunk_arguments.iter() {
            for node in all_refs(std::iter::once(argument)) {
                if let SemanticExpressionKind::Local { id, .. } = &node.kind {
                    address_locals.insert(*id);
                }
            }
        }

        for index in earliest_index.max(0) as usize..site_position.1 {
            let statement = &block.statements[index];
            match &statement.kind {
                SemanticStatementKind::StoreIntrinsic { arguments, .. } => {
                    let address_count = if arguments.len() >= 3
                        && SemanticConstants::try_int64(&arguments[arguments.len() - 1]).is_some()
                    {
                        2
                    } else {
                        1
                    };
                    if arguments.len() <= address_count
                        || self
                            .frame_offset(&arguments[arguments.len() - address_count..])
                            .is_none()
                    {
                        return None;
                    }
                }
                SemanticStatementKind::Assign { target, .. }
                    if matches!(target.kind, SemanticExpressionKind::Local { .. }) =>
                {
                    if (index as i32) > first_load_index
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                        && address_locals.contains(id)
                    {
                        return None;
                    }
                }
                _ => return None,
            }
            for node in all_statement_refs(statement) {
                match &node.kind {
                    SemanticExpressionKind::Call { .. } => return None,
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                        if name.starts_with("call.") =>
                    {
                        return None;
                    }
                    _ => {}
                }
            }
        }

        Some(Self::intrinsic_with_arguments(
            load,
            (*chunk_arguments).to_vec(),
            Some(bytes.len() as i32),
        ))
    }

    /// C# `TryFindSameBlockLoad`（:4213-4257）。
    ///
    /// NOTE(port): 直读臂的 `ReferenceEquals(node, direct)` 按结构相等做——Rust 里
    /// 来源值是克隆进 `Arc<FrameSource>` 的，与方法存储中的原节点不是同一分配。
    fn try_find_same_block_load(
        block: &SemanticBlock,
        before_index: usize,
        value: &SemanticExpression,
    ) -> Option<(SemanticExpression, usize)> {
        if before_index == 0 {
            return None;
        }
        if let SemanticExpressionKind::Local { id: local_id, .. } = &value.kind {
            for index in (0..before_index).rev() {
                if let SemanticStatementKind::Assign { target, value: rhs } =
                    &block.statements[index].kind
                    && matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if *id == *local_id)
                {
                    if matches!(&rhs.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                            if matches!(name.as_ref(), "load.unknown" | "load.compound"))
                    {
                        return Some(((**rhs).clone(), index));
                    }
                    return None;
                }
            }
            return None;
        }
        if matches!(&value.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), "load.unknown" | "load.compound"))
        {
            for index in (0..before_index).rev() {
                if all_statement_refs(&block.statements[index])
                    .iter()
                    .any(|node| *node == value)
                {
                    return Some((value.clone(), index));
                }
            }
        }
        None
    }

    /// C# `ComposeIntegerPieces`（:4260-4364）。
    fn compose_integer_pieces(
        &mut self,
        load_key: usize,
        load: &SemanticExpression,
        bytes: &[ByteSource],
    ) -> Option<SemanticExpression> {
        let runs = self.runs(bytes);
        if runs.len() < 2 {
            return None;
        }
        let evidence = load.evidence.clone();
        let target_bits = bytes.len() as i32 * 8;
        let arithmetic_type =
            Self::int_type((32).max(target_bits), Signedness::Unsigned, &evidence);
        let shift_count_type = Self::int_type(32, Signedness::Signed, &evidence);
        let site = self.sites.get(&load_key).copied();
        let mut terms: Vec<SemanticExpression> = Vec::new();
        let mut has_non_constant = false;

        for run in &runs {
            if run.source.constant {
                if run.length > 8 {
                    return None;
                }
                let mask: u64 = if run.length == 8 {
                    u64::MAX
                } else {
                    (1u64 << (run.length * 8)) - 1
                };
                let bits = run
                    .source
                    .bits
                    .wrapping_shr(run.source_start.max(0) as u32 * 8)
                    & mask;
                if bits == 0 {
                    continue;
                }
                let shifted = bits << (run.start.max(0) as u32 * 8);
                terms.push(Self::const_i64(
                    shifted as i64,
                    arithmetic_type.clone(),
                    &evidence,
                ));
                continue;
            }
            if self.is_read_source(&run.source)
                || run.source_start != 0
                || run.length != run.source.width
                || !matches!(run.length, 1 | 2 | 4)
                || !matches!(
                    &run.source.value.ty,
                    TypeConstraint::Unknown { .. }
                        | TypeConstraint::Integer { .. }
                        | TypeConstraint::Enum { .. }
                )
                || !(self.transportable(&run.source.value.clone())
                    || self.still_holds(&run.source, site)
                    || self.same_block_outside_unclobbered(&run.source, site))
            {
                return None;
            }
            has_non_constant = true;
            let piece_bits = run.length * 8;
            let piece_unsigned = Self::int_type(piece_bits, Signedness::Unsigned, &evidence);
            let mut piece = match &run.source.value.ty {
                TypeConstraint::Integer {
                    width,
                    signedness: Signedness::Unsigned,
                    ..
                } if *width == piece_bits => run.source.value.clone(),
                _ => SemanticExpression::new(
                    SemanticExpressionKind::Unary {
                        operator: Arc::from("int_convert"),
                        operand: Arc::new(run.source.value.clone()),
                    },
                    piece_unsigned,
                    evidence.clone(),
                ),
            };
            let shift = run.start * 8;
            if shift == 0 {
                if let TypeConstraint::Integer { width, .. } = &arithmetic_type
                    && *width > piece_bits
                {
                    piece = SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: Arc::from("zero_extend"),
                            operand: Arc::new(piece),
                        },
                        arithmetic_type.clone(),
                        evidence.clone(),
                    );
                }
                terms.push(piece);
            } else {
                let left = if matches!(&arithmetic_type, TypeConstraint::Integer { width: 64, .. })
                    && piece_bits == 32
                    && shift < 32
                {
                    SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: Arc::from("zero_extend"),
                            operand: Arc::new(piece),
                        },
                        arithmetic_type.clone(),
                        evidence.clone(),
                    )
                } else {
                    piece
                };
                terms.push(SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("<<"),
                        left: Arc::new(left),
                        right: Arc::new(Self::const_i64(
                            shift as i64,
                            shift_count_type.clone(),
                            &evidence,
                        )),
                    },
                    arithmetic_type.clone(),
                    evidence.clone(),
                ));
            }
        }

        if !has_non_constant || terms.is_empty() {
            return None;
        }
        let mut combined = terms.remove(0);
        for term in terms {
            combined = SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("|"),
                    left: Arc::new(combined),
                    right: Arc::new(term),
                },
                arithmetic_type.clone(),
                evidence.clone(),
            );
        }
        if bytes.len() == 2 {
            return Some(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: Arc::new(combined),
                },
                Self::int_type(16, Signedness::Unsigned, &evidence),
                evidence,
            ));
        }
        if bytes.len() == 8
            && !matches!(
                &load.ty,
                TypeConstraint::Integer {
                    signedness: Signedness::Unsigned,
                    ..
                }
            )
        {
            return Some(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("cast"),
                    operand: Arc::new(combined),
                },
                Self::int_type(64, Signedness::Signed, &evidence),
                evidence,
            ));
        }
        Some(combined)
    }

    /// C# `SameBlockOutsideUnclobbered`（:4370-4433）。
    fn same_block_outside_unclobbered(
        &mut self,
        source: &Arc<FrameSource>,
        site: Option<(i32, usize)>,
    ) -> bool {
        let Some(site) = site else {
            return false;
        };
        let Some(from) = self.writers.get(&source_key(source)).copied() else {
            return false;
        };
        if from.0 != site.0 || from.1 >= site.1 {
            return false;
        }
        let mut read_locals: HashSet<i32> = HashSet::new();
        let mut read_params: HashSet<i32> = HashSet::new();
        for node in all_refs(std::iter::once(&source.value)) {
            match &node.kind {
                SemanticExpressionKind::Call {
                    inlined_accessor, ..
                } if matches!(inlined_accessor, InlinedAccessorKind::None) => return false,
                SemanticExpressionKind::NewObject { .. }
                    if !matches!(node.ty, TypeConstraint::ManagedValue { .. }) =>
                {
                    return false;
                }
                SemanticExpressionKind::NewArray { .. } => return false,
                SemanticExpressionKind::Await { .. } => return false,
                SemanticExpressionKind::Lambda { .. } => return false,
                SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                    if name.starts_with("call.") =>
                {
                    return false;
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && self.frame_offset(arguments).is_some() =>
                {
                    return false;
                }
                SemanticExpressionKind::Local { id, .. } => {
                    read_locals.insert(*id);
                }
                SemanticExpressionKind::Parameter { index, .. } => {
                    read_params.insert(*index);
                }
                _ => {}
            }
        }
        let Some(block) = self.block_by_id_ref(from.0).cloned() else {
            return false;
        };
        let regions = StorageRegions::new(self.definitions.clone(), None, StorageRegion::ANY);
        for index in (from.1 + 1)..site.1 {
            let between = &block.statements[index];
            if let SemanticStatementKind::Assign { target, .. } = &between.kind {
                match &target.kind {
                    SemanticExpressionKind::Local { id, .. } if read_locals.contains(id) => {
                        return false;
                    }
                    SemanticExpressionKind::Parameter {
                        index: parameter, ..
                    } if read_params.contains(parameter) => {
                        return false;
                    }
                    _ => {}
                }
            }
            let written = regions.written(between);
            if StorageRegions::may_overlap(written, StorageRegion::OUTSIDE) {
                return false;
            }
        }
        true
    }

    /// C# `Runs`（:5325-5357）+ `Segment` 记录（:5319）。
    fn runs(&mut self, bytes: &[ByteSource]) -> Vec<FrameSegment> {
        let mut runs: Vec<FrameSegment> = Vec::new();
        let mut start = 0usize;
        while start < bytes.len() {
            let Some(source) = bytes[start].value.clone() else {
                break;
            };
            let mut end = start + 1;
            while end < bytes.len()
                && bytes[end]
                    .value
                    .as_ref()
                    .is_some_and(|value| Arc::ptr_eq(value, &source) || value.key == source.key)
                && bytes[end].index == bytes[start].index + (end - start) as i32
            {
                end += 1;
            }
            let whole = if source.constant {
                if bytes[start].index == 0 && (end - start) as i32 == source.width {
                    Some(source.value.clone())
                } else {
                    Self::constant_part(&source, bytes[start].index, (end - start) as i32)
                }
            } else if bytes[start].index == 0
                && (end - start) as i32 == source.width
                && self.transportable(&source.value.clone())
            {
                Some(source.value.clone())
            } else {
                None
            };
            runs.push(FrameSegment {
                start: start as i32,
                length: (end - start) as i32,
                source,
                source_start: bytes[start].index,
                whole,
            });
            start = end;
        }
        runs
    }

    /// C# `ConstantPart`（:5360-5374）。
    fn constant_part(
        source: &Arc<FrameSource>,
        from: i32,
        length: i32,
    ) -> Option<SemanticExpression> {
        if length > 8 {
            return if source.bits == 0 {
                Some(SemanticExpression::constant(
                    ConstValue::I64(0),
                    Self::int_type(length * 8, Signedness::Unknown, &source.value.evidence),
                    source.value.evidence.clone(),
                ))
            } else {
                None
            };
        }
        let mask = if length >= 8 {
            u64::MAX
        } else {
            (1u64 << (length.max(0) as u32 * 8)) - 1
        };
        let bits = source.bits.wrapping_shr(from.max(0) as u32 * 8) & mask;
        Some(SemanticExpression::constant(
            ConstValue::I64(bits as i64),
            Self::int_type(length * 8, Signedness::Unknown, &source.value.evidence),
            source.value.evidence.clone(),
        ))
    }
}

impl<'a> Analysis<'a> {
    /// C# `LocalUses`（:4444-4485）：每颗局部的每一处出现（赋值目标本身不算）。
    /// 父表达式以克隆存进 `local_uses` 字段；这里只回取某一局部那一份。
    fn local_uses_for(&mut self, local: i32) -> Vec<((i32, usize), Option<SemanticExpression>)> {
        if self.local_uses.is_none() {
            let method = self.method;
            let mut uses: HashMap<i32, Vec<((i32, usize), Option<SemanticExpression>)>> =
                HashMap::new();
            fn walk(
                site: (i32, usize),
                expression: &SemanticExpression,
                parent: Option<&SemanticExpression>,
                uses: &mut HashMap<i32, Vec<((i32, usize), Option<SemanticExpression>)>>,
            ) {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    uses.entry(*id)
                        .or_default()
                        .push((site, parent.map(|parent| parent.clone())));
                    return;
                }
                for child in children_refs(expression) {
                    walk(site, child, Some(expression), uses);
                }
            }
            for block in &method.blocks {
                for (index, statement) in block.statements.iter().enumerate() {
                    let site = (block.id, index);
                    let skip_target = matches!(&statement.kind,
                        SemanticStatementKind::Assign { target, .. }
                            if matches!(target.kind, SemanticExpressionKind::Local { .. }));
                    for (root_index, root) in roots_refs(statement).iter().enumerate() {
                        if skip_target && root_index == 0 {
                            continue;
                        }
                        walk(site, root, None, &mut uses);
                    }
                }
            }
            self.local_uses = Some(uses);
        }
        self.local_uses
            .as_ref()
            .and_then(|uses| uses.get(&local).cloned())
            .unwrap_or_default()
    }

    /// C# `IsScalarPrimitive`（:4559-4560）。
    fn is_scalar_primitive(ty: &TypeKey) -> bool {
        ty.namespace.as_ref() == "System"
            && matches!(
                ty.name.as_ref(),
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
            )
    }

    /// C# `FeedsRawStoreOrStruct`（:4491-4506）。
    fn feeds_raw_store_or_struct(&mut self, load_key: usize, load: &SemanticExpression) -> bool {
        let Some(site) = self.sites.get(&load_key).copied() else {
            return false;
        };
        let Some(statement) = self.statement_at(site).cloned() else {
            return false;
        };
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. } => self
                .stores
                .get(&site)
                .is_some_and(|shape| shape.values.iter().any(|value| value == load)),
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { .. })
                    && expr_key(value) == load_key =>
            {
                let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                    return false;
                };
                let id = *id;
                self.local_feeds_raw_store_or_struct(id, 0)
            }
            _ => false,
        }
    }

    /// C# `LocalFeedsRawStoreOrStruct`（:4508-4557）。
    ///
    /// NOTE(port): `ReferenceEquals(value, extract)` 按结构相等做（父表达式以克隆存）。
    fn local_feeds_raw_store_or_struct(&mut self, local: i32, depth: i32) -> bool {
        if depth > 4 {
            return false;
        }
        let uses = self.local_uses_for(local);
        if uses.is_empty() {
            return false;
        }
        for (site, parent) in &uses {
            let Some(statement) = self.statement_at(*site).cloned() else {
                continue;
            };
            match parent {
                None => {
                    if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                        && self.stores.get(site).is_some_and(|shape| {
                            shape.values.iter().any(|value| {
                                matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                            })
                        })
                    {
                        return true;
                    }
                }
                Some(parent_expr) => match &parent_expr.kind {
                    SemanticExpressionKind::Call {
                        arguments,
                        parameter_types,
                        ..
                    } if !parameter_types.is_empty() => {
                        for i in 0..arguments.len().min(parameter_types.len()) {
                            if matches!(&arguments[i].kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                                && let TypeConstraint::ManagedValue { ty: param_type, .. } =
                                    &parameter_types[i]
                                && !Self::is_scalar_primitive(param_type)
                            {
                                return true;
                            }
                        }
                    }
                    SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                        if matches!(name.as_ref(), "load.compound_part" | "load.register_lane")
                            && !arguments.is_empty()
                            && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == local) =>
                    {
                        if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                            && self.stores.get(site).is_some_and(|shape| {
                                shape.values.iter().any(|value| value == parent_expr)
                            })
                        {
                            return true;
                        }
                        if let SemanticStatementKind::Assign { target, value } = &statement.kind
                            && matches!(&target.kind, SemanticExpressionKind::Local { id: _, .. })
                            && **value == *parent_expr
                            && let SemanticExpressionKind::Local { id: lane_id, .. } =
                                &target.kind
                        {
                            let lane_id = *lane_id;
                            if self.local_feeds_raw_store_or_struct(lane_id, depth + 1) {
                                return true;
                            }
                        }
                    }
                    _ => {}
                },
            }
        }
        false
    }

    /// C# `LaneCopiedOnly`（:4582-4588）。
    fn lane_copied_only(&mut self, extract: &SemanticExpression, site: (i32, usize)) -> bool {
        let Some(statement) = self.statement_at(site).cloned() else {
            return false;
        };
        match &statement.kind {
            SemanticStatementKind::StoreIntrinsic { .. } => self
                .stores
                .get(&site)
                .is_some_and(|shape| shape.values.iter().any(|value| value == extract)),
            SemanticStatementKind::Assign { target, value }
                if matches!(target.kind, SemanticExpressionKind::Local { id: _, .. }) =>
            {
                **value == *extract && {
                    let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                        return false;
                    };
                    let id = *id;
                    self.held_only_to_be_stored(id, 0)
                }
            }
            _ => false,
        }
    }

    /// C# `HeldOnlyToBeStored`（:4590-4632）。
    fn held_only_to_be_stored(&mut self, local: i32, depth: i32) -> bool {
        if depth > 4 || self.assignment_counts.get(&local).copied().unwrap_or(0) != 1 {
            return false;
        }
        let uses = self.local_uses_for(local);
        if uses.is_empty() {
            return false;
        }
        for (site, parent) in &uses {
            let Some(statement) = self.statement_at(*site).cloned() else {
                return false;
            };
            match parent {
                None
                    if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                        && self.stores.get(site).is_some_and(|shape| {
                            shape.values.iter().any(|value| {
                                matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                            }) && !shape.address.iter().any(|part| {
                                all_refs(std::iter::once(part)).iter().any(|node| {
                                    matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                                })
                            })
                        }) =>
                {
                    continue;
                }
                Some(parent_expr)
                    if matches!(&parent_expr.kind,
                        SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                            if matches!(name.as_ref(), "load.compound_part" | "load.register_lane")
                                && !arguments.is_empty()
                                && matches!(&arguments[0].kind, SemanticExpressionKind::Local { id, .. } if *id == local)) =>
                {
                    if matches!(statement.kind, SemanticStatementKind::StoreIntrinsic { .. })
                        && self.stores.get(site).is_some_and(|shape| {
                            shape.values.iter().any(|value| value == parent_expr)
                        })
                    {
                        continue;
                    }
                    let lane_ok = if let SemanticStatementKind::Assign { target, value } =
                        &statement.kind
                        && matches!(&target.kind, SemanticExpressionKind::Local { .. })
                        && **value == *parent_expr
                    {
                        match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => {
                                let lane_id = *id;
                                self.held_only_to_be_stored(lane_id, depth + 1)
                            }
                            _ => false,
                        }
                    } else {
                        false
                    };
                    if lane_ok {
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
        true
    }

    /// 一条取用边（lane / 字段 / 子字切片共用形状）：取用表达式、所在语句、帧读、字节区间。
    fn resolve_load_key(&self, whole: &SemanticExpression) -> (SemanticExpression, usize) {
        if let SemanticExpressionKind::Local { id, .. } = &whole.kind
            && self.assignment_counts.get(id).copied().unwrap_or(0) == 1
            && let Some(defined) = self.definitions.get(id)
        {
            // NOTE(port): 定义 `Arc` 与方法存储中的语句节点同分配（`SemanticDefinitions`
            // 持同一 `Arc` 克隆），键取 `Arc::as_ptr`，与 `loads` 的 `expr_key` 对齐。
            ((**defined).clone(), Arc::as_ptr(defined) as usize)
        } else {
            (whole.clone(), expr_key(whole))
        }
    }

    /// C# `LaneDemands`（:4640-4673）。
    fn lane_demands(&self) -> Vec<LaneDemand> {
        let method = self.method;
        let mut demands: Vec<LaneDemand> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                for node in all_statement_refs(statement) {
                    let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        access_width,
                        ..
                    } = &node.kind
                    else {
                        continue;
                    };
                    if !(name.as_ref() == "load.compound_part" || name.as_ref() == LOAD)
                        || arguments.len() != 2
                    {
                        continue;
                    }
                    let Some(lane) =
                        SemanticConstants::try_int64(&arguments[1]).filter(|lane| *lane >= 0)
                    else {
                        continue;
                    };
                    let whole = &arguments[0];
                    let (load, load_key) = self.resolve_load_key(whole);
                    let width = if name.as_ref() == LOAD {
                        LANE_BYTES
                    } else if *access_width > 0 {
                        *access_width
                    } else {
                        ProposalVerifier::width_of(&node.ty)
                    };
                    if !self.loads.contains_key(&load_key) || !matches!(width, 1 | 2 | 4 | 8) {
                        continue;
                    }
                    let unit = if name.as_ref() != LOAD
                        && matches!(whole.ty, TypeConstraint::ManagedValue { .. })
                    {
                        4
                    } else {
                        width
                    };
                    demands.push(LaneDemand {
                        extract: node.clone(),
                        extract_key: expr_key(node),
                        site: (block.id, index),
                        load,
                        load_key,
                        start: (lane * unit as i64) as i32,
                        width,
                    });
                }
            }
        }
        demands
    }

    /// C# `FieldDemands`（:4679-4728）。
    fn field_demands(&self) -> Vec<LaneDemand> {
        let method = self.method;
        let Some(lookup) = self.lookup else {
            return Vec::new();
        };
        let context = &method.method.declaring_type;
        let mut demands: Vec<LaneDemand> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                for node in all_statement_refs(statement) {
                    let SemanticExpressionKind::Field {
                        key: field_key,
                        receiver: Some(receiver),
                        is_static: false,
                        ..
                    } = &node.kind
                    else {
                        continue;
                    };
                    let (load, load_key) = self.resolve_load_key(receiver);
                    if !self.loads.contains_key(&load_key) {
                        continue;
                    }
                    let owner = match &receiver.ty {
                        TypeConstraint::ManagedValue { ty, .. } => ty.clone(),
                        _ => field_key.declaring_type.clone(),
                    };
                    if !AbiTypeKeys::is_fully_bound(&owner) {
                        continue;
                    }
                    let Some(owner_fields) =
                        lookup.value_type_instance_fields(&owner, Some(context))
                    else {
                        continue;
                    };
                    if owner_fields.is_empty() {
                        continue;
                    }
                    let Some(info) = owner_fields
                        .iter()
                        .find(|item| item.key.name == field_key.name)
                    else {
                        continue;
                    };
                    if info.offset < 0 {
                        continue;
                    }
                    let mut width = ProposalVerifier::width_of(&info.ty);
                    if width <= 0
                        && let TypeConstraint::ManagedValue { ty: nested, .. } = &info.ty
                    {
                        width = lookup
                            .unboxed_instance_size(nested, Some(context))
                            .unwrap_or(0);
                    }
                    if width > 0 && width <= 16 {
                        demands.push(LaneDemand {
                            extract: node.clone(),
                            extract_key: expr_key(node),
                            site: (block.id, index),
                            load,
                            load_key,
                            start: info.offset,
                            width,
                        });
                    }
                }
            }
        }
        demands
    }

    /// C# `BitSliceDemands`（:4734-4788）。
    fn bit_slice_demands(&self) -> Vec<LaneDemand> {
        let method = self.method;
        let mut demands: Vec<LaneDemand> = Vec::new();
        for block in &method.blocks {
            for (index, statement) in block.statements.iter().enumerate() {
                for node in all_statement_refs(statement) {
                    let SemanticExpressionKind::Unary { operator, operand } = &node.kind else {
                        continue;
                    };
                    if !matches!(operator.as_ref(), "truncate" | "cast")
                        || !matches!(node.ty, TypeConstraint::Integer { .. })
                    {
                        continue;
                    }
                    let width = ProposalVerifier::width_of(&node.ty);
                    if !matches!(width, 1 | 2 | 4) {
                        continue;
                    }
                    let mut shift_bytes: i32 = 0;
                    let mut inner: &SemanticExpression = operand;
                    loop {
                        let SemanticExpressionKind::Unary {
                            operator: inner_op,
                            operand: unwrapped,
                        } = &inner.kind
                        else {
                            break;
                        };
                        if !matches!(
                            inner_op.as_ref(),
                            "cast" | "truncate" | "zero_extend" | "sign_extend"
                        ) {
                            break;
                        }
                        if !matches!(&unwrapped.kind,
                            SemanticExpressionKind::Binary { operator, .. }
                                if matches!(operator.as_ref(), ">>" | ">>u"))
                        {
                            break;
                        }
                        inner = unwrapped;
                    }
                    if let SemanticExpressionKind::Binary {
                        operator: shift_op,
                        left,
                        right,
                    } = &inner.kind
                        && matches!(shift_op.as_ref(), ">>" | ">>u")
                        && let Some(bits) = SemanticConstants::try_int64(right)
                        && bits > 0
                        && bits < 64
                        && bits % 8 == 0
                    {
                        shift_bytes = (bits / 8) as i32;
                        inner = left;
                    }
                    loop {
                        let SemanticExpressionKind::Unary {
                            operator: inner_op,
                            operand,
                        } = &inner.kind
                        else {
                            break;
                        };
                        if !matches!(inner_op.as_ref(), "cast" | "zero_extend" | "sign_extend") {
                            break;
                        }
                        inner = operand;
                    }
                    let (load, load_key) = self.resolve_load_key(inner);
                    let Some(bytes) = self.loads.get(&load_key) else {
                        continue;
                    };
                    if shift_bytes + width > bytes.len() as i32 {
                        continue;
                    }
                    demands.push(LaneDemand {
                        extract: node.clone(),
                        extract_key: expr_key(node),
                        site: (block.id, index),
                        load,
                        load_key,
                        start: shift_bytes,
                        width,
                    });
                }
            }
        }
        demands
    }
}

/// 一条取用边（lane / 字段 / 子字切片共用形状）。
#[derive(Clone, Debug)]
struct LaneDemand {
    extract: SemanticExpression,
    extract_key: usize,
    site: (i32, usize),
    load: SemanticExpression,
    load_key: usize,
    start: i32,
    width: i32,
}

impl<'a> Analysis<'a> {
    /// C# `LayoutVariesWithShared`（:5383-5384）。
    fn layout_varies_with_shared(value: &SemanticExpression) -> bool {
        matches!(&value.ty, TypeConstraint::ManagedValue { ty: key, .. }
            if FullySharedGenericAbi::layout_varies_with_shared(key))
    }

    /// C# `ReconstructValueLoad`（:4795-4871）。
    fn reconstruct_value_load(
        &mut self,
        load_key: usize,
        load: &SemanticExpression,
        bytes: &[ByteSource],
    ) -> Option<SemanticExpression> {
        let lookup = self.lookup?;
        if bytes.is_empty()
            || bytes.len() > 16
            || bytes.iter().any(|item| item.is_conflict())
            || self.at_origin.contains(&load_key)
        {
            return None;
        }
        let site = self.sites.get(&load_key).copied()?;
        let statement = self.statement_at(site)?.clone();
        let (target_owned, assigned_key) = match &statement.kind {
            SemanticStatementKind::Assign { target, value } => {
                ((**target).clone(), expr_key(value))
            }
            _ => return None,
        };
        if assigned_key != load_key {
            return None;
        }
        let TypeConstraint::ManagedValue { ty: owner, .. } = &target_owned.ty else {
            return None;
        };
        let owner = owner.clone();
        if Self::is_scalar_primitive(&owner)
            || (owner.namespace.as_ref() == "System" && owner.name.as_ref() == "Decimal")
            || !AbiTypeKeys::is_fully_bound(&owner)
            || Self::layout_varies_with_shared(&target_owned)
        {
            return None;
        }
        let context = &self.method.method.declaring_type;
        if lookup.is_value_type(&owner, Some(context)) != Some(true)
            || lookup.unboxed_instance_size(&owner, Some(context)) != Some(bytes.len() as i32)
        {
            return None;
        }
        let raw_fields = lookup.value_type_instance_fields(&owner, Some(context))?;
        if raw_fields.len() < 2 {
            return None;
        }
        let mut ordered: Vec<_> = raw_fields.iter().cloned().collect();
        ordered.sort_by_key(|field| field.offset);
        let mut pieces: Vec<SemanticExpression> = Vec::new();
        let mut types: Vec<TypeConstraint> = Vec::new();
        let mut expected_offset: i64 = 0;
        for field in &ordered {
            let width = ProposalVerifier::width_of(&field.ty);
            if width <= 0
                || field.offset as i64 != expected_offset
                || expected_offset + width as i64 > bytes.len() as i64
            {
                return None;
            }
            let piece = self.forward_slice(
                &field.ty,
                &load.evidence,
                load,
                load_key,
                field.offset,
                width,
                site,
            )?;
            if !Self::same_category(&piece.ty, &field.ty) {
                return None;
            }
            pieces.push(piece);
            types.push(field.ty.clone());
            expected_offset += width as i64;
        }
        if expected_offset != bytes.len() as i64 {
            return None;
        }
        // 每片都是同一颗同类型接收者的对应字段时直接还原整颗接收者。
        if let SemanticExpressionKind::Field {
            receiver: Some(common),
            is_static: false,
            ..
        } = &pieces[0].kind
            && matches!(&common.ty, TypeConstraint::ManagedValue { ty: common_type, .. } if TypeKey::same_definition(common_type, &owner))
            && pieces.iter().enumerate().all(|(idx, piece)| {
                matches!(&piece.kind,
                    SemanticExpressionKind::Field { receiver: Some(recv), is_static: false, key, .. }
                        if key.name == ordered[idx].key.name
                            && AccessPathFacts::same_value(recv, common))
            })
        {
            return Some((**common).clone());
        }
        Some(SemanticExpression::new(
            SemanticExpressionKind::NewObject {
                object_type: owner,
                arguments: Arc::from(pieces),
                parameter_types: Arc::from(types),
                members: Arc::from(Vec::new()),
                collection_items: Arc::from(Vec::new()),
            },
            target_owned.ty.clone(),
            load.evidence.clone(),
        ))
    }

    /// C# `ForwardSlice`（:4874-4949）。
    #[allow(clippy::too_many_arguments)]
    fn forward_slice(
        &mut self,
        target_type: &TypeConstraint,
        evidence: &EvidenceSet,
        load: &SemanticExpression,
        load_key: usize,
        start: i32,
        width: i32,
        site: (i32, usize),
    ) -> Option<SemanticExpression> {
        let bytes = self.loads.get(&load_key)?.clone();
        if start < 0 || width < 0 || start + width > bytes.len() as i32 {
            return None;
        }
        let slice = &bytes[start as usize..(start + width) as usize];
        if slice.iter().any(|item| item.is_conflict()) {
            return None;
        }
        if slice
            .iter()
            .all(|item| item.value.as_ref().is_some_and(|value| value.constant))
        {
            if width > 8 {
                return None;
            }
            let mut bits: u64 = 0;
            for (position, item) in slice.iter().enumerate() {
                let source = item.value.as_ref().unwrap();
                bits |= ((source.bits.wrapping_shr(item.index.max(0) as u32 * 8)) & 0xFF)
                    << (position * 8);
            }
            return Some(Self::constant_of(bits, width, target_type, evidence));
        }
        let first = slice[0].value.clone()?;
        let contiguous = slice.iter().enumerate().all(|(position, item)| {
            item.value
                .as_ref()
                .is_some_and(|value| Arc::ptr_eq(value, &first) || value.key == first.key)
                && item.index == slice[0].index + position as i32
        });
        let is_snapshot = self.snapshots.values().any(|by_frame| {
            by_frame
                .values()
                .any(|snapshot| snapshot.source.key == first.key)
        });
        let _ = load;
        if first.constant
            || slice.iter().any(|item| {
                item.value
                    .as_ref()
                    .is_some_and(|value| self.is_read_source(value))
            })
            || is_snapshot
            || !contiguous
        {
            return None;
        }
        if self.transportable(&first.value.clone()) || self.still_holds(&first, Some(site)) {
            if slice[0].index == 0
                && width == first.width
                && Self::same_category(&first.value.ty, target_type)
            {
                return Some(first.value.clone());
            }
            if matches!(first.value.ty, TypeConstraint::ManagedValue { .. })
                && let Some(piece) = self.field_piece(&first.value, slice[0].index, width, evidence)
                && Self::same_category(&piece.ty, target_type)
            {
                return Some(piece);
            }
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } = &first.value.kind
                && name.as_ref() == LOAD
                && arguments.len() == 2
                && matches!(arguments[0].ty, TypeConstraint::ManagedValue { .. })
                && let Some(lane_index) =
                    SemanticConstants::try_int64(&arguments[1]).filter(|lane| *lane >= 0)
                && let Some(lane_piece) = self.field_piece(
                    &arguments[0],
                    lane_index as i32 * LANE_BYTES + slice[0].index,
                    width,
                    evidence,
                )
                && Self::same_category(&lane_piece.ty, target_type)
            {
                return Some(lane_piece);
            }
        }
        None
    }

    /// C# `ForwardLane`（:4956-5043）。
    fn forward_lane(
        &mut self,
        extract: &SemanticExpression,
        load: &SemanticExpression,
        load_key: usize,
        start: i32,
        width: i32,
        site: (i32, usize),
    ) -> Option<SemanticExpression> {
        let bytes = self.loads.get(&load_key)?.clone();
        if start < 0 || width < 0 || start + width > bytes.len() as i32 {
            return None;
        }
        let slice = &bytes[start as usize..(start + width) as usize];
        if slice.iter().any(|item| item.is_conflict()) {
            return None;
        }
        if slice
            .iter()
            .all(|item| item.value.as_ref().is_some_and(|value| value.constant))
        {
            let mut bits: u64 = 0;
            for (position, item) in slice.iter().enumerate() {
                let source = item.value.as_ref().unwrap();
                bits |= ((source.bits.wrapping_shr(item.index.max(0) as u32 * 8)) & 0xFF)
                    << (position * 8);
            }
            return Some(Self::constant_of(
                bits,
                width,
                &extract.ty,
                &extract.evidence,
            ));
        }
        let first = slice[0].value.clone()?;
        if slice.iter().any(|item| {
            item.value
                .as_ref()
                .is_some_and(|value| self.is_read_source(value))
        }) && (self.lane_copied_only(extract, site)
            || bytes.iter().any(|item| {
                !item.is_conflict()
                    && item
                        .value
                        .as_ref()
                        .is_some_and(|value| value.key != first.key)
            }))
        {
            return None;
        }
        let contiguous = slice.iter().enumerate().all(|(position, item)| {
            item.value
                .as_ref()
                .is_some_and(|value| Arc::ptr_eq(value, &first) || value.key == first.key)
                && item.index == slice[0].index + position as i32
        });
        let is_snapshot = self.snapshots.values().any(|by_frame| {
            by_frame
                .values()
                .any(|snapshot| snapshot.source.key == first.key)
        });
        if first.constant || is_snapshot || !contiguous {
            return None;
        }
        if (self.transportable(&first.value.clone()) || self.still_holds(&first, Some(site)))
            && let Some(direct) = self.piece_of(
                &first.value.clone(),
                first.width,
                slice[0].index,
                width,
                extract,
            )
        {
            return Some(direct);
        }
        if let Some(reader) = self.sites.get(&load_key).copied()
            && let Some(stored) = self.stored_piece(reader, load, load_key, start, width, extract)
        {
            return Some(stored);
        }
        let extent = self.natural_width(&first.value);
        if (first.width > width || extent < 0 || extent > width)
            && self.transportable(&first.value.clone())
            && !Self::layout_varies_with_shared(&first.value)
        {
            let extract_name = match &extract.kind {
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.clone(),
                _ => return None,
            };
            let unit = if extract_name.as_ref() != LOAD
                && matches!(first.value.ty, TypeConstraint::ManagedValue { .. })
            {
                4
            } else {
                width
            };
            if unit > 0 && slice[0].index % unit == 0 {
                return Some(Self::intrinsic_with_arguments(
                    extract,
                    vec![
                        first.value.clone(),
                        Self::const_i64(
                            (slice[0].index / unit) as i64,
                            Self::int_type(32, Signedness::Signed, &extract.evidence),
                            &extract.evidence,
                        ),
                    ],
                    None,
                ));
            }
        }
        None
    }

    /// C# `PieceOf`（:5049-5077）。
    fn piece_of(
        &mut self,
        value: &SemanticExpression,
        source_width: i32,
        from: i32,
        width: i32,
        extract: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        if Self::layout_varies_with_shared(value) {
            return None;
        }
        let natural = self.natural_width(value);
        if from == 0
            && (natural == width
                || (natural == 0 && source_width == width)
                || (natural > width && self.loaded_width(value) == width)
                || ((1..=4).contains(&natural)
                    && source_width == 8
                    && width == 8
                    && matches!(
                        value.ty,
                        TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
                    )
                    && matches!(
                        extract.ty,
                        TypeConstraint::Integer { .. }
                            | TypeConstraint::Enum { .. }
                            | TypeConstraint::Unknown { .. }
                    )))
            && Self::same_category(&value.ty, &extract.ty)
        {
            return Some(value.clone());
        }
        if matches!(value.ty, TypeConstraint::ManagedValue { .. })
            && let Some(field) = self.field_piece(value, from, width, &extract.evidence)
            && Self::same_category(&field.ty, &extract.ty)
        {
            return Some(field);
        }
        None
    }

    /// C# `StoredPiece`（:5085-5154）。
    fn stored_piece(
        &mut self,
        reader: (i32, usize),
        load: &SemanticExpression,
        load_key: usize,
        start: i32,
        width: i32,
        extract: &SemanticExpression,
    ) -> Option<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &load.kind else {
            return None;
        };
        let frame = self.frame_offset(arguments)?;
        let loaded = self.loads.get(&load_key)?.clone();
        let from = frame + start as i64;
        let mut block_id = reader.0;
        let mut end = reader.1;
        for _hops in 0..8 {
            let block = self.block_by_id_ref(block_id)?.clone();
            if end > block.statements.len() {
                end = block.statements.len();
            }
            for index in (0..end).rev() {
                let _statement = &block.statements[index];
                let position = (block_id, index);
                let Some(shape) = self.stores.get(&position).cloned() else {
                    continue;
                };
                let Some(written) = shape.frame else {
                    continue;
                };
                let span = shape.values.len() as i64 * shape.lane_width as i64;
                if written >= from + width as i64 || from >= written + span {
                    continue;
                }
                if shape.lane_width <= 0 {
                    return None;
                }
                let relative = (from - written) as i32;
                let within = relative % shape.lane_width;
                let Some(store_bytes) = self.store_bytes.get(&position).cloned() else {
                    return None;
                };
                let in_range = relative >= 0
                    && within + width <= shape.lane_width
                    && (relative + width) as usize <= store_bytes.len()
                    && (start + width) as usize <= loaded.len();
                if !in_range
                    || !(0..width.max(0)).all(|offset| {
                        store_bytes[(relative + offset) as usize]
                            .same_as(&loaded[(start + offset) as usize])
                    })
                {
                    return None;
                }
                let value = shape.values[(relative / shape.lane_width) as usize].clone();
                if !self.transportable(&value.clone()) || Self::layout_varies_with_shared(&value) {
                    return None;
                }
                if let Some(piece) = self.piece_of(&value, shape.lane_width, within, width, extract)
                {
                    return Some(piece);
                }
                let stored_width = self.natural_width(&value);
                if stored_width > 0 && width > stored_width {
                    return None;
                }
                let extract_name = match &extract.kind {
                    SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.clone(),
                    _ => return None,
                };
                let unit = if extract_name.as_ref() != LOAD
                    && matches!(value.ty, TypeConstraint::ManagedValue { .. })
                {
                    4
                } else {
                    width
                };
                return if unit > 0 && within % unit == 0 {
                    Some(Self::intrinsic_with_arguments(
                        extract,
                        vec![
                            value,
                            Self::const_i64(
                                (within / unit) as i64,
                                Self::int_type(32, Signedness::Signed, &extract.evidence),
                                &extract.evidence,
                            ),
                        ],
                        None,
                    ))
                } else {
                    None
                };
            }
            let single = match self
                .predecessors
                .as_ref()
                .and_then(|map| map.get(&block_id))
            {
                Some(predecessors) if predecessors.len() == 1 => predecessors[0],
                _ => return None,
            };
            if single == block_id {
                return None;
            }
            block_id = single;
            end = self
                .block_by_id_ref(single)
                .map(|block| block.statements.len())
                .unwrap_or(0);
        }
        None
    }
}

impl<'a> Analysis<'a> {
    /// C# `Split`（:5160-5285）。
    fn split(
        &mut self,
        store: &SemanticStatement,
        shape: &StoreShape,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            value_count,
            zero_from,
        } = &store.kind
        else {
            return None;
        };
        let mut bytes: Vec<ByteSource> =
            Vec::with_capacity(shape.values.len() * shape.lane_width.max(0) as usize);
        let mut traced = false;
        for lane in 0..shape.values.len() {
            self.through_frame = false;
            // NOTE(port): `Resolve` 按方法存储里的原节点取键，故用语句里原始实参引用。
            let original_value: &SemanticExpression = if lane < arguments.len() {
                &arguments[lane]
            } else {
                &shape.values[lane]
            };
            let lane_bytes = match self.stored_bytes(original_value, shape.lane_width) {
                Some(traced_bytes) => {
                    if self.through_frame {
                        traced = true;
                    }
                    traced_bytes
                }
                None => {
                    let source = self
                        .lane_sources
                        .get(&(store.clone(), lane as i32))
                        .cloned()
                        .unwrap_or_else(|| {
                            self.make_source(
                                original_value,
                                self.whole_width(original_value).max(shape.lane_width),
                                None,
                            )
                        });
                    (0..shape.lane_width.max(0))
                        .map(|index| ByteSource {
                            value: Some(source.clone()),
                            index,
                        })
                        .collect()
                }
            };
            bytes.extend(lane_bytes);
        }

        if let Some(whole) = self.whole_value_store(store, shape, &bytes) {
            self.folded += 1;
            return Some(vec![whole]);
        }
        if !traced || bytes.iter().any(|item| item.is_conflict()) {
            return None;
        }
        if !self.aliases.is_empty() {
            bytes = bytes.iter().map(|item| self.root(item.clone())).collect();
        }
        if bytes.iter().any(|item| {
            item.value
                .as_ref()
                .is_some_and(|value| self.is_read_source(value))
        }) {
            return None;
        }

        let runs = self.runs(&bytes);
        if runs.len() == shape.values.len()
            && runs.iter().enumerate().all(|(index, run)| {
                run.start == index as i32 * shape.lane_width && run.length == shape.lane_width
            })
            && runs.iter().all(|run| run.whole.is_some())
        {
            let mut lanes = shape.values.clone();
            let mut replaced = false;
            for (index, run) in runs.iter().enumerate() {
                let whole = run.whole.clone().unwrap();
                if whole == lanes[index]
                    || matches!(run.source.value.ty, TypeConstraint::ManagedValue { .. })
                    || (run.source.constant
                        && matches!(lanes[index].kind, SemanticExpressionKind::Constant { .. }))
                {
                    continue;
                }
                lanes[index] = whole;
                replaced = true;
            }
            if !replaced {
                return None;
            }
            self.folded += 1;
            let lane_count = lanes.len();
            let mut new_arguments: Vec<SemanticExpression> = lanes;
            new_arguments.extend_from_slice(&arguments[lane_count..]);
            return Some(vec![SemanticStatement::new(
                SemanticStatementKind::StoreIntrinsic {
                    name: name.clone(),
                    arguments: Arc::from(new_arguments),
                    access_width: *access_width,
                    value_count: *value_count,
                    zero_from: *zero_from,
                },
                store.evidence.clone(),
            )]);
        }

        if !runs.is_empty()
            && runs
                .iter()
                .all(|run| !run.source.constant && run.source.key == runs[0].source.key)
            && runs.iter().enumerate().all(|(index, run)| {
                index == 0
                    || run.source_start == runs[index - 1].source_start + runs[index - 1].length
            })
        {
            return None;
        }

        if shape.address.len() > 2
            || (shape.address.len() == 2
                && SemanticConstants::try_int64(&shape.address[1]).is_none())
        {
            return None;
        }
        let base_address = shape.address[0].clone();
        let displacement = if shape.address.len() > 1 {
            SemanticConstants::try_int64(&shape.address[1]).unwrap_or(0)
        } else {
            0
        };
        let mut statements: Vec<SemanticStatement> = Vec::new();
        for run in &runs {
            let value = match run.whole.clone() {
                Some(whole) => whole,
                None => self.piece(run, &store.evidence)?,
            };
            statements.push(Self::store_statement(
                if run.length > 8 {
                    "store.compound"
                } else {
                    "store.unknown"
                },
                vec![
                    value,
                    base_address.clone(),
                    Self::const_i64(
                        displacement + run.start as i64,
                        Self::int_type(64, Signedness::Signed, &store.evidence),
                        &store.evidence,
                    ),
                ],
                &store.evidence,
                run.length,
                1,
            ));
        }
        self.folded += 1;
        Some(statements)
    }

    /// C# `WholeValueStore`（:5287-5317）。
    fn whole_value_store(
        &mut self,
        store: &SemanticStatement,
        shape: &StoreShape,
        bytes: &[ByteSource],
    ) -> Option<SemanticStatement> {
        if shape.values.len() < 2 || bytes.is_empty() || bytes[0].is_conflict() {
            return None;
        }
        let source = bytes[0].value.clone()?;
        if source.constant
            || source.width != bytes.len() as i32
            || !matches!(source.value.ty, TypeConstraint::ManagedValue { .. })
            || !self.transportable(&source.value.clone())
        {
            return None;
        }
        for (index, item) in bytes.iter().enumerate() {
            if item.is_conflict()
                || item.index != index as i32
                || !item
                    .value
                    .as_ref()
                    .is_some_and(|value| Arc::ptr_eq(value, &source) || value.key == source.key)
            {
                return None;
            }
        }
        let mut arguments: Vec<SemanticExpression> = vec![source.value.clone()];
        arguments.extend(shape.address.iter().cloned());
        Some(Self::store_statement(
            if bytes.len() > 8 {
                "store.compound"
            } else {
                "store.unknown"
            },
            arguments,
            &store.evidence,
            bytes.len() as i32,
            1,
        ))
    }

    /// C# `FieldPiece`（:5599-5627）。
    fn field_piece(
        &self,
        value: &SemanticExpression,
        from: i32,
        length: i32,
        evidence: &EvidenceSet,
    ) -> Option<SemanticExpression> {
        let lookup = self.lookup?;
        let TypeConstraint::ManagedValue { ty: owner0, .. } = &value.ty else {
            return None;
        };
        let context = &self.method.method.declaring_type;
        let mut current: SemanticExpression = value.clone();
        let mut owner: TypeKey = owner0.clone();
        let mut from = from;
        for _depth in 0..6 {
            if let Some(exact) = lookup.find_instance_field(&owner, from as i64, Some(context)) {
                let width = ProposalVerifier::width_of(&exact.ty);
                let managed_ok = matches!(&exact.ty, TypeConstraint::ManagedValue { ty: inner, .. }
                    if lookup.unboxed_instance_size(inner, Some(context)) == Some(length));
                if width == length || managed_ok {
                    return Some(SemanticExpression::new(
                        SemanticExpressionKind::Field {
                            key: exact.key.clone(),
                            receiver: Some(Arc::new(current)),
                            is_static: false,
                        },
                        exact.ty.clone(),
                        evidence.clone(),
                    ));
                }
            }
            let (enclosing, start) =
                lookup.find_enclosing_value_field(&owner, from as i64, Some(context))?;
            let TypeConstraint::ManagedValue { ty: nested, .. } = &enclosing.ty else {
                return None;
            };
            let nested = nested.clone();
            current = SemanticExpression::new(
                SemanticExpressionKind::Field {
                    key: enclosing.key.clone(),
                    receiver: Some(Arc::new(current)),
                    is_static: false,
                },
                enclosing.ty.clone(),
                evidence.clone(),
            );
            owner = nested;
            from -= start as i32;
        }
        None
    }

    /// C# `Piece`（:5630-5696）。
    fn piece(&mut self, run: &FrameSegment, evidence: &EvidenceSet) -> Option<SemanticExpression> {
        if !run.source.constant
            && let Some(field) =
                self.field_piece(&run.source.value, run.source_start, run.length, evidence)
        {
            return Some(field);
        }
        if run.source.constant
            || !self.transportable(&run.source.value.clone())
            || !matches!(run.length, 1 | 2 | 4 | 8)
            || run.length <= 0
            || run.source_start % run.length != 0
        {
            return None;
        }
        if matches!(run.source.value.ty, TypeConstraint::ManagedValue { .. }) {
            if run.source_start % 4 != 0 || run.length < 4 {
                return None;
            }
            if self.float_lanes(&run.source.value.clone(), run.source_start, run.length) {
                let packed_type = TypeConstraint::Float {
                    width: run.length * 8,
                    evidence: evidence.clone(),
                };
                let mut packed = SemanticExpression::constant(
                    ConstValue::F64(0.0),
                    packed_type.clone(),
                    evidence.clone(),
                );
                let lane_count = run.length / 4;
                for lane_index in 0..lane_count {
                    let lane_field = self.field_piece(
                        &run.source.value,
                        run.source_start + lane_index * 4,
                        4,
                        evidence,
                    )?;
                    packed = Self::runtime_intrinsic(
                        "insert.compound_part",
                        vec![
                            packed,
                            Self::const_i64(
                                lane_index as i64,
                                Self::int_type(32, Signedness::Signed, evidence),
                                evidence,
                            ),
                            lane_field,
                        ],
                        packed_type.clone(),
                        evidence,
                        4,
                    );
                }
                return Some(packed);
            }
            return Some(Self::runtime_intrinsic(
                "load.compound_part",
                vec![
                    run.source.value.clone(),
                    Self::const_i64(
                        (run.source_start / run.length) as i64,
                        Self::int_type(32, Signedness::Signed, evidence),
                        evidence,
                    ),
                ],
                Self::int_type(run.length * 8, Signedness::Unknown, evidence),
                evidence,
                run.length,
            ));
        }
        let lane_type = if matches!(run.source.value.ty, TypeConstraint::Float { .. })
            && matches!(run.length, 4 | 8)
        {
            TypeConstraint::Float {
                width: run.length * 8,
                evidence: evidence.clone(),
            }
        } else {
            Self::int_type(run.length * 8, Signedness::Unknown, evidence)
        };
        Some(Self::runtime_intrinsic(
            "load.compound_part",
            vec![
                run.source.value.clone(),
                Self::const_i64(
                    (run.source_start / run.length) as i64,
                    Self::int_type(32, Signedness::Signed, evidence),
                    evidence,
                ),
            ],
            lane_type,
            evidence,
            0,
        ))
    }

    /// C# `FloatLanes`（:5699-5710）。
    fn float_lanes(&self, value: &SemanticExpression, from: i32, length: i32) -> bool {
        let mut at = from;
        while at < from + length {
            let ok = self
                .field_piece(value, at, 4, &value.evidence)
                .is_some_and(|field| matches!(field.ty, TypeConstraint::Float { width: 32, .. }));
            if !ok {
                return false;
            }
            at += 4;
        }
        matches!(length, 8 | 16)
    }

    /// C# `StoredValueReadBack`（:5716-5741）。
    fn stored_value_read_back(
        &mut self,
        load_key: usize,
        load: &SemanticExpression,
        bytes: &[ByteSource],
    ) -> Option<SemanticExpression> {
        let read = self.sites.get(&load_key).copied()?;
        let snapshot: Vec<((i32, usize), Vec<ByteSource>)> = self
            .store_bytes
            .iter()
            .map(|(position, written)| (*position, written.clone()))
            .collect();
        for (position, written) in &snapshot {
            let Some(shape) = self.stores.get(position) else {
                continue;
            };
            if shape.frame.is_none() || shape.values.len() != 1 {
                continue;
            }
            let value = shape.values[0].clone();
            if written.len() == bytes.len()
                && position.0 == read.0
                && position.1 < read.1
                && written
                    .iter()
                    .zip(bytes.iter())
                    .all(|(left, right)| self.same_byte(left, right))
                && self.transportable(&value.clone())
                && Self::same_category(&value.ty, &load.ty)
                && self.value_width(&value) == bytes.len() as i32
            {
                return Some(value);
            }
        }
        None
    }

    /// C# `SameCategory`（:5838-5841）。
    fn same_category(source: &TypeConstraint, target: &TypeConstraint) -> bool {
        matches!(source, TypeConstraint::Unknown { .. })
            || matches!(target, TypeConstraint::Unknown { .. })
            || (matches!(source, TypeConstraint::Float { .. })
                == matches!(target, TypeConstraint::Float { .. }))
    }

    /// C# `ConstantOf`（:5843-5850）。
    fn constant_of(
        bits: u64,
        width: i32,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> SemanticExpression {
        match ty {
            TypeConstraint::Float { width: 32, .. } if width == 4 => SemanticExpression::constant(
                ConstValue::F32(f32::from_bits(bits as u32)),
                ty.clone(),
                evidence.clone(),
            ),
            TypeConstraint::Float { width: 64, .. } if width == 8 => SemanticExpression::constant(
                ConstValue::F64(f64::from_bits(bits)),
                ty.clone(),
                evidence.clone(),
            ),
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => {
                SemanticExpression::constant(
                    ConstValue::I64(bits as i64),
                    ty.clone(),
                    evidence.clone(),
                )
            }
            _ => SemanticExpression::constant(
                ConstValue::I64(bits as i64),
                Self::int_type(width * 8, Signedness::Unknown, evidence),
                evidence.clone(),
            ),
        }
    }
}

/// C# `record Segment(int Start, int Length, Source Source, int SourceStart, SemanticExpression? Whole)`（:5319）。
#[allow(dead_code)]
#[derive(Clone, Debug)]
struct FrameSegment {
    start: i32,
    length: i32,
    source: Arc<FrameSource>,
    source_start: i32,
    whole: Option<SemanticExpression>,
}
