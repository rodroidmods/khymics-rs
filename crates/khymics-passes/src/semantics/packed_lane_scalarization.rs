//! Port of `Khymics.Decompiler/Semantics/PackedLaneScalarization.cs` (1934 lines).
//!
//! NEON 把相邻的几个 float（Vector3 的 x、y，Bounds 的 center.xy）并进一条 d / q 寄存器按 lane 算：
//! `ldr d0, [sp, #8]; fsub v6.2s, v0.2s, v2.2s; fcmgt + bsl; str d0, [x19]`。降层已经逐 lane 写明了每条 lane 的值
//! （`insert.compound_part(…, k, a_k - b_k)`、`load.compound_part(v, k)`），整颗寄存器却仍是一个局部、类型是 f64 / f128：
//! 后面的趟把它当成 double（`double num25 = (double)normals[i]; num25.x`）、打包成和 z 那一路对不上的 Vector2，
//! 或者按 8 字节一段前递时把 x、y 两路整个丢掉（Extensions.GetCombinedBounds 只剩 z）。
//!
//! 这一趟把「每一处定义和使用都是逐 lane 的」那种局部拆成每条 lane 一个 32 位局部：insert 链按 lane 赋值，
//! `load.compound_part(v, k)` 换成第 k 个 lane 局部，`ldr d / q` 拆成相邻的 4 字节读，`str d / q` 拆成 4 字节写。
//! 之后都是标量：fcmgt + bsl 按 lane 收成 Min / Max，4 字节的写收成字段，HFA 的分量打包看见的是各路标量。
//!
//! 只拆整网（拷贝 / insert 底座连起来的一组局部）都满足条件、且至少有一条算出来的 lane 的那种：
//! 纯搬运（`ldr q; str q` 抄一段结构体）不动；整颗用到别处（实参、比较、ldp 的令牌、跨 lane 的置换）也不动。
//! lane 宽一律 32 位（降层的 `load.compound_part` 就是按 4 字节 lane 定的）；元素是 64 位的写法不在此列。
//!
//! NOTE(port): C# 的 `intrinsic.Operation is ClassInit/TypeInit/MetadataInit`（register-blind helper）
//! 在 Rust 的 `RuntimeIntrinsic` 上没有 `operation` 字段（Ir 层尚未落该字段，见 `semantic_ir.rs`
//! 的 TODO）。这里按 `RuntimeOperation::try_parse_intrinsic(name)` 对 intrinsic 名反解近似，
//! 名为 `il2cpp.class_init` / `il2cpp.type_init` / `il2cpp.metadata_init` 时为真。
//! 待 Ir 层补上 `operation` 字段后改回精确判断。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionRewrite, SemanticExpressionWalk, SemanticMethod, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::runtime_operations::RuntimeOperation;
use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;
use super::semantic_resolvers::{IInstanceFieldLookup, ValueTypeField};
use super::wide_access_evidence::{PartialReadEvidence, WideAccessEvidence};

const LANE_READ: &str = "load.compound_part";
const LANE_WRITE: &str = "insert.compound_part";

/// C# `record PackedLaneScalarizationResult(SemanticMethod Method, int Split)`.
#[derive(Debug)]
pub struct PackedLaneScalarizationResult {
    pub method: SemanticMethod,
    pub split: i32,
}

pub struct PackedLaneScalarization;

fn trace_rejections() -> bool {
    static VALUE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VALUE.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_LANESPLIT") == Some("1"))
}

/// C# 内嵌 `Info`：一个局部的普查账。
struct Info {
    template: SemanticExpression,
    bad: bool,
    reason: Option<String>,
    packed_def: bool,
    /// 某处定义直接读了一颗完整的 2/4-float HFA 字段（如 `Vector2.zero`）。
    hfa_field_def: bool,
    /// 有非纯 HFA 字段的打包定义（8/16 字节访存、insert 链、常量、广播、单精度标量）。
    non_hfa_def: bool,
    computed: bool,
    /// 有地方按 lane 读它（`load.compound_part(v, k)`）。
    lane_read_flag: bool,
    /// 读到的最大 lane 下标（没读过为 -1）。
    max_lane_read: i32,
    /// 有 `.2s` / `.4s` 的运算按 4 字节 lane 读它。
    word_lane_read: bool,
    /// 有 `.2d` 的运算按 8 字节 lane 读它。
    wide_lane_read: bool,
    /// 每条 lane 的字节宽（4 为 .2s/.4s，8 为 .2d，0 表示尚未定出）。
    lane_bytes: i32,
    /// 它的 lane 被插进了另一颗向量（`mov v0.s[1], v1.s[0]`）：是在拼值，不是把它当标量读。
    lane_inserted: bool,
    /// 定义里逐 lane 写到第几条（`mov v0.s[3], …`）：写过第 1 条以上的本身就是一颗向量。
    built_lanes: i32,
    /// 整颗（8 / 16 字节）写进过内存。
    wide_stored: bool,
    /// 写进内存时的最大单路宽度（字节，没有为 0）。
    store_width: i32,
    /// 定义里整颗读的最大宽度（字节，没有为 0）。
    load_width: i32,
    integer_lanes: bool,
    /// insert 进来的 lane 值里有整数（`fcvtzs v0.2s` 的结果）。
    def_integer: bool,
    /// insert 进来的 lane 值里有浮点（含写 sN 的单精度标量）。
    def_float: bool,
    /// 有 lane 原样写进 metadata 定型为整数（含枚举）的字段 / 元素（`this.count = v[0]`）。
    use_integer: bool,
    /// 有 lane 原样写进 float 字段 / 元素，或当标量浮点运算的操作数读。
    use_float: bool,
    lanes: i32,
    peers: HashSet<i32>,
    /// 写这颗局部的那几次写里，落在底座位置上的局部。
    address_peers: HashSet<i32>,
    /// 定义里在位选择 / 比较（bsl / bit / bif / fcm*）里按 lane 读到的局部：同一条选择链。
    select_sources: HashSet<i32>,
}

impl Info {
    fn new(template: SemanticExpression) -> Self {
        Self {
            template,
            bad: false,
            reason: None,
            packed_def: false,
            hfa_field_def: false,
            non_hfa_def: false,
            computed: false,
            lane_read_flag: false,
            max_lane_read: -1,
            word_lane_read: false,
            wide_lane_read: false,
            lane_bytes: 0,
            lane_inserted: false,
            built_lanes: 0,
            wide_stored: false,
            store_width: 0,
            load_width: 0,
            integer_lanes: true,
            def_integer: false,
            def_float: false,
            use_integer: false,
            use_float: false,
            lanes: 0,
            peers: HashSet::new(),
            address_peers: HashSet::new(),
            select_sources: HashSet::new(),
        }
    }

    fn mark_bad(&mut self, reason: String) {
        if self.reason.is_none() {
            self.reason = Some(reason);
        }
        self.bad = true;
    }

    fn note_lane_bytes(&mut self, bytes: i32) {
        if bytes != 4 && bytes != 8 {
            return;
        }
        if self.lane_bytes == 0 {
            self.lane_bytes = bytes;
        } else if self.lane_bytes != bytes {
            self.mark_bad(format!("mixed lane width {}/{}", self.lane_bytes, bytes));
        }
    }
}

/// C# 内嵌 `FrameWrite` 记录：帧上的一次写。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FrameWrite {
    start: i64,
    end: i64,
    value: SemanticExpression,
    block: i32,
    index: i32,
}

impl FrameWrite {
    fn local(&self) -> Option<i32> {
        if let SemanticExpressionKind::Local { id, .. } = &self.value.kind {
            Some(*id)
        } else {
            None
        }
    }
}

/// C# 内嵌 `FrameRead` 记录：帧上的一次整颗读。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct FrameRead {
    start: i64,
    width: i32,
    target: Option<i32>,
    owner: Option<i32>,
    block: i32,
    index: i32,
}

/// C# 内嵌 `FrameSlotFlow` 类。
struct FrameSlotFlow {
    successors: IndexMap<i32, Vec<i32>>,
    by_block: HashMap<i32, Vec<FrameWrite>>,
    known: HashMap<(FrameWrite, FrameRead), bool>,
}

impl FrameSlotFlow {
    fn new(method: &SemanticMethod, writes: &[FrameWrite]) -> Self {
        let mut by_block: HashMap<i32, Vec<FrameWrite>> = HashMap::new();
        for write in writes {
            by_block.entry(write.block).or_default().push(write.clone());
        }
        Self {
            successors: SemanticReachability::liveness_successors(&method.blocks),
            by_block,
            known: HashMap::new(),
        }
    }

    fn reaches(&mut self, write: &FrameWrite, read: &FrameRead) -> bool {
        let start = write.start.max(read.start);
        let end = write.end.min(read.start + read.width as i64);
        if start >= end {
            return false;
        }
        let key = (write.clone(), read.clone());
        if let Some(known) = self.known.get(&key) {
            return *known;
        }
        let result = self.walk(write, read, start, end);
        self.known.insert(key, result);
        result
    }

    fn walk(&self, write: &FrameWrite, read: &FrameRead, start: i64, end: i64) -> bool {
        if write.block == read.block && write.index < read.index {
            return !self.covered(write.block, write.index + 1, read.index, start, end);
        }
        if self.covered(write.block, write.index + 1, i32::MAX, start, end) {
            return false;
        }
        let mut seen: HashSet<i32> = HashSet::new();
        let mut pending: Vec<i32> = self
            .successors
            .get(&write.block)
            .cloned()
            .unwrap_or_default();
        while let Some(block) = pending.pop() {
            if !seen.insert(block) {
                continue;
            }
            if block == read.block {
                if !self.covered(block, 0, read.index, start, end) {
                    return true;
                }
                continue;
            }
            if self.covered(block, 0, i32::MAX, start, end) {
                continue;
            }
            if let Some(successors) = self.successors.get(&block) {
                for successor in successors {
                    pending.push(*successor);
                }
            }
        }
        false
    }

    fn covered(&self, block: i32, from: i32, to: i32, start: i64, end: i64) -> bool {
        self.by_block.get(&block).is_some_and(|writes| {
            writes.iter().any(|write| {
                write.index >= from && write.index < to && write.start <= start && end <= write.end
            })
        })
    }
}

impl PackedLaneScalarization {
    /// C# `Apply`。
    pub fn apply(
        method: SemanticMethod,
        fields: Option<&dyn IInstanceFieldLookup>,
    ) -> PackedLaneScalarizationResult {
        let mut infos: HashMap<i32, Info> = HashMap::new();
        let context = method.method.declaring_type.clone();
        for statement in method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            census(statement, &mut infos, fields, &context);
        }

        let frame_writes = frame_writes(&method, fields);
        let links = spill_reload_links(&infos, &method, &frame_writes);
        let mut forced: HashMap<i32, i32> = HashMap::new();
        let mut forced_conflicts: HashSet<i32> = HashSet::new();
        let (mut split, components) = loop {
            let (current_split, current_components) =
                components(&mut infos, &forced, &forced_conflicts);
            let mut grew = false;
            for (written, read) in &links {
                if let Some(written_split) = current_split.get(written) {
                    grew |=
                        try_force_width(&mut forced, &mut forced_conflicts, *read, written_split.1);
                }
                if let Some(read_split) = current_split.get(read) {
                    grew |=
                        try_force_width(&mut forced, &mut forced_conflicts, *written, read_split.1);
                }
            }
            if !grew {
                break (current_split, current_components);
            }
        };

        // 溅出/重读配对退回与选择链整网退回互相牵连：反复到不动点，
        // 避免溅出被拆成 4 字节浮点写而重读仍留成整颗 load.compound（g9 PlayerPlane.InitCustomMissionUpgradesAndPilots）。
        loop {
            let before = split.len();
            drop_unsplit_spill_reloads(&mut split, &components, &method, &frame_writes);
            keep_select_chains_whole(&mut split, &components, &infos);
            if split.len() == before {
                break;
            }
        }
        if split.is_empty() {
            return PackedLaneScalarizationResult { method, split: 0 };
        }

        let mut next_id = method
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .flat_map(|statement| SemanticExpressionWalk::all_statement(statement))
            .filter_map(|expr| match &expr.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .max()
            .unwrap_or(0)
            + 1;
        let mut lanes: HashMap<i32, Vec<SemanticExpression>> = HashMap::new();
        let mut lane_widths: HashMap<i32, i32> = HashMap::new();
        for (id, (count, lane_bytes)) in &split {
            let info = &infos[id];
            let evidence = info.template.evidence.clone();
            let bits = *lane_bytes * 8;
            let element = if info.integer_lanes {
                TypeConstraint::Integer {
                    width: bits,
                    signedness: Signedness::Unknown,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }
            } else {
                TypeConstraint::Float {
                    width: bits,
                    evidence: evidence.clone(),
                }
            };
            let mut lane_locals: Vec<SemanticExpression> = Vec::with_capacity(*count as usize);
            for _ in 0..*count {
                lane_locals.push(SemanticExpression::local(
                    next_id,
                    None,
                    element.clone(),
                    evidence.clone(),
                ));
                next_id += 1;
            }
            lanes.insert(*id, lane_locals);
            lane_widths.insert(*id, *lane_bytes);
        }

        let rewriter = Rewriter {
            lanes,
            lane_widths,
            next_id: std::cell::Cell::new(next_id),
            fields,
            context: context.clone(),
        };
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        for block in &method.blocks {
            let mut statements: Vec<SemanticStatement> = Vec::new();
            let mut changed = false;
            for statement in block.statements.iter() {
                let replaced = rewriter.rewrite(statement);
                if replaced.len() == 1 && std::ptr::eq(&replaced[0], statement) {
                    statements.push(statement.clone());
                    continue;
                }
                statements.extend(replaced);
                changed = true;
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

        if trace_rejections() {
            let pairs: Vec<String> = split
                .iter()
                .map(|(key, value)| format!("#{key}×{value:?}"))
                .collect();
            eprintln!("[lanesplit] {} {}", method.method.name, pairs.join(", "));
        }

        if rewritten.is_empty() {
            PackedLaneScalarizationResult { method, split: 0 }
        } else {
            let split_count = split.len() as i32;
            PackedLaneScalarizationResult {
                method: SemanticReachability::keep_reachable(&method, &rewritten),
                split: split_count,
            }
        }
    }
}

fn info_of<'a>(infos: &'a mut HashMap<i32, Info>, local: &SemanticExpression) -> &'a mut Info {
    let SemanticExpressionKind::Local { id, .. } = &local.kind else {
        unreachable!("InfoOf 只接收 Local 节点")
    };
    infos.entry(*id).or_insert_with(|| Info::new(local.clone()))
}

fn frame_writes(
    method: &SemanticMethod,
    fields: Option<&dyn IInstanceFieldLookup>,
) -> Vec<FrameWrite> {
    let mut writes: Vec<FrameWrite> = Vec::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let store_values = if let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
            {
                store_values(name, arguments, *access_width)
            } else {
                None
            };
            if store_values.is_none() {
                for call in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Call {
                        structure_return: Some(buffer),
                        ..
                    } = &call.kind
                        && matches!(call.ty, TypeConstraint::ManagedValue { .. })
                    {
                        let TypeConstraint::ManagedValue { ty: returned, .. } = &call.ty else {
                            continue;
                        };
                        if is_frame_address(buffer)
                            && let Some(start) = frame_offset(buffer)
                            && let Some(size) = fields.and_then(|fields| {
                                fields.unboxed_instance_size(
                                    returned,
                                    Some(&method.method.declaring_type),
                                )
                            })
                            && size > 0
                        {
                            writes.push(FrameWrite {
                                start,
                                end: start + size as i64,
                                value: call.as_ref().clone(),
                                block: block.id,
                                index: index as i32,
                            });
                        }
                    }
                }
                continue;
            }
            let values = store_values.expect("checked above");
            let SemanticStatementKind::StoreIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &statement.kind
            else {
                unreachable!()
            };
            let address = store_address(name, arguments, *access_width);
            if address.is_empty() || !is_frame_address(&address[0]) {
                continue;
            }
            let Some(base_offset) = frame_offset(&address[0]) else {
                continue;
            };
            let at = if address.len() > 1 {
                SemanticConstants::try_int64(&address[1]).unwrap_or(0)
            } else {
                0
            };
            let offset = base_offset + at;
            let lane_width = lane_store_width(*access_width, values.len());
            for (value, displacement) in values {
                writes.push(FrameWrite {
                    start: offset + displacement,
                    end: offset + displacement + lane_width as i64,
                    value: value.clone(),
                    block: block.id,
                    index: index as i32,
                });
            }
        }
    }
    writes
}

/// 整颗写到帧上的向量（成对写的 `stp q1, q0, [sp]` 每一路都是一颗）。
fn is_vector_spill(write: &FrameWrite) -> bool {
    matches!(write.end - write.start, 8 | 16)
        && !matches!(write.value.kind, SemanticExpressionKind::Call { .. })
        && !matches!(write.value.ty, TypeConstraint::ManagedValue { .. })
}

/// 帧地址相对帧指针的常数位移（`sp` 本身是 0，`c + sp` 是 c）；说不清为 None。
fn frame_offset(address: &SemanticExpression) -> Option<i64> {
    match &address.kind {
        SemanticExpressionKind::Local { .. } => Some(0),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            if matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && let Some(left_offset) = SemanticConstants::try_int64(left)
                && let Some(inner) = frame_offset(right)
            {
                return Some(left_offset + inner);
            }
            if matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && let Some(right_offset) = SemanticConstants::try_int64(right)
                && let Some(inner) = frame_offset(left)
            {
                return Some(inner + right_offset);
            }
            None
        }
        _ => None,
    }
}

/// 方法里每一次 8 / 16 字节的帧读：读到哪一格、读进哪颗局部（不是直接赋给局部的为 None）。
fn frame_vector_loads(method: &SemanticMethod) -> Vec<FrameRead> {
    let mut loads: Vec<FrameRead> = Vec::new();
    for block in &method.blocks {
        for (index, statement) in block.statements.iter().enumerate() {
            let (assigned_target, assigned_value): (Option<i32>, Option<Arc<SemanticExpression>>) =
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    (Some(*id), Some(value.clone()))
                } else {
                    (None, None)
                };
            let mut packed_base: Option<SemanticExpression> =
                assigned_value.as_ref().map(|value| (**value).clone());
            while let Some(current) = &packed_base {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &current.kind
                    && name.as_ref() == LANE_WRITE
                    && arguments.len() == 3
                {
                    packed_base = Some(arguments[0].clone());
                } else {
                    break;
                }
            }
            for expression in SemanticExpressionWalk::all_statement(statement) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name,
                    arguments,
                    access_width,
                    ..
                } = &expression.kind
                    && matches!(name.as_ref(), "load.unknown" | "load.compound")
                    && matches!(*access_width, 8 | 16)
                    && let Some(start) = frame_load_start(arguments)
                {
                    let is_assigned_value = assigned_value
                        .as_ref()
                        .is_some_and(|value| Arc::ptr_eq(value, &expression));
                    let is_packed_base = packed_base.as_ref().is_some_and(|base| {
                        // C# 按引用相等比 packedBase 与 load；Rust 侧 packed_base 是克隆值，
                        // 改按结构相等近似（同点同读的判定在形状上等价）。
                        match &base.kind {
                            SemanticExpressionKind::RuntimeIntrinsic {
                                name: base_name,
                                arguments: base_args,
                                ..
                            } => {
                                base_name.as_ref() == name.as_ref()
                                    && base_args[..] == arguments[..]
                                    && base.ty == expression.ty
                            }
                            _ => false,
                        }
                    });
                    loads.push(FrameRead {
                        start,
                        width: *access_width,
                        target: if is_assigned_value {
                            assigned_target
                        } else {
                            None
                        },
                        owner: if is_packed_base {
                            assigned_target
                        } else {
                            None
                        },
                        block: block.id,
                        index: index as i32,
                    });
                }
            }
        }
    }
    loads
}

fn frame_load_start(arguments: &[SemanticExpression]) -> Option<i64> {
    if arguments.is_empty() || !is_frame_address(&arguments[0]) {
        return None;
    }
    let base_offset = frame_offset(&arguments[0])?;
    let at = if arguments.len() > 1 {
        SemanticConstants::try_int64(&arguments[1]).unwrap_or(0)
    } else {
        0
    };
    Some(base_offset + at)
}

/// 跨调用的溅出与重读：写进去的值走得到这次读时，两边要拆一起拆。
fn spill_reload_links(
    infos: &HashMap<i32, Info>,
    method: &SemanticMethod,
    writes: &[FrameWrite],
) -> Vec<(i32, i32)> {
    let mut links: Vec<(i32, i32)> = Vec::new();
    let spills: Vec<&FrameWrite> = writes
        .iter()
        .filter(|write| is_vector_spill(write))
        .collect();
    if spills.is_empty() {
        return links;
    }
    let mut flow = FrameSlotFlow::new(method, writes);
    let reloads = frame_vector_loads(method);
    for spill in &spills {
        let Some(value) = spill.local() else {
            continue;
        };
        if !infos.contains_key(&value) {
            continue;
        }
        for reload in &reloads {
            if let Some(target) = reload.target
                && target != value
                && reload.start == spill.start
                && reload.start + reload.width as i64 == spill.end
                && infos.contains_key(&target)
                && flow.reaches(spill, reload)
            {
                links.push((value, target));
            }
        }
    }
    links
}

/// 帧上重读的那一段若被一次整颗向量写盖过、而那次写的值这一趟不拆，读它的这一网不拆。反复到不再变。
fn drop_unsplit_spill_reloads(
    split: &mut HashMap<i32, (i32, i32)>,
    components: &[Vec<i32>],
    method: &SemanticMethod,
    writes: &[FrameWrite],
) {
    let spills: Vec<&FrameWrite> = writes
        .iter()
        .filter(|write| is_vector_spill(write))
        .collect();
    if spills.is_empty() {
        return;
    }
    let reloads = frame_vector_loads(method);
    let mut flow = FrameSlotFlow::new(method, writes);
    loop {
        let mut changed = false;
        for component in components {
            if component.is_empty() || !split.contains_key(&component[0]) {
                continue;
            }
            let my_lane_bytes = split[&component[0]].1;
            let is_wide_lane = my_lane_bytes == 8;
            let reloads_unsplit = reloads.iter().any(|reload| {
                reload.owner.is_some_and(|owner| component.contains(&owner))
                    && spills.iter().any(|spill| {
                        !(is_wide_lane
                            && matches!(&spill.value.kind, SemanticExpressionKind::Constant { value, .. } if is_zero_value(value)))
                            && (spill.local().map_or(true, |value| {
                                split
                                    .get(&value)
                                    .is_none_or(|sp| sp.1 != my_lane_bytes)
                            }))
                            && flow.reaches(spill, reload)
                    })
            });
            let spilled_to_unsplit = !reloads_unsplit
                && spills.iter().any(|spill| {
                    spill
                        .local()
                        .is_some_and(|value| component.contains(&value))
                        && reloads.iter().any(|reload| {
                            (reload.target.is_none_or(|target| {
                                split.get(&target).is_none_or(|rp| rp.1 != my_lane_bytes)
                            })) && flow.reaches(spill, reload)
                        })
                });
            if !reloads_unsplit && !spilled_to_unsplit {
                continue;
            }
            if trace_rejections() {
                let members: Vec<String> = component
                    .iter()
                    .map(|member| format!("#{member}"))
                    .collect();
                let spills_desc: Vec<String> = spills
                    .iter()
                    .map(|spill| {
                        let kept = spill
                            .local()
                            .is_some_and(|local| split.contains_key(&local));
                        format!(
                            "[{},{}]#{}",
                            spill.start,
                            spill.end,
                            spill
                                .local()
                                .map_or_else(|| "?".to_string(), |local| local.to_string())
                        ) + if kept { "" } else { "!" }
                    })
                    .collect();
                let reloads_desc: Vec<String> = reloads
                    .iter()
                    .map(|reload| {
                        let kept = reload
                            .target
                            .is_some_and(|target| split.contains_key(&target));
                        format!(
                            "[{},+{}]#{}",
                            reload.start,
                            reload.width,
                            reload
                                .target
                                .map_or_else(|| "?".to_string(), |target| target.to_string())
                        ) + if kept { "" } else { "!" }
                    })
                    .collect();
                eprintln!(
                    "[lanesplit-reject] {} ← reloads an unsplit vector spill (spills {}; reloads {})",
                    members.join(","),
                    spills_desc.join(" "),
                    reloads_desc.join(" ")
                );
            }
            for member in component {
                split.remove(member);
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

/// 一条选择链的下游留成向量时，上游也得留。不拆的网在选择里读了某个要拆的网，那个网也不拆，反复到不变。
fn keep_select_chains_whole(
    split: &mut HashMap<i32, (i32, i32)>,
    components: &[Vec<i32>],
    infos: &HashMap<i32, Info>,
) {
    loop {
        let mut changed = false;
        for component in components {
            if component.is_empty() || !split.contains_key(&component[0]) {
                continue;
            }
            let touches_unsplit = infos.values().any(|other| {
                let other_id = match &other.template.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => return false,
                };
                !split.contains_key(&other_id)
                    && other
                        .select_sources
                        .iter()
                        .any(|source| component.contains(source))
            });
            if !touches_unsplit {
                continue;
            }
            if trace_rejections() {
                let members: Vec<String> = component
                    .iter()
                    .map(|member| format!("#{member}"))
                    .collect();
                eprintln!(
                    "[lanesplit-reject] {} ← half of a select chain",
                    members.join(",")
                );
            }
            for member in component {
                split.remove(member);
            }
            changed = true;
        }
        if !changed {
            break;
        }
    }
}

fn census(
    statement: &SemanticStatement,
    infos: &mut HashMap<i32, Info>,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) {
    // lane 原样写进字段 / 元素：metadata 给的目标类型就是这条 lane 的位按什么读。
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && matches!(
            target.kind,
            SemanticExpressionKind::Field { .. } | SemanticExpressionKind::ArrayElement { .. }
        )
        && let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
        && name.as_ref() == LANE_READ
        && arguments.len() == 2
        && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
    {
        let reader = info_of(infos, &arguments[0]);
        reader.use_integer |= matches!(
            target.ty,
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. }
        );
        reader.use_float |= matches!(target.ty, TypeConstraint::Float { .. });
    }

    match &statement.kind {
        SemanticStatementKind::Assign { target, value } => {
            if let SemanticExpressionKind::Local { .. } = &target.kind {
                let target_id = match &target.kind {
                    SemanticExpressionKind::Local { id, .. } => *id,
                    _ => unreachable!(),
                };
                if !is_packed_form(value, fields, context) {
                    // 别的定义（标量、调用结果…）：这颗局部不是一网 lane。
                    {
                        let info = info_of(infos, target);
                        info.mark_bad(format!("def {}", describe(value)));
                    }
                    visit(value, infos, fields, context);
                    let _ = target_id;
                    return;
                }
                {
                    let info = info_of(infos, target);
                    info.packed_def = true;
                }
                census_packed(target_id, value, infos, fields, context);
                return;
            }
            for root in SemanticExpressionWalk::roots(statement) {
                visit(&root, infos, fields, context);
            }
        }
        SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } => {
            if let Some(values) = store_values(name, arguments, *access_width) {
                let width = lane_store_width(*access_width, values.len());
                for (value, _) in &values {
                    if matches!(value.kind, SemanticExpressionKind::Local { .. }) {
                        let stored = info_of(infos, value);
                        stored.store_width = stored.store_width.max(width);
                        stored.wide_stored |= width > 4;
                        // `str s0` 写的是第 0 条 lane；`str d0` / `str q0` 写前 2 / 4 条（或 2 条 64 位 lane）。
                        if !matches!(width, 0 | 4 | 8 | 16) {
                            stored.mark_bad(format!("store width {width}"));
                        }
                        continue;
                    }
                    visit(value, infos, fields, context);
                }
                for other in store_address(name, arguments, *access_width) {
                    visit(&other, infos, fields, context);
                }
                // 底座位置上的局部（3 实参的 store.compound 两种读法之一）若其实是向量，这次写的形状就认错了。
                let address_locals: Vec<i32> = store_address(name, arguments, *access_width)
                    .iter()
                    .filter_map(|expr| match &expr.kind {
                        SemanticExpressionKind::Local { id, .. } => Some(*id),
                        _ => None,
                    })
                    .collect();
                for (value, _) in &values {
                    if let SemanticExpressionKind::Local { id, .. } = &value.kind {
                        let value_id = *id;
                        for address_id in &address_locals {
                            let stored = info_of(infos, value);
                            stored.address_peers.insert(*address_id);
                        }
                        let _ = value_id;
                    }
                }
                return;
            }
            for root in SemanticExpressionWalk::roots(statement) {
                visit(&root, infos, fields, context);
            }
        }
        _ => {
            for root in SemanticExpressionWalk::roots(statement) {
                visit(&root, infos, fields, context);
            }
        }
    }
}

/// 标量浮点运算的操作数是 sN（32 位，对应 4 字节 lane 的第 0 条）或 dN（64 位，对应 8 字节 lane 的第 0 条）。
fn scalar_float_lane_bytes(expression: &SemanticExpression) -> i32 {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return 0;
    };
    if matches!(operator.as_ref(), "+f" | "-f" | "*f" | "/f") {
        return match &expression.ty {
            TypeConstraint::Float { width: 32, .. } => 4,
            TypeConstraint::Float { width: 64, .. } => 8,
            _ => 0,
        };
    }
    if operator.as_ref() == "compare.f"
        && !matches!(&left.ty, TypeConstraint::Float { width, .. } if *width > 32)
        && !matches!(&right.ty, TypeConstraint::Float { width, .. } if *width > 32)
    {
        return 4;
    }
    0
}

/// 运行时 helper（类初始化、metadata 初始化）只收 x0。
/// NOTE(port): C# 读 `intrinsic.Operation`；Rust RuntimeIntrinsic 无 operation 字段，
/// 这里按 intrinsic 名反解 `RuntimeOperation` 近似（见文件头）。
fn is_register_blind_helper(expression: &SemanticExpression) -> bool {
    if let SemanticExpressionKind::RuntimeIntrinsic { .. } = &expression.kind {
        matches!(
            expression.runtime_operation(),
            Some(
                RuntimeOperation::ClassInit
                    | RuntimeOperation::TypeInit
                    | RuntimeOperation::MetadataInit
            )
        )
    } else {
        false
    }
}

/// 还没定签名的调用（委托、未解析的目标）。
fn is_unresolved_call(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "call.indirect" | "call.unknown")
    )
}

/// 标量位置上的一颗局部：是向量的话读的是第 0 条 lane。
fn visit_scalar(
    expression: &SemanticExpression,
    infos: &mut HashMap<i32, Info>,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
    lane_bytes: i32,
) {
    if matches!(expression.kind, SemanticExpressionKind::Local { .. }) {
        let info = info_of(infos, expression);
        info.lanes = info.lanes.max(1);
        info.max_lane_read = info.max_lane_read.max(0);
        info.note_lane_bytes(lane_bytes);
        if !matches!(expression.ty, TypeConstraint::Integer { .. }) {
            info.integer_lanes = false;
        }
        return;
    }
    visit(expression, infos, fields, context);
}

/// 一般位置上只许出现逐 lane 的读；整颗出现就不拆。
fn visit(
    expression: &SemanticExpression,
    infos: &mut HashMap<i32, Info>,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) {
    // 标量浮点二元运算：操作数是第 0 条 lane。
    if scalar_float_lane_bytes(expression) > 0 {
        let binary_lane_bytes = scalar_float_lane_bytes(expression);
        let SemanticExpressionKind::Binary { left, right, .. } = &expression.kind else {
            unreachable!()
        };
        mark_float_use(left, infos);
        visit_scalar(left, infos, fields, context, binary_lane_bytes);
        mark_float_use(right, infos);
        visit_scalar(right, infos, fields, context, binary_lane_bytes);
        return;
    }
    // ARM64 标量选择（fcsel sD, sN, sM / fcsel dD, dN, dM / csel wD, wN, wM）：操作数是向量局部时读的是第 0 条 lane。
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && matches!(name.as_ref(), "ssa.select" | "cselect")
        && arguments.len() == 3
        && (matches!(&expression.ty, TypeConstraint::Float { width: 32 | 64, .. })
            || matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32))
    {
        let condition = arguments[0].clone();
        let when_true = arguments[1].clone();
        let when_false = arguments[2].clone();
        visit(&condition, infos, fields, context);
        let select_lane_bytes = if matches!(&expression.ty, TypeConstraint::Float { width: 64, .. })
        {
            8
        } else {
            4
        };
        if matches!(&expression.ty, TypeConstraint::Float { .. }) {
            mark_float_use(&when_true, infos);
            mark_float_use(&when_false, infos);
        }
        visit_scalar(&when_true, infos, fields, context, select_lane_bytes);
        visit_scalar(&when_false, infos, fields, context, select_lane_bytes);
        return;
    }
    // 标量浮点一元运算（fneg/fabs/fsqrt sD, sN 或 dD, dN）：同样读第 0 条 lane。
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && matches!(operator.as_ref(), "-" | "neg" | "-f" | "abs" | "sqrt")
        && matches!(&expression.ty, TypeConstraint::Float { width: 32 | 64, .. })
    {
        let unary_width = match &expression.ty {
            TypeConstraint::Float { width, .. } => *width,
            _ => unreachable!(),
        };
        mark_float_use(operand, infos);
        visit_scalar(operand, infos, fields, context, unary_width / 8);
        return;
    }
    // 标量浮点转换：操作数是向量局部时只读第 0 条 lane。
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && operator.as_ref() == "float_convert"
        && (matches!(&expression.ty, TypeConstraint::Float { width: 32 | 64, .. })
            || matches!(
                &expression.ty,
                TypeConstraint::Integer { width: 32 | 64, .. }
            ))
    {
        if matches!(&expression.ty, TypeConstraint::Integer { .. }) {
            mark_float_use(operand, infos);
        }
        visit_scalar(operand, infos, fields, context, 0);
        return;
    }
    // 形参已标明是 32 位标量（含按分量拆开的 HFA 构造）：传入向量局部读第 0 条 lane。
    if let SemanticExpressionKind::Call {
        arguments: call_args,
        parameter_types: call_params,
        receiver,
        ..
    } = &expression.kind
        && !call_params.is_empty()
    {
        if let Some(receiver_expr) = receiver {
            visit(receiver_expr, infos, fields, context);
        }
        visit_call_arguments(call_args, call_params, infos, fields, context);
        return;
    }
    if let SemanticExpressionKind::NewObject {
        arguments: new_args,
        parameter_types: new_params,
        members,
        ..
    } = &expression.kind
        && members.is_empty()
        && !new_params.is_empty()
    {
        visit_call_arguments(new_args, new_params, infos, fields, context);
        return;
    }
    // 降层按分量拼出的 HFA 构造（没有填 ParameterTypes）：每一路都是 32 位 float（第 0 条 lane）。
    if let SemanticExpressionKind::NewObject {
        arguments: hfa_args,
        parameter_types,
        members,
        ..
    } = &expression.kind
        && members.is_empty()
        && parameter_types.is_empty()
        && let Some(hfa) = hfa_float_fields(&expression.ty, fields, context, true)
        && hfa.len() == hfa_args.len()
    {
        for argument in hfa_args.iter() {
            mark_float_use(argument, infos);
            visit_scalar(argument, infos, fields, context, 4);
        }
        return;
    }
    // 返回 float / double / int 的方法把向量寄存器交出去：调用方读 s0 / d0 / w0，是第 0 条 lane（标量视图），不是整颗。
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "abi.return_cast"
        && arguments.len() == 1
        && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
        && (matches!(&expression.ty, TypeConstraint::Float { width: 32 | 64, .. })
            || matches!(&expression.ty, TypeConstraint::Integer { width, .. } if *width <= 32))
    {
        let returned = arguments[0].clone();
        let lane_bytes = if matches!(&expression.ty, TypeConstraint::Float { width: 64, .. }) {
            8
        } else {
            4
        };
        visit_scalar(&returned, infos, fields, context, lane_bytes);
        return;
    }
    // 只收 x0 的运行时 helper：v0、v1… 里的值不是它读的。
    if is_register_blind_helper(expression) {
        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind
            && !arguments.is_empty()
        {
            let first = arguments[0].clone();
            visit(&first, infos, fields, context);
        }
        return;
    }
    // 还没定签名的调用：多半不是实参，最多读到第 0 条 lane（sN 视图），不算整颗使用。
    if is_unresolved_call(expression) {
        if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &expression.kind {
            for argument in arguments.iter() {
                visit_scalar(argument, infos, fields, context, 0);
            }
        }
        return;
    }
    // arm64.faddp：成对相加，读前两条 lane。
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name, arguments, ..
    } = &expression.kind
        && name.as_ref() == "arm64.faddp"
        && arguments.len() == 1
        && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
        && matches!(&expression.ty, TypeConstraint::Float { width: 32 | 64, .. })
    {
        let faddp_bits = match &expression.ty {
            TypeConstraint::Float { width, .. } => *width,
            _ => unreachable!(),
        };
        let faddp_info = info_of(infos, &arguments[0]);
        let faddp_bytes = faddp_bits / 8;
        faddp_info.note_lane_bytes(faddp_bytes);
        faddp_info.lanes = faddp_info.lanes.max(2);
        faddp_info.lane_read_flag = true;
        faddp_info.max_lane_read = faddp_info.max_lane_read.max(1);
        faddp_info.word_lane_read |= faddp_bytes == 4;
        faddp_info.wide_lane_read |= faddp_bytes == 8;
        faddp_info.integer_lanes = false;
        faddp_info.use_float = true;
        return;
    }
    // load.compound_part(v, k)：逐 lane 读。
    if let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        arguments,
        access_width,
        ..
    } = &expression.kind
        && name.as_ref() == LANE_READ
        && arguments.len() == 2
        && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
    {
        let local_expr = arguments[0].clone();
        let index_expr = arguments[1].clone();
        let read_bytes = if matches!(*access_width, 4 | 8) {
            *access_width
        } else if matches!(
            expression.ty,
            TypeConstraint::Float { width: 64, .. } | TypeConstraint::Integer { width: 64, .. }
        ) {
            8
        } else if matches!(
            expression.ty,
            TypeConstraint::Float { width: 32, .. } | TypeConstraint::Integer { width: 32 | 1, .. }
        ) {
            4
        } else {
            0
        };
        let max_read_lane = if read_bytes == 8 { 1 } else { 3 };
        let lane_ok = SemanticConstants::try_int64(&index_expr)
            .is_some_and(|lane| lane >= 0 && lane <= max_read_lane as i64)
            && is_lane_scalar(&expression.ty);
        if !lane_ok {
            let info = info_of(infos, &local_expr);
            info.mark_bad(format!("lane read {}", expression.ty.variant_name()));
            return;
        }
        let lane = SemanticConstants::try_int64(&index_expr).unwrap() as i32;
        let info = info_of(infos, &local_expr);
        info.note_lane_bytes(read_bytes);
        info.lanes = info.lanes.max(lane + 1);
        info.lane_read_flag = true;
        info.max_lane_read = info.max_lane_read.max(lane);
        info.word_lane_read |= *access_width == 4;
        info.wide_lane_read |= *access_width == 8;
        if !matches!(expression.ty, TypeConstraint::Integer { .. }) {
            info.integer_lanes = false;
        }
        return;
    }
    if matches!(expression.kind, SemanticExpressionKind::Local { .. }) {
        let info = info_of(infos, expression);
        info.mark_bad("whole use".to_string());
        return;
    }
    record_operand_use(expression, infos);
    for child in SemanticExpressionWalk::children(expression) {
        visit(&child, infos, fields, context);
    }
}

fn mark_float_use(operand: &SemanticExpression, infos: &mut HashMap<i32, Info>) {
    let used_owned: Option<SemanticExpression> =
        if matches!(operand.kind, SemanticExpressionKind::Local { .. }) {
            Some(operand.clone())
        } else if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &operand.kind
            && name.as_ref() == LANE_READ
            && arguments.len() == 2
            && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
        {
            Some(arguments[0].clone())
        } else {
            None
        };
    if let Some(used) = used_owned {
        let info = info_of(infos, &used);
        info.use_float = true;
    }
}

fn is_scalar_lane_parameter(parameter: &TypeConstraint) -> bool {
    matches!(parameter, TypeConstraint::Float { width: 32, .. })
        || matches!(parameter, TypeConstraint::Integer { width, .. } if *width <= 32)
}

fn visit_call_arguments(
    arguments: &[SemanticExpression],
    parameters: &[TypeConstraint],
    infos: &mut HashMap<i32, Info>,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) {
    for (index, argument) in arguments.iter().enumerate() {
        if index < parameters.len() && is_scalar_lane_parameter(&parameters[index]) {
            if matches!(parameters[index], TypeConstraint::Float { width: 32, .. }) {
                mark_float_use(argument, infos);
            }
            visit_scalar(argument, infos, fields, context, 4);
        } else {
            visit(argument, infos, fields, context);
        }
    }
}

fn census_packed(
    target_id: i32,
    value: &SemanticExpression,
    infos: &mut HashMap<i32, Info>,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) {
    let mut current: SemanticExpression = value.clone();
    let has_inserts = matches!(
        &current.kind,
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == LANE_WRITE
    );
    if has_inserts {
        let info = infos.get_mut(&target_id).expect("census 已建 Info");
        info.non_hfa_def = true;
    }
    // insert 链逐层剥：每一层记一次 lane 写。
    loop {
        let (insert_access_width, inner, index_expr, lane_expr) =
            if let SemanticExpressionKind::RuntimeIntrinsic {
                name,
                arguments,
                access_width,
                ..
            } = &current.kind
                && name.as_ref() == LANE_WRITE
                && arguments.len() == 3
            {
                (
                    *access_width,
                    arguments[0].clone(),
                    arguments[1].clone(),
                    arguments[2].clone(),
                )
            } else {
                break;
            };
        // lane 上做位运算：这是整颗向量的掩码写法，不拆；掩码的来源也留成向量。
        let lane_has_bitwise = SemanticExpressionWalk::all(Some(&Arc::new(lane_expr.clone())))
            .iter()
            .any(|item| {
                matches!(&item.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "&" | "|" | "^"))
                    || matches!(&item.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "~")
            });
        if lane_has_bitwise {
            {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.mark_bad("bitwise lane".to_string());
            }
            for source in SemanticExpressionWalk::all(Some(&Arc::new(lane_expr.clone()))) {
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } = &source.kind
                    && name.as_ref() == LANE_READ
                    && arguments.len() == 2
                    && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
                {
                    let masked = arguments[0].clone();
                    let info = info_of(infos, &masked);
                    info.mark_bad("feeds a bitwise lane".to_string());
                }
            }
            visit(&current, infos, fields, context);
            return;
        }
        let write_bytes = if matches!(insert_access_width, 4 | 8) {
            insert_access_width
        } else if matches!(
            lane_expr.ty,
            TypeConstraint::Float { width: 64, .. } | TypeConstraint::Integer { width: 64, .. }
        ) {
            8
        } else if matches!(
            lane_expr.ty,
            TypeConstraint::Float { width: 32, .. } | TypeConstraint::Integer { width: 32 | 1, .. }
        ) {
            4
        } else {
            0
        };
        let max_write_lane = if write_bytes == 8 { 1 } else { 3 };
        let lane_index_ok = SemanticConstants::try_int64(&index_expr)
            .is_some_and(|at| at >= 0 && at <= max_write_lane as i64)
            && is_lane_scalar(&lane_expr.ty);
        if !lane_index_ok {
            // 这条语句不拆：它里面整颗读的局部也拆不得，拆了就成了读一颗没有定义的值。
            {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.mark_bad(format!("insert lane {}", lane_expr.ty.variant_name()));
            }
            visit(&current, infos, fields, context);
            return;
        }
        let at = SemanticConstants::try_int64(&index_expr).unwrap() as i32;
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &lane_expr.kind
            && name.as_ref() == LANE_READ
            && arguments.len() == 2
            && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
        {
            let inserted = arguments[0].clone();
            let info = info_of(infos, &inserted);
            info.lane_inserted = true;
        }
        {
            let info = infos.get_mut(&target_id).expect("census 已建 Info");
            info.note_lane_bytes(write_bytes);
            info.lanes = info.lanes.max(at + 1);
            info.built_lanes = info.built_lanes.max(at + 1);
        }
        if !matches!(lane_expr.ty, TypeConstraint::Integer { .. }) {
            let info = infos.get_mut(&target_id).expect("census 已建 Info");
            info.integer_lanes = false;
        }
        // 位选择（bsl / bit / bif）只搬位，不算整数 lane 的证据。
        let is_bit_select = matches!(
            &lane_expr.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "arm64.bsl" | "arm64.bit" | "arm64.bif")
        );
        if !matches!(lane_expr.kind, SemanticExpressionKind::Constant { .. }) && !is_bit_select {
            let info = infos.get_mut(&target_id).expect("census 已建 Info");
            info.def_integer |= matches!(lane_expr.ty, TypeConstraint::Integer { .. });
            info.def_float |= matches!(lane_expr.ty, TypeConstraint::Float { .. });
        }
        if !is_pass_through_lane(&lane_expr) {
            let info = infos.get_mut(&target_id).expect("census 已建 Info");
            info.computed = true;
        }
        if SemanticExpressionWalk::all(Some(&Arc::new(lane_expr.clone())))
            .iter()
            .any(|item| {
                matches!(&item.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if is_select_or_compare(name))
            })
        {
            let selected_ids: Vec<i32> = SemanticExpressionWalk::all(Some(&Arc::new(lane_expr.clone())))
                .iter()
                .filter_map(|source| {
                    if let SemanticExpressionKind::RuntimeIntrinsic {
                        name,
                        arguments,
                        ..
                    } = &source.kind
                        && name.as_ref() == LANE_READ
                        && arguments.len() == 2
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[0].kind
                    {
                        Some(*id)
                    } else {
                        None
                    }
                })
                .collect();
            let info = infos.get_mut(&target_id).expect("census 已建 Info");
            for selected_id in selected_ids {
                info.select_sources.insert(selected_id);
            }
        }
        visit_scalar(&lane_expr, infos, fields, context, write_bytes);
        current = inner;
    }

    match &current.kind {
        SemanticExpressionKind::Local { id: peer_id, .. } => {
            let peer_id = *peer_id;
            let peer_expr = current.clone();
            {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.peers.insert(peer_id);
            }
            let other = info_of(infos, &peer_expr);
            other.peers.insert(target_id);
        }
        SemanticExpressionKind::RuntimeIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } if matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup") && arguments.len() == 1 => {
            let splat = arguments[0].clone();
            let splat_access_width = *access_width;
            {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.non_hfa_def = true;
                info.note_lane_bytes(splat_access_width);
            }
            if !is_lane_scalar(&splat.ty)
                && !matches!(splat.kind, SemanticExpressionKind::Constant { .. })
            {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.mark_bad(format!("splat {}", splat.ty.variant_name()));
            }
            visit(&splat, infos, fields, context);
        }
        SemanticExpressionKind::RuntimeIntrinsic { .. } => {
            if let SemanticExpressionKind::RuntimeIntrinsic { name, .. } = &current.kind
                && let Some(width) = vector_load_width(&current)
            {
                let _ = name;
                {
                    let info = infos.get_mut(&target_id).expect("census 已建 Info");
                    info.non_hfa_def = true;
                    info.load_width = info.load_width.max(width);
                }
                // 读整颗留着、各 lane 从它取，地址怎么写都不用改。
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &current.kind {
                    for argument in arguments.iter() {
                        visit(argument, infos, fields, context);
                    }
                }
            } else {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.mark_bad(format!("base {}", describe(&current)));
                visit(&current, infos, fields, context);
            }
        }
        SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Unknown { .. } => {
            let info = infos.get_mut(&target_id).expect("census 已建 Info");
            info.non_hfa_def = true;
        }
        SemanticExpressionKind::Field { receiver, .. }
            if PartialReadEvidence::read(&current.evidence).is_some() =>
        {
            let partial_width = PartialReadEvidence::read(&current.evidence).unwrap();
            let partial_lane_bytes =
                partial_read_lane_bytes(&current.ty, partial_width, fields, context);
            {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.non_hfa_def = true;
                info.note_lane_bytes(partial_lane_bytes);
                if partial_lane_bytes > 0 {
                    info.lanes = info.lanes.max(partial_width / partial_lane_bytes);
                }
                info.load_width = info.load_width.max(partial_width);
            }
            if let Some(owner) = receiver {
                let owner_expr = (**owner).clone();
                visit(&owner_expr, infos, fields, context);
            }
        }
        SemanticExpressionKind::Field { receiver, .. }
            if hfa_float_fields(&current.ty, fields, context, false).is_some() =>
        {
            let hfa_len = hfa_float_fields(&current.ty, fields, context, false)
                .expect("checked above")
                .len() as i32;
            {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.hfa_field_def = true;
                info.note_lane_bytes(4);
                info.lanes = info.lanes.max(hfa_len);
                info.def_float = true;
            }
            if let Some(owner) = receiver {
                let owner_expr = (**owner).clone();
                visit(&owner_expr, infos, fields, context);
            }
        }
        SemanticExpressionKind::Parameter { .. }
            if matches!(current.ty, TypeConstraint::ManagedValue { .. }) =>
        {
            let info = infos.get_mut(&target_id).expect("census 已建 Info");
            info.non_hfa_def = true;
            info.note_lane_bytes(4);
            info.lanes = info.lanes.max(2);
        }
        _ if is_single_scalar(&current) => {
            {
                let info = infos.get_mut(&target_id).expect("census 已建 Info");
                info.non_hfa_def = true;
                info.note_lane_bytes(4);
                info.def_float = true;
            }
            let scalar = current.clone();
            visit_scalar(&scalar, infos, fields, context, 0);
        }
        _ => {
            let info = infos.get_mut(&target_id).expect("census 已建 Info");
            info.mark_bad(format!("base {}", describe(&current)));
            visit(&current, infos, fields, context);
        }
    }
}

/// lane 当一次运算的操作数读：运算的类型就是这条 lane 的位按什么读。
fn record_operand_use(parent: &SemanticExpression, infos: &mut HashMap<i32, Info>) {
    let integer: Option<bool> = match &parent.kind {
        SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "float_convert" => {
            match &parent.ty {
                TypeConstraint::Float { width: 32, .. } => Some(true),
                TypeConstraint::Integer { .. } => Some(false),
                _ => None,
            }
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "arm64.bsl" | "arm64.bit" | "arm64.bif") =>
        {
            None
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref().starts_with("arm64.fcm") =>
        {
            Some(false)
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if name.as_ref().starts_with("arm64.cm") =>
        {
            Some(true)
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(
                name.as_ref(),
                LANE_READ | LANE_WRITE | "arm64.lane_splat" | "arm64.dup"
            ) =>
        {
            None
        }
        SemanticExpressionKind::RuntimeIntrinsic { .. }
        | SemanticExpressionKind::Binary { .. }
        | SemanticExpressionKind::Unary { .. } => match &parent.ty {
            TypeConstraint::Integer { .. } | TypeConstraint::Enum { .. } => Some(true),
            TypeConstraint::Float { width: 32, .. } => Some(false),
            _ => None,
        },
        _ => None,
    };
    let Some(is_integer) = integer else {
        return;
    };
    for child in SemanticExpressionWalk::children(parent) {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &child.kind
            && name.as_ref() == LANE_READ
            && arguments.len() == 2
            && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
        {
            let read_expr = arguments[0].clone();
            let info = info_of(infos, &read_expr);
            info.use_integer |= is_integer;
            info.use_float |= !is_integer;
        }
    }
}

fn is_select_or_compare(name: &str) -> bool {
    matches!(name, "arm64.bsl" | "arm64.bit" | "arm64.bif")
        || name.starts_with("arm64.fcm")
        || name.starts_with("arm64.cm")
}

/// 写进 sN 的单精度标量：类型是 32 位 float，又不是宽向量写法。
fn is_single_scalar(expression: &SemanticExpression) -> bool {
    matches!(&expression.ty, TypeConstraint::Float { width: 32, .. })
        && !matches!(expression.kind, SemanticExpressionKind::Local { .. })
        && !matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. }
                if matches!(name.as_ref(), LANE_WRITE | "load.compound" | "arm64.lane_splat" | "arm64.dup")
        )
        && !matches!(
            &expression.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, access_width, .. }
                if name.as_ref() == "load.unknown" && *access_width != 4
        )
        && !WideAccessEvidence::read(&expression.evidence).is_some_and(|(width, _)| width > 4)
}

fn describe(expression: &SemanticExpression) -> String {
    match &expression.kind {
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } => name.to_string(),
        SemanticExpressionKind::Call { display_name, .. } => format!("call {display_name}"),
        _ => expression.ty.variant_name().to_string(),
    }
}

/// 整颗向量的写法：insert 链、拷贝、零、广播、一条 8 / 16 字节的读；以及写 sN 的单精度标量。
fn is_packed_form(
    value: &SemanticExpression,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> bool {
    if is_single_scalar(value) {
        return true;
    }
    match &value.kind {
        // 只读了结构体字段的前两条 lane：这次读就是这两条 lane，不是整颗值。
        SemanticExpressionKind::Field { .. }
            if PartialReadEvidence::read(&value.evidence).is_some() =>
        {
            true
        }
        // 2/4-float HFA 字段：若经 φ 与非 HFA 打包读汇入同一网，按字段分量拆开；纯 HFA 字段网由 Components 保持不拆。
        SemanticExpressionKind::Field { .. }
            if hfa_float_fields(&value.ty, fields, context, false).is_some() =>
        {
            true
        }
        SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == LANE_WRITE => {
            true
        }
        SemanticExpressionKind::Local { .. } => true,
        // φ 上没定义的那一路：哪条 lane 都没定义，不妨碍别的路按 lane 拆。
        SemanticExpressionKind::Unknown { .. } => true,
        SemanticExpressionKind::Constant {
            value: const_value, ..
        } => is_zero_value(const_value) || try_bits(const_value).is_some(),
        SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } if matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup") && arguments.len() == 1 => {
            true
        }
        SemanticExpressionKind::RuntimeIntrinsic { .. } => vector_load_width(value).is_some(),
        _ => false,
    }
}

/// 局部读取大结构体前 8/16 字节时推断 lane 宽度：前 16 字节恰由两个 64 位字段铺满时为 8，否则为 4。
fn partial_read_lane_bytes(
    ty: &TypeConstraint,
    partial_width: i32,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
) -> i32 {
    if partial_width == 16
        && let Some(fields) = fields
        && let TypeConstraint::ManagedValue { ty: key, .. } = ty
        && let Some(first) = fields.find_instance_field(key, 0, Some(context))
        && matches!(
            first.ty,
            TypeConstraint::Float { width: 64, .. } | TypeConstraint::Integer { width: 64, .. }
        )
        && let Some(second) = fields.find_instance_field(key, 8, Some(context))
        && matches!(
            second.ty,
            TypeConstraint::Float { width: 64, .. } | TypeConstraint::Integer { width: 64, .. }
        )
    {
        return 8;
    }
    4
}

/// 正好由 2 / 4（或开启 allowTriple 时 3）个紧挨着的 32 位 float 字段铺满的 HFA 值类型：按偏移返回字段键。
fn hfa_float_fields(
    ty: &TypeConstraint,
    fields: Option<&dyn IInstanceFieldLookup>,
    context: &TypeKey,
    allow_triple: bool,
) -> Option<Vec<FieldKey>> {
    let fields = fields?;
    let TypeConstraint::ManagedValue { ty: key, .. } = ty else {
        return None;
    };
    if fields.is_value_type(key, Some(context)) != Some(true) {
        return None;
    }
    let size = fields.unboxed_instance_size(key, Some(context))?;
    let size_ok = size == 8 || size == 16 || (allow_triple && size == 12);
    if !size_ok {
        return None;
    }
    let layout = fields.value_type_instance_fields(key, Some(context))?;
    if layout.len() as i32 * 4 != size {
        return None;
    }
    let mut ordered: Vec<ValueTypeField> = layout.iter().cloned().collect();
    ordered.sort_by_key(|field| field.offset);
    let mut keys: Vec<FieldKey> = Vec::with_capacity(ordered.len());
    for (index, field) in ordered.iter().enumerate() {
        if field.offset != index as i32 * 4
            || !matches!(field.ty, TypeConstraint::Float { width: 32, .. })
        {
            return None;
        }
        keys.push(field.key.clone());
    }
    Some(keys)
}

/// 一次读进整颗 d / q 寄存器。
fn vector_load_width(expression: &SemanticExpression) -> Option<i32> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name, access_width, ..
    } = &expression.kind
    else {
        return None;
    };
    match name.as_ref() {
        "load.unknown" if matches!(*access_width, 8 | 16) => Some(*access_width),
        "load.unknown" if *access_width == 0 => match &expression.ty {
            TypeConstraint::Float { width, .. } if matches!(*width, 64 | 128) => Some(*width / 8),
            _ => None,
        },
        "load.compound"
            if *access_width == 16
                && !matches!(expression.ty, TypeConstraint::ManagedReference { .. }) =>
        {
            Some(16)
        }
        "load.compound"
            if *access_width == 0
                && matches!(&expression.ty, TypeConstraint::Float { width: 128, .. }) =>
        {
            Some(16)
        }
        _ => None,
    }
}

fn is_zero_value(value: &ConstValue) -> bool {
    match value {
        ConstValue::F32(single) => *single == 0.0 && !single.is_sign_negative(),
        ConstValue::F64(wide) => *wide == 0.0 && !wide.is_sign_negative(),
        ConstValue::U64(bits) => *bits == 0,
        ConstValue::I64(bits) => *bits == 0,
        ConstValue::I32(bits) => *bits == 0,
        ConstValue::U32(bits) => *bits == 0,
        ConstValue::I16(bits) => *bits == 0,
        ConstValue::U16(bits) => *bits == 0,
        ConstValue::I8(bits) => *bits == 0,
        ConstValue::U8(bits) => *bits == 0,
        _ => false,
    }
}

/// 寄存器里的一串位（整数装着的立即数）；浮点值的常量不是位模式。
fn try_bits(value: &ConstValue) -> Option<u64> {
    match value {
        ConstValue::U64(unsigned) => Some(*unsigned),
        ConstValue::I64(signed) => Some(*signed as u64),
        ConstValue::U32(unsigned) => Some(*unsigned as u64),
        ConstValue::I32(signed) => Some(*signed as u32 as u64),
        _ => None,
    }
}

fn is_lane_scalar(ty: &TypeConstraint) -> bool {
    matches!(ty, TypeConstraint::Float { width: 32 | 64, .. })
        || matches!(
            ty,
            TypeConstraint::Integer {
                width: 64 | 32 | 1,
                ..
            }
        )
        || matches!(ty, TypeConstraint::Unknown { .. })
}

/// lane 上只是搬过来的值（另一颗向量的同一条 lane、常量、一次读）：不算这一网有运算。
fn is_pass_through_lane(lane: &SemanticExpression) -> bool {
    matches!(lane.kind, SemanticExpressionKind::Constant { .. })
        || matches!(
            &lane.kind,
            SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), LANE_READ | "load.unknown")
        )
}

/// 拷贝 / insert 底座连起来的一网要么整网拆、要么都不动。
fn try_force_width(
    forced: &mut HashMap<i32, i32>,
    conflicts: &mut HashSet<i32>,
    id: i32,
    lane_bytes: i32,
) -> bool {
    if conflicts.contains(&id) {
        return false;
    }
    match forced.get(&id) {
        None => {
            forced.insert(id, lane_bytes);
            true
        }
        Some(existing) if *existing != lane_bytes => {
            forced.remove(&id);
            conflicts.insert(id);
            true
        }
        Some(_) => false,
    }
}

/// 拷贝 / insert 底座连起来的一网要么整网拆、要么都不动。
/// 返回 (split 表, 接受的组件列表)。
fn components(
    infos: &mut HashMap<i32, Info>,
    forced: &HashMap<i32, i32>,
    forced_conflicts: &HashSet<i32>,
) -> (HashMap<i32, (i32, i32)>, Vec<Vec<i32>>) {
    let mut result: HashMap<i32, (i32, i32)> = HashMap::new();
    let mut accepted: Vec<Vec<i32>> = Vec::new();
    let mut seen: HashSet<i32> = HashSet::new();
    let starts: Vec<i32> = infos.keys().copied().collect();
    for start in starts {
        // 没有向量写法定义的局部不当起点，但仍要能被别的起点连进网里（它会让整网作废）。
        let start_packed = infos.get(&start).is_some_and(|info| info.packed_def);
        if !start_packed || !seen.insert(start) {
            continue;
        }
        let mut component: Vec<i32> = vec![start];
        let mut index = 0;
        while index < component.len() {
            let current = component[index];
            let peers: Vec<i32> = infos
                .get(&current)
                .map(|info| info.peers.iter().copied().collect())
                .unwrap_or_default();
            for peer in peers {
                if seen.insert(peer) {
                    component.push(peer);
                }
            }
            index += 1;
        }

        if component.iter().any(|id| forced_conflicts.contains(id)) {
            continue;
        }

        let mut distinct_widths: Vec<i32> = Vec::new();
        for id in &component {
            if let Some(info) = infos.get(id)
                && info.lane_bytes > 0
                && !distinct_widths.contains(&info.lane_bytes)
            {
                distinct_widths.push(info.lane_bytes);
            }
            if let Some(forced_bytes) = forced.get(id)
                && *forced_bytes > 0
                && !distinct_widths.contains(forced_bytes)
            {
                distinct_widths.push(*forced_bytes);
            }
        }
        if distinct_widths.len() > 1 {
            if trace_rejections() {
                let members: Vec<String> = component.iter().map(|id| format!("#{id}")).collect();
                eprintln!(
                    "[lanesplit-reject] {} ← mixed lane widths",
                    members.join(",")
                );
            }
            continue;
        }

        let lane_bytes = if distinct_widths.len() == 1 {
            distinct_widths[0]
        } else {
            4
        };
        let member_ids = component.clone();
        let max_lane_of =
            |infos: &HashMap<i32, Info>, ids: &[i32], pick: &dyn Fn(&Info) -> i32| -> i32 {
                ids.iter()
                    .filter_map(|id| infos.get(id))
                    .map(|info| pick(info))
                    .max()
                    .unwrap_or(0)
            };
        let any_member =
            |infos: &HashMap<i32, Info>, ids: &[i32], pick: &dyn Fn(&Info) -> bool| -> bool {
                ids.iter()
                    .filter_map(|id| infos.get(id))
                    .any(|info| pick(info))
            };
        let accepted_by_lane_width = if lane_bytes == 8 {
            any_member(&infos, &member_ids, &|member| {
                member.computed
                    || forced.contains_key(&match &member.template.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => -1,
                    })
                    || (member.wide_lane_read
                        && (max_lane_of(&infos, &member_ids, &|peer| peer.max_lane_read) >= 1
                            || any_member(&infos, &member_ids, &|peer| peer.lane_inserted)))
            }) && (max_lane_of(&infos, &member_ids, &|peer| peer.built_lanes) >= 2
                || max_lane_of(&infos, &member_ids, &|peer| peer.max_lane_read) >= 1
                || max_lane_of(&infos, &member_ids, &|peer| peer.load_width) == 16
                || max_lane_of(&infos, &member_ids, &|peer| peer.store_width) == 16)
        } else {
            any_member(&infos, &member_ids, &|member| {
                member.computed
                    || forced.contains_key(&match &member.template.kind {
                        SemanticExpressionKind::Local { id, .. } => *id,
                        _ => -1,
                    })
                    // 整网都只读第 0 条 lane、也没插进别的向量的就是一个标量：拆了只是多三个 0。
                    || (member.word_lane_read
                        && (max_lane_of(&infos, &member_ids, &|peer| peer.max_lane_read) >= 1
                            || any_member(&infos, &member_ids, &|peer| peer.lane_inserted)))
                    // 写 sN 的标量按 q 溅出去：寄存器里其余 lane 是 0，溅出去的是一颗向量。
                    || (member.wide_stored
                        && member.def_float
                        && (max_lane_of(&infos, &member_ids, &|peer| peer.max_lane_read) >= 1
                            || any_member(&infos, &member_ids, &|peer| {
                                peer.lane_inserted || peer.built_lanes >= 2
                            })))
                    || (member.lane_read_flag
                        && member.max_lane_read
                            >= (max_lane_of(&infos, &member_ids, &|peer| peer.load_width) / 8).max(1))
            })
        };
        // 纯搬运（ldr q; str q 抄一段结构体，没有一处按 lane 读、也没有算出来的 lane）不拆。
        let any_bad_or_unpacked = any_member(&infos, &member_ids, &|member| {
            member.bad || !member.packed_def
        });
        let any_hfa_only = any_member(&infos, &member_ids, &|member| member.hfa_field_def)
            && !any_member(&infos, &member_ids, &|member| member.non_hfa_def);
        let any_address_peer_packed = member_ids.iter().any(|id| {
            infos.get(id).is_some_and(|info| {
                info.address_peers
                    .iter()
                    .any(|address| infos.get(address).is_some_and(|peer| peer.packed_def))
            })
        });
        if any_bad_or_unpacked || any_hfa_only || !accepted_by_lane_width || any_address_peer_packed
        {
            if trace_rejections() {
                let any_computed_or_lane_read = any_member(&infos, &member_ids, &|member| {
                    member.computed || member.lane_read_flag
                });
                if any_computed_or_lane_read {
                    let culprit = component.iter().find_map(|id| {
                        let info = infos.get(id)?;
                        if info.bad || !info.packed_def {
                            Some((
                                *id,
                                info.reason
                                    .clone()
                                    .unwrap_or_else(|| "no packed def".to_string()),
                            ))
                        } else {
                            None
                        }
                    });
                    let members: Vec<String> =
                        component.iter().map(|id| format!("#{id}")).collect();
                    let (culprit_id, culprit_reason) = match &culprit {
                        Some((id, reason)) => (id.to_string(), reason.clone()),
                        None => ("?".to_string(), "address".to_string()),
                    };
                    eprintln!(
                        "[lanesplit-reject] {} ← #{}: {}",
                        members.join(","),
                        culprit_id,
                        culprit_reason
                    );
                }
            }
            continue;
        }

        let lanes = max_lane_of(&infos, &member_ids, &|member| member.lanes).max(
            (max_lane_of(&infos, &member_ids, &|member| member.load_width) / lane_bytes)
                .max(max_lane_of(&infos, &member_ids, &|member| member.store_width) / lane_bytes),
        );
        let count = if lane_bytes == 8 {
            if lanes <= 2 { 2 } else { 0 }
        } else if lanes <= 2 {
            2
        } else if lanes <= 4 {
            4
        } else {
            0
        };
        if count == 0 {
            continue;
        }

        // lane 的类型按定义里写进去的值定：读侧 compound_part 一律标成 float，说明不了什么。
        let integer_defs = any_member(&infos, &member_ids, &|member| member.def_integer);
        let float_defs = any_member(&infos, &member_ids, &|member| member.def_float);
        let integer_uses = any_member(&infos, &member_ids, &|member| member.use_integer);
        let float_uses = any_member(&infos, &member_ids, &|member| member.use_float);
        // 定义只给了位（常量广播、整颗读、拷贝）时 lane 按什么读由写到哪里定；既写进整数又当 float 用的说不清，不拆。
        if !integer_defs && !float_defs && integer_uses && float_uses {
            if trace_rejections() {
                let members: Vec<String> = component.iter().map(|id| format!("#{id}")).collect();
                eprintln!(
                    "[lanesplit-reject] {} ← bit lanes used as both integer and float",
                    members.join(",")
                );
            }
            continue;
        }

        let integer_lanes = integer_defs || (!float_defs && integer_uses);
        if integer_defs && float_defs {
            if trace_rejections() {
                let members: Vec<String> = component.iter().map(|id| format!("#{id}")).collect();
                eprintln!(
                    "[lanesplit-reject] {} ← mixed integer / float lanes",
                    members.join(",")
                );
            }
            continue;
        }

        for id in &component {
            if let Some(info) = infos.get_mut(id) {
                info.integer_lanes = integer_lanes;
            }
            result.insert(*id, (count, lane_bytes));
        }
        accepted.push(component);
    }
    (result, accepted)
}

/// 写进内存的值（实参在底座之前）与各自在写里的字节位移；不是这几种写时为 None。
fn store_values(
    name: &str,
    arguments: &[SemanticExpression],
    access_width: i32,
) -> Option<Vec<(SemanticExpression, i64)>> {
    let width = access_width.max(0);
    let is_const =
        |expr: &SemanticExpression| matches!(expr.kind, SemanticExpressionKind::Constant { .. });
    match (name, arguments.len()) {
        ("store.unknown", 2) => Some(vec![(arguments[0].clone(), 0)]),
        ("store.unknown", 3) if is_const(&arguments[2]) => Some(vec![(arguments[0].clone(), 0)]),
        ("store.compound", 2) => Some(vec![(arguments[0].clone(), 0)]),
        ("store.compound", 3) if is_const(&arguments[2]) => Some(vec![(arguments[0].clone(), 0)]),
        ("store.compound", 3) if width > 0 => Some(vec![
            (arguments[0].clone(), 0),
            (arguments[1].clone(), (width / 2) as i64),
        ]),
        ("store.compound", 4) if width > 0 && is_const(&arguments[3]) => Some(vec![
            (arguments[0].clone(), 0),
            (arguments[1].clone(), (width / 2) as i64),
        ]),
        _ => None,
    }
}

/// 每一路写的宽度：成对写的 `AccessWidth` 是两路的总宽（`stp d3, d4` 是 16，第二路在 +8）。
fn lane_store_width(access_width: i32, value_count: usize) -> i32 {
    access_width / (value_count.max(1) as i32)
}

fn store_address(
    name: &str,
    arguments: &[SemanticExpression],
    access_width: i32,
) -> Vec<SemanticExpression> {
    let skip = store_values(name, arguments, access_width)
        .map(|values| values.len())
        .unwrap_or(0);
    arguments.iter().skip(skip).cloned().collect()
}

/// 地址是否为帧地址的一部分（栈上 spill 的帧读/写）。
fn is_frame_address(address: &SemanticExpression) -> bool {
    match &address.kind {
        SemanticExpressionKind::Local {
            preferred_name: Some(name),
            ..
        } => matches!(name.as_ref(), "sp" | "x29" | "fp"),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => {
            (matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && is_frame_address(right))
                || (matches!(right.kind, SemanticExpressionKind::Constant { .. })
                    && is_frame_address(left))
        }
        _ => false,
    }
}

fn lane_zero(element: &TypeConstraint, evidence: &EvidenceSet) -> SemanticExpression {
    match element {
        TypeConstraint::Float { width: 64, .. } => {
            SemanticExpression::constant(ConstValue::F64(0.0), element.clone(), evidence.clone())
        }
        TypeConstraint::Float { .. } => {
            SemanticExpression::constant(ConstValue::F32(0.0), element.clone(), evidence.clone())
        }
        _ => SemanticExpression::constant(ConstValue::I64(0), element.clone(), evidence.clone()),
    }
}

/// C# 内嵌 `Rewriter` 类。
struct Rewriter<'a> {
    lanes: HashMap<i32, Vec<SemanticExpression>>,
    lane_widths: HashMap<i32, i32>,
    next_id: std::cell::Cell<i32>,
    fields: Option<&'a dyn IInstanceFieldLookup>,
    context: TypeKey,
}

impl<'a> Rewriter<'a> {
    fn rewrite(&self, statement: &SemanticStatement) -> Vec<SemanticStatement> {
        if let SemanticStatementKind::Assign { target, value } = &statement.kind
            && let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind
            && let Some(target_lanes) = self.lanes.get(target_id)
        {
            let lane_bytes = self.lane_widths[target_id];
            return self.define(target_lanes, lane_bytes, value, &target.evidence.clone());
        }
        if let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
            && let Some(values) = store_values(name, arguments, *access_width)
            && values.iter().any(|(value, _)| {
                matches!(&value.kind, SemanticExpressionKind::Local { id, .. } if self.lanes.contains_key(id))
            })
        {
            return self.split_store(statement, name, arguments, *access_width, &values);
        }
        let rewritten =
            SemanticExpressionRewrite::statement(statement, &|node| self.lane(node), false);
        vec![rewritten]
    }

    fn lane(&self, node: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        // arm64.faddp：成对相加换成标量加（lane 宽对得上时）。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
            && name.as_ref() == "arm64.faddp"
            && arguments.len() == 1
            && let SemanticExpressionKind::Local { id: faddp_id, .. } = &arguments[0].kind
            && matches!(&node.ty, TypeConstraint::Float { width: 32 | 64, .. })
        {
            let faddp_bits = match &node.ty {
                TypeConstraint::Float { width, .. } => *width,
                _ => unreachable!(),
            };
            if let Some(faddp_split) = self.lanes.get(faddp_id)
                && faddp_split.len() >= 2
                && self.lane_widths.get(faddp_id).copied() == Some(faddp_bits / 8)
            {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("+f"),
                        left: Arc::new(faddp_split[0].clone()),
                        right: Arc::new(faddp_split[1].clone()),
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }
        }
        // load.compound_part(v, k) 换成第 k 个 lane 局部。
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &node.kind
            && name.as_ref() == LANE_READ
            && arguments.len() == 2
            && let SemanticExpressionKind::Local { id: local_id, .. } = &arguments[0].kind
            && let Some(split) = self.lanes.get(local_id)
            && let Some(lane_index) = SemanticConstants::try_int64(&arguments[1])
        {
            return if lane_index >= 0 && (lane_index as usize) < split.len() {
                Arc::new(split[lane_index as usize].clone())
            } else {
                Arc::new(lane_zero(&split[0].ty, &node.evidence))
            };
        }
        // 不拆的那一网里留下来的 insert：插进去的值位置上直接写着的向量局部是它的第 0 条 lane。
        if let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
            name,
            arguments,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        } = &node.kind
            && name.as_ref() == LANE_WRITE
            && arguments.len() == 3
            && matches!(arguments[2].kind, SemanticExpressionKind::Local { .. })
        {
            let inserted_id = match &arguments[2].kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => unreachable!(),
            };
            if self.lanes.contains_key(&inserted_id) {
                let scalar = self.scalar_view(&arguments[2], 0);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from(vec![
                            arguments[0].clone(),
                            arguments[1].clone(),
                            scalar.as_ref().clone(),
                        ]),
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
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }
        }
        // 标量浮点二元运算：操作数换成第 0 条 lane。
        if scalar_float_lane_bytes(&node) > 0 {
            let binary_lane_bytes = scalar_float_lane_bytes(&node);
            let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &node.kind
            else {
                unreachable!()
            };
            let new_left = self.scalar_view(left, binary_lane_bytes);
            let new_right = self.scalar_view(right, binary_lane_bytes);
            if Arc::ptr_eq(&new_left, left) && Arc::ptr_eq(&new_right, right) {
                return node;
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: new_left,
                    right: new_right,
                },
                ty: node.ty.clone(),
                evidence: node.evidence.clone(),
            });
        }
        // ARM64 标量选择：两臂换成第 0 条 lane。
        if let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
            name,
            arguments,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        } = &node.kind
            && matches!(name.as_ref(), "ssa.select" | "cselect")
            && arguments.len() == 3
            && (matches!(&node.ty, TypeConstraint::Float { width: 32 | 64, .. })
                || matches!(&node.ty, TypeConstraint::Integer { width, .. } if *width <= 32))
        {
            let select_lane_bytes = if matches!(&node.ty, TypeConstraint::Float { width: 64, .. }) {
                8
            } else {
                4
            };
            let yes = self.scalar_view(&arguments[1], select_lane_bytes);
            let no = self.scalar_view(&arguments[2], select_lane_bytes);
            if Arc::ptr_eq(&yes, &Arc::new(arguments[1].clone()))
                && Arc::ptr_eq(&no, &Arc::new(arguments[2].clone()))
            {
                return node;
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(vec![arguments[0].clone(), (*yes).clone(), (*no).clone()]),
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
                ty: node.ty.clone(),
                evidence: node.evidence.clone(),
            });
        }
        // 标量浮点一元运算：操作数换成第 0 条 lane。
        if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
            && matches!(operator.as_ref(), "-" | "neg" | "-f" | "abs" | "sqrt")
            && matches!(&node.ty, TypeConstraint::Float { width: 32 | 64, .. })
        {
            let unary_width = match &node.ty {
                TypeConstraint::Float { width, .. } => *width,
                _ => unreachable!(),
            };
            let narrowed = self.scalar_view(operand, unary_width / 8);
            if Arc::ptr_eq(&narrowed, operand) {
                return node;
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: narrowed,
                },
                ty: node.ty.clone(),
                evidence: node.evidence.clone(),
            });
        }
        // 标量浮点转换：操作数换成第 0 条 lane。
        if let SemanticExpressionKind::Unary { operator, operand } = &node.kind
            && operator.as_ref() == "float_convert"
            && (matches!(&node.ty, TypeConstraint::Float { width: 32 | 64, .. })
                || matches!(&node.ty, TypeConstraint::Integer { width: 32 | 64, .. }))
        {
            let narrowed = self.scalar_view(operand, 0);
            if Arc::ptr_eq(&narrowed, operand) {
                return node;
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: narrowed,
                },
                ty: node.ty.clone(),
                evidence: node.evidence.clone(),
            });
        }
        // 形参已标明是 32 位标量：实参换成第 0 条 lane。
        if let SemanticExpressionKind::Call { .. } = &node.kind {
            if let SemanticExpressionKind::Call {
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
            } = &node.kind
                && !parameter_types.is_empty()
            {
                if let Some(rewritten_args) =
                    self.rewrite_call_arguments(arguments, parameter_types)
                {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Call {
                            method: method.clone(),
                            display_name: display_name.clone(),
                            receiver: receiver.clone(),
                            arguments: rewritten_args,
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
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
            }
        }
        // 按分量拆开的 HFA 构造且形参已标明：实参换成第 0 条 lane。
        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &node.kind
            && members.is_empty()
            && !parameter_types.is_empty()
        {
            if let Some(rewritten_args) = self.rewrite_call_arguments(arguments, parameter_types) {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments: rewritten_args,
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }
        }
        // 降层按分量拼出的 HFA 构造（没有填 ParameterTypes）：每一路换成第 0 条 lane。
        if let SemanticExpressionKind::NewObject {
            object_type,
            arguments,
            parameter_types,
            members,
            collection_items,
        } = &node.kind
            && members.is_empty()
            && parameter_types.is_empty()
            && let Some(hfa) = hfa_float_fields(&node.ty, self.fields, &self.context, true)
            && hfa.len() == arguments.len()
        {
            let mut builder: Option<Vec<SemanticExpression>> = None;
            for (index, argument) in arguments.iter().enumerate() {
                let updated = self.scalar_view(argument, 0);
                if !Arc::ptr_eq(&updated, &Arc::new(argument.clone())) {
                    let builder = builder.get_or_insert_with(|| arguments.to_vec());
                    builder[index] = (*updated).clone();
                }
            }
            if let Some(builder) = builder {
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::NewObject {
                        object_type: object_type.clone(),
                        arguments: Arc::from(builder),
                        parameter_types: parameter_types.clone(),
                        members: members.clone(),
                        collection_items: collection_items.clone(),
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }
            return node;
        }
        // 只收 x0 的 helper / 未定签名的调用：实参换成第 0 条 lane。
        if (is_register_blind_helper(&node) || is_unresolved_call(&node))
            && let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
                name,
                arguments,
                access,
                is_slot_address,
                access_width,
                structure_return,
                calls_resolved_method,
                float_registers,
                argument_registers,
                usage_method,
                usage_field,
            } = &node.kind
            && !arguments.is_empty()
        {
            let new_arguments: Vec<SemanticExpression> = arguments
                .iter()
                .map(|argument| (*self.scalar_view(argument, 0)).clone())
                .collect();
            if new_arguments == arguments.to_vec() {
                return node;
            }
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                    name: name.clone(),
                    arguments: Arc::from(new_arguments),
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
                ty: node.ty.clone(),
                evidence: node.evidence.clone(),
            });
        }
        // 返回寄存器按标量重解释：实参换成第 0 条 lane。
        if let SemanticExpressionKind::RuntimeIntrinsic { operation: _,
            name,
            arguments,
            access,
            is_slot_address,
            access_width,
            structure_return,
            calls_resolved_method,
            float_registers,
            argument_registers,
            usage_method,
            usage_field,
        } = &node.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
            && matches!(arguments[0].kind, SemanticExpressionKind::Local { .. })
            && (matches!(&node.ty, TypeConstraint::Float { width: 32 | 64, .. })
                || matches!(&node.ty, TypeConstraint::Integer { width, .. } if *width <= 32))
        {
            let returned_id = match &arguments[0].kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => unreachable!(),
            };
            if self.lanes.contains_key(&returned_id) {
                let lane_bytes = if matches!(&node.ty, TypeConstraint::Float { width: 64, .. }) {
                    8
                } else {
                    4
                };
                let scalar = self.scalar_view(&arguments[0], lane_bytes);
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                        name: name.clone(),
                        arguments: Arc::from(vec![SemanticExpression::clone(&*scalar)]),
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
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }
        }
        node
    }

    /// 标量位置上直接用的向量局部：第 0 条 lane（sN / dN 视图）。
    fn scalar_view(
        &self,
        expression: &SemanticExpression,
        expected_lane_bytes: i32,
    ) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Local { id, .. } = &expression.kind
            && let Some(split) = self.lanes.get(id)
            && (expected_lane_bytes == 0
                || self.lane_widths.get(id).copied() == Some(expected_lane_bytes))
        {
            return Arc::new(split[0].clone());
        }
        Arc::new(expression.clone())
    }

    fn rewrite_call_arguments(
        &self,
        arguments: &[SemanticExpression],
        parameters: &[TypeConstraint],
    ) -> Option<Arc<[SemanticExpression]>> {
        let mut builder: Option<Vec<SemanticExpression>> = None;
        for index in 0..arguments.len().min(parameters.len()) {
            if !is_scalar_lane_parameter(&parameters[index]) {
                continue;
            }
            let updated = self.scalar_view(&arguments[index], 0);
            if !Arc::ptr_eq(&updated, &Arc::new(arguments[index].clone())) {
                let builder = builder.get_or_insert_with(|| arguments.to_vec());
                builder[index] = (*updated).clone();
            }
        }
        builder.map(Arc::from)
    }

    fn rewrite_lane(&self, expression: &SemanticExpression) -> Arc<SemanticExpression> {
        SemanticExpressionRewrite::expression(
            Arc::new(expression.clone()),
            &|node| self.lane(node),
            false,
        )
    }

    fn define(
        &self,
        target: &[SemanticExpression],
        lane_bytes: i32,
        value: &SemanticExpression,
        evidence: &EvidenceSet,
    ) -> Vec<SemanticStatement> {
        let mut result: Vec<SemanticStatement> = Vec::new();
        let values = self.lanes_of(value, target.len(), lane_bytes, &target[0].ty, &mut result);
        // 后面的 lane 读到前面已经改写过的同一颗向量的 lane 时，先全算进临时量（insert 链读的都是旧值）。
        let target_ids: Vec<i32> = target
            .iter()
            .map(|lane| match &lane.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => -1,
            })
            .collect();
        let mut needs_temporaries = false;
        for later in 1..target.len() {
            for earlier in 0..later {
                if !Arc::ptr_eq(
                    &Arc::new(values[earlier].clone()),
                    &Arc::new(target[earlier].clone()),
                ) && mentions(&values[later], target_ids[earlier])
                {
                    needs_temporaries = true;
                }
            }
        }
        if needs_temporaries {
            let mut temporaries: Vec<Option<SemanticExpression>> = vec![None; target.len()];
            for lane in 0..target.len() {
                if Arc::ptr_eq(
                    &Arc::new(values[lane].clone()),
                    &Arc::new(target[lane].clone()),
                ) {
                    continue;
                }
                let next = self.next_id.get();
                self.next_id.set(next + 1);
                let temporary = SemanticExpression::local(
                    next,
                    None,
                    target[lane].ty.clone(),
                    evidence.clone(),
                );
                result.push(assign_statement(
                    temporary.clone(),
                    values[lane].clone(),
                    evidence.clone(),
                ));
                temporaries[lane] = Some(temporary);
            }
            for lane in 0..target.len() {
                if let Some(temporary) = &temporaries[lane] {
                    result.push(assign_statement(
                        target[lane].clone(),
                        temporary.clone(),
                        evidence.clone(),
                    ));
                }
            }
            return result;
        }
        for lane in 0..target.len() {
            if !Arc::ptr_eq(
                &Arc::new(values[lane].clone()),
                &Arc::new(target[lane].clone()),
            ) {
                result.push(assign_statement(
                    target[lane].clone(),
                    values[lane].clone(),
                    evidence.clone(),
                ));
            }
        }
        result
    }

    fn lanes_of(
        &self,
        value: &SemanticExpression,
        count: usize,
        lane_bytes: i32,
        element: &TypeConstraint,
        prelude: &mut Vec<SemanticStatement>,
    ) -> Vec<SemanticExpression> {
        let mut inserts: Vec<(i32, SemanticExpression)> = Vec::new();
        let mut current: SemanticExpression = value.clone();
        while let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &current.kind
            && name.as_ref() == LANE_WRITE
            && arguments.len() == 3
            && let Some(at) = SemanticConstants::try_int64(&arguments[1])
        {
            inserts.push((at as i32, arguments[2].clone()));
            current = arguments[0].clone();
        }

        let mut result: Vec<SemanticExpression> = vec![lane_zero(element, &value.evidence); count];
        match &current.kind {
            SemanticExpressionKind::Local { id: local_id, .. }
                if self.lanes.contains_key(local_id) =>
            {
                let source = self.lanes[local_id].clone();
                for lane in 0..count {
                    result[lane] = if lane < source.len() {
                        source[lane].clone()
                    } else {
                        lane_zero(element, &current.evidence)
                    };
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if matches!(name.as_ref(), "arm64.lane_splat" | "arm64.dup")
                && arguments.len() == 1 =>
            {
                let splat = arguments[0].clone();
                let scalar = if matches!(splat.kind, SemanticExpressionKind::Constant { .. }) {
                    lane_constant(&splat, element)
                } else {
                    (*self.rewrite_lane(&splat)).clone()
                };
                result.iter_mut().for_each(|lane| *lane = scalar.clone());
            }
            _ if vector_load_width(&current).is_some() => {
                let width = vector_load_width(&current).expect("checked above");
                // 读本身留成整颗读、各 lane 从它取（同一点上的纯读）。
                // 帧上的重读例外：栈槽转发只认「局部 = 读」这一句，按 lane 拼回溅进去的那几段。
                let whole_owned = (*self.rewrite_lane(&current)).clone();
                let mut whole = whole_owned;
                if let SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } = &current.kind
                    && !arguments.is_empty()
                    && is_frame_address(&arguments[0])
                {
                    let next = self.next_id.get();
                    self.next_id.set(next + 1);
                    let token = SemanticExpression::local(
                        next,
                        None,
                        current.ty.clone(),
                        current.evidence.clone(),
                    );
                    prelude.push(assign_statement(
                        token.clone(),
                        whole.clone(),
                        current.evidence.clone(),
                    ));
                    whole = token;
                }
                for lane in 0..count {
                    result[lane] = if (lane as i32) * lane_bytes < width {
                        lane_read_of(&whole, lane as i64, element, &current.evidence, lane_bytes)
                    } else {
                        lane_zero(element, &current.evidence)
                    };
                }
            }
            SemanticExpressionKind::Constant {
                value: const_value, ..
            } if try_bits(const_value).is_some() => {
                let bits = try_bits(const_value).expect("checked above");
                // `movi d, #imm` / `fmov d, x`：32 位 lane 拆成低/高 32 位；64 位 lane 低 64 位是第 0 条、其余是 0。
                for lane in 0..count {
                    result[lane] = if lane_bytes == 8 {
                        if lane == 0 {
                            let mut constant = current.clone();
                            if let SemanticExpressionKind::Constant { value: slot, .. } =
                                &mut constant.kind
                            {
                                *slot = ConstValue::I64(bits as i64);
                            }
                            lane_constant(&constant, element)
                        } else {
                            lane_zero(element, &current.evidence)
                        }
                    } else {
                        let piece: u32 = if lane < 2 {
                            (bits >> (32 * lane as u32)) as u32
                        } else {
                            0
                        };
                        let mut constant = current.clone();
                        if let SemanticExpressionKind::Constant { value: slot, .. } =
                            &mut constant.kind
                        {
                            *slot = ConstValue::I64(piece as i64);
                        }
                        lane_constant(&constant, element)
                    };
                }
            }
            SemanticExpressionKind::Constant {
                value: const_value, ..
            } => {
                let fill = if is_zero_value(const_value) {
                    lane_zero(element, &current.evidence)
                } else {
                    lane_constant(&current, element)
                };
                result.iter_mut().for_each(|lane| *lane = fill.clone());
            }
            SemanticExpressionKind::Unknown { .. } => {
                let mut undefined = current.clone();
                undefined.ty = element.clone();
                result.iter_mut().for_each(|lane| *lane = undefined.clone());
            }
            SemanticExpressionKind::Field { .. }
                if PartialReadEvidence::read(&current.evidence).is_some() =>
            {
                let partial_width = PartialReadEvidence::read(&current.evidence).unwrap();
                let field = (*self.rewrite_lane(&current)).clone();
                for lane in 0..count {
                    result[lane] = if (lane as i32) * lane_bytes < partial_width {
                        lane_read_of(&field, lane as i64, element, &current.evidence, lane_bytes)
                    } else {
                        lane_zero(element, &current.evidence)
                    };
                }
            }
            SemanticExpressionKind::Field { .. }
                if hfa_float_fields(&current.ty, self.fields, &self.context, false).is_some() =>
            {
                let hfa_keys = hfa_float_fields(&current.ty, self.fields, &self.context, false)
                    .expect("checked above");
                let hfa_field = (*self.rewrite_lane(&current)).clone();
                for lane in 0..count {
                    result[lane] = if lane < hfa_keys.len() {
                        SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key: hfa_keys[lane].clone(),
                                receiver: Some(Arc::new(hfa_field.clone())),
                                is_static: false,
                            },
                            ty: TypeConstraint::Float {
                                width: 32,
                                evidence: current.evidence.clone(),
                            },
                            evidence: current.evidence.clone(),
                        }
                    } else {
                        lane_zero(element, &current.evidence)
                    };
                }
            }
            _ if is_single_scalar(&current) => {
                if count > 0 {
                    result[0] = (*self.rewrite_lane(&current)).clone();
                }
                for lane in 1..count {
                    result[lane] = lane_zero(element, &current.evidence);
                }
            }
            _ => {
                for lane in 0..count {
                    result[lane] = lane_read_of(
                        &current,
                        lane as i64,
                        element,
                        &current.evidence,
                        lane_bytes,
                    );
                }
            }
        }

        // 链从外往里收的：最里面那次 insert 先生效。
        for (lane, inserted) in inserts.iter().rev() {
            if *lane >= 0 && (*lane as usize) < count {
                let rewritten = (*self.rewrite_lane(inserted)).clone();
                result[*lane as usize] = (*self.scalar_view(&rewritten, 0)).clone();
            }
        }
        result
    }

    fn split_store(
        &self,
        store: &SemanticStatement,
        name: &str,
        arguments: &[SemanticExpression],
        access_width: i32,
        values: &[(SemanticExpression, i64)],
    ) -> Vec<SemanticStatement> {
        let address = store_address(name, arguments, access_width);
        let base_expression = (*self.rewrite_lane(&address[0])).clone();
        let offset = if address.len() > 1 {
            SemanticConstants::try_int64(&address[1]).unwrap_or(0)
        } else {
            0
        };
        let offset_type = if address.len() > 1 {
            address[1].ty.clone()
        } else {
            TypeConstraint::Integer {
                width: 64,
                signedness: Signedness::Unknown,
                evidence: store.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            }
        };
        let mut result: Vec<SemanticStatement> = Vec::new();
        for (value, displacement) in values {
            if let SemanticExpressionKind::Local { id: local_id, .. } = &value.kind
                && let Some(split) = self.lanes.get(local_id)
            {
                let lane_bytes = self.lane_widths[local_id];
                let written = if access_width > 0 {
                    lane_store_width(access_width, values.len()) / lane_bytes
                } else {
                    split.len() as i32
                };
                for lane in 0..written.min(split.len() as i32) {
                    let const_offset = offset + displacement + lane_bytes as i64 * lane as i64;
                    let constant = SemanticExpression::constant(
                        ConstValue::I64(const_offset),
                        offset_type.clone(),
                        store.evidence.clone(),
                    );
                    result.push(store_statement(
                        "store.unknown",
                        vec![
                            split[lane as usize].clone(),
                            base_expression.clone(),
                            constant,
                        ],
                        lane_bytes,
                        store.evidence.clone(),
                    ));
                }
                continue;
            }
            let rewritten_value = (*self.rewrite_lane(value)).clone();
            let constant = SemanticExpression::constant(
                ConstValue::I64(offset + displacement),
                offset_type.clone(),
                store.evidence.clone(),
            );
            result.push(store_statement(
                "store.unknown",
                vec![rewritten_value, base_expression.clone(), constant],
                lane_store_width(access_width, values.len()),
                store.evidence.clone(),
            ));
        }
        result
    }
}

fn assign_statement(
    target: SemanticExpression,
    value: SemanticExpression,
    evidence: EvidenceSet,
) -> SemanticStatement {
    SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: Arc::new(target),
            value: Arc::new(value),
        },
        evidence,
    }
}

fn store_statement(
    name: &str,
    arguments: Vec<SemanticExpression>,
    access_width: i32,
    evidence: EvidenceSet,
) -> SemanticStatement {
    let count = arguments.len();
    SemanticStatement {
        kind: SemanticStatementKind::StoreIntrinsic {
            name: Arc::from(name),
            arguments: Arc::from(arguments),
            access_width,
            // C# StoreIntrinsic 无 value_count 字段：按位置约定「值打头、地址其后」，
            // 写回时 value_count 记为总实参减 2（地址 + 偏移），与 known_values 口径对齐到首值。
            value_count: (count as i32 - 2).max(1),
            zero_from: 0,
        },
        evidence,
    }
}

fn lane_read_of(
    whole: &SemanticExpression,
    lane: i64,
    element: &TypeConstraint,
    evidence: &EvidenceSet,
    lane_bytes: i32,
) -> SemanticExpression {
    SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: Arc::from(LANE_READ),
            arguments: Arc::from(vec![
                whole.clone(),
                SemanticExpression::constant(
                    ConstValue::I64(lane),
                    TypeConstraint::Integer {
                        width: 32,
                        signedness: Signedness::Signed,
                        evidence: evidence.clone(),
                        is_character: false,
                        is_zero_literal: false,
                    },
                    evidence.clone(),
                ),
            ]),
            access: None,
            is_slot_address: false,
            access_width: if lane_bytes == 8 { 8 } else { 0 },
            structure_return: None,
            calls_resolved_method: false,
            float_registers: Arc::from(Vec::<SemanticExpression>::new()),
            argument_registers: Arc::from(Vec::<Arc<str>>::new()),
            usage_method: None,
            usage_field: None,
        },
        ty: element.clone(),
        evidence: evidence.clone(),
    }
}

fn lane_constant(constant: &SemanticExpression, element: &TypeConstraint) -> SemanticExpression {
    let SemanticExpressionKind::Constant { value, .. } = &constant.kind else {
        return SemanticExpression {
            kind: constant.kind.clone(),
            ty: element.clone(),
            evidence: constant.evidence.clone(),
        };
    };
    match element {
        TypeConstraint::Float { width: 64, .. } => {
            let new_value = match value {
                ConstValue::F64(_) => value.clone(),
                ConstValue::F32(narrow) => ConstValue::F64(*narrow as f64),
                _ if SemanticConstants::try_int64(constant).is_some() => ConstValue::F64(
                    f64::from_bits(SemanticConstants::try_int64(constant).unwrap() as u64),
                ),
                _ => value.clone(),
            };
            SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: new_value,
                    written_to_register: false,
                },
                ty: element.clone(),
                evidence: constant.evidence.clone(),
            }
        }
        TypeConstraint::Float { .. } => {
            let new_value = match value {
                ConstValue::F32(_) => value.clone(),
                ConstValue::F64(wide) => ConstValue::F32(*wide as f32),
                _ if SemanticConstants::try_int64(constant).is_some() => ConstValue::F32(
                    f32::from_bits(SemanticConstants::try_int64(constant).unwrap() as i32 as u32),
                ),
                _ => value.clone(),
            };
            SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: new_value,
                    written_to_register: false,
                },
                ty: element.clone(),
                evidence: constant.evidence.clone(),
            }
        }
        _ => SemanticExpression {
            kind: constant.kind.clone(),
            ty: element.clone(),
            evidence: constant.evidence.clone(),
        },
    }
}

fn mentions(expression: &SemanticExpression, id: i32) -> bool {
    SemanticExpressionWalk::all(Some(&Arc::new(expression.clone())))
        .iter()
        .any(|item| matches!(&item.kind, SemanticExpressionKind::Local { id: other, .. } if *other == id))
}
