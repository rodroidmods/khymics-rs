//! Port of `Khymics.Decompiler/Semantics/SemanticLoweringSession.LaneBroadcast.cs`.
//!
//! 降层期的"lane 一致性"事实：某个值是不是**每条 lane 都等于同一个标量**，是就把那个标量记下来。
//! 判据只有"定义链 + mnemonic + 寄存器宽度/语义类型"，与脚本、类型名、指令形状、
//! Unity 版本（2020–6000 的 `dup` / lane 运算语义一致）无关。
//!
//! NOTE(port): 核心助手 `value` / `definition` / `representative` / `web_size` /
//! `lane_member` / `access_size` 由 lead 的其它 partial（Expressions / Resolution /
//! Arrays / Coalescing）提供，本文件按约定签名调用；`try_attribute_int` 尚未落地，
//! 本地镜像 `attribute_int`（直接读 `SsaOperation.attributes` 解析整数）承担其语义。
//! `IsQuadRegisterPair` 在核心 C# 文件里、Rust 核心尚未移植，本地镜像（逻辑逐行对应）。

use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, ControlFlowEdgeKind, MachineOpcode, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk, Signedness, SsaBlock, SsaOperation, SsaValueId, TypeConstraint,
};

use super::semantic_lowering_session::SemanticLoweringSession;
use crate::analysis::origins::linear_form::OriginRootKind;
use crate::analysis::origins::origin_analysis::OriginFacts;
use crate::analysis::origins::origin_scope::OriginScope;

/// 内存位置上存着的那个"lane 一致"标量及其覆盖字节宽度（C# `record struct SlotBroadcastEntry`）。
#[derive(Clone, Debug)]
pub(crate) struct SlotBroadcastEntry {
    pub(crate) value: Arc<SemanticExpression>,
    pub(crate) size: i32,
}

static BROADCAST_DUMPS: AtomicI32 = AtomicI32::new(0);

impl<'a> SemanticLoweringSession<'a> {
    /// 取 lane 的公共入口：先问"这个值是不是每条 lane 同值"，是就返回那个标量。
    /// 广播的来源是几个 SSA 值共用的局部（φ 合并）时不能代：广播记下的是当时的值。
    pub(crate) fn fold_lane_read(
        &mut self,
        value: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let broadcast = self.try_broadcast_value(value, 0);
        if let Some(broadcast) = broadcast {
            let shared =
                SemanticExpressionWalk::all(Some(&broadcast))
                    .iter()
                    .any(|node| match &node.kind {
                        SemanticExpressionKind::Local { id, .. } => self.is_shared_variable(*id),
                        _ => false,
                    });
            if !shared {
                self.lane_folded += 1;
                return Some(broadcast);
            }
        }

        if crate::cached_env!("IL2CPP_TRACE_BROADCAST") == Some("1") {
            let dump = BROADCAST_DUMPS.fetch_add(1, Ordering::Relaxed);
            if dump < 14 {
                eprintln!("[lane-miss] {}", self.describe_broadcast_chain(value, 0));
            }
        }
        None
    }

    /// 证不出来的那一侧：把值（局部）的定义链打出来，看断在哪一环。
    fn describe_broadcast_chain(&mut self, value: &Arc<SemanticExpression>, depth: i32) -> String {
        if depth > 5 {
            return "…".to_string();
        }
        let SemanticExpressionKind::Local {
            id: local_id,
            preferred_name,
            ..
        } = &value.kind
        else {
            return format!("{}/{}", kind_name(&value.kind), type_name_debug(&value.ty));
        };
        let id = self.representative(SsaValueId(*local_id));
        let name = preferred_name
            .as_ref()
            .map(|n| n.to_string())
            .unwrap_or_else(|| "-".to_string());
        let ssa_value = self.source.values.get(&id);
        let operation = self.definition(id);
        let width = ssa_value.map(|v| v.width).unwrap_or(-1);
        let opcode = operation
            .as_ref()
            .map(|op| format!("{:?}", op.opcode))
            .unwrap_or_else(|| "入口".to_string());
        let mnemonic = operation
            .as_ref()
            .and_then(|op| attribute_str(op, "mnemonic"))
            .unwrap_or_else(|| "-".to_string());
        let operand_text = operation
            .as_ref()
            .and_then(|op| attribute_str(op, "operand-text"))
            .unwrap_or_else(|| "-".to_string());
        let text = format!(
            "{}#{}:{}/{}:{}({})",
            name, id.0, width, opcode, mnemonic, operand_text
        );
        let Some(operation) = operation else {
            return text;
        };
        if operation.inputs.is_empty() {
            return text;
        }
        let parts: Vec<String> = operation
            .inputs
            .iter()
            .map(|input| {
                self.describe_broadcast_chain(
                    &Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Local {
                            id: input.0,
                            preferred_name: None,
                            ssa_identity: 0,
                        },
                        ty: TypeConstraint::unknown(EvidenceSet::empty()),
                        evidence: EvidenceSet::empty(),
                    }),
                    depth + 1,
                )
            })
            .collect();
        format!("{} ← {}", text, parts.join(" , "))
    }

    /// 把一个刚落地的值登记进广播表。值本身不是链上的量就当没这回事。
    pub(crate) fn record_broadcast(
        &mut self,
        id: SsaValueId,
        expression: &Arc<SemanticExpression>,
    ) {
        let variable = self.representative(id).0;
        if self.is_shared_variable(variable) {
            return;
        }
        if let Some(broadcast) = self.try_broadcast_value(expression, 0) {
            self.known_broadcasts.insert(variable, broadcast);
            self.broadcast_proved += 1;
        }
    }

    /// 出 SSA 后不止一处写的变量：φ 的目标，或合并了几个 SSA 版本的变量（WebSize）。
    fn is_shared_variable(&mut self, id: i32) -> bool {
        if self.phi_targets.is_none() {
            let mut targets: IndexSet<i32> = IndexSet::new();
            for copies in self.phi_copies.values().flat_map(|c| c.iter()) {
                let representative = self.representative(copies.target);
                targets.insert(representative.0);
            }
            self.phi_targets = Some(targets);
        }
        let is_phi_target = self
            .phi_targets
            .as_ref()
            .is_some_and(|targets| targets.contains(&id));
        is_phi_target || self.web_size(SsaValueId(id)) > 1
    }

    /// 按**局部 id** 登记事实（不经过 Representative）：降层产出的赋值语句里目标常常是它自己造的局部。
    pub(crate) fn record_local_broadcast(
        &mut self,
        local_id: i32,
        expression: &Arc<SemanticExpression>,
    ) {
        if !self.is_shared_variable(local_id)
            && let Some(broadcast) = self.try_broadcast_value(expression, 0)
        {
            self.known_broadcasts.insert(local_id, broadcast);
        }
    }

    /// 各前驱出口时都有、而且是同一颗值的事实。有前驱还没降层（回边）、或经异常边过来，就什么也不接。
    pub(crate) fn agreed_predecessor_broadcasts(
        &self,
        block: &SsaBlock,
    ) -> Vec<((String, i64), SlotBroadcastEntry)> {
        let mut seen: IndexSet<BlockId> = IndexSet::new();
        let predecessors: Vec<BlockId> = block
            .predecessors
            .iter()
            .copied()
            .filter(|id| seen.insert(*id))
            .collect();
        let mut exits: Vec<&IndexMap<(String, i64), SlotBroadcastEntry>> =
            Vec::with_capacity(predecessors.len());
        for id in &predecessors {
            let Some(exit) = self.exit_broadcasts.get(id) else {
                return Vec::new();
            };
            let Some(predecessor) = self.source.blocks.get(id) else {
                return Vec::new();
            };
            if predecessor.edges.iter().any(|edge| {
                edge.target == Some(block.id) && edge.kind == ControlFlowEdgeKind::Exception
            }) {
                return Vec::new();
            }
            exits.push(exit);
        }
        if exits.is_empty() {
            return Vec::new();
        }
        exits[0]
            .iter()
            .filter(|(key, entry)| {
                exits[1..].iter().all(|other| {
                    other.get(*key).is_some_and(|other_entry| {
                        other_entry.size == entry.size
                            && (Arc::ptr_eq(&other_entry.value, &entry.value)
                                || other_entry.value == entry.value)
                    })
                })
            })
            .map(|(key, entry)| (key.clone(), entry.clone()))
            .collect()
    }

    /// 调用之后：堆上的内存事实一律作废；实参带栈派生地址（或此前已有栈地址逃逸到堆）则全部栈槽广播作废。
    pub(crate) fn forget_heap_broadcasts(&mut self, call_operation: Option<&SsaOperation>) {
        let mut call_escapes_stack = self.any_stack_address_escaped;
        if !call_escapes_stack
            && let Some(call_operation) = call_operation
            && let Some(origins) = OriginScope::current()
        {
            for input in call_operation.inputs.iter() {
                if Self::is_entry_stack_derived(&origins, *input) {
                    call_escapes_stack = true;
                    break;
                }
            }
        }

        if call_escapes_stack {
            self.slot_broadcasts.clear();
            return;
        }

        let heap_keys: Vec<(String, i64)> = self
            .slot_broadcasts
            .keys()
            .filter(|(base, _)| !self.is_stack_pointer_base(base))
            .cloned()
            .collect();
        for key in heap_keys {
            self.slot_broadcasts.shift_remove(&key);
        }
    }

    fn is_entry_stack_derived(origins: &OriginFacts, value: SsaValueId) -> bool {
        let form = origins.form_of(value);
        form.terms()
            .iter()
            .any(|(root, coefficient)| *coefficient != 0 && root.kind == OriginRootKind::EntryStack)
    }

    fn is_stack_pointer_base(&self, key: &str) -> bool {
        if key == "sp" {
            return true;
        }
        if key.len() <= 1 || !key.starts_with('s') {
            return false;
        }
        match key[1..].parse::<i32>() {
            Ok(id) => self
                .source
                .values
                .get(&SsaValueId(id))
                .is_some_and(|value| value.variable.as_ref() == "sp"),
            Err(_) => false,
        }
    }

    /// 栈槽上的 lane 一致性：`str x8, [sp, #k]` 存进去的是"每条 lane 同值"的标量时，之后读回来还是那个标量。
    pub(crate) fn note_slot_broadcast(
        &mut self,
        operation: &SsaOperation,
        stored: Option<&Arc<SemanticExpression>>,
        second_stored: Option<&Arc<SemanticExpression>>,
    ) {
        let raw_size = self.access_size(operation);
        let is_pair = second_stored.is_some();
        let write_size = if raw_size > 0 {
            raw_size
        } else if is_pair {
            if Self::is_quad_register_pair(operation) {
                32
            } else {
                16
            }
        } else if attribute_str(operation, "compound").as_deref() == Some("true") {
            16
        } else {
            8
        };

        // 若向非栈地址写入了栈派生指针，后续调用可能经由堆读回该指针并改写栈槽。
        let address_key = self.address_key(operation);
        if address_key
            .as_ref()
            .is_none_or(|key| !self.is_stack_pointer_base(&key.0))
            && let Some(origins) = OriginScope::current()
        {
            let addr_idx = Self::address_input_index(operation);
            for (i, input) in operation.inputs.iter().enumerate() {
                if i as i64 != addr_idx && Self::is_entry_stack_derived(&origins, *input) {
                    self.any_stack_address_escaped = true;
                    break;
                }
            }
        }

        let Some(key) = address_key else {
            // 未知地址的写可能命中任意非栈位置（乃至逃逸栈位置）：保守作废所有非栈广播。
            self.forget_heap_broadcasts(None);
            return;
        };

        let write_start = key.1;
        let write_end = write_start + i64::from(write_size);
        let is_stack_write = self.is_stack_pointer_base(&key.0);
        let existing_keys: Vec<(String, i64)> = self.slot_broadcasts.keys().cloned().collect();
        for existing_key in existing_keys {
            let existing = self
                .slot_broadcasts
                .get(&existing_key)
                .expect("snapshot key");
            let same_base = existing_key.0 == key.0;
            let existing_start = existing_key.1;
            let existing_end = existing_start + i64::from(existing.size.max(1));
            let overlaps = same_base && existing_start < write_end && write_start < existing_end;
            let may_alias_heap = !is_stack_write && !self.is_stack_pointer_base(&existing_key.0);
            if overlaps || may_alias_heap {
                self.slot_broadcasts.shift_remove(&existing_key);
            }
        }

        let lane_size = if is_pair {
            (write_size / 2).max(1)
        } else {
            write_size
        };
        if let Some(stored) = stored
            && let Some(broadcast) = self.try_broadcast_value(stored, 0)
        {
            self.slot_broadcasts.insert(
                key.clone(),
                SlotBroadcastEntry {
                    value: broadcast,
                    size: lane_size,
                },
            );
            self.memory_facts_stored += 1;
        }
        if let Some(second_stored) = second_stored
            && let Some(second_broadcast) = self.try_broadcast_value(second_stored, 0)
        {
            self.slot_broadcasts.insert(
                (key.0.clone(), key.1 + i64::from(lane_size)),
                SlotBroadcastEntry {
                    value: second_broadcast,
                    size: lane_size,
                },
            );
            self.memory_facts_stored += 1;
        }
    }

    /// 读栈槽时把当初存进去的 lane 一致性事实接回来；读宽不能超过当初写入的已证广播宽度。
    pub(crate) fn note_slot_reload(
        &mut self,
        operation: &SsaOperation,
        target: &Arc<SemanticExpression>,
    ) {
        let Some(key) = self.address_key(operation) else {
            return;
        };
        let Some(entry) = self.slot_broadcasts.get(&key).cloned() else {
            return;
        };
        let load_size = self.access_size(operation);
        if load_size > 0 && entry.size > 0 && load_size > entry.size {
            return;
        }
        let broadcast = entry.value.clone();
        self.memory_facts_used += 1;
        if let SemanticExpressionKind::Local { id, .. } = &target.kind
            && !self.is_shared_variable(*id)
        {
            self.known_broadcasts.insert(*id, broadcast.clone());
        }
        if let Some(output) = operation.outputs.first().copied() {
            let reloaded = self.representative(output).0;
            if !self.is_shared_variable(reloaded) {
                self.known_broadcasts.insert(reloaded, broadcast);
            }
        }
        self.broadcast_proved += 1;
    }

    /// 这次访存的"内存位置"键：**基址值 + 位移**。
    fn address_key(&mut self, operation: &SsaOperation) -> Option<(String, i64)> {
        let offset = attribute_int(operation, "displacement")?;

        let explicit_address = Self::address_input_index(operation);
        if explicit_address >= 0 && (explicit_address as usize) < operation.inputs.len() {
            let base_id = self.representative(operation.inputs[explicit_address as usize]);
            return Some((format!("s{}", base_id.0), offset));
        }

        // 基址输入：`ValueInput` 给的是"存/取的那个值"，剩下的那个输入就是地址。
        if operation.inputs.len() >= 2 {
            let value_index = Self::value_input_index(operation);
            for (index, input) in operation.inputs.iter().enumerate() {
                if index as i64 == value_index {
                    continue;
                }
                let base_id = self.representative(*input);
                return Some((format!("s{}", base_id.0), offset));
            }
        }

        attribute_str(operation, "base-register").map(|register| (register, offset))
    }

    fn address_input_index(operation: &SsaOperation) -> i64 {
        match attribute_int(operation, "addressInput") {
            Some(index) if index >= 0 => index,
            _ => -1,
        }
    }

    /// `ValueInput` 的下标形式（取不到返回 -1）。
    fn value_input_index(operation: &SsaOperation) -> i64 {
        if let Some(explicit) = attribute_int(operation, "valueInput")
            && explicit >= 0
        {
            return explicit;
        }
        // 没有显式标注时按惯例：store 的最后一个输入是值，其余是地址。
        if operation.opcode == MachineOpcode::Store {
            operation.inputs.len() as i64 - 1
        } else {
            -1
        }
    }

    /// "每条 lane 都是同一个标量"时给出那个标量，否则 null（不许猜）。
    /// 只沿**定义链**证：dup/lane_splat ⇒ 源标量；lane 级运算实参全拿得到广播值 ⇒ 同一串标量运算；
    /// 常量按构造一致；标量是它自己的广播值；局部先查广播事实表，再顺着 SSA 定义走。
    pub(crate) fn try_broadcast_value(
        &mut self,
        value: &Arc<SemanticExpression>,
        depth: i32,
    ) -> Option<Arc<SemanticExpression>> {
        if depth == 0 {
            self.broadcast_missed += 1;
        }
        if depth > 6 {
            return None;
        }

        match &value.kind {
            // 8 / 16 位元素的 splat（`movi v0.8b, #1`）：这里取 lane 按 32 位一条算，那一条不是元素本身。
            SemanticExpressionKind::RuntimeIntrinsic {
                name, access_width, ..
            } if name.as_ref() == "arm64.lane_splat"
                && (*access_width == 1 || *access_width == 2) =>
            {
                None
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if (name.as_ref() == "arm64.lane_splat" || name.as_ref() == "arm64.dup")
                && arguments.len() == 1 =>
            {
                let broadcast_arg = arguments[0].clone();
                self.try_broadcast_value(&Arc::new(broadcast_arg.clone()), depth + 1)
                    .or_else(|| Self::as_broadcast_scalar(&Arc::new(broadcast_arg)))
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                name, arguments, ..
            } if Self::is_lane_wise_operation(name) && !arguments.is_empty() => {
                let mut scalars: Vec<Arc<SemanticExpression>> = Vec::with_capacity(arguments.len());
                for argument in arguments.iter() {
                    let arc = Arc::new(argument.clone());
                    let Some(scalar) = self
                        .try_broadcast_value(&arc, depth + 1)
                        .or_else(|| Self::as_broadcast_scalar(&arc))
                    else {
                        return None;
                    };
                    scalars.push(scalar);
                }
                let scalar_type = Self::broadcast_element_type(&scalars);
                Some(with_intrinsic_arguments_and_type(
                    value,
                    scalars,
                    scalar_type,
                ))
            }
            SemanticExpressionKind::Local { id: local_id, .. } => {
                let id = self.representative(SsaValueId(*local_id));
                if self.wide_field_reads.borrow().contains_key(local_id)
                    || self.wide_field_reads.borrow().contains_key(&id.0)
                {
                    return None;
                }
                if let Some(recorded) = self.known_broadcasts.get(local_id) {
                    return Some(recorded.clone());
                }
                if let Some(recorded) = self.known_broadcasts.get(&id.0) {
                    return Some(recorded.clone());
                }
                // 先在作用域块里把已知值克隆出来：`if let` 审视式的临时借用会活过
                // 整个分支，而递归的 `try_broadcast_value` 可能经 `value()` 回到同一
                // RefCell 借 `borrow_mut` 写缓存——必须先放掉借用再递归。
                let defined = { self.known_values_cell.borrow().get(&id).cloned() };
                if let Some(defined) = defined {
                    if Arc::ptr_eq(&defined, value) {
                        return None;
                    }
                    return self.try_broadcast_value(&defined, depth + 1);
                }
                self.try_broadcast_ssa(id, depth + 1)
            }
            _ => None,
        }
    }

    /// 在 SSA 层证"lane 一致"：语义层的类型是权威，寄存器宽度只反映寄存器堆。
    fn try_broadcast_ssa(&mut self, id: SsaValueId, depth: i32) -> Option<Arc<SemanticExpression>> {
        if depth > 6 {
            return None;
        }
        let id = self.representative(id);
        let ssa_value = self.source.values.get(&id)?;
        let width = ssa_value.width;
        if !(width > 0 && width <= 128) || self.wide_field_reads.borrow().contains_key(&id.0) {
            return None;
        }

        let lowered = self.value(id);

        // 寄存器版本比语义类型宽的浮点值可能装着几条不同的 lane：类型说它是标量不算数，按定义链证。
        let scalar_typed = matches!(&lowered.ty, TypeConstraint::Integer { width, .. } if *width <= 64)
            || matches!(&lowered.ty, TypeConstraint::Float { width, .. } if *width <= 64);
        if matches!(lowered.kind, SemanticExpressionKind::Constant { .. })
            || (!self.register_wider_than_scalar(id, &lowered.ty) && scalar_typed)
        {
            return Some(lowered);
        }

        // 一枚 ≤32 位的寄存器就是标量本身；64 位且类型是整数也算。
        if width <= 32 || (width == 64 && matches!(ssa_value.ty, TypeConstraint::Integer { .. })) {
            return Some(lowered);
        }

        let definition = self.definition(id)?;
        let mnemonic = attribute_str(&definition, "mnemonic")?;

        // `dup`：把某一条 lane 复制到所有 lane —— 它自己就是"播"。
        if mnemonic == "dup" {
            if definition.inputs.is_empty() {
                return None;
            }
            if let Some(source) = self.try_broadcast_ssa(definition.inputs[0], depth + 1) {
                return Some(source);
            }
            return Self::try_source_lane(&definition).and_then(|source_lane| {
                self.lane_member(
                    &self.value(definition.inputs[0]),
                    source_lane,
                    &definition.evidence,
                )
            });
        }

        if !Self::is_lane_wise_mnemonic(&mnemonic) {
            return None;
        }

        let inputs: Vec<Arc<SemanticExpression>> = match &lowered.kind {
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                arguments.iter().map(|a| Arc::new(a.clone())).collect()
            }
            SemanticExpressionKind::Binary { left, right, .. } => vec![left.clone(), right.clone()],
            _ => Vec::new(),
        };
        if inputs.len() != definition.inputs.len() {
            return None;
        }

        let mut broadcasts: Vec<Arc<SemanticExpression>> = Vec::with_capacity(inputs.len());
        for input in definition.inputs.iter() {
            broadcasts.push(self.try_broadcast_ssa(*input, depth + 1)?);
        }

        let scalar_type = Self::broadcast_element_type(&broadcasts);
        match &lowered.kind {
            SemanticExpressionKind::RuntimeIntrinsic { .. } => Some(
                with_intrinsic_arguments_and_type(&lowered, broadcasts, scalar_type),
            ),
            SemanticExpressionKind::Binary { .. } => {
                if broadcasts.len() < 2 {
                    return None;
                }
                Some(with_binary_operands_type(
                    &lowered,
                    broadcasts[0].clone(),
                    broadcasts[1].clone(),
                    scalar_type,
                ))
            }
            _ => None,
        }
    }

    /// 这一版寄存器比它的标量语义类型宽（64 / 128 位里定成了 f32），而且定义它的不是广播指令。
    pub(crate) fn register_wider_than_scalar(
        &mut self,
        id: SsaValueId,
        ty: &TypeConstraint,
    ) -> bool {
        let id = self.representative(id);
        let limit = match ty {
            TypeConstraint::Float { width, .. } => *width,
            TypeConstraint::Integer { .. } => 64,
            _ => -1,
        };
        // 先在作用域块里把宽读判定克隆出来：`&&` 链的审视式临时借用会活到整条链
        // 结束，链上还要调 `definition`——借用跨调用持有不安全。
        let wide_read = { self.wide_field_reads.borrow().contains_key(&id.0) };
        limit > 0
            && self
                .source
                .values
                .get(&id)
                .is_some_and(|ssa_value| ssa_value.width > limit)
            && !wide_read
            && self
                .definition(id)
                .and_then(|def| attribute_str(&def, "vector-splat"))
                .as_deref()
                != Some("true")
    }

    /// lane 级运算（逐 lane 作用，lane 一致时等价于标量运算）。比较类不在内。
    pub(crate) fn is_lane_wise_operation(name: &str) -> bool {
        matches!(
            name,
            "float_convert"
                | "int_convert"
                | "uint_convert"
                | "arm64.smax"
                | "arm64.smin"
                | "arm64.umax"
                | "arm64.umin"
                | "arm64.max"
                | "arm64.min"
                | "arm64.fmax"
                | "arm64.fmin"
                | "arm64.fmaxnm"
                | "arm64.fminnm"
                | "arm64.add"
                | "arm64.sub"
                | "arm64.mul"
                | "arm64.and"
                | "arm64.orr"
                | "arm64.eor"
                | "arm64.abs"
                | "arm64.neg"
                | "arm64.sqrt"
                | "arm64.fabs"
        )
    }

    /// lane 级运算的 mnemonic（逐 lane 作用）。比较类不在内：结果是掩码。
    fn is_lane_wise_mnemonic(mnemonic: &str) -> bool {
        matches!(
            mnemonic,
            "smax"
                | "smin"
                | "umax"
                | "umin"
                | "max"
                | "min"
                | "fmax"
                | "fmin"
                | "fmaxnm"
                | "fminnm"
                | "add"
                | "sub"
                | "mul"
                | "madd"
                | "mla"
                | "mls"
                | "fadd"
                | "fsub"
                | "fmul"
                | "fdiv"
                | "and"
                | "orr"
                | "eor"
                | "bic"
                | "orn"
                | "eon"
                | "shl"
                | "sshr"
                | "ushr"
                | "abs"
                | "neg"
                | "sqrt"
                | "fabs"
                | "fneg"
                | "scvtf"
                | "ucvtf"
                | "fcvtzs"
                | "fcvtzu"
                | "fcvt"
                | "mov"
                | "fmov"
        )
    }

    /// `dup vD.2s, vN.s[k]` 里的源 lane 号；不带下标时按 ARM64 手册是**第 0 条**。只认 32 位的 `.s`。
    fn try_source_lane(operation: &SsaOperation) -> Option<i32> {
        let text = attribute_str(operation, "operand-text")?;
        let lower = text.to_ascii_lowercase();
        let Some(marker) = lower.find(".s[") else {
            // 不带下标时按 ARM64 手册是第 0 条（DUP (element)，寄存器源默认 element 0）。
            return if lower.contains(".s") { Some(0) } else { None };
        };
        let end = text[marker..].find(']')? + marker;
        if end <= marker + 3 {
            return None;
        }
        let lane: i32 = text[marker + 3..end].parse().ok()?;
        if (0..=3).contains(&lane) {
            Some(lane)
        } else {
            None
        }
    }

    /// 已经是标量就当它是自己的广播值；宽度超过 64 位的寄存器值不行。
    fn as_broadcast_scalar(
        expression: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        let scalar = matches!(&expression.ty, TypeConstraint::Integer { width, .. } if matches!(*width, 8 | 16 | 32 | 64))
            || matches!(&expression.ty, TypeConstraint::Float { width, .. } if matches!(*width, 32 | 64));
        if scalar {
            Some(expression.clone())
        } else {
            None
        }
    }

    /// 折出来的标量类型：操作数里更宽的整数 / 浮点，整数与浮点混合取浮点。
    fn broadcast_element_type(broadcasts: &[Arc<SemanticExpression>]) -> TypeConstraint {
        let evidence = broadcasts
            .first()
            .map(|b| b.evidence.clone())
            .unwrap_or_else(EvidenceSet::empty);
        let mut width: i32 = 0;
        let mut is_float = false;
        for broadcast in broadcasts {
            match &broadcast.ty {
                TypeConstraint::Float {
                    width: float_width, ..
                } => {
                    is_float = true;
                    width = width.max(*float_width);
                }
                TypeConstraint::Integer {
                    width: integer_width,
                    ..
                } => {
                    width = width.max(*integer_width);
                }
                TypeConstraint::Enum { underlying, .. } => {
                    if let TypeConstraint::Integer {
                        width: integer_width,
                        ..
                    } = underlying.as_ref()
                    {
                        width = width.max(*integer_width);
                    }
                }
                _ => {}
            }
        }
        if width == 0 {
            return broadcasts
                .first()
                .map(|b| b.ty.clone())
                .unwrap_or_else(|| TypeConstraint::unknown(evidence));
        }
        if is_float {
            TypeConstraint::Float { width, evidence }
        } else {
            TypeConstraint::Integer {
                width,
                signedness: Signedness::Signed,
                evidence,
                is_character: false,
                is_zero_literal: false,
            }
        }
    }
}

fn attribute_str(operation: &SsaOperation, name: &str) -> Option<String> {
    operation
        .attributes
        .as_ref()
        .and_then(|attrs| attrs.get(name))
        .map(|value| value.to_string())
}

/// NOTE(port): 核心 `try_attribute_int`（Resolution partial）尚未落地，本地镜像：读 attributes 字符串解析整数。
fn attribute_int(operation: &SsaOperation, name: &str) -> Option<i64> {
    attribute_str(operation, name).and_then(|text| text.trim().parse::<i64>().ok())
}

fn type_name_debug(ty: &TypeConstraint) -> String {
    format!("{:?}", ty)
}

/// C# `value.GetType().Name` 的 Rust 等价（诊断用）。
fn kind_name(kind: &SemanticExpressionKind) -> &'static str {
    match kind {
        SemanticExpressionKind::Constant { .. } => "Constant",
        SemanticExpressionKind::Parameter { .. } => "Parameter",
        SemanticExpressionKind::Local { .. } => "Local",
        SemanticExpressionKind::Binary { .. } => "Binary",
        SemanticExpressionKind::Unary { .. } => "Unary",
        SemanticExpressionKind::Call { .. } => "Call",
        SemanticExpressionKind::Field { .. } => "Field",
        SemanticExpressionKind::ArrayElement { .. } => "ArrayElement",
        SemanticExpressionKind::StackAlloc { .. } => "StackAlloc",
        SemanticExpressionKind::Dereference { .. } => "Dereference",
        SemanticExpressionKind::AddressOf { .. } => "AddressOf",
        SemanticExpressionKind::NewObject { .. } => "NewObject",
        SemanticExpressionKind::NewArray { .. } => "NewArray",
        SemanticExpressionKind::Lambda { .. } => "Lambda",
        SemanticExpressionKind::Await { .. } => "Await",
        SemanticExpressionKind::RuntimeIntrinsic { .. } => "RuntimeIntrinsic",
        SemanticExpressionKind::Unknown { .. } => "Unknown",
    }
}

fn with_intrinsic_arguments_and_type(
    original: &Arc<SemanticExpression>,
    arguments: Vec<Arc<SemanticExpression>>,
    ty: TypeConstraint,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::RuntimeIntrinsic {
        name,
        access,
        is_slot_address,
        access_width,
        structure_return,
        calls_resolved_method,
        float_registers,
        argument_registers,
        usage_method,
        usage_field,
        ..
    } = &original.kind
    else {
        return original.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::RuntimeIntrinsic { operation: None,
            name: name.clone(),
            arguments: Arc::from(
                arguments
                    .into_iter()
                    .map(|arg| (*arg).clone())
                    .collect::<Vec<_>>(),
            ),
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
        ty,
        evidence: original.evidence.clone(),
    })
}

fn with_binary_operands_type(
    original: &Arc<SemanticExpression>,
    left: Arc<SemanticExpression>,
    right: Arc<SemanticExpression>,
    ty: TypeConstraint,
) -> Arc<SemanticExpression> {
    let SemanticExpressionKind::Binary { operator, .. } = &original.kind else {
        return original.clone();
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: operator.clone(),
            left,
            right,
        },
        ty,
        evidence: original.evidence.clone(),
    })
}
