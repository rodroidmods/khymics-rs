//! Port of `Khymics.Decompiler/Analysis/CopyPropagationPass.cs`.

use std::collections::VecDeque;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{MachineOpcode, OperationId, SsaMethod, SsaOperation, SsaValueId};

use super::constant_folding::ssa_attribute;
use super::ssa_pass_infrastructure::{SsaPass, SsaPassContext};

pub struct CopyPropagationPass;

type Producers = IndexMap<SsaValueId, SsaOperation>;
type UsesByValue = IndexMap<SsaValueId, Vec<SsaOperation>>;

impl SsaPass for CopyPropagationPass {
    fn name(&self) -> &str {
        "copy-propagation"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        // 调用把 caller-saved 标成 Kill 而不是 Output。Kill 没有赋值语句，不能当拷贝源。
        let killed = Self::killed_values(context.method());
        let mut producers: Option<Producers> = None;
        let mut uses_by_value: Option<UsesByValue> = None;
        let mut replacements: IndexMap<SsaValueId, SsaValueId> = IndexMap::new();
        let mut removed: IndexSet<OperationId> = IndexSet::new();
        for operation in context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            let mut replacement: Option<SsaValueId> = None;
            if operation.opcode == MachineOpcode::Copy
                && operation.inputs.len() == 1
                && operation.outputs.len() == 1
                && operation.memory_input.is_none()
                && operation.memory_output.is_none()
                // 多通道 dup/movi/mvni 不是改名。消掉之后 str q 只剩一条 lane。
                && ssa_attribute(operation, "vector-splat") != Some("true")
                && !Self::moves_low_bits_of_a_wider_value(
                    context.method(),
                    operation,
                    &mut producers,
                )
                && !Self::zero_extends_32bit_into_64bit_consumer(
                    context.method(),
                    operation,
                    &mut producers,
                    &mut uses_by_value,
                )
            {
                replacement = Some(operation.inputs[0]);
            }

            if let Some(value) = replacement
                && value != operation.outputs[0]
                && !killed.contains(&value)
            {
                replacements.insert(operation.outputs[0], value);
                removed.insert(operation.source_operation);
            }
        }

        Self::collect_redundant_phis(context.method(), &killed, &mut replacements, &mut removed);
        if replacements.is_empty() {
            return false;
        }

        context.replace_uses(&replacements);
        let transformed: Vec<SsaOperation> = context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .map(|operation| {
                if removed.contains(&operation.source_operation) {
                    context.retire(operation)
                } else {
                    operation.clone()
                }
            })
            .collect();
        context.rewrite_operations_in_order(transformed);
        true
    }
}

impl CopyPropagationPass {
    /// ARM64：`mov w8, w21` 把 32 位源零扩展进 64 位寄存器 `x8`。若其输出被 64 位按位运算消费，
    /// 则这条 `mov w` 并非无操作改名，必须保留。
    fn zero_extends_32bit_into_64bit_consumer(
        method: &SsaMethod,
        operation: &SsaOperation,
        producers: &mut Option<Producers>,
        uses_by_value: &mut Option<UsesByValue>,
    ) -> bool {
        let Some(text) = ssa_attribute(operation, "operand-text") else {
            return false;
        };
        let text = text.trim_start();
        if text.is_empty() || !matches!(text.as_bytes()[0], b'w' | b'W') {
            return false;
        }

        // `fmov w10, s0` 是 32 位标量浮点到 GPR 的位搬移（不是带符号 int32 的零扩展），保持传播。
        if let Some(source) = method.values.get(&operation.inputs[0])
            && source.variable.starts_with('v')
        {
            return false;
        }

        if uses_by_value.is_none() {
            *uses_by_value = Some(Self::build_uses_by_value(method));
        }
        let uses = uses_by_value.as_ref().unwrap();
        let output = operation.outputs[0];

        // 若源值本身来自 64 位定义或入口活入寄存器（Version == 0），则 `mov wD, wN` 既截断又清零高 32 位。
        let source = method.values.get(&operation.inputs[0]);
        let truncates_wider_source = source.is_some_and(|source| {
            source.constant.is_none()
                && (source.width > 32 || source.version == 0)
                && !Self::produced_by_32bit_register_write(method, operation.inputs[0], producers)
        });
        // 仅在源值确由 64 位指令写出时，才把 `mov w` 视为对调用/返回的显式 32 位清零。
        let truncates_explicit_64bit_producer = source.is_some_and(|source| {
            source.constant.is_none()
                && source.version > 0
                && Self::produced_by_64bit_register_write(method, operation.inputs[0], producers)
        });

        // 沿 Phi 传递追踪实际消费者。
        let mut visited: IndexSet<SsaValueId> = IndexSet::from([output]);
        let mut worklist: VecDeque<SsaValueId> = VecDeque::from([output]);
        while let Some(current) = worklist.pop_front() {
            let Some(current_consumers) = uses.get(&current) else {
                continue;
            };

            for candidate in current_consumers.clone() {
                if candidate.opcode == MachineOpcode::Phi {
                    if candidate.outputs.len() == 1 && visited.insert(candidate.outputs[0]) {
                        worklist.push_back(candidate.outputs[0]);
                    }
                    continue;
                }

                // `str w9, [x8]` 的 'w' 开头文本不可丢掉 32 位零扩展（基址消费整颗 64 位）。
                if truncates_wider_source
                    && matches!(candidate.opcode, MachineOpcode::Load | MachineOpcode::Store)
                    && Self::uses_as_64bit_address_or_index(&candidate, current)
                {
                    return true;
                }

                // `fmov d0, x8` 的源是 64 位 x8。
                if truncates_wider_source
                    && matches!(
                        candidate.opcode,
                        MachineOpcode::Copy | MachineOpcode::BitCast
                    )
                    && Self::is_64bit_float_move_from_gpr(&candidate)
                {
                    return true;
                }

                // `scvtf d0, x8` 消费 64 位整数源寄存器。
                if truncates_wider_source
                    && candidate.opcode == MachineOpcode::FloatConvert
                    && Self::is_64bit_gpr_source_operand(&candidate, method, current)
                {
                    return true;
                }

                // `bfi`/`extr`/`ror`/`rev`/`clz` 等操作 64 位寄存器。
                if truncates_wider_source
                    && matches!(
                        candidate.opcode,
                        MachineOpcode::Opaque | MachineOpcode::Piece | MachineOpcode::Subpiece
                    )
                    && Self::is_64bit_consumer(&candidate, method)
                {
                    return true;
                }

                if truncates_explicit_64bit_producer
                    && matches!(
                        candidate.opcode,
                        MachineOpcode::Call | MachineOpcode::TailCall | MachineOpcode::Return
                    )
                {
                    return true;
                }

                let is_bitwise = matches!(
                    candidate.opcode,
                    MachineOpcode::Or | MachineOpcode::And | MachineOpcode::Xor
                );
                let is_width_sensitive_64 = truncates_wider_source
                    && matches!(
                        candidate.opcode,
                        MachineOpcode::LogicalShiftRight
                            | MachineOpcode::ArithmeticShiftRight
                            | MachineOpcode::ShiftLeft
                            | MachineOpcode::UnsignedDivide
                            | MachineOpcode::SignedDivide
                            | MachineOpcode::Compare
                            | MachineOpcode::Store
                            | MachineOpcode::Multiply
                            | MachineOpcode::Add
                            | MachineOpcode::Subtract
                            | MachineOpcode::ConditionalBranch
                            | MachineOpcode::Select
                    );
                if !is_bitwise && !is_width_sensitive_64 {
                    continue;
                }

                let Some(use_text) = ssa_attribute(&candidate, "operand-text") else {
                    continue;
                };
                let use_text = use_text.trim_start();
                if use_text.is_empty() || !matches!(use_text.as_bytes()[0], b'x' | b'X') {
                    continue;
                }

                // `and x8, x20, #0xff` 这类掩码高 32 位全为 0 的 64 位按位与本身就清零高 32 位，
                // `mov w20, w0` 对其完全是冗余改名，不应阻止拷贝传播。但 `bic` 绝不能豁免！
                if candidate.opcode == MachineOpcode::And
                    && ssa_attribute(&candidate, "invert-rhs") != Some("true")
                    && candidate.inputs.iter().any(|input| {
                        *input != current
                            && method
                                .values
                                .get(input)
                                .and_then(|mask_val| mask_val.constant)
                                .is_some_and(|mask| mask & !0xFFFF_FFFFu64 == 0)
                    })
                {
                    continue;
                }

                return true;
            }
        }

        false
    }

    fn uses_as_64bit_address_or_index(operation: &SsaOperation, value: SsaValueId) -> bool {
        let Some(attributes) = operation.attributes.as_ref() else {
            return false;
        };

        if let Some(addr_text) = attributes.get("addressInput")
            && let Ok(addr_idx) = addr_text.trim().parse::<i32>()
            && addr_idx >= 0
            && (addr_idx as usize) < operation.inputs.len()
            && operation.inputs[addr_idx as usize] == value
        {
            return true;
        }

        if let Some(idx_text) = attributes.get("indexInput")
            && let Ok(idx_pos) = idx_text.trim().parse::<i32>()
            && idx_pos >= 0
            && (idx_pos as usize) < operation.inputs.len()
            && operation.inputs[idx_pos as usize] == value
        {
            let text = ssa_attribute(operation, "operand-text").unwrap_or("");
            let lower = text.to_lowercase();
            if !lower.contains("sxtw") && !lower.contains("uxtw") {
                return true;
            }
        }

        false
    }

    fn is_64bit_float_move_from_gpr(operation: &SsaOperation) -> bool {
        let Some(text) = ssa_attribute(operation, "operand-text").filter(|text| !text.is_empty())
        else {
            return false;
        };

        let Some(comma) = text.find(',') else {
            return false;
        };

        let dst = text[..comma].trim_start();
        let src = text[comma + 1..].trim_start();
        !dst.is_empty()
            && matches!(dst.as_bytes()[0], b'd' | b'D')
            && !src.is_empty()
            && matches!(src.as_bytes()[0], b'x' | b'X')
    }

    fn is_64bit_gpr_source_operand(
        operation: &SsaOperation,
        method: &SsaMethod,
        current: SsaValueId,
    ) -> bool {
        if let Some(text) = ssa_attribute(operation, "operand-text").filter(|text| !text.is_empty())
            && let Some(comma) = text.find(',')
        {
            let src = text[comma + 1..].trim_start();
            if !src.is_empty() && matches!(src.as_bytes()[0], b'x' | b'X') {
                return true;
            }

            if !src.is_empty() && matches!(src.as_bytes()[0], b'w' | b'W') {
                return false;
            }
        }

        method
            .values
            .get(&current)
            .is_some_and(|info| info.width >= 64)
    }

    fn is_64bit_consumer(operation: &SsaOperation, method: &SsaMethod) -> bool {
        if let Some(text) = ssa_attribute(operation, "operand-text").filter(|text| !text.is_empty())
        {
            let trimmed = text.trim_start();
            if !trimmed.is_empty() && matches!(trimmed.as_bytes()[0], b'x' | b'X') {
                return true;
            }

            if !trimmed.is_empty() && matches!(trimmed.as_bytes()[0], b'w' | b'W') {
                return false;
            }
        }

        operation.outputs.iter().any(|output| {
            method
                .values
                .get(output)
                .is_some_and(|info| info.width >= 64)
        })
    }

    fn produced_by_32bit_register_write(
        method: &SsaMethod,
        value: SsaValueId,
        producers: &mut Option<Producers>,
    ) -> bool {
        if producers.is_none() {
            *producers = Some(Self::build_producers(method));
        }
        producers
            .as_ref()
            .unwrap()
            .get(&value)
            .and_then(|producer| ssa_attribute(producer, "operand-text"))
            .is_some_and(|text| {
                let trimmed = text.trim_start();
                !trimmed.is_empty() && matches!(trimmed.as_bytes()[0], b'w' | b'W')
            })
    }

    fn produced_by_64bit_register_write(
        method: &SsaMethod,
        value: SsaValueId,
        producers: &mut Option<Producers>,
    ) -> bool {
        if producers.is_none() {
            *producers = Some(Self::build_producers(method));
        }
        producers
            .as_ref()
            .unwrap()
            .get(&value)
            .and_then(|producer| ssa_attribute(producer, "operand-text"))
            .is_some_and(|text| {
                let trimmed = text.trim_start();
                !trimmed.is_empty() && matches!(trimmed.as_bytes()[0], b'x' | b'X')
            })
    }

    fn build_producers(method: &SsaMethod) -> Producers {
        let mut producers: Producers = IndexMap::new();
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            for output in operation.outputs.iter() {
                producers
                    .entry(*output)
                    .or_insert_with(|| operation.clone());
            }
        }
        producers
    }

    fn build_uses_by_value(method: &SsaMethod) -> UsesByValue {
        let mut map: UsesByValue = IndexMap::new();
        for block in method.blocks.values() {
            for op in block.operations.iter() {
                for input in op.inputs.iter() {
                    map.entry(*input).or_default().push(op.clone());
                }

                for phi_input in op.phi_inputs.iter() {
                    map.entry(phi_input.value).or_default().push(op.clone());
                }
            }
        }

        map
    }

    /// `fmov s0, w1` 只搬 w1 的低 32 位。x1 若是更宽的值，s0 是它的第 0 条 32 位 lane，不是它的别名。
    fn moves_low_bits_of_a_wider_value(
        method: &SsaMethod,
        operation: &SsaOperation,
        producers: &mut Option<Producers>,
    ) -> bool {
        (ssa_attribute(operation, "float-immediate").is_some_and(|text| {
            text.trim().parse::<i32>().is_ok_and(|moved| {
                method
                    .values
                    .get(&operation.inputs[0])
                    .is_some_and(|source| source.constant.is_none() && source.width > moved)
            })
        })) || Self::moves_low_lane_of_a_vector(method, operation, producers)
    }

    /// 反方向同理：`fmov w8, s0` 只搬 v0 的低 32 位。v0 若是按 lane 算出来的向量，w8 是它的第 0 条 lane。
    fn moves_low_lane_of_a_vector(
        method: &SsaMethod,
        operation: &SsaOperation,
        producers: &mut Option<Producers>,
    ) -> bool {
        let Some(source) = method.values.get(&operation.inputs[0]) else {
            return false;
        };
        if source.constant.is_some()
            || !source.variable.starts_with('v')
            || method
                .values
                .get(&operation.outputs[0])
                .is_none_or(|target| target.width <= 0 || source.width <= target.width)
        {
            return false;
        }
        let target_width = method.values[&operation.outputs[0]].width;

        if producers.is_none() {
            *producers = Some(Self::build_producers(method));
        }
        let producers = producers.as_ref().unwrap();
        let mut seen: IndexSet<SsaValueId> = IndexSet::new();
        let mut work: VecDeque<SsaValueId> = VecDeque::from([operation.inputs[0]]);
        while let Some(current) = work.pop_front() {
            if !seen.insert(current) {
                continue;
            }
            let Some(producer) = producers.get(&current) else {
                continue;
            };

            if producer.opcode == MachineOpcode::Phi {
                for phi_input in producer.phi_inputs.iter() {
                    work.push_back(phi_input.value);
                }
                continue;
            }

            let attributes = producer.attributes.as_ref();
            let text = attributes
                .and_then(|attributes| attributes.get("operand-text"))
                .map(|value| value.as_ref())
                .unwrap_or("");
            // `ldr q0, [sp]` 读进来的 16 字节里装着几条 lane，w8 只是低 32 位。
            if producer.opcode == MachineOpcode::Load
                && attributes
                    .and_then(|attributes| attributes.get("size"))
                    .and_then(|size| size.trim().parse::<i32>().ok())
                    .is_some_and(|loaded| loaded * 8 > target_width)
            {
                return true;
            }

            let lanes = attributes.and_then(|attributes| attributes.get("simd-lanes"));
            let family = attributes.and_then(|attributes| attributes.get("family"));
            if lanes.is_some_and(|lanes| lanes.as_ref() != "1")
                || attributes
                    .and_then(|attributes| attributes.get("vector-insert"))
                    .is_some_and(|value| value.as_ref() == "true")
                || matches!(
                    family.map(|value| value.as_ref()),
                    Some("simd-compare" | "simd-select")
                )
                || text.contains(".8b")
                || text.contains(".16b")
                || text.contains(".2s")
                || text.contains(".4s")
                || text.contains(".2d")
            {
                return true;
            }
        }

        false
    }

    /// 冗余 φ 消除（Braun 等 2013，含强连通分量）：一个 φ 若除自己外只剩一个不同的操作数，它就是那个操作数的别名。
    fn collect_redundant_phis(
        method: &SsaMethod,
        killed: &IndexSet<SsaValueId>,
        replacements: &mut IndexMap<SsaValueId, SsaValueId>,
        removed: &mut IndexSet<OperationId>,
    ) {
        let mut phis: IndexMap<SsaValueId, (SsaOperation, Vec<SsaValueId>)> = IndexMap::new();
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.opcode == MachineOpcode::Phi
                && operation.outputs.len() == 1
                && !operation.phi_inputs.is_empty()
                && operation.memory_output.is_none()
            {
                let operands: Vec<SsaValueId> = operation
                    .phi_inputs
                    .iter()
                    .map(|input| Self::resolve(replacements, input.value))
                    .collect::<IndexSet<_>>()
                    .into_iter()
                    .collect();
                phis.insert(operation.outputs[0], (operation.clone(), operands));
            }
        }

        if phis.is_empty() {
            return;
        }

        // Tarjan：强连通分量按「被引用的先出」的顺序产出，外层 φ 看到的是已经化简过的操作数。
        let mut index: IndexMap<SsaValueId, i32> = IndexMap::new();
        let mut low: IndexMap<SsaValueId, i32> = IndexMap::new();
        let mut on_stack: IndexSet<SsaValueId> = IndexSet::new();
        let mut stack: Vec<SsaValueId> = Vec::new();
        let mut components: Vec<Vec<SsaValueId>> = Vec::new();
        let mut counter: i32 = 0;
        for root in phis.keys().copied().collect::<Vec<_>>() {
            if index.contains_key(&root) {
                continue;
            }

            let mut work: Vec<(SsaValueId, usize)> = vec![(root, 0)];
            index.insert(root, counter);
            low.insert(root, counter);
            counter += 1;
            stack.push(root);
            on_stack.insert(root);
            while let Some((node, next)) = work.pop() {
                let operands = phis[&node].1.clone();
                if next < operands.len() {
                    work.push((node, next + 1));
                    let target = operands[next];
                    if !phis.contains_key(&target) {
                        continue;
                    }

                    if !index.contains_key(&target) {
                        index.insert(target, counter);
                        low.insert(target, counter);
                        counter += 1;
                        stack.push(target);
                        on_stack.insert(target);
                        work.push((target, 0));
                    } else if on_stack.contains(&target) {
                        let target_index = index[&target];
                        let entry = low.get_mut(&node).unwrap();
                        *entry = std::cmp::min(*entry, target_index);
                    }

                    continue;
                }

                if low[&node] == index[&node] {
                    let mut component: Vec<SsaValueId> = Vec::new();
                    loop {
                        let member = stack.pop().unwrap();
                        on_stack.shift_remove(&member);
                        component.push(member);
                        if member == node {
                            break;
                        }
                    }
                    components.push(component);
                }

                if let Some((parent, _)) = work.last().copied() {
                    let node_low = low[&node];
                    let entry = low.get_mut(&parent).unwrap();
                    *entry = std::cmp::min(*entry, node_low);
                }
            }
        }

        for component in components {
            let members: IndexSet<SsaValueId> = component.iter().copied().collect();
            let mut outside: IndexSet<SsaValueId> = IndexSet::new();
            for member in &component {
                for operand in &phis[member].1 {
                    let resolved = Self::resolve(replacements, *operand);
                    if !members.contains(&resolved) {
                        outside.insert(resolved);
                    }
                }
            }

            if outside.len() != 1 {
                continue;
            }
            let alias = outside.iter().next().copied().unwrap();
            if killed.contains(&alias) {
                continue;
            }

            for member in &component {
                replacements.insert(*member, alias);
                removed.insert(phis[member].0.source_operation);
            }
        }
    }

    fn resolve(replacements: &IndexMap<SsaValueId, SsaValueId>, value: SsaValueId) -> SsaValueId {
        let mut resolved = value;
        let mut seen: IndexSet<SsaValueId> = IndexSet::new();
        while let Some(next) = replacements.get(&resolved).copied() {
            if !seen.insert(resolved) {
                break;
            }
            resolved = next;
        }

        resolved
    }

    fn killed_values(method: &SsaMethod) -> IndexSet<SsaValueId> {
        method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .flat_map(|operation| operation.kills.iter().copied())
            .collect()
    }
}
