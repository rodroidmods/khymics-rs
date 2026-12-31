//! Port of `Khymics.Decompiler/Analysis/StackSlotAnalysis.Indexed.cs`
//! (partial `StackSlotAnalyzer` indexed-access support).

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    MachineMethod, MachineOpcode, OperationId, SsaMethod, SsaOperation, SsaValueId,
};

use super::register_operand_modifier::RegisterOperandModifier;
use super::stack_reload_analysis::{StackReloadAnalysis, operation_key};
use super::stack_slot_analysis::{StackSlot, StackSlotAnalysisResult, StackSlotAnalyzer};

/// 按寄存器下标访问的帧访存（`str x8, [x9, x19, lsl #3]`，基址是已知栈地址、下标在机器层不是常量）：
/// 访问落在 `Object + (下标 << Shift)` 起的 `Size` 字节。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexedStackAccess {
    pub operation: OperationId,
    pub object: i64,
    pub index_input_index: i32,
    pub shift: i32,
    pub sign_extended_word: bool,
    pub zero_extended_word: bool,
    pub size: i32,
}

/// 按下标访问的帧对象各自盖住哪段。`conservative` 里的从对象起点算到下一处逃逸；
/// 其余只盖 `proven` 给出的区间——没给就是空，那是乐观假设，要在建好的 SSA 上用常量下标验证（`StackSlotAnalyzer::check_indexed_extents`）。
#[derive(Clone, Debug, Default)]
pub struct IndexedStackExtents {
    pub proven: IndexMap<i64, Arc<[(i64, i64)]>>,
    pub conservative: IndexSet<i64>,
}

impl IndexedStackExtents {
    pub fn optimistic() -> Self {
        Self {
            proven: IndexMap::new(),
            conservative: IndexSet::new(),
        }
    }
}

/// 下标合法范围的上限（元素个数）：再大的常量下标当作没算出来，按保守区间处理。
const INDEXED_STACK_INDEX_LIMIT: i64 = 1 << 20;
const MAXIMUM_INDEX_VALUES: usize = 8;

impl StackSlotAnalyzer {
    pub(crate) fn describe_indexed_access(
        method: &MachineMethod,
        operation: &khymics_core::ir::MachineOperation,
        indexed_object: i64,
    ) -> Option<IndexedStackAccess> {
        let index_input = Self::try_int(operation, &["indexInput"])?;
        if index_input < 0 || index_input as usize >= operation.inputs.len() {
            return None;
        }

        let shift = Self::try_int(operation, &["index-shift"]).unwrap_or(0);
        let address_index =
            Self::try_int(operation, &["addressInput", "address.input"]).unwrap_or(0);
        let size = Self::access_size(method, operation, address_index);
        if !(0..=4).contains(&shift) || size <= 0 {
            return None;
        }

        let text = Self::try_attribute(operation, "operand-text").unwrap_or("");
        let contains = |needle: &str| text.to_lowercase().contains(needle);
        Some(IndexedStackAccess {
            operation: operation.id,
            object: indexed_object,
            index_input_index: index_input,
            shift,
            sign_extended_word: contains("sxtw"),
            zero_extended_word: contains("uxtw"),
            size,
        })
    }

    /// 验证按下标访问的乐观假设：在按假设建好、跑完常量传播的 SSA 上看每次下标的值，
    /// 每次都是常量、落点又都碰不到已提升的槽，假设就成立。不成立时给出改进的假设。
    pub fn check_indexed_extents(
        stack: &StackSlotAnalysisResult,
        method: &SsaMethod,
        constants: &IndexMap<SsaValueId, u64>,
        forwarded_slots: Option<&[StackSlot]>,
    ) -> (bool, Option<IndexedStackExtents>) {
        let Some(assumed) = stack.indexed_extents.clone() else {
            return (true, None);
        };
        if stack.assumed_indexed_accesses.is_empty() {
            return (true, None);
        }

        let mut operations: IndexMap<OperationId, Vec<&SsaOperation>> = IndexMap::new();
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if matches!(operation.opcode, MachineOpcode::Load | MachineOpcode::Store) {
                operations
                    .entry(operation.source_operation)
                    .or_default()
                    .push(operation);
            }
        }
        let mut failed: IndexSet<i64> = IndexSet::new();
        let mut indices: Vec<(IndexedStackAccess, SsaValueId)> = Vec::new();
        for access in stack.assumed_indexed_accesses.iter() {
            // 读出的值没人用、整条已删：它读哪儿都与结果无关。
            let Some(found) = operations.get(&access.operation) else {
                continue;
            };

            for operation in found {
                let index_attribute = operation
                    .attributes
                    .as_ref()
                    .and_then(|attributes| attributes.get("indexInput"))
                    .map(|value| value.as_ref());
                if index_attribute != Some(access.index_input_index.to_string().as_str())
                    || access.index_input_index as usize >= operation.inputs.len()
                {
                    failed.insert(access.object);
                    continue;
                }

                indices.push((*access, operation.inputs[access.index_input_index as usize]));
            }
        }

        let mut touched: IndexMap<i64, IndexSet<(i64, i64)>> = IndexMap::new();
        let mut value_sets = IndexValueSets::new(method, constants, stack);
        for (access, index) in &indices {
            if failed.contains(&access.object) {
                continue;
            }

            let raw_values = value_sets.of(*index);
            let elements: Option<Vec<Option<i64>>> = raw_values.as_ref().map(|values| {
                values
                    .iter()
                    .map(|raw| Self::index_value(*raw, access))
                    .collect()
            });
            let elements = match elements {
                Some(values)
                    if !values.is_empty() && values.iter().all(|value| value.is_some()) =>
                {
                    values
                }
                _ => {
                    if crate::cached_env!("IL2CPP_TRACE_STACKSLOT") == Some("2") {
                        let producer = method
                            .blocks
                            .values()
                            .flat_map(|block| block.operations.iter())
                            .find(|operation| operation.outputs.contains(index));
                        let raw_text = match &raw_values {
                            Some(raw) => {
                                let joined: Vec<String> =
                                    raw.iter().map(|bits| format!("0x{:X}", bits)).collect();
                                format!(" 值集={{{}}}", joined.join(","))
                            }
                            None => " 值集=无".to_string(),
                        };
                        let constant_text = constants
                            .get(index)
                            .map(|bits| format!("=0x{:X}", bits))
                            .unwrap_or_default();
                        eprintln!(
                            "[ssx] {}\t下标不是常量：访存 {} 对象 {} 下标 {}{}{}\t定义 {:?}({}{})",
                            method.method,
                            access.operation,
                            access.object,
                            index,
                            raw_text,
                            constant_text,
                            producer.map(|operation| operation.opcode),
                            producer
                                .map(|operation| operation
                                    .inputs
                                    .iter()
                                    .map(|input| input.to_string())
                                    .collect::<Vec<_>>()
                                    .join(","))
                                .unwrap_or_default(),
                            producer
                                .filter(|operation| operation.opcode == MachineOpcode::Phi)
                                .map(|operation| {
                                    operation
                                        .phi_inputs
                                        .iter()
                                        .map(|input| {
                                            format!(
                                                "{}:{}{}",
                                                input.predecessor,
                                                input.value,
                                                constants
                                                    .get(&input.value)
                                                    .map(|c| format!("=0x{:X}", c))
                                                    .unwrap_or_else(|| Self::describe(
                                                        method,
                                                        input.value,
                                                        constants,
                                                        3
                                                    ))
                                            )
                                        })
                                        .collect::<Vec<_>>()
                                        .join(",")
                                })
                                .unwrap_or_default()
                        );
                    }

                    failed.insert(access.object);
                    continue;
                }
            };

            let ranges = touched.entry(access.object).or_default();
            for element in elements {
                let start = access.object + (element.unwrap() << access.shift);
                ranges.insert((start, start + access.size as i64));
            }
        }

        let promoted: IndexSet<StackSlot> = match forwarded_slots {
            Some(forwarded) if !forwarded.is_empty() => stack
                .promotable_slots
                .iter()
                .cloned()
                .chain(forwarded.iter().cloned())
                .collect(),
            _ => stack.promotable_slots.clone(),
        };
        let overlaps = touched.iter().any(|(owner, ranges)| {
            !failed.contains(owner)
                && ranges.iter().any(|range| {
                    promoted
                        .iter()
                        .any(|slot| slot.offset < range.1 && range.0 < slot.end())
                })
        });
        if failed.is_empty() && !overlaps {
            return (true, None);
        }

        let mut proven = assumed.proven.clone();
        for (owner, ranges) in &touched {
            if !failed.contains(owner) {
                let mut merged: Vec<(i64, i64)> = proven
                    .get(owner)
                    .map(|existing| existing.to_vec())
                    .unwrap_or_default();
                merged.extend(ranges.iter().copied());
                let merged_set: IndexSet<(i64, i64)> = merged.into_iter().collect();
                let mut merged_vec: Vec<(i64, i64)> = merged_set.into_iter().collect();
                merged_vec.sort_by_key(|range| range.0);
                proven.insert(*owner, Arc::from(merged_vec));
            }
        }

        for owner in &failed {
            proven.shift_remove(owner);
        }

        (
            false,
            Some(IndexedStackExtents {
                proven,
                conservative: assumed
                    .conservative
                    .iter()
                    .copied()
                    .chain(failed.iter().copied())
                    .collect(),
            }),
        )
    }

    /// 按寻址模式的扩展把下标寄存器的位串解成元素号；负数或大得离谱的当作没算出来。
    fn index_value(raw: u64, access: &IndexedStackAccess) -> Option<i64> {
        let element: i64 = if access.sign_extended_word {
            (raw as u32) as i32 as i64
        } else if access.zero_extended_word {
            (raw as u32) as i64
        } else {
            raw as i64
        };
        // 负下标也照算：它碰到的是基址下方那几格，安不安全与别的落点一样由「碰到的范围不盖已提升的格」判。
        if element > -INDEXED_STACK_INDEX_LIMIT && element < INDEXED_STACK_INDEX_LIMIT {
            Some(element)
        } else {
            None
        }
    }

    /// 诊断：值的定义链（几层），常量带值。
    fn describe(
        method: &SsaMethod,
        value: SsaValueId,
        constants: &IndexMap<SsaValueId, u64>,
        depth: i32,
    ) -> String {
        if let Some(bits) = constants.get(&value) {
            return format!("=0x{:X}", bits);
        }

        let producer = method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .find(|operation| operation.outputs.contains(&value));
        let Some(producer) = producer else {
            let name = method
                .values
                .get(&value)
                .map(|info| info.variable.to_string())
                .unwrap_or_else(|| "?".to_string());
            return format!("[{} 无定义]", name);
        };

        if depth <= 0 {
            return format!("[{:?}]", producer.opcode);
        }

        let inputs: Vec<String> = if producer.opcode == MachineOpcode::Phi {
            producer
                .phi_inputs
                .iter()
                .map(|input| {
                    format!(
                        "{}:{}{}",
                        input.predecessor,
                        input.value,
                        Self::describe(method, input.value, constants, depth - 1)
                    )
                })
                .collect()
        } else {
            producer
                .inputs
                .iter()
                .map(|input| {
                    format!(
                        "{}{}",
                        input,
                        Self::describe(method, *input, constants, depth - 1)
                    )
                })
                .collect()
        };
        let named = method
            .values
            .get(&value)
            .map(|info| info.variable.to_string())
            .unwrap_or_else(|| "?".to_string());
        let mnemonic = producer
            .attributes
            .as_ref()
            .and_then(|attributes| attributes.get("mnemonic"))
            .map(|value| value.as_ref())
            .unwrap_or("");
        format!(
            "[{:?}/{} {}({})]",
            producer.opcode,
            mnemonic,
            named,
            inputs.join(",")
        )
    }
}

/// 下标可能取的有限个常量：φ 取各路的并，搬运/加宽/截断逐个映射，加减逐对算（修饰按 RegisterOperandModifier）。
/// 集合超过 8 个、或碰到别的定义就算不出（None）。
struct IndexValueSets<'a> {
    method: &'a SsaMethod,
    constants: &'a IndexMap<SsaValueId, u64>,
    definitions: IndexMap<SsaValueId, &'a SsaOperation>,
    solved: IndexMap<SsaValueId, Option<IndexSet<u64>>>,
    reload_analysis: StackReloadAnalysis<'a>,
}

impl<'a> IndexValueSets<'a> {
    fn new(
        method: &'a SsaMethod,
        constants: &'a IndexMap<SsaValueId, u64>,
        stack: &'a StackSlotAnalysisResult,
    ) -> Self {
        let mut definitions: IndexMap<SsaValueId, &'a SsaOperation> = IndexMap::new();
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            for output in operation.outputs.iter() {
                definitions.entry(*output).or_insert(operation);
            }
        }
        Self {
            method,
            constants,
            definitions,
            solved: IndexMap::new(),
            reload_analysis: StackReloadAnalysis::new(method, stack),
        }
    }

    fn of(&mut self, root: SsaValueId) -> Option<IndexSet<u64>> {
        if let Some(known) = self.solved.get(&root) {
            return known.clone();
        }

        // 往回的依赖切片；不可求的定义直接定为 null。
        let mut slice: Vec<SsaValueId> = Vec::new();
        let mut in_slice: IndexSet<SsaValueId> = IndexSet::new();
        let mut pending: Vec<SsaValueId> = vec![root];
        while let Some(value) = pending.pop() {
            if !in_slice.insert(value) {
                continue;
            }

            slice.push(value);
            if self.constants.contains_key(&value) {
                continue;
            }
            let Some(definition) = self.definitions.get(&value).copied() else {
                continue;
            };

            for input in self.traced(value, definition) {
                pending.push(input);
            }
        }

        let mut state: IndexMap<SsaValueId, Option<IndexSet<u64>>> = IndexMap::new();
        for value in &slice {
            state.insert(
                *value,
                if let Some(constant) = self.constants.get(value) {
                    Some(IndexSet::from([*constant]))
                } else if let Some(definition) = self.definitions.get(value).copied()
                    && self.evaluable(*value, definition)
                {
                    Some(IndexSet::new())
                } else {
                    None
                },
            );
        }
        let mut changed = true;
        while changed {
            changed = false;
            for value in &slice {
                let Some(current) = state.get(value).cloned().flatten() else {
                    continue;
                };
                if self.constants.contains_key(value) {
                    continue;
                }

                let definition = self.definitions[value];
                let next = self.evaluate(*value, definition, &state);
                match next {
                    Some(next_set) if next_set.len() <= MAXIMUM_INDEX_VALUES => {
                        if !next_set.iter().all(|v| current.contains(v)) {
                            let mut union = current.clone();
                            union.extend(next_set);
                            if union.len() > MAXIMUM_INDEX_VALUES {
                                state.insert(*value, None);
                            } else {
                                state.insert(*value, Some(union));
                            }
                            changed = true;
                        }
                    }
                    Some(next_set) => {
                        if crate::cached_env!("IL2CPP_TRACE_STACKSLOT") == Some("2") {
                            let shown: Vec<String> = next_set
                                .iter()
                                .take(12)
                                .map(|bits| format!("0x{:X}", bits))
                                .collect();
                            eprintln!(
                                "[ssx-cut] {}\t{} 值太多：{}\t{}",
                                self.method.method,
                                value,
                                shown.join(","),
                                StackSlotAnalyzer::describe(self.method, *value, self.constants, 3)
                            );
                        }
                        state.insert(*value, None);
                        changed = true;
                    }
                    None => {
                        state.insert(*value, None);
                        changed = true;
                    }
                }
            }
        }

        for (value, set) in &state {
            self.solved.entry(*value).or_insert_with(|| set.clone());
        }

        // IL2CPP_TRACE_STACKSLOT=2：切片里求不出的那几个值（没有前驱是求不出的那种，即断点）。
        if state.get(&root).is_none_or(|set| set.is_none())
            && crate::cached_env!("IL2CPP_TRACE_STACKSLOT") == Some("2")
        {
            for value in &slice {
                if state[value].is_some() {
                    continue;
                }
                let unsourced = match self.definitions.get(value) {
                    None => true,
                    Some(definition) => !self
                        .traced(*value, definition)
                        .iter()
                        .any(|input| state.get(input).is_some_and(|inner| inner.is_none())),
                };
                if !unsourced {
                    continue;
                }
                let definition = self.definitions.get(value).copied();
                eprintln!(
                    "[ssx-cut] {}\t{}\t{:?}/{}\t{}",
                    self.method.method,
                    value,
                    definition.map(|operation| operation.opcode),
                    definition
                        .and_then(|operation| operation
                            .attributes
                            .as_ref()
                            .and_then(|attributes| attributes.get("mnemonic")))
                        .map(|value| value.as_ref())
                        .unwrap_or("无定义"),
                    definition
                        .map(|operation| operation
                            .inputs
                            .iter()
                            .map(|input| input.to_string())
                            .collect::<Vec<_>>()
                            .join(","))
                        .unwrap_or_default()
                );
            }
            // The line above prints `None` via Debug for a missing definition opcode,
            // matching the C# `?? "无定义"` only partially; see manifest.
        }

        state.get(&root).cloned().unwrap()
    }

    fn traced(&mut self, value: SsaValueId, operation: &SsaOperation) -> Vec<SsaValueId> {
        if operation.opcode == MachineOpcode::Phi {
            return operation
                .phi_inputs
                .iter()
                .map(|input| input.value)
                .collect();
        }
        if operation.opcode == MachineOpcode::Load {
            return self
                .reload(value, operation)
                .map(|reload| reload.writers.to_vec())
                .unwrap_or_default();
        }
        if self.evaluable(value, operation) {
            return operation.inputs.to_vec();
        }
        Vec::new()
    }

    fn evaluable(&mut self, value: SsaValueId, operation: &SsaOperation) -> bool {
        operation.opcode == MachineOpcode::Phi
            || (operation.opcode == MachineOpcode::Load && self.reload(value, operation).is_some())
            || (operation.outputs.len() == 1
                && operation.memory_output.is_none()
                && matches!(
                    operation.opcode,
                    MachineOpcode::Copy
                        | MachineOpcode::BitCast
                        | MachineOpcode::ZeroExtend
                        | MachineOpcode::SignExtend
                        | MachineOpcode::Truncate
                        | MachineOpcode::Add
                        | MachineOpcode::Subtract
                )
                && operation
                    .attributes
                    .as_ref()
                    .and_then(|attributes| attributes.get("vector-splat"))
                    .map(|value| value.as_ref())
                    != Some("true"))
    }

    fn reload(
        &mut self,
        value: SsaValueId,
        load: &SsaOperation,
    ) -> Option<super::stack_reload_analysis::StackReload> {
        self.reload_analysis.reload(value, load)
    }

    fn evaluate(
        &mut self,
        defined: SsaValueId,
        operation: &SsaOperation,
        state: &IndexMap<SsaValueId, Option<IndexSet<u64>>>,
    ) -> Option<IndexSet<u64>> {
        if operation.opcode == MachineOpcode::Load {
            let reload = self.reload(defined, operation)?;
            let width = self
                .method
                .values
                .get(&defined)
                .map(|output| output.width)
                .unwrap_or(64);
            let mut loaded: IndexSet<u64> = IndexSet::new();
            for writer in reload.writers.iter() {
                let written = state.get(writer).and_then(|set| set.as_ref())?;
                for bits in written {
                    let bytes = reload.size * 8;
                    let mut stored = if bytes < 64 {
                        bits & ((1u64 << bytes) - 1)
                    } else {
                        *bits
                    };
                    if reload.signed && bytes < 64 && (stored >> (bytes - 1) & 1) != 0 {
                        stored |= !0u64 << bytes;
                    }
                    loaded.insert(if width > 0 && width < 64 {
                        stored & ((1u64 << width) - 1)
                    } else {
                        stored
                    });
                }
            }
            return Some(loaded);
        }

        if operation.opcode == MachineOpcode::Phi {
            let mut union: IndexSet<u64> = IndexSet::new();
            for input in operation.phi_inputs.iter() {
                let set = state.get(&input.value).and_then(|set| set.as_ref())?;
                union.extend(set.iter().copied());
            }
            return Some(union);
        }

        let mut inputs: Vec<IndexSet<u64>> = Vec::new();
        for input in operation.inputs.iter() {
            let set = state.get(input).and_then(|set| set.as_ref())?;
            inputs.push(set.clone());
        }

        if inputs.iter().any(|set| set.is_empty()) {
            return Some(IndexSet::new());
        }

        let mut result: IndexSet<u64> = IndexSet::new();
        if inputs.len() == 1 {
            for value in &inputs[0] {
                let evaluated = self.try_evaluate_index(operation, &[*value])?;
                result.insert(evaluated);
            }
            return Some(result);
        }

        if inputs.len() != 2
            || inputs[0].len() * inputs[1].len() > MAXIMUM_INDEX_VALUES * MAXIMUM_INDEX_VALUES
        {
            return None;
        }

        for left in &inputs[0] {
            for right in &inputs[1] {
                let evaluated = self.try_evaluate_index(operation, &[*left, *right])?;
                result.insert(evaluated);
            }
        }

        Some(result)
    }

    /// 搬运 / 加宽 / 截断 / 加减的一次求值，结果按输出宽度截断；加减的第二源带移位 / 扩展修饰时按修饰算，说不清的修饰与取反不算。
    fn try_evaluate_index(&self, operation: &SsaOperation, inputs: &[u64]) -> Option<u64> {
        let width = self
            .method
            .values
            .get(&operation.outputs[0])
            .map(|output| output.width)
            .unwrap_or(64);
        let mask = |bits: u64, bit_width: i32| -> u64 {
            if bit_width > 0 && bit_width < 64 {
                bits & ((1u64 << bit_width) - 1)
            } else {
                bits
            }
        };
        let attribute = |key: &str| -> Option<&str> {
            operation
                .attributes
                .as_ref()
                .and_then(|attributes| attributes.get(key))
                .map(|value| value.as_ref())
        };
        match operation.opcode {
            MachineOpcode::Copy | MachineOpcode::BitCast | MachineOpcode::Truncate
                if inputs.len() == 1 =>
            {
                Some(mask(inputs[0], width))
            }
            MachineOpcode::ZeroExtend if inputs.len() == 1 => {
                let decode = |mnemonic: &str, input: SsaValueId| -> i32 {
                    match mnemonic {
                        "uxtb" => 8,
                        "uxth" => 16,
                        "uxtw" => 32,
                        _ => self
                            .method
                            .values
                            .get(&input)
                            .map(|value| value.width)
                            .unwrap_or(width),
                    }
                };
                let mnemonic = attribute("mnemonic").unwrap_or("").to_lowercase();
                let source_bits = decode(&mnemonic, operation.inputs[0]);
                Some(mask(mask(inputs[0], source_bits), width))
            }
            MachineOpcode::SignExtend if inputs.len() == 1 => {
                let decode = |mnemonic: &str, input: SsaValueId| -> i32 {
                    match mnemonic {
                        "sxtb" => 8,
                        "sxth" => 16,
                        "sxtw" => 32,
                        _ => self
                            .method
                            .values
                            .get(&input)
                            .map(|value| value.width)
                            .unwrap_or(width),
                    }
                };
                let mnemonic = attribute("mnemonic").unwrap_or("").to_lowercase();
                let source_bits = decode(&mnemonic, operation.inputs[0]);
                let mut bits = mask(inputs[0], source_bits);
                if source_bits > 0 && source_bits < 64 && (bits >> (source_bits - 1) & 1) != 0 {
                    bits |= !0u64 << source_bits;
                }
                Some(mask(bits, width))
            }
            MachineOpcode::Add | MachineOpcode::Subtract if inputs.len() == 2 => {
                let op_mnemonic = attribute("mnemonic").unwrap_or("");
                if attribute("invert-rhs") == Some("true")
                    || op_mnemonic.eq_ignore_ascii_case("mneg")
                {
                    return None;
                }

                let mut second = inputs[1];
                if RegisterOperandModifier::has_ssa(operation) {
                    let modifier = RegisterOperandModifier::try_parse_ssa(operation)?;
                    second = RegisterOperandModifier::apply(second, modifier, width);
                }

                let value = if operation.opcode == MachineOpcode::Add {
                    inputs[0].wrapping_add(second)
                } else {
                    inputs[0].wrapping_sub(second)
                };
                Some(mask(value, width))
            }
            _ => None,
        }
    }
}

// Keep operation_key referenced: StackReload exact keys are operation pointers.
#[allow(dead_code)]
fn _operation_key_marker(operation: &SsaOperation) -> usize {
    operation_key(operation)
}
