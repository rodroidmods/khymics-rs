//! Port of `Khymics.Decompiler/Dynamic/MachineExecutionMemory.cs` (277 lines):
//! `MachineExecutionContext` 的 partial 第二部分——`TryLoad`/`TryStore`/
//! `TryPhi` 与地址计算、写回、符号扩展等辅助逻辑。结构体本体与字段见兄弟
//! 文件 `crate::dynamic::machine_execution_context::MachineExecutionContext`
//! （字段 `method: &MachineMethod`、`request: &ProbeRequest`、
//! `budget: ProbeBudgetGuard`、`memory: InterpreterMemory`、
//! `values: HashMap<ValueId, EvaluatedValue>`、`accesses: Vec<MemoryAccess>`
//! 均为 `pub(crate)`，与 C# partial class 的共享字段一一对应）。
//!
//! NOTE(port) — 已落盘兄弟签名（按签名调用，未做本地镜像）：
//! - `crate::dynamic::interpreter_memory::InterpreterMemory`：
//!   `try_read(&mut self, budget: &mut ProbeBudgetGuard, address: u64,
//!   size: i32) -> Option<u64>`、`try_write(&mut self, budget:
//!   &mut ProbeBudgetGuard, address: u64, size: i32, value: u64) -> bool`
//!   （预算仍归上下文按值持有，内存每次操作借用，见该文件模块头）。
//! - `crate::dynamic::probe_budget_guard::ProbeBudgetGuard`：
//!   `consume_trace_entries(&mut self, count: i32) -> bool`、
//!   `fail(&mut self, reason: StopReason) -> bool`、
//!   `failure_reason(&self) -> Option<StopReason>`。
//! - `crate::dynamic::behavior_digest::BehaviorDigestBuilder::
//!   normalize_address(request: &ProbeRequest, value: u64) -> String`。
//! - `crate::dynamic::machine_value_evaluator::EvaluatedValue`：字段
//!   `bits/width/expression`，`create(bits, width, impl Into<String>)`、
//!   `is_supported_width(width) -> bool`、`signed_value(&self) -> i64`。
//!
//! NOTE(port) — 解析细节：C# `NumberStyles.None`（`TryPhi` 索引与 `GetSize`
//! 的 `"size"` 属性）只接受 ASCII 十进制数字串（无符号、无空白），由本地
//! `parse_number_styles_none` 复刻；`NumberStyles.Integer`（`AttributeInt`/
//! `AttributeLong`）允许首尾空白与前导符号，由 `trim().parse()` 复刻。
//! C# `<<` 的移位计数按 6 位掩码（`wrapping_shl` 同语义）；`WriteBack` 的
//! `addressExpression` 参数在 C# 体内未被使用，原样保留为 `_address_expression`。
//! 注意不对称性（逐字保留）：`TryStore` 在写回后恒返回 `true`（即使写回把
//! 预算置为失败），`TryLoad` 则返回 `_budget.FailureReason is null`。

use khymics_core::ir::{MachineBasicBlock, MachineOperation};
use khymics_core::model::try_add_uint64;

use crate::dynamic::behavior_digest::BehaviorDigestBuilder;
use crate::dynamic::machine_execution_context::MachineExecutionContext;
use crate::dynamic::machine_value_evaluator::EvaluatedValue;
use crate::dynamic::probe_models::{MemoryAccess, MemoryAccessKind, StopReason};

/// C# 属性读取小助手（`operation.Attributes` 为 `IndexMap<Arc<str>, Arc<str>>`）。
fn attribute<'a>(operation: &'a MachineOperation, key: &str) -> Option<&'a str> {
    operation.attributes.get(key).map(|value| value.as_ref())
}

/// C# `int.TryParse(text, NumberStyles.None, InvariantCulture, out var)`：
/// 仅非空 ASCII 数字串、溢出即失败。
fn parse_number_styles_none(text: &str) -> Option<i32> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse::<i32>().ok()
}

/// C# 自定义数值格式 `{value:+#;-#;+0}`：正数 `+n`、负数 `-n`（绝对值）、零 `+0`。
fn format_signed_offset(value: i64) -> String {
    if value > 0 {
        format!("+{value}")
    } else if value < 0 {
        format!("-{}", value.unsigned_abs())
    } else {
        "+0".to_string()
    }
}

impl<'a> MachineExecutionContext<'a> {
    /// C# `public bool TryLoad(MachineOperation operation,
    /// IReadOnlyList<EvaluatedValue> inputs)`。
    pub fn try_load(&mut self, operation: &MachineOperation, inputs: &[EvaluatedValue]) -> bool {
        let Some((address, address_expression)) = Self::try_address(operation, inputs) else {
            return false;
        };
        if operation.outputs.is_empty() {
            return false;
        }

        let pair = Self::is_true(operation, "pair");
        let destination_count: usize = if pair { 2 } else { 1 };
        let first_width = self
            .method
            .values
            .get(&operation.outputs[0])
            .map(|value| value.width)
            .unwrap_or(0);
        let total_size = Self::get_size(operation, first_width);
        let element_size = if pair { total_size / 2 } else { total_size };
        if element_size <= 0 || element_size > 8 || operation.outputs.len() < destination_count {
            return false;
        }

        for index in 0..destination_count {
            let Some(element_address) =
                try_add_uint64(address, (index as i32 * element_size) as u64)
            else {
                return false;
            };
            let Some(raw_value) =
                self.memory
                    .try_read(&mut self.budget, element_address, element_size)
            else {
                return false;
            };
            if !self.budget.consume_trace_entries(1) {
                return false;
            }
            let output_id = operation.outputs[index];
            let Some(output) = self.method.values.get(&output_id) else {
                return false;
            };
            let output_width = output.width;
            if !EvaluatedValue::is_supported_width(output_width) {
                return false;
            }

            let value = Self::extend_load(operation, raw_value, element_size, output_width);
            let location = BehaviorDigestBuilder::normalize_address(self.request, element_address);
            let expression = format!("load{element_size}({location})");
            self.accesses.push(MemoryAccess::new(
                operation.address,
                element_address,
                element_size,
                MemoryAccessKind::Read,
                Some(value),
                Some(expression.clone()),
            ));
            self.values.insert(
                output_id,
                EvaluatedValue::create(value, output_width, expression),
            );
        }

        self.write_back(operation, inputs, destination_count, &address_expression);
        self.budget.failure_reason().is_none()
    }

    /// C# `public bool TryStore(MachineOperation operation,
    /// IReadOnlyList<EvaluatedValue> inputs)`。
    pub fn try_store(&mut self, operation: &MachineOperation, inputs: &[EvaluatedValue]) -> bool {
        let Some((address, address_expression)) = Self::try_address(operation, inputs) else {
            return false;
        };

        let pair = Self::is_true(operation, "pair");
        let value_count: i32 = if pair { 2 } else { 1 };
        let address_index = Self::attribute_int(operation, "addressInput", 0);
        let value_index = if operation.attributes.contains_key("valueInput") {
            Self::attribute_int(operation, "valueInput", -1)
        } else {
            // C# `Enumerable.Range(0, inputs.Count)
            // .LastOrDefault(index => index != addressIndex, -1)`。
            (0..inputs.len() as i32)
                .rev()
                .find(|&index| index != address_index)
                .unwrap_or(-1)
        };
        if value_index < 0 || value_index + value_count > inputs.len() as i32 {
            return false;
        }

        let total_size = Self::get_size(operation, inputs[value_index as usize].width);
        let element_size = if pair { total_size / 2 } else { total_size };
        if element_size <= 0 || element_size > 8 {
            return false;
        }

        for index in 0..value_count {
            let Some(element_address) = try_add_uint64(address, (index * element_size) as u64)
            else {
                return false;
            };
            let value = &inputs[(value_index + index) as usize];
            if !self
                .memory
                .try_write(&mut self.budget, element_address, element_size, value.bits)
                || !self.budget.consume_trace_entries(1)
            {
                return false;
            }

            self.accesses.push(MemoryAccess::new(
                operation.address,
                element_address,
                element_size,
                MemoryAccessKind::Write,
                Some(value.bits),
                Some(value.expression.clone()),
            ));
        }

        self.write_back(operation, inputs, 0, &address_expression);
        true
    }

    /// C# `public bool TryPhi(MachineOperation operation,
    /// IReadOnlyList<EvaluatedValue> inputs, MachineBasicBlock? previous,
    /// out EvaluatedValue value)` → `Option<EvaluatedValue>` 形态。
    pub fn try_phi(
        &self,
        operation: &MachineOperation,
        inputs: &[EvaluatedValue],
        previous: Option<&MachineBasicBlock>,
    ) -> Option<EvaluatedValue> {
        if inputs.is_empty() {
            return None;
        }

        let mut index: i32 = 0;
        if let Some(previous) = previous {
            // C# 属性键 `$"from:{previous.Id}"`（`BlockId` 打印为 `b{id}`）。
            let key = format!("from:{}", previous.id);
            if let Some(text) = attribute(operation, &key) {
                match parse_number_styles_none(text) {
                    Some(parsed) if parsed >= 0 && (parsed as usize) < inputs.len() => {
                        index = parsed;
                    }
                    _ => return None,
                }
            }
        }

        Some(inputs[index as usize].clone())
    }

    /// C# `private static int GetSize(MachineOperation operation, int width)`。
    fn get_size(operation: &MachineOperation, width: i32) -> i32 {
        if let Some(text) = attribute(operation, "size") {
            if let Some(size) = parse_number_styles_none(text) {
                return if size > 0 && size <= 16 { size } else { 0 };
            }
        }

        if width > 0 && width <= 64 && width % 8 == 0 {
            width / 8
        } else {
            0
        }
    }

    /// C# `private bool TryAddress(...)` → `Option<(address, expression)>`：
    /// 基址 + 可选移位索引 + 位移，表达式同步拼接。
    fn try_address(
        operation: &MachineOperation,
        inputs: &[EvaluatedValue],
    ) -> Option<(u64, String)> {
        let address_index = Self::attribute_int(operation, "addressInput", 0);
        if address_index < 0 || address_index as usize >= inputs.len() {
            return None;
        }

        let basis = &inputs[address_index as usize];
        let mut address = basis.bits;
        let mut expression = basis.expression.clone();

        let index_input = Self::attribute_int(operation, "indexInput", -1);
        if index_input >= 0 {
            if index_input as usize >= inputs.len() {
                return None;
            }

            let index = &inputs[index_input as usize];
            let signed = attribute(operation, "operand-text")
                .unwrap_or("")
                .to_lowercase()
                .contains("sxt");
            let index_bits = if signed {
                index.signed_value() as u64
            } else {
                index.bits
            };
            let shift = Self::attribute_int(operation, "index-shift", 0);
            address = address.wrapping_add(index_bits.wrapping_shl(shift as u32));
            expression = format!("({expression}+({}<<{shift}))", index.expression);
        }

        let displacement = Self::attribute_long(operation, "displacement", 0);
        address = (address as i64).wrapping_add(displacement) as u64;
        expression = format!("({expression}{})", format_signed_offset(displacement));
        Some((address, expression))
    }

    /// C# `private void WriteBack(MachineOperation operation,
    /// IReadOnlyList<EvaluatedValue> inputs, int firstOutput,
    /// string addressExpression)`。`address_expression` 在 C# 体内未使用，
    /// 保留参数以对齐签名。
    fn write_back(
        &mut self,
        operation: &MachineOperation,
        inputs: &[EvaluatedValue],
        first_output: usize,
        _address_expression: &str,
    ) {
        if !Self::is_true(operation, "writeback") {
            return;
        }

        let address_index = Self::attribute_int(operation, "addressInput", 0);
        if address_index < 0 || address_index as usize >= inputs.len() {
            self.budget.fail(StopReason::InterpreterUnsupported);
            return;
        }

        let update = Self::attribute_long(operation, "writeback-offset", 0);
        let bits = (inputs[address_index as usize].bits as i64).wrapping_add(update) as u64;
        let expression = format!(
            "({}{})",
            inputs[address_index as usize].expression,
            format_signed_offset(update)
        );
        for index in first_output..operation.outputs.len() {
            let output_id = operation.outputs[index];
            let Some(output) = self.method.values.get(&output_id) else {
                self.budget.fail(StopReason::InterpreterUnsupported);
                return;
            };
            let output_width = output.width;
            let output_register = output.register.clone();
            if !EvaluatedValue::is_supported_width(output_width) {
                self.budget.fail(StopReason::InterpreterUnsupported);
                return;
            }

            if let Some(base_register) = attribute(operation, "base-register")
                && output_register.as_deref() != Some(base_register)
            {
                continue;
            }

            self.values.insert(
                output_id,
                EvaluatedValue::create(bits, output_width, expression.clone()),
            );
        }
    }

    /// C# `private static ulong ExtendLoad(MachineOperation operation,
    /// ulong value, int size, int outputWidth)`：`ldrs*`/`ldurs*` 助记符
    /// 按 `size` 位符号扩展到输出宽度。
    fn extend_load(operation: &MachineOperation, value: u64, size: i32, output_width: i32) -> u64 {
        let mnemonic = attribute(operation, "mnemonic").unwrap_or("");
        if !mnemonic.starts_with("ldrs") && !mnemonic.starts_with("ldurs") {
            return value;
        }

        let width_bits = size * 8;
        let sign = 1u64 << (width_bits - 1);
        let signed = (value ^ sign).wrapping_sub(sign) as i64;
        EvaluatedValue::create(signed as u64, output_width, "sign-extend").bits
    }

    /// C# `private static bool IsTrue(MachineOperation operation, string key)`：
    /// `"1"` 或 `bool.TryParse` 为真（容忍首尾空白、大小写不敏感）。
    fn is_true(operation: &MachineOperation, key: &str) -> bool {
        attribute(operation, key)
            .is_some_and(|value| value == "1" || value.trim().eq_ignore_ascii_case("true"))
    }

    /// C# `private static int AttributeInt(...)`（`NumberStyles.Integer`）。
    fn attribute_int(operation: &MachineOperation, key: &str, fallback: i32) -> i32 {
        attribute(operation, key)
            .and_then(|text| text.trim().parse::<i32>().ok())
            .unwrap_or(fallback)
    }

    /// C# `private static long AttributeLong(...)`（`NumberStyles.Integer`）。
    fn attribute_long(operation: &MachineOperation, key: &str, fallback: i64) -> i64 {
        attribute(operation, key)
            .and_then(|text| text.trim().parse::<i64>().ok())
            .unwrap_or(fallback)
    }
}
