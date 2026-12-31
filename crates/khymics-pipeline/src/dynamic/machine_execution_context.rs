//! Port of `Khymics.Decompiler/Dynamic/MachineExecutionContext.cs` (233 lines).
//!
//! `MachineIrInterpreter` 的执行状态：值环境、已执行地址、内存访问与
//! 调用观测、返回值。C# 的 `partial class` 第二部分（`TryLoad`/`TryStore`/
//! `TryPhi` 及其辅助函数）在兄弟文件
//! `crate::dynamic::machine_execution_memory::MachineExecutionContext` 的
//! `impl` 块中——同一结构体的字段因此为 `pub(crate)`，兄弟 `impl` 直接访问。
//!
//! NOTE(port) — 兄弟 Dynamic 文件的假定签名（并行代理负责，lead 汇总时对齐）：
//! - `crate::dynamic::probe_models::ProbeRequest`：字段 `case: ProbeCase`、
//!   `abi: TargetAbi`（`khymics_core::model::TargetAbi`）、
//!   `registers: Vec<ProbeRegisterValue>` 或 `Arc<[ProbeRegisterValue]>`
//!   （本文件仅 `.iter()`），`ProbeRegisterValue { name, value: u64 }`，
//!   `name` 为 `String` 或 `Arc<str>`（本文件用 `eq_ignore_ascii_case`，两者皆可）；
//! - `crate::dynamic::probe_models::RawTrace::new(case, executed_addresses,
//!   memory_accesses, calls, return_value: Option<u64>,
//!   return_expression: Option<String>, stop_reason, used_synthetic_zero_page,
//!   hit_plt_return_stub, instruction_count: i32, peak_mapped_bytes: i64,
//!   diagnostic: Option<String>) -> RawTrace`（集合参数为 `Vec<_>` 或
//!   `Arc<[_]>`，本文件传 `.into()` 形式，两者皆可）；
//! - `crate::dynamic::probe_models::CallObservation::new(
//!   instruction_address: u64, target: u64, kind: CallKind, depth: i32)`；
//! - `crate::dynamic::probe_models::{CallKind, MemoryAccess, StopReason}`
//!   枚举/记录变体名与 C# 一致（PascalCase）；
//! - `crate::dynamic::probe_budget_guard::ProbeBudgetGuard`：
//!   `failure_reason(&self) -> Option<StopReason>`、
//!   `instruction_count(&self) -> i32`、`peak_mapped_bytes(&self) -> i64`、
//!   `call_depth(&self) -> i32`、`consume_trace_entries(&mut self, count: i32) -> bool`、
//!   `enter_call(&mut self) -> bool`、`fail(&mut self, reason: StopReason) -> bool`；
//! - `crate::dynamic::interpreter_memory::InterpreterMemory`：
//!   `used_synthetic_zero_page(&self) -> bool`、`stack_top(&self) -> u64`；
//! - `crate::dynamic::machine_execution_memory` 在
//!   `MachineExecutionContext` 上追加：
//!   `try_load(&mut self, operation: &MachineOperation, inputs: &[EvaluatedValue]) -> bool`、
//!   `try_store(&mut self, operation: &MachineOperation, inputs: &[EvaluatedValue]) -> bool`、
//!   `try_phi(&self, operation: &MachineOperation, inputs: &[EvaluatedValue],
//!   previous: Option<&MachineBasicBlock>) -> Option<EvaluatedValue>`。
//!
//! 本文件无 Unicorn/原生执行接缝（纯解释器状态），`NOTE(port)` 仅为上述
//! 兄弟签名约定。

use std::collections::HashMap;

use khymics_core::ir::{MachineMethod, MachineOperation, MachineValueKind, ValueId};

use crate::dynamic::interpreter_memory::InterpreterMemory;
use crate::dynamic::machine_value_evaluator::{EvaluatedValue, MachineValueEvaluator};
use crate::dynamic::probe_budget_guard::ProbeBudgetGuard;
use crate::dynamic::probe_models::{
    CallKind, CallObservation, MemoryAccess, ProbeRequest, RawTrace, StopReason,
};

/// C# `internal sealed partial class MachineExecutionContext`（核心部分）。
///
/// 字段为 `pub(crate)`：兄弟文件 `machine_execution_memory` 的 `impl` 需要
/// 直接读写 `values` / `accesses` 等环境。
pub struct MachineExecutionContext<'a> {
    pub(crate) method: &'a MachineMethod,
    pub(crate) request: &'a ProbeRequest,
    pub(crate) budget: ProbeBudgetGuard,
    pub(crate) memory: InterpreterMemory,
    pub(crate) values: HashMap<ValueId, EvaluatedValue>,
    pub(crate) accesses: Vec<MemoryAccess>,
    pub(crate) calls: Vec<CallObservation>,
    pub(crate) return_value: Option<EvaluatedValue>,
    /// C# `ExecutedAddresses`（`List<ulong>` 属性）：解释器逐条追加。
    pub(crate) executed_addresses: Vec<u64>,
}

fn attribute<'a>(operation: &'a MachineOperation, key: &str) -> Option<&'a str> {
    operation.attributes.get(key).map(|value| value.as_ref())
}

fn attribute_or<'a>(operation: &'a MachineOperation, key: &str, fallback: &'a str) -> &'a str {
    attribute(operation, key).unwrap_or(fallback)
}

impl<'a> MachineExecutionContext<'a> {
    /// C# 构造器 `MachineExecutionContext(method, request, budget, memory)`。
    pub fn new(
        method: &'a MachineMethod,
        request: &'a ProbeRequest,
        budget: ProbeBudgetGuard,
        memory: InterpreterMemory,
    ) -> Self {
        Self {
            method,
            request,
            budget,
            memory,
            values: HashMap::new(),
            accesses: Vec::new(),
            calls: Vec::new(),
            return_value: None,
            executed_addresses: Vec::new(),
        }
    }

    /// C# `CurrentStopReason => _budget.FailureReason ?? InterpreterUnsupported`。
    pub fn current_stop_reason(&self) -> StopReason {
        self.budget
            .failure_reason()
            .unwrap_or(StopReason::InterpreterUnsupported)
    }

    /// C# `TryResolveInputs(operation, out inputs)` → `Option<Vec<EvaluatedValue>>`。
    pub fn try_resolve_inputs(&self, operation: &MachineOperation) -> Option<Vec<EvaluatedValue>> {
        let mut inputs = Vec::with_capacity(operation.inputs.len());
        for id in operation.inputs.iter() {
            inputs.push(self.try_resolve(*id)?);
        }
        Some(inputs)
    }

    /// C# `TryEvaluate(operation, inputs)`：求值并写回输出；`writes-flags`
    /// 属性为真时同时写回结果与标志两个输出。
    pub fn try_evaluate(
        &mut self,
        operation: &MachineOperation,
        inputs: &[EvaluatedValue],
    ) -> bool {
        if operation.outputs.is_empty() {
            return false;
        }
        let Some(output) = self.method.values.get(&operation.outputs[0]) else {
            return false;
        };
        let Some(result) = MachineValueEvaluator::try_evaluate(operation, inputs, output.width)
        else {
            return false;
        };

        if attribute_or(operation, "writes-flags", "false") == "true" {
            if operation.outputs.len() < 2 {
                return false;
            }
            let Some(flags) = MachineValueEvaluator::try_evaluate_flags(operation, inputs) else {
                return false;
            };

            let result_id = operation.outputs[0];
            let flags_id = operation.outputs[operation.outputs.len() - 1];
            let (Some(result_value), Some(flags_value)) = (
                self.method.values.get(&result_id),
                self.method.values.get(&flags_id),
            ) else {
                return false;
            };
            if !EvaluatedValue::is_supported_width(result_value.width)
                || !EvaluatedValue::is_supported_width(flags_value.width)
            {
                return false;
            }

            let result_width = result_value.width;
            let flags_width = flags_value.width;
            self.values.insert(
                result_id,
                EvaluatedValue::create(result.bits, result_width, result.expression.clone()),
            );
            self.values.insert(
                flags_id,
                EvaluatedValue::create(flags.bits, flags_width, flags.expression.clone()),
            );
            return true;
        }

        self.write_outputs(operation, &result);
        self.budget.failure_reason().is_none()
    }

    /// C# `WriteOutputs(operation, result)`：把同一求值结果按各输出自身
    /// 宽度分别写回；任一输出未知/宽度不支持则预算失败并停止。
    pub fn write_outputs(&mut self, operation: &MachineOperation, result: &EvaluatedValue) {
        for output_id in operation.outputs.iter() {
            let Some(output) = self.method.values.get(output_id) else {
                self.budget.fail(StopReason::InterpreterUnsupported);
                return;
            };
            if !EvaluatedValue::is_supported_width(output.width) {
                self.budget.fail(StopReason::InterpreterUnsupported);
                return;
            }

            let width = output.width;
            self.values.insert(
                *output_id,
                EvaluatedValue::create(result.bits, width, result.expression.clone()),
            );
        }
    }

    /// C# `RecordCall(operation, inputs)`：记录一次调用观测（直接/间接）。
    /// 解释器随即以 `InterpreterUnsupported` 停止——本层不真正跨调用执行，
    /// 调用观测仅供行为摘要与事实提升使用。
    pub fn record_call(&mut self, operation: &MachineOperation, inputs: &[EvaluatedValue]) {
        let indirect = attribute_or(operation, "indirect", "false").eq_ignore_ascii_case("true");
        let target;
        if indirect {
            let target_index = attribute(operation, "target-input-index")
                .and_then(|text| text.trim().parse::<i32>().ok())
                .unwrap_or(inputs.len() as i32 - 1);
            if target_index < 0 || target_index as usize >= inputs.len() {
                return;
            }

            target = inputs[target_index as usize].bits;
        } else if let Some(parsed) = Self::try_target(operation) {
            target = parsed;
        } else {
            return;
        }

        let kind = if indirect {
            CallKind::Indirect
        } else {
            CallKind::Direct
        };
        if !self.budget.enter_call() || !self.budget.consume_trace_entries(1) {
            return;
        }

        let depth = self.budget.call_depth();
        self.calls
            .push(CallObservation::new(operation.address, target, kind, depth));
    }

    /// C# `TryTarget(operation, out target)` → `Option<u64>`：
    /// 解析属性 `target`（可带 `0x` 前缀，大小写不敏感）。
    fn try_target(operation: &MachineOperation) -> Option<u64> {
        let text = attribute(operation, "target")?.trim();
        let normalized = if text.len() >= 2 && text[..2].eq_ignore_ascii_case("0x") {
            &text[2..]
        } else {
            text
        };
        u64::from_str_radix(normalized, 16).ok()
    }

    /// C# `SetReturn(value)`。
    pub fn set_return(&mut self, value: EvaluatedValue) {
        self.return_value = Some(value);
    }

    /// C# `Finish(reason, diagnostic = null)`：汇总轨迹。
    /// 预算已失败时优先采用预算失败原因（`_budget.FailureReason ?? reason`）。
    pub fn finish(&self, reason: StopReason, diagnostic: Option<String>) -> RawTrace {
        RawTrace::new(
            self.request.case,
            self.executed_addresses.clone().into(),
            self.accesses.clone().into(),
            self.calls.clone().into(),
            self.return_value.as_ref().map(|value| value.bits),
            self.return_value
                .as_ref()
                .map(|value| value.expression.clone()),
            self.budget.failure_reason().unwrap_or(reason),
            self.memory.used_synthetic_zero_page(),
            false,
            self.budget.instruction_count(),
            self.budget.peak_mapped_bytes(),
            diagnostic,
        )
    }

    fn try_resolve(&self, id: ValueId) -> Option<EvaluatedValue> {
        if let Some(value) = self.values.get(&id) {
            return Some(value.clone());
        }

        let machine_value = self.method.values.get(&id)?;
        if !EvaluatedValue::is_supported_width(machine_value.width) {
            return None;
        }

        if machine_value.kind == MachineValueKind::Constant
            && let Some(constant) = machine_value.constant
        {
            return Some(EvaluatedValue::create(
                constant,
                machine_value.width,
                format!("const:0x{constant:x}"),
            ));
        }

        if machine_value.kind == MachineValueKind::RegisterInput
            && let Some(register) = machine_value.register.as_ref()
            && !register.trim().is_empty()
        {
            let name = register.to_lowercase();
            let is_stack = name == "sp" || self.request.abi.pointer_size == 4 && name == "r13";
            let register_value = self
                .request
                .registers
                .iter()
                .find(|item| item.name.eq_ignore_ascii_case(&**register))
                .map(|item| item.value)
                .unwrap_or(0);
            return Some(EvaluatedValue::create(
                if is_stack {
                    self.memory.stack_top()
                } else {
                    register_value
                },
                machine_value.width,
                format!("reg:{name}"),
            ));
        }

        None
    }
}
