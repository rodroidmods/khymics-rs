//! Port of `Khymics.Decompiler/Dynamic/MachineIrInterpreter.cs` (234 lines).
//!
//! 只解释已证明的整数、内存和控制流操作，不猜测未知语义。
//! 执行流程：按块迭代操作 → `Phi`/加载/存储委托给
//! [`MachineExecutionContext`](crate::dynamic::machine_execution_context::MachineExecutionContext)
//! （其 `try_load`/`try_store`/`try_phi` 在兄弟文件
//! `machine_execution_memory`）→ 其余操作由
//! [`MachineValueEvaluator`](crate::dynamic::machine_value_evaluator::MachineValueEvaluator)
//! 求值；`Call`/`TailCall` 仅记录观测后以 `InterpreterUnsupported` 停止。
//!
//! NOTE(port) — 兄弟 Dynamic 文件的假定签名（并行代理负责，lead 汇总时对齐）：
//! - `crate::dynamic::probe_models::ProbeRequest`：字段 `case: ProbeCase`、
//!   `abi: khymics_core::model::TargetAbi`；
//! - `crate::dynamic::probe_models::RawTrace::empty(case: ProbeCase,
//!   reason: StopReason, diagnostic: Option<String>) -> RawTrace`；
//! - `crate::dynamic::probe_models::ProbeConfig`：`Clone`（本文件以值传入
//!   预算守卫、借用传入解释器内存）；
//! - `crate::dynamic::probe_budget_guard::ProbeBudgetGuard::new(
//!   config: ProbeConfig, cancellation_token: CancellationToken) -> Self`
//!   （`CancellationToken` 为 `khymics_core::model::CancellationToken`，
//!   构造时校验配置）；
//! - `ProbeBudgetGuard` 方法：`failure_reason(&self) -> Option<StopReason>`、
//!   `consume_instruction(&mut self, trace_entries: i32) -> bool`、
//!   `check_external_stop(&mut self) -> bool`；
//! - `crate::dynamic::interpreter_memory::InterpreterMemory::new(
//!   request: &ProbeRequest, config: &ProbeConfig,
//!   budget: &mut ProbeBudgetGuard) -> Self`；
//! - `MachineExecutionContext::{try_load, try_store, try_phi, try_resolve_inputs,
//!   try_evaluate, write_outputs, record_call, set_return, finish,
//!   current_stop_reason}`（见 `machine_execution_context` 文件头）。
//!
//! 本文件无 Unicorn/原生执行接缝：C# 只解释 Machine IR，不调用原生代码。

use khymics_core::ir::{
    BlockId, ControlFlowEdgeKind, MachineBasicBlock, MachineMethod, MachineOpcode, MachineOperation,
};
use khymics_core::model::CancellationToken;

use crate::dynamic::interpreter_memory::InterpreterMemory;
use crate::dynamic::machine_execution_context::MachineExecutionContext;
use crate::dynamic::machine_value_evaluator::{
    EvaluatedValue, MachineValueEvaluator, machine_opcode_name,
};
use crate::dynamic::probe_budget_guard::ProbeBudgetGuard;
use crate::dynamic::probe_models::{ProbeConfig, ProbeRequest, RawTrace, StopReason};

/// C# `public sealed class MachineIrInterpreter`（无状态）。
#[derive(Clone, Copy, Debug, Default)]
pub struct MachineIrInterpreter;

impl MachineIrInterpreter {
    /// 无参构造（C# 的隐式默认构造；`differential_probe_runner` 以此构造）。
    pub fn new() -> Self {
        Self
    }

    /// C# `Execute(method, request, config, cancellationToken = default)`。
    pub fn execute(
        &self,
        method: &MachineMethod,
        request: &ProbeRequest,
        config: &ProbeConfig,
        cancellation_token: CancellationToken,
    ) -> RawTrace {
        if method.abi != request.abi {
            return RawTrace::empty(
                request.case,
                StopReason::InterpreterUnsupported,
                Some("Machine IR 与探针 ABI 不一致。".to_string()),
            );
        }

        let mut budget = ProbeBudgetGuard::new(config.clone(), cancellation_token);
        let memory = InterpreterMemory::new(request, config, &mut budget);
        let mut context = MachineExecutionContext::new(method, request, budget, memory);
        if let Some(reason) = context.budget.failure_reason() {
            return context.finish(reason, None);
        }

        let Some(mut block) = method.blocks.get(&method.entry_block) else {
            return context.finish(
                StopReason::InterpreterUnsupported,
                Some("入口基本块不存在。".to_string()),
            );
        };

        let mut previous: Option<&MachineBasicBlock> = None;
        loop {
            if !context.budget.check_external_stop() {
                let reason = context.budget.failure_reason().unwrap();
                return context.finish(reason, None);
            }

            let mut selected_target: Option<BlockId> = None;
            let mut terminated = false;
            for operation in &block.operations {
                if !context.budget.consume_instruction(1) {
                    let reason = context.budget.failure_reason().unwrap();
                    return context.finish(reason, None);
                }

                context.executed_addresses.push(operation.address);
                let Some(inputs) = context.try_resolve_inputs(operation) else {
                    return context.finish(
                        StopReason::InterpreterUnsupported,
                        Some(format!("操作 {} 含有无法求值的输入。", operation.id)),
                    );
                };

                match operation.opcode {
                    MachineOpcode::Nop => continue,
                    MachineOpcode::Phi => {
                        let Some(phi) = context.try_phi(operation, &inputs, previous) else {
                            return context.finish(StopReason::InterpreterUnsupported, None);
                        };

                        context.write_outputs(operation, &phi);
                        continue;
                    }
                    MachineOpcode::Load => {
                        if !context.try_load(operation, &inputs) {
                            let reason = context.current_stop_reason();
                            return context.finish(reason, None);
                        }

                        continue;
                    }
                    MachineOpcode::Store => {
                        if !context.try_store(operation, &inputs) {
                            let reason = context.current_stop_reason();
                            return context.finish(reason, None);
                        }

                        continue;
                    }
                    MachineOpcode::Return => {
                        if !inputs.is_empty() {
                            context.set_return(inputs[0].clone());
                        }

                        return context.finish(StopReason::Returned, None);
                    }
                    MachineOpcode::Branch => {
                        selected_target = select_edge(block, ControlFlowEdgeKind::Direct)
                            .or_else(|| select_edge(block, ControlFlowEdgeKind::FallThrough));
                        terminated = true;
                        break;
                    }
                    MachineOpcode::ConditionalBranch => {
                        let Some(branch_taken) = try_branch_condition(operation, &inputs) else {
                            return context.finish(StopReason::InterpreterUnsupported, None);
                        };

                        selected_target = select_edge(
                            block,
                            if branch_taken {
                                ControlFlowEdgeKind::True
                            } else {
                                ControlFlowEdgeKind::False
                            },
                        );
                        terminated = true;
                        break;
                    }
                    MachineOpcode::IndirectBranch => {
                        selected_target = if inputs.is_empty() {
                            None
                        } else {
                            find_block_at(method, inputs[0].bits)
                        };
                        terminated = true;
                        break;
                    }
                    MachineOpcode::Call | MachineOpcode::TailCall => {
                        context.record_call(operation, &inputs);
                        return context.finish(StopReason::InterpreterUnsupported, None);
                    }
                    _ => {
                        if !context.try_evaluate(operation, &inputs) {
                            return context.finish(
                                StopReason::InterpreterUnsupported,
                                Some(format!(
                                    "暂不支持操作 {}。",
                                    machine_opcode_name(operation.opcode)
                                )),
                            );
                        }

                        continue;
                    }
                }
            }

            if !terminated {
                let implicit_edges: Vec<_> = block
                    .successors
                    .iter()
                    .filter(|edge| {
                        matches!(
                            edge.kind,
                            ControlFlowEdgeKind::FallThrough | ControlFlowEdgeKind::Direct
                        )
                    })
                    .collect();
                if implicit_edges.is_empty() {
                    return context.finish(
                        StopReason::InterpreterUnsupported,
                        Some("基本块没有显式返回或后继。".to_string()),
                    );
                }

                selected_target = if implicit_edges.len() == 1 {
                    implicit_edges[0].target
                } else {
                    None
                };
            }

            let Some(target) = selected_target else {
                return context.finish(
                    StopReason::InterpreterUnsupported,
                    Some("控制流目标无法解析。".to_string()),
                );
            };
            let Some(next) = method.blocks.get(&target) else {
                return context.finish(
                    StopReason::InterpreterUnsupported,
                    Some("控制流目标无法解析。".to_string()),
                );
            };

            previous = Some(block);
            block = next;
        }
    }
}

fn select_edge(block: &MachineBasicBlock, kind: ControlFlowEdgeKind) -> Option<BlockId> {
    block
        .successors
        .iter()
        .find(|edge| edge.kind == kind)
        .and_then(|edge| edge.target)
}

fn find_block_at(method: &MachineMethod, address: u64) -> Option<BlockId> {
    method
        .blocks
        .values()
        .find(|block| block.start_address == address)
        .map(|block| block.id)
}

fn attribute_or<'a>(operation: &'a MachineOperation, key: &str, fallback: &'a str) -> &'a str {
    operation
        .attributes
        .get(key)
        .map(|value| value.as_ref())
        .unwrap_or(fallback)
}

/// C# `TryBranchCondition(operation, inputs, out taken)` → `Option<bool>`。
fn try_branch_condition(operation: &MachineOperation, inputs: &[EvaluatedValue]) -> Option<bool> {
    let mnemonic = attribute_or(operation, "mnemonic", "");
    if matches!(mnemonic, "cbz" | "cbnz") {
        if inputs.is_empty() {
            return None;
        }

        return Some(if mnemonic == "cbz" {
            inputs[0].bits == 0
        } else {
            inputs[0].bits != 0
        });
    }

    if matches!(mnemonic, "tbz" | "tbnz") {
        if inputs.len() < 2 || inputs[1].bits >= inputs[0].width as u64 {
            return None;
        }

        let is_set = (inputs[0].bits & (1u64 << (inputs[1].bits as u32))) != 0;
        return Some(if mnemonic == "tbz" { !is_set } else { is_set });
    }

    if mnemonic.starts_with("b.") || mnemonic.starts_with("bc.") {
        if inputs.is_empty() {
            return None;
        }

        return MachineValueEvaluator::try_condition_code(
            attribute_or(operation, "condition", ""),
            inputs[0].bits,
        );
    }

    if inputs.is_empty() {
        return None;
    }

    Some(inputs[0].bits != 0)
}
