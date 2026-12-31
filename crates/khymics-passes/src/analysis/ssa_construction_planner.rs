//! Port of `Khymics.Decompiler/Analysis/SsaConstructionPlanner.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{BlockId, MachineMethod, MachineOpcode, MachineOperation, ValueId};

use super::ssa_analysis_models::{PlannedDefinition, PlannedOperation, PlannedUse};
use super::stack_slot_analysis::{Mem2RegResult, StackAccess, StackSlotAnalysisResult};

pub(crate) struct SsaConstructionPlanner;

impl SsaConstructionPlanner {
    pub(crate) fn build(
        method: &MachineMethod,
        mem2_reg: &Mem2RegResult,
    ) -> IndexMap<BlockId, Arc<[PlannedOperation]>> {
        let mut result: IndexMap<BlockId, Arc<[PlannedOperation]>> = IndexMap::new();
        for block in method.blocks.values() {
            let operations: Vec<PlannedOperation> = block
                .operations
                .iter()
                .map(|operation| Self::plan_operation(method, block.id, operation, mem2_reg))
                .collect();
            result.insert(block.id, Arc::from(operations));
        }

        result
    }

    pub(crate) fn variable_for_value(method: &MachineMethod, value_id: ValueId) -> Arc<str> {
        if let Some(value) = method.values.get(&value_id)
            && let Some(register) = value
                .register
                .as_ref()
                .filter(|register| !register.trim().is_empty())
        {
            return Arc::from(Self::normalize_variable(register).as_str());
        }

        Arc::from(format!("value:{}", value_id.0).as_str())
    }

    fn plan_operation(
        method: &MachineMethod,
        block: BlockId,
        operation: &MachineOperation,
        mem2_reg: &Mem2RegResult,
    ) -> PlannedOperation {
        if let Some(stack_access) = mem2_reg
            .stack_analysis
            .try_get_promotable_access(operation.id)
        {
            return match stack_access.kind {
                super::stack_slot_analysis::StackAccessKind::Load => {
                    Self::plan_promoted_load(method, block, operation, &stack_access)
                }
                super::stack_slot_analysis::StackAccessKind::Store => {
                    Self::plan_promoted_store(method, block, operation, &stack_access)
                }
            };
        }

        let explicit_uses = Self::attribute_variables(operation, "uses");
        let explicit_definitions = Self::attribute_variables(operation, "defines");
        Self::report_mismatch(
            method,
            operation,
            "uses",
            explicit_uses.len(),
            operation.inputs.len(),
        );
        Self::report_mismatch(
            method,
            operation,
            "defines",
            explicit_definitions.len(),
            operation.outputs.len(),
        );

        let mut uses: Vec<PlannedUse> = Vec::new();
        let use_count = std::cmp::max(explicit_uses.len(), operation.inputs.len());
        for index in 0..use_count {
            if index < explicit_uses.len() {
                uses.push(PlannedUse {
                    variable: explicit_uses[index].clone(),
                    direct_value: None,
                });
            } else {
                let value = operation.inputs[index];
                uses.push(PlannedUse {
                    variable: Self::variable_for_value(method, value),
                    direct_value: Some(value),
                });
            }
        }

        let definitions = Self::plan_definitions(method, operation, &explicit_definitions);
        if explicit_definitions.is_empty() && !operation.outputs.is_empty() {
            // 带上操作码与助记符：只有编号的话看不出缺口集中在哪几类指令上。
            let mnemonic = operation
                .attributes
                .get("mnemonic")
                .map(|mnemonic| format!("/{}", mnemonic))
                .unwrap_or_default();
            method.diagnostics.warn(
                "SSA001",
                Arc::from(format!(
                    "操作 {}（{:?}{}）没有 defines 属性；按 ValueId 建立保守临时变量。",
                    operation.id, operation.opcode, mnemonic
                )),
                Some(operation.address),
            );
        }

        PlannedOperation {
            block,
            source: operation.clone(),
            opcode: operation.opcode,
            uses: Arc::from(uses),
            definitions: Arc::from(definitions),
        }
    }

    fn plan_promoted_load(
        method: &MachineMethod,
        block: BlockId,
        operation: &MachineOperation,
        access: &StackAccess,
    ) -> PlannedOperation {
        let explicit_definitions = Self::attribute_variables(operation, "defines");
        let definitions = Self::plan_definitions(method, operation, &explicit_definitions);
        if explicit_definitions.is_empty() && !operation.outputs.is_empty() {
            method.diagnostics.warn(
                "SSA001",
                Arc::from(format!(
                    "提升后的栈读取 {} 没有 defines；输出按 ValueId 建立临时变量。",
                    operation.id
                )),
                Some(operation.address),
            );
        }

        PlannedOperation {
            block,
            source: operation.clone(),
            opcode: MachineOpcode::Copy,
            uses: Arc::from(vec![PlannedUse {
                variable: Arc::from(StackSlotAnalysisResult::variable_name(&access.slot).as_str()),
                direct_value: None,
            }]),
            definitions: Arc::from(definitions),
        }
    }

    fn plan_promoted_store(
        method: &MachineMethod,
        block: BlockId,
        operation: &MachineOperation,
        access: &StackAccess,
    ) -> PlannedOperation {
        let mut uses: Vec<PlannedUse> = Vec::new();
        if let Some(index) = access
            .value_input_index
            .filter(|index| *index >= 0 && (*index as usize) < operation.inputs.len())
        {
            let input = operation.inputs[index as usize];
            uses.push(PlannedUse {
                variable: Self::variable_for_value(method, input),
                direct_value: Some(input),
            });
        } else {
            method.diagnostics.warn(
                "SSA002",
                Arc::from(format!(
                    "栈写入 {} 没有可识别的数据输入，提升值按 undef 处理。",
                    operation.id
                )),
                Some(operation.address),
            );
            uses.push(PlannedUse {
                variable: Arc::from(format!("undef:store:{}", operation.id.0).as_str()),
                direct_value: None,
            });
        }

        PlannedOperation {
            block,
            source: operation.clone(),
            opcode: MachineOpcode::Copy,
            uses: Arc::from(uses),
            definitions: Arc::from(vec![PlannedDefinition {
                variable: Arc::from(StackSlotAnalysisResult::variable_name(&access.slot).as_str()),
                machine_value: None,
                is_kill: false,
            }]),
        }
    }

    fn plan_definitions(
        method: &MachineMethod,
        operation: &MachineOperation,
        explicit_definitions: &[Arc<str>],
    ) -> Vec<PlannedDefinition> {
        // 调用的输出里只有 ABI 返回寄存器承载结果，其余是 caller-saved 被破坏；后者规划成 kill。
        let results = if matches!(
            operation.opcode,
            MachineOpcode::Call | MachineOpcode::TailCall
        ) {
            Some(Self::result_registers(operation))
        } else {
            None
        };
        let mut definitions: Vec<PlannedDefinition> = Vec::new();
        let count = std::cmp::max(explicit_definitions.len(), operation.outputs.len());
        for index in 0..count {
            let machine_value = if index < operation.outputs.len() {
                Some(operation.outputs[index])
            } else {
                None
            };
            let variable = if index < explicit_definitions.len() {
                explicit_definitions[index].clone()
            } else {
                Self::variable_for_value(method, machine_value.unwrap())
            };
            definitions.push(PlannedDefinition {
                is_kill: results
                    .as_ref()
                    .is_some_and(|results| !results.contains(variable.as_ref())),
                variable,
                machine_value,
            });
        }

        definitions
    }

    fn result_registers(operation: &MachineOperation) -> IndexSet<Arc<str>> {
        let configured = operation
            .attributes
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case("result-registers"))
            .map(|(_, value)| value.clone());
        match configured.filter(|configured| !configured.trim().is_empty()) {
            None => IndexSet::from([Arc::from("x0"), Arc::from("v0")]),
            Some(configured) => configured
                .split([',', ';', ' ', '\t'])
                .filter(|part| !part.trim().is_empty())
                .map(|part| Arc::from(Self::normalize_variable(part).as_str()))
                .collect(),
        }
    }

    fn attribute_variables(operation: &MachineOperation, key: &str) -> Vec<Arc<str>> {
        let Some((_, value)) = operation
            .attributes
            .iter()
            .find(|(existing, _)| existing.eq_ignore_ascii_case(key))
        else {
            return Vec::new();
        };
        if value.trim().is_empty() {
            return Vec::new();
        }

        value
            .split([',', ';', ' ', '\t'])
            .filter(|part| !part.trim().is_empty())
            .map(|part| Arc::from(Self::normalize_variable(part).as_str()))
            .collect()
    }

    fn normalize_variable(variable: &str) -> String {
        variable.trim().to_lowercase()
    }

    fn report_mismatch(
        method: &MachineMethod,
        operation: &MachineOperation,
        attribute: &str,
        attribute_count: usize,
        value_count: usize,
    ) {
        if attribute_count != 0 && attribute_count != value_count {
            method.diagnostics.warn(
                "SSA003",
                Arc::from(format!(
                    "{} 的 {} 数量 {} 与值数量 {} 不同；缺项按 ValueId，超出项按隐式变量处理。",
                    operation.id, attribute, attribute_count, value_count
                )),
                Some(operation.address),
            );
        }
    }
}
