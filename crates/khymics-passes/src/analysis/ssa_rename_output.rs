//! Port of `Khymics.Decompiler/Analysis/SsaRenameOutput.cs`
//! (partial `SsaRenamer` materialization).

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    BlockId, MachineOpcode, MachineOperation, MemoryRegion, OperationId, PhiInput, Signedness,
    SsaBlock, SsaMethod, SsaOperation, SsaValueId, TypeConstraint,
};

use super::constant_folding::{ConstantFoldingPass, ssa_attribute};
use super::float_conversion_direction::FloatConversionDirection;
use super::ssa_analysis_models::{MutableSsaOperation, SsaUse};
use super::ssa_renamer::{OperationRef, SsaRenamer};
use super::stack_slot_analysis::StackSlotAnalysisResult;

impl<'a> SsaRenamer<'a> {
    pub(crate) fn materialize_method(&self) -> SsaMethod {
        let mut result = SsaMethod::new(
            self.machine.method.clone(),
            self.graph.entry(),
            Some(self.machine.entry_address),
        );
        let mut values: Vec<_> = self.values.values().collect();
        values.sort_by_key(|value| value.id.0);
        for value in values {
            result.add_value(value.clone());
        }

        for block in self.graph.blocks() {
            let operations: Vec<SsaOperation> = self
                .operations
                .get(block)
                .cloned()
                .unwrap_or_default()
                .iter()
                .map(|operation_ref| self.materialize_operation_ref(*block, operation_ref))
                .collect();
            let machine_successors: Arc<[khymics_core::ir::ControlFlowEdge]> = self
                .machine
                .blocks
                .get(block)
                .map(|machine_block| Arc::from(machine_block.successors.clone()))
                .unwrap_or_default();
            let mut ssa_block = SsaBlock::new(
                *block,
                operations,
                self.graph.predecessors_of(*block).to_vec(),
                self.graph.successors_of(*block).to_vec(),
            );
            ssa_block.edges = machine_successors;
            result.add_block(ssa_block);
        }

        result.diagnostics.extend_from(&self.machine.diagnostics);

        result
    }

    fn materialize_operation_ref(
        &self,
        block: BlockId,
        operation_ref: &OperationRef,
    ) -> SsaOperation {
        match operation_ref {
            OperationRef::Phi(variable) => {
                let phi = &self.phis[&block][variable];
                self.materialize_operation(block, phi)
            }
            OperationRef::Operation(operation) => self.materialize_operation(block, operation),
        }
    }

    fn materialize_operation(
        &self,
        block: BlockId,
        operation: &MutableSsaOperation,
    ) -> SsaOperation {
        let phi_inputs: Arc<[PhiInput]> = if operation.opcode == MachineOpcode::Phi {
            Arc::from(
                self.graph
                    .predecessors_of(block)
                    .iter()
                    .map(|predecessor| PhiInput {
                        predecessor: *predecessor,
                        value: operation.phi_inputs[predecessor],
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            Arc::from(Vec::new())
        };
        let mut materialized = SsaOperation::new(
            operation.source_operation,
            operation.opcode,
            operation.inputs.clone(),
            operation.outputs.clone(),
            phi_inputs,
            operation.memory_input,
            operation.memory_output,
            operation.evidence.clone(),
        );
        materialized.attributes = Some(Arc::new(operation.attributes.clone()));
        materialized.kills = Arc::from(operation.kills.clone());
        materialized.address = operation.address;
        materialized.memory_region = operation.memory_region;
        materialized.input_modifier = operation.input_modifier;
        materialized
    }

    pub(crate) fn build_uses(method: &SsaMethod) -> IndexMap<SsaValueId, Arc<[SsaUse]>> {
        let mut result: IndexMap<SsaValueId, Vec<SsaUse>> =
            method.values.keys().map(|id| (*id, Vec::new())).collect();
        for block in method.blocks.values() {
            for operation in block.operations.iter() {
                for (index, input) in operation.inputs.iter().enumerate() {
                    result.get_mut(input).unwrap().push(SsaUse {
                        value: *input,
                        block: block.id,
                        operation: operation.source_operation,
                        input_index: index as i32,
                        is_phi: false,
                        phi_predecessor: None,
                    });
                }

                for (index, input) in operation.phi_inputs.iter().enumerate() {
                    result.get_mut(&input.value).unwrap().push(SsaUse {
                        value: input.value,
                        block: block.id,
                        operation: operation.source_operation,
                        input_index: index as i32,
                        is_phi: true,
                        phi_predecessor: Some(input.predecessor),
                    });
                }
            }
        }

        result
            .into_iter()
            .map(|(key, value)| (key, Arc::from(value)))
            .collect()
    }

    pub(crate) fn build_source_operation_map(&self) -> IndexMap<OperationId, MachineOperation> {
        let mut result: IndexMap<OperationId, MachineOperation> = IndexMap::new();
        for operation in self.plan.values().flat_map(|operations| operations.iter()) {
            if !result.contains_key(&operation.source.id) {
                result.insert(operation.source.id, operation.source.clone());
            } else {
                self.machine.diagnostics.warn(
                    "SSA008",
                    Arc::from(format!(
                        "重复 OperationId {}；分析映射保留首次出现。",
                        operation.source.id
                    )),
                    Some(operation.source.address),
                );
            }
        }

        result
    }

    /// 每个变量在计划里各次定义的最大宽度，整方法算一次。
    pub(crate) fn defined_widths(&mut self) -> &IndexMap<Arc<str>, i32> {
        if self.defined_widths_cache.is_none() {
            let mut widths: IndexMap<Arc<str>, i32> = IndexMap::new();
            for operation in self.plan.values().flat_map(|operations| operations.iter()) {
                for definition in operation.definitions.iter() {
                    let Some(machine_value) = definition.machine_value else {
                        continue;
                    };

                    let width = self
                        .machine
                        .values
                        .get(&machine_value)
                        .map(|value| value.width)
                        .unwrap_or(0);
                    if width > 0 && width > widths.get(&definition.variable).copied().unwrap_or(0) {
                        widths.insert(definition.variable.clone(), width);
                    }
                }
            }
            self.defined_widths_cache = Some(widths);
        }
        self.defined_widths_cache.as_ref().unwrap()
    }

    pub(crate) fn infer_width(&mut self, variable: &Arc<str>) -> i32 {
        if let Some(defined) = self.defined_widths().get(variable).copied() {
            return defined;
        }

        self.mem2_reg
            .promoted_slots
            .iter()
            .find(|slot| StackSlotAnalysisResult::variable_name(slot).as_str() == variable.as_ref())
            .map(|slot| slot.size * 8)
            .filter(|width| *width > 0)
            .unwrap_or_else(|| self.machine.abi.pointer_size * 8)
    }

    pub(crate) fn type_for_operation(
        operation: &MachineOperation,
        variable: &Arc<str>,
        width: i32,
    ) -> TypeConstraint {
        match operation.opcode {
            // 立即数的浮点宽度记在属性上：`movi v0.2s, #…` 的目的视图是 64 位，通道是 32 位 float。
            MachineOpcode::Copy => {
                if let Some(lane) = operation.attributes.get("float-immediate") {
                    let lane_width = lane
                        .trim()
                        .parse::<i32>()
                        .ok()
                        .filter(|width| matches!(*width, 16 | 32 | 64));
                    let float_width = lane_width.unwrap_or(if width <= 32 { 32 } else { 64 });
                    return TypeConstraint::Float {
                        width: float_width,
                        evidence: operation.evidence.clone(),
                    };
                }
                TypeConstraint::Unknown {
                    evidence: operation.evidence.clone(),
                }
            }
            // fcvtzs / fcvtzu 的结果是整数；定成 float 时 `(float)(int)x` 的两次转换被当成同型抵消，截断就丢了。
            MachineOpcode::FloatConvert
                if Self::is_general_purpose_register(variable)
                    || FloatConversionDirection::produces_integer(Some(&operation.attributes)) =>
            {
                TypeConstraint::Integer {
                    width,
                    signedness: FloatConversionDirection::integer_signedness(Some(
                        &operation.attributes,
                    )),
                    evidence: operation.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                }
            }
            MachineOpcode::FloatAdd
            | MachineOpcode::FloatSubtract
            | MachineOpcode::FloatNegate
            | MachineOpcode::FloatMultiply
            | MachineOpcode::FloatDivide
            | MachineOpcode::FloatConvert => TypeConstraint::Float {
                width,
                evidence: operation.evidence.clone(),
            },
            MachineOpcode::Compare | MachineOpcode::FloatCompare => TypeConstraint::Integer {
                width,
                signedness: Signedness::Unsigned,
                evidence: operation.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            MachineOpcode::Address => TypeConstraint::NativePointer {
                pointee: None,
                address_space: operation.memory_region.unwrap_or(MemoryRegion::UnknownHeap),
                evidence: operation.evidence.clone(),
            },
            _ => TypeConstraint::Unknown {
                evidence: operation.evidence.clone(),
            },
        }
    }

    fn is_general_purpose_register(variable: &str) -> bool {
        variable.len() >= 2
            && matches!(variable.as_bytes()[0], b'x' | b'w')
            && variable[1..]
                .parse::<i32>()
                .is_ok_and(|index| (0..=30).contains(&index))
    }
}

// Mask helper (C# `Mask` in SsaRenameOutput.cs): re-exported shape for callers.
#[allow(dead_code)]
fn _mask_marker(value: u64, width: i32) -> u64 {
    ConstantFoldingPass::mask(value, width)
}

#[allow(dead_code)]
fn _ssa_attribute_marker(operation: &SsaOperation) -> Option<&str> {
    ssa_attribute(operation, "mnemonic")
}

#[allow(dead_code)]
fn _indexset_marker(_: &IndexSet<SsaValueId>) {}
