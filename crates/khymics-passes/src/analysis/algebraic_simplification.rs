//! Port of `Khymics.Decompiler/Analysis/AlgebraicSimplificationPass.cs`.

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{MachineOpcode, SsaOperation, SsaValueId};

use super::constant_folding::{attribute, ssa_attribute};
use super::register_operand_modifier::RegisterOperandModifier;
use super::ssa_pass_infrastructure::{SsaPass, SsaPassContext};

pub struct AlgebraicSimplificationPass;

impl SsaPass for AlgebraicSimplificationPass {
    fn name(&self) -> &str {
        "algebraic-simplification"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        let changed = Cell::new(false);
        // C# evaluates the transform against the pre-rebuild snapshot; compute
        // the transformed operations first, then apply them in order.
        let transformed: Vec<SsaOperation> = context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .map(|operation| {
                let normalized = Self::normalize_inputs(context, operation);
                let replacement = Self::identity_input(context, &normalized);
                if let Some(input) = replacement {
                    changed.set(true);
                    let mut updated = normalized.clone();
                    updated.opcode = MachineOpcode::Copy;
                    updated.inputs = Arc::from(vec![input]);
                    updated.phi_inputs = Arc::from(Vec::new());
                    return updated;
                }

                if normalized.inputs.as_ref() != operation.inputs.as_ref() {
                    changed.set(true);
                }

                normalized
            })
            .collect();
        context.rewrite_operations_in_order(transformed);
        changed.get()
    }
}

impl AlgebraicSimplificationPass {
    fn normalize_inputs(context: &SsaPassContext, operation: &SsaOperation) -> SsaOperation {
        // invert-rhs 是 ARM 的 bic/orn/eon：a & ~b 不能换成 b & ~a。
        // 第二源带移位 / 扩展修饰时 a + (b << k) 不能换成 b + (a << k)。
        // vector-mask-replicated 是 NEON 向量立即数按位指令，交换会导致误丢原向量！
        if !Self::is_commutative(operation.opcode)
            || operation.inputs.len() != 2
            || Self::inverts_right_hand_side(context, operation)
            || Self::is_replicated_vector_mask(context, operation)
            || RegisterOperandModifier::has_ssa(operation)
        {
            return operation.clone();
        }

        if operation.inputs[0].0 <= operation.inputs[1].0 {
            operation.clone()
        } else {
            let mut swapped = operation.clone();
            swapped.inputs = Arc::from(vec![operation.inputs[1], operation.inputs[0]]);
            swapped
        }
    }

    fn identity_input(context: &SsaPassContext, operation: &SsaOperation) -> Option<SsaValueId> {
        // 带修饰的第二源不是它的寄存器值；向量复制掩码也不能按标量全 1 规则消去。
        if Self::inverts_right_hand_side(context, operation)
            || Self::is_replicated_vector_mask(context, operation)
            || RegisterOperandModifier::has_ssa(operation)
        {
            return None;
        }

        if operation.inputs.len() == 2 && operation.inputs[0] == operation.inputs[1] {
            return match operation.opcode {
                MachineOpcode::And | MachineOpcode::Or => Some(operation.inputs[0]),
                _ => None,
            };
        }

        if operation.inputs.len() != 2 {
            return None;
        }

        let mnemonic = ssa_attribute(operation, "mnemonic")
            .map(|value| value.to_string())
            .or_else(|| {
                attribute(operation, context.source_of(operation), &["mnemonic"])
                    .filter(|_| ssa_attribute(operation, "mnemonic").is_none())
            });
        let is_widening_multiply = matches!(mnemonic.as_deref(), Some("smull" | "umull"));
        let left = operation.inputs[0];
        let right = operation.inputs[1];
        let left_constant = context.constants().get(&left).copied().unwrap_or(0);
        let right_constant = context.constants().get(&right).copied().unwrap_or(0);
        let has_left = context.constants().contains_key(&left);
        let has_right = context.constants().contains_key(&right);
        match operation.opcode {
            MachineOpcode::Add | MachineOpcode::Or | MachineOpcode::Xor
                if has_left && left_constant == 0 =>
            {
                Some(right)
            }
            MachineOpcode::Add | MachineOpcode::Or | MachineOpcode::Xor
                if has_right && right_constant == 0 =>
            {
                Some(left)
            }
            MachineOpcode::Subtract
                if mnemonic.as_deref() != Some("mneg") && has_right && right_constant == 0 =>
            {
                Some(left)
            }
            MachineOpcode::Multiply if !is_widening_multiply && has_left && left_constant == 1 => {
                Some(right)
            }
            MachineOpcode::Multiply
                if !is_widening_multiply && has_right && right_constant == 1 =>
            {
                Some(left)
            }
            MachineOpcode::ShiftLeft
            | MachineOpcode::LogicalShiftRight
            | MachineOpcode::ArithmeticShiftRight
                if has_right && right_constant == 0 =>
            {
                Some(left)
            }
            MachineOpcode::And
                if has_left && Self::is_all_ones(context, operation, right, left_constant) =>
            {
                Some(right)
            }
            MachineOpcode::And
                if has_right && Self::is_all_ones(context, operation, left, right_constant) =>
            {
                Some(left)
            }
            _ => None,
        }
    }

    fn is_all_ones(
        context: &SsaPassContext,
        operation: &SsaOperation,
        other: SsaValueId,
        constant: u64,
    ) -> bool {
        let mut width = context.method().values[&other].width;
        if operation.outputs.len() == 1 {
            width = std::cmp::max(width, context.method().values[&operation.outputs[0]].width);
        }

        let mask = if width > 0 && width < 64 {
            (1u64 << width) - 1
        } else {
            u64::MAX
        };
        constant == mask
    }

    fn is_commutative(opcode: MachineOpcode) -> bool {
        matches!(
            opcode,
            MachineOpcode::Add
                | MachineOpcode::Multiply
                | MachineOpcode::And
                | MachineOpcode::Or
                | MachineOpcode::Xor
        )
    }

    fn inverts_right_hand_side(context: &SsaPassContext, operation: &SsaOperation) -> bool {
        ssa_attribute(operation, "invert-rhs") == Some("true")
            || context.source_of(operation).is_some_and(|source| {
                source
                    .attributes
                    .get("invert-rhs")
                    .is_some_and(|value| value.as_ref() == "true")
            })
    }

    fn is_replicated_vector_mask(context: &SsaPassContext, operation: &SsaOperation) -> bool {
        ssa_attribute(operation, "vector-mask-replicated") == Some("true")
            || context.source_of(operation).is_some_and(|source| {
                source
                    .attributes
                    .get("vector-mask-replicated")
                    .is_some_and(|value| value.as_ref() == "true")
            })
    }
}
