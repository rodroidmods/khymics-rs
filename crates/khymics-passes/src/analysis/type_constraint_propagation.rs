//! Port of `Khymics.Decompiler/Analysis/TypeConstraintPropagationPass.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    MachineOpcode, MemoryRegion, Signedness, SsaMethod, SsaOperation, SsaValue, SsaValueId,
    TypeConstraint, TypeConstraintMerger, TypeConstraintShape,
};

use super::constant_folding::ssa_attribute;
use super::float_conversion_direction::FloatConversionDirection;
use super::ssa_pass_infrastructure::{SsaPass, SsaPassContext};

pub struct TypeConstraintPropagationPass;

impl SsaPass for TypeConstraintPropagationPass {
    fn name(&self) -> &str {
        "type-constraints"
    }

    fn run(&self, context: &mut SsaPassContext) -> bool {
        let mut proposed: IndexMap<SsaValueId, TypeConstraint> = context
            .method()
            .values
            .values()
            .map(|value| (value.id, value.ty.clone()))
            .collect();
        for (constant, const_value) in context.constants().clone() {
            // 浮点立即数的位串已经在 SSA 构造时定过型，别再按整数覆盖它。
            if matches!(proposed.get(&constant), Some(TypeConstraint::Float { .. })) {
                continue;
            }

            if let Some(value) = context.method().values.get(&constant).cloned() {
                Self::propose(
                    constant,
                    TypeConstraint::Integer {
                        width: value.width,
                        signedness: Signedness::Unknown,
                        evidence: value.evidence.clone(),
                        is_character: false,
                        is_zero_literal: const_value == 0,
                    },
                    &mut proposed,
                    None,
                );
            }
        }

        // NOTE(port): C# calls DecompilerCancellation.ThrowIfCancellationRequested()
        // (ambient); explicit-token wiring happens at the pipeline layer.
        // 只被推测性地当 x8 读的 φ / 拷贝没有真正的读者，不约束它的各个成员彼此同型。
        let speculative = Self::speculative_result_register_webs(context.method());
        let flag_signedness = Self::build_flag_consumer_signedness(context);
        for operation in context
            .method()
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
            .cloned()
            .collect::<Vec<_>>()
        {
            if matches!(operation.opcode, MachineOpcode::Phi | MachineOpcode::Copy)
                && !operation.outputs.is_empty()
                && operation
                    .outputs
                    .iter()
                    .all(|output| speculative.contains(output))
            {
                Self::fill_unknown_members(&operation, &mut proposed, &context.method().values);
                continue;
            }

            Self::propagate_operation(context, &operation, &mut proposed, &flag_signedness);
        }

        Self::keep_wide_memory_data(context.method(), &mut proposed);

        for (id, ty) in &proposed {
            if matches!(ty, TypeConstraint::Conflict { .. })
                && !matches!(
                    context.method().values[id].ty,
                    TypeConstraint::Conflict { .. }
                )
            {
                context.method().diagnostics.warn(
                    "TYPE001",
                    Arc::from(format!(
                        "{} 收到不相容的类型约束；保留 Conflict 而不降级为 object。",
                        id
                    )),
                    None,
                );
            }
        }

        context.update_types(&proposed)
    }
}

impl TypeConstraintPropagationPass {
    /// 只被调用 / 返回当 x8 读的 φ 与拷贝（经别的这类 φ / 拷贝也算）。
    pub(crate) fn speculative_result_register_webs(method: &SsaMethod) -> IndexSet<SsaValueId> {
        let mut uses: IndexMap<SsaValueId, Vec<&SsaOperation>> = IndexMap::new();
        let mut candidates: IndexSet<SsaValueId> = IndexSet::new();
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            for input in operation
                .inputs
                .iter()
                .copied()
                .chain(operation.phi_inputs.iter().map(|phi| phi.value))
            {
                uses.entry(input).or_default().push(operation);
            }

            if matches!(operation.opcode, MachineOpcode::Phi | MachineOpcode::Copy) {
                for output in operation
                    .outputs
                    .iter()
                    .filter(|output| Self::is_result_register(method, **output))
                {
                    candidates.insert(*output);
                }
            }
        }

        let weak = |value: SsaValueId,
                    use_operation: &SsaOperation,
                    candidates_snapshot: &IndexSet<SsaValueId>|
         -> bool {
            (matches!(
                use_operation.opcode,
                MachineOpcode::Call | MachineOpcode::TailCall | MachineOpcode::Return
            ) && Self::is_result_register(method, value)
                && Self::read_only_as_result_register(use_operation, value))
                || (matches!(
                    use_operation.opcode,
                    MachineOpcode::Phi | MachineOpcode::Copy
                ) && !use_operation.outputs.is_empty()
                    && use_operation
                        .outputs
                        .iter()
                        .all(|output| candidates_snapshot.contains(output)))
        };

        loop {
            let snapshot = candidates.clone();
            let to_remove: Vec<SsaValueId> = candidates
                .iter()
                .copied()
                .filter(|value| {
                    uses.get(value).is_none_or(|readers| {
                        readers
                            .iter()
                            .any(|reader| !weak(*value, reader, &snapshot))
                    })
                })
                .collect();
            if to_remove.is_empty() {
                break;
            }
            for value in to_remove {
                candidates.shift_remove(&value);
            }
        }

        candidates
    }

    fn is_result_register(method: &SsaMethod, value: SsaValueId) -> bool {
        method
            .values
            .get(&value)
            .is_some_and(|described| described.variable.as_ref() == "x8")
    }

    /// 调用 / 返回只在 x8 那一格（调用的第 16 个输入、返回的第 2 个）读这颗值。
    fn read_only_as_result_register(use_operation: &SsaOperation, value: SsaValueId) -> bool {
        let slot: usize = if use_operation.opcode == MachineOpcode::Return {
            2
        } else {
            khymics_frontend::disasm::call_abi::structure_return_input_index()
                as usize
        };
        if use_operation.inputs.len() <= slot || use_operation.inputs[slot] != value {
            return false;
        }

        for index in 0..use_operation.inputs.len() {
            if index != slot && use_operation.inputs[index] == value {
                return false;
            }
        }

        true
    }

    /// 访存指令写回或用作基址的寄存器值具有硬件确定的位宽。
    fn keep_wide_memory_data(
        method: &SsaMethod,
        proposed: &mut IndexMap<SsaValueId, TypeConstraint>,
    ) {
        for operation in method
            .blocks
            .values()
            .flat_map(|block| block.operations.iter())
        {
            if operation.opcode == MachineOpcode::Load {
                for id in operation.outputs.iter() {
                    Self::restore_if_narrowed(method, proposed, *id, true);
                }

                if !operation.inputs.is_empty() {
                    Self::restore_if_narrowed(method, proposed, operation.inputs[0], true);
                }
            } else if operation.opcode == MachineOpcode::Store {
                for id in operation.inputs.iter() {
                    Self::restore_if_narrowed(method, proposed, *id, true);
                }
            }
        }
    }

    fn restore_if_narrowed(
        method: &SsaMethod,
        proposed: &mut IndexMap<SsaValueId, TypeConstraint>,
        id: SsaValueId,
        protect_integer_width: bool,
    ) {
        let Some(value) = method.values.get(&id) else {
            return;
        };
        let Some(ty) = proposed.get(&id) else {
            return;
        };

        if value.width >= 128
            && let TypeConstraint::Float {
                width: float_width, ..
            } = ty
            && *float_width < value.width
        {
            proposed.insert(id, value.ty.clone());
            return;
        }

        if protect_integer_width
            && value.width >= 64
            && let TypeConstraint::Integer {
                width: int_width, ..
            } = ty
            && *int_width < value.width
        {
            proposed.insert(id, value.ty.clone());
        }
    }

    fn propagate_operation(
        context: &SsaPassContext,
        operation: &SsaOperation,
        proposed: &mut IndexMap<SsaValueId, TypeConstraint>,
        flag_signedness: &IndexMap<SsaValueId, Signedness>,
    ) {
        let evidence = operation.evidence.clone();
        let values = &context.method().values;
        match operation.opcode {
            // `fmov s0, #1.0` 搬的位串是浮点编码。
            MachineOpcode::Copy if Self::is_float_immediate(operation) => {
                let immediate = Self::float_immediate_width(operation);
                for id in Self::all_values(operation) {
                    let width = values[&id].width;
                    let proposed_width = match immediate {
                        Some(lane) if width > lane => lane,
                        _ => width,
                    };
                    Self::propose(
                        id,
                        TypeConstraint::Float {
                            width: proposed_width,
                            evidence: evidence.clone(),
                        },
                        proposed,
                        Some(values),
                    );
                }
            }
            MachineOpcode::Subpiece if Self::is_vector_lane(operation) => {
                let extract_mnemonic = ssa_attribute(operation, "mnemonic");
                let is_gp_extract = matches!(extract_mnemonic, Some("umov" | "smov"));
                let source_is_integer = !operation.inputs.is_empty()
                    && matches!(
                        proposed.get(&operation.inputs[0]),
                        Some(TypeConstraint::Integer { .. })
                    );
                for output in operation.outputs.iter().copied() {
                    let output_value = &values[&output];
                    let is_gp_target = is_gp_extract
                        || (output_value.variable.len() > 1
                            && matches!(output_value.variable.as_bytes()[0], b'x' | b'w')
                            && output_value.variable.as_bytes()[1].is_ascii_digit());
                    let use_integer = is_gp_target
                        || (output_value.width > 0 && output_value.width < 32)
                        || (source_is_integer && extract_mnemonic != Some("fmov"));
                    Self::propose(
                        output,
                        if use_integer {
                            TypeConstraint::Integer {
                                width: output_value.width,
                                signedness: if extract_mnemonic == Some("smov") {
                                    Signedness::Signed
                                } else {
                                    Signedness::Unknown
                                },
                                evidence: evidence.clone(),
                                is_character: false,
                                is_zero_literal: false,
                            }
                        } else {
                            TypeConstraint::Float {
                                width: output_value.width,
                                evidence: evidence.clone(),
                            }
                        },
                        proposed,
                        Some(values),
                    );
                }
            }
            // lane 插入的目的是整颗 SIMD 寄存器，不能按整数定型。
            MachineOpcode::Piece if Self::is_vector_lane(operation) => {}
            // fmaxnm / fabs 一族的各操作数与目的同宽。
            MachineOpcode::Opaque if Self::is_ieee_scalar(operation) => {
                let view = if operation.outputs.len() == 1 {
                    Some(values[&operation.outputs[0]].width)
                } else {
                    None
                };
                for id in Self::all_values(operation) {
                    let width = values[&id].width;
                    let proposed_width = match view {
                        Some(scalar) if width > scalar => scalar,
                        _ => width,
                    };
                    Self::propose(
                        id,
                        TypeConstraint::Float {
                            width: proposed_width,
                            evidence: evidence.clone(),
                        },
                        proposed,
                        Some(values),
                    );
                }
            }
            MachineOpcode::Copy | MachineOpcode::Phi => {
                Self::merge_connected(operation, proposed, values);
            }
            // fcsel 的两个数据操作数和结果都在 FP 寄存器里、同宽。
            MachineOpcode::Select
                if ssa_attribute(operation, "mnemonic") == Some("fcsel")
                    && operation.outputs.len() == 1 =>
            {
                let skip_condition: Vec<SsaValueId> = operation
                    .inputs
                    .iter()
                    .skip(1)
                    .copied()
                    .filter(|input| values[input].width == values[&operation.outputs[0]].width)
                    .chain(operation.outputs.iter().copied())
                    .collect();
                for id in skip_condition {
                    Self::propose(
                        id,
                        TypeConstraint::Float {
                            width: values[&id].width,
                            evidence: evidence.clone(),
                        },
                        proposed,
                        Some(values),
                    );
                }

                if !operation.inputs.is_empty() {
                    let first = operation.inputs[0];
                    Self::propose(
                        first,
                        Self::integer(context, first, Signedness::Unsigned, evidence.clone()),
                        proposed,
                        None,
                    );
                }
            }
            MachineOpcode::Select => {
                let mut selected = operation.clone();
                selected.inputs =
                    Arc::from(operation.inputs.iter().skip(1).copied().collect::<Vec<_>>());
                Self::merge_connected(&selected, proposed, values);
                if !operation.inputs.is_empty() {
                    let first = operation.inputs[0];
                    Self::propose(
                        first,
                        Self::integer(context, first, Signedness::Unsigned, evidence.clone()),
                        proposed,
                        None,
                    );
                }
            }
            MachineOpcode::Add
            | MachineOpcode::Subtract
            | MachineOpcode::And
            | MachineOpcode::Or
            | MachineOpcode::Xor
            | MachineOpcode::ShiftLeft
            | MachineOpcode::Truncate
            | MachineOpcode::Piece
            | MachineOpcode::Subpiece => {
                Self::constrain_integers(
                    context,
                    operation,
                    Signedness::Unknown,
                    evidence,
                    proposed,
                );
            }
            MachineOpcode::Multiply => {
                let mul_mnemonic = ssa_attribute(operation, "mnemonic");
                let mul_sign = match mul_mnemonic {
                    Some("smull" | "smulh" | "smaddl" | "smsubl" | "smnegl") => Signedness::Signed,
                    Some("umull" | "umulh" | "umaddl" | "umsubl" | "umnegl") => {
                        Signedness::Unsigned
                    }
                    _ => Signedness::Unknown,
                };
                Self::constrain_integers(context, operation, mul_sign, evidence, proposed);
            }
            MachineOpcode::SignExtend => {
                Self::constrain_integers(
                    context,
                    operation,
                    Signedness::Signed,
                    evidence,
                    proposed,
                );
            }
            MachineOpcode::ZeroExtend => {
                // 仅当显式窄源（<32 位，如 uxtb/uxth）零扩展时才把输入标为 Unsigned，输出一律 Unknown。
                for input in operation.inputs.iter().copied() {
                    let in_sign = {
                        let width = values[&input].width;
                        if width > 0 && width < 32 {
                            Signedness::Unsigned
                        } else {
                            Signedness::Unknown
                        }
                    };
                    Self::propose(
                        input,
                        Self::integer(context, input, in_sign, evidence.clone()),
                        proposed,
                        None,
                    );
                }

                for output in operation.outputs.iter().copied() {
                    Self::propose(
                        output,
                        Self::integer(context, output, Signedness::Unknown, evidence.clone()),
                        proposed,
                        None,
                    );
                }
            }
            MachineOpcode::SignedDivide => {
                Self::constrain_integers(
                    context,
                    operation,
                    Signedness::Signed,
                    evidence,
                    proposed,
                );
            }
            MachineOpcode::UnsignedDivide => {
                Self::constrain_integers(
                    context,
                    operation,
                    Signedness::Unsigned,
                    evidence,
                    proposed,
                );
            }
            MachineOpcode::ArithmeticShiftRight | MachineOpcode::LogicalShiftRight => {
                let shift_sign = if operation.opcode == MachineOpcode::ArithmeticShiftRight {
                    Signedness::Signed
                } else {
                    Signedness::Unsigned
                };
                if !operation.inputs.is_empty() {
                    let first = operation.inputs[0];
                    Self::propose(
                        first,
                        Self::integer(context, first, shift_sign, evidence.clone()),
                        proposed,
                        None,
                    );
                }

                // 移位量 Inputs[1] 的符号性与移位方向无关，绝不强行约束。
                for input in operation.inputs.iter().skip(1).copied() {
                    Self::propose(
                        input,
                        Self::integer(context, input, Signedness::Unknown, evidence.clone()),
                        proposed,
                        None,
                    );
                }

                for output in operation.outputs.iter().copied() {
                    Self::propose(
                        output,
                        Self::integer(context, output, shift_sign, evidence.clone()),
                        proposed,
                        None,
                    );
                }
            }
            // 浮点 ↔ 整数的转换只有一侧是浮点（见 FloatConversionDirection）。
            MachineOpcode::FloatConvert
                if FloatConversionDirection::produces_integer(operation.attributes.as_deref())
                    || FloatConversionDirection::consumes_integer(
                        operation.attributes.as_deref(),
                    ) =>
            {
                let to_integer =
                    FloatConversionDirection::produces_integer(operation.attributes.as_deref());
                let signedness =
                    FloatConversionDirection::integer_signedness(operation.attributes.as_deref());
                for (index, input) in operation.inputs.iter().enumerate() {
                    Self::propose(
                        *input,
                        if to_integer {
                            TypeConstraint::Float {
                                width: Self::input_float_width(context, operation, index),
                                evidence: evidence.clone(),
                            }
                        } else {
                            Self::integer(context, *input, signedness, evidence.clone())
                        },
                        proposed,
                        Some(values),
                    );
                }

                for output in operation.outputs.iter().copied() {
                    Self::propose(
                        output,
                        if to_integer {
                            Self::integer(context, output, signedness, evidence.clone())
                        } else {
                            TypeConstraint::Float {
                                width: values[&output].width,
                                evidence: evidence.clone(),
                            }
                        },
                        proposed,
                        Some(values),
                    );
                }
            }
            MachineOpcode::FloatAdd
            | MachineOpcode::FloatSubtract
            | MachineOpcode::FloatNegate
            | MachineOpcode::FloatMultiply
            | MachineOpcode::FloatDivide
            | MachineOpcode::FloatConvert => {
                for (index, input) in operation.inputs.iter().enumerate() {
                    Self::propose(
                        *input,
                        TypeConstraint::Float {
                            width: Self::input_float_width(context, operation, index),
                            evidence: evidence.clone(),
                        },
                        proposed,
                        Some(values),
                    );
                }

                for output in operation.outputs.iter().copied() {
                    Self::propose(
                        output,
                        TypeConstraint::Float {
                            width: values[&output].width,
                            evidence: evidence.clone(),
                        },
                        proposed,
                        Some(values),
                    );
                }
            }
            MachineOpcode::Compare | MachineOpcode::FloatCompare => {
                for output in operation.outputs.iter().copied() {
                    Self::propose(
                        output,
                        Self::integer(context, output, Signedness::Unsigned, evidence.clone()),
                        proposed,
                        None,
                    );
                }

                Self::constrain_comparison_inputs(context, operation, proposed, flag_signedness);
            }
            MachineOpcode::Address => {
                for output in operation.outputs.iter().copied() {
                    let region = context
                        .source_of(operation)
                        .map(|source| source.memory_region)
                        .unwrap_or(Some(MemoryRegion::UnknownHeap))
                        .unwrap_or(MemoryRegion::UnknownHeap);
                    Self::propose(
                        output,
                        TypeConstraint::NativePointer {
                            pointee: None,
                            address_space: region,
                            evidence: evidence.clone(),
                        },
                        proposed,
                        None,
                    );
                }
            }
            _ => {}
        }
    }

    fn constrain_comparison_inputs(
        context: &SsaPassContext,
        operation: &SsaOperation,
        proposed: &mut IndexMap<SsaValueId, TypeConstraint>,
        flag_signedness: &IndexMap<SsaValueId, Signedness>,
    ) {
        let signedness = if operation.opcode == MachineOpcode::FloatCompare {
            Signedness::Unknown
        } else {
            Self::compare_signedness(context, operation, flag_signedness)
        };
        for (index, input) in operation.inputs.iter().enumerate() {
            let constraint = if operation.opcode == MachineOpcode::FloatCompare {
                TypeConstraint::Float {
                    width: Self::input_float_width(context, operation, index),
                    evidence: operation.evidence.clone(),
                }
            } else {
                Self::integer(context, *input, signedness, operation.evidence.clone())
            };
            Self::propose(*input, constraint, proposed, Some(&context.method().values));
        }
    }

    /// 标量浮点指令的输入按指令读的视图（`fp-source-width`：s = 32、d = 64）定宽。
    fn input_float_width(context: &SsaPassContext, operation: &SsaOperation, index: usize) -> i32 {
        let width = context.method().values[&operation.inputs[index]].width;
        if let Some(attributes) = operation.attributes.as_ref()
            && !attributes.contains_key(format!("input-lane-{}", index).as_str())
            && let Some(view) = attributes
                .get("fp-source-width")
                .and_then(|text| text.trim().parse::<i32>().ok())
            && width > view
        {
            return view;
        }

        width
    }

    /// 死 φ / 拷贝（只被推测性地当 x8 读）：已有类型的成员不受它影响；还没有任何类型的成员按其余成员一致的类型补上。
    fn fill_unknown_members(
        operation: &SsaOperation,
        proposed: &mut IndexMap<SsaValueId, TypeConstraint>,
        values: &khymics_core::FxIndexMap<SsaValueId, SsaValue>,
    ) {
        let ids: Vec<SsaValueId> = Self::all_values(operation)
            .into_iter()
            .collect::<IndexSet<_>>()
            .into_iter()
            .collect();
        let known: Vec<TypeConstraint> = ids
            .iter()
            .filter_map(|id| proposed.get(id))
            .filter(|ty| !matches!(ty, TypeConstraint::Unknown { .. }))
            .cloned()
            .collect();
        if known.is_empty() {
            return;
        }
        let merged = known.into_iter().reduce(Self::merge_stable).unwrap();
        if matches!(merged, TypeConstraint::Conflict { .. }) {
            return;
        }

        // 只补宽度装得下的。
        for id in ids
            .iter()
            .copied()
            .filter(|id| {
                matches!(proposed.get(id), Some(TypeConstraint::Unknown { .. }))
                    && Self::fits_own_width(&merged, &values[id])
            })
            .collect::<Vec<_>>()
        {
            let at_width = Self::at_own_width(&merged, &values[&id]);
            Self::propose(id, at_width, proposed, Some(values));
        }
    }

    fn fits_own_width(ty: &TypeConstraint, value: &SsaValue) -> bool {
        match ty {
            TypeConstraint::Integer { width, .. } => value.width <= 0 || *width >= value.width,
            TypeConstraint::ManagedReference { .. }
            | TypeConstraint::ManagedByRef { .. }
            | TypeConstraint::NativePointer { .. } => value.width <= 0 || value.width >= 64,
            _ => true,
        }
    }

    fn merge_connected(
        operation: &SsaOperation,
        proposed: &mut IndexMap<SsaValueId, TypeConstraint>,
        values: &khymics_core::FxIndexMap<SsaValueId, SsaValue>,
    ) {
        let ids = Self::all_values(operation);
        if ids.is_empty() {
            return;
        }

        let merged = ids
            .iter()
            .map(|id| proposed[id].clone())
            .reduce(Self::merge_stable)
            .unwrap();
        for id in ids {
            let at_width = Self::at_own_width(&merged, &values[&id]);
            Self::propose(id, at_width, proposed, Some(values));
        }
    }

    /// 每个值按自己的位宽接受整数定型。
    fn at_own_width(merged: &TypeConstraint, value: &SsaValue) -> TypeConstraint {
        match merged {
            TypeConstraint::Integer {
                width,
                signedness,
                evidence,
                is_character,
                is_zero_literal,
            } if value.width > 0 && value.width < *width => TypeConstraint::Integer {
                width: value.width,
                signedness: *signedness,
                evidence: evidence.clone(),
                is_character: *is_character && value.width == 16,
                is_zero_literal: *is_zero_literal,
            },
            // 浮点同理：`ldp s0, s13, [sp, #0x8c]` 写的是 s 视图（32 位），这颗值仍是 float。
            TypeConstraint::Float { width, evidence }
                if matches!(value.width, 16 | 32 | 64) && value.width < *width =>
            {
                TypeConstraint::Float {
                    width: value.width,
                    evidence: evidence.clone(),
                }
            }
            _ => merged.clone(),
        }
    }

    fn constrain_integers(
        context: &SsaPassContext,
        operation: &SsaOperation,
        signedness: Signedness,
        evidence: EvidenceSet,
        proposed: &mut IndexMap<SsaValueId, TypeConstraint>,
    ) {
        for id in Self::all_values(operation) {
            Self::propose(
                id,
                Self::integer(context, id, signedness, evidence.clone()),
                proposed,
                None,
            );
        }
    }

    fn is_float_immediate(operation: &SsaOperation) -> bool {
        operation
            .attributes
            .as_ref()
            .is_some_and(|attributes| attributes.contains_key("float-immediate"))
    }

    fn float_immediate_width(operation: &SsaOperation) -> Option<i32> {
        let width = ssa_attribute(operation, "float-immediate")?
            .trim()
            .parse::<i32>()
            .ok()?;
        if matches!(width, 16 | 32 | 64) {
            Some(width)
        } else {
            None
        }
    }

    fn is_vector_lane(operation: &SsaOperation) -> bool {
        operation
            .attributes
            .as_ref()
            .is_some_and(|attributes| attributes.contains_key("vector-lane"))
    }

    fn is_ieee_scalar(operation: &SsaOperation) -> bool {
        matches!(
            ssa_attribute(operation, "mnemonic"),
            Some("fmaxnm" | "fmax" | "fminnm" | "fmin" | "fabs" | "fabd")
        )
    }

    fn all_values(operation: &SsaOperation) -> Vec<SsaValueId> {
        operation
            .inputs
            .iter()
            .copied()
            .chain(operation.phi_inputs.iter().map(|input| input.value))
            .chain(operation.outputs.iter().copied())
            .collect()
    }

    fn integer(
        context: &SsaPassContext,
        id: SsaValueId,
        signedness: Signedness,
        evidence: EvidenceSet,
    ) -> TypeConstraint {
        TypeConstraint::Integer {
            width: context.method().values[&id].width,
            signedness,
            evidence,
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn propose(
        id: SsaValueId,
        incoming: TypeConstraint,
        proposed: &mut IndexMap<SsaValueId, TypeConstraint>,
        values: Option<&khymics_core::FxIndexMap<SsaValueId, SsaValue>>,
    ) {
        // AAPCS64 的标量浮点只在 v/d/s。整型寄存器一旦被 φ 或 fmov 染成 float，lowering 会把指针返回收进 v0。
        if matches!(incoming, TypeConstraint::Float { .. })
            && let Some(values) = values
            && values
                .get(&id)
                .is_some_and(|value| Self::is_general_purpose_register(&value.variable))
        {
            return;
        }

        let current = proposed
            .get(&id)
            .cloned()
            .unwrap_or_else(|| TypeConstraint::Unknown {
                evidence: EvidenceSet::empty(),
            });
        let merged = Self::merge_stable(current, incoming);
        proposed.insert(id, merged);
    }

    fn is_general_purpose_register(variable: &str) -> bool {
        if variable.len() < 2 || !matches!(variable.as_bytes()[0], b'x' | b'w') {
            return false;
        }

        variable[1..]
            .parse::<i32>()
            .is_ok_and(|index| (0..=30).contains(&index))
    }

    /// 合并两个约束。判定一律走结构比较、忽略证据：只要结果与原值同型就原样返回，不新建对象。
    fn merge_stable(left: TypeConstraint, right: TypeConstraint) -> TypeConstraint {
        if TypeConstraintShape::same(Some(&left), Some(&right)) || Self::contains(&left, &right) {
            return left;
        }

        if Self::contains(&right, &left) {
            return right;
        }

        let merged = TypeConstraintMerger::merge(&left, &right);
        if TypeConstraintShape::same(Some(&merged), Some(&left)) {
            left
        } else {
            merged
        }
    }

    fn contains(tree: &TypeConstraint, value: &TypeConstraint) -> bool {
        TypeConstraintShape::same(Some(tree), Some(value))
            || matches!(tree, TypeConstraint::Conflict { left, right, .. } if Self::contains(left, value) || Self::contains(right, value))
    }

    /// 单趟 O(N) 预聚合每个标志 SSA 值被下游条件消费者赋予的符号性（冲突记为 Unknown）。
    fn build_flag_consumer_signedness(
        context: &SsaPassContext,
    ) -> IndexMap<SsaValueId, Signedness> {
        let mut map: IndexMap<SsaValueId, Signedness> = IndexMap::new();
        for block in context.method().blocks.values() {
            for user in block.operations.iter() {
                if user.inputs.is_empty() {
                    continue;
                }

                let user_sign =
                    Self::condition_signedness(user.attributes.as_deref()).or_else(|| {
                        Self::condition_signedness_machine(
                            context.source_of(user).map(|source| source.attributes.as_ref()),
                        )
                    });
                let Some(sign) = user_sign.filter(|sign| *sign != Signedness::Unknown) else {
                    continue;
                };

                for input in user.inputs.iter() {
                    match map.get(input) {
                        None => {
                            map.insert(*input, sign);
                        }
                        Some(existing) if *existing != sign => {
                            map.insert(*input, Signedness::Unknown);
                        }
                        _ => {}
                    }
                }
            }
        }

        map
    }

    fn compare_signedness(
        context: &SsaPassContext,
        operation: &SsaOperation,
        flag_signedness: &IndexMap<SsaValueId, Signedness>,
    ) -> Signedness {
        if let Some(known) =
            Self::condition_signedness(operation.attributes.as_deref()).or_else(|| {
                Self::condition_signedness_machine(
                    context
                        .source_of(operation)
                        .map(|source| source.attributes.as_ref()),
                )
            })
        {
            return known;
        }

        // ARM64 的 cmp/cmn 本身不带条件码，符号性体现在下游消费标志位的条件分支 / cset / csel 上。
        if operation.outputs.is_empty() {
            return Signedness::Unknown;
        }

        let mut agreed: Option<Signedness> = None;
        for output in operation.outputs.iter() {
            let Some(sign) = flag_signedness.get(output) else {
                continue;
            };

            if *sign == Signedness::Unknown {
                return Signedness::Unknown;
            }

            match agreed {
                None => agreed = Some(*sign),
                Some(current) if current != *sign => return Signedness::Unknown,
                _ => {}
            }
        }

        agreed.unwrap_or(Signedness::Unknown)
    }

    fn condition_signedness(
        attributes: Option<&IndexMap<Arc<str>, Arc<str>>>,
    ) -> Option<Signedness> {
        let attributes = attributes?;
        let predicate = attributes
            .iter()
            .find(|(key, _)| {
                key.eq_ignore_ascii_case("predicate") || key.eq_ignore_ascii_case("condition")
            })
            .map(|(_, value)| value.as_ref())?;
        Self::predicate_signedness(predicate)
    }

    fn condition_signedness_machine(
        attributes: Option<&IndexMap<Arc<str>, Arc<str>>>,
    ) -> Option<Signedness> {
        Self::condition_signedness(attributes)
    }

    fn predicate_signedness(predicate: &str) -> Option<Signedness> {
        if predicate.is_empty() {
            return None;
        }

        let lower = predicate.to_lowercase();
        Some(match lower.as_str() {
            // ARM64 上 lt/ge/gt/le 仅用于有符号比较；而 lo/hs/hi/ls/cc/cs 广泛用于有符号 int/long 的越界检查，
            // 不能反推操作数变量声明为 uint/ulong。
            "lt" | "ge" | "gt" | "le" => Signedness::Signed,
            "lo" | "hs" | "hi" | "ls" | "cc" | "cs" | "eq" | "ne" | "mi" | "pl" | "vs" | "vc"
            | "al" | "nv" => Signedness::Unknown,
            _ if lower.starts_with('s') => Signedness::Signed,
            _ if lower.starts_with('u') => Signedness::Unsigned,
            _ => Signedness::Unknown,
        })
    }
}
