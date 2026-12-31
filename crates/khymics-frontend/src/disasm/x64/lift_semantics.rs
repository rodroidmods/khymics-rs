//! Port of `Khymics.Decompiler/Disassembly/X64/X64LiftSemantics*.cs`.
//!
//! One `MachineOperation` per decoded x86-64 instruction, with synthetic
//! pre/post micro-ops emitted through [`X64LiftContext`]. Every match arm and
//! fallback from the C# partial class (`X64LiftSemantics.cs`,
//! `X64LiftSemantics.ControlFlow.cs`, `X64LiftSemantics.MemoryFlow.cs`) is
//! reproduced here.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    MachineOpcode, MachineOperation, MemoryId, MemoryRegion, OperandModifier, OperationId,
    ValueId,
};

use super::super::arm64_lift_semantics::{Arm64ControlFlowEdge, Arm64ControlFlowEdgeKind};
use super::flow::{X64FlowKind, X64InstructionFlowClassifier};
use super::lift_context::X64LiftContext;
use super::register_model::{canonical_name, gpr, gpr64, rflags};
use super::super::instruction_model::{
    ConditionCode, DecodedInstruction, MemoryOperand, Operand, OperandKind, Register, RegisterClass,
};

pub struct X64LiftSemantics;

impl X64LiftSemantics {
    /// C# `Lift(X64LiftContext, DecodedInstruction, outgoing)`.
    pub fn lift(
        context: &mut X64LiftContext,
        instruction: &DecodedInstruction,
        outgoing: &[Arm64ControlFlowEdge],
    ) -> MachineOperation {
        let mnem = instruction.normalized_mnemonic();
        if let Some(rest) = mnem.strip_prefix("lock ") {
            let op_mnem = rest.to_string();
            return lift_atomic_or_rmw(context, instruction, &op_mnem, true);
        }

        if matches!(
            mnem.as_str(),
            "cmpxchg" | "xadd" | "cmpxchg8b" | "cmpxchg16b"
        ) {
            return lift_atomic_or_rmw(context, instruction, &mnem, false);
        }

        if matches!(mnem.as_str(), "nop" | "pause" | "endbr64") {
            return create_simple(context, instruction, MachineOpcode::Nop, &mnem);
        }

        if matches!(mnem.as_str(), "lfence" | "mfence" | "sfence") {
            return create_memory_fence(context, instruction, &mnem);
        }

        if X64InstructionFlowClassifier::classify_instruction(instruction) != X64FlowKind::Normal {
            return lift_control_flow(context, instruction, &mnem, outgoing);
        }

        match mnem.as_str() {
            "push" => lift_push(context, instruction),
            "pop" => lift_pop(context, instruction),
            "leave" => lift_leave(context, instruction),
            "lea" => lift_lea(context, instruction),
            "mov" | "movabs" => lift_mov(context, instruction),
            "movzx" => lift_extend_move(context, instruction, false),
            "movsx" | "movsxd" => lift_extend_move(context, instruction, true),
            "xchg" => lift_xchg(context, instruction),
            "cbw" | "cwde" | "cdqe" => lift_sign_extend_acc(context, instruction, &mnem),
            "cwd" | "cdq" | "cqo" => lift_sign_split_acc(context, instruction, &mnem),
            "add" | "sub" | "and" | "or" | "xor" => lift_binary_alu(context, instruction, &mnem),
            "adc" | "sbb" => lift_carry_binary(context, instruction, &mnem),
            "inc" | "dec" => lift_inc_dec(context, instruction, mnem == "inc"),
            "neg" | "not" => lift_unary(context, instruction, mnem == "neg"),
            "shl" | "shr" | "sar" | "ror" => lift_shift_rotate(context, instruction, &mnem),
            "rol" | "rcl" | "rcr" => create_pure_opaque(
                context,
                instruction,
                &format!("rotate-{mnem}"),
                true,
                true,
            ),
            "imul" => lift_imul(context, instruction),
            "mul" => lift_mul1_op(context, instruction),
            "idiv" | "div" => lift_div(context, instruction, mnem == "idiv"),
            "cmp" | "test" => lift_compare(context, instruction, mnem == "test"),
            value if value.starts_with("set") => lift_setcc(context, instruction),
            value if value.starts_with("cmov") => lift_cmovcc(context, instruction),
            "movss" | "movsd" | "vmovss" | "vmovsd" | "movaps" | "movapd" | "movups"
            | "movupd" => lift_float_move(context, instruction, &mnem),
            "movd" | "movq" => lift_mov_d_or_q(context, instruction, &mnem),
            "addss" | "addsd" | "vaddss" | "vaddsd" | "subss" | "subsd" | "vsubss"
            | "vsubsd" | "mulss" | "mulsd" | "vmulss" | "vmulsd" | "divss" | "divsd"
            | "vdivss" | "vdivsd" => lift_float_binary(context, instruction, &mnem),
            "xorps" | "xorpd" | "vxorps" | "vxorpd" => lift_xor_float(context, instruction, &mnem),
            "sqrtss" | "sqrtsd" | "vsqrtss" | "vsqrtsd" | "minss" | "minsd" | "vminss"
            | "vminsd" | "maxss" | "maxsd" | "vmaxss" | "vmaxsd" => {
                lift_float_pure_opaque(context, instruction, &mnem)
            }
            "ucomiss" | "ucomisd" | "comiss" | "comisd" | "vucomiss" | "vucomisd"
            | "vcomiss" | "vcomisd" => lift_float_compare(context, instruction, &mnem),
            "cvtsi2ss" | "cvtsi2sd" | "vcvtsi2ss" | "vcvtsi2sd" | "cvttss2si" | "cvttsd2si"
            | "cvtss2si" | "cvtsd2si" | "vcvttss2si" | "vcvttsd2si" | "vcvtss2si"
            | "vcvtsd2si" | "cvtss2sd" | "cvtsd2ss" | "vcvtss2sd" | "vcvtsd2ss" => {
                lift_float_convert(context, instruction, &mnem)
            }
            _ => create_opaque(
                context,
                instruction,
                &format!("未实现的 x64 指令 {}", instruction.mnemonic),
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Control flow (`X64LiftSemantics.ControlFlow.cs`).
// ---------------------------------------------------------------------------

fn lift_control_flow(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
    outgoing: &[Arm64ControlFlowEdge],
) -> MachineOperation {
    let flow = X64InstructionFlowClassifier::classify_instruction(instruction);
    match flow {
        X64FlowKind::Trap => create_simple(context, instruction, MachineOpcode::Opaque, "trap"),
        X64FlowKind::Conditional => create_conditional_branch(context, instruction, outgoing),
        X64FlowKind::DirectBranch => create_branch(context, instruction, outgoing, false),
        X64FlowKind::IndirectBranch => create_branch(context, instruction, outgoing, true),
        X64FlowKind::DirectCall => create_call(context, instruction, outgoing, false),
        X64FlowKind::IndirectCall => create_call(context, instruction, outgoing, true),
        X64FlowKind::Return => create_return(context, instruction),
        _ => create_opaque(
            context,
            instruction,
            &format!("无法分类的 x64 控制流指令 {mnem}"),
        ),
    }
}

fn create_conditional_branch(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "conditional-branch");
    let mut attrs = attributes(instruction, "conditional-branch");
    set_flow_attributes(&mut attrs, outgoing);
    attrs.insert("true-edge".to_string(), "branch-target".to_string());
    attrs.insert("false-edge".to_string(), "fallthrough".to_string());
    let flags = context.read_flags(&ev);
    let op_id = context.next_operation();
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::ConditionalBranch,
        vec![flags],
        vec![],
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn create_branch(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
    indirect: bool,
) -> MachineOperation {
    let tail_call = outgoing
        .iter()
        .any(|edge| edge.kind == Arm64ControlFlowEdgeKind::TailCall);
    let family = if tail_call {
        "tail-call"
    } else if indirect {
        "indirect-branch"
    } else {
        "branch"
    };
    let ev = X64LiftContext::evidence_for(instruction, family);
    let mut attrs = attributes(instruction, family);
    attrs.insert(
        "indirect".to_string(),
        (if indirect { "true" } else { "false" }).to_string(),
    );
    set_flow_attributes(&mut attrs, outgoing);

    let mut inputs: Vec<ValueId> = Vec::new();
    let mut spec_mask = 0u32;
    if tail_call {
        attrs.insert(
            "abi".to_string(),
            context.method.abi.calling_convention.clone(),
        );
        attrs.insert(
            "argument-registers".to_string(),
            (if context.is_win64() {
                "rcx,rdx,r8,r9,xmm0-xmm3"
            } else {
                "rdi,rsi,rdx,rcx,r8,r9,xmm0-xmm7"
            })
            .to_string(),
        );
        let (args, mask) = context.read_call_arguments(&ev);
        spec_mask = mask;
        inputs.extend(args);
    }

    if indirect && !instruction.operands.is_empty() {
        attrs.insert(
            "target-input-index".to_string(),
            inputs.len().to_string(),
        );
        let target = read_source_operand(context, instruction, &instruction.operands[0], 64, &ev);
        inputs.push(target);
    }
    if spec_mask != 0 {
        attrs.insert(
            "speculative-input-mask".to_string(),
            spec_mask.to_string(),
        );
    }

    let opcode = if tail_call {
        MachineOpcode::TailCall
    } else if indirect {
        MachineOpcode::IndirectBranch
    } else {
        MachineOpcode::Branch
    };
    let op_id = context.next_operation();
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        opcode,
        inputs,
        vec![],
        if tail_call {
            Some(context.memory())
        } else {
            None
        },
        None,
        if tail_call {
            Some(MemoryRegion::UnknownHeap)
        } else {
            None
        },
        attrs,
        &ev,
    )
}

fn create_call(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
    indirect: bool,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "call");
    let op_id = context.next_operation();
    let mut attrs = attributes(instruction, "call");
    attrs.insert(
        "indirect".to_string(),
        (if indirect { "true" } else { "false" }).to_string(),
    );
    attrs.insert(
        "abi".to_string(),
        context.method.abi.calling_convention.clone(),
    );
    set_flow_attributes(&mut attrs, outgoing);

    if context.is_win64() {
        attrs.insert(
            "clobbers".to_string(),
            "rax,rcx,rdx,r8-r11,xmm0-xmm5,rflags,memory".to_string(),
        );
        attrs.insert(
            "argument-registers".to_string(),
            "rcx,rdx,r8,r9,xmm0-xmm3".to_string(),
        );
        attrs.insert("result-registers".to_string(), "rax,xmm0".to_string());
    } else {
        attrs.insert(
            "clobbers".to_string(),
            "rax,rcx,rdx,rsi,rdi,r8-r11,xmm0-xmm15,rflags,memory".to_string(),
        );
        attrs.insert(
            "argument-registers".to_string(),
            "rdi,rsi,rdx,rcx,r8,r9,xmm0-xmm7".to_string(),
        );
        attrs.insert(
            "result-registers".to_string(),
            "rax,rdx,xmm0".to_string(),
        );
    }

    let mem_in = context.memory();
    let mem_out = context.advance_memory();
    let (mut inputs, spec_mask) = context.read_call_arguments(&ev);
    if indirect && !instruction.operands.is_empty() {
        attrs.insert(
            "target-input-index".to_string(),
            inputs.len().to_string(),
        );
        let target = read_source_operand(context, instruction, &instruction.operands[0], 64, &ev);
        inputs.push(target);
    }
    if spec_mask != 0 {
        attrs.insert(
            "speculative-input-mask".to_string(),
            spec_mask.to_string(),
        );
    }
    let outputs = context.clobber_caller_saved(op_id, &ev);

    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Call,
        inputs,
        outputs,
        Some(mem_in),
        Some(mem_out),
        Some(MemoryRegion::UnknownHeap),
        attrs,
        &ev,
    )
}

fn create_return(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "return");
    let mut attrs = attributes(instruction, "return");
    let return_inputs: Vec<ValueId>;
    let mut spec_mask = 0u32;
    if context.returns_void {
        return_inputs = Vec::new();
    } else {
        let abi = super::abi::X64Abi::for_abi(&context.method.abi);
        let candidates = abi.return_candidate_registers();
        attrs.insert(
            "return-register-candidates".to_string(),
            (if context.is_win64() {
                "rax,xmm0"
            } else {
                "rax,rdx,xmm0,xmm1"
            })
            .to_string(),
        );

        let mut inputs = Vec::with_capacity(candidates.len());
        for (index, candidate) in candidates.iter().enumerate() {
            let (value, is_spec) = context.read_speculative_register(candidate, &ev);
            if is_spec && index < 32 {
                spec_mask |= 1u32 << index;
            }
            inputs.push(value);
        }
        return_inputs = inputs;
    }
    if spec_mask != 0 {
        attrs.insert(
            "speculative-input-mask".to_string(),
            spec_mask.to_string(),
        );
    }

    // `ret imm16` also pops `imm16` extra bytes from stack in addition to the
    // return address.
    let stack_adjust = 8i64
        + instruction
            .operands
            .first()
            .and_then(|operand| operand.immediate)
            .unwrap_or(0);
    let rsp = gpr64(4);
    let rsp_in = context.read_register(&rsp, &ev);
    let rsp_op_id = context.next_operation();
    let adjust_const = context.constant(stack_adjust as u64, 64, &ev);
    let rsp_outputs = context.write_registers(&[rsp.clone()], rsp_op_id, &ev);
    let pre_op = make_op(
        rsp_op_id,
        instruction.address,
        0,
        "ret.sp",
        MachineOpcode::Add,
        vec![rsp_in, adjust_const],
        rsp_outputs,
        None,
        None,
        None,
        synthetic_attrs(),
        &ev,
    );
    context.emit_pre_operation(pre_op);

    let op_id = context.next_operation();
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Return,
        return_inputs,
        vec![],
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn create_opaque(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    reason: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "opaque");
    let op_id = context.next_operation();
    let mut attrs = attributes(instruction, "opaque");
    attrs.insert("reason".to_string(), reason.to_string());
    let touches_mem = instruction
        .operands
        .iter()
        .any(|operand| operand.kind == OperandKind::Memory);
    let dst = instruction
        .operands
        .first()
        .and_then(|operand| operand.register.clone());
    let mut inputs: Vec<ValueId> = Vec::new();
    let skip = if dst.is_some() { 1 } else { 0 };
    for operand in instruction.operands.iter().skip(skip) {
        inputs.push(read_source_operand(context, instruction, operand, 64, &ev));
    }

    let outputs = if let Some(dst) = dst.as_ref() {
        context.write_registers(std::slice::from_ref(dst), op_id, &ev)
    } else {
        Vec::new()
    };
    attrs.insert(
        "clobbers".to_string(),
        dst.as_ref()
            .map(canonical_name)
            .unwrap_or_else(|| "none".to_string()),
    );
    let memory_input = if touches_mem {
        Some(context.memory())
    } else {
        None
    };
    let memory_output = if touches_mem {
        Some(context.advance_memory())
    } else {
        None
    };
    let memory_region = if touches_mem {
        Some(X64LiftContext::get_memory_region(
            instruction
                .operands
                .iter()
                .find(|operand| operand.kind == OperandKind::Memory)
                .and_then(|operand| operand.memory.as_ref()),
        ))
    } else {
        None
    };

    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Opaque,
        inputs,
        outputs,
        memory_input,
        memory_output,
        memory_region,
        attrs,
        &ev,
    )
}

fn set_flow_attributes(
    attributes: &mut IndexMap<String, String>,
    outgoing: &[Arm64ControlFlowEdge],
) {
    let edges = outgoing
        .iter()
        .map(|edge| edge.kind.as_str())
        .collect::<Vec<_>>()
        .join(",");
    attributes.insert("edges".to_string(), edges);
    if outgoing.iter().any(|edge| edge.is_no_return) {
        attributes.insert("noreturn".to_string(), "true".to_string());
    }
}

// ---------------------------------------------------------------------------
// Memory flow (`X64LiftSemantics.MemoryFlow.cs`).
// ---------------------------------------------------------------------------

fn lift_push(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "push");
    let src = instruction.operands.first().cloned();
    let push_bytes = if let Some(src) = src.as_ref() {
        if src.kind == OperandKind::Register {
            if let Some(register) = src.register.as_ref() {
                (register.width / 8).max(1)
            } else {
                infer_mem_bytes(instruction, Some(src), 8)
            }
        } else {
            infer_mem_bytes(instruction, Some(src), 8)
        }
    } else {
        8
    };
    let val = if let Some(src) = src.as_ref() {
        read_source_operand(context, instruction, src, push_bytes * 8, &ev)
    } else {
        context.constant(0, push_bytes * 8, &ev)
    };
    let rsp = gpr64(4);
    let rsp_in = context.read_register(&rsp, &ev);
    let op_id = context.next_operation();
    let rsp_out = context.write_registers(&[rsp], op_id, &ev);
    let mut attrs = attributes(instruction, "push");
    attrs.insert("valueInput".to_string(), "0".to_string());
    attrs.insert("addressInput".to_string(), "1".to_string());
    attrs.insert("base-register".to_string(), "rsp".to_string());
    attrs.insert("displacement".to_string(), (-push_bytes).to_string());
    attrs.insert("size".to_string(), push_bytes.to_string());
    attrs.insert("writeback".to_string(), "true".to_string());
    attrs.insert(
        "writeback-offset".to_string(),
        (-push_bytes).to_string(),
    );
    let mem_in = context.memory();
    let mem_out = context.advance_memory();
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Store,
        vec![val, rsp_in],
        rsp_out,
        Some(mem_in),
        Some(mem_out),
        Some(MemoryRegion::Stack),
        attrs,
        &ev,
    )
}

fn lift_pop(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "pop");
    let dst = instruction.operands.first().cloned();
    let pop_bytes = if let Some(dst) = dst.as_ref() {
        if dst.kind == OperandKind::Memory {
            infer_mem_bytes(instruction, Some(dst), 8)
        } else {
            (dst.register
                .as_ref()
                .map(|register| register.width)
                .unwrap_or(64)
                / 8)
                .max(1)
        }
    } else {
        8
    };
    let rsp_reg = gpr64(4);
    let rsp_in = context.read_register(&rsp_reg, &ev);

    if let Some(dst) = dst.as_ref() {
        if dst.kind == OperandKind::Memory {
            if let Some(dst_mem) = dst.memory.as_ref() {
                let pre_id = context.next_operation();
                let tmp = context.allocate_temp(pop_bytes * 8, pre_id, &ev, "pop.tmp");
                let rsp_out = context.write_registers(&[rsp_reg.clone()], pre_id, &ev);
                let mut pre_attrs = attributes(instruction, "pop");
                pre_attrs.insert("addressInput".to_string(), "0".to_string());
                pre_attrs.insert("base-register".to_string(), "rsp".to_string());
                pre_attrs.insert("displacement".to_string(), "0".to_string());
                pre_attrs.insert("size".to_string(), pop_bytes.to_string());
                pre_attrs.insert("writeback".to_string(), "true".to_string());
                pre_attrs.insert("writeback-offset".to_string(), pop_bytes.to_string());
                pre_attrs.insert("synthetic-micro-op".to_string(), "true".to_string());
                let mem_in = context.memory();
                let mut outputs = vec![tmp];
                outputs.extend(rsp_out);
                let pre_op = make_op(
                    pre_id,
                    instruction.address,
                    0,
                    instruction.mnemonic.as_str(),
                    MachineOpcode::Load,
                    vec![rsp_in],
                    outputs,
                    Some(mem_in),
                    None,
                    Some(MemoryRegion::Stack),
                    pre_attrs,
                    &ev,
                );
                context.emit_pre_operation(pre_op);
                return emit_main_store(
                    context,
                    instruction,
                    dst_mem,
                    tmp,
                    pop_bytes,
                    &ev,
                );
            }
        }
    }

    let dst_reg = dst
        .as_ref()
        .and_then(|operand| operand.register.clone())
        .unwrap_or_else(|| gpr64(0));
    let op_id = context.next_operation();
    let outputs = context.write_registers(&[dst_reg, rsp_reg], op_id, &ev);
    let mut attrs = attributes(instruction, "pop");
    attrs.insert("addressInput".to_string(), "0".to_string());
    attrs.insert("base-register".to_string(), "rsp".to_string());
    attrs.insert("displacement".to_string(), "0".to_string());
    attrs.insert("size".to_string(), pop_bytes.to_string());
    attrs.insert("writeback".to_string(), "true".to_string());
    attrs.insert("writeback-offset".to_string(), pop_bytes.to_string());
    let mem_in = context.memory();
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Load,
        vec![rsp_in],
        outputs,
        Some(mem_in),
        None,
        Some(MemoryRegion::Stack),
        attrs,
        &ev,
    )
}

fn lift_leave(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "leave");
    let rbp_reg = gpr64(5);
    let rsp_reg = gpr64(4);

    // 1) Copy rbp -> rsp
    let copy_id = context.next_operation();
    let rbp_in = context.read_register(&rbp_reg, &ev);
    let rsp_mid = context.write_registers(std::slice::from_ref(&rsp_reg), copy_id, &ev)[0];
    let copy_op = make_op(
        copy_id,
        instruction.address,
        0,
        "mov",
        MachineOpcode::Copy,
        vec![rbp_in],
        vec![rsp_mid],
        None,
        None,
        None,
        synthetic_attrs(),
        &ev,
    );
    context.emit_pre_operation(copy_op);

    // 2) Pop rbp from [rspMid] with +8 writeback
    let pop_id = context.next_operation();
    let outputs = context.write_registers(&[rbp_reg, rsp_reg], pop_id, &ev);
    let mut attrs = attributes(instruction, "leave");
    attrs.insert("addressInput".to_string(), "0".to_string());
    attrs.insert("base-register".to_string(), "rsp".to_string());
    attrs.insert("displacement".to_string(), "0".to_string());
    attrs.insert("size".to_string(), "8".to_string());
    attrs.insert("writeback".to_string(), "true".to_string());
    attrs.insert("writeback-offset".to_string(), "8".to_string());
    let mem_in = context.memory();
    make_op(
        pop_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Load,
        vec![rsp_mid],
        outputs,
        Some(mem_in),
        None,
        Some(MemoryRegion::Stack),
        attrs,
        &ev,
    )
}

fn emit_lea_resize(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    dst: &Register,
    ea_val: ValueId,
    ea_width: i32,
    ev: &EvidenceSet,
) -> MachineOperation {
    if dst.width == ea_width {
        let copy_id = context.next_operation();
        let outputs = context.write_registers(std::slice::from_ref(dst), copy_id, ev);
        return make_op(
            copy_id,
            instruction.address,
            instruction.size,
            instruction.mnemonic.as_str(),
            MachineOpcode::Copy,
            vec![ea_val],
            outputs,
            None,
            None,
            None,
            attributes(instruction, "lea"),
            ev,
        );
    }

    let resize_id = context.next_operation();
    let mut attrs = attributes(instruction, "lea");
    if dst.width > ea_width {
        attrs.insert("source-width".to_string(), ea_width.to_string());
    }
    let outputs = context.write_registers(std::slice::from_ref(dst), resize_id, ev);
    make_op(
        resize_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        if dst.width < ea_width {
            MachineOpcode::Truncate
        } else {
            MachineOpcode::ZeroExtend
        },
        vec![ea_val],
        outputs,
        None,
        None,
        None,
        attrs,
        ev,
    )
}

fn lift_lea(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "lea");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "lea 操作数无效");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "lea 操作数无效");
    };
    let Some(mem) = instruction.operands[1].memory.clone() else {
        return create_opaque(context, instruction, "lea 操作数无效");
    };

    let addr_width = mem
        .base
        .as_ref()
        .map(|register| register.width)
        .or_else(|| mem.index.as_ref().map(|register| register.width))
        .unwrap_or(64);

    // RIP-relative global address.
    let base_is_rip = mem
        .base
        .as_ref()
        .is_some_and(|base| canonical_name(base) == "rip");
    if base_is_rip && mem.index.is_none() {
        let rip_target = resolve_rip_target(instruction, &mem);
        if dst_reg.width == 64 {
            let op_id = context.next_operation();
            let target_const = context.constant(rip_target, 64, &ev);
            let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
            return make_op(
                op_id,
                instruction.address,
                instruction.size,
                instruction.mnemonic.as_str(),
                MachineOpcode::Address,
                vec![target_const],
                outputs,
                None,
                None,
                Some(MemoryRegion::Global),
                attributes(instruction, "address"),
                &ev,
            );
        }

        let rip_pre_id = context.next_operation();
        let rip_tmp = context.allocate_temp(64, rip_pre_id, &ev, "lea.addr");
        let target_const = context.constant(rip_target, 64, &ev);
        let mut pre_attrs: IndexMap<String, String> = IndexMap::new();
        pre_attrs.insert("family".to_string(), "address".to_string());
        pre_attrs.insert("synthetic-micro-op".to_string(), "true".to_string());
        let pre_op = make_op(
            rip_pre_id,
            instruction.address,
            0,
            instruction.mnemonic.as_str(),
            MachineOpcode::Address,
            vec![target_const],
            vec![rip_tmp],
            None,
            None,
            Some(MemoryRegion::Global),
            pre_attrs,
            &ev,
        );
        context.emit_pre_operation(pre_op);
        return emit_lea_resize(context, instruction, &dst_reg, rip_tmp, 64, &ev);
    }

    // Pure `[base + disp]` -> emit Add/Subtract for stack-slot inference.
    if let Some(base) = mem.base.as_ref() {
        if mem.index.is_none() {
            let base_val = context.read_register(base, &ev);
            if mem.displacement == 0 {
                return emit_lea_resize(
                    context,
                    instruction,
                    &dst_reg,
                    base_val,
                    addr_width,
                    &ev,
                );
            }

            let is_neg = mem.displacement < 0;
            let abs_disp = if is_neg {
                mem.displacement.unsigned_abs()
            } else {
                mem.displacement as u64
            };
            let disp_const = context.constant(abs_disp, addr_width, &ev);
            let opcode = if is_neg {
                MachineOpcode::Subtract
            } else {
                MachineOpcode::Add
            };
            if dst_reg.width == addr_width {
                let op_id = context.next_operation();
                let outputs =
                    context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
                return make_op(
                    op_id,
                    instruction.address,
                    instruction.size,
                    instruction.mnemonic.as_str(),
                    opcode,
                    vec![base_val, disp_const],
                    outputs,
                    None,
                    None,
                    None,
                    attributes(instruction, "lea"),
                    &ev,
                );
            }

            let ea_op_id = context.next_operation();
            let ea_temp = context.allocate_temp(addr_width, ea_op_id, &ev, "lea.ea");
            let pre_op = make_op(
                ea_op_id,
                instruction.address,
                0,
                instruction.mnemonic.as_str(),
                opcode,
                vec![base_val, disp_const],
                vec![ea_temp],
                None,
                None,
                None,
                synthetic_attrs(),
                &ev,
            );
            context.emit_pre_operation(pre_op);
            return emit_lea_resize(
                context,
                instruction,
                &dst_reg,
                ea_temp,
                addr_width,
                &ev,
            );
        }
    }

    // `[base + index*scale + disp]` or `[index*scale + disp]`.
    let mut cur: Option<ValueId> = if let Some(base) = mem.base.as_ref() {
        Some(context.read_register(base, &ev))
    } else {
        None
    };
    if let Some(index) = mem.index.as_ref() {
        let mut idx_val = context.read_register(index, &ev);
        if mem.shift > 0 {
            let sh_id = context.next_operation();
            let shifted = context.allocate_temp(addr_width, sh_id, &ev, "lea.scale");
            let shift_const = context.constant(mem.shift as u64, addr_width, &ev);
            let pre_op = make_op(
                sh_id,
                instruction.address,
                0,
                instruction.mnemonic.as_str(),
                MachineOpcode::ShiftLeft,
                vec![idx_val, shift_const],
                vec![shifted],
                None,
                None,
                None,
                synthetic_attrs(),
                &ev,
            );
            context.emit_pre_operation(pre_op);
            idx_val = shifted;
        }

        if let Some(b_val) = cur {
            if mem.displacement == 0 {
                if dst_reg.width == addr_width {
                    let add_id = context.next_operation();
                    let outputs =
                        context.write_registers(std::slice::from_ref(&dst_reg), add_id, &ev);
                    return make_op(
                        add_id,
                        instruction.address,
                        instruction.size,
                        instruction.mnemonic.as_str(),
                        MachineOpcode::Add,
                        vec![b_val, idx_val],
                        outputs,
                        None,
                        None,
                        None,
                        attributes(instruction, "lea"),
                        &ev,
                    );
                }

                let ea_add_id = context.next_operation();
                let ea_add_tmp = context.allocate_temp(addr_width, ea_add_id, &ev, "lea.ea");
                let pre_op = make_op(
                    ea_add_id,
                    instruction.address,
                    0,
                    instruction.mnemonic.as_str(),
                    MachineOpcode::Add,
                    vec![b_val, idx_val],
                    vec![ea_add_tmp],
                    None,
                    None,
                    None,
                    synthetic_attrs(),
                    &ev,
                );
                context.emit_pre_operation(pre_op);
                return emit_lea_resize(
                    context,
                    instruction,
                    &dst_reg,
                    ea_add_tmp,
                    addr_width,
                    &ev,
                );
            }

            let pre_add_id = context.next_operation();
            let sum = context.allocate_temp(addr_width, pre_add_id, &ev, "lea.sum");
            let pre_op = make_op(
                pre_add_id,
                instruction.address,
                0,
                instruction.mnemonic.as_str(),
                MachineOpcode::Add,
                vec![b_val, idx_val],
                vec![sum],
                None,
                None,
                None,
                synthetic_attrs(),
                &ev,
            );
            context.emit_pre_operation(pre_op);
            cur = Some(sum);
        } else {
            cur = Some(idx_val);
        }
    }

    let Some(cur_val) = cur else {
        let abs_const = context.constant(
            mem.displacement as u64,
            addr_width,
            &ev,
        );
        if dst_reg.width == addr_width {
            let final_id = context.next_operation();
            let outputs = context.write_registers(std::slice::from_ref(&dst_reg), final_id, &ev);
            return make_op(
                final_id,
                instruction.address,
                instruction.size,
                instruction.mnemonic.as_str(),
                MachineOpcode::Address,
                vec![abs_const],
                outputs,
                None,
                None,
                Some(MemoryRegion::Global),
                attributes(instruction, "lea"),
                &ev,
            );
        }

        let abs_pre_id = context.next_operation();
        let abs_tmp = context.allocate_temp(addr_width, abs_pre_id, &ev, "lea.addr");
        let pre_op = make_op(
            abs_pre_id,
            instruction.address,
            0,
            instruction.mnemonic.as_str(),
            MachineOpcode::Address,
            vec![abs_const],
            vec![abs_tmp],
            None,
            None,
            Some(MemoryRegion::Global),
            synthetic_attrs(),
            &ev,
        );
        context.emit_pre_operation(pre_op);
        return emit_lea_resize(context, instruction, &dst_reg, abs_tmp, addr_width, &ev);
    };

    if mem.displacement == 0 {
        return emit_lea_resize(
            context,
            instruction,
            &dst_reg,
            cur_val,
            addr_width,
            &ev,
        );
    }

    let disp_neg = mem.displacement < 0;
    let disp_val = if disp_neg {
        mem.displacement.unsigned_abs()
    } else {
        mem.displacement as u64
    };
    let final_disp_const = context.constant(disp_val, addr_width, &ev);
    let opcode = if disp_neg {
        MachineOpcode::Subtract
    } else {
        MachineOpcode::Add
    };
    if dst_reg.width == addr_width {
        let final_id = context.next_operation();
        let outputs = context.write_registers(std::slice::from_ref(&dst_reg), final_id, &ev);
        return make_op(
            final_id,
            instruction.address,
            instruction.size,
            instruction.mnemonic.as_str(),
            opcode,
            vec![cur_val, final_disp_const],
            outputs,
            None,
            None,
            None,
            attributes(instruction, "lea"),
            &ev,
        );
    }

    let pre_final_id = context.next_operation();
    let ea_final_tmp = context.allocate_temp(addr_width, pre_final_id, &ev, "lea.ea");
    let pre_op = make_op(
        pre_final_id,
        instruction.address,
        0,
        instruction.mnemonic.as_str(),
        opcode,
        vec![cur_val, final_disp_const],
        vec![ea_final_tmp],
        None,
        None,
        None,
        synthetic_attrs(),
        &ev,
    );
    context.emit_pre_operation(pre_op);
    emit_lea_resize(
        context,
        instruction,
        &dst_reg,
        ea_final_tmp,
        addr_width,
        &ev,
    )
}

fn lift_mov(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "move");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "mov 操作数不足");
    }

    let dst_op = &instruction.operands[0];
    let src_op = &instruction.operands[1];
    let width = infer_operand_width_bits(instruction, Some(dst_op), Some(src_op));
    let mem_bytes = infer_mem_bytes(
        instruction,
        Some(if dst_op.kind == OperandKind::Memory {
            dst_op
        } else {
            src_op
        }),
        width / 8,
    );

    if dst_op.kind == OperandKind::Memory {
        if let Some(dst_mem) = dst_op.memory.as_ref() {
            let val = read_source_operand(context, instruction, src_op, mem_bytes * 8, &ev);
            return emit_main_store(context, instruction, dst_mem, val, mem_bytes, &ev);
        }
    }

    let Some(dst_reg) = dst_op.register.clone() else {
        return create_opaque(context, instruction, "mov 目的无效");
    };

    if src_op.kind == OperandKind::Memory {
        if let Some(src_mem) = src_op.memory.as_ref() {
            let op_id = context.next_operation();
            let mut attrs = build_memory_attrs(instruction, src_mem, mem_bytes, true, "load");
            let inputs =
                read_memory_address_inputs(context, instruction, src_mem, &mut attrs, &ev, 0);
            let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
            let mem_in = context.memory();
            return make_op(
                op_id,
                instruction.address,
                instruction.size,
                instruction.mnemonic.as_str(),
                MachineOpcode::Load,
                inputs,
                outputs,
                Some(mem_in),
                None,
                Some(X64LiftContext::get_memory_region(Some(src_mem))),
                attrs,
                &ev,
            );
        }
    }

    let copy_id = context.next_operation();
    let src_val = read_source_operand(context, instruction, src_op, dst_reg.width, &ev);
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), copy_id, &ev);
    make_op(
        copy_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Copy,
        vec![src_val],
        outputs,
        None,
        None,
        None,
        attributes(instruction, "move"),
        &ev,
    )
}

fn read_source_operand(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    operand: &Operand,
    width_bits: i32,
    ev: &EvidenceSet,
) -> ValueId {
    match operand.kind {
        OperandKind::Register => {
            if let Some(register) = operand.register.as_ref() {
                context.read_register(register, ev)
            } else {
                context.constant(0, width_bits, ev)
            }
        }
        OperandKind::Immediate => {
            if let Some(immediate) = operand.immediate {
                context.constant(immediate as u64, width_bits, ev)
            } else {
                context.constant(0, width_bits, ev)
            }
        }
        OperandKind::Memory => {
            if let Some(memory) = operand.memory.as_ref() {
                let bytes =
                    infer_mem_bytes(instruction, Some(operand), (width_bits / 8).max(1));
                emit_pre_load(context, instruction, memory, bytes, ev)
            } else {
                context.constant(0, width_bits, ev)
            }
        }
        _ => context.constant(0, width_bits, ev),
    }
}

fn emit_pre_load(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mem: &MemoryOperand,
    size_bytes: i32,
    ev: &EvidenceSet,
) -> ValueId {
    let op_id = context.next_operation();
    let mut attrs = build_memory_attrs(instruction, mem, size_bytes, true, "load");
    attrs.insert("synthetic-micro-op".to_string(), "true".to_string());
    let inputs = read_memory_address_inputs(context, instruction, mem, &mut attrs, ev, 0);
    let width_bits = (size_bytes * 8).max(8);
    let temp = context.allocate_temp(width_bits, op_id, ev, "mem.load");
    let mem_in = context.memory();
    let pre_op = make_op(
        op_id,
        instruction.address,
        0,
        instruction.mnemonic.as_str(),
        MachineOpcode::Load,
        inputs,
        vec![temp],
        Some(mem_in),
        None,
        Some(X64LiftContext::get_memory_region(Some(mem))),
        attrs,
        ev,
    );
    context.emit_pre_operation(pre_op);
    temp
}

fn emit_main_store(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mem: &MemoryOperand,
    value_to_store: ValueId,
    size_bytes: i32,
    ev: &EvidenceSet,
) -> MachineOperation {
    let op_id = context.next_operation();
    let mut attrs = build_memory_attrs(instruction, mem, size_bytes, false, "store");
    attrs.insert("valueInput".to_string(), "0".to_string());
    let mut inputs: Vec<ValueId> = vec![value_to_store];
    let addr_inputs =
        read_memory_address_inputs(context, instruction, mem, &mut attrs, ev, 1);
    inputs.extend(addr_inputs);
    let mem_in = context.memory();
    let mem_out = context.advance_memory();
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Store,
        inputs,
        vec![],
        Some(mem_in),
        Some(mem_out),
        Some(X64LiftContext::get_memory_region(Some(mem))),
        attrs,
        ev,
    )
}

fn build_memory_attrs(
    instruction: &DecodedInstruction,
    mem: &MemoryOperand,
    size_bytes: i32,
    is_load: bool,
    family: &str,
) -> IndexMap<String, String> {
    let _ = mem;
    let mut attrs = attributes(instruction, family);
    attrs.insert("size".to_string(), size_bytes.to_string());
    if !is_load {
        attrs.insert("valueInput".to_string(), "0".to_string());
    }
    attrs
}

fn read_memory_address_inputs(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mem: &MemoryOperand,
    attrs: &mut IndexMap<String, String>,
    ev: &EvidenceSet,
    address_input_start: i32,
) -> Vec<ValueId> {
    let mut inputs: Vec<ValueId> = Vec::new();
    attrs.insert(
        "addressInput".to_string(),
        address_input_start.to_string(),
    );

    if mem
        .base
        .as_ref()
        .is_some_and(|base| canonical_name(base) == "rip")
    {
        let rip_target = resolve_rip_target(instruction, mem);
        inputs.push(context.constant(rip_target, 64, ev));
        attrs.insert("displacement".to_string(), "0".to_string());
        attrs.insert("rip-relative".to_string(), "true".to_string());
        return inputs;
    }

    if let Some(base) = mem.base.as_ref() {
        inputs.push(context.read_register(base, ev));
        attrs.insert("base-register".to_string(), canonical_name(base));
    } else {
        inputs.push(context.constant(0, 64, ev));
    }

    if let Some(index) = mem.index.as_ref() {
        attrs.insert(
            "indexInput".to_string(),
            (address_input_start + inputs.len() as i32).to_string(),
        );
        attrs.insert("index-shift".to_string(), mem.shift.to_string());
        inputs.push(context.read_register(index, ev));
    }

    attrs.insert(
        "displacement".to_string(),
        mem.displacement.to_string(),
    );
    inputs
}

fn resolve_rip_target(instruction: &DecodedInstruction, mem: &MemoryOperand) -> u64 {
    if let Some(facts) = instruction.facts.as_ref() {
        if let Some(hex) = facts.get("rip-target") {
            if let Some(rest) = hex
                .strip_prefix("0x")
                .or_else(|| hex.strip_prefix("0X"))
            {
                if let Ok(parsed) = u64::from_str_radix(rest, 16) {
                    return parsed;
                }
            }
        }
    }

    (instruction.next_address() as i64)
        .wrapping_add(mem.displacement) as u64
}

// ---------------------------------------------------------------------------
// Integer / scalar semantics (`X64LiftSemantics.cs`).
// ---------------------------------------------------------------------------

fn lift_extend_move(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    signed: bool,
) -> MachineOperation {
    let family = if signed { "sign-extend" } else { "zero-extend" };
    let ev = X64LiftContext::evidence_for(instruction, family);
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "扩展传送操作数不足");
    }
    let Some(dst) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "扩展传送操作数不足");
    };

    let src_op = &instruction.operands[1];
    let src_width_bits = if src_op.kind == OperandKind::Register {
        if let Some(register) = src_op.register.as_ref() {
            register.width
        } else {
            infer_mem_bytes(instruction, Some(src_op), dst.width / 8) * 8
        }
    } else {
        infer_mem_bytes(instruction, Some(src_op), dst.width / 8) * 8
    };
    let src_val = read_source_operand(context, instruction, src_op, src_width_bits, &ev);
    let op_id = context.next_operation();
    let mut attrs = attributes(instruction, family);
    attrs.insert(
        "source-width".to_string(),
        src_width_bits.to_string(),
    );
    let opcode = if src_width_bits == dst.width {
        MachineOpcode::Copy
    } else if src_width_bits > dst.width {
        MachineOpcode::Truncate
    } else if signed {
        MachineOpcode::SignExtend
    } else {
        MachineOpcode::ZeroExtend
    };
    let outputs = context.write_registers(std::slice::from_ref(&dst), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        opcode,
        vec![src_val],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_xchg(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "xchg");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "xchg 内存交换");
    }
    let (Some(r0), Some(r1)) = (
        instruction.operands[0].register.clone(),
        instruction.operands[1].register.clone(),
    ) else {
        return create_opaque(context, instruction, "xchg 内存交换");
    };

    let v0 = context.read_register(&r0, &ev);
    let v1 = context.read_register(&r1, &ev);
    if r0.name.eq_ignore_ascii_case(&r1.name) {
        return create_simple(context, instruction, MachineOpcode::Nop, "xchg");
    }

    let tmp_id = context.next_operation();
    let tmp0 = context.allocate_temp(r0.width, tmp_id, &ev, "xchg.tmp");
    let tmp_op = make_op(
        tmp_id,
        instruction.address,
        0,
        instruction.mnemonic.as_str(),
        MachineOpcode::Copy,
        vec![v0],
        vec![tmp0],
        None,
        None,
        None,
        synthetic_attrs(),
        &ev,
    );
    context.emit_pre_operation(tmp_op);

    let pre_id = context.next_operation();
    let r0_outputs = context.write_registers(std::slice::from_ref(&r0), pre_id, &ev);
    let pre_op = make_op(
        pre_id,
        instruction.address,
        0,
        instruction.mnemonic.as_str(),
        MachineOpcode::Copy,
        vec![v1],
        r0_outputs,
        None,
        None,
        None,
        synthetic_attrs(),
        &ev,
    );
    context.emit_pre_operation(pre_op);

    let op_id = context.next_operation();
    let r1_outputs = context.write_registers(std::slice::from_ref(&r1), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Copy,
        vec![tmp0],
        r1_outputs,
        None,
        None,
        None,
        attributes(instruction, "xchg"),
        &ev,
    )
}

fn lift_sign_extend_acc(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "sign-extend");
    let op_id = context.next_operation();
    let (src_reg, dst_reg, src_bits) = match mnem {
        "cbw" => (gpr(0, 8, false), gpr(0, 16, false), 8),
        "cwde" => (gpr(0, 16, false), gpr(0, 32, false), 16),
        _ => (gpr(0, 32, false), gpr(0, 64, true), 32),
    };
    let mut attrs = attributes(instruction, "sign-extend");
    attrs.insert("source-width".to_string(), src_bits.to_string());
    let src_val = context.read_register(&src_reg, &ev);
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::SignExtend,
        vec![src_val],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_sign_split_acc(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "sign-split");
    let op_id = context.next_operation();
    let width = if mnem == "cqo" {
        64
    } else if mnem == "cwd" {
        16
    } else {
        32
    };
    let src_reg = gpr(0, width, true);
    let dst_reg = gpr(2, width, true);
    let src_val = context.read_register(&src_reg, &ev);
    let shift_const = context.constant((width - 1) as u64, width, &ev);
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::ArithmeticShiftRight,
        vec![src_val, shift_const],
        outputs,
        None,
        None,
        None,
        attributes(instruction, "sign-split"),
        &ev,
    )
}

fn lift_binary_alu(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "alu");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "ALU 操作数不足");
    }

    let dst_op = instruction.operands[0].clone();
    let src_op = instruction.operands[1].clone();
    let width = infer_operand_width_bits(instruction, Some(&dst_op), Some(&src_op));
    let opcode = match mnem {
        "add" => MachineOpcode::Add,
        "sub" => MachineOpcode::Subtract,
        "and" => MachineOpcode::And,
        "or" => MachineOpcode::Or,
        _ => MachineOpcode::Xor,
    };

    // Self-xor zeroing idiom (`xor eax, eax`, `xor rdi, rdi` when width >= 32).
    if mnem == "xor" && width >= 32 && dst_op.kind == OperandKind::Register
        && src_op.kind == OperandKind::Register
    {
        if let (Some(xr0), Some(xr1)) = (
            dst_op.register.as_ref(),
            src_op.register.as_ref(),
        ) {
            if canonical_name(xr0).eq_ignore_ascii_case(&canonical_name(xr1)) {
                let zero_op_id = context.next_operation();
                let zero_outs =
                    context.write_registers(std::slice::from_ref(xr0), zero_op_id, &ev);
                let zero_for_flag = context.constant(0, width, &ev);
                emit_flag_update(
                    context,
                    instruction,
                    zero_outs[0],
                    zero_for_flag,
                    width,
                    &ev,
                );
                let zero_for_input = context.constant(0, width, &ev);
                return make_op(
                    zero_op_id,
                    instruction.address,
                    instruction.size,
                    instruction.mnemonic.as_str(),
                    MachineOpcode::Copy,
                    vec![zero_for_input],
                    zero_outs,
                    None,
                    None,
                    None,
                    attributes(instruction, "zero-idiom"),
                    &ev,
                );
            }
        }
    }

    if dst_op.kind == OperandKind::Memory {
        if let Some(mem) = dst_op.memory.as_ref() {
            let loaded = emit_pre_load(context, instruction, mem, width / 8, &ev);
            let rhs = read_source_operand(context, instruction, &src_op, width, &ev);
            let alu_id = context.next_operation();
            let res = context.allocate_temp(width, alu_id, &ev, "rmw.alu");
            let alu_op = make_op(
                alu_id,
                instruction.address,
                0,
                instruction.mnemonic.as_str(),
                opcode,
                vec![loaded, rhs],
                vec![res],
                None,
                None,
                None,
                synthetic_attrs(),
                &ev,
            );
            context.emit_pre_operation(alu_op);
            let zero = context.constant(0, width, &ev);
            emit_flag_update(context, instruction, res, zero, width, &ev);
            return emit_main_store(context, instruction, mem, res, width / 8, &ev);
        }
    }

    let Some(dst_reg) = dst_op.register.clone() else {
        return create_opaque(context, instruction, "ALU 目的操作数无效");
    };

    let lhs = context.read_register(&dst_reg, &ev);
    let rhs_val = read_source_operand(context, instruction, &src_op, width, &ev);
    if opcode == MachineOpcode::Subtract {
        let lhs_tmp_id = context.next_operation();
        let lhs_tmp = context.allocate_temp(width, lhs_tmp_id, &ev, "sub.lhs");
        let copy_op = make_op(
            lhs_tmp_id,
            instruction.address,
            0,
            instruction.mnemonic.as_str(),
            MachineOpcode::Copy,
            vec![lhs],
            vec![lhs_tmp],
            None,
            None,
            None,
            synthetic_attrs(),
            &ev,
        );
        context.emit_pre_operation(copy_op);
        let same_register = src_op.kind == OperandKind::Register
            && src_op.register.as_ref().is_some_and(|register| {
                canonical_name(register).eq_ignore_ascii_case(&canonical_name(&dst_reg))
                    && register.element_index == dst_reg.element_index
            });
        let cmp_rhs = if same_register { lhs_tmp } else { rhs_val };
        let sub_op_id = context.next_operation();
        let sub_outs = context.write_registers(std::slice::from_ref(&dst_reg), sub_op_id, &ev);
        emit_flag_update(context, instruction, lhs_tmp, cmp_rhs, width, &ev);
        return make_op(
            sub_op_id,
            instruction.address,
            instruction.size,
            instruction.mnemonic.as_str(),
            opcode,
            vec![lhs, rhs_val],
            sub_outs,
            None,
            None,
            None,
            attributes(instruction, "alu"),
            &ev,
        );
    }

    let op_id = context.next_operation();
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    let zero = context.constant(0, width, &ev);
    emit_flag_update(context, instruction, outputs[0], zero, width, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        opcode,
        vec![lhs, rhs_val],
        outputs,
        None,
        None,
        None,
        attributes(instruction, "alu"),
        &ev,
    )
}

fn lift_carry_binary(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "carry-arithmetic");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "带进位算术未支持内存目的");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "带进位算术未支持内存目的");
    };

    let width = dst_reg.width;
    let op_id = context.next_operation();
    let lhs = context.read_register(&dst_reg, &ev);
    let rhs = read_source_operand(context, instruction, &instruction.operands[1], width, &ev);
    let flags = context.read_flags(&ev);
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    let cmp_id = context.next_operation();
    let zero = context.constant(0, width, &ev);
    let flag_out = context.write_flags(cmp_id, &ev);
    let mut cmp_attrs: IndexMap<String, String> = IndexMap::new();
    cmp_attrs.insert("compare-kind".to_string(), "cmp".to_string());
    cmp_attrs.insert("compare-width".to_string(), width.to_string());
    cmp_attrs.insert("synthetic-micro-op".to_string(), "true".to_string());
    let cmp_op = make_op(
        cmp_id,
        instruction.address,
        0,
        instruction.mnemonic.as_str(),
        MachineOpcode::Compare,
        vec![outputs[0], zero],
        vec![flag_out],
        None,
        None,
        None,
        cmp_attrs,
        &ev,
    );
    context.emit_post_operation(cmp_op);

    let mut attrs = attributes(instruction, "carry-arithmetic");
    attrs.insert("memory.effects".to_string(), "none".to_string());
    attrs.insert("reads-flags".to_string(), "true".to_string());
    attrs.insert("carry-op".to_string(), mnem.to_string());
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Opaque,
        vec![lhs, rhs, flags],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_inc_dec(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    is_inc: bool,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, if is_inc { "inc" } else { "dec" });
    if instruction.operands.is_empty() {
        return create_opaque(context, instruction, "inc/dec 缺少操作数");
    }

    let dst_op = instruction.operands[0].clone();
    let width = infer_operand_width_bits(instruction, Some(&dst_op), None);
    let opcode = if is_inc {
        MachineOpcode::Add
    } else {
        MachineOpcode::Subtract
    };
    let one = context.constant(1, width, &ev);

    if dst_op.kind == OperandKind::Memory {
        if let Some(mem) = dst_op.memory.as_ref() {
            let loaded = emit_pre_load(context, instruction, mem, width / 8, &ev);
            let alu_id = context.next_operation();
            let res = context.allocate_temp(width, alu_id, &ev, "rmw.incdec");
            let alu_op = make_op(
                alu_id,
                instruction.address,
                0,
                instruction.mnemonic.as_str(),
                opcode,
                vec![loaded, one],
                vec![res],
                None,
                None,
                None,
                synthetic_attrs(),
                &ev,
            );
            context.emit_pre_operation(alu_op);
            let zero = context.constant(0, width, &ev);
            emit_flag_update(context, instruction, res, zero, width, &ev);
            return emit_main_store(context, instruction, mem, res, width / 8, &ev);
        }
    }

    let Some(dst_reg) = dst_op.register.clone() else {
        return create_opaque(context, instruction, "inc/dec 目的无效");
    };

    let lhs = context.read_register(&dst_reg, &ev);
    let op_id = context.next_operation();
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    let zero = context.constant(0, width, &ev);
    emit_flag_update(context, instruction, outputs[0], zero, width, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        opcode,
        vec![lhs, one],
        outputs,
        None,
        None,
        None,
        attributes(instruction, if is_inc { "inc" } else { "dec" }),
        &ev,
    )
}

fn lift_unary(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    is_neg: bool,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, if is_neg { "negate" } else { "not" });
    if instruction.operands.is_empty() {
        return create_opaque(context, instruction, "一元算术操作数无效");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "一元算术操作数无效");
    };

    let width = dst_reg.width;
    let op_id = context.next_operation();
    let src = context.read_register(&dst_reg, &ev);
    let zero = context.constant(0, width, &ev);
    let mut attrs = attributes(instruction, if is_neg { "negate" } else { "not" });
    if !is_neg {
        attrs.insert("invert-rhs".to_string(), "true".to_string());
    }

    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    if is_neg {
        emit_flag_update(context, instruction, outputs[0], zero, width, &ev);
    }

    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        if is_neg {
            MachineOpcode::Subtract
        } else {
            MachineOpcode::Or
        },
        vec![zero, src],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_shift_rotate(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, mnem);
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "移位目的操作数无效");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "移位目的操作数无效");
    };

    let width = dst_reg.width;
    let is_rotate = mnem == "ror";
    let opcode = match mnem {
        "shl" => MachineOpcode::ShiftLeft,
        "shr" => MachineOpcode::LogicalShiftRight,
        "sar" => MachineOpcode::ArithmeticShiftRight,
        _ => MachineOpcode::Opaque,
    };
    let lhs = context.read_register(&dst_reg, &ev);
    let rhs = read_source_operand(context, instruction, &instruction.operands[1], width, &ev);
    let op_id = context.next_operation();
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    let zero = context.constant(0, width, &ev);
    emit_flag_update(context, instruction, outputs[0], zero, width, &ev);
    let mut attrs = attributes(instruction, mnem);
    if is_rotate {
        // Rust `MachineOpcode` has no RotateRight variant; keep the semantic
        // fact on the pure opaque op instead of emitting a spurious warning.
        attrs.insert("memory.effects".to_string(), "none".to_string());
        attrs.insert("rotate-right".to_string(), "true".to_string());
    }
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        opcode,
        vec![lhs, rhs],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_imul(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "imul");
    let mut attrs = attributes(instruction, "imul");
    attrs.insert("signedness".to_string(), "signed".to_string());
    if instruction.operands.len() == 1 {
        return create_opaque(context, instruction, "单操作数 imul");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "imul 目的操作数无效");
    };

    let width = dst_reg.width;
    let (lhs, rhs) = if instruction.operands.len() >= 3 {
        let lhs = read_source_operand(context, instruction, &instruction.operands[1], width, &ev);
        let rhs = read_source_operand(context, instruction, &instruction.operands[2], width, &ev);
        (lhs, rhs)
    } else {
        let lhs = context.read_register(&dst_reg, &ev);
        let rhs = read_source_operand(context, instruction, &instruction.operands[1], width, &ev);
        (lhs, rhs)
    };

    let op_id = context.next_operation();
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Multiply,
        vec![lhs, rhs],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_mul1_op(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    create_opaque(context, instruction, "单操作数无符号 mul")
}

fn lift_div(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    signed: bool,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(
        instruction,
        if signed {
            "signed-divide"
        } else {
            "unsigned-divide"
        },
    );
    if instruction.operands.is_empty() {
        return create_opaque(context, instruction, "div 缺少除数");
    }

    let width = infer_operand_width_bits(instruction, Some(&instruction.operands[0]), None);
    if width < 16 {
        return create_opaque(context, instruction, "8 位 div");
    }

    let rax = gpr(0, width, true);
    let rdx = gpr(2, width, true);
    let dividend = context.read_register(&rax, &ev);
    let _ = context.read_register(&rdx, &ev);
    let divisor = read_source_operand(context, instruction, &instruction.operands[0], width, &ev);

    // Pre-op computes remainder into a register-less temp BEFORE rax/rdx are
    // overwritten.
    let rem_op_id = context.next_operation();
    let rem_temp = context.allocate_temp(width, rem_op_id, &ev, "div.rem");
    let mut rem_attrs: IndexMap<String, String> = IndexMap::new();
    rem_attrs.insert(
        "family".to_string(),
        (if signed {
            "signed-remainder"
        } else {
            "unsigned-remainder"
        })
        .to_string(),
    );
    rem_attrs.insert(
        "mnemonic".to_string(),
        (if signed { "idiv.rem" } else { "div.rem" }).to_string(),
    );
    rem_attrs.insert(
        "signedness".to_string(),
        (if signed { "signed" } else { "unsigned" }).to_string(),
    );
    rem_attrs.insert("memory.effects".to_string(), "none".to_string());
    rem_attrs.insert("synthetic-micro-op".to_string(), "true".to_string());
    let rem_op = make_op(
        rem_op_id,
        instruction.address,
        0,
        if signed { "idiv.rem" } else { "div.rem" },
        MachineOpcode::Opaque,
        vec![dividend, divisor],
        vec![rem_temp],
        None,
        None,
        None,
        rem_attrs,
        &ev,
    );
    context.emit_pre_operation(rem_op);

    let op_id = context.next_operation();
    let quot_out = context.write_registers(std::slice::from_ref(&rax), op_id, &ev);

    let copy_id = context.next_operation();
    let rdx_outputs = context.write_registers(std::slice::from_ref(&rdx), copy_id, &ev);
    let copy_op = make_op(
        copy_id,
        instruction.address,
        0,
        instruction.mnemonic.as_str(),
        MachineOpcode::Copy,
        vec![rem_temp],
        rdx_outputs,
        None,
        None,
        None,
        synthetic_attrs(),
        &ev,
    );
    context.emit_post_operation(copy_op);

    let mut attrs = attributes(
        instruction,
        if signed {
            "signed-divide"
        } else {
            "unsigned-divide"
        },
    );
    attrs.insert(
        "signedness".to_string(),
        (if signed { "signed" } else { "unsigned" }).to_string(),
    );
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        if signed {
            MachineOpcode::SignedDivide
        } else {
            MachineOpcode::UnsignedDivide
        },
        vec![dividend, divisor],
        quot_out,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_compare(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    is_test: bool,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "integer-compare");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "比较指令操作数不足");
    }

    let width = infer_operand_width_bits(
        instruction,
        Some(&instruction.operands[0]),
        Some(&instruction.operands[1]),
    );
    let lhs = read_source_operand(context, instruction, &instruction.operands[0], width, &ev);
    let rhs = read_source_operand(context, instruction, &instruction.operands[1], width, &ev);
    let op_id = context.next_operation();
    let mut attrs = attributes(instruction, "integer-compare");
    attrs.insert(
        "compare-kind".to_string(),
        (if is_test { "test" } else { "cmp" }).to_string(),
    );
    attrs.insert("compare-width".to_string(), width.to_string());
    if is_test {
        attrs.insert("comparison-operation".to_string(), "and".to_string());
    }
    let flag_out = context.write_flags(op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Compare,
        vec![lhs, rhs],
        vec![flag_out],
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_setcc(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "condition-set");
    if instruction.operands.is_empty() {
        return create_opaque(context, instruction, "setcc 缺少目的");
    }

    let dst_op = instruction.operands[0].clone();
    let flags = context.read_flags(&ev);
    let one = context.constant(1, 8, &ev);
    let zero = context.constant(0, 8, &ev);
    let mut attrs = attributes(instruction, "condition-set");
    attrs.insert("true-value".to_string(), "0x1".to_string());
    attrs.insert("false-value".to_string(), "0x0".to_string());

    if dst_op.kind == OperandKind::Memory {
        if let Some(mem) = dst_op.memory.as_ref() {
            let sel_id = context.next_operation();
            let tmp = context.allocate_temp(8, sel_id, &ev, "setcc.tmp");
            let sel_op = make_op(
                sel_id,
                instruction.address,
                0,
                instruction.mnemonic.as_str(),
                MachineOpcode::Select,
                vec![flags, one, zero],
                vec![tmp],
                None,
                None,
                None,
                attrs.clone(),
                &ev,
            );
            context.emit_pre_operation(sel_op);
            return emit_main_store(context, instruction, mem, tmp, 1, &ev);
        }
    }

    let Some(dst_reg) = dst_op.register.clone() else {
        return create_opaque(context, instruction, "setcc 目的无效");
    };

    let op_id = context.next_operation();
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Select,
        vec![flags, one, zero],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_cmovcc(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "conditional-select");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "cmovcc 操作数无效");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "cmovcc 操作数无效");
    };

    let width = dst_reg.width;
    let flags = context.read_flags(&ev);
    let true_val = read_source_operand(context, instruction, &instruction.operands[1], width, &ev);
    let false_val = context.read_register(&dst_reg, &ev);
    let op_id = context.next_operation();
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Select,
        vec![flags, true_val, false_val],
        outputs,
        None,
        None,
        None,
        attributes(instruction, "conditional-select"),
        &ev,
    )
}

fn lift_float_move(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "float-move");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "浮点传送操作数不足");
    }

    let fp_width = if mnem.ends_with("sd") || mnem.ends_with("pd") {
        64
    } else if mnem.ends_with("ss") || mnem.ends_with("ps") {
        32
    } else {
        128
    };
    let mem_bytes = infer_mem_bytes(instruction, None, fp_width / 8);
    let dst_op = &instruction.operands[0];
    let src_op = instruction.operands.last().unwrap();

    if dst_op.kind == OperandKind::Memory {
        if let Some(dst_mem) = dst_op.memory.as_ref() {
            let src_val = read_source_operand(context, instruction, src_op, mem_bytes * 8, &ev);
            return emit_main_store(context, instruction, dst_mem, src_val, mem_bytes, &ev);
        }
    }

    let Some(dst_reg) = dst_op.register.clone() else {
        return create_opaque(context, instruction, "浮点传送目的无效");
    };

    if src_op.kind == OperandKind::Memory {
        if let Some(src_mem) = src_op.memory.as_ref() {
            let ld_id = context.next_operation();
            let mut attrs = build_memory_attrs(instruction, src_mem, mem_bytes, true, "load");
            attrs.insert(
                "fp-source-width".to_string(),
                (mem_bytes * 8).to_string(),
            );
            let inputs =
                read_memory_address_inputs(context, instruction, src_mem, &mut attrs, &ev, 0);
            let outputs = context.write_registers(std::slice::from_ref(&dst_reg), ld_id, &ev);
            let mem_in = context.memory();
            return make_op(
                ld_id,
                instruction.address,
                instruction.size,
                instruction.mnemonic.as_str(),
                MachineOpcode::Load,
                inputs,
                outputs,
                Some(mem_in),
                None,
                Some(X64LiftContext::get_memory_region(Some(src_mem))),
                attrs,
                &ev,
            );
        }
    }

    let copy_id = context.next_operation();
    let mut copy_attrs = attributes(instruction, "float-move");
    if fp_width == 32 || fp_width == 64 {
        copy_attrs.insert("fp-source-width".to_string(), fp_width.to_string());
    }
    let src_val = read_source_operand(context, instruction, src_op, dst_reg.width, &ev);
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), copy_id, &ev);
    make_op(
        copy_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Copy,
        vec![src_val],
        outputs,
        None,
        None,
        None,
        copy_attrs,
        &ev,
    )
}

fn lift_mov_d_or_q(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "bitcast");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "movd/movq 操作数不足");
    }

    let bytes = if mnem == "movq" { 8 } else { 4 };
    let dst_op = &instruction.operands[0];
    let src_op = &instruction.operands[1];

    if let (Some(dst_reg), Some(src_reg)) = (
        dst_op.register.as_ref(),
        src_op.register.as_ref(),
    ) {
        if dst_reg.class != src_reg.class {
            let op_id = context.next_operation();
            let mut attrs = attributes(instruction, "bitcast");
            let is_int_to_float = dst_reg.class == RegisterClass::Vector;
            attrs.insert(
                "bitcast-kind".to_string(),
                (if is_int_to_float {
                    "int-to-float"
                } else {
                    "float-to-int"
                })
                .to_string(),
            );
            if is_int_to_float {
                attrs.insert(
                    "float-immediate".to_string(),
                    (bytes * 8).to_string(),
                );
            }

            let src_val = context.read_register(src_reg, &ev);
            let outputs =
                context.write_registers(std::slice::from_ref(dst_reg), op_id, &ev);
            return make_op(
                op_id,
                instruction.address,
                instruction.size,
                instruction.mnemonic.as_str(),
                MachineOpcode::BitCast,
                vec![src_val],
                outputs,
                None,
                None,
                None,
                attrs,
                &ev,
            );
        }
    }

    lift_float_move(
        context,
        instruction,
        if mnem == "movq" { "movsd" } else { "movss" },
    )
}

fn lift_float_binary(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "float-arith");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "浮点二元运算操作数无效");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "浮点二元运算操作数无效");
    };

    let fp_width = if mnem.ends_with("sd") { 64 } else { 32 };
    let opcode = if mnem.contains("add") {
        MachineOpcode::FloatAdd
    } else if mnem.contains("sub") {
        MachineOpcode::FloatSubtract
    } else if mnem.contains("mul") {
        MachineOpcode::FloatMultiply
    } else {
        MachineOpcode::FloatDivide
    };
    let lhs_op = if instruction.operands.len() >= 3 {
        &instruction.operands[1]
    } else {
        &instruction.operands[0]
    };
    let rhs_op = if instruction.operands.len() >= 3 {
        &instruction.operands[2]
    } else {
        &instruction.operands[1]
    };
    let lhs = read_source_operand(context, instruction, lhs_op, fp_width, &ev);
    let rhs = read_source_operand(context, instruction, rhs_op, fp_width, &ev);
    let op_id = context.next_operation();
    let mut attrs = attributes(instruction, "float-arith");
    attrs.insert("fp-source-width".to_string(), fp_width.to_string());
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        opcode,
        vec![lhs, rhs],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_xor_float(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "float-xor");
    if instruction.operands.len() >= 2 {
        if let Some(dst_reg) = instruction.operands[0].register.clone() {
            let lhs_reg = if instruction.operands.len() >= 3 {
                instruction.operands[1].register.clone()
            } else {
                Some(dst_reg.clone())
            };
            let rhs_reg = instruction.operands.last().unwrap().register.clone();
            if let (Some(lhs), Some(rhs)) = (lhs_reg, rhs_reg) {
                if canonical_name(&lhs).eq_ignore_ascii_case(&canonical_name(&rhs)) {
                    let fp_w = if mnem.ends_with("pd") { 64 } else { 32 };
                    let op_id = context.next_operation();
                    let mut attrs = attributes(instruction, "float-zero");
                    attrs.insert("float-immediate".to_string(), fp_w.to_string());
                    let zero = context.constant(0, fp_w, &ev);
                    let outputs =
                        context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
                    return make_op(
                        op_id,
                        instruction.address,
                        instruction.size,
                        instruction.mnemonic.as_str(),
                        MachineOpcode::Copy,
                        vec![zero],
                        outputs,
                        None,
                        None,
                        None,
                        attrs,
                        &ev,
                    );
                }
            }
        }
    }

    create_pure_opaque(context, instruction, "simd-xor", false, false)
}

fn lift_float_pure_opaque(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, &format!("float-{mnem}"));
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "标量浮点操作数无效");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "标量浮点操作数无效");
    };

    let fp_w = if mnem.ends_with("sd") { 64 } else { 32 };
    let mut inputs: Vec<ValueId> = Vec::new();
    let src_start = if instruction.operands.len() >= 3 {
        1
    } else if mnem.contains("sqrt") {
        1
    } else {
        0
    };
    for index in src_start..instruction.operands.len() {
        inputs.push(read_source_operand(
            context,
            instruction,
            &instruction.operands[index],
            fp_w,
            &ev,
        ));
    }

    let op_id = context.next_operation();
    let mut attrs = attributes(instruction, &format!("float-{mnem}"));
    attrs.insert("memory.effects".to_string(), "none".to_string());
    attrs.insert("ieee-scalar".to_string(), "true".to_string());
    attrs.insert("fp-source-width".to_string(), fp_w.to_string());
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Opaque,
        inputs,
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_float_compare(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "float-compare");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "浮点比较操作数不足");
    }

    let fp_w = if mnem.ends_with("sd") { 64 } else { 32 };
    let lhs = read_source_operand(context, instruction, &instruction.operands[0], fp_w, &ev);
    let rhs = read_source_operand(context, instruction, &instruction.operands[1], fp_w, &ev);
    let op_id = context.next_operation();
    let mut attrs = attributes(instruction, "float-compare");
    attrs.insert("fp-source-width".to_string(), fp_w.to_string());
    let flag_out = context.write_flags(op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::FloatCompare,
        vec![lhs, rhs],
        vec![flag_out],
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_float_convert(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "float-convert");
    if instruction.operands.len() < 2 {
        return create_opaque(context, instruction, "浮点转换操作数无效");
    }
    let Some(dst_reg) = instruction.operands[0].register.clone() else {
        return create_opaque(context, instruction, "浮点转换操作数无效");
    };

    let mut attrs = attributes(instruction, "float-convert");
    let src_op = instruction.operands.last().unwrap();
    let src_width: i32;
    if mnem.contains("2si") {
        attrs.insert(
            "float-convert-direction".to_string(),
            "float-to-int".to_string(),
        );
        attrs.insert("float-convert-signedness".to_string(), "signed".to_string());
        src_width = if mnem.contains("sd2si") { 64 } else { 32 };
        attrs.insert("fp-source-width".to_string(), src_width.to_string());
    } else if mnem.contains("si2") {
        attrs.insert(
            "float-convert-direction".to_string(),
            "int-to-float".to_string(),
        );
        attrs.insert("float-convert-signedness".to_string(), "signed".to_string());
        src_width = if src_op.kind == OperandKind::Register {
            if let Some(register) = src_op.register.as_ref() {
                register.width
            } else {
                infer_mem_bytes(instruction, Some(src_op), 4) * 8
            }
        } else {
            infer_mem_bytes(instruction, Some(src_op), 4) * 8
        };
    } else {
        src_width = if mnem.contains("sd2ss") { 64 } else { 32 };
        attrs.insert("fp-source-width".to_string(), src_width.to_string());
    }

    let src_val = read_source_operand(context, instruction, src_op, src_width, &ev);
    let op_id = context.next_operation();
    let outputs = context.write_registers(std::slice::from_ref(&dst_reg), op_id, &ev);
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::FloatConvert,
        vec![src_val],
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn lift_atomic_or_rmw(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    op_mnem: &str,
    is_locked: bool,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "atomic-memory");
    let op_id = context.next_operation();
    let mut attrs = attributes(instruction, "atomic-memory");
    attrs.insert(
        "atomic".to_string(),
        (if is_locked { "lock-rmw" } else { "rmw" }).to_string(),
    );
    if is_locked {
        attrs.insert("memory-fence".to_string(), "true".to_string());
    }

    let mem_op = instruction
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Memory)
        .and_then(|operand| operand.memory.clone());
    let mut inputs: Vec<ValueId> = Vec::new();
    if let Some(mem) = mem_op.as_ref() {
        let address_inputs =
            read_memory_address_inputs(context, instruction, mem, &mut attrs, &ev, 0);
        inputs.extend(address_inputs);
    }

    let op_width = if !instruction.operands.is_empty() {
        infer_operand_width_bits(
            instruction,
            Some(&instruction.operands[0]),
            if instruction.operands.len() > 1 {
                Some(&instruction.operands[1])
            } else {
                None
            },
        )
    } else {
        64
    };

    for operand in instruction
        .operands
        .iter()
        .filter(|operand| operand.kind != OperandKind::Memory)
    {
        inputs.push(read_source_operand(
            context,
            instruction,
            operand,
            op_width,
            &ev,
        ));
    }

    let mut output_regs: Vec<Register> = Vec::new();
    if !instruction.operands.is_empty() {
        if let Some(dst_reg) = instruction.operands[0].register.clone() {
            output_regs.push(dst_reg);
        }
    }

    if op_mnem == "cmpxchg" {
        let acc = gpr(0, op_width, true);
        let acc_val = context.read_register(&acc, &ev);
        inputs.push(acc_val);
        let acc_canon = canonical_name(&acc);
        if output_regs
            .iter()
            .all(|register| !canonical_name(register).eq_ignore_ascii_case(&acc_canon))
        {
            output_regs.push(acc);
        }
        output_regs.push(rflags());
    } else if op_mnem == "xadd" {
        if instruction.operands.len() > 1 {
            if let Some(src_reg) = instruction.operands[1].register.clone() {
                let src_canon = canonical_name(&src_reg);
                if output_regs
                    .iter()
                    .all(|register| !canonical_name(register).eq_ignore_ascii_case(&src_canon))
                {
                    output_regs.push(src_reg);
                }
            }
        }
        output_regs.push(rflags());
    } else if op_mnem == "cmpxchg8b" || op_mnem == "cmpxchg16b" {
        let half_w = if op_mnem == "cmpxchg16b" { 64 } else { 32 };
        let rax = gpr(0, half_w, true);
        let rdx = gpr(2, half_w, true);
        let rcx = gpr(1, half_w, true);
        let rbx = gpr(3, half_w, true);
        let rax_val = context.read_register(&rax, &ev);
        let rdx_val = context.read_register(&rdx, &ev);
        let rcx_val = context.read_register(&rcx, &ev);
        let rbx_val = context.read_register(&rbx, &ev);
        inputs.push(rax_val);
        inputs.push(rdx_val);
        inputs.push(rcx_val);
        inputs.push(rbx_val);
        output_regs.push(rax);
        output_regs.push(rdx);
        output_regs.push(rflags());
    } else if op_mnem != "not" && op_mnem != "xchg" {
        output_regs.push(rflags());
    }

    let outputs = if !output_regs.is_empty() {
        context.write_registers(&output_regs, op_id, &ev)
    } else {
        Vec::new()
    };

    let memory_input = if mem_op.is_some() {
        Some(context.memory())
    } else {
        None
    };
    let memory_output = if mem_op.is_some() {
        Some(context.advance_memory())
    } else {
        None
    };
    let memory_region = X64LiftContext::get_memory_region(mem_op.as_ref());

    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Opaque,
        inputs,
        outputs,
        memory_input,
        memory_output,
        Some(memory_region),
        attrs,
        &ev,
    )
}

// ---------------------------------------------------------------------------
// Shared helpers.
// ---------------------------------------------------------------------------

fn emit_flag_update(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    lhs: ValueId,
    rhs: ValueId,
    width: i32,
    ev: &EvidenceSet,
) {
    let cmp_id = context.next_operation();
    let flag_out = context.write_flags(cmp_id, ev);
    let mut attrs: IndexMap<String, String> = IndexMap::new();
    attrs.insert("compare-kind".to_string(), "cmp".to_string());
    attrs.insert("compare-width".to_string(), width.to_string());
    attrs.insert("synthetic-micro-op".to_string(), "true".to_string());
    let cmp_op = make_op(
        cmp_id,
        instruction.address,
        0,
        instruction.mnemonic.as_str(),
        MachineOpcode::Compare,
        vec![lhs, rhs],
        vec![flag_out],
        None,
        None,
        None,
        attrs,
        ev,
    );
    context.emit_post_operation(cmp_op);
}

fn create_simple(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    opcode: MachineOpcode,
    family: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, family);
    let op_id = context.next_operation();
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        opcode,
        vec![],
        vec![],
        None,
        None,
        None,
        attributes(instruction, family),
        &ev,
    )
}

fn create_memory_fence(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    mnem: &str,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, "memory-fence");
    let mut attrs = attributes(instruction, "memory-fence");
    attrs.insert("memory-fence".to_string(), "true".to_string());
    attrs.insert("memory.fence".to_string(), mnem.to_string());
    attrs.insert("clobbers".to_string(), "memory".to_string());
    let op_id = context.next_operation();
    let mem_in = context.memory();
    let mem_out = context.advance_memory();
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Opaque,
        vec![],
        vec![],
        Some(mem_in),
        Some(mem_out),
        Some(MemoryRegion::UnknownHeap),
        attrs,
        &ev,
    )
}

fn create_pure_opaque(
    context: &mut X64LiftContext,
    instruction: &DecodedInstruction,
    family: &str,
    reads_dst: bool,
    writes_flags: bool,
) -> MachineOperation {
    let ev = X64LiftContext::evidence_for(instruction, family);
    let op_id = context.next_operation();
    let dst = instruction
        .operands
        .first()
        .and_then(|operand| operand.register.clone());
    let mut inputs: Vec<ValueId> = Vec::new();
    let start = if reads_dst { 0 } else { 1 };
    for index in start..instruction.operands.len() {
        inputs.push(read_source_operand(
            context,
            instruction,
            &instruction.operands[index],
            dst.as_ref().map(|register| register.width).unwrap_or(64),
            &ev,
        ));
    }

    let mut outputs: Vec<ValueId> = Vec::new();
    if let Some(dst) = dst.as_ref() {
        outputs.extend(context.write_registers(std::slice::from_ref(dst), op_id, &ev));
    }
    if writes_flags {
        outputs.push(context.write_flags(op_id, &ev));
    }

    let mut attrs = attributes(instruction, family);
    attrs.insert("memory.effects".to_string(), "none".to_string());
    make_op(
        op_id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.as_str(),
        MachineOpcode::Opaque,
        inputs,
        outputs,
        None,
        None,
        None,
        attrs,
        &ev,
    )
}

fn infer_operand_width_bits(
    instruction: &DecodedInstruction,
    first: Option<&Operand>,
    second: Option<&Operand>,
) -> i32 {
    if let Some(first) = first {
        if first.kind == OperandKind::Register {
            if let Some(register) = first.register.as_ref() {
                return register.width;
            }
        }
    }
    if let Some(second) = second {
        if second.kind == OperandKind::Register {
            if let Some(register) = second.register.as_ref() {
                return register.width;
            }
        }
    }
    infer_mem_bytes(instruction, first, 8) * 8
}

fn infer_mem_bytes(
    instruction: &DecodedInstruction,
    operand: Option<&Operand>,
    fallback_bytes: i32,
) -> i32 {
    if let Some(facts) = instruction.facts.as_ref() {
        if let Some(text) = facts.get("mem-size") {
            if let Ok(parsed) = text.parse::<i32>() {
                if parsed > 0 {
                    return parsed;
                }
            }
        }
    }

    let text = operand
        .and_then(|operand| operand.text.as_deref())
        .or(instruction.operand_text.as_deref())
        .unwrap_or("");
    let lower = text.to_ascii_lowercase();
    if lower.starts_with("byte ptr") {
        return 1;
    }
    if lower.starts_with("word ptr") {
        return 2;
    }
    if lower.starts_with("dword ptr") {
        return 4;
    }
    if lower.starts_with("qword ptr") {
        return 8;
    }
    if lower.starts_with("xmmword ptr") {
        return 16;
    }
    fallback_bytes
}

fn attributes(instruction: &DecodedInstruction, family: &str) -> IndexMap<String, String> {
    let mut attrs: IndexMap<String, String> = IndexMap::new();
    attrs.insert("family".to_string(), family.to_string());
    attrs.insert("mnemonic".to_string(), instruction.normalized_mnemonic());
    if let Some(facts) = instruction.facts.as_ref() {
        if let Some(condition) = facts.get("condition") {
            attrs.insert("condition".to_string(), condition.clone());
        } else if !matches!(
            instruction.condition,
            ConditionCode::None | ConditionCode::Al
        ) {
            attrs.insert(
                "condition".to_string(),
                instruction.condition.as_str().to_string(),
            );
        }
    } else if !matches!(
        instruction.condition,
        ConditionCode::None | ConditionCode::Al
    ) {
        attrs.insert(
            "condition".to_string(),
            instruction.condition.as_str().to_string(),
        );
    }

    if let Some(target) = instruction.branch_target {
        attrs.insert("target".to_string(), format!("0x{target:X}"));
    }

    if let Some(operand_text) = instruction.operand_text.as_ref() {
        if !operand_text.trim().is_empty() {
            attrs.insert("operand-text".to_string(), operand_text.clone());
        }
    }

    attrs
}

fn synthetic_attrs() -> IndexMap<String, String> {
    let mut attrs: IndexMap<String, String> = IndexMap::new();
    attrs.insert("synthetic-micro-op".to_string(), "true".to_string());
    attrs
}

#[allow(clippy::too_many_arguments)]
fn make_op(
    id: OperationId,
    address: u64,
    size: i32,
    mnemonic: &str,
    opcode: MachineOpcode,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    memory_input: Option<MemoryId>,
    memory_output: Option<MemoryId>,
    memory_region: Option<MemoryRegion>,
    attributes: IndexMap<String, String>,
    evidence: &EvidenceSet,
) -> MachineOperation {
    let attributes: Vec<(Arc<str>, Arc<str>)> = attributes
        .into_iter()
        .map(|(key, value)| (Arc::from(key), Arc::from(value)))
        .collect();
    MachineOperation::create(
        id,
        address,
        size,
        mnemonic.to_string(),
        opcode,
        Some(inputs),
        Some(outputs),
        memory_input,
        memory_output,
        memory_region,
        Some(attributes),
        Some(evidence.clone()),
        OperandModifier::none(),
    )
}
