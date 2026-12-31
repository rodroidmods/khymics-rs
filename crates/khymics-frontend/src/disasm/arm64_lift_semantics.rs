//! Port of `Khymics.Decompiler/Disassembly/Arm64LiftSemantics*.cs`.
//!
//! This is the semantic heart of the ARM64 lifter: one `MachineOperation` per
//! decoded instruction. Every match arm and every instruction family from the
//! C# partial class is reproduced here; the order of checks and the fallbacks
//! for unsupported instructions are kept identical.

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    BlockId, MachineOpcode, MachineOperation, MemoryId, MemoryRegion, OperandModifier,
    OperandShiftKind, OperationId, ValueId,
};

use super::arm64_instruction_classifier::{Arm64FlowInstructionKind, Arm64InstructionClassifier};
use super::arm64_lift_context::{Arm64LiftContext, EmptyRetCallKind};
use super::instruction_model::{
    ConditionCode, DecodedInstruction, MemoryOperand, Operand, OperandKind, Register, RegisterClass,
};
use crate::binary::lsda_reader::LsdaCallSite;

/// `enum Arm64ControlFlowEdgeKind` (`Arm64ControlFlowGraph.cs`).
///
/// Defined here because the graph module has not been ported yet; the lifter
/// only reads `Kind` and `IsNoReturn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arm64ControlFlowEdgeKind {
    FallThrough,
    True,
    False,
    DirectBranch,
    IndirectBranch,
    DirectCall,
    IndirectCall,
    TailCall,
    Return,
    Exception,
}

impl Arm64ControlFlowEdgeKind {
    /// C# `Kind.ToString()`.
    pub fn as_str(self) -> &'static str {
        match self {
            Arm64ControlFlowEdgeKind::FallThrough => "FallThrough",
            Arm64ControlFlowEdgeKind::True => "True",
            Arm64ControlFlowEdgeKind::False => "False",
            Arm64ControlFlowEdgeKind::DirectBranch => "DirectBranch",
            Arm64ControlFlowEdgeKind::IndirectBranch => "IndirectBranch",
            Arm64ControlFlowEdgeKind::DirectCall => "DirectCall",
            Arm64ControlFlowEdgeKind::IndirectCall => "IndirectCall",
            Arm64ControlFlowEdgeKind::TailCall => "TailCall",
            Arm64ControlFlowEdgeKind::Return => "Return",
            Arm64ControlFlowEdgeKind::Exception => "Exception",
        }
    }
}

/// `sealed record Arm64ControlFlowEdge` (subset the lifter consumes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arm64ControlFlowEdge {
    pub source: BlockId,
    pub target: Option<BlockId>,
    pub kind: Arm64ControlFlowEdgeKind,
    pub native_target: Option<u64>,
    pub is_indirect: bool,
    pub is_no_return: bool,
    pub exception_site: Option<LsdaCallSite>,
}

/// Optional switches shared by `CreateData` / `CreatePureOpaque`.
#[derive(Clone, Copy, Debug, Default)]
struct DataFlags {
    writes_flags: bool,
    reads_flags: bool,
    read_destination: bool,
    implicit_zero: bool,
    invert_right: bool,
}

/// `internal static partial class Arm64LiftSemantics`.
pub struct Arm64LiftSemantics;

impl Arm64LiftSemantics {
    /// C# `Lift(...)`.
    pub fn lift(
        context: &mut Arm64LiftContext,
        instruction: &DecodedInstruction,
        outgoing: &[Arm64ControlFlowEdge],
    ) -> MachineOperation {
        let mnemonic = instruction.normalized_mnemonic();
        if is_load(&mnemonic) || is_store(&mnemonic) {
            return lift_memory(context, instruction, &mnemonic);
        }

        if is_atomic_rmw_or_exclusive_store(&mnemonic) {
            return lift_atomic_rmw(context, instruction, &mnemonic);
        }

        if Arm64InstructionClassifier::classify(instruction) != Arm64FlowInstructionKind::Normal {
            return lift_control_flow(context, instruction, outgoing);
        }

        match mnemonic.as_str() {
            "nop" => create_simple(context, instruction, MachineOpcode::Nop, "nop"),
            // `ins vd.s[i], vn.s[j]` 与 `mov vd.s[i], vn.s[j]` 是同一条 lane 插入。
            "mov" | "ins" => create_move(context, instruction),
            "dup" | "umov" | "smov" => create_vector_move(context, instruction),
            "fmov" => create_float_move(context, instruction),
            "movz" | "movn" | "movk" => create_move_wide(context, instruction),
            "adr" | "adrp" => create_data(
                context,
                instruction,
                MachineOpcode::Address,
                "address",
                DataFlags::default(),
            ),
            "add" | "adds" => create_data(
                context,
                instruction,
                MachineOpcode::Add,
                "add",
                DataFlags {
                    writes_flags: mnemonic == "adds",
                    ..DataFlags::default()
                },
            ),
            "sub" | "subs" => create_data(
                context,
                instruction,
                MachineOpcode::Subtract,
                "subtract",
                DataFlags {
                    writes_flags: mnemonic == "subs",
                    ..DataFlags::default()
                },
            ),
            "neg" | "negs" => create_data(
                context,
                instruction,
                MachineOpcode::Subtract,
                "negate",
                DataFlags {
                    writes_flags: mnemonic == "negs",
                    implicit_zero: true,
                    ..DataFlags::default()
                },
            ),
            "mul" | "madd" | "smaddl" | "umaddl" => create_data(
                context,
                instruction,
                MachineOpcode::Multiply,
                if matches!(mnemonic.as_str(), "madd" | "smaddl" | "umaddl") {
                    "madd"
                } else {
                    "multiply"
                },
                DataFlags::default(),
            ),
            // 32×32→64 的有/无符号长乘法。C# 编译器把常数除法收成 smull + 移位，
            // 按普通乘法落下之后强度削弱反演才能看见 n * magic。
            "smull" | "umull" => create_data(
                context,
                instruction,
                MachineOpcode::Multiply,
                &mnemonic,
                DataFlags::default(),
            ),
            "msub" | "smsubl" | "umsubl" => create_data(
                context,
                instruction,
                MachineOpcode::Subtract,
                &mnemonic,
                DataFlags::default(),
            ),
            "mneg" | "smnegl" | "umnegl" => create_data(
                context,
                instruction,
                MachineOpcode::Subtract,
                &mnemonic,
                DataFlags::default(),
            ),
            "adc" | "adcs" | "sbc" | "sbcs" | "ngc" | "ngcs" => create_pure_opaque(
                context,
                instruction,
                "carry-arithmetic",
                DataFlags {
                    reads_flags: true,
                    writes_flags: matches!(mnemonic.as_str(), "adcs" | "sbcs" | "ngcs"),
                    implicit_zero: matches!(mnemonic.as_str(), "ngc" | "ngcs"),
                    ..DataFlags::default()
                },
            ),
            "sdiv" => create_data(
                context,
                instruction,
                MachineOpcode::SignedDivide,
                "signed-divide",
                DataFlags::default(),
            ),
            "udiv" => create_data(
                context,
                instruction,
                MachineOpcode::UnsignedDivide,
                "unsigned-divide",
                DataFlags::default(),
            ),
            // `bic v0.4h, #0xff, lsl #8`：向量与移位立即数，目的寄存器也是源。
            "bic" | "orr" if is_vector_logic_immediate(instruction) => {
                create_vector_logic_immediate(context, instruction, mnemonic == "bic")
            }
            "and" | "ands" | "bic" | "bics" => create_data(
                context,
                instruction,
                MachineOpcode::And,
                "logical-and",
                DataFlags {
                    writes_flags: matches!(mnemonic.as_str(), "ands" | "bics"),
                    invert_right: matches!(mnemonic.as_str(), "bic" | "bics"),
                    ..DataFlags::default()
                },
            ),
            // `mvn xd, xm` / `not vd.T, vn.T` 就是 `orn xd, xzr, xm`，也就是 `~xm`。
            "orr" | "orn" | "mvn" | "not" => create_data(
                context,
                instruction,
                MachineOpcode::Or,
                "logical-or",
                DataFlags {
                    invert_right: matches!(mnemonic.as_str(), "orn" | "mvn" | "not"),
                    implicit_zero: matches!(mnemonic.as_str(), "mvn" | "not"),
                    ..DataFlags::default()
                },
            ),
            "eor" | "eon" => create_data(
                context,
                instruction,
                MachineOpcode::Xor,
                "logical-xor",
                DataFlags {
                    invert_right: mnemonic == "eon",
                    ..DataFlags::default()
                },
            ),
            "lsl" => create_data(
                context,
                instruction,
                MachineOpcode::ShiftLeft,
                "shift-left",
                DataFlags::default(),
            ),
            "lsr" => create_data(
                context,
                instruction,
                MachineOpcode::LogicalShiftRight,
                "logical-shift-right",
                DataFlags::default(),
            ),
            "asr" => create_data(
                context,
                instruction,
                MachineOpcode::ArithmeticShiftRight,
                "arithmetic-shift-right",
                DataFlags::default(),
            ),
            "sxtb" | "sxth" | "sxtw" => create_data(
                context,
                instruction,
                MachineOpcode::SignExtend,
                "sign-extend",
                DataFlags::default(),
            ),
            "uxtb" | "uxth" | "uxtw" => create_data(
                context,
                instruction,
                MachineOpcode::ZeroExtend,
                "zero-extend",
                DataFlags::default(),
            ),
            "cmp" | "cmn" => {
                create_compare(context, instruction, "integer-compare", mnemonic == "cmn")
            }
            // `ccmp w, #imm, #nzcv, cond`：条件成立才比较，否则把 NZCV 立即数写进标志。
            // 和 fccmp 同一套，编译器用来做 `a == 0 || a == 5`。2020–6000 的 A64 都有这条。
            "ccmp" | "ccmpe" | "ccmn" | "ccmne" => {
                create_integer_conditional_compare(context, instruction)
            }
            "tst" => create_compare(context, instruction, "bit-test", false),
            "csel" => create_select(context, instruction, "conditional-select", None),
            "cset" | "csetm" => create_condition_set(context, instruction),
            "csinc" | "csinv" | "csneg" => create_select(
                context,
                instruction,
                "conditional-select",
                Some(transform(&mnemonic)),
            ),
            "cinc" | "cinv" | "cneg" => {
                create_conditional_transform(context, instruction, transform(&mnemonic))
            }
            // IEEE 754 `fneg` 是精确符号位翻转（保留 -0.0 与 sNaN 位型），绝不按 `0.0 - x` 抬升。
            "fneg" => create_data(
                context,
                instruction,
                MachineOpcode::FloatNegate,
                "float-negate",
                DataFlags::default(),
            ),
            // 内存屏障（dmb/dsb/isb）与独占监视器清除（clrex）绝不能退化为 Nop 或 ClobberAll：显式接入 MemoryInput/MemoryOutput 并标记 memory.fence。
            "dmb" | "dsb" | "isb" | "clrex" => create_memory_fence(context, instruction, &mnemonic),
            "prfm" | "yield" | "bti" | "paciasp" | "pacibsp" | "autiasp" | "autibsp" | "wfe"
            | "wfi" | "sev" | "sevl" | "dgh" | "csdb" | "esb" => {
                create_simple(context, instruction, MachineOpcode::Nop, &mnemonic)
            }
            "fadd" => create_data(
                context,
                instruction,
                MachineOpcode::FloatAdd,
                "float-add",
                DataFlags::default(),
            ),
            "fsub" => create_data(
                context,
                instruction,
                MachineOpcode::FloatSubtract,
                "float-subtract",
                DataFlags::default(),
            ),
            "fmul" | "fnmul" => create_data(
                context,
                instruction,
                MachineOpcode::FloatMultiply,
                if mnemonic == "fnmul" {
                    "float-nmul"
                } else {
                    "float-multiply"
                },
                DataFlags::default(),
            ),
            "fdiv" => create_data(
                context,
                instruction,
                MachineOpcode::FloatDivide,
                "float-divide",
                DataFlags::default(),
            ),
            "fabs" | "fsqrt" | "fmin" | "fmax" | "fminnm" | "fmaxnm" | "fmadd" | "fmsub"
            | "fnmadd" | "fnmsub" | "frinta" | "frinti" | "frintm" | "frintn" | "frintp"
            | "frintx" | "frintz" | "frint32z" | "frint32x" | "frint64z" | "frint64x" | "fabd"
            | "faddp" | "fmaxp" | "fminp" | "fmaxnmp" | "fminnmp" | "fmaxv" | "fminv"
            | "fmaxnmv" | "fminnmv" | "frecpe" | "frsqrte" | "frecps" | "frsqrts" | "frecpx"
            | "fmulx" | "fcadd" => {
                create_pure_float_opaque(context, instruction, &format!("float-{mnemonic}"))
            }
            "smulh" | "umulh" | "smin" | "smax" | "umin" | "umax" | "crc32b" | "crc32h"
            | "crc32w" | "crc32x" | "crc32cb" | "crc32ch" | "crc32cw" | "crc32cx" | "pacga" => {
                create_pure_opaque(
                    context,
                    instruction,
                    &format!("int-{mnemonic}"),
                    DataFlags::default(),
                )
            }
            "fcmp" | "fcmpe" => create_float_compare(context, instruction),
            "fccmp" | "fccmpe" => create_float_conditional_compare(context, instruction),
            "fcvt" | "scvtf" | "ucvtf" | "fcvtzs" | "fcvtzu" | "fcvtas" | "fcvtau" | "fcvtms"
            | "fcvtmu" | "fcvtns" | "fcvtnu" | "fcvtps" | "fcvtpu" => create_data(
                context,
                instruction,
                MachineOpcode::FloatConvert,
                "float-convert",
                DataFlags::default(),
            ),
            // ARMv8.3 fjcvtzs 除写 Wd 外还按转换精确度写 NZCV（Z=1 表示精确），必须显式输出 flags。
            "fjcvtzs" => create_data(
                context,
                instruction,
                MachineOpcode::FloatConvert,
                "float-convert",
                DataFlags {
                    writes_flags: true,
                    ..DataFlags::default()
                },
            ),
            // NEON 浮点窄化 / 宽化（fcvtn 2×f64→2×f32、fcvtl 2×f32→2×f64）：纯寄存器逐 lane 转换，
            // 绝不落成 ClobberAll 的未实现指令；fcvtn2 保留目的低 64 位故需读目的寄存器。
            "fcvtn" | "fcvtl" | "fcvtl2" => create_pure_opaque(
                context,
                instruction,
                "simd-float-convert",
                DataFlags::default(),
            ),
            "fcvtn2" => create_pure_opaque(
                context,
                instruction,
                "simd-float-convert",
                DataFlags {
                    read_destination: true,
                    ..DataFlags::default()
                },
            ),
            "fcsel" => create_select(context, instruction, "float-select", None),
            // SIMD 比较写的是掩码寄存器，不是 NZCV。Mathf.Min/Max/Clamp 与向量条件选择
            // 就是 fcm*/cm* + bif/bsl/bit，2020–6000 同一套 NEON。
            "fcmgt" | "fcmge" | "fcmlt" | "fcmle" | "fcmeq" | "cmeq" | "cmgt" | "cmge" | "cmlt"
            | "cmle" | "cmhi" | "cmhs" | "cmtst" => {
                create_pure_opaque(context, instruction, "simd-compare", DataFlags::default())
            }
            // 向量移位、置换、抽取、窄化/宽化、归约与位计数：全部是纯寄存器运算（memory.effects=none），
            // 绝不落成默认 Opaque 阻断跨越它们的字段/栈转发。
            "shl" | "sshr" | "ushr" | "srshr" | "urshr" | "ushl" | "sshl" | "sqshl" | "uqshl"
            | "srshl" | "urshl" | "sqshlu" | "sshll" | "ushll" | "sshll2" | "ushll2" | "sxtl"
            | "sxtl2" | "uxtl" | "uxtl2" | "shrn" | "rshrn" | "sqshrn" | "uqshrn" | "sqrshrn"
            | "uqrshrn" | "sqshrun" | "sqrshrun" | "xtn" | "sqxtn" | "uqxtn" | "sqxtun"
            | "zip1" | "zip2" | "uzp1" | "uzp2" | "trn1" | "trn2" | "ext" | "abs" | "sqabs"
            | "sqneg" | "cnt" | "addp" | "addv" | "saddlv" | "uaddlv" | "smaxv" | "sminv"
            | "umaxv" | "uminv" | "smaxp" | "sminp" | "umaxp" | "uminp" | "sabd" | "uabd"
            | "saddl" | "saddl2" | "uaddl" | "uaddl2" | "ssubl" | "ssubl2" | "usubl" | "usubl2"
            | "saddw" | "saddw2" | "uaddw" | "uaddw2" | "ssubw" | "ssubw2" | "usubw" | "usubw2"
            | "smull2" | "umull2" | "pmul" | "pmull" | "pmull2" | "sqdmulh" | "sqrdmulh"
            | "sqdmull" | "sqdmull2" | "shadd" | "uhadd" | "srhadd" | "urhadd" | "shsub"
            | "uhsub" | "sqadd" | "uqadd" | "sqsub" | "uqsub" | "addhn" | "subhn" | "raddhn"
            | "rsubhn" | "eor3" | "bcax" | "rax1" | "xar" | "sha1h" => create_pure_opaque(
                context,
                instruction,
                &format!("simd-{mnemonic}"),
                DataFlags::default(),
            ),
            // 查表指令（tbl / tbx）：ReadOperands 已解析 `{v1.16b, ...}` 列表，tbx 额外保留目的寄存器读。
            "tbl" => create_pure_opaque(context, instruction, "simd-tbl", DataFlags::default()),
            "tbx" => create_pure_opaque(
                context,
                instruction,
                "simd-tbx",
                DataFlags {
                    read_destination: true,
                    ..DataFlags::default()
                },
            ),
            // 向量乘加 / 乘减（mla / mls / fmla / fmls）：目的寄存器 Vd 同时是累加输入，不读会静默丢失累加器。
            "mla" | "mls" | "fmla" | "fmls" => create_pure_opaque(
                context,
                instruction,
                "simd-mac",
                DataFlags {
                    read_destination: true,
                    ..DataFlags::default()
                },
            ),
            // 纯寄存器 RMW 指令（累加 / 写高半 / 加密 / 寄存器 PAC）：目的寄存器同时是输入，必须 readDestination=true。
            "sli" | "sri" | "ssra" | "usra" | "srsra" | "ursra" | "saba" | "uaba" | "sabal"
            | "sabal2" | "uabal" | "uabal2" | "sadalp" | "uadalp" | "smlal" | "smlal2"
            | "umlal" | "umlal2" | "smlsl" | "smlsl2" | "umlsl" | "umlsl2" | "sqdmlal"
            | "sqdmlal2" | "sqdmlsl" | "sqdmlsl2" | "sqrdmlah" | "sqrdmlsh" | "sdot" | "udot"
            | "usdot" | "sudot" | "fcmla" | "fmlal" | "fmlal2" | "fmlsl" | "fmlsl2" | "xtn2"
            | "sqxtn2" | "uqxtn2" | "sqxtun2" | "shrn2" | "rshrn2" | "sqshrn2" | "uqshrn2"
            | "sqrshrn2" | "uqrshrn2" | "sqshrun2" | "sqrshrun2" | "addhn2" | "subhn2"
            | "raddhn2" | "rsubhn2" | "aese" | "aesd" | "aesmc" | "aesimc" | "sha1c" | "sha1p"
            | "sha1m" | "sha1su0" | "sha1su1" | "sha256h" | "sha256h2" | "sha256su0"
            | "sha256su1" | "sha512h" | "sha512h2" | "sha512su0" | "sha512su1" | "sm3partw1"
            | "sm3partw2" | "sm3ss1" | "sm3tt1a" | "sm3tt1b" | "sm3tt2a" | "sm3tt2b" | "sm4e"
            | "sm4ekey" | "pacia" | "pacib" | "pacda" | "pacdb" | "paciaz" | "pacibz"
            | "pacdaz" | "pacdbz" | "autia" | "autib" | "autda" | "autdb" | "autiaz" | "autibz"
            | "autdaz" | "autdbz" | "xpaci" | "xpacd" => create_pure_opaque(
                context,
                instruction,
                &format!("simd-rmw-{mnemonic}"),
                DataFlags {
                    read_destination: true,
                    ..DataFlags::default()
                },
            ),
            "pacia1716" | "pacib1716" | "autia1716" | "autib1716" | "xpaclri" => {
                create_implicit_pac_op(context, instruction, &mnemonic)
            }
            "bsl" | "bif" | "bit" => create_pure_opaque(
                context,
                instruction,
                "simd-select",
                DataFlags {
                    read_destination: true,
                    ..DataFlags::default()
                },
            ),
            // 仅写 NZCV 的标志操作指令（绝不把源寄存器当目的覆盖）与系统寄存器读写。
            "setf8" | "setf16" | "rmif" | "cfinv" | "axflag" | "xaflag" | "msr" | "mrs" => {
                create_flag_or_system_op(context, instruction, &mnemonic)
            }
            // 缓存清零（dc zva）、系统调用（svc/hvc/smc）与 ARMv8.8 MOPS 内存指令：显式建内存边与寄存器破坏。
            "dc" => create_data_cache_op(context, instruction),
            "svc" | "hvc" | "smc" => create_supervisor_call_op(context, instruction, &mnemonic),
            _ if is_mops_memory_mnemonic(&mnemonic) => {
                create_mops_memory_op(context, instruction, &mnemonic)
            }
            // 栈上 struct 的 default / 清零：il2cpp 用 movi v0.2d, #0 再 stp q0。
            // 绝不能当 Opaque 去 ClobberAll，否则 this（x19）和 sp 一起死。
            "movi" | "mvni" => create_vector_immediate(context, instruction),
            // `ld1 {v0.s}[1], [x8]` 把内存里的一个 float 写进向量的某一条 lane，
            // 其余 lane 保持。欧拉角转弧度就是给 y 分量补这一下。整条当不透明指令
            // 会丢掉目的向量，后面的乘法只剩 x。2020–6000 的 NEON 都是这个编码。
            "ld1" => {
                if let Some(op) = create_vector_element_load(context, instruction) {
                    op
                } else if let Some(op) = create_vector_structure_memory(context, instruction, true)
                {
                    op
                } else {
                    create_opaque(context, instruction, "未实现的 ARM64 指令族")
                }
            }
            "ld1r" => {
                if let Some(op) = create_replicating_load(context, instruction) {
                    op
                } else if let Some(op) = create_vector_structure_memory(context, instruction, true)
                {
                    op
                } else {
                    create_opaque(context, instruction, "未实现的 ARM64 指令族")
                }
            }
            // `st1 {v5.s}[1], [x8]` 把向量的一条 lane 写进内存。和 ld1 对称，
            // 是 4 字节标量存储，不是整颗 q。2020–6000 的 NEON 都是这个编码。
            "st1" => {
                if let Some(op) = create_vector_element_store(context, instruction) {
                    op
                } else if let Some(op) = create_vector_structure_memory(context, instruction, false)
                {
                    op
                } else {
                    create_opaque(context, instruction, "未实现的 ARM64 指令族")
                }
            }
            // NEON 多寄存器交织访存（ld2/ld3/ld4/ld2r/ld3r/ld4r/st2/st3/st4）：精确建模读写的向量寄存器、基址与写回寄存器，
            // 避免落成 ClobberAll 破坏整段循环中的 x19–x28 与 sp。
            "ld2" | "ld3" | "ld4" | "ld2r" | "ld3r" | "ld4r" => {
                if let Some(op) = create_vector_structure_memory(context, instruction, true) {
                    op
                } else {
                    create_opaque(context, instruction, "未实现的 ARM64 指令族")
                }
            }
            "st2" | "st3" | "st4" => {
                if let Some(op) = create_vector_structure_memory(context, instruction, false) {
                    op
                } else {
                    create_opaque(context, instruction, "未实现的 ARM64 指令族")
                }
            }
            // 位域插入只改目的寄存器的一段位，其余位来自它的旧值：
            // `bfi x0, x24, #32, #32` 是「x0 低字保留、高字换成 x24」——两个 int
            // 字段挤进一个返回寄存器就是这条。不读旧值就丢了第一个字段。
            "bfi" | "bfxil" | "bfc" | "bfm" => create_bitfield(context, instruction, true),
            "ubfiz" | "ubfx" | "sbfiz" | "sbfx" | "ubfm" | "sbfm" | "extr" | "rbit" | "rev"
            | "rev16" | "rev32" | "rev64" | "clz" | "cls" | "ror" => {
                create_bitfield(context, instruction, false)
            }
            _ => create_opaque(context, instruction, "未实现的 ARM64 指令族"),
        }
    }

    /// C# `ParseVectorRegisterListFromText`.
    pub fn parse_vector_register_list_from_text(text: &str) -> Vec<Register> {
        if text.trim().is_empty() {
            return Vec::new();
        }

        let open = index_of(text, b'{', 0);
        let close = if open >= 0 {
            index_of(text, b'}', open + 1)
        } else {
            -1
        };
        if open < 0 || close <= open + 1 {
            return Vec::new();
        }

        let inner = &text[(open + 1) as usize..close as usize];
        let mut result: Vec<Register> = Vec::new();
        if inner.contains('-') {
            let mut parts = inner.splitn(2, '-');
            let first_token = parts.next().unwrap_or("").trim();
            let last_token = parts.next().map(str::trim);
            if let (Some(first), Some(last)) = (
                try_parse_vector_register_token(first_token),
                last_token.and_then(try_parse_vector_register_token),
            ) {
                let count = ((last.index - first.index) & 31) + 1;
                if (1..=4).contains(&count) {
                    for step in 0..count {
                        let idx = (first.index + step) & 31;
                        let mut reg = first.clone();
                        reg.name = format!("v{idx}");
                        reg.index = idx;
                        result.push(reg);
                    }
                }
            }
        } else {
            for part in inner.split(',') {
                let part = part.trim();
                if part.is_empty() {
                    continue;
                }

                match try_parse_vector_register_token(part) {
                    Some(reg) => result.push(reg),
                    None => return Vec::new(),
                }
            }
        }

        result
    }
}

// ---------------------------------------------------------------------------
// Entry family dispatch.
// ---------------------------------------------------------------------------

fn is_load(mnemonic: &str) -> bool {
    mnemonic.starts_with("ldr")
        || mnemonic.starts_with("ldur")
        || mnemonic.starts_with("ldp")
        || mnemonic.starts_with("ldar")
        || mnemonic.starts_with("ldapr")
        || mnemonic.starts_with("ldapur")
        || mnemonic.starts_with("ldlar")
        || mnemonic.starts_with("ldxr")
        || mnemonic.starts_with("ldaxr")
        || matches!(mnemonic, "ldnp" | "ldxp" | "ldaxp")
}

fn is_store(mnemonic: &str) -> bool {
    mnemonic.starts_with("str")
        || mnemonic.starts_with("stur")
        || mnemonic.starts_with("stlr")
        || mnemonic.starts_with("stlur")
        || mnemonic.starts_with("stllr")
        || matches!(mnemonic, "stp" | "stnp")
}

fn is_atomic_rmw_or_exclusive_store(mnemonic: &str) -> bool {
    mnemonic.starts_with("stxr")
        || mnemonic.starts_with("stlxr")
        || matches!(mnemonic, "stxp" | "stlxp")
        || mnemonic.starts_with("cas")
        || mnemonic.starts_with("swp")
        || mnemonic.starts_with("ldadd")
        || mnemonic.starts_with("stadd")
        || mnemonic.starts_with("ldclr")
        || mnemonic.starts_with("stclr")
        || mnemonic.starts_with("ldeor")
        || mnemonic.starts_with("steor")
        || mnemonic.starts_with("ldset")
        || mnemonic.starts_with("stset")
        || mnemonic.starts_with("ldsmax")
        || mnemonic.starts_with("stsmax")
        || mnemonic.starts_with("ldsmin")
        || mnemonic.starts_with("stsmin")
        || mnemonic.starts_with("ldumax")
        || mnemonic.starts_with("stumax")
        || mnemonic.starts_with("ldumin")
        || mnemonic.starts_with("stumin")
}

// ---------------------------------------------------------------------------
// Generic builders.
// ---------------------------------------------------------------------------

fn create_bitfield(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    read_destination: bool,
) -> MachineOperation {
    let mut operation = create_data(
        context,
        instruction,
        MachineOpcode::Opaque,
        "bitfield",
        DataFlags {
            read_destination,
            ..DataFlags::default()
        },
    );
    Arc::make_mut(&mut operation.attributes)
        .insert(Arc::from("memory.effects"), Arc::from("none"));
    Arc::make_mut(&mut operation.attributes).insert(
        Arc::from("reads-destination"),
        Arc::from(if read_destination { "true" } else { "false" }),
    );
    operation
}

fn create_simple(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    opcode: MachineOpcode,
    family: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let attributes = attributes(instruction, family);
    emit(
        context.next_operation(),
        instruction,
        opcode,
        Vec::new(),
        Vec::new(),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_move(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    if let Some(operation) = try_lane_extract(context, instruction) {
        return operation;
    }
    if let Some(operation) = try_lane_insert(context, instruction) {
        return operation;
    }
    create_data(
        context,
        instruction,
        MachineOpcode::Copy,
        "move",
        DataFlags::default(),
    )
}

fn create_vector_move(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    if let Some(operation) = try_lane_extract(context, instruction) {
        return operation;
    }
    if let Some(operation) = try_general_register_splat(context, instruction) {
        return operation;
    }
    if let Some(operation) = try_vector_self_splat(context, instruction) {
        return operation;
    }
    create_opaque(context, instruction, "未建模的 SIMD dup/umov")
}

fn try_vector_self_splat(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<MachineOperation> {
    let mnemonic = instruction.normalized_mnemonic();
    let destination = instruction
        .operands
        .first()
        .and_then(|op| op.register.as_ref());
    let source = instruction
        .operands
        .get(1)
        .and_then(|op| op.register.as_ref());
    let destination = destination?;
    let source = source?;
    if mnemonic != "dup"
        || instruction.operands.len() < 2
        || destination.class != RegisterClass::Vector
        || source.class != RegisterClass::Vector
        || source.element_index.is_some()
    {
        return None;
    }

    let element_width = source.element_width;
    if element_width <= 0
        || destination.element_width != element_width
        || destination.width <= element_width
    {
        return None;
    }

    let evidence = Arm64LiftContext::evidence_for(instruction, "vector-lane");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "vector-lane");
    attributes.insert("vector-lane".to_string(), "0".to_string());
    attributes.insert("offset".to_string(), "0".to_string());
    attributes.insert("vector-splat".to_string(), "true".to_string());
    attributes.insert("element-width".to_string(), element_width.to_string());
    if matches!(destination.width, 64 | 128) {
        attributes.insert("vector-width".to_string(), destination.width.to_string());
    }

    let lanes = destination.element_count;
    if lanes > 1 {
        attributes.insert("simd-lanes".to_string(), lanes.to_string());
    }

    Some(emit(
        operation,
        instruction,
        MachineOpcode::Subpiece,
        vec![
            context.read_register(source, &evidence),
            context.constant(0, 32, &evidence),
        ],
        context.write_registers(&[destination.clone()], operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn try_general_register_splat(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<MachineOperation> {
    let mnemonic = instruction.normalized_mnemonic();
    let destination = instruction
        .operands
        .first()
        .and_then(|op| op.register.as_ref());
    let source = instruction
        .operands
        .get(1)
        .and_then(|op| op.register.as_ref());
    let destination = destination?;
    let source = source?;
    let valid_arrangement = (destination.element_width == 8
        && matches!(destination.element_count, 8 | 16))
        || (destination.element_width == 16 && matches!(destination.element_count, 4 | 8))
        || (destination.element_width == 32 && matches!(destination.element_count, 2 | 4))
        || (destination.element_width == 64 && destination.element_count == 2);
    if mnemonic != "dup"
        || instruction.operands.len() < 2
        || destination.class != RegisterClass::Vector
        || !matches!(
            source.class,
            RegisterClass::GeneralPurpose | RegisterClass::Zero
        )
        || !valid_arrangement
    {
        return None;
    }

    let evidence = Arm64LiftContext::evidence_for(instruction, "vector-splat");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "vector-splat");
    attributes.insert("vector-splat".to_string(), "true".to_string());
    attributes.insert(
        "simd-lanes".to_string(),
        destination.element_count.to_string(),
    );
    attributes.insert(
        "element-width".to_string(),
        destination.element_width.to_string(),
    );
    if matches!(destination.width, 64 | 128) {
        attributes.insert("vector-width".to_string(), destination.width.to_string());
    }

    Some(emit(
        operation,
        instruction,
        MachineOpcode::Copy,
        vec![context.read_register(source, &evidence)],
        context.write_registers(&[destination.clone()], operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn try_lane_extract(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<MachineOperation> {
    if instruction.operands.len() < 2 {
        return None;
    }

    let destination = instruction.operands[0].register.as_ref();
    let source = instruction.operands[1].register.as_ref();
    let destination = destination?;
    let source = source?;
    if destination.element_index.is_some()
        || source.element_index.is_none()
        || source.element_width <= 0
    {
        return None;
    }

    let lane = source.element_index.unwrap();
    let mnemonic = instruction.normalized_mnemonic();
    // `mov s1, v0.s[i]` 目的宽度就是元素宽度。
    // `dup v1.4s, v0.s[i]` 目的是整向量：每一条 lane 都是同一个元素。
    // `umov w10, v4.h[i]` / `umov w10, v4.b[i]` 按 ARM64 语义把 8 / 16 位 lane 零扩展进 32 位通用寄存器。
    // HFA 传参只读 lane 0，但 EXT / 向量乘会读全部 lane，不能把广播收成标量。
    let splat = mnemonic == "dup"
        && destination.class == RegisterClass::Vector
        && destination.width > source.element_width;
    let narrow_umov = mnemonic == "umov"
        && destination.class == RegisterClass::GeneralPurpose
        && destination.width == 32
        && matches!(source.element_width, 8 | 16);
    let is_smov = mnemonic == "smov"
        && destination.class == RegisterClass::GeneralPurpose
        && matches!(destination.width, 32 | 64)
        && matches!(source.element_width, 8 | 16 | 32)
        && source.element_width < destination.width;
    if destination.width != source.element_width
        && destination.class != RegisterClass::Vector
        && !narrow_umov
        && !is_smov
    {
        return None;
    }

    let bytes = source.element_width / 8;
    if bytes <= 0 || lane < 0 {
        return None;
    }

    let offset = lane * bytes;
    let evidence = Arm64LiftContext::evidence_for(instruction, "vector-lane");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "vector-lane");
    attributes.insert("vector-lane".to_string(), lane.to_string());
    attributes.insert("offset".to_string(), offset.to_string());
    attributes.insert(
        "element-width".to_string(),
        source.element_width.to_string(),
    );
    if is_smov {
        attributes.insert("sign-extend".to_string(), "true".to_string());
    }
    if splat {
        attributes.insert("vector-splat".to_string(), "true".to_string());
        if destination.element_count > 1 {
            attributes.insert(
                "simd-lanes".to_string(),
                destination.element_count.to_string(),
            );
        }
    }
    Some(emit(
        operation,
        instruction,
        MachineOpcode::Subpiece,
        vec![
            context.read_register(source, &evidence),
            context.constant(offset as u64, 32, &evidence),
        ],
        context.write_registers(&[destination.clone()], operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn try_parse_element_list(instruction: &DecodedInstruction) -> Option<(Register, i32)> {
    let text = instruction
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Other)
        .and_then(|operand| operand.text.as_deref())?;
    if text.trim().is_empty() || text.contains(',') {
        return None;
    }

    let open = index_of(text, b'{', 0);
    let dot = index_of(text, b'.', open + 1);
    let close = index_of(text, b'}', dot + 1);
    let bracket = index_of(text, b'[', close + 1);
    let bracket_end = index_of(text, b']', bracket + 1);
    if open < 0 || dot <= open || close <= dot || bracket <= close || bracket_end <= bracket {
        return None;
    }

    let lane: i32 = text[(bracket + 1) as usize..bracket_end as usize]
        .trim()
        .parse()
        .ok()?;
    if lane < 0 {
        return None;
    }

    let name = &text[(open + 1) as usize..dot as usize];
    if name.len() < 2 {
        return None;
    }
    let first = name.as_bytes()[0];
    if first != b'v' && first != b'V' {
        return None;
    }
    let index: i32 = name[1..].parse().ok()?;
    if index < 0 {
        return None;
    }

    let element_width = match &text[(dot + 1) as usize..close as usize] {
        "b" | "B" => 8,
        "h" | "H" => 16,
        "s" | "S" => 32,
        "d" | "D" => 64,
        _ => 0,
    };
    if element_width == 0 {
        return None;
    }

    Some((
        Register::full(
            name,
            128,
            RegisterClass::Vector,
            index,
            Some(lane),
            element_width,
            0,
        ),
        lane,
    ))
}

fn create_vector_element_load(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<MachineOperation> {
    let (lane_register, lane) = try_parse_element_list(instruction)?;

    let memory = instruction
        .operands
        .iter()
        .find_map(|operand| operand.memory.as_ref())?;
    let base_register = memory.base.as_ref()?;

    let evidence = Arm64LiftContext::evidence_for(instruction, "vector-element-load");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "vector-element-load");
    attributes.insert("vector-lane".to_string(), lane.to_string());
    attributes.insert("vector-insert".to_string(), "true".to_string());
    attributes.insert("memory-element".to_string(), "true".to_string());
    attributes.insert(
        "element-width".to_string(),
        lane_register.element_width.to_string(),
    );
    if memory.displacement != 0 {
        attributes.insert("displacement".to_string(), memory.displacement.to_string());
    }

    let whole = Register {
        element_index: None,
        ..lane_register.clone()
    };
    let mut inputs: Vec<ValueId> = Vec::new();
    inputs.push(context.read_register(&whole, &evidence));
    inputs.push(context.read_register(base_register, &evidence));
    if let Some(index) = memory.index.as_ref() {
        attributes.insert("indexInput".to_string(), "2".to_string());
        attributes.insert("index-shift".to_string(), memory.shift.to_string());
        if memory.extend_kind != OperandShiftKind::None {
            attributes.insert(
                "index-extend".to_string(),
                shift_kind_str(memory.extend_kind).to_string(),
            );
        }

        inputs.push(context.read_register(index, &evidence));
    }

    // 后变址单元素 NEON 读（`ld1 {v0.s}[1], [x8], #4` / `[x8], x9`）：内存操作数之后的步长立即数或寄存器。
    let memory_operand_index = operand_index_of_kind(instruction, OperandKind::Memory);
    let post_operand = if memory_operand_index >= 0
        && (memory_operand_index as usize) + 1 < instruction.operands.len()
    {
        instruction.operands.get(memory_operand_index as usize + 1)
    } else {
        None
    };
    let post_reg = post_operand.and_then(|operand| {
        if operand.kind == OperandKind::Register {
            operand
                .register
                .as_ref()
                .filter(|reg| reg.class == RegisterClass::GeneralPurpose)
        } else {
            None
        }
    });
    let post_imm = post_operand
        .filter(|operand| operand.kind == OperandKind::Immediate)
        .and_then(|operand| operand.immediate);
    if let Some(post_reg) = post_reg {
        attributes.insert("post-index-reg-input".to_string(), inputs.len().to_string());
        inputs.push(context.read_register(post_reg, &evidence));
    } else if let Some(step) = post_imm {
        attributes.insert("post-index-step".to_string(), step.to_string());
        attributes.insert("writeback-offset".to_string(), step.to_string());
    }

    let mut destination: Vec<Register> = Vec::new();
    destination.push(whole.clone());
    if has_write_back(instruction) || post_reg.is_some() || post_imm.is_some() {
        attributes.insert("writeback".to_string(), "true".to_string());
        if post_reg.is_none() && post_imm.is_none() {
            let default_step = (lane_register.element_width / 8).to_string();
            attributes.insert("post-index-step".to_string(), default_step.clone());
            attributes.insert("writeback-offset".to_string(), default_step);
        }

        if has_write_back(instruction) {
            add_write_back_register(instruction, &mut destination);
        } else if !destination
            .iter()
            .any(|existing| existing.canonical_name() == base_register.canonical_name())
        {
            destination.push(base_register.clone());
        }
    }

    Some(emit(
        operation,
        instruction,
        MachineOpcode::Piece,
        inputs,
        context.write_registers(&destination, operation, &evidence),
        Some(context.memory()),
        None,
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn create_memory_fence(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    mnemonic: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "memory-fence");
    let mut attributes = attributes(instruction, "memory-fence");
    attributes.insert("memory.fence".to_string(), mnemonic.to_string());
    emit(
        context.next_operation(),
        instruction,
        MachineOpcode::Opaque,
        Vec::new(),
        Vec::new(),
        Some(context.memory()),
        Some(context.advance_memory()),
        Some(MemoryRegion::UnknownHeap),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_pure_float_opaque(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    family: &str,
) -> MachineOperation {
    let mut operation = create_pure_opaque(context, instruction, family, DataFlags::default());
    let mut dict: IndexMap<String, String> = IndexMap::new();
    let sources: Vec<Operand> = instruction.operands.iter().skip(1).cloned().collect();
    annotate_float_source_width(&sources, &mut dict);
    for (key, value) in dict {
        Arc::make_mut(&mut operation.attributes)
            .insert(Arc::from(key), Arc::from(value));
    }

    operation
}

fn create_replicating_load(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<MachineOperation> {
    let (register, lanes, element_width) = try_parse_arranged_list(instruction)?;

    let memory_operand_index = operand_index_of_kind(instruction, OperandKind::Memory);
    let memory = if memory_operand_index >= 0 {
        instruction.operands[memory_operand_index as usize]
            .memory
            .as_ref()
    } else {
        None
    };
    let memory = memory?;
    let base_register = memory.base.as_ref()?;
    if memory.index.is_some() || memory.write_back || memory.displacement != 0 {
        return None;
    }

    let post_operand = if (memory_operand_index as usize) + 1 < instruction.operands.len() {
        instruction.operands.get(memory_operand_index as usize + 1)
    } else {
        None
    };
    let post_reg = post_operand.and_then(|operand| {
        if operand.kind == OperandKind::Register {
            operand
                .register
                .as_ref()
                .filter(|reg| reg.class == RegisterClass::GeneralPurpose)
        } else {
            None
        }
    });
    let post_imm = post_operand
        .filter(|operand| operand.kind == OperandKind::Immediate)
        .and_then(|operand| operand.immediate);
    let has_post_index = memory.post_indexed || post_reg.is_some() || post_imm.is_some();

    let evidence = Arm64LiftContext::evidence_for(instruction, "load");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "load");
    attributes.insert("addressInput".to_string(), "0".to_string());
    attributes.insert("base-register".to_string(), base_register.canonical_name());
    attributes.insert("size".to_string(), (element_width / 8).to_string());
    attributes.insert("displacement".to_string(), "0".to_string());
    attributes.insert("vector-splat".to_string(), "true".to_string());
    attributes.insert("simd-lanes".to_string(), lanes.to_string());
    attributes.insert("element-width".to_string(), element_width.to_string());
    attributes.insert("vector-width".to_string(), register.width.to_string());

    let mut inputs: Vec<ValueId> = Vec::new();
    inputs.push(context.read_register(base_register, &evidence));
    let mut destinations: Vec<Register> = Vec::new();
    destinations.push(register.clone());
    if has_post_index {
        attributes.insert("writeback".to_string(), "true".to_string());
        if let Some(post_reg) = post_reg {
            attributes.insert("post-index-reg-input".to_string(), inputs.len().to_string());
            inputs.push(context.read_register(post_reg, &evidence));
        } else {
            let step = post_imm.unwrap_or((element_width / 8) as i64);
            attributes.insert("post-index-step".to_string(), step.to_string());
            attributes.insert("writeback-offset".to_string(), step.to_string());
        }

        if destinations
            .iter()
            .all(|existing| existing.canonical_name() != base_register.canonical_name())
        {
            destinations.push(base_register.clone());
        }
    }

    Some(emit(
        operation,
        instruction,
        MachineOpcode::Load,
        inputs,
        context.write_registers(&destinations, operation, &evidence),
        Some(context.memory()),
        None,
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn try_parse_arranged_list(instruction: &DecodedInstruction) -> Option<(Register, i32, i32)> {
    let text = instruction
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Other)
        .and_then(|operand| operand.text.as_deref())?;
    if text.trim().is_empty() || text.contains(',') || text.contains('[') {
        return None;
    }

    let inner = text
        .trim()
        .trim_start_matches('{')
        .trim_end_matches('}')
        .trim();
    let dot = index_of(inner, b'.', 0);
    if dot < 2 {
        return None;
    }
    let first = inner.as_bytes()[0];
    if first != b'v' && first != b'V' {
        return None;
    }
    let index: i32 = inner[1..dot as usize].parse().ok()?;
    if !(0..=31).contains(&index) {
        return None;
    }

    let (lanes, element_width) = match inner[(dot + 1) as usize..].to_lowercase().as_str() {
        "8b" => (8, 8),
        "16b" => (16, 8),
        "4h" => (4, 16),
        "8h" => (8, 16),
        "2s" => (2, 32),
        "4s" => (4, 32),
        "1d" => (1, 64),
        "2d" => (2, 64),
        _ => (0, 0),
    };
    if lanes == 0 {
        return None;
    }

    Some((
        Register::full(
            format!("v{index}"),
            lanes * element_width,
            RegisterClass::Vector,
            index,
            None,
            element_width,
            lanes,
        ),
        lanes,
        element_width,
    ))
}

fn create_vector_element_store(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<MachineOperation> {
    let (lane_register, lane) = try_parse_element_list(instruction)?;
    if !matches!(lane_register.element_width, 8 | 16 | 32 | 64) {
        return None;
    }

    let memory_operand_index = operand_index_of_kind(instruction, OperandKind::Memory);
    let memory = if memory_operand_index >= 0 {
        instruction.operands[memory_operand_index as usize]
            .memory
            .as_ref()
    } else {
        None
    };
    let memory = memory?;
    let base_register = memory.base.as_ref()?;
    if memory.write_back {
        return None;
    }

    let post_operand = if (memory_operand_index as usize) + 1 < instruction.operands.len() {
        instruction.operands.get(memory_operand_index as usize + 1)
    } else {
        None
    };
    let post_reg = post_operand.and_then(|operand| {
        if operand.kind == OperandKind::Register {
            operand
                .register
                .as_ref()
                .filter(|reg| reg.class == RegisterClass::GeneralPurpose)
        } else {
            None
        }
    });
    let post_imm = post_operand
        .filter(|operand| operand.kind == OperandKind::Immediate)
        .and_then(|operand| operand.immediate);
    let has_post_index = memory.post_indexed || post_reg.is_some() || post_imm.is_some();

    let evidence = Arm64LiftContext::evidence_for(instruction, "vector-element-store");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "store");
    attributes.insert("vector-lane".to_string(), lane.to_string());
    attributes.insert(
        "element-width".to_string(),
        lane_register.element_width.to_string(),
    );
    attributes.insert("valueInput".to_string(), "0".to_string());
    attributes.insert("addressInput".to_string(), "1".to_string());
    attributes.insert(
        "size".to_string(),
        (lane_register.element_width / 8).to_string(),
    );
    attributes.insert("displacement".to_string(), memory.displacement.to_string());
    attributes.insert("base-register".to_string(), base_register.canonical_name());
    if memory.index.is_some() {
        attributes.insert("indexInput".to_string(), "2".to_string());
        attributes.insert("index-shift".to_string(), memory.shift.to_string());
        if memory.extend_kind != OperandShiftKind::None {
            attributes.insert(
                "index-extend".to_string(),
                shift_kind_str(memory.extend_kind).to_string(),
            );
        }
    }

    let mut inputs: Vec<ValueId> = Vec::new();
    let whole = Register {
        element_index: None,
        ..lane_register.clone()
    };
    inputs.push(context.read_register(&whole, &evidence));
    inputs.push(context.read_register(base_register, &evidence));
    if let Some(index) = memory.index.as_ref() {
        inputs.push(context.read_register(index, &evidence));
    }

    if memory.displacement != 0 {
        inputs.push(context.constant(memory.displacement as u64, 64, &evidence));
    }

    let mut destinations: Vec<Register> = Vec::new();
    if has_post_index {
        attributes.insert("writeback".to_string(), "true".to_string());
        if let Some(post_reg) = post_reg {
            attributes.insert("post-index-reg-input".to_string(), inputs.len().to_string());
            inputs.push(context.read_register(post_reg, &evidence));
        } else {
            let step = post_imm.unwrap_or((lane_register.element_width / 8) as i64);
            attributes.insert("post-index-step".to_string(), step.to_string());
            attributes.insert("writeback-offset".to_string(), step.to_string());
        }

        destinations.push(base_register.clone());
    }

    Some(emit(
        operation,
        instruction,
        MachineOpcode::Store,
        inputs,
        context.write_registers(&destinations, operation, &evidence),
        Some(context.memory()),
        Some(context.advance_memory()),
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn create_vector_structure_memory(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    is_load: bool,
) -> Option<MachineOperation> {
    let registers = parse_vector_register_list(instruction);
    if registers.is_empty() {
        return None;
    }

    let memory = instruction
        .operands
        .iter()
        .find_map(|operand| operand.memory.as_ref())?;
    let base_register = memory.base.as_ref()?;

    let family = if is_load {
        "vector-structure-load"
    } else {
        "vector-structure-store"
    };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, family);
    attributes.insert("base-register".to_string(), base_register.canonical_name());
    attributes.insert("vector-count".to_string(), registers.len().to_string());

    let mut inputs: Vec<ValueId> = Vec::new();
    if !is_load {
        for reg in &registers {
            inputs.push(context.read_register(reg, &evidence));
        }
    } else {
        let element_write = instruction
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Other)
            .and_then(|operand| operand.text.as_ref())
            .map_or(false, |text| text.contains('['));
        // 按元素写入的多结构 load（如 ld2 {v0.s, v1.s}[0], [x0]）保留目标向量其余 lane，需先读旧值。
        if element_write {
            for reg in &registers {
                inputs.push(context.read_register(reg, &evidence));
            }
        }
    }

    inputs.push(context.read_register(base_register, &evidence));
    if let Some(index_reg) = memory.index.as_ref() {
        inputs.push(context.read_register(index_reg, &evidence));
    }

    // 后变址寄存器增量（如 `ld2 {v0.4s, v1.4s}, [x0], x1` 或 `[x0], #32`）。
    let post_reg = if instruction.operands.len() >= 3 {
        instruction
            .operands
            .last()
            .and_then(|operand| operand.register.as_ref())
    } else {
        None
    };
    let post_imm = if instruction.operands.len() >= 3
        && instruction
            .operands
            .last()
            .map_or(false, |operand| operand.kind == OperandKind::Immediate)
    {
        instruction
            .operands
            .last()
            .and_then(|operand| operand.immediate)
    } else {
        None
    };
    if let Some(post_reg) = post_reg {
        if !registers
            .iter()
            .any(|reg| reg.canonical_name() == post_reg.canonical_name())
        {
            inputs.push(context.read_register(post_reg, &evidence));
        }
    }

    let mut outputs: Vec<Register> = Vec::new();
    if is_load {
        outputs.extend(registers.iter().cloned());
    }

    if has_write_back(instruction) || post_reg.is_some() || post_imm.is_some() {
        attributes.insert("writeback".to_string(), "true".to_string());
        outputs.push(base_register.clone());
    }

    let mem_in = context.memory();
    let mem_out = if is_load {
        None
    } else {
        Some(context.advance_memory())
    };
    Some(emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        context.write_registers(&outputs, operation, &evidence),
        Some(mem_in),
        mem_out,
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

fn parse_vector_register_list(instruction: &DecodedInstruction) -> Vec<Register> {
    let text = instruction
        .operands
        .iter()
        .find(|operand| {
            operand.kind == OperandKind::Other
                && operand
                    .text
                    .as_ref()
                    .map_or(false, |text| !text.trim().is_empty() && text.contains('{'))
        })
        .and_then(|operand| operand.text.as_deref());
    match text {
        Some(text) => Arm64LiftSemantics::parse_vector_register_list_from_text(text),
        None => Vec::new(),
    }
}

fn try_parse_vector_register_token(token: &str) -> Option<Register> {
    let dot = index_of(token, b'.', 0);
    let name = if dot > 0 {
        token[..dot as usize].trim()
    } else {
        token.trim()
    };
    if name.len() < 2 {
        return None;
    }
    let bytes = name.as_bytes();
    if bytes[0] != b'v' && bytes[0] != b'V' {
        return None;
    }
    let index: i32 = name[1..].parse().ok()?;
    if !(0..=31).contains(&index) {
        return None;
    }

    let arrangement = if dot > 0 {
        token[(dot + 1) as usize..].trim().to_lowercase()
    } else {
        String::new()
    };
    let (width, elem_width) = match arrangement.as_str() {
        "8b" => (64, 8),
        "16b" => (128, 8),
        "4h" => (64, 16),
        "8h" => (128, 16),
        "2s" => (64, 32),
        "4s" => (128, 32),
        "1d" => (64, 64),
        "2d" => (128, 64),
        "b" => (128, 8),
        "h" => (128, 16),
        "s" => (128, 32),
        "d" => (128, 64),
        _ => (128, 0),
    };
    Some(Register::full(
        format!("v{index}"),
        width,
        RegisterClass::Vector,
        index,
        None,
        elem_width,
        0,
    ))
}

fn try_lane_insert(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> Option<MachineOperation> {
    if instruction.operands.len() < 2 {
        return None;
    }

    let destination = instruction.operands[0].register.as_ref();
    let source = instruction.operands[1].register.as_ref();
    let destination = destination?;
    let source = source?;
    if destination.element_index.is_none() || destination.element_width <= 0 {
        return None;
    }

    let lane = destination.element_index.unwrap();
    if lane < 0 {
        return None;
    }

    let evidence = Arm64LiftContext::evidence_for(instruction, "vector-insert");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "vector-insert");
    attributes.insert("vector-lane".to_string(), lane.to_string());
    attributes.insert("vector-insert".to_string(), "true".to_string());
    // lane 宽随目的寄存器的元素（`ins v4.s[1], v1.s[1]` 是 32 位、`mov v0.d[1], v1.d[0]` 是 64 位）：
    // 插入值的类型照抄源寄存器整体，分不出是哪一种。
    attributes.insert(
        "element-width".to_string(),
        destination.element_width.to_string(),
    );
    if let Some(source_lane) = source.element_index {
        if source_lane >= 0 {
            attributes.insert("source-lane".to_string(), source_lane.to_string());
        }
    }

    Some(emit(
        operation,
        instruction,
        MachineOpcode::Piece,
        vec![
            context.read_register(destination, &evidence),
            context.read_register(source, &evidence),
        ],
        context.write_registers(&[destination.clone()], operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn create_data(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    opcode: MachineOpcode,
    family: &str,
    flags: DataFlags,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let destination = destination_registers(instruction, 1);
    let mut input_builder: Vec<ValueId> = Vec::new();
    if flags.implicit_zero {
        let width = destination.first().map(|reg| reg.width).unwrap_or(64);
        input_builder.push(context.constant(0, width, &evidence));
    }

    if flags.read_destination && !destination.is_empty() {
        input_builder.push(context.read_register(&destination[0], &evidence));
    }

    let source_base = input_builder.len() as i32;
    let rest: Vec<Operand> = instruction.operands.iter().skip(1).cloned().collect();
    input_builder.extend(context.read_operands(&rest, &evidence));
    // Exarmo's FlagEffect gives the exact NZCV reads/writes from Arm's
    // pseudocode; the mnemonic heuristic is only the fallback for synthetic
    // instructions without decoder metadata.
    let (writes_flags, reads_flags) = if instruction.has_exarmo_metadata() {
        let condition_flags: u8 = if instruction.condition == ConditionCode::None {
            0
        } else {
            0b1111
        };
        (
            instruction.flags_writes != 0,
            (instruction.flags_reads & !condition_flags) != 0,
        )
    } else {
        (flags.writes_flags, flags.reads_flags)
    };
    if reads_flags {
        input_builder.push(context.read_flags(&evidence));
    }

    let mut output_builder: Vec<ValueId> = Vec::new();
    output_builder.extend(context.write_registers(&destination, operation, &evidence));
    if writes_flags {
        output_builder.push(context.write_flags(operation, &evidence));
    }

    let mut attributes = attributes(instruction, family);
    annotate_simd(instruction, &destination, source_base, &mut attributes);
    if matches!(
        opcode,
        MachineOpcode::FloatAdd
            | MachineOpcode::FloatSubtract
            | MachineOpcode::FloatNegate
            | MachineOpcode::FloatMultiply
            | MachineOpcode::FloatDivide
            | MachineOpcode::FloatConvert
    ) {
        let sources: Vec<Operand> = instruction.operands.iter().skip(1).cloned().collect();
        annotate_float_source_width(&sources, &mut attributes);
    }

    if flags.invert_right {
        attributes.insert("invert-rhs".to_string(), "true".to_string());
    }

    if Arm64LiftContext::has_immediate_shift(&instruction.operands) {
        attributes.insert("immediate-shift".to_string(), "true".to_string());
    }

    if writes_flags {
        attributes.insert("writes-flags".to_string(), "true".to_string());
    }

    emit(
        operation,
        instruction,
        opcode,
        input_builder,
        output_builder,
        None,
        None,
        None,
        attributes,
        evidence,
        Arm64LiftContext::extract_register_modifier(&instruction.operands),
    )
}

fn create_pure_opaque(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    family: &str,
    flags: DataFlags,
) -> MachineOperation {
    let mut operation = create_data(
        context,
        instruction,
        MachineOpcode::Opaque,
        family,
        DataFlags {
            writes_flags: flags.writes_flags,
            reads_flags: flags.reads_flags,
            read_destination: flags.read_destination,
            implicit_zero: flags.implicit_zero,
            invert_right: false,
        },
    );
    Arc::make_mut(&mut operation.attributes)
        .insert(Arc::from("memory.effects"), Arc::from("none"));
    operation
}

fn create_implicit_pac_op(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    mnemonic: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "pac-implicit");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "pac-implicit");
    attributes.insert("memory.effects".to_string(), "none".to_string());
    let x16 = Register::full("x16", 64, RegisterClass::GeneralPurpose, 16, None, 0, 0);
    let x17 = Register::full("x17", 64, RegisterClass::GeneralPurpose, 17, None, 0, 0);
    let x30 = Register::full("x30", 64, RegisterClass::GeneralPurpose, 30, None, 0, 0);
    let inputs = if mnemonic == "xpaclri" {
        vec![context.read_register(&x30, &evidence)]
    } else {
        vec![
            context.read_register(&x17, &evidence),
            context.read_register(&x16, &evidence),
        ]
    };
    let outputs = if mnemonic == "xpaclri" {
        context.write_registers(&[x30], operation, &evidence)
    } else {
        context.write_registers(&[x17], operation, &evidence)
    };
    emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        outputs,
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_flag_or_system_op(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    mnemonic: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "flags-system");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "flags-system");
    attributes.insert("memory.effects".to_string(), "none".to_string());
    if mnemonic == "mrs" {
        let dst = destination_registers(instruction, 1);
        let reads_nzcv = instruction.operands.iter().skip(1).any(|op| {
            op.text
                .as_ref()
                .map_or(false, |text| text.trim().eq_ignore_ascii_case("nzcv"))
                || op
                    .register
                    .as_ref()
                    .map_or(false, |reg| reg.class == RegisterClass::Flags)
        });
        let mrs_inputs = if reads_nzcv {
            vec![context.read_flags(&evidence)]
        } else {
            Vec::new()
        };
        return emit(
            operation,
            instruction,
            MachineOpcode::Opaque,
            mrs_inputs,
            context.write_registers(&dst, operation, &evidence),
            None,
            None,
            None,
            attributes,
            evidence,
            OperandModifier::none(),
        );
    }

    if mnemonic == "msr" {
        let writes_nzcv = !instruction.operands.is_empty()
            && (instruction.operands[0]
                .text
                .as_ref()
                .map_or(false, |text| text.trim().eq_ignore_ascii_case("nzcv"))
                || instruction.operands[0]
                    .register
                    .as_ref()
                    .map_or(false, |reg| reg.class == RegisterClass::Flags));
        let rest: Vec<Operand> = instruction.operands.iter().skip(1).cloned().collect();
        let msr_inputs = context.read_operands(&rest, &evidence);
        let msr_outputs = if writes_nzcv {
            vec![context.write_flags(operation, &evidence)]
        } else {
            Vec::new()
        };
        if writes_nzcv {
            attributes.insert("writes-flags".to_string(), "true".to_string());
        }

        return emit(
            operation,
            instruction,
            MachineOpcode::Opaque,
            msr_inputs,
            msr_outputs,
            None,
            None,
            None,
            attributes,
            evidence,
            OperandModifier::none(),
        );
    }

    // setf8/setf16 读源寄存器并仅写 NZCV；rmif/cfinv/axflag/xaflag 读（及可能操作数）并写 NZCV。
    let mut inputs: Vec<ValueId> = Vec::new();
    if matches!(mnemonic, "rmif" | "cfinv" | "axflag" | "xaflag") {
        inputs.push(context.read_flags(&evidence));
    }

    inputs.extend(context.read_operands(&instruction.operands, &evidence));
    attributes.insert("writes-flags".to_string(), "true".to_string());
    emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        vec![context.write_flags(operation, &evidence)],
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_data_cache_op(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "cache-memory");
    let operation = context.next_operation();
    let attributes = attributes(instruction, "cache-memory");
    let inputs = context.read_operands(&instruction.operands, &evidence);
    let mem_in = context.memory();
    let mem_out = context.advance_memory();
    emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        Vec::new(),
        Some(mem_in),
        Some(mem_out),
        Some(MemoryRegion::UnknownHeap),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_supervisor_call_op(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    mnemonic: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, mnemonic);
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, mnemonic);
    attributes.insert(
        "clobbers".to_string(),
        "x0-x18,x30,v0-v7,v16-v31,nzcv,memory".to_string(),
    );
    let mut inputs: Vec<ValueId> = Vec::new();
    inputs.extend(context.read_call_arguments(&evidence));
    inputs.extend(context.read_operands(&instruction.operands, &evidence));
    let mem_in = context.memory();
    let mem_out = context.advance_memory();
    emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        context.clobber_caller_saved(operation, &evidence),
        Some(mem_in),
        Some(mem_out),
        Some(MemoryRegion::UnknownHeap),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn is_mops_memory_mnemonic(mnemonic: &str) -> bool {
    mnemonic.starts_with("cpy")
        || matches!(
            mnemonic,
            "setp"
                | "setm"
                | "sete"
                | "setpn"
                | "setmn"
                | "seten"
                | "setpt"
                | "setmt"
                | "setet"
                | "setptn"
                | "setmtn"
                | "setetn"
                | "setgp"
                | "setgm"
                | "setge"
                | "setgpn"
                | "setgmn"
                | "setgen"
                | "setgpt"
                | "setgmt"
                | "setget"
                | "setgptn"
                | "setgmtn"
                | "setgetn"
        )
}

fn create_mops_memory_op(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    mnemonic: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "mops-memory");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "mops-memory");
    attributes.insert("writeback".to_string(), "true".to_string());
    attributes.insert("writes-flags".to_string(), "true".to_string());
    let inputs = context.read_operands(&instruction.operands, &evidence);
    let last_operand = instruction.operands.last();
    let mut dest_builder: Vec<Register> = Vec::new();
    for op in &instruction.operands {
        let mem_base = op.memory.as_ref().and_then(|memory| memory.base.as_ref());
        if let Some(mem_base) = mem_base {
            if dest_builder
                .iter()
                .all(|reg| reg.canonical_name() != mem_base.canonical_name())
            {
                dest_builder.push(mem_base.clone());
            }
        } else if let Some(reg) = op
            .register
            .as_ref()
            .filter(|reg| reg.class == RegisterClass::GeneralPurpose)
        {
            if !mnemonic.starts_with("set")
                && dest_builder
                    .iter()
                    .all(|item| item.canonical_name() != reg.canonical_name())
            {
                dest_builder.push(reg.clone());
            } else if mnemonic.starts_with("set")
                && Some(op) == last_operand
                && dest_builder
                    .iter()
                    .all(|item| item.canonical_name() != reg.canonical_name())
            {
                // set* [Xd]!, Xn!, Xs — 仅 Xd 与 Xn 被原地修改（Xs 是填充字节值不被改写）。
                continue;
            }

            if mnemonic.starts_with("set")
                && dest_builder
                    .iter()
                    .all(|item| item.canonical_name() != reg.canonical_name())
            {
                dest_builder.push(reg.clone());
            }
        }
    }

    let mut outputs: Vec<ValueId> = Vec::new();
    outputs.extend(context.write_registers(&dest_builder, operation, &evidence));
    outputs.push(context.write_flags(operation, &evidence));
    let mem_in = context.memory();
    let mem_out = context.advance_memory();
    emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        outputs,
        Some(mem_in),
        Some(mem_out),
        Some(MemoryRegion::UnknownHeap),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

// ---------------------------------------------------------------------------
// Compare / select / condition families.
// ---------------------------------------------------------------------------

fn create_compare(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    family: &str,
    is_add: bool,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, family);
    if is_add {
        attributes.insert("comparison-operation".to_string(), "add".to_string());
    } else if instruction.normalized_mnemonic() == "tst" {
        attributes.insert("comparison-operation".to_string(), "and".to_string());
    }

    if Arm64LiftContext::has_immediate_shift(&instruction.operands) {
        attributes.insert("immediate-shift".to_string(), "true".to_string());
    }

    emit(
        operation,
        instruction,
        MachineOpcode::Compare,
        context.read_operands(&instruction.operands, &evidence),
        vec![context.write_flags(operation, &evidence)],
        None,
        None,
        None,
        attributes,
        evidence,
        Arm64LiftContext::extract_register_modifier(&instruction.operands),
    )
}

fn create_float_compare(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "float-compare");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "float-compare");
    annotate_float_source_width(&instruction.operands, &mut attributes);
    emit(
        operation,
        instruction,
        MachineOpcode::FloatCompare,
        context.read_operands(&instruction.operands, &evidence),
        vec![context.write_flags(operation, &evidence)],
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

/// `ccmp Wn, Wm/#imm, #nzcv, cond`：条件成立则像 `cmp` 一样写 NZCV，
/// 否则把 4 位立即数写进 NZCV。不写通用寄存器。最后一颗立即数是 NZCV，
/// 前面那颗（如果有）才是比较立即数。
fn create_integer_conditional_compare(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let mut last_immediate = -1i32;
    for (index, operand) in instruction.operands.iter().enumerate() {
        if operand.kind == OperandKind::Immediate {
            last_immediate = index as i32;
        }
    }

    let mut compare: Vec<Operand> = Vec::new();
    for (index, operand) in instruction.operands.iter().enumerate() {
        if index as i32 == last_immediate || operand.kind == OperandKind::Condition {
            continue;
        }

        if matches!(operand.kind, OperandKind::Register | OperandKind::Immediate) {
            compare.push(operand.clone());
        }
    }

    if compare.len() != 2 {
        return create_opaque(context, instruction, "未实现的 ARM64 指令族");
    }

    let evidence = Arm64LiftContext::evidence_for(instruction, "integer-conditional-compare");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "integer-conditional-compare");
    if matches!(instruction.normalized_mnemonic().as_str(), "ccmn" | "ccmne") {
        attributes.insert("comparison-operation".to_string(), "add".to_string());
    }

    if last_immediate >= 0 {
        if let Some(nzcv) = instruction.operands[last_immediate as usize].immediate {
            attributes.insert("nzcv-immediate".to_string(), nzcv.to_string());
        }
    }

    let mut inputs: Vec<ValueId> = vec![context.read_flags(&evidence)];
    inputs.extend(context.read_operands(&compare, &evidence));
    emit(
        operation,
        instruction,
        MachineOpcode::Compare,
        inputs,
        vec![context.write_flags(operation, &evidence)],
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

/// `fccmp Sn, Sm, #nzcv, cond`：条件成立则像 `fcmp` 一样写 NZCV，
/// 否则把立即数写进 NZCV。不写浮点寄存器——把 `Sn` 当目的会毁掉后几个 HFA lane。
fn create_float_conditional_compare(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "float-conditional-compare");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "float-conditional-compare");
    let nzcv = instruction
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Immediate)
        .and_then(|operand| operand.immediate);
    if let Some(encoded) = nzcv {
        attributes.insert("nzcv-immediate".to_string(), encoded.to_string());
    }

    let floats: Vec<Operand> = instruction
        .operands
        .iter()
        .filter(|operand| operand.register.is_some())
        .take(2)
        .cloned()
        .collect();
    annotate_float_source_width(&floats, &mut attributes);
    let mut inputs: Vec<ValueId> = vec![context.read_flags(&evidence)];
    inputs.extend(context.read_operands(&floats, &evidence));
    emit(
        operation,
        instruction,
        MachineOpcode::FloatCompare,
        inputs,
        vec![context.write_flags(operation, &evidence)],
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

/// `fmov s0, #1.0` 的源操作数是十进制小数，整数立即数解析不了它，于是这条指令原本
/// 一个输入都没有，只剩下 `Invoke<float>("copy")`。寄存器里放的本来就是编码后的位串，
/// 按目的寄存器宽度算出 float/double 的位，就还原成常量。
/// `fmov d0, x8` 是同一件事：100.0 不在 FMOV 立即数集合里，先 `mov xn, #位型`。
fn create_float_move(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let destination = instruction
        .operands
        .first()
        .and_then(|op| op.register.as_ref());
    let destination = match destination {
        Some(destination) if instruction.operands.len() >= 2 => destination,
        _ => {
            return create_data(
                context,
                instruction,
                MachineOpcode::Copy,
                "move",
                DataFlags::default(),
            );
        }
    };

    // 向量形式 `fmov v2.2s, #1.0` / `fmov v2.4s, #1.0`：立即数按 32 位通道编码、铺满每一条 lane（与 movi 的通道广播同一约定）。
    // 按寄存器总宽编码会写成 double 的位型 0x3FF0000000000000：lane 0 成了 0f、lane 1 成了 1.875f
    // （ScreenSpaceOutline.ComputeComposeRect 返回的 `new Vector4(0f, 0f, 1f, 1f)` 后两个分量）。
    // `fmov v0.2d, #1.0` 同理是两条 64 位 lane 各一个 1.0（g3 LevelInfo 构造的 `stur q0, [x19, #0x58]` 一次给两个相邻的 double 字段赋 1.0），
    // 只按 double 编码就丢了第二条 lane。
    let splat = destination.class == RegisterClass::Vector
        && ((destination.element_width == 16 && matches!(destination.element_count, 4 | 8))
            || (destination.element_width == 32 && matches!(destination.element_count, 2 | 4))
            || (destination.element_width == 64 && destination.element_count == 2));
    let lane_width = if splat {
        destination.element_width
    } else {
        destination.width
    };
    if let Some(bits) = float_immediate_bits(&instruction.operands[1], lane_width) {
        let evidence = Arm64LiftContext::evidence_for(instruction, "float-move");
        let operation = context.next_operation();
        let mut attributes = attributes(instruction, "float-move");
        attributes.insert("float-immediate".to_string(), lane_width.to_string());
        if splat {
            attributes.insert("vector-splat".to_string(), "true".to_string());
            attributes.insert(
                "simd-lanes".to_string(),
                destination.element_count.to_string(),
            );
            attributes.insert(
                "element-width".to_string(),
                destination.element_width.to_string(),
            );
            attributes.insert("vector-width".to_string(), destination.width.to_string());
        }

        return emit(
            operation,
            instruction,
            MachineOpcode::Copy,
            vec![context.constant(bits, lane_width, &evidence)],
            context.write_registers(&[destination.clone()], operation, &evidence),
            None,
            None,
            None,
            attributes,
            evidence,
            OperandModifier::none(),
        );
    }

    // `mov x8, #0x4059000000000000` + `fmov d0, x8`：100.0 这类不在 FMOV
    // 立即数集合里，编译器走 GPR 位串再搬进 SIMD。目的是浮点寄存器，位串就是编码。
    // 注意 `fmov v0.d[1], x8` / `fmov v0.d[1], xzr` 只写高 64 位 lane，绝不能发整寄存器 Copy 覆盖 v0.d[0]！
    let source = instruction.operands[1].register.as_ref();
    if destination.class == RegisterClass::Vector
        && destination.element_index.is_some()
        && destination.element_width > 0
    {
        if let Some(source) = source {
            if matches!(
                source.class,
                RegisterClass::GeneralPurpose | RegisterClass::Zero
            ) {
                let dst_lane = destination.element_index.unwrap();
                let evidence = Arm64LiftContext::evidence_for(instruction, "vector-insert");
                let operation = context.next_operation();
                let mut attributes = attributes(instruction, "vector-insert");
                attributes.insert("vector-lane".to_string(), dst_lane.to_string());
                attributes.insert("vector-insert".to_string(), "true".to_string());
                attributes.insert(
                    "element-width".to_string(),
                    destination.element_width.to_string(),
                );
                let whole = Register {
                    element_index: None,
                    ..destination.clone()
                };
                return emit(
                    operation,
                    instruction,
                    MachineOpcode::Piece,
                    vec![
                        context.read_register(&whole, &evidence),
                        context.read_register(source, &evidence),
                    ],
                    context.write_registers(&[whole.clone()], operation, &evidence),
                    None,
                    None,
                    None,
                    attributes,
                    evidence,
                    OperandModifier::none(),
                );
            }
        }
    }

    // `fmov x0, v0.d[1]`：抽取高 64 位 lane，不能当整寄存器 Copy 返回 lane 0。
    if destination.class == RegisterClass::GeneralPurpose {
        if let Some(source) = source {
            if source.class == RegisterClass::Vector
                && source.element_index.is_some()
                && source.element_width > 0
            {
                let src_lane = source.element_index.unwrap();
                if src_lane > 0 {
                    let evidence = Arm64LiftContext::evidence_for(instruction, "vector-lane");
                    let operation = context.next_operation();
                    let mut attributes = attributes(instruction, "vector-lane");
                    let byte_offset = (src_lane * (source.element_width / 8)) as u64;
                    attributes.insert("vector-lane".to_string(), src_lane.to_string());
                    attributes.insert("offset".to_string(), byte_offset.to_string());
                    let whole = Register {
                        element_index: None,
                        ..source.clone()
                    };
                    return emit(
                        operation,
                        instruction,
                        MachineOpcode::Subpiece,
                        vec![
                            context.read_register(&whole, &evidence),
                            context.constant(byte_offset, 32, &evidence),
                        ],
                        context.write_registers(&[destination.clone()], operation, &evidence),
                        None,
                        None,
                        None,
                        attributes,
                        evidence,
                        OperandModifier::none(),
                    );
                }
            }
        }
    }

    if destination.class == RegisterClass::Vector {
        if let Some(source) = source {
            if matches!(
                source.class,
                RegisterClass::GeneralPurpose | RegisterClass::Zero
            ) {
                let evidence = Arm64LiftContext::evidence_for(instruction, "float-move");
                let operation = context.next_operation();
                let mut attributes = attributes(instruction, "float-move");
                let fp_bits = if matches!(destination.width, 16 | 32 | 64) {
                    destination.width
                } else if destination.width <= 32 {
                    32
                } else {
                    64
                };
                attributes.insert("float-immediate".to_string(), fp_bits.to_string());
                return emit(
                    operation,
                    instruction,
                    MachineOpcode::Copy,
                    vec![context.read_register(source, &evidence)],
                    context.write_registers(&[destination.clone()], operation, &evidence),
                    None,
                    None,
                    None,
                    attributes,
                    evidence,
                    OperandModifier::none(),
                );
            }
        }
    }

    create_data(
        context,
        instruction,
        MachineOpcode::Copy,
        "move",
        DataFlags::default(),
    )
}

/// ARM64 Advanced SIMD modified immediate：`movi v0.2s, #0x3f, lsl #24`
/// 是把 8 位立即数移到 32 位通道里再 splat。移位不应用的话，`0.5f`
/// （`0x3F000000`）会变成整数 `0x3F`，按 double 发射就是 `3.1E-322`。
/// 通道位型像正规 float32 时标成浮点立即数，后面才能写成 `0.5f`。
fn create_vector_immediate(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let destination = instruction
        .operands
        .first()
        .and_then(|op| op.register.as_ref());
    let destination = match destination {
        Some(destination) => destination,
        None => return create_opaque(context, instruction, "vector-immediate 立即数无法解析"),
    };
    if instruction.operands.len() < 2 || instruction.operands[1].kind != OperandKind::Immediate {
        return create_opaque(context, instruction, "vector-immediate 立即数无法解析");
    }
    let immediate = match instruction.operands[1].immediate {
        Some(immediate) => immediate,
        None => return create_opaque(context, instruction, "vector-immediate 立即数无法解析"),
    };

    // 64 位形式（`movi v0.2d, #0xffffffffffffffff` / `movi d0, #imm`）的立即数是逐位展开的字节掩码，解码器给的已是整个 64 位值；
    // 只有 8 / 16 / 32 位通道的形式才是 imm8 加移位。按 imm8 截成 255，`str d0` 写两个 int 字段就成了 255 和 0
    // （RopeVisual 的 `_idxMid = _midStartIdx = -1`）。
    let mut bits = if destination.element_width == 64
        || (destination.element_width == 0 && destination.width == 64)
    {
        immediate as u64
    } else {
        expand_simd_modified_immediate(immediate as u64, &instruction.operands)
    };
    // mvni 是同一套 modified immediate，再按通道宽度取反。
    // `mvni v.2s, #0x7f, msl #16` 的通道是 0xFF800000，也就是 -Inf。
    if instruction.normalized_mnemonic() == "mvni" {
        let lane = if matches!(destination.element_width, 8 | 16 | 32 | 64) {
            destination.element_width
        } else {
            32
        };
        let mask = if lane >= 64 {
            u64::MAX
        } else {
            (1u64 << (lane as u32)) - 1
        };
        bits = (!bits) & mask;
    }
    let evidence = Arm64LiftContext::evidence_for(instruction, "vector-immediate");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "vector-immediate");
    if destination.element_width > 0 {
        attributes.insert(
            "element-width".to_string(),
            destination.element_width.to_string(),
        );
    } else if destination.width == 64 {
        attributes.insert("element-width".to_string(), "64".to_string());
    }

    if matches!(destination.width, 64 | 128) {
        attributes.insert("vector-width".to_string(), destination.width.to_string());
    }

    // 仅 32 位元素排列（.2s/.4s，或未带排列的合成 128 位测试寄存器）可能是 float32 modified immediate；
    // .2d / .8b / .4h / d0 绝不按 float32 解释。
    let float_lane = (destination.element_width == 32
        || (destination.element_width == 0 && destination.width == 128))
        && is_float32_lane(bits);
    if float_lane {
        attributes.insert("float-immediate".to_string(), "32".to_string());
    }

    // `.2s` / `.4s` 把同一通道复制到每一条 lane。标量读取仍是这一条，
    // `str d` / `str q` 则要保住全部通道。
    // 8 / 16 位通道（`movi v0.8b, #1`、`movi v0.4h, #1`、`movi v0.16b, #1`）一样是复制到每一条 lane（ARM ARM：AdvSIMDExpandImm 之后 Replicate）：
    // 只记第 0 条，逐字节 / 逐半字的按位运算（SLP 把相邻几个 bool 的取反并成一次 `eor v0.8b`）其余 lane 的常数就没了。0 在每条 lane 上都是 0，不用记。
    if (destination.element_width == 32 && matches!(destination.element_count, 2 | 4))
        || (destination.element_width == 64 && destination.element_count == 2 && bits != 0)
        || (matches!(destination.element_width, 8 | 16)
            && destination.element_count > 1
            && bits != 0)
    {
        attributes.insert("vector-splat".to_string(), "true".to_string());
        attributes.insert(
            "simd-lanes".to_string(),
            destination.element_count.to_string(),
        );
    }

    let width = if float_lane { 32 } else { 64 };
    emit(
        operation,
        instruction,
        MachineOpcode::Copy,
        vec![context.constant(bits, width, &evidence)],
        context.write_registers(&[destination.clone()], operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

/// `imm8` 经 `lsl #N` / `msl #N` 展开成 32 位通道。这是 AArch64
/// 的 modified immediate，不是某个脚本的特例。
fn is_vector_logic_immediate(instruction: &DecodedInstruction) -> bool {
    instruction.operands.len() >= 2
        && instruction.operands[0].kind == OperandKind::Register
        && instruction.operands[0]
            .register
            .as_ref()
            .map_or(false, |reg| reg.class == RegisterClass::Vector)
        && instruction.operands[1].kind == OperandKind::Immediate
}

/// `bic / orr vd.T, #imm8 {, lsl #s}`：每条 lane 和同一个移位后的立即数做与非 / 或，vd 既是源也是目的。
/// 掩码按 lane 宽铺满 64 位（`.4h` 的 `0xff00` 取反后是 `0x00ff00ff00ff00ff`），下游按 lane 取得到每一条。
fn create_vector_logic_immediate(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    clear: bool,
) -> MachineOperation {
    let destination = instruction.operands[0]
        .register
        .as_ref()
        .expect("guarded by is_vector_logic_immediate");
    let lane = if destination.element_width == 16 {
        16
    } else {
        32
    };
    let lane_count = if destination.element_count > 0 {
        destination.element_count
    } else {
        let width = if matches!(destination.width, 64 | 128) {
            destination.width
        } else {
            64
        };
        (width / lane).max(1)
    };
    let value = expand_simd_modified_immediate(
        instruction.operands[1].immediate.unwrap_or(0) as u64,
        &instruction.operands,
    );
    let lane_mask = (1u64 << (lane as u32)) - 1;
    let lane_pattern = (if clear { !value } else { value }) & lane_mask;
    let mut pattern = 0u64;
    let mut shift = 0i32;
    while shift < 64 {
        pattern |= lane_pattern << (shift as u32);
        shift += lane;
    }

    let family = if clear { "logical-and" } else { "logical-or" };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let targets = destination_registers(instruction, 1);
    // 移位已经算进掩码，操作数文本不再带给下游（它会按标量移位再算一遍）；
    // 必须同步保留完整结构化 SIMD 属性（element-width / simd-lanes / vector-width / vector-mask-lane），
    // 避免 128 位 `.4s` / `.8h` 的按位运算丢失高 64 位掩码信息而被截断清零 [127:64]。
    let mut attributes = attributes(instruction, family);
    attributes.shift_remove("operand-text");
    attributes.insert("element-width".to_string(), lane.to_string());
    attributes.insert("simd-lanes".to_string(), lane_count.to_string());
    attributes.insert("vector-width".to_string(), (lane * lane_count).to_string());
    attributes.insert(
        "vector-mask-lane".to_string(),
        format!("0x{lane_pattern:X}"),
    );
    attributes.insert("vector-mask-replicated".to_string(), "true".to_string());
    emit(
        operation,
        instruction,
        if clear {
            MachineOpcode::And
        } else {
            MachineOpcode::Or
        },
        vec![
            context.read_register(&targets[0], &evidence),
            context.constant(pattern, 64, &evidence),
        ],
        context.write_registers(&targets, operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn expand_simd_modified_immediate(imm8: u64, operands: &[Operand]) -> u64 {
    let value = imm8 & 0xFF;
    for operand in operands {
        if operand.kind != OperandKind::Other {
            continue;
        }
        let text = match operand.text.as_deref() {
            Some(text) if !text.is_empty() => text,
            _ => continue,
        };

        let amount = parse_shift(Some(text));
        let amount = match amount {
            Some(amount) if (0..64).contains(&amount) => amount,
            _ => continue,
        };

        let lower = text.to_lowercase();
        if lower.contains("msl") {
            let ones = if amount == 0 {
                0u64
            } else {
                (1u64 << (amount as u32)) - 1
            };
            return (value << (amount as u32)) | ones;
        }

        if lower.contains("lsl") {
            return value << (amount as u32);
        }
    }

    value
}

fn is_float32_lane(bits: u64) -> bool {
    if bits > u32::MAX as u64 {
        return false;
    }

    let raw = bits as u32;
    // 尾数为 0 的全 1 指数就是 ±Inf。源码写成 float.PositiveInfinity /
    // float.NegativeInfinity，不是整数哨兵。NaN 仍然留下。
    if raw == 0x7F80_0000 || raw == 0xFF80_0000 {
        return true;
    }

    let exponent = (raw >> 23) & 0xFF;
    if exponent == 0 || exponent == 255 {
        return false;
    }

    let value = f32::from_bits(raw);
    if !value.is_finite() {
        return false;
    }

    let magnitude = value.abs();
    (1e-6f32..=1e7f32).contains(&magnitude)
}

fn float_immediate_bits(source: &Operand, width: i32) -> Option<u64> {
    if source.kind == OperandKind::Immediate {
        if let Some(int_imm) = source.immediate {
            let number = int_imm as f64;
            return Some(match width {
                w if w <= 16 => f32_to_f16_bits(number as f32) as u64,
                w if w <= 32 => (number as f32).to_bits() as u64,
                _ => number.to_bits(),
            });
        }
    }

    if source.kind != OperandKind::Other {
        return None;
    }
    let text = source
        .text
        .as_deref()
        .map(|text| text.trim().trim_start_matches('#'));
    let text = match text {
        Some(text) if !text.is_empty() => text,
        _ => return None,
    };
    let parsed: f64 = text.parse().ok()?;
    Some(match width {
        w if w <= 16 => f32_to_f16_bits(parsed as f32) as u64,
        w if w <= 32 => (parsed as f32).to_bits() as u64,
        _ => parsed.to_bits(),
    })
}

/// IEEE 754 binary32 → binary16, round-to-nearest-even.
///
/// C# uses `(Half)value`; Rust's standard library has no stable `f16`, so the
/// conversion is reproduced by hand (records the same bits for every input that
/// survives a single rounding).
fn f32_to_f16_bits(value: f32) -> u16 {
    let x = value.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let exp = ((x >> 23) & 0xFF) as i32;
    let mant = x & 0x7F_FFFF;

    if exp == 0xFF {
        // Inf / NaN.
        if mant != 0 {
            let m = ((mant >> 13) as u16) | 0x0200;
            return sign | 0x7C00 | m;
        }
        return sign | 0x7C00;
    }

    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }

    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let mant = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let mut m = mant >> shift;
        let rem = mant & ((1u32 << shift) - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
        }
        return sign | (m as u16);
    }

    let mut half_exp = e as u16;
    let mut m = mant >> 13;
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
        if m == 0x400 {
            m = 0;
            half_exp += 1;
            if half_exp >= 0x1F {
                return sign | 0x7C00;
            }
        }
    }
    sign | (half_exp << 10) | (m as u16)
}

/// `csinc/csinv/csneg` 在不成立的那一侧多做一步变换，`cinc/cinv/cneg` 在成立的
/// 那一侧做。变换本身记在属性上，语义层再拆成 `+1`、`~`、`-`。
fn transform(mnemonic: &str) -> &'static str {
    match mnemonic {
        "csinc" | "cinc" => "increment",
        "csinv" | "cinv" => "invert",
        _ => "negate",
    }
}

fn create_select(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    family: &str,
    false_transform: Option<&str>,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let destination = destination_registers(instruction, 1);
    let mut inputs: Vec<ValueId> = Vec::new();
    inputs.push(context.read_flags(&evidence));
    let sources: Vec<Operand> = instruction
        .operands
        .iter()
        .skip(1)
        .filter(|operand| operand.kind != OperandKind::Condition)
        .cloned()
        .collect();
    inputs.extend(context.read_operands(&sources, &evidence));
    let mut attributes = attributes(instruction, family);
    if let Some(false_transform) = false_transform {
        attributes.insert("false-transform".to_string(), false_transform.to_string());
    }

    emit(
        operation,
        instruction,
        MachineOpcode::Select,
        inputs,
        context.write_registers(&destination, operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

/// `cinc Rd, Rn, cond` 就是 `Rd = cond ? Rn + 1 : Rn`——源码里的
/// `if (cond) n++;`。两侧读的是同一个寄存器，成立那侧多一步变换。
fn create_conditional_transform(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    transform: &str,
) -> MachineOperation {
    let family = "conditional-transform";
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operands: Vec<Operand> = instruction
        .operands
        .iter()
        .skip(1)
        .filter(|operand| operand.kind != OperandKind::Condition)
        .cloned()
        .collect();
    if operands.len() != 1 {
        return create_opaque(context, instruction, "条件变换的源操作数不唯一");
    }

    let sources = context.read_operands(&operands, &evidence);
    let operation = context.next_operation();
    let destination = destination_registers(instruction, 1);
    let mut attributes = attributes(instruction, family);
    attributes.insert("true-transform".to_string(), transform.to_string());
    let mut inputs: Vec<ValueId> = vec![context.read_flags(&evidence)];
    inputs.extend(sources.iter().copied());
    inputs.extend(sources.iter().copied());
    emit(
        operation,
        instruction,
        MachineOpcode::Select,
        inputs,
        context.write_registers(&destination, operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_condition_set(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "condition-set");
    let operation = context.next_operation();
    let destination = destination_registers(instruction, 1);
    let width = destination.first().map(|reg| reg.width).unwrap_or(64);
    let when_true = if instruction.normalized_mnemonic() == "csetm" {
        if width >= 64 {
            u64::MAX
        } else {
            (1u64 << (width as u32)) - 1
        }
    } else {
        1u64
    };
    let mut inputs: Vec<ValueId> = Vec::new();
    inputs.push(context.read_flags(&evidence));
    inputs.push(context.constant(when_true, width, &evidence));
    inputs.push(context.constant(0, width, &evidence));
    let mut attributes = attributes(instruction, "condition-set");
    attributes.insert("true-value".to_string(), format!("0x{when_true:X}"));
    attributes.insert("false-value".to_string(), "0x0".to_string());
    emit(
        operation,
        instruction,
        MachineOpcode::Select,
        inputs,
        context.write_registers(&destination, operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

// ---------------------------------------------------------------------------
// Control flow.
// ---------------------------------------------------------------------------

fn lift_control_flow(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
) -> MachineOperation {
    match Arm64InstructionClassifier::classify(instruction) {
        Arm64FlowInstructionKind::Conditional => {
            create_conditional_branch(context, instruction, outgoing)
        }
        Arm64FlowInstructionKind::DirectBranch => {
            create_branch(context, instruction, outgoing, false)
        }
        Arm64FlowInstructionKind::IndirectBranch => {
            create_branch(context, instruction, outgoing, true)
        }
        Arm64FlowInstructionKind::DirectCall => create_call(context, instruction, outgoing, false),
        Arm64FlowInstructionKind::IndirectCall => create_call(context, instruction, outgoing, true),
        Arm64FlowInstructionKind::Return => create_return(context, instruction),
        Arm64FlowInstructionKind::Normal => {
            create_opaque(context, instruction, "无法分类的控制流指令")
        }
    }
}

fn create_conditional_branch(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "conditional-branch");
    let mnemonic = instruction.normalized_mnemonic();
    let is_flag_branch = mnemonic.starts_with("b.") || mnemonic.starts_with("bc.");
    let condition_operands: Vec<Operand> = if is_flag_branch {
        Vec::new()
    } else if mnemonic == "tbz" || mnemonic == "tbnz" {
        instruction.operands.iter().take(2).cloned().collect()
    } else {
        instruction.operands.iter().take(1).cloned().collect()
    };
    let mut inputs = context.read_operands(&condition_operands, &evidence);
    if is_flag_branch {
        inputs.insert(0, context.read_flags(&evidence));
    }

    let mut attributes = attributes(instruction, "conditional-branch");
    set_flow_attributes(&mut attributes, outgoing);
    attributes.insert("true-edge".to_string(), "branch-target".to_string());
    attributes.insert("false-edge".to_string(), "fallthrough".to_string());
    emit(
        context.next_operation(),
        instruction,
        MachineOpcode::ConditionalBranch,
        inputs,
        Vec::new(),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_branch(
    context: &mut Arm64LiftContext,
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
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let mut attributes = attributes(instruction, family);
    attributes.insert(
        "indirect".to_string(),
        if indirect { "true" } else { "false" }.to_string(),
    );
    set_flow_attributes(&mut attributes, outgoing);
    let mut inputs: Vec<ValueId> = Vec::new();
    if tail_call {
        attributes.insert("abi".to_string(), "AAPCS64".to_string());
        attributes.insert(
            "argument-registers".to_string(),
            "x0-x7,v0-v7,x8".to_string(),
        );
        inputs.extend(context.read_call_arguments(&evidence));
    }

    if indirect {
        attributes.insert("target-input-index".to_string(), inputs.len().to_string());
        inputs.extend(context.read_operands(&instruction.operands, &evidence));
    }
    emit(
        context.next_operation(),
        instruction,
        if tail_call {
            MachineOpcode::TailCall
        } else if indirect {
            MachineOpcode::IndirectBranch
        } else {
            MachineOpcode::Branch
        },
        inputs,
        Vec::new(),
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
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_call(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    outgoing: &[Arm64ControlFlowEdge],
    indirect: bool,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "call");
    let operation = context.next_operation();
    let mut attributes = attributes(instruction, "call");
    attributes.insert(
        "indirect".to_string(),
        if indirect { "true" } else { "false" }.to_string(),
    );
    attributes.insert("abi".to_string(), "AAPCS64".to_string());
    set_flow_attributes(&mut attributes, outgoing);
    // 空方法在 il2cpp 里常被收成镜像里共用的一条 ret。bl 过去只改 x30，
    // 寄存器和内存都还在。按 AAPCS64 毁掉 v0–v7 会把调用前算好的向量
    // 变成 live-in，后面的栈槽再读出来就只剩 load.compound。
    if !indirect && is_empty_ret_callee(context, instruction) {
        let empty_kind = if let Some(target) = instruction.branch_target {
            match context.classify_empty_ret.as_ref() {
                Some(classify) => {
                    let classify: &(dyn Fn(u64) -> EmptyRetCallKind + Send + Sync) = &**classify;
                    classify(target)
                }
                None => EmptyRetCallKind::Void,
            }
        } else {
            EmptyRetCallKind::Void
        };
        if empty_kind == EmptyRetCallKind::IdentityGp {
            let x0 = Register::full("x0", 64, RegisterClass::GeneralPurpose, 0, None, 0, 0);
            attributes.insert("clobbers".to_string(), "x30".to_string());
            attributes.insert("argument-registers".to_string(), "x0".to_string());
            attributes.insert("result-registers".to_string(), "x0".to_string());
            attributes.insert("memory.effects".to_string(), "none".to_string());
            return emit(
                operation,
                instruction,
                MachineOpcode::Call,
                vec![context.read_register(&x0, &evidence)],
                context.write_registers(
                    &[
                        x0,
                        Register::full("x30", 64, RegisterClass::GeneralPurpose, 30, None, 0, 0),
                    ],
                    operation,
                    &evidence,
                ),
                None,
                None,
                None,
                attributes,
                evidence,
                OperandModifier::none(),
            );
        }

        if empty_kind == EmptyRetCallKind::IdentityFp {
            let v0 = Register::full("v0", 128, RegisterClass::Vector, 0, None, 0, 0);
            attributes.insert("clobbers".to_string(), "x30".to_string());
            attributes.insert(
                "argument-registers".to_string(),
                "x0-x7,v0-v7,x8".to_string(),
            );
            attributes.insert("result-registers".to_string(), "v0".to_string());
            attributes.insert("memory.effects".to_string(), "none".to_string());
            return emit(
                operation,
                instruction,
                MachineOpcode::Call,
                context.read_call_arguments(&evidence),
                context.write_registers(
                    &[
                        v0,
                        Register::full("x30", 64, RegisterClass::GeneralPurpose, 30, None, 0, 0),
                    ],
                    operation,
                    &evidence,
                ),
                None,
                None,
                None,
                attributes,
                evidence,
                OperandModifier::none(),
            );
        }

        attributes.insert("clobbers".to_string(), "x30".to_string());
        attributes.insert("result-registers".to_string(), "none".to_string());
        attributes.insert("empty-ret".to_string(), "true".to_string());
        attributes.insert("memory.effects".to_string(), "none".to_string());
        return emit(
            operation,
            instruction,
            MachineOpcode::Call,
            Vec::new(),
            context.write_registers(
                &[Register::full(
                    "x30",
                    64,
                    RegisterClass::GeneralPurpose,
                    30,
                    None,
                    0,
                    0,
                )],
                operation,
                &evidence,
            ),
            None,
            None,
            None,
            attributes,
            evidence,
            OperandModifier::none(),
        );
    }

    let memory_input = context.memory();
    let memory_output = context.advance_memory();
    attributes.insert(
        "clobbers".to_string(),
        "x0-x18,x30,v0-v7,v16-v31,nzcv,memory".to_string(),
    );
    attributes.insert("clobbers-high64".to_string(), "v8-v15".to_string());
    attributes.insert(
        "argument-registers".to_string(),
        "x0-x7,v0-v7,x8".to_string(),
    );
    // 调用的输出里只有 ABI 返回寄存器承载值，其余都是 caller-saved 被破坏后的垃圾。
    // 两者必须分开：把 clobber 当成"本方法算出来的值"会让调用后的残值继续传播。
    attributes.insert("result-registers".to_string(), "x0,v0".to_string());
    let mut inputs = context.read_call_arguments(&evidence);
    if indirect {
        attributes.insert("target-input-index".to_string(), inputs.len().to_string());
        inputs.extend(context.read_operands(&instruction.operands, &evidence));
    }
    emit(
        operation,
        instruction,
        MachineOpcode::Call,
        inputs,
        context.clobber_caller_saved(operation, &evidence),
        Some(memory_input),
        Some(memory_output),
        Some(MemoryRegion::UnknownHeap),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

/// `RET X30`。空方法、被链接器合并的桩都是这一条。
const RET_X30: u32 = 0xD65F_03C0;

/// `NOP` 及 ARMv8.5 `BTI [c|j|jc]` 序言，不碰任何寄存器或内存。
fn is_harmless_prologue_hint(word: u32) -> bool {
    matches!(
        word,
        0xD503_201F | 0xD503_241F | 0xD503_245F | 0xD503_249F | 0xD503_24DF
    )
}

fn is_empty_ret_callee(context: &Arm64LiftContext, instruction: &DecodedInstruction) -> bool {
    let read = match context.read_instruction.as_ref() {
        Some(read) => read,
        None => return false,
    };
    let read: &(dyn Fn(u64) -> Option<u32> + Send + Sync) = &**read;
    let target = match instruction.branch_target {
        Some(target) => target,
        None => return false,
    };

    let first = read(target);
    if first == Some(RET_X30) {
        return true;
    }

    // ARMv8.5 BTI 构建下空桩为 `bti c; ret`（或 `nop; ret`），两指令同样只写 x30、不破坏 caller-saved。
    match first {
        Some(w0) if is_harmless_prologue_hint(w0) => read(target.wrapping_add(4)) == Some(RET_X30),
        _ => false,
    }
}

fn create_return(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "return");
    let mut attributes = attributes(instruction, "return");
    attributes.insert(
        "return-address-register".to_string(),
        instruction
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Register)
            .and_then(|operand| operand.register.as_ref())
            .map(|reg| reg.canonical_name())
            .unwrap_or_else(|| "x30".to_string()),
    );
    // x0 / v0 / x8 的下标保持 0 / 1 / 2，已有 sret 与标量返回不能动。
    // HFA 后几个 lane 接在后面：v1=3、v2=4、v3=5。不是改调用的 16 寄存器模型。
    // 9–16 字节的非 HFA 值类型按 AAPCS64 用 x0+x1 返回，x1 是下标 6。
    attributes.insert(
        "return-register-candidates".to_string(),
        "x0,v0,x8,v1,v2,v3,x1".to_string(),
    );
    let inputs = vec![
        context.read_register(
            &Register::full("x0", 64, RegisterClass::GeneralPurpose, 0, None, 0, 0),
            &evidence,
        ),
        context.read_register(
            &Register::full("v0", 128, RegisterClass::Vector, 0, None, 0, 0),
            &evidence,
        ),
        context.read_register(
            &Register::full("x8", 64, RegisterClass::GeneralPurpose, 8, None, 0, 0),
            &evidence,
        ),
        context.read_register(
            &Register::full("v1", 128, RegisterClass::Vector, 1, None, 0, 0),
            &evidence,
        ),
        context.read_register(
            &Register::full("v2", 128, RegisterClass::Vector, 2, None, 0, 0),
            &evidence,
        ),
        context.read_register(
            &Register::full("v3", 128, RegisterClass::Vector, 3, None, 0, 0),
            &evidence,
        ),
        context.read_register(
            &Register::full("x1", 64, RegisterClass::GeneralPurpose, 1, None, 0, 0),
            &evidence,
        ),
    ];
    emit(
        context.next_operation(),
        instruction,
        MachineOpcode::Return,
        inputs,
        Vec::new(),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn create_opaque(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    reason: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "opaque");
    let operation = context.next_operation();
    let mnemonic = instruction.normalized_mnemonic();
    let touches_memory = instruction
        .operands
        .iter()
        .any(|operand| operand.kind == OperandKind::Memory);
    let is_store_like = mnemonic.starts_with("st");
    // 存储类未建模指令（如 st2/st3/st4）绝不能把 Operands[0] 当作被覆盖的目的寄存器！
    let primary_destinations = if is_store_like {
        Vec::new()
    } else {
        destination_registers(instruction, 1)
    };
    let mut destination: Vec<Register> = primary_destinations.clone();
    add_write_back_register(instruction, &mut destination);
    let mut attributes = attributes(instruction, "opaque");
    attributes.insert("reason".to_string(), reason.to_string());
    if has_write_back(instruction) {
        attributes.insert("writeback".to_string(), "true".to_string());
    }

    attributes.insert(
        "clobbers".to_string(),
        if destination.is_empty() {
            "none".to_string()
        } else {
            destination
                .iter()
                .map(|register| register.canonical_name())
                .collect::<Vec<_>>()
                .join(",")
        },
    );
    let memory_input = if touches_memory {
        Some(context.memory())
    } else {
        None
    };
    let memory_output = if touches_memory && is_store_like {
        Some(context.advance_memory())
    } else {
        None
    };
    let region = if touches_memory {
        Some(Arm64LiftContext::get_memory_region(instruction))
    } else {
        None
    };
    // 仅有一个寄存器操作数的未建模指令（如单源原地修改）必须保留对该寄存器的读，避免生成 0 输入覆盖写。
    let read_all_operands = primary_destinations.is_empty()
        || (primary_destinations.len() == 1 && instruction.operands.len() == 1);
    let input_operands: Vec<Operand> = if read_all_operands {
        instruction.operands.clone()
    } else {
        instruction
            .operands
            .iter()
            .skip(primary_destinations.len())
            .cloned()
            .collect()
    };
    let inputs = context.read_operands(&input_operands, &evidence);
    emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        context.write_registers(&destination, operation, &evidence),
        memory_input,
        memory_output,
        region,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn set_flow_attributes(
    attributes: &mut IndexMap<String, String>,
    outgoing: &[Arm64ControlFlowEdge],
) {
    attributes.insert(
        "edges".to_string(),
        outgoing
            .iter()
            .map(|edge| edge.kind.as_str())
            .collect::<Vec<_>>()
            .join(","),
    );
    if outgoing.iter().any(|edge| edge.is_no_return) {
        attributes.insert("noreturn".to_string(), "true".to_string());
    }
}

// ---------------------------------------------------------------------------
// Memory flow.
// ---------------------------------------------------------------------------

fn lift_atomic_rmw(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    mnemonic: &str,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "atomic-memory");
    let operation = context.next_operation();
    let is_store_only = mnemonic.starts_with("stadd")
        || mnemonic.starts_with("stclr")
        || mnemonic.starts_with("steor")
        || mnemonic.starts_with("stset")
        || mnemonic.starts_with("stsmax")
        || mnemonic.starts_with("stsmin")
        || mnemonic.starts_with("stumax")
        || mnemonic.starts_with("stumin");
    let is_exclusive_store = mnemonic.starts_with("stxr")
        || mnemonic.starts_with("stlxr")
        || matches!(mnemonic, "stxp" | "stlxp");
    let is_cas = mnemonic.starts_with("cas");
    let destination: Vec<Register> = if is_store_only {
        Vec::new()
    } else if is_cas {
        destination_registers(
            instruction,
            if mnemonic.starts_with("casp") { 2 } else { 1 },
        )
    } else if is_exclusive_store {
        // Ws status register
        destination_registers(instruction, 1)
    } else if instruction.operands.len() >= 2 {
        // LSE ldadd/swp/ldclr/ldset/ldeor Ws, Wt, [Xn] writes old value into Wt
        match instruction.operands[1].register.as_ref() {
            Some(rt) => {
                let canonical = rt.canonical_name();
                if canonical != "xzr" && canonical != "wzr" {
                    vec![rt.clone()]
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        }
    } else {
        Vec::new()
    };
    // LSE ldadd/swp/ldclr/ldset/ldeor Ws, Wt, [Xn] 中 Wt 是纯目的寄存器（旧值），不是输入；
    // 只有 cas（Ws 既是 comparand 又是旧值输出）与 stadd/stclr/stset（仅 [Ws, [Xn]] 两操作数）才读全部操作数。
    let input_operands: Vec<Operand> = if is_cas || is_store_only {
        instruction.operands.clone()
    } else if is_exclusive_store {
        instruction.operands.iter().skip(1).cloned().collect()
    } else if instruction.operands.len() >= 3 {
        let mut collected: Vec<Operand> = instruction.operands.iter().take(1).cloned().collect();
        collected.extend(instruction.operands.iter().skip(2).cloned());
        collected
    } else {
        instruction.operands.clone()
    };
    let inputs = context.read_operands(&input_operands, &evidence);
    let outputs = context.write_registers(&destination, operation, &evidence);
    let memory_input = context.memory();
    let memory_output = context.advance_memory();
    let mut attributes = attributes(instruction, "atomic-memory");
    attributes.insert("atomic".to_string(), "rmw".to_string());
    emit(
        operation,
        instruction,
        MachineOpcode::Opaque,
        inputs,
        outputs,
        Some(memory_input),
        Some(memory_output),
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn lift_memory(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
    mnemonic: &str,
) -> MachineOperation {
    let load = is_load(mnemonic);
    let pair = mnemonic.starts_with("ldp")
        || matches!(mnemonic, "ldnp" | "ldxp" | "ldaxp" | "stp" | "stnp");
    let family = if load {
        if pair { "load-pair" } else { "load" }
    } else if pair {
        "store-pair"
    } else {
        "store"
    };
    let evidence = Arm64LiftContext::evidence_for(instruction, family);
    let operation = context.next_operation();
    let mut pair_lane0_discarded = false;
    let mut pair_lane1_discarded = false;
    let mut pair_lane_bytes = 0i32;
    if load && pair && instruction.operands.len() >= 2 {
        let r0 = instruction.operands[0].register.as_ref();
        let r1 = instruction.operands[1].register.as_ref();
        pair_lane0_discarded = r0.map_or(false, |reg| reg.is_zero());
        pair_lane1_discarded = r1.map_or(false, |reg| reg.is_zero());
        if pair_lane0_discarded || pair_lane1_discarded {
            let live_reg = if pair_lane0_discarded { r1 } else { r0 };
            pair_lane_bytes = live_reg.map(|reg| (reg.width / 8).max(4)).unwrap_or(4);
        }
    }

    let has_write_back = has_write_back(instruction);
    let memory_operand_index = operand_index_of_kind(instruction, OperandKind::Memory);
    let memory = if memory_operand_index >= 0 {
        instruction.operands[memory_operand_index as usize]
            .memory
            .as_ref()
    } else {
        None
    };

    // `ldp wzr, w1, [base, #off]` / `[base, #off]!` / `[base], #step`（第 0 路丢弃进零寄存器）：
    // 若直接把 wzr 过滤掉，outputs 缩为 1（或带写回时为 2），下游按普通单值读会误从 `[base, #off]` 读而非 `[base, #off + laneBytes]`。
    // 统一把读地址的位移加上 laneBytes 并按单值读提升，同时保留原始 `memory` 给下方的 `writeback-offset` 计算，确保前/后变址基址更新步长不变。
    let effective_pair = pair && !pair_lane0_discarded && !pair_lane1_discarded;
    let destination_count = if load { if pair { 2 } else { 1 } } else { 0 };
    let address_operands = address_operands(instruction, destination_count);
    let mut inputs = context.read_operands(&address_operands, &evidence);
    let mut displacement = memory.map_or(0, |mem| mem.displacement);
    if pair_lane0_discarded && !pair_lane1_discarded && memory.is_some() && pair_lane_bytes > 0 {
        let shifted_displacement = displacement + pair_lane_bytes as i64;
        let shifted_memory = MemoryOperand {
            displacement: shifted_displacement,
            ..memory.unwrap().clone()
        };
        let rebuilt: Vec<Operand> = address_operands
            .iter()
            .map(|operand| {
                if operand.kind == OperandKind::Memory {
                    let mut rebuilt = Operand::new(OperandKind::Memory);
                    rebuilt.memory = Some(shifted_memory.clone());
                    rebuilt.text = operand.text.clone();
                    rebuilt
                } else {
                    operand.clone()
                }
            })
            .collect();
        inputs = context.read_operands(&rebuilt, &evidence);
        displacement = shifted_displacement;
    }

    let outputs = if load {
        let mut destination = destination_registers(instruction, destination_count as usize);
        add_write_back_register(instruction, &mut destination);
        context.write_registers(&destination, operation, &evidence)
    } else {
        let mut write_back: Vec<Register> = Vec::new();
        add_write_back_register(instruction, &mut write_back);
        context.write_registers(&write_back, operation, &evidence)
    };

    let memory_input = context.memory();
    let memory_output = if load {
        None
    } else {
        Some(context.advance_memory())
    };
    let mut attributes = attributes(instruction, family);
    if effective_pair {
        attributes.insert("pair".to_string(), "true".to_string());
    }

    if mnemonic.starts_with("ldar")
        || mnemonic.starts_with("ldapr")
        || mnemonic.starts_with("ldapur")
        || mnemonic.starts_with("ldlar")
    {
        attributes.insert("memory-order".to_string(), "acquire".to_string());
    } else if mnemonic.starts_with("stlr")
        || mnemonic.starts_with("stlur")
        || mnemonic.starts_with("stllr")
    {
        attributes.insert("memory-order".to_string(), "release".to_string());
    }

    if mnemonic.starts_with("ldxr")
        || mnemonic.starts_with("ldaxr")
        || matches!(mnemonic, "ldxp" | "ldaxp")
    {
        attributes.insert("atomic".to_string(), "load-exclusive".to_string());
        if mnemonic.starts_with("ldax") {
            attributes.insert("memory-order".to_string(), "acquire".to_string());
        }
    }

    if has_write_back {
        attributes.insert("writeback".to_string(), "true".to_string());
    }

    let data_register_count = if load {
        0
    } else {
        instruction
            .operands
            .iter()
            .take(memory_operand_index.max(0) as usize)
            .filter(|operand| operand.kind == OperandKind::Register)
            .count() as i32
    };
    attributes.insert("addressInput".to_string(), data_register_count.to_string());
    if let Some(base_register) = memory.and_then(|mem| mem.base.as_ref()) {
        attributes.insert("base-register".to_string(), base_register.canonical_name());
    }

    if let Some(mem) = memory {
        if mem.index.is_some() {
            attributes.insert(
                "indexInput".to_string(),
                (data_register_count + 1).to_string(),
            );
            attributes.insert("index-shift".to_string(), mem.shift.to_string());
            if mem.extend_kind != OperandShiftKind::None {
                attributes.insert(
                    "index-extend".to_string(),
                    shift_kind_str(mem.extend_kind).to_string(),
                );
            }
        }
    }

    if !load {
        attributes.insert("valueInput".to_string(), "0".to_string());
    }

    let access_size = if (pair_lane0_discarded || pair_lane1_discarded) && pair_lane_bytes > 0 {
        pair_lane_bytes
    } else {
        memory_access_size(instruction, mnemonic, effective_pair)
    };
    attributes.insert("size".to_string(), access_size.to_string());
    attributes.insert("displacement".to_string(), displacement.to_string());
    // ldp/stp 是成对写；q 寄存器一次就是 16 字节。两者都是值类型整槽拷贝，
    // 不标 compound 的话降层会当成标量，16 字节字段拷进栈槽之后整段消失。
    if effective_pair || access_size >= 16 {
        attributes.insert("compound".to_string(), "true".to_string());
    }

    if has_write_back {
        let update = if memory.map_or(false, |mem| mem.post_indexed) {
            instruction
                .operands
                .iter()
                .skip((memory_operand_index + 1) as usize)
                .find(|operand| operand.kind == OperandKind::Immediate)
                .and_then(|operand| operand.immediate)
                .unwrap_or(0)
        } else {
            memory.map_or(0, |mem| mem.displacement)
        };
        attributes.insert("writeback-offset".to_string(), update.to_string());
    }

    emit(
        operation,
        instruction,
        if load {
            MachineOpcode::Load
        } else {
            MachineOpcode::Store
        },
        inputs,
        outputs,
        Some(memory_input),
        memory_output,
        Some(Arm64LiftContext::get_memory_region(instruction)),
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

/// `str w1, [x23], #12` 的地址是 `x23` 本身，`#12` 只加在回写上。
/// 把它列进输入，下游的 `load.unknown(base, off)` / `store.unknown(v, base, off)`
/// 会当成地址位移，游标循环里每个元素都写偏一个步长。回写量已经记在
/// `writeback-offset` 属性里。
fn address_operands(instruction: &DecodedInstruction, destination_count: i32) -> Vec<Operand> {
    let mut post_indexed = false;
    let mut result: Vec<Operand> = Vec::new();
    for operand in instruction.operands.iter().skip(destination_count as usize) {
        if post_indexed && operand.kind == OperandKind::Immediate {
            post_indexed = false;
            continue;
        }

        post_indexed = operand.kind == OperandKind::Memory
            && operand.memory.as_ref().map_or(false, |m| m.post_indexed);
        result.push(operand.clone());
    }
    result
}

fn memory_access_size(instruction: &DecodedInstruction, mnemonic: &str, pair: bool) -> i32 {
    let element_size = match mnemonic {
        // ARMv8.3 PAC 带认证 64 位加载：ldrab 以 'b' 结尾但读的是 8 字节指针，必须在 EndsWith('b') 前匹配！
        "ldraa" | "ldrab" => 8,
        value if value.contains("rsb") => 1,
        value if value.contains("rsh") => 2,
        value if value.contains("rsw") => 4,
        // ldpsw 是一对有符号字，不含 "rsw" 这段字母。
        "ldpsw" => 4,
        value if value.ends_with('b') => 1,
        value if value.ends_with('h') => 2,
        _ => instruction
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Register)
            .and_then(|operand| operand.register.as_ref())
            .map(|reg| (reg.width / 8).max(1))
            .unwrap_or(8),
    };
    if pair { element_size * 2 } else { element_size }
}

fn add_write_back_register(instruction: &DecodedInstruction, destinations: &mut Vec<Register>) {
    if !has_write_back(instruction) {
        return;
    }

    let base_register = instruction
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Memory)
        .and_then(|operand| operand.memory.as_ref())
        .and_then(|memory| memory.base.as_ref());
    if let Some(base_register) = base_register {
        if destinations
            .iter()
            .all(|item| item.canonical_name() != base_register.canonical_name())
        {
            destinations.push(base_register.clone());
        }
    }
}

fn has_write_back(instruction: &DecodedInstruction) -> bool {
    let mut memory_index = -1i32;
    for (index, operand) in instruction.operands.iter().enumerate() {
        if operand.kind != OperandKind::Memory {
            continue;
        }

        memory_index = index as i32;
        if operand
            .memory
            .as_ref()
            .map_or(false, |memory| memory.write_back || memory.post_indexed)
        {
            return true;
        }
    }

    memory_index >= 0
        && instruction
            .operands
            .iter()
            .skip((memory_index + 1) as usize)
            .any(|operand| {
                operand.kind == OperandKind::Immediate
                    || (operand.kind == OperandKind::Register
                        && operand
                            .register
                            .as_ref()
                            .map_or(false, |reg| reg.class == RegisterClass::GeneralPurpose))
            })
}

// ---------------------------------------------------------------------------
// Move-wide.
// ---------------------------------------------------------------------------

fn create_move_wide(
    context: &mut Arm64LiftContext,
    instruction: &DecodedInstruction,
) -> MachineOperation {
    let evidence = Arm64LiftContext::evidence_for(instruction, "move-wide");
    let destination = destination_registers(instruction, 1);
    let width = destination.first().map(|reg| reg.width).unwrap_or(64);
    let immediate = instruction
        .operands
        .iter()
        .find(|operand| operand.kind == OperandKind::Immediate)
        .and_then(|operand| operand.immediate)
        .unwrap_or(0);
    let shift = instruction
        .operands
        .iter()
        .filter(|operand| operand.kind == OperandKind::Other)
        .find_map(|operand| parse_shift(operand.text.as_deref()))
        .unwrap_or(0);
    if shift < 0 || shift >= width || shift % 16 != 0 {
        return create_opaque(context, instruction, "move-wide shift 非法");
    }

    let operation = context.next_operation();
    let mut shifted = ((immediate as u64) & 0xFFFF) << (shift as u32);
    let mnemonic = instruction.normalized_mnemonic();
    if mnemonic == "movn" {
        shifted = !shifted & width_mask(width);
    }

    let mut inputs: Vec<ValueId> = Vec::new();
    if mnemonic == "movk" && !destination.is_empty() {
        inputs.push(context.read_register(&destination[0], &evidence));
    }

    inputs.push(context.constant(shifted & width_mask(width), width, &evidence));
    let mut attributes = attributes(instruction, "move-wide");
    attributes.insert("insert-offset".to_string(), shift.to_string());
    attributes.insert("insert-width".to_string(), "16".to_string());
    attributes.insert(
        "preserve-other-bits".to_string(),
        if mnemonic == "movk" { "true" } else { "false" }.to_string(),
    );
    emit(
        operation,
        instruction,
        if mnemonic == "movk" {
            MachineOpcode::Piece
        } else {
            MachineOpcode::Copy
        },
        inputs,
        context.write_registers(&destination, operation, &evidence),
        None,
        None,
        None,
        attributes,
        evidence,
        OperandModifier::none(),
    )
}

fn parse_shift(text: Option<&str>) -> Option<i32> {
    let text = text?;
    if text.trim().is_empty() {
        return None;
    }

    let marker = index_of(text, b'#', 0);
    if marker < 0 {
        return None;
    }

    let number = text[(marker + 1) as usize..].trim();
    if number.len() >= 2 && number[..2].eq_ignore_ascii_case("0x") {
        i32::from_str_radix(&number[2..], 16).ok()
    } else {
        number.parse::<i32>().ok()
    }
}

fn width_mask(width: i32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << (width as u32)) - 1
    }
}

// ---------------------------------------------------------------------------
// Shared helpers.
// ---------------------------------------------------------------------------

fn destination_registers(instruction: &DecodedInstruction, count: usize) -> Vec<Register> {
    instruction
        .operands
        .iter()
        .take(count)
        .filter_map(|operand| operand.register.clone())
        .collect()
}

fn attributes(instruction: &DecodedInstruction, family: &str) -> IndexMap<String, String> {
    let mut attributes: IndexMap<String, String> = IndexMap::new();
    attributes.insert("family".to_string(), family.to_string());
    attributes.insert("mnemonic".to_string(), instruction.normalized_mnemonic());
    let condition = if instruction.condition != ConditionCode::None {
        instruction.condition
    } else {
        instruction
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Condition)
            .map(|operand| operand.condition)
            .unwrap_or(ConditionCode::None)
    };
    if condition != ConditionCode::None {
        attributes.insert("condition".to_string(), condition.as_str().to_string());
    }

    if let Some(target) = instruction.branch_target {
        attributes.insert("target".to_string(), format!("0x{target:X}"));
    }

    if let Some(operand_text) = instruction.operand_text.as_ref() {
        if !operand_text.trim().is_empty() {
            attributes.insert("operand-text".to_string(), operand_text.clone());
        }
    }

    if let Some(word) = instruction.raw_word {
        attributes.insert("raw-word".to_string(), format!("0x{word:08X}"));
    }

    attributes
}

/// `fmul s1, s12, v6.s[1]` 的索引 lane、`fmul v1.2s, v6.2s, v0.s[0]`
/// 的打包个数都在操作数上。升成一条数据运算时把它们写进属性，降层才能
/// 收成 `load.compound_part` / 按 lane 的插入，不必再拆 Machine IR。
fn annotate_simd(
    instruction: &DecodedInstruction,
    destination: &[Register],
    source_input_base: i32,
    attributes: &mut IndexMap<String, String>,
) {
    if let Some(packed) = destination.first() {
        if packed.class == RegisterClass::Vector {
            if packed.element_count > 1 {
                attributes.insert("simd-lanes".to_string(), packed.element_count.to_string());
            }

            if packed.element_width > 0 {
                attributes.insert(
                    "element-width".to_string(),
                    packed.element_width.to_string(),
                );
            }

            if packed.element_count > 0 && matches!(packed.width, 64 | 128) {
                attributes.insert("vector-width".to_string(), packed.width.to_string());
            }
        }
    }

    let mut input = source_input_base;
    for operand in instruction.operands.iter().skip(1) {
        match operand.kind {
            OperandKind::Register => {
                if let Some(lane) = operand.register.as_ref().and_then(|reg| reg.element_index) {
                    attributes.insert(format!("input-lane-{input}"), lane.to_string());
                }

                input += 1;
            }
            OperandKind::Immediate | OperandKind::Condition => {
                input += 1;
            }
            OperandKind::Memory => return,
            _ => {}
        }
    }
}

/// 标量浮点指令读的是源寄存器的 s / d / h 视图（32 / 64 / 16 位）；同一条标量 FP 指令的各个浮点源操作数同宽（ISA 规定），
/// 取第一颗即可。寄存器里的值本身可能是整颗 128 位的（循环头的 φ、`ldr q` 读进来的），类型传播要按这个视图定
/// float / double，不能按值的位宽。带 lane 下标、打包的向量操作数不算标量视图。
fn annotate_float_source_width(sources: &[Operand], attributes: &mut IndexMap<String, String>) {
    let view = sources
        .iter()
        .filter_map(|operand| operand.register.as_ref())
        .find(|register| {
            register.class == RegisterClass::Vector
                && register.element_index.is_none()
                && register.element_count <= 1
                && matches!(register.width, 16 | 32 | 64)
        });
    if let Some(view) = view {
        attributes.insert("fp-source-width".to_string(), view.width.to_string());
    }
}

fn operand_index_of_kind(instruction: &DecodedInstruction, kind: OperandKind) -> i32 {
    instruction
        .operands
        .iter()
        .position(|operand| operand.kind == kind)
        .map(|index| index as i32)
        .unwrap_or(-1)
}

/// `OperandShiftKind.ToString().ToLowerInvariant()`.
fn shift_kind_str(kind: OperandShiftKind) -> &'static str {
    match kind {
        OperandShiftKind::None => "none",
        OperandShiftKind::Lsl => "lsl",
        OperandShiftKind::Lsr => "lsr",
        OperandShiftKind::Asr => "asr",
        OperandShiftKind::Ror => "ror",
        OperandShiftKind::Sxtb => "sxtb",
        OperandShiftKind::Sxth => "sxth",
        OperandShiftKind::Sxtw => "sxtw",
        OperandShiftKind::Sxtx => "sxtx",
        OperandShiftKind::Uxtb => "uxtb",
        OperandShiftKind::Uxth => "uxth",
        OperandShiftKind::Uxtw => "uxtw",
        OperandShiftKind::Uxtx => "uxtx",
    }
}

/// `string.IndexOf(char, fromIndex)` over the ASCII operand text, returning `-1`
/// when absent (mirrors the C# index arithmetic).
fn index_of(text: &str, needle: u8, start: i32) -> i32 {
    if start < 0 {
        return -1;
    }

    let bytes = text.as_bytes();
    let mut index = start as usize;
    while index < bytes.len() {
        if bytes[index] == needle {
            return index as i32;
        }
        index += 1;
    }
    -1
}

#[allow(clippy::too_many_arguments)]
fn emit(
    id: OperationId,
    instruction: &DecodedInstruction,
    opcode: MachineOpcode,
    inputs: Vec<ValueId>,
    outputs: Vec<ValueId>,
    memory_input: Option<MemoryId>,
    memory_output: Option<MemoryId>,
    memory_region: Option<MemoryRegion>,
    attributes: IndexMap<String, String>,
    evidence: EvidenceSet,
    input_modifier: OperandModifier,
) -> MachineOperation {
    MachineOperation::create(
        id,
        instruction.address,
        instruction.size,
        instruction.mnemonic.clone(),
        opcode,
        Some(inputs),
        Some(outputs),
        memory_input,
        memory_output,
        memory_region,
        Some(
            attributes
                .into_iter()
                .map(|(key, value)| (Arc::from(key), Arc::from(value)))
                .collect::<Vec<(Arc<str>, Arc<str>)>>(),
        ),
        Some(evidence),
        input_modifier,
    )
}
