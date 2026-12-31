//! Port of `Khymics.Decompiler/Semantics/HelperBodyTrace.cs`.
//!
//! C# 的 `Read` 不走解码器：逐条 `TryReadUInt32` 读原始指令字，只认少数
//! 编码形状（`bl`/`b`、`mov` 寄存器拷贝、`adrp+add`、`movz`、`sub sp`、
//! 栈保存/恢复、经寄存器的存数、`ldr` 系列），其余一律停或打成不知道。
//! 移植与之 1:1，不经 `IInstructionDecoder`。

use std::sync::Arc;

use khymics_frontend::binary::elf_image::ElfImage;

/// 一颗实参的来源。
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HelperBodyTraceSource {
    /// 第 `Index` 颗传参寄存器（x0..x7）。
    Argument(i32),
    /// 镜像地址（`adrp + add`）。
    Address(u64),
    Zero,
    Unknown,
}

/// 一次 `bl`（或尾 `b`）。
#[derive(Clone, Debug)]
pub struct HelperBodyTraceCallSite {
    pub target: u64,
    pub arguments: Arc<[HelperBodyTraceSource]>,
    pub is_tail: bool,
}

/// 一个 helper 函数体的直读痕迹。
#[derive(Clone, Debug)]
pub struct HelperBodyTrace {
    pub entry: u64,
    pub calls: Arc<[HelperBodyTraceCallSite]>,
    /// 尾调用（`b X`）。
    pub tail_target: Option<u64>,
    pub returns: bool,
    /// 读不出 / 说不清。
    pub opaque: bool,
    /// `[x0]` / `[x0, #imm]` 的存入。
    pub stores_through_first_argument: bool,
    /// x0 的来源。
    pub result_source: HelperBodyTraceSource,
    pub is_barrier_only: bool,
}

impl HelperBodyTrace {
    /// 调用之后直接 `ret`（且不是 opaque）：`bl` 后没有别的可见动作。
    pub fn ends_after_call(&self) -> bool {
        !self.returns && self.tail_target.is_none() && !self.opaque && !self.calls.is_empty()
    }

    /// 直线轨迹读取（C# `Read`）。
    ///
    /// `end` 是函数结束地址（`.eh_frame` / 符号表边界）；走到这里算掉出函
    /// 数尾，不算 opaque。没有边界时最多看 `maximum_instructions` 条（C#
    /// 默认 24）。`no_return` 给了已知不返回的调用目标：走到对这样一个目
    /// 标的 `bl` 就收尾，途中不认识的普通运算/访存只把寄存器全打成不知道
    /// 接着走；没落到不返回调用上时，交出在第一条不认识指令处严格停下的
    /// 轨迹（`strict`）。
    pub fn read(
        image: &ElfImage,
        entry: u64,
        end: Option<u64>,
        maximum_instructions: i32,
        no_return: Option<&dyn Fn(u64) -> bool>,
    ) -> Self {
        let mut registers: [HelperBodyTraceSource; 32] = std::array::from_fn(|index| {
            if index < 8 {
                HelperBodyTraceSource::Argument(index as i32)
            } else {
                HelperBodyTraceSource::Unknown
            }
        });

        let mut calls: Vec<HelperBodyTraceCallSite> = Vec::new();
        let mut stores = false;
        let mut barriers: i64 = 0;
        let mut substantive: i64 = 0;
        let limit: i64 = match end {
            Some(bound) if bound > entry => {
                std::cmp::min(i64::from(maximum_instructions) * 4, (bound - entry) as i64) / 4
            }
            _ => i64::from(maximum_instructions),
        };
        // 放宽走过不认识的指令之后，没落到不返回的调用上时交的就是它：第一条不认识的指令处严格直线停下的样子。
        let mut strict: Option<HelperBodyTrace> = None;

        let make_trace = |calls: &[HelperBodyTraceCallSite],
                          tail_target: Option<u64>,
                          returns: bool,
                          opaque: bool,
                          stores: bool,
                          result_source: HelperBodyTraceSource,
                          is_barrier_only: bool|
         -> HelperBodyTrace {
            HelperBodyTrace {
                entry,
                calls: Arc::from(calls.to_vec()),
                tail_target,
                returns,
                opaque,
                stores_through_first_argument: stores,
                result_source,
                is_barrier_only,
            }
        };

        for count in 0..limit {
            let address = entry.wrapping_add((count as u64).wrapping_mul(4));
            let Some(word) = image.try_read_uint32(address) else {
                return finish_trace(
                    &strict,
                    make_trace(
                        &calls,
                        None,
                        false,
                        true,
                        stores,
                        registers[0].clone(),
                        false,
                    ),
                );
            };

            if word == 0xD65F_03C0 {
                // ret
                return finish_trace(
                    &strict,
                    make_trace(
                        &calls,
                        None,
                        true,
                        false,
                        stores,
                        registers[0].clone(),
                        barriers > 0 && substantive == 0,
                    ),
                );
            }

            if is_barrier(word) {
                barriers += 1;
                continue;
            }

            if !is_paciasp(word) && !is_autiasp(word) && !is_nop(word) {
                substantive += 1;
            }

            if let Some((target, link)) = try_branch(word, address) {
                let site = HelperBodyTraceCallSite {
                    target,
                    arguments: Arc::from(registers[..8].to_vec()),
                    is_tail: !link,
                };
                calls.push(site);
                if !link {
                    return finish_trace(
                        &strict,
                        make_trace(
                            &calls,
                            Some(target),
                            false,
                            false,
                            stores,
                            registers[0].clone(),
                            false,
                        ),
                    );
                }

                if no_return.is_some_and(|predicate| predicate(target)) {
                    return make_trace(
                        &calls,
                        None,
                        false,
                        false,
                        stores,
                        registers[0].clone(),
                        false,
                    );
                }

                // 调用返回后 x0 是结果，其余 caller-saved 不再可信。
                for register in registers[..18].iter_mut() {
                    *register = HelperBodyTraceSource::Unknown;
                }

                continue;
            }

            if let Some((rd, rm)) = try_mov_register(word) {
                registers[rd] = if rm == 31 {
                    HelperBodyTraceSource::Zero
                } else {
                    registers[rm].clone()
                };
                continue;
            }

            if let Some((rd, page)) = try_adrp(word, address) {
                registers[rd] = HelperBodyTraceSource::Address(page);
                continue;
            }

            if let Some((rd, rn, immediate)) = try_add_immediate(word) {
                registers[rd] = match &registers[rn] {
                    HelperBodyTraceSource::Address(basis) => {
                        HelperBodyTraceSource::Address((*basis).wrapping_add(immediate))
                    }
                    _ => HelperBodyTraceSource::Unknown,
                };
                continue;
            }

            if is_stack_save(word)
                || is_stack_restore(word)
                || is_paciasp(word)
                || is_autiasp(word)
                || is_nop(word)
            {
                continue;
            }

            if let Some(base_register) = try_store_through_register(word) {
                if base_register == 0 {
                    stores = true;
                }

                continue;
            }

            if let Some((rd, value)) = try_mov_immediate(word) {
                registers[rd] = if value == 0 {
                    HelperBodyTraceSource::Zero
                } else {
                    HelperBodyTraceSource::Unknown
                };
                continue;
            }

            if let Some(rd) = try_sub_immediate(word) {
                if rd < 31 {
                    registers[rd] = HelperBodyTraceSource::Unknown;
                }

                continue;
            }

            if let Some(rd) = try_load_into(word) {
                registers[rd] = HelperBodyTraceSource::Unknown;
                continue;
            }

            // 条件分支、间接跳转、比较、别的运算：直线到此为止。
            let stopped = make_trace(
                &calls,
                None,
                false,
                true,
                stores,
                registers[0].clone(),
                false,
            );
            if no_return.is_none() || stops_loose_trace(word) {
                return finish_trace(&strict, stopped);
            }

            if strict.is_none() {
                strict = Some(stopped);
            }
            registers.fill(HelperBodyTraceSource::Unknown);
        }

        // 走到函数边界：最后一条若是 bl，就是编译器给不返回调用留的收尾；没有边界信息只是看够了长度，形状不知道。
        let final_address = if limit > 0 {
            entry.wrapping_add((limit as u64).wrapping_mul(4))
        } else {
            entry
        };
        let fell_off_end = end.is_some_and(|known| final_address >= known);
        finish_trace(
            &strict,
            make_trace(
                &calls,
                None,
                false,
                !fell_off_end,
                stores,
                registers[0].clone(),
                false,
            ),
        )
    }
}

/// C# `Finish`：有严格轨迹就交严格轨迹，否则交刚走到的这条。
fn finish_trace(strict: &Option<HelperBodyTrace>, reached: HelperBodyTrace) -> HelperBodyTrace {
    match strict {
        Some(strict) => strict.clone(),
        None => reached,
    }
}

/// 分支 / 异常 / 系统指令组（op0 = 101x）与保留、SVE、未分配的编码（op0 = 00xx）：放宽走也到此为止。
fn stops_loose_trace(word: u32) -> bool {
    matches!((word >> 25) & 0xF, 0..=3 | 10 | 11)
}

fn try_branch(word: u32, address: u64) -> Option<(u64, bool)> {
    let top = word >> 26;
    if top != 0b000101 && top != 0b100101 {
        return None;
    }

    let link = top == 0b100101;
    let mut imm26 = (word & 0x3FF_FFFF) as i64;
    if imm26 & (1 << 25) != 0 {
        imm26 |= -0x400_0000;
    }

    Some((address.wrapping_add((imm26 * 4) as u64), link))
}

/// `mov xd, xm` = `orr xd, xzr, xm`（`mov xd, xzr` 也是这一形）；32 位 `mov wd, wm` 同样算拷贝。
fn try_mov_register(word: u32) -> Option<(usize, usize)> {
    // ORR (shifted register)：sf 01 01010 shift=00 N=0 Rm imm6=000000 Rn=11111 Rd
    if word & 0x7FE0_FFE0 != 0x2A00_03E0 {
        return None;
    }
    Some(((word & 0x1F) as usize, ((word >> 16) & 0x1F) as usize))
}

/// `movz xd/wd, #imm`（只用来认 0 常量）。
fn try_mov_immediate(word: u32) -> Option<(usize, u64)> {
    // MOVZ：sf x0 100101 hw imm16 Rd → 0x52800000 (32) / 0xD2800000 (64)，hw 任意
    if word & 0x7F80_0000 != 0x5280_0000 {
        return None;
    }
    Some(((word & 0x1F) as usize, ((word >> 5) & 0xFFFF) as u64))
}

fn try_adrp(word: u32, address: u64) -> Option<(usize, u64)> {
    if word & 0x9F00_0000 != 0x9000_0000 {
        return None;
    }

    let immlo = (word >> 29) & 0x3;
    let immhi = (word >> 5) & 0x7_FFFF;
    let mut imm = ((immhi << 2) | immlo) as i64;
    if imm & (1 << 20) != 0 {
        imm |= -0x20_0000;
    }

    Some((
        (word & 0x1F) as usize,
        (address & !0xFFF).wrapping_add((imm << 12) as u64),
    ))
}

/// `add xd, xn, #imm12{, lsl #12}`。
fn try_add_immediate(word: u32) -> Option<(usize, usize, u64)> {
    if word & 0xFF80_0000 != 0x9100_0000 {
        return None;
    }

    let mut immediate = ((word >> 10) & 0xFFF) as u64;
    if (word >> 22) & 1 == 1 {
        immediate <<= 12;
    }

    Some((
        (word & 0x1F) as usize,
        ((word >> 5) & 0x1F) as usize,
        immediate,
    ))
}

/// `str x30, [sp, #-N]!` / `stp xa, xb, [sp, #-N]!` / `stp xa, xb, [sp, #N]`：保存寄存器。
fn is_stack_save(word: u32) -> bool {
    word & 0xFFE0_0FFF == 0xF800_0FFE // str x30, [sp, #-imm]!
        || word & 0xFFC0_03E0 == 0xA980_03E0 // stp x, x, [sp, #-imm]!
        || word & 0xFFC0_03E0 == 0xA900_03E0 // stp x, x, [sp, #imm]
}

/// `ldr x30, [sp], #N` / `ldp xa, xb, [sp], #N` / `ldp xa, xb, [sp, #N]`。
fn is_stack_restore(word: u32) -> bool {
    word & 0xFFE0_0FFF == 0xF840_07FE // ldr x30, [sp], #imm
        || word & 0xFFC0_03E0 == 0xA8C0_03E0 // ldp x, x, [sp], #imm
        || word & 0xFFC0_03E0 == 0xA940_03E0 // ldp x, x, [sp, #imm]
}

fn is_barrier(word: u32) -> bool {
    word & 0xFFFF_F0FF == 0xD503_30BF // dmb
}

fn is_paciasp(word: u32) -> bool {
    word == 0xD503_233F
}

fn is_autiasp(word: u32) -> bool {
    word == 0xD503_23BF
}

fn is_nop(word: u32) -> bool {
    word == 0xD503_201F
}

/// `str xt, [xn]` / `str xt, [xn, #imm]` / `stp xt, xt2, [xn, #imm]`（xn 可以是 sp：帧上的临时）。
fn try_store_through_register(word: u32) -> Option<usize> {
    if word & 0xFFC0_0000 == 0xF900_0000 // str x, [xn, #imm]
        || word & 0xFFC0_0000 == 0xB900_0000 // str w, [xn, #imm]
        || word & 0xFFC0_0000 == 0xA900_0000
    {
        // stp x, x, [xn, #imm]
        Some(((word >> 5) & 0x1F) as usize)
    } else {
        None
    }
}

/// `sub xd, xn, #imm`（开帧 `sub sp, sp, #N`）。
fn try_sub_immediate(word: u32) -> Option<usize> {
    if word & 0xFF80_0000 == 0xD100_0000 {
        Some((word & 0x1F) as usize)
    } else {
        None
    }
}

/// `ldr xt, [xn, #imm]` / `ldr wt` / `ldrb` / `ldrh`：目标寄存器的值不再可知。
fn try_load_into(word: u32) -> Option<usize> {
    if word & 0xFFC0_0000 == 0xF940_0000
        || word & 0xFFC0_0000 == 0xB940_0000
        || word & 0xFFC0_0000 == 0x3940_0000
        || word & 0xFFC0_0000 == 0x7940_0000
    {
        Some((word & 0x1F) as usize)
    } else {
        None
    }
}

// ---------------------------------------------------------------------------
// AArch32 `Read` (A32 / T32 helper bodies)

use khymics_frontend::disasm::aarch32::decoder::ExarmoArm32Decoder;
use khymics_frontend::disasm::instruction_model::{
    ConditionCode, DecodedInstruction, IInstructionDecoder, MemoryOperand, Operand, OperandKind,
    Register, RegisterClass,
};

#[derive(Clone, Debug)]
enum Arm32TraceValue {
    Source(HelperBodyTraceSource),
    Literal(u64),
}

fn arm32_register_physical(register: &Register) -> Option<usize> {
    if !matches!(
        register.class,
        RegisterClass::GeneralPurpose | RegisterClass::StackPointer | RegisterClass::System
    ) {
        return None;
    }
    match register.index {
        0..=15 => Some(register.index as usize),
        30 => Some(14),
        _ => None,
    }
}

fn arm32_core_register(operand: &Operand) -> Option<usize> {
    if operand.kind != OperandKind::Register {
        return None;
    }
    operand.register.as_ref().and_then(arm32_register_physical)
}

fn arm32_memory(operand: &Operand) -> Option<&MemoryOperand> {
    if operand.kind != OperandKind::Memory {
        return None;
    }
    operand.memory.as_ref()
}

fn arm32_is_pc(operand: &Operand) -> bool {
    operand.kind == OperandKind::Register
        && operand
            .register
            .as_ref()
            .is_some_and(|register| register.name.eq_ignore_ascii_case("pc"))
}

fn arm32_list_names(instruction: &DecodedInstruction) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    for operand in &instruction.operands {
        if operand.kind == OperandKind::RegisterList
            && let Some(text) = operand.text.as_ref()
        {
            for part in text.trim_matches(|c| c == '{' || c == '}').split(',') {
                let name = part.trim().to_lowercase();
                if !name.is_empty() {
                    names.push(name);
                }
            }
        }
    }
    names
}

fn arm32_physical_from_name(name: &str) -> Option<usize> {
    match name {
        "sp" => Some(13),
        "lr" => Some(14),
        "pc" => Some(15),
        "fp" => Some(11),
        "ip" => Some(12),
        _ => name
            .strip_prefix('r')
            .and_then(|number| number.parse::<usize>().ok())
            .filter(|number| *number <= 12),
    }
}

fn arm32_pc_relative(instruction: &DecodedInstruction) -> u64 {
    if instruction.thumb {
        (instruction.address + 4) & !3
    } else {
        instruction.address + 8
    }
}

fn arm32_source(value: &Arm32TraceValue) -> HelperBodyTraceSource {
    match value {
        Arm32TraceValue::Source(source) => source.clone(),
        Arm32TraceValue::Literal(literal) => {
            HelperBodyTraceSource::Address(literal & 0xFFFF_FFFF)
        }
    }
}

fn arm32_constant(value: &Arm32TraceValue) -> Option<u64> {
    match value {
        Arm32TraceValue::Literal(literal) => Some(literal & 0xFFFF_FFFF),
        Arm32TraceValue::Source(HelperBodyTraceSource::Address(address)) => {
            Some(address & 0xFFFF_FFFF)
        }
        _ => None,
    }
}

fn arm32_call_arguments(registers: &[Arm32TraceValue; 16]) -> Vec<HelperBodyTraceSource> {
    registers[..4].iter().map(arm32_source).collect()
}

fn arm32_data_destination(instruction: &DecodedInstruction) -> Option<usize> {
    let mnemonic = instruction.mnemonic.as_str();
    if matches!(
        mnemonic,
        "cmp" | "cmn" | "tst" | "teq" | "cbz" | "cbnz"
            | "str" | "strb" | "strh" | "strd" | "strt"
            | "strex" | "strexb" | "strexh" | "strexd"
            | "push" | "stm" | "stmia" | "stmea" | "stmdb" | "stmfd" | "stmib" | "stmda"
    ) {
        return None;
    }
    let destination = instruction.operands.first().and_then(arm32_core_register)?;
    if destination == 13 || destination == 15 {
        return None;
    }
    Some(destination)
}

fn arm32_read_code(image: &ElfImage, entry: u64, max_bytes: u64) -> Vec<u8> {
    let mut bytes: Vec<u8> = Vec::new();
    let mut address = entry;
    while (bytes.len() as u64) < max_bytes {
        let Some(word) = image.try_read_uint32(address) else {
            break;
        };
        bytes.extend_from_slice(&word.to_le_bytes());
        address = address.wrapping_add(4);
    }
    bytes
}

impl HelperBodyTrace {
    /// AArch32 直线轨迹读取（`Read` 的 A32/T32 版）：解 A32/T32 指令，
    /// 认 push/pop/b/bx/bl/mov/movw/movt/add/sub/adr/ldr/str 与 VFP 指令。
    /// 给了 `no_return` 时，普通运算/访存只丢掉写目标寄存器的已知值继续走，
    /// 直到落到已知不返回的调用上；条件指令与间接跳转一律收尾。
    pub fn read_arm32(
        image: &ElfImage,
        entry: u64,
        end: Option<u64>,
        maximum_instructions: i32,
        no_return: Option<&dyn Fn(u64) -> bool>,
    ) -> Self {
        let base_entry = entry & !1;
        let mut registers: [Arm32TraceValue; 16] = std::array::from_fn(|index| {
            if index < 4 {
                Arm32TraceValue::Source(HelperBodyTraceSource::Argument(index as i32))
            } else {
                Arm32TraceValue::Source(HelperBodyTraceSource::Unknown)
            }
        });
        let mut calls: Vec<HelperBodyTraceCallSite> = Vec::new();
        let mut stores = false;
        let mut barriers: i64 = 0;
        let mut substantive: i64 = 0;
        let max_bytes = match end {
            Some(bound) if bound > base_entry => {
                std::cmp::min((maximum_instructions.max(0) as u64) * 4, bound - base_entry)
            }
            _ => (maximum_instructions.max(0) as u64) * 4,
        };
        let bytes = arm32_read_code(image, base_entry, max_bytes);
        let decoded = ExarmoArm32Decoder::new().decode(&bytes, entry, maximum_instructions);
        let make_trace = |calls: &[HelperBodyTraceCallSite],
                          tail_target: Option<u64>,
                          returns: bool,
                          opaque: bool,
                          stores: bool,
                          result_source: HelperBodyTraceSource,
                          is_barrier_only: bool|
         -> HelperBodyTrace {
            HelperBodyTrace {
                entry,
                calls: Arc::from(calls.to_vec()),
                tail_target,
                returns,
                opaque,
                stores_through_first_argument: stores,
                result_source,
                is_barrier_only,
            }
        };
        let mut strict: Option<HelperBodyTrace> = None;

        for instruction in decoded.instructions.iter() {
            let mnemonic = instruction.mnemonic.as_str();
            let unconditional = instruction.condition == ConditionCode::None;

            if mnemonic == "nop" || mnemonic == "it" {
                continue;
            }
            if matches!(mnemonic, "dmb" | "dsb" | "isb" | "clrex") {
                barriers += 1;
                continue;
            }
            if mnemonic == "bx" {
                let target = instruction.operands.first().and_then(arm32_core_register);
                if target == Some(14) && unconditional {
                    return finish_trace(
                        &strict,
                        make_trace(
                            &calls,
                            None,
                            true,
                            false,
                            stores,
                            arm32_source(&registers[0]),
                            barriers > 0 && substantive == 0,
                        ),
                    );
                }
                let stopped = make_trace(
                    &calls,
                    None,
                    false,
                    true,
                    stores,
                    arm32_source(&registers[0]),
                    false,
                );
                if no_return.is_some() || !unconditional {
                    return finish_trace(&strict, stopped);
                }
                if strict.is_none() {
                    strict = Some(stopped);
                }
                registers.fill(Arm32TraceValue::Source(HelperBodyTraceSource::Unknown));
                continue;
            }
            if matches!(
                mnemonic,
                "pop" | "ldm" | "ldmia" | "ldmfd" | "ldmdb" | "ldmea" | "ldmib"
            ) {
                let names = arm32_list_names(instruction);
                let mut restores_pc = false;
                let mut restored: Vec<usize> = Vec::new();
                for name in &names {
                    if let Some(index) = arm32_physical_from_name(name) {
                        if index == 15 {
                            restores_pc = true;
                        } else if index != 13 {
                            restored.push(index);
                        }
                    }
                }
                if restores_pc {
                    if unconditional {
                        return finish_trace(
                            &strict,
                            make_trace(
                                &calls,
                                None,
                                true,
                                false,
                                stores,
                                arm32_source(&registers[0]),
                                barriers > 0 && substantive == 0,
                            ),
                        );
                    }
                    let stopped = make_trace(
                        &calls,
                        None,
                        false,
                        true,
                        stores,
                        arm32_source(&registers[0]),
                        false,
                    );
                    return finish_trace(&strict, stopped);
                }
                substantive += 1;
                for index in restored {
                    registers[index] = Arm32TraceValue::Source(HelperBodyTraceSource::Unknown);
                }
                continue;
            }
            substantive += 1;

            if matches!(
                mnemonic,
                "push" | "stmdb" | "stmfd" | "stm" | "stmia" | "stmea" | "vpush" | "vstm"
                    | "vstmia" | "vstmdb"
            ) {
                let base = instruction.operands.iter().find_map(|operand| {
                    arm32_memory(operand)
                        .and_then(|memory| memory.base.as_ref())
                        .and_then(arm32_register_physical)
                        .or_else(|| {
                            if mnemonic.starts_with("stm") {
                                arm32_core_register(operand)
                            } else {
                                None
                            }
                        })
                });
                if base == Some(0) {
                    stores = true;
                }
                continue;
            }
            if mnemonic.starts_with("str") || mnemonic.starts_with("vstr") {
                let base = instruction.operands.iter().find_map(|operand| {
                    arm32_memory(operand)
                        .and_then(|memory| memory.base.as_ref())
                        .and_then(arm32_register_physical)
                });
                if base == Some(0) {
                    stores = true;
                }
                continue;
            }
            if mnemonic == "b" || mnemonic == "bl" || mnemonic == "blx" {
                if !unconditional {
                    let stopped = make_trace(
                        &calls,
                        None,
                        false,
                        true,
                        stores,
                        arm32_source(&registers[0]),
                        false,
                    );
                    return finish_trace(&strict, stopped);
                }
                match mnemonic {
                    "b" => {
                        if let Some(target) = instruction.branch_target {
                            calls.push(HelperBodyTraceCallSite {
                                target,
                                arguments: Arc::from(arm32_call_arguments(&registers)),
                                is_tail: true,
                            });
                            return finish_trace(
                                &strict,
                                make_trace(
                                    &calls,
                                    Some(target),
                                    false,
                                    false,
                                    stores,
                                    arm32_source(&registers[0]),
                                    false,
                                ),
                            );
                        }
                        let stopped = make_trace(
                            &calls,
                            None,
                            false,
                            true,
                            stores,
                            arm32_source(&registers[0]),
                            false,
                        );
                        return finish_trace(&strict, stopped);
                    }
                    _ => {
                        let Some(target) = instruction.branch_target else {
                            let stopped = make_trace(
                                &calls,
                                None,
                                false,
                                true,
                                stores,
                                arm32_source(&registers[0]),
                                false,
                            );
                            return finish_trace(&strict, stopped);
                        };
                        calls.push(HelperBodyTraceCallSite {
                            target,
                            arguments: Arc::from(arm32_call_arguments(&registers)),
                            is_tail: false,
                        });
                        if no_return.is_some_and(|predicate| predicate(target)) {
                            return make_trace(
                                &calls,
                                None,
                                false,
                                false,
                                stores,
                                HelperBodyTraceSource::Unknown,
                                false,
                            );
                        }
                        for index in [0usize, 1, 2, 3, 12, 14] {
                            registers[index] = Arm32TraceValue::Source(HelperBodyTraceSource::Unknown);
                        }
                        continue;
                    }
                }
            }
            if mnemonic == "mov" || mnemonic == "movs" {
                if let Some(destination) = instruction.operands.first().and_then(arm32_core_register)
                    && destination < 13
                {
                    let value = match instruction.operands.get(1) {
                        Some(operand) if operand.kind == OperandKind::Register => {
                            arm32_core_register(operand)
                                .map(|source| registers[source].clone())
                                .unwrap_or(Arm32TraceValue::Source(HelperBodyTraceSource::Unknown))
                        }
                        Some(operand) if operand.kind == OperandKind::Immediate => {
                            if operand.immediate.unwrap_or(0) == 0 {
                                Arm32TraceValue::Source(HelperBodyTraceSource::Zero)
                            } else {
                                Arm32TraceValue::Source(HelperBodyTraceSource::Unknown)
                            }
                        }
                        _ => Arm32TraceValue::Source(HelperBodyTraceSource::Unknown),
                    };
                    registers[destination] = value;
                    continue;
                }
            }
            if mnemonic == "movw" || mnemonic == "movt" {
                if let Some(destination) = instruction.operands.first().and_then(arm32_core_register)
                    && destination < 13
                {
                    let immediate = instruction
                        .operands
                        .get(1)
                        .and_then(|operand| operand.immediate)
                        .unwrap_or(0) as u64
                        & 0xFFFF;
                    registers[destination] = if mnemonic == "movw" {
                        Arm32TraceValue::Literal(immediate)
                    } else {
                        match registers[destination] {
                            Arm32TraceValue::Literal(low) => {
                                Arm32TraceValue::Literal((low & 0xFFFF) | (immediate << 16))
                            }
                            _ => Arm32TraceValue::Source(HelperBodyTraceSource::Unknown),
                        }
                    };
                    continue;
                }
            }
            if mnemonic == "adr" || mnemonic == "adrw" {
                if let Some(destination) = instruction.operands.first().and_then(arm32_core_register)
                    && destination < 13
                {
                    let value = instruction
                        .operands
                        .iter()
                        .find(|operand| operand.kind == OperandKind::Immediate)
                        .and_then(|operand| operand.immediate)
                        .map(|address| {
                            Arm32TraceValue::Source(HelperBodyTraceSource::Address(
                                address as u64 & 0xFFFF_FFFF,
                            ))
                        })
                        .unwrap_or(Arm32TraceValue::Source(HelperBodyTraceSource::Unknown));
                    registers[destination] = value;
                    continue;
                }
            }
            if matches!(
                mnemonic,
                "add" | "adds" | "addw" | "sub" | "subs" | "subw"
            ) && let Some(destination) =
                instruction.operands.first().and_then(arm32_core_register)
            {
                if destination == 13 {
                    continue;
                }
                if destination < 13 {
                    let subtract = mnemonic.starts_with("sub");
                    let operands = &instruction.operands;
                    let pc_source = operands.iter().skip(1).any(arm32_is_pc);
                    let (base_operand, second_operand) = if operands.len() >= 3 {
                        (operands.get(1), operands.get(2))
                    } else {
                        (operands.first(), operands.get(1))
                    };
                    let mut value: Option<Arm32TraceValue> = None;
                    if pc_source {
                        let other = operands.iter().skip(1).find(|operand| !arm32_is_pc(operand));
                        if let Some(other) = other {
                            let offset: Option<i64> = match other.kind {
                                OperandKind::Immediate => other
                                    .immediate
                                    .map(|immediate| (immediate as i64) & 0xFFFF_FFFF),
                                OperandKind::Register => arm32_core_register(other)
                                    .and_then(|index| arm32_constant(&registers[index]))
                                    .map(|value| value as i64),
                                _ => None,
                            };
                            if let Some(offset) = offset {
                                let pc = arm32_pc_relative(instruction) as i64;
                                let address = if subtract {
                                    pc.wrapping_sub(offset)
                                } else {
                                    pc.wrapping_add(offset)
                                };
                                value = Some(Arm32TraceValue::Source(
                                    HelperBodyTraceSource::Address((address as u64) & 0xFFFF_FFFF),
                                ));
                            }
                        }
                    } else if let (Some(base_operand), Some(second_operand)) =
                        (base_operand, second_operand)
                    {
                        let base_value = (base_operand.kind == OperandKind::Register)
                            .then(|| {
                                arm32_core_register(base_operand).map(|index| &registers[index])
                            })
                            .flatten();
                        let other: Option<i64> = match second_operand.kind {
                            OperandKind::Immediate => second_operand
                                .immediate
                                .map(|immediate| (immediate as i64) & 0xFFFF_FFFF),
                            OperandKind::Register => arm32_core_register(second_operand)
                                .and_then(|index| arm32_constant(&registers[index]))
                                .map(|value| value as i64),
                            _ => None,
                        };
                        if let (Some(base_value), Some(other)) = (base_value, other) {
                            let combine = |base: u64| -> u64 {
                                let result = if subtract {
                                    (base as i64).wrapping_sub(other)
                                } else {
                                    (base as i64).wrapping_add(other)
                                };
                                (result as u64) & 0xFFFF_FFFF
                            };
                            value = match base_value {
                                Arm32TraceValue::Literal(literal) => {
                                    Some(Arm32TraceValue::Literal(combine(*literal)))
                                }
                                Arm32TraceValue::Source(HelperBodyTraceSource::Address(
                                    address,
                                )) => Some(Arm32TraceValue::Source(
                                    HelperBodyTraceSource::Address(combine(*address)),
                                )),
                                _ => None,
                            };
                        }
                    }
                    registers[destination] = value.unwrap_or(Arm32TraceValue::Source(
                        HelperBodyTraceSource::Unknown,
                    ));
                    continue;
                }
            }
            if mnemonic.starts_with("ldr") && !mnemonic.starts_with("ldrex") {
                let destinations: Vec<usize> = instruction
                    .operands
                    .iter()
                    .filter_map(arm32_core_register)
                    .filter(|index| *index < 13)
                    .collect();
                if !destinations.is_empty() {
                    let mut loaded =
                        Arm32TraceValue::Source(HelperBodyTraceSource::Unknown);
                    let memory = instruction.operands.iter().find_map(arm32_memory);
                    if let Some(memory) = memory {
                        let base_is_pc = memory
                            .base
                            .as_ref()
                            .is_some_and(|register| register.name.eq_ignore_ascii_case("pc"));
                        if base_is_pc && mnemonic == "ldr" {
                            let address: Option<u64> = if let Some(index_register) =
                                memory.index.as_ref()
                            {
                                arm32_register_physical(index_register)
                                    .and_then(|index| arm32_constant(&registers[index]))
                                    .map(|offset| {
                                        let shift = memory.shift.clamp(0, 31) as u32;
                                        let scaled = offset.wrapping_shl(shift) & 0xFFFF_FFFF;
                                        if memory.subtract_index {
                                            arm32_pc_relative(instruction)
                                                .wrapping_sub(scaled)
                                                & 0xFFFF_FFFF
                                        } else {
                                            arm32_pc_relative(instruction)
                                                .wrapping_add(scaled)
                                                & 0xFFFF_FFFF
                                        }
                                    })
                            } else {
                                let displacement = memory.displacement as i64 as u64;
                                Some(if memory.subtract_index {
                                    arm32_pc_relative(instruction)
                                        .wrapping_sub(displacement)
                                        & 0xFFFF_FFFF
                                } else {
                                    arm32_pc_relative(instruction)
                                        .wrapping_add(displacement)
                                        & 0xFFFF_FFFF
                                })
                            };
                            if let Some(address) = address
                                && let Some(word) = image.try_read_uint32(address)
                            {
                                loaded = Arm32TraceValue::Literal(word as u64);
                            }
                        }
                    } else if mnemonic == "ldr"
                        && let Some(address) = instruction
                            .operands
                            .iter()
                            .find(|operand| operand.kind == OperandKind::Immediate)
                            .and_then(|operand| operand.immediate)
                        && address >= 0
                        && let Some(word) = image.try_read_uint32(address as u64)
                    {
                        loaded = Arm32TraceValue::Literal(word as u64);
                    }
                    for (position, destination) in destinations.iter().enumerate() {
                        registers[*destination] = if position == 0 {
                            loaded.clone()
                        } else {
                            Arm32TraceValue::Source(HelperBodyTraceSource::Unknown)
                        };
                    }
                    continue;
                }
            }
            if mnemonic.starts_with('v') || mnemonic == "mrs" || mnemonic == "msr" {
                if mnemonic == "vmov" || mnemonic == "vmovs" || mnemonic == "vmrs" {
                    if let Some(destination) =
                        instruction.operands.first().and_then(arm32_core_register)
                        && destination < 13
                    {
                        registers[destination] =
                            Arm32TraceValue::Source(HelperBodyTraceSource::Unknown);
                    }
                }
                continue;
            }
            let stopped = make_trace(
                &calls,
                None,
                false,
                true,
                stores,
                arm32_source(&registers[0]),
                false,
            );
            let loose_stop = !unconditional
                || matches!(mnemonic, "cbz" | "cbnz" | "svc" | "bkpt" | "udf");
            if no_return.is_none() || loose_stop {
                return finish_trace(&strict, stopped);
            }
            if strict.is_none() {
                strict = Some(stopped);
            }
            if let Some(destination) = arm32_data_destination(instruction) {
                registers[destination] = Arm32TraceValue::Source(HelperBodyTraceSource::Unknown);
            }
        }

        let final_address = decoded
            .instructions
            .last()
            .map(|instruction| instruction.address + instruction.size.max(0) as u64)
            .unwrap_or(base_entry);
        let fell_off_end = end.is_some_and(|known| final_address >= known);
        finish_trace(
            &strict,
            make_trace(
                &calls,
                None,
                false,
                !fell_off_end,
                stores,
                arm32_source(&registers[0]),
                false,
            ),
        )
    }
}
