//! Port of `Khymics.Decompiler/Binary/FirstArgumentReturn.cs`.
//!
//! 一个函数是否把入口时的 `x0` 原样返回：所有到达 `ret` 的路径上，`x0` 装的都是入口那颗值。
//! 在函数自己的控制流上做数据流：追踪哪些寄存器 / 栈格装着入口 `x0`，寄存器拷贝与栈上的溢出 / 恢复传递它，
//! `bl` 按 AAPCS64 破坏 `x0–x18` 与 `x30`（`x19–x28` 由被调方保存），不返回的调用截断路径。
//! 函数范围取自 eh_frame 的 FDE。只看机器码本身，不认函数名、不按 Unity 版本分支：
//! 例如 2021–6000 的 `ClassInlines::InitFromCodegenSlow(klass)` 返回 klass，这里证得出来；
//! 2020 的同名函数返回 bool，这里证不出来。证不出来一律为假。

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Mutex;

use crate::disasm::instruction_model::{
    DecodedInstruction, IInstructionDecoder, Operand, OperandKind, Register, RegisterClass,
};

use super::eh_frame_models::EhFrameFde;
use super::eh_frame_reader::EhFrameReader;
use super::elf_image::ElfImage;
use super::error::BinaryImageError;

thread_local! {
    /// C# `AsyncLocal<HashSet<ulong>?>` — 每条调用链自己的递归环检测集合。
    static IN_PROGRESS: RefCell<HashSet<u64>> = RefCell::new(HashSet::new());
}

/// `FirstArgumentReturn`.
pub struct FirstArgumentReturn<'a> {
    decode: Box<dyn Fn(u64) -> Option<DecodedInstruction> + Send + Sync + 'a>,
    function: Box<dyn Fn(u64) -> Option<(u64, u64)> + Send + Sync + 'a>,
    no_return: HashSet<u64>,
    cache: Mutex<HashMap<u64, bool>>,
    instructions: Mutex<HashMap<u64, Option<DecodedInstruction>>>,
}

const INSTRUCTION_BUDGET: i32 = 600;

impl<'a> FirstArgumentReturn<'a> {
    /// `decode`：取一条指令（读不到为空）。
    /// `function`：包含该地址的函数的 `[起, 止)`（取不到为空）。
    /// `no_return`：不返回的函数入口。
    pub fn new(
        decode: Box<dyn Fn(u64) -> Option<DecodedInstruction> + Send + Sync + 'a>,
        function: Box<dyn Fn(u64) -> Option<(u64, u64)> + Send + Sync + 'a>,
        no_return: HashSet<u64>,
    ) -> Self {
        Self {
            decode,
            function,
            no_return,
            cache: Mutex::new(HashMap::new()),
            instructions: Mutex::new(HashMap::new()),
        }
    }

    /// 按镜像构造：指令从 ELF 读、用给定解码器解，函数范围取 eh_frame 的 FDE。
    pub fn for_image(
        image: &'a ElfImage,
        decoder: &'a (dyn IInstructionDecoder + Send + Sync),
        no_return: &HashSet<u64>,
    ) -> Result<Self, BinaryImageError> {
        let parsed = EhFrameReader::parse(image)?;
        let mut functions = parsed.fdes;
        functions.sort_by_key(|fde| fde.start_address);

        Ok(Self::new(
            Box::new(move |address| {
                let bytes = image.read_bytes(address, 4).ok()?;
                let decoded = decoder.decode(bytes, address, 1);
                if decoded.success() && !decoded.instructions.is_empty() {
                    Some(decoded.instructions[0].clone())
                } else {
                    None
                }
            }),
            Box::new(move |address| {
                let fde = containing(&functions, address)?;
                let end = fde.end_address().ok()?;
                Some((fde.start_address, end))
            }),
            no_return.clone(),
        ))
    }

    /// C# `Holds(ulong function)`.
    pub fn holds(&self, function: u64) -> bool {
        if let Some(known) = self.cache.lock().unwrap().get(&function).copied() {
            return known;
        }

        // 用每调用链的递归环检测集合替代提前往共享 _cache 写入 false，避免并发线程读到过时的假结果。
        let entered = IN_PROGRESS.with(|active| active.borrow_mut().insert(function));
        if !entered {
            return false;
        }

        let result = self.analyze(function);
        self.cache.lock().unwrap().insert(function, result);
        IN_PROGRESS.with(|active| {
            active.borrow_mut().remove(&function);
        });
        result
    }

    fn analyze(&self, entry: u64) -> bool {
        let Some(range) = (self.function)(entry) else {
            return false;
        };

        let mut states: HashMap<u64, State> = HashMap::new();
        let mut work: Vec<u64> = Vec::new();
        states.insert(entry, State::new(1, BTreeSet::new(), 0));
        work.push(entry);

        let mut budget = INSTRUCTION_BUDGET;
        let mut returned = false;
        while let Some(address) = work.pop() {
            budget -= 1;
            if budget < 0 {
                return false;
            }

            let Some(state) = states.get(&address).cloned() else {
                return false;
            };
            let Some(instruction) = self.decode(address) else {
                return false;
            };
            let Some(next) = next_address(&instruction) else {
                return false;
            };

            let mnemonic = instruction.normalized_mnemonic();
            let operands = &instruction.operands;
            match mnemonic.as_str() {
                "ret" | "retaa" | "retab" => {
                    if (state.registers & 1) == 0 {
                        return false;
                    }

                    returned = true;
                    continue;
                }
                "br" | "braa" | "brab" | "braaz" | "brabz" => return false,
                "b" => {
                    if let Some(target) = instruction.branch_target {
                        if target >= range.0 && target < range.1 {
                            flow(&mut states, &mut work, range, target, state);
                            continue;
                        }

                        // 尾调用：结果就是被调方的返回值。
                        if (state.registers & 1) == 0 || !self.holds(target) {
                            return false;
                        }

                        returned = true;
                        continue;
                    }

                    // 没有目标：落到下面的条件分支 / Transfer 处理。
                }
                "bl" | "blr" | "blraa" | "blrab" | "blraaz" | "blrabz" => {
                    if let Some(callee) = instruction.branch_target {
                        if self.no_return.contains(&callee) {
                            continue;
                        }
                    }

                    // x0–x18 与 lr 被调用破坏；若栈地址已逃逸（如传入出参/局部指针），被调方可能改写栈槽，必须清空栈槽事实。
                    let mut after = state.clone();
                    after.registers &= !0x4007_FFFFu32;
                    if state.stack_escaped {
                        after.slots = BTreeSet::new();
                    }

                    flow(&mut states, &mut work, range, next, after);
                    continue;
                }
                "svc" | "hvc" | "smc" => return false,
                _ => {}
            }

            if mnemonic.starts_with("b.")
                || mnemonic.starts_with("bc.")
                || matches!(mnemonic.as_str(), "cbz" | "cbnz" | "tbz" | "tbnz")
            {
                let Some(branch) = instruction.branch_target else {
                    return false;
                };

                // 条件外部尾调用（如 `b.eq other_func`）：绝不能静默忽略函数外分支！
                if branch < range.0 || branch >= range.1 {
                    if (state.registers & 1) == 0 || !self.holds(branch) {
                        return false;
                    }

                    returned = true;
                } else {
                    flow(&mut states, &mut work, range, branch, state.clone());
                }

                flow(&mut states, &mut work, range, next, state);
                continue;
            }

            let Some(after) = transfer(&instruction, &mnemonic, operands, &state) else {
                return false;
            };

            flow(&mut states, &mut work, range, next, after);
        }

        returned
    }

    fn decode(&self, address: u64) -> Option<DecodedInstruction> {
        if let Some(cached) = self.instructions.lock().unwrap().get(&address).cloned() {
            return cached;
        }

        let decoded = (self.decode)(address);
        self.instructions
            .lock()
            .unwrap()
            .insert(address, decoded.clone());
        decoded
    }
}

/// 数据流状态：装着入口 x0 的寄存器（位图）、栈格（相对入口 sp 的位移）、当前 sp 相对入口的位移，以及栈地址是否已逃逸。
#[derive(Clone, Debug, PartialEq, Eq)]
struct State {
    registers: u32,
    slots: BTreeSet<i64>,
    sp: i64,
    stack_escaped: bool,
}

impl State {
    fn new(registers: u32, slots: BTreeSet<i64>, sp: i64) -> Self {
        Self {
            registers,
            slots,
            sp,
            stack_escaped: false,
        }
    }

    fn meet(&self, other: &State) -> State {
        State {
            registers: self.registers & other.registers,
            slots: self
                .slots
                .intersection(&other.slots)
                .copied()
                .collect::<BTreeSet<i64>>(),
            sp: self.sp,
            stack_escaped: self.stack_escaped || other.stack_escaped,
        }
    }
}

fn flow(
    states: &mut HashMap<u64, State>,
    work: &mut Vec<u64>,
    range: (u64, u64),
    target: u64,
    incoming: State,
) {
    if target < range.0 || target >= range.1 {
        return;
    }

    let Some(existing) = states.get(&target).cloned() else {
        states.insert(target, incoming);
        work.push(target);
        return;
    };

    if existing.sp != incoming.sp {
        // 同一点上 sp 不一致：不是编译器正常产出的形状，按证不出来处理（置空让 ret 处失败）。
        states.insert(
            target,
            State {
                registers: 0,
                slots: BTreeSet::new(),
                sp: existing.sp,
                stack_escaped: existing.stack_escaped,
            },
        );
        work.push(target);
        return;
    }

    let merged = existing.meet(&incoming);
    if merged.registers != existing.registers
        || merged.slots.len() != existing.slots.len()
        || merged.stack_escaped != existing.stack_escaped
    {
        states.insert(target, merged);
        work.push(target);
    }
}

fn is_no_destination(mnemonic: &str) -> bool {
    const NO_DESTINATION: &[&str] = &[
        "cmp", "cmn", "tst", "fcmp", "fcmpe", "ccmp", "ccmn", "fccmp", "fccmpe", "nop", "dmb",
        "dsb", "isb", "prfm", "prfum", "hint", "bti", "clrex", "yield", "sev", "sevl", "wfe",
        "wfi", "msr", "setf8", "setf16", "rmif", "cfinv", "axflag", "xaflag",
    ];
    NO_DESTINATION.contains(&mnemonic)
}

fn is_pure_full_width_load(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "ldr"
            | "ldur"
            | "ldp"
            | "ldnp"
            | "ldar"
            | "ldapr"
            | "ldapur"
            | "ldlar"
            | "ldxr"
            | "ldaxr"
            | "ldxp"
            | "ldaxp"
    )
}

fn is_lse_atomic_memory(mnemonic: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "cas", "swp", "ldadd", "stadd", "ldclr", "stclr", "ldeor", "steor", "ldset", "stset",
        "ldsmax", "stsmax", "ldsmin", "stsmin", "ldumax", "stumax", "ldumin", "stumin",
    ];
    PREFIXES.iter().any(|prefix| mnemonic.starts_with(prefix))
}

fn mask(index: i32) -> u32 {
    1u32.wrapping_shl(index as u32)
}

fn bit(registers: u32, register: &Register) -> bool {
    register.class == RegisterClass::GeneralPurpose
        && (0..=30).contains(&register.index)
        && (registers & mask(register.index)) != 0
}

fn next_address(instruction: &DecodedInstruction) -> Option<u64> {
    let size = u64::try_from(instruction.size).ok()?;
    instruction.address.checked_add(size)
}

fn transfer(
    _instruction: &DecodedInstruction,
    mnemonic: &str,
    operands: &[Operand],
    state: &State,
) -> Option<State> {
    if matches!(
        mnemonic,
        "paciasp" | "pacibsp" | "autiasp" | "autibsp" | "xpaclri"
    ) {
        return Some(State {
            registers: state.registers & !mask(30),
            ..state.clone()
        });
    }

    if matches!(
        mnemonic,
        "pacia1716" | "pacib1716" | "autia1716" | "autib1716"
    ) {
        return Some(State {
            registers: state.registers & !mask(17),
            ..state.clone()
        });
    }

    // 栈指针本身的调整：sub/add sp, sp, #imm。
    if matches!(mnemonic, "sub" | "add")
        && operands.len() == 3
        && is_stack_pointer(operands[0].register.as_ref())
        && is_stack_pointer(operands[1].register.as_ref())
        && operands[2].immediate.is_some()
    {
        let amount = operands[2].immediate.unwrap_or(0);
        let delta = if mnemonic == "sub" {
            amount.wrapping_neg()
        } else {
            amount
        };
        return Some(State {
            sp: state.sp.wrapping_add(delta),
            ..state.clone()
        });
    }

    let memory_index = operands
        .iter()
        .position(|operand| operand.kind == OperandKind::Memory);
    if let Some(memory_index) = memory_index {
        if let Some(memory) = operands[memory_index].memory.as_ref() {
            let data: Vec<Register> = operands[..memory_index]
                .iter()
                .filter_map(|operand| operand.register.clone())
                .collect();
            let is_lse = is_lse_atomic_memory(mnemonic);
            let is_store = mnemonic.starts_with("st");
            let is_pure_load = !is_store && !is_lse && is_pure_full_width_load(mnemonic);
            let on_stack = memory
                .base
                .as_ref()
                .map(|basis| basis.class == RegisterClass::StackPointer)
                .unwrap_or(false)
                && memory.index.is_none();
            let post_amount = if memory.post_indexed
                && memory_index + 1 < operands.len()
                && operands[memory_index + 1].immediate.is_some()
            {
                operands[memory_index + 1].immediate.unwrap_or(0)
            } else {
                0
            };
            let sp = state.sp;
            let address: i64 = if on_stack {
                if memory.post_indexed {
                    sp
                } else {
                    sp.wrapping_add(memory.displacement)
                }
            } else {
                0
            };

            let mut registers = state.registers;
            let mut slots = state.slots.clone();
            if is_lse {
                // LSE 原子指令既修改内存又可能写回旧值寄存器（cas 写 operands[0]，ldadd/swp 写 operands[1]）：
                // 绝不当普通加载恢复入口 x0，且对可能别名的栈槽保守失效。
                if mnemonic.starts_with("cas") {
                    let count: usize = if mnemonic.starts_with("casp") { 2 } else { 1 };
                    for item in data.iter().take(count) {
                        if item.class == RegisterClass::GeneralPurpose
                            && (0..=30).contains(&item.index)
                        {
                            registers &= !mask(item.index);
                        }
                    }
                } else if !is_store
                    && data.len() >= 2
                    && data[1].class == RegisterClass::GeneralPurpose
                    && (0..=30).contains(&data[1].index)
                {
                    registers &= !mask(data[1].index);
                }

                slots = BTreeSet::new();
                return Some(State {
                    registers,
                    slots,
                    sp,
                    stack_escaped: state.stack_escaped,
                });
            }

            let is_exclusive_store = mnemonic.starts_with("stxr")
                || mnemonic.starts_with("stlxr")
                || mnemonic == "stxp"
                || mnemonic == "stlxp";
            let mut data_start = 0;
            if is_exclusive_store && !data.is_empty() {
                // stxr/stlxr/stxp/stlxp 的 operands[0] 是状态寄存器 Ws（写入 0/1），必须失效其追踪位。
                let status = &data[0];
                if status.class == RegisterClass::GeneralPurpose && (0..=30).contains(&status.index)
                {
                    registers &= !mask(status.index);
                }

                data_start = 1;
            }

            for index in data_start..data.len() {
                let register = &data[index];
                let wide = register.class == RegisterClass::GeneralPurpose && register.width == 64;
                let width_bytes = std::cmp::max(register.width / 8, 1);
                let data_ordinal = (index - data_start) as i64;
                let slot = address.wrapping_add(data_ordinal.wrapping_mul(width_bytes as i64));
                if is_store {
                    if !on_stack {
                        // 非 sp 基址的写（如 `[x29, #-8]` 或经逃逸栈指针写入）可能覆盖已追踪栈槽，保守失效。
                        if memory.base.as_ref().map(|basis| basis.index) == Some(29)
                            || state.stack_escaped
                        {
                            slots = BTreeSet::new();
                        }

                        continue;
                    }

                    // 任何与 [slot, slot + widthBytes) 重叠的 8 字节栈槽（例如 str w1, [sp, #12] 覆盖 [sp, #8] 高半部）都必须失效。
                    let mut overlap = slots.clone();
                    let limit = slot.wrapping_add(width_bytes as i64);
                    for existing in &slots {
                        if *existing < limit && existing.wrapping_add(8) > slot {
                            overlap.remove(existing);
                        }
                    }

                    if wide && bit(registers, register) {
                        overlap.insert(slot);
                    }

                    slots = overlap;
                } else if register.class == RegisterClass::GeneralPurpose
                    && (0..=30).contains(&register.index)
                {
                    // 只有纯 64 位整宽加载（非 ldrsw/ldrsb/ldrsh/ldrb/ldrh/ldpsw 等窄/符号扩展加载）才能恢复入口 x0！
                    if on_stack && wide && is_pure_load && slots.contains(&slot) {
                        registers |= mask(register.index);
                    } else {
                        registers &= !mask(register.index);
                    }
                }
            }

            // 写回改 sp：前变址 [sp, #d]! 先改，后变址 [sp], #d 后改。
            let mut sp = sp;
            if on_stack && (memory.write_back || memory.post_indexed) {
                sp = sp.wrapping_add(if memory.post_indexed {
                    post_amount
                } else {
                    memory.displacement
                });
            } else if memory.write_back || memory.post_indexed {
                // 基址寄存器被改写：不再装入口 x0。
                if let Some(basis) = memory.base.as_ref() {
                    if basis.class == RegisterClass::GeneralPurpose {
                        registers &= !mask(basis.index);
                    }
                }
            }

            return Some(State {
                registers,
                slots,
                sp,
                stack_escaped: state.stack_escaped,
            });
        }
    }

    if is_no_destination(mnemonic) || operands.is_empty() {
        return Some(state.clone());
    }

    let Some(destination) = operands[0].register.as_ref() else {
        return Some(state.clone());
    };

    if destination.class == RegisterClass::StackPointer {
        // 别的方式改 sp（mov sp, x29 一类）：跟不住。
        return None;
    }

    if destination.class != RegisterClass::GeneralPurpose || !(0..=30).contains(&destination.index)
    {
        return Some(state.clone());
    }

    // 取栈指针地址存入非帧指针寄存器（如 `add x1, sp, #8` / `mov x0, sp`）：标记栈地址可能逃逸到别名存储或被调方。
    let escaped = state.stack_escaped
        || (destination.index != 29
            && operands[1..].iter().any(|operand| {
                operand
                    .register
                    .as_ref()
                    .map(|register| register.class == RegisterClass::StackPointer)
                    .unwrap_or(false)
            }));

    let cleared = state.registers & !mask(destination.index);
    if mnemonic == "mov"
        && destination.width == 64
        && operands.len() == 2
        && operands[1]
            .register
            .as_ref()
            .map(|source| {
                source.class == RegisterClass::GeneralPurpose
                    && source.width == 64
                    && bit(state.registers, source)
            })
            .unwrap_or(false)
    {
        return Some(State {
            registers: cleared | mask(destination.index),
            stack_escaped: escaped,
            ..state.clone()
        });
    }

    Some(State {
        registers: cleared,
        stack_escaped: escaped,
        ..state.clone()
    })
}

fn is_stack_pointer(register: Option<&Register>) -> bool {
    register
        .map(|register| register.class == RegisterClass::StackPointer)
        .unwrap_or(false)
}

fn containing(functions: &[EhFrameFde], address: u64) -> Option<&EhFrameFde> {
    let mut low: isize = 0;
    let mut high: isize = functions.len() as isize - 1;
    while low <= high {
        let middle = ((low + high) / 2) as usize;
        let fde = &functions[middle];
        if fde.contains(address) {
            return Some(fde);
        }

        if address < fde.start_address {
            high = middle as isize - 1;
        } else {
            low = middle as isize + 1;
        }
    }

    None
}
