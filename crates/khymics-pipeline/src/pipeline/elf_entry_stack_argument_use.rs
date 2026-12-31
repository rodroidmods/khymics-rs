//! Port of `Khymics.Decompiler/Pipeline/ElfEntryStackArgumentUse.cs` (543 lines).
//!
//! 按机器码判被调函数读不读它入口栈上的实参区（AAPCS64 的 NSAA 区，相对入口 sp 的 [offset, offset + size)）。
//!
//! 从入口顺着控制流往下走，带着 sp 和「由 sp 算出来的寄存器」（帧指针 `mov x29, sp`、大帧里的公共基址
//! `add x8, sp, #0x1000`）相对入口 sp 的偏移；没由 sp 算出来的寄存器（省略帧指针的代码里 x29 也是）
//! 是普通指针，经它的访存不在本帧上。以这些寄存器为基址的读落进这一段就是读了；把指向入参区
//! （偏移 ≥ 0）的地址算进寄存器也算读（取址交给调用、`memcpy` 的源）。派生寄存器拿去做别的运算
//! （按下标算地址）说不清落在哪，也算读。`bl` / `blr` 时 sp 已经低于入口（开了帧），被调方的入参区
//! 在本帧里，够不着这一段；sp 还在入口时被调方读的就是这一段，当读了。调用之后
//! x0–x18 不再是原来的值。`b` 接着往目标走（尾调用的被调方读的就是这一段）。抛异常从调用点进
//! 落地点：调用点落在 LSDA 的调用点区间里，就带着调用时的状态再从落地点走一遍。被调方已证不返回
//! （`NoReturnAnalysis`）时调用之后没有下一条：编译器在那里不放收尾，紧跟着的是别的函数，不能接着走。
//! 走到 ABI 声明为不返回的导入（`__cxa_throw`、`abort`、`__stack_chk_fail`……）的 PLT 桩也到此为止：
//! 那几个函数的原型是 ABI 定的，实参全在寄存器里，不读栈传实参。间接跳转、sp 改成算不出的值、
//! 解不出的指令、指令看多了：都当读了。答案只在「哪条路都没读」时为 false。
//!
//! 只按编码与 LSDA 判，不看 Unity 版本、方法名。
//!
//! NOTE(port) — sibling / 接线缝（lead 接线时对齐，本文件不虚构）：
//! - 解码器用已落盘的 `khymics_frontend::disasm::instruction_model::IInstructionDecoder`
//!   （`decode(&bytes, address, 0)`，`0` = 不限条数，与 `RawArm64Decoder`/`ExarmoArm64Decoder`
//!   的既有口径一致；C# 无参 `Decode(bytes, address)` 的 capstone 调用等价于不限）。生产接线传
//!   `ExarmoArm64Decoder`（capstone 位的 canonical 替身）。
//! - C# `new ElfEntryStackArgumentUse(image, decoder, exceptionRegions, noReturn.Functions,
//!   incomingStackSize: managedRegisterBound.TryIncomingStackSize)`（`NativeDecompilerSession.cs:475`）
//!   里的 `noReturn` 是 `NoReturnAnalysisResult.Functions`（`IndexMap`）。`khymics-pipeline` 没有
//!   直接的 `indexmap` 依赖，故本文件收 `Arc<HashMap<u64, NoReturnProof>>`，接线处把
//!   `functions.iter().collect::<HashMap<_, _>>()` 传进来即可。
//! - 派生寄存器集合 C# 用 `ImmutableSortedDictionary<int, Span>`，Rust 用 `BTreeMap`（键序一致，
//!   `State.key()` 的拼法照 C# 原文）。
//! - `ConcurrentDictionary` 缓存改为 `Mutex<HashMap>`（毒化时取回内层值继续，与同 crate 既有端口一致）。
//!
//! 算术口径：C# 里未用 `checked` 的自增/加法（如 `Span.Shift`、`offset + size` 的显示）按 C#
//! unchecked 语义用 `wrapping_*`；`next_address()` 沿用前端既有实现（`checked`，溢出 panic）。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::disasm::exception_region_provider::IExceptionRegionProvider;
use khymics_frontend::disasm::instruction_model::{
    DecodedInstruction, IInstructionDecoder, MemoryOperand, OperandKind, Register, RegisterClass,
};
use khymics_frontend::disasm::no_return_analysis::NoReturnProof;
use khymics_passes::semantics::semantic_resolvers::IEntryStackArgumentUse;

/// C# `s_trace`：`IL2CPP_TRACE_STACKARGUSE=1` 时每个问到的入口打一行结果与原因。
fn trace_enabled() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| khymics_passes::cached_env!("IL2CPP_TRACE_STACKARGUSE") == Some("1"))
}

/// C# `private readonly record struct Span(long Lo, long Hi)`。
///
/// 派生寄存器相对入口 sp 的偏移，闭区间。加减立即数是精确的（两端相等）；按位置位（`orr #m`，至多加 m）、
/// 向下对齐（`and #~(2^k-1)`，至多减 2^k-1）只知道落在哪一段。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Span {
    lo: i64,
    hi: i64,
}

impl Span {
    fn new(lo: i64, hi: i64) -> Self {
        Self { lo, hi }
    }

    fn exact(value: i64) -> Self {
        Self::new(value, value)
    }

    fn shift(self, delta: i64) -> Self {
        // C# 未标注 checked 的 long 加法是不检查溢出的。
        Self::new(self.lo.wrapping_add(delta), self.hi.wrapping_add(delta))
    }
}

impl std::fmt::Display for Span {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.lo == self.hi {
            write!(f, "{}", self.lo)
        } else {
            write!(f, "{}..{}", self.lo, self.hi)
        }
    }
}

/// C# `private sealed record State(long? Sp, ImmutableSortedDictionary<int, Span> Derived)`。
///
/// 一条路上的状态：sp 相对入口 sp 的偏移（null 是说不清），和由 sp 算出来的通用寄存器（下标 → 偏移）。
#[derive(Clone, Debug)]
struct State {
    sp: Option<i64>,
    derived: BTreeMap<i32, Span>,
}

impl State {
    fn initial() -> Self {
        Self {
            sp: Some(0),
            derived: BTreeMap::new(),
        }
    }

    fn key(&self) -> String {
        let sp = self.sp.map(|v| v.to_string()).unwrap_or_default();
        let entries: Vec<String> = self
            .derived
            .iter()
            .map(|(index, span)| format!("{index}:{span}"))
            .collect();
        format!("{sp}|{}", entries.join(","))
    }
}

/// C# `internal sealed class ElfEntryStackArgumentUse(...) : IEntryStackArgumentUse`。
pub struct ElfEntryStackArgumentUse {
    image: Arc<ElfImage>,
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    exception_regions: Option<Arc<dyn IExceptionRegionProvider>>,
    no_return: Option<Arc<HashMap<u64, NoReturnProof>>>,
    maximum_instructions: i32,
    incoming_stack_size: Option<Arc<dyn Fn(u64) -> Option<i32> + Send + Sync>>,
    instructions: Mutex<HashMap<u64, Option<DecodedInstruction>>>,
    answers: Mutex<HashMap<(u64, i32, i32), bool>>,
}

impl ElfEntryStackArgumentUse {
    const STACK_POINTER: i32 = 31;

    /// 一次解码多少条（按地址缓存；数据混在代码里时 capstone 在那里停下，下次从下一处再解）。
    const DECODE_CHUNK: i32 = 32;

    /// C# 主构造：`(image, decoder, exceptionRegions, noReturn = null,
    /// maximumInstructions = 16384, incomingStackSize = null)`。
    pub fn new(
        image: Arc<ElfImage>,
        decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
        exception_regions: Option<Arc<dyn IExceptionRegionProvider>>,
        no_return: Option<Arc<HashMap<u64, NoReturnProof>>>,
        maximum_instructions: i32,
        incoming_stack_size: Option<Arc<dyn Fn(u64) -> Option<i32> + Send + Sync>>,
    ) -> Self {
        Self {
            image,
            decoder,
            exception_regions,
            no_return,
            maximum_instructions,
            incoming_stack_size,
            instructions: Mutex::new(HashMap::new()),
            answers: Mutex::new(HashMap::new()),
        }
    }

    /// 只给前三参的简形（`maximumInstructions = 16384`、其余为 null），供接线时按需叠加下面的
    /// `with_*` 构造器。NOTE(port): C# 靠可选参数，这里用显式构造器链表达同一形状。
    pub fn simple(
        image: Arc<ElfImage>,
        decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
        exception_regions: Option<Arc<dyn IExceptionRegionProvider>>,
    ) -> Self {
        Self::new(image, decoder, exception_regions, None, 16384, None)
    }

    pub fn with_no_return(mut self, no_return: Option<Arc<HashMap<u64, NoReturnProof>>>) -> Self {
        self.no_return = no_return;
        self
    }

    pub fn with_maximum_instructions(mut self, maximum_instructions: i32) -> Self {
        self.maximum_instructions = maximum_instructions;
        self
    }

    pub fn with_incoming_stack_size(
        mut self,
        incoming_stack_size: Option<Arc<dyn Fn(u64) -> Option<i32> + Send + Sync>>,
    ) -> Self {
        self.incoming_stack_size = incoming_stack_size;
        self
    }

    /// C# `ReadsIncoming`（同时也是 `IEntryStackArgumentUse` 的实现，见 trait impl）。
    pub fn reads_incoming(&self, target: u64, offset: i32, size: i32) -> bool {
        if offset < 0 || size <= 0 {
            return true;
        }

        {
            let answers = self
                .answers
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(&cached) = answers.get(&(target, offset, size)) {
                return cached;
            }
        }

        let (reads, why) = self.scan(target, offset, size);
        if trace_enabled() {
            eprintln!(
                "[stack-arg-use] 0x{target:X} [{offset}, {}) 读={reads} {why}",
                offset.wrapping_add(size)
            );
        }

        self.answers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry((target, offset, size))
            .or_insert(reads);
        reads
    }

    fn scan(&self, entry: u64, offset: i32, size: i32) -> (bool, String) {
        let mut entries: Vec<u64> = vec![entry];
        let mut seen: HashSet<(u64, String)> = HashSet::new();
        let mut pending: Vec<(u64, State)> = vec![(entry, State::initial())];
        let mut count: i32 = 0;

        while let Some((mut address, mut state)) = pending.pop() {
            loop {
                if !seen.insert((address, state.key())) {
                    break;
                }

                count += 1;
                if count > self.maximum_instructions {
                    return (true, "指令太多".to_string());
                }

                if let Some(no_return) = &self.no_return {
                    if no_return.get(&address) == Some(&NoReturnProof::AbiNoReturnImport) {
                        break;
                    }
                }

                let instruction = match self.instruction(address) {
                    Some(instruction) if instruction.raw_word.is_some() => instruction,
                    _ => return (true, format!("解不出@0x{address:X}")),
                };
                let word = instruction.raw_word.unwrap();
                let mnemonic = instruction.normalized_mnemonic();

                let next = match memory_of(&instruction) {
                    Some((memory, post_increment)) => access(
                        &instruction,
                        &mnemonic,
                        &memory,
                        post_increment,
                        state,
                        offset,
                        size,
                    ),
                    None => arithmetic(&instruction, &mnemonic, word, state),
                };
                let (next_state, why) = next;
                let Some(next_state) = next_state else {
                    return (true, why);
                };
                state = next_state;

                if matches!(
                    mnemonic.as_str(),
                    "ret" | "retaa" | "retab" | "brk" | "udf" | "hlt"
                ) {
                    break;
                }

                if mnemonic == "b" {
                    if let Some(target) = instruction.branch_target {
                        // sp 回到入口时跳出去的是尾调用：若目标的 AAPCS64 签名已证明其入栈实参区
                        // 不超过 offset（例如全寄存器传参 = 0），被调方绝不可能读取调用方入参区
                        // [offset, offset + size)，这条尾调用路直接终止。
                        if state.sp == Some(0) {
                            if let Some(incoming) = &self.incoming_stack_size {
                                if let Some(target_stack_bytes) = incoming(target) {
                                    if target_stack_bytes <= offset {
                                        break;
                                    }
                                }
                            }
                            entries.push(target);
                        }
                        address = target;
                        continue;
                    }
                    return (true, format!("跳转目标不明@0x{address:X}"));
                }

                if matches!(
                    mnemonic.as_str(),
                    "bl" | "blr" | "blraa" | "blraaz" | "blrab" | "blrabz"
                ) {
                    // C# `state.Sp is not < 0`：sp 说不清（null）或还没低于入口都算读了。
                    if !(state.sp.is_some_and(|sp| sp < 0)) {
                        return (true, format!("未开帧就调用@0x{address:X}"));
                    }

                    // 调用把 x0–x18 换掉了（AAPCS64 调用方保存），被调方保存的还是原值。
                    state.derived.retain(|&register, _| register > 18);
                    for landing_pad in self.landing_pads(&entries, address) {
                        pending.push((landing_pad, state.clone()));
                    }

                    if mnemonic == "bl" {
                        if let (Some(no_return), Some(callee)) =
                            (&self.no_return, instruction.branch_target)
                        {
                            if no_return.contains_key(&callee) {
                                break;
                            }
                        }
                    }

                    address = instruction.next_address();
                    continue;
                }

                if matches!(
                    mnemonic.as_str(),
                    "br" | "braa" | "braaz" | "brab" | "brabz"
                ) {
                    return (true, format!("间接跳转@0x{address:X}"));
                }

                if matches!(mnemonic.as_str(), "cbz" | "cbnz" | "tbz" | "tbnz") {
                    match instruction.branch_target {
                        Some(conditional) => {
                            pending.push((conditional, state.clone()));
                            address = instruction.next_address();
                            continue;
                        }
                        None => return (true, format!("跳转目标不明@0x{address:X}")),
                    }
                }

                if mnemonic.starts_with("b.") {
                    match instruction.branch_target {
                        Some(conditional) => {
                            pending.push((conditional, state.clone()));
                            address = instruction.next_address();
                            continue;
                        }
                        None => return (true, format!("跳转目标不明@0x{address:X}")),
                    }
                }

                address = instruction.next_address();
                continue;
            }
        }

        (false, String::new())
    }

    /// 调用点落在哪些 LSDA 调用点区间里（本函数和尾调用跳去的函数的），给出那些区间的落地点。
    fn landing_pads(&self, entries: &[u64], call_site: u64) -> Vec<u64> {
        let mut result = Vec::new();
        let Some(exception_regions) = &self.exception_regions else {
            return result;
        };

        for &entry in entries {
            let Some(regions) = exception_regions.try_get_regions(entry) else {
                continue;
            };
            for region in &regions {
                if region.landing_pad != 0
                    && call_site >= region.start
                    && call_site - region.start < region.length
                {
                    result.push(region.landing_pad);
                }
            }
        }
        result
    }

    fn instruction(&self, address: u64) -> Option<DecodedInstruction> {
        {
            let cache = self
                .instructions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(cached) = cache.get(&address) {
                return cached.clone();
            }
        }

        let mut bytes: Vec<u8> = Vec::with_capacity((Self::DECODE_CHUNK * 4) as usize);
        for index in 0..Self::DECODE_CHUNK {
            // C# `address + (ulong)(index * 4)`（unchecked）。
            let word = match self
                .image
                .try_read_uint32(address.wrapping_add((index * 4) as u64))
            {
                Some(word) => word,
                None => break,
            };
            bytes.extend_from_slice(&word.to_le_bytes());
        }

        let decoded: Vec<DecodedInstruction> = if bytes.is_empty() {
            Vec::new()
        } else {
            self.decoder.decode(&bytes, address, 0).instructions
        };

        {
            let mut cache = self
                .instructions
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for instruction in &decoded {
                cache
                    .entry(instruction.address)
                    .or_insert_with(|| Some(instruction.clone()));
            }
            cache.entry(address).or_insert(None).clone()
        }
    }
}

impl IEntryStackArgumentUse for ElfEntryStackArgumentUse {
    fn reads_incoming(&self, target: u64, offset: i32, size: i32) -> bool {
        ElfEntryStackArgumentUse::reads_incoming(self, target, offset, size)
    }
}

/// C# `Access(...)`：访存：基址是 sp 或派生寄存器时按偏移判这次读落没落进这一段，回写更新基址；
/// 读进来的寄存器不再是派生的。下标寄存器是派生的（按下标访问栈上的数组）说不清落在哪。
fn access(
    instruction: &DecodedInstruction,
    mnemonic: &str,
    memory: &MemoryOperand,
    post_increment: i64,
    mut state: State,
    offset: i32,
    size: i32,
) -> (Option<State>, String) {
    if let Some(index) = &memory.index {
        if try_derivation(index, &state).0 {
            return (None, format!("栈地址作下标@0x{:X}", instruction.address));
        }
    }

    let load = is_load(mnemonic);
    if let Some(base_register) = &memory.base {
        if let (true, derivation) = try_derivation(base_register, &state) {
            let Some(base_span) = derivation else {
                return (None, format!("基址偏移不明@0x{:X}", instruction.address));
            };

            let address_span = if memory.post_indexed {
                base_span
            } else {
                base_span.shift(memory.displacement)
            };
            if load {
                let width = access_size(instruction, mnemonic);
                if address_span.lo < i64::from(offset).wrapping_add(i64::from(size))
                    && i64::from(offset) < address_span.hi.wrapping_add(i64::from(width))
                {
                    return (
                        None,
                        format!(
                            "读@0x{:X} {} {}",
                            instruction.address,
                            instruction.mnemonic,
                            instruction.operand_text.as_deref().unwrap_or_default()
                        ),
                    );
                }
            }

            if memory.write_back || memory.post_indexed {
                let shift = if memory.post_indexed {
                    post_increment
                } else {
                    memory.displacement
                };
                state = assign(state, base_register, base_span.shift(shift));
            }
        }
        // 普通指针回写：那颗寄存器还是普通指针（C# 空分支，原样保留语义）。
    }

    // 读进来的寄存器（目的寄存器排在访存操作数前面）换成了内存里的值。
    if load {
        for destination in instruction
            .operands
            .iter()
            .take_while(|item| item.memory.is_none())
        {
            if let Some(register) = &destination.register {
                state = forget(state, register);
            }
        }
    }

    (Some(state), String::new())
}

/// C# `Arithmetic(...)`：不访存的指令。
fn arithmetic(
    instruction: &DecodedInstruction,
    mnemonic: &str,
    word: u32,
    mut state: State,
) -> (Option<State>, String) {
    // ADD/SUB (immediate)，64 位、不置标志：sf=1, S=0, 位 28..23 = 100010；编码 31 在这里是 sp。
    if word & 0xBF80_0000 == 0x9100_0000 {
        let rd = (word & 0x1F) as i32;
        let rn = ((word >> 5) & 0x1F) as i32;
        let amount =
            i64::from((word >> 10) & 0xFFF) << if word & (1u32 << 22) != 0 { 12 } else { 0 };
        let delta = if word & (1u32 << 30) != 0 {
            -amount
        } else {
            amount
        };
        let source: Option<Span> = if rn == ElfEntryStackArgumentUse::STACK_POINTER {
            state.sp.map(Span::exact)
        } else {
            state.derived.get(&rn).copied()
        };
        let from_stack =
            rn == ElfEntryStackArgumentUse::STACK_POINTER || state.derived.contains_key(&rn);

        if rd == ElfEntryStackArgumentUse::STACK_POINTER {
            let sp = if from_stack {
                source.and_then(|known| {
                    if known.lo == known.hi {
                        Some(known.lo.wrapping_add(delta))
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            state.sp = sp;
            return (Some(state), String::new());
        }

        if !from_stack {
            state.derived.remove(&rd);
            return (Some(state), String::new());
        }

        let Some(origin) = source else {
            return (
                None,
                format!("sp 说不清时取栈地址@0x{:X}", instruction.address),
            );
        };

        let result = origin.shift(delta);
        if result.hi >= 0 {
            return (
                None,
                format!(
                    "入参区地址交出@0x{:X} {} {}",
                    instruction.address,
                    instruction.mnemonic,
                    instruction.operand_text.as_deref().unwrap_or_default()
                ),
            );
        }

        state.derived.insert(rd, result);
        return (Some(state), String::new());
    }

    // 比较类、分支没有目的寄存器；存储已另走；其余数据处理指令第一个操作数是目的。
    let branch = is_branch(mnemonic);
    let destination: Option<Register> = if branch
        || matches!(
            mnemonic,
            "cmp" | "cmn" | "tst" | "ccmp" | "ccmn" | "fcmp" | "fcmpe" | "fccmp" | "fccmpe"
        ) {
        None
    } else {
        instruction
            .operands
            .first()
            .and_then(|operand| operand.register.clone())
    };
    let sources: Vec<Register> = instruction
        .operands
        .iter()
        .skip(if destination.is_some() { 1 } else { 0 })
        .filter_map(|operand| operand.register.clone())
        .collect();

    if mnemonic == "mov" {
        if let (Some(destination), [source]) = (&destination, sources.as_slice()) {
            let (derived, copied) = try_derivation(source, &state);
            if derived {
                let Some(value) = copied else {
                    return (
                        None,
                        format!("sp 说不清时取栈地址@0x{:X}", instruction.address),
                    );
                };
                return (Some(assign(state, destination, value)), String::new());
            }
        }
    }

    if matches!(mnemonic, "orr" | "and") {
        if let (Some(destination), [_, masked_operand, mask_operand]) =
            (&destination, instruction.operands.as_slice())
        {
            if destination.class == RegisterClass::GeneralPurpose && destination.width == 64 {
                if let (Some(masked), Some(mask)) =
                    (&masked_operand.register, mask_operand.immediate)
                {
                    let (derived, bounded) = try_derivation(masked, &state);
                    if derived {
                        if let Some(within) = bounded {
                            // 置位至多把地址加 mask；清低 k 位（向下对齐）至多减 2^k-1。别的掩码说不清落在哪。
                            let cleared = !(mask as u64);
                            let moved: Option<Span> = if mnemonic == "orr" {
                                if (0..(1i64 << 32)).contains(&mask) {
                                    Some(Span::new(within.lo, within.hi.wrapping_add(mask)))
                                } else {
                                    None
                                }
                            } else if cleared & cleared.wrapping_add(1) == 0
                                && cleared < (1u64 << 32)
                            {
                                Some(Span::new(within.lo.wrapping_sub(cleared as i64), within.hi))
                            } else {
                                None
                            };
                            if let Some(landed) = moved {
                                if landed.hi >= 0 {
                                    return (
                                        None,
                                        format!(
                                            "入参区地址交出@0x{:X} {} {}",
                                            instruction.address,
                                            instruction.mnemonic,
                                            instruction.operand_text.as_deref().unwrap_or_default()
                                        ),
                                    );
                                }
                                return (
                                    Some(assign(state, &destination.clone(), landed)),
                                    String::new(),
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    if mnemonic == "csel" && sources.len() == 2 {
        if let Some(destination) = &destination {
            if destination.class == RegisterClass::GeneralPurpose && destination.width == 64 {
                // 二选一：结果是其中一个来源。派生的来源落在各自那段里，不派生的来源是普通指针：
                // 结果按派生来源的包络算。
                let mut hull: Option<Span> = None;
                let mut known = true;
                for source in &sources {
                    let (derived, chosen) = try_derivation(source, &state);
                    if !derived {
                        continue;
                    }
                    let Some(one) = chosen else {
                        known = false;
                        break;
                    };
                    hull = Some(match hull {
                        Some(so) => Span::new(so.lo.min(one.lo), so.hi.max(one.hi)),
                        None => one,
                    });
                }

                if known {
                    if let Some(selected) = hull {
                        if selected.hi >= 0 {
                            return (
                                None,
                                format!(
                                    "入参区地址交出@0x{:X} {} {}",
                                    instruction.address,
                                    instruction.mnemonic,
                                    instruction.operand_text.as_deref().unwrap_or_default()
                                ),
                            );
                        }
                        return (Some(assign(state, destination, selected)), String::new());
                    }
                }
            }
        }
    }

    if sources
        .iter()
        .any(|source| try_derivation(source, &state).0)
    {
        // 无条件分支、返回只是读寄存器跳走，不算用栈地址算东西。
        if branch && !matches!(mnemonic, "cbz" | "cbnz" | "tbz" | "tbnz") {
            return (Some(state), String::new());
        }

        return (
            None,
            format!(
                "栈地址参与运算@0x{:X} {} {}",
                instruction.address,
                instruction.mnemonic,
                instruction.operand_text.as_deref().unwrap_or_default()
            ),
        );
    }

    match destination {
        Some(destination) => (Some(forget(state, &destination)), String::new()),
        None => (Some(state), String::new()),
    }
}

fn is_branch(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "b" | "bl"
            | "br"
            | "blr"
            | "cbz"
            | "cbnz"
            | "tbz"
            | "tbnz"
            | "braa"
            | "braaz"
            | "brab"
            | "brabz"
            | "blraa"
            | "blraaz"
            | "blrab"
            | "blrabz"
    ) || mnemonic.starts_with("b.")
        || mnemonic.starts_with("ret")
}

/// 寄存器是不是由 sp 算出来的；是则给出偏移（sp 本身说不清时偏移为 null）。
fn try_derivation(register: &Register, state: &State) -> (bool, Option<Span>) {
    if register.class == RegisterClass::StackPointer {
        return (true, state.sp.map(Span::exact));
    }

    if register.class == RegisterClass::GeneralPurpose && (0..31).contains(&register.index) {
        if let Some(derived) = state.derived.get(&register.index) {
            return (true, Some(*derived));
        }
    }

    (false, None)
}

fn assign(mut state: State, register: &Register, value: Span) -> State {
    if register.class == RegisterClass::StackPointer {
        state.sp = if value.lo == value.hi {
            Some(value.lo)
        } else {
            None
        };
    } else if register.class == RegisterClass::GeneralPurpose && (0..31).contains(&register.index) {
        state.derived.insert(register.index, value);
    }
    state
}

/// 寄存器被别的值盖掉：sp 说不清，通用寄存器不再派生。
fn forget(mut state: State, register: &Register) -> State {
    if register.class == RegisterClass::StackPointer {
        state.sp = None;
    } else if register.class == RegisterClass::GeneralPurpose && (0..31).contains(&register.index) {
        state.derived.remove(&register.index);
    }
    state
}

/// 访存操作数与后变址的增量（`[sp], #16` 的 16 在下一个立即数操作数上）。
fn memory_of(instruction: &DecodedInstruction) -> Option<(MemoryOperand, i64)> {
    for (index, operand) in instruction.operands.iter().enumerate() {
        let Some(memory) = &operand.memory else {
            continue;
        };
        let increment = if memory.post_indexed {
            instruction
                .operands
                .get(index + 1)
                .and_then(|next| next.immediate)
                .unwrap_or(0)
        } else {
            0
        };
        return Some((memory.clone(), increment));
    }
    None
}

/// 读内存的指令：各种 `ld*`（含原子读改写）；预取不是读值。
fn is_load(mnemonic: &str) -> bool {
    mnemonic.starts_with("ld") || mnemonic.starts_with("cas") || mnemonic.starts_with("swp")
}

/// 访存字节数：成对的翻倍，多结构读按最宽（4 颗 q）算。
fn access_size(instruction: &DecodedInstruction, mnemonic: &str) -> i32 {
    if mnemonic.len() >= 3 && matches!(mnemonic.get(..3), Some("ld1" | "ld2" | "ld3" | "ld4")) {
        return 64;
    }

    // C# switch 表达式的臂序即判定序（rsb/rsh/rsw 先于后缀 b/h）。
    let element: i32 = if mnemonic.contains("rsb") {
        1
    } else if mnemonic.contains("rsh") {
        2
    } else if mnemonic.contains("rsw") || mnemonic == "ldpsw" {
        4
    } else if mnemonic.ends_with('b') {
        1
    } else if mnemonic.ends_with('h') {
        2
    } else {
        match instruction
            .operands
            .iter()
            .find(|operand| operand.kind == OperandKind::Register)
            .and_then(|operand| operand.register.as_ref())
            .map(|register| register.width)
        {
            Some(bits) if bits > 0 => (bits / 8).max(1),
            _ => 16,
        }
    };

    let pair = mnemonic.starts_with("ldp")
        || mnemonic.starts_with("ldnp")
        || mnemonic.starts_with("ldxp")
        || mnemonic.starts_with("ldaxp");
    if pair { element * 2 } else { element }
}
