//! Port of `Khymics.Decompiler/Disassembly/NativeBodyResolver.cs`.
//!
//! 带控制流的原生函数体：从入口顺着每条路走得到的指令，按地址排，地址就是它们在镜像里的地址（体内跳转的目标因此原样可用，
//! 并入时整体平移）。函数自己的帧去掉了：开帧 / 收帧 / 存取被调方保存寄存器的指令换成 `nop`（地址留着给跳转落脚）；
//! `ret` 换成 `b ReturnTarget`；尾跳（去别的函数的 `b X`、`br xN`）拆成「调用」「返回」两条，分占原地址槽的前三个字节和最后一个字节。
//! 条件分支有一侧直通不返回的函数的（运行时抛异常），那一侧去掉：这种异常是 C# 操作自带的，源码里没有这个分支。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

use super::arm64_instruction_classifier::{Arm64FlowInstructionKind, Arm64InstructionClassifier};
use super::instruction_model::{
    ConditionCode, DecodedInstruction, IInstructionDecoder, Operand, OperandKind, Register,
    RegisterClass,
};
use super::method_boundaries::IMethodBoundaryProvider;
use crate::binary::elf_image::ElfImage;

const MAXIMUM_INSTRUCTIONS: usize = 40;
const MAXIMUM_TRAMPOLINES: i32 = 4;
const MAXIMUM_CALLS: i32 = 3;
const MAXIMUM_FLOW_INSTRUCTIONS: usize = 96;
const MAXIMUM_FLOW_CALLS: i32 = 8;

/// `sealed record NativeFlow`.
#[derive(Clone, Debug)]
pub struct NativeFlow {
    pub entry: u64,
    pub body: Vec<DecodedInstruction>,
}

impl NativeFlow {
    /// 体里「返回」的去向记号：并入时换成回到调用点之后。
    pub const RETURN_TARGET: u64 = 0xFFFF_FFFF_FFFF_FF00;

    pub fn new(entry: u64, body: Vec<DecodedInstruction>) -> Self {
        Self { entry, body }
    }
}

struct BodyCache {
    bodies: HashMap<u64, Option<Vec<DecodedInstruction>>>,
    flows: HashMap<u64, Option<NativeFlow>>,
}

/// `sealed class ImageNativeBodyResolver`.
pub struct ImageNativeBodyResolver {
    image: Arc<ElfImage>,
    decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
    methods: Arc<dyn IMethodBoundaryProvider + Send + Sync>,
    no_return: HashSet<u64>,
    cache: Mutex<BodyCache>,
}

impl ImageNativeBodyResolver {
    /// 体的指令都在入口之后这么远以内（并入时每个体占一段这么大的合成地址）。
    pub const MAXIMUM_FLOW_SPAN: u64 = 0x1000;

    pub fn new(
        image: Arc<ElfImage>,
        decoder: Arc<dyn IInstructionDecoder + Send + Sync>,
        methods: Arc<dyn IMethodBoundaryProvider + Send + Sync>,
        no_return: HashSet<u64>,
    ) -> Self {
        Self {
            image,
            decoder,
            methods,
            no_return,
            cache: Mutex::new(BodyCache {
                bodies: HashMap::new(),
                flows: HashMap::new(),
            }),
        }
    }

    /// 处的函数的直线体（不含结尾的 `ret`；尾跳已换成 `bl`）；不收的为 `None`。空体（函数只有一条 `ret`）是空数组。
    pub fn body_of(&self, target: u64) -> Option<Vec<DecodedInstruction>> {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(body) = cache.bodies.get(&target) {
            return body.clone();
        }

        let body = self.decode(target);
        cache.bodies.insert(target, body.clone());
        body
    }

    /// 处的函数带控制流的体（`NativeFlow`）；说不清的（栈上有局部、PC 相对寻址、太大、跳到入口之前）为空。
    pub fn flow_of(&self, target: u64) -> Option<NativeFlow> {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(flow) = cache.flows.get(&target) {
            return flow.clone();
        }

        let mut stopped = 0u64;
        let flow = self.decode_flow(target, &mut stopped);
        cache.flows.insert(target, flow.clone());

        if traced() {
            match &flow {
                None => eprintln!("[native-flow] 0x{target:X} rejected: stopped at 0x{stopped:X}"),
                Some(flow) => {
                    let mut text =
                        format!("[native-flow] 0x{target:X} 收：{} 条\n", flow.body.len());
                    let lines: Vec<String> = flow
                        .body
                        .iter()
                        .map(|item| {
                            format!(
                                "    0x{:X} {} {}",
                                item.address,
                                item.mnemonic,
                                item.operand_text.as_deref().unwrap_or("")
                            )
                        })
                        .collect();
                    text.push_str(&lines.join("\n"));
                    eprintln!("{text}");
                }
            }
        }

        flow
    }

    fn is_method_start(&self, address: u64) -> bool {
        self.methods
            .try_get_method(address)
            .map_or(false, |boundary| boundary.start_address == address)
    }

    fn one(&self, address: u64) -> Option<DecodedInstruction> {
        let bytes = self.image.read_bytes(address, 4).ok()?;
        let decoded = self.decoder.decode(bytes, address, 1).instructions;
        decoded.into_iter().next()
    }

    fn decode(&self, target: u64) -> Option<Vec<DecodedInstruction>> {
        let mut target = target;
        for _hop in 0..=MAXIMUM_TRAMPOLINES {
            if self.no_return.contains(&target) || self.is_method_start(target) {
                return None;
            }

            let decoded = match self
                .image
                .read_bytes(target, ((MAXIMUM_INSTRUCTIONS + 1) * 4) as i32)
            {
                Ok(bytes) => {
                    self.decoder
                        .decode(bytes, target, (MAXIMUM_INSTRUCTIONS + 1) as i32)
                        .instructions
                }
                Err(_) => return None,
            };

            // 只有一条 `b X`：蹦床，函数就是 X。
            if let Some(first) = decoded.first() {
                if Arm64InstructionClassifier::classify(first)
                    == Arm64FlowInstructionKind::DirectBranch
                {
                    if let Some(next) = Arm64InstructionClassifier::get_target(first) {
                        target = next;
                        continue;
                    }
                }
            }

            return self.straight(&decoded);
        }

        None
    }

    fn straight(&self, decoded: &[DecodedInstruction]) -> Option<Vec<DecodedInstruction>> {
        let (body, stopped) = self.collect(decoded);
        if traced() {
            let address = decoded.first().map_or(0, |instruction| instruction.address);
            match &body {
                None => {
                    let stop = match &stopped {
                        None => "末尾（没走到 ret）".to_string(),
                        Some(item) => format!(
                            "0x{:X} {} {}",
                            item.address,
                            item.mnemonic,
                            item.operand_text.as_deref().unwrap_or("")
                        ),
                    };
                    eprintln!("[native-body] 0x{address:X} rejected: stopped at {stop}");
                }
                Some(body) => eprintln!("[native-body] 0x{address:X} accepted: {} instructions", body.len()),
            }
        }

        body
    }

    fn collect(
        &self,
        decoded: &[DecodedInstruction],
    ) -> (Option<Vec<DecodedInstruction>>, Option<DecodedInstruction>) {
        let mut stopped: Option<DecodedInstruction>;
        let mut body: Vec<DecodedInstruction> = Vec::new();
        let mut calls = 0i32;
        let mut saved_offsets: HashMap<i32, i64> = HashMap::new();
        let mut written_mask = 0u32;
        let mut sp_delta = 0i64;
        let mut restored = false;

        for instruction in decoded {
            stopped = Some(instruction.clone());
            let mnemonic = instruction.normalized_mnemonic();
            match Arm64InstructionClassifier::classify(instruction) {
                Arm64FlowInstructionKind::Return => {
                    return if sp_delta == 0 {
                        (Some(body), stopped)
                    } else {
                        (None, stopped)
                    };
                }
                Arm64FlowInstructionKind::DirectBranch => {
                    let tail = match Arm64InstructionClassifier::get_target(instruction) {
                        Some(tail) => tail,
                        None => return (None, stopped),
                    };
                    // 尾跳：调 X，X 的返回就是本函数的返回。
                    if sp_delta != 0
                        || {
                            calls += 1;
                            calls > MAXIMUM_CALLS
                        }
                        || self.no_return.contains(&tail)
                    {
                        return (None, stopped);
                    }

                    body.push(DecodedInstruction {
                        mnemonic: "bl".to_string(),
                        raw_word: None,
                        bytes: Default::default(),
                        ..instruction.clone()
                    });
                    return (Some(body), stopped);
                }
                Arm64FlowInstructionKind::DirectCall => {
                    let callee = match Arm64InstructionClassifier::get_target(instruction) {
                        Some(callee) => callee,
                        None => return (None, stopped),
                    };
                    calls += 1;
                    if calls > MAXIMUM_CALLS || self.no_return.contains(&callee) {
                        return (None, stopped);
                    }

                    body.push(instruction.clone());
                    continue;
                }
                Arm64FlowInstructionKind::Normal => {}
                _ => return (None, stopped),
            }

            if matches!(
                mnemonic.as_str(),
                "bti" | "paciasp" | "pacibsp" | "autiasp" | "autibsp" | "xpaclri"
            ) {
                continue;
            }

            if matches!(
                mnemonic.as_str(),
                "adr"
                    | "adrp"
                    | "svc"
                    | "hvc"
                    | "smc"
                    | "brk"
                    | "hlt"
                    | "udf"
                    | "dc"
                    | "mrs"
                    | "msr"
            ) || instruction.operands.iter().any(|operand| {
                matches!(operand.kind, OperandKind::Other | OperandKind::RegisterList)
            }) || instruction.operands.iter().any(|operand| {
                operand.kind == OperandKind::Memory
                    && operand
                        .memory
                        .as_ref()
                        .map_or(true, |memory| memory.base.is_none())
            }) || Self::registers(instruction).iter().any(|register| {
                matches!(
                    register.class,
                    RegisterClass::Unknown | RegisterClass::System
                ) || (register.class == RegisterClass::Vector && (8..=15).contains(&register.index))
            }) {
                return (None, stopped);
            }

            let registers = Self::registers(instruction);
            let touches_stack = registers
                .iter()
                .any(|register| register.class == RegisterClass::StackPointer);
            let touches_frame = registers.iter().any(is_frame_pointer);
            if touches_stack || touches_frame {
                // 开帧 / 收帧、立帧指针、按精确槽位存取被调方保存的寄存器：去掉。栈的其它用法（含错误偏移读写）一律不收。
                if let Some(delta) = try_stack_adjust_delta(instruction) {
                    sp_delta += delta;
                    continue;
                }

                if is_frame_setup(instruction) {
                    continue;
                }

                if try_process_saved_registers(
                    instruction,
                    &mut saved_offsets,
                    written_mask,
                    &mut sp_delta,
                    &mut restored,
                ) {
                    continue;
                }

                return (None, stopped);
            }

            // 被调方保存的寄存器在体里当临时量用：必须先存过，而且先写后读（读到调用方的值的不是这种体）。
            let (reads, writes) = uses(instruction);
            for read in &reads {
                if Self::is_callee_saved(read) && (written_mask & (1u32 << read.index)) == 0 {
                    return (None, stopped);
                }
            }

            for write in &writes {
                if Self::is_callee_saved(write) {
                    if !saved_offsets.contains_key(&write.index) {
                        return (None, stopped);
                    }

                    written_mask |= 1u32 << write.index;
                }
            }

            body.push(instruction.clone());
            if body.len() > MAXIMUM_INSTRUCTIONS {
                return (None, stopped);
            }
        }

        stopped = None;
        (None, stopped)
    }

    fn decode_flow(&self, target: u64, stopped: &mut u64) -> Option<NativeFlow> {
        let mut target = target;
        let mut hop = 0i32;
        loop {
            *stopped = target;
            if hop > MAXIMUM_TRAMPOLINES
                || self.no_return.contains(&target)
                || self.is_method_start(target)
            {
                return None;
            }

            let first = match self.one(target) {
                Some(first) => first,
                None => return None,
            };

            if Arm64InstructionClassifier::classify(&first)
                == Arm64FlowInstructionKind::DirectBranch
            {
                if let Some(next) = Arm64InstructionClassifier::get_target(&first) {
                    target = next;
                    hop += 1;
                    continue;
                }
            }

            break;
        }

        let entry = target;
        let mut kept: BTreeMap<u64, DecodedInstruction> = BTreeMap::new();
        let mut sp_at: HashMap<u64, i64> = HashMap::new();
        let mut pending: Vec<(u64, i64, bool, u32)> = Vec::new();
        pending.push((entry, 0, false, 0));
        let mut saved_offsets: HashMap<i32, i64> = HashMap::new();
        let mut calls = 0i32;

        while let Some((start_at, start_sp, start_restored, start_mask)) = pending.pop() {
            let mut at = start_at;
            let mut sp_delta = start_sp;
            let mut restored = start_restored;
            let mut written_mask = start_mask;

            loop {
                if let Some(existing_delta) = sp_at.get(&at) {
                    if *existing_delta != sp_delta {
                        *stopped = at;
                        return None;
                    }

                    break;
                }

                *stopped = at;
                if at < entry
                    || at - entry >= Self::MAXIMUM_FLOW_SPAN
                    || kept.len() >= MAXIMUM_FLOW_INSTRUCTIONS
                {
                    return None;
                }

                let instruction = match self.one(at) {
                    Some(instruction) => instruction,
                    None => return None,
                };

                sp_at.insert(at, sp_delta);
                let kind = Arm64InstructionClassifier::classify(&instruction);
                let to = Arm64InstructionClassifier::get_target(&instruction);

                if kind == Arm64FlowInstructionKind::Return {
                    if sp_delta != 0 {
                        return None;
                    }

                    kept.insert(at, jump(at, 4, NativeFlow::RETURN_TARGET));
                    break;
                }

                if kind == Arm64FlowInstructionKind::DirectBranch {
                    let tail = match to {
                        Some(tail) => tail,
                        None => return None,
                    };

                    if self.no_return.contains(&tail) {
                        kept.insert(at, as_call(&instruction));
                        break;
                    }

                    if restored
                        || tail < entry
                        || tail - entry >= Self::MAXIMUM_FLOW_SPAN
                        || self.is_method_start(tail)
                    {
                        // 尾调用：调 X，X 的返回就是本函数的返回。
                        if sp_delta != 0 {
                            return None;
                        }
                        calls += 1;
                        if calls > MAXIMUM_FLOW_CALLS {
                            return None;
                        }

                        let mut call = as_call(&instruction);
                        call.size = 3;
                        kept.insert(at, call);
                        kept.insert(at + 3, jump(at + 3, 1, NativeFlow::RETURN_TARGET));
                        break;
                    }

                    kept.insert(at, instruction.clone());
                    pending.push((tail, sp_delta, restored, written_mask));
                    break;
                }

                if kind == Arm64FlowInstructionKind::IndirectBranch {
                    // 经寄存器的尾调用（跳转表要 PC 相对寻址，那种体在下面就不收）。
                    if sp_delta != 0 {
                        return None;
                    }
                    calls += 1;
                    if calls > MAXIMUM_FLOW_CALLS {
                        return None;
                    }

                    let mut blr = instruction.clone();
                    blr.mnemonic = "blr".to_string();
                    blr.raw_word = None;
                    blr.bytes.clear();
                    blr.size = 3;
                    kept.insert(at, blr);
                    kept.insert(at + 3, jump(at + 3, 1, NativeFlow::RETURN_TARGET));
                    break;
                }

                if kind == Arm64FlowInstructionKind::Conditional {
                    let taken = match to {
                        Some(taken) => taken,
                        None => return None,
                    };
                    if taken < entry || taken - entry >= Self::MAXIMUM_FLOW_SPAN {
                        return None;
                    }

                    let taken_traps = self.traps(taken);
                    let fall_traps = self.traps(at + 4);
                    if taken_traps && fall_traps {
                        return None;
                    }

                    if taken_traps {
                        kept.insert(at, nop(at));
                        at += 4;
                        continue;
                    }

                    pending.push((taken, sp_delta, restored, written_mask));
                    if fall_traps {
                        kept.insert(at, jump(at, 4, taken));
                        break;
                    }

                    kept.insert(at, instruction.clone());
                    at += 4;
                    continue;
                }

                if kind == Arm64FlowInstructionKind::DirectCall {
                    let callee = match to {
                        Some(callee) => callee,
                        None => return None,
                    };

                    kept.insert(at, instruction.clone());
                    if self.no_return.contains(&callee) {
                        break;
                    }

                    calls += 1;
                    if calls > MAXIMUM_FLOW_CALLS {
                        return None;
                    }

                    at += 4;
                    continue;
                }

                if kind == Arm64FlowInstructionKind::IndirectCall {
                    calls += 1;
                    if calls > MAXIMUM_FLOW_CALLS {
                        return None;
                    }

                    kept.insert(at, instruction.clone());
                    at += 4;
                    continue;
                }

                match plain(
                    &instruction,
                    &mut saved_offsets,
                    written_mask,
                    &mut sp_delta,
                    &mut restored,
                ) {
                    Some(keep) => {
                        if keep {
                            let (_, writes) = uses(&instruction);
                            for write in &writes {
                                if Self::is_callee_saved(write) {
                                    written_mask |= 1u32 << write.index;
                                }
                            }
                        }

                        kept.insert(at, if keep { instruction.clone() } else { nop(at) });
                        at += 4;
                    }
                    None => return None,
                }
            }
        }

        // 被调方保存的寄存器在体里当临时量用：必须是这个函数自己存过的（并入时改名成调用方没有的虚拟寄存器）。
        for instruction in kept.values() {
            if Self::registers(instruction).iter().any(|register| {
                Self::is_callee_saved(register) && !saved_offsets.contains_key(&register.index)
            }) {
                *stopped = instruction.address;
                return None;
            }
        }

        Some(NativeFlow::new(entry, kept.into_values().collect()))
    }

    /// 从 `address` 起只有普通指令、然后就去了不返回的函数：这一侧是运行时抛异常。
    fn traps(&self, address: u64) -> bool {
        let mut address = address;
        for _step in 0..8 {
            let instruction = match self.one(address) {
                Some(instruction) => instruction,
                None => return false,
            };

            match Arm64InstructionClassifier::classify(&instruction) {
                Arm64FlowInstructionKind::Normal => {
                    address = address.wrapping_add(4);
                }
                Arm64FlowInstructionKind::DirectCall | Arm64FlowInstructionKind::DirectBranch => {
                    return Arm64InstructionClassifier::get_target(&instruction)
                        .map_or(false, |to| self.no_return.contains(&to));
                }
                _ => return false,
            }
        }

        false
    }

    /// 这条指令提到的全部寄存器（寄存器操作数、访存的基址与变址）。
    pub fn registers(instruction: &DecodedInstruction) -> Vec<Register> {
        let mut result: Vec<Register> = Vec::new();
        for operand in &instruction.operands {
            if let Some(register) = operand.register.as_ref() {
                result.push(register.clone());
            }

            if let Some(memory) = operand.memory.as_ref() {
                if let Some(base) = memory.base.as_ref() {
                    result.push(base.clone());
                }

                if let Some(index) = memory.index.as_ref() {
                    result.push(index.clone());
                }
            }
        }
        result
    }

    /// x19–x28：被调方保存、体里可以当临时量用的通用寄存器。
    pub fn is_callee_saved(register: &Register) -> bool {
        register.class == RegisterClass::GeneralPurpose && (19..=28).contains(&register.index)
    }
}

fn traced() -> bool {
    static TRACED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *TRACED.get_or_init(|| std::env::var("IL2CPP_TRACE_NATIVEBODY").as_deref() == Ok("1"))
}

fn is_frame_pointer(register: &Register) -> bool {
    register.class == RegisterClass::GeneralPurpose && register.index == 29
}

fn try_stack_adjust_delta(instruction: &DecodedInstruction) -> Option<i64> {
    let mnemonic = instruction.normalized_mnemonic();
    if mnemonic != "sub" && mnemonic != "add" {
        return None;
    }

    let ops = &instruction.operands;
    if let [dst_op, src_op, amount_op] = ops.as_slice() {
        let dst = dst_op.register.as_ref();
        let src = src_op.register.as_ref();
        let amount = amount_op.immediate;
        if dst.map_or(false, |register| {
            register.class == RegisterClass::StackPointer
        }) && src.map_or(false, |register| {
            register.class == RegisterClass::StackPointer
        }) {
            let amount = amount?;
            return Some(if mnemonic == "sub" { -amount } else { amount });
        }
    }

    None
}

/// `mov x29, sp` / `add x29, sp, #k`：立帧指针。
fn is_frame_setup(instruction: &DecodedInstruction) -> bool {
    let mnemonic = instruction.normalized_mnemonic();
    if mnemonic != "mov" && mnemonic != "add" {
        return false;
    }

    let ops = &instruction.operands;
    if ops.len() < 2 {
        return false;
    }

    let target_is_frame_pointer = ops[0].register.as_ref().map_or(false, is_frame_pointer);
    let source_is_stack = ops[1].register.as_ref().map_or(false, |register| {
        register.class == RegisterClass::StackPointer
    });
    target_is_frame_pointer
        && source_is_stack
        && ops[2..].iter().all(|operand| operand.immediate.is_some())
}

fn try_process_saved_registers(
    instruction: &DecodedInstruction,
    saved_offsets: &mut HashMap<i32, i64>,
    written_mask: u32,
    sp_delta: &mut i64,
    restored: &mut bool,
) -> bool {
    let mnemonic = instruction.normalized_mnemonic();
    let at: i64 = match instruction
        .operands
        .iter()
        .position(|operand| operand.kind == OperandKind::Memory)
    {
        Some(index) => index as i64,
        None => -1,
    };

    if !matches!(
        mnemonic.as_str(),
        "str" | "stp" | "stur" | "ldr" | "ldp" | "ldur"
    ) || at < 1
    {
        return false;
    }
    let at = at as usize;

    let memory = match instruction.operands[at].memory.as_ref() {
        Some(memory)
            if memory.base.as_ref().map_or(false, |register| {
                register.class == RegisterClass::StackPointer
            }) && memory.index.is_none() =>
        {
            memory
        }
        _ => return false,
    };

    if instruction.operands[at + 1..]
        .iter()
        .any(|operand| operand.kind != OperandKind::Immediate)
    {
        return false;
    }

    let registers: Vec<Option<&Register>> = instruction.operands[..at]
        .iter()
        .map(|operand| operand.register.as_ref())
        .collect();
    if !registers.iter().all(|register| {
        register.map_or(false, |register| {
            register.class == RegisterClass::GeneralPurpose
                && register.width == 64
                && (19..=30).contains(&register.index)
        })
    }) {
        return false;
    }

    let mut next_sp_delta = *sp_delta;
    let access_base: i64;
    if memory.post_indexed {
        let mut post_delta = memory.displacement;
        if post_delta == 0
            && at + 1 < instruction.operands.len()
            && instruction.operands[at + 1].immediate.is_some()
        {
            post_delta = instruction.operands[at + 1].immediate.unwrap_or(0);
        }

        access_base = *sp_delta;
        next_sp_delta = *sp_delta + post_delta;
    } else if memory.write_back {
        next_sp_delta = *sp_delta + memory.displacement;
        access_base = next_sp_delta;
    } else {
        access_base = *sp_delta + memory.displacement;
    }

    let is_store = matches!(mnemonic.as_str(), "str" | "stp" | "stur");
    if is_store {
        for (lane, register) in registers.iter().enumerate() {
            let register = register.expect("register checked non-null above");
            let slot_offset = access_base + (lane as i64) * 8;
            if (written_mask & (1u32 << register.index)) != 0 {
                return false;
            }

            if let Some(existing) = saved_offsets.get(&register.index) {
                if *existing != slot_offset {
                    return false;
                }
            }
        }

        for (lane, register) in registers.iter().enumerate() {
            let register = register.expect("register checked non-null above");
            saved_offsets.insert(register.index, access_base + (lane as i64) * 8);
        }
    } else {
        for (lane, register) in registers.iter().enumerate() {
            let register = register.expect("register checked non-null above");
            let slot_offset = access_base + (lane as i64) * 8;
            match saved_offsets.get(&register.index) {
                Some(expected) if *expected == slot_offset => {}
                _ => return false,
            }
        }

        if registers
            .iter()
            .any(|register| register.map_or(false, |register| register.index == 30))
        {
            *restored = true;
        }
    }

    *sp_delta = next_sp_delta;
    true
}

/// 一条普通指令：留（`Some(true)`）、是函数自己的帧操作/序言提示去掉（`Some(false)`）、说不清不收（`None`）。
fn plain(
    instruction: &DecodedInstruction,
    saved_offsets: &mut HashMap<i32, i64>,
    written_mask: u32,
    sp_delta: &mut i64,
    restored: &mut bool,
) -> Option<bool> {
    let mnemonic = instruction.normalized_mnemonic();
    if matches!(
        mnemonic.as_str(),
        "bti" | "paciasp" | "pacibsp" | "autiasp" | "autibsp" | "xpaclri"
    ) {
        return Some(false);
    }

    if matches!(
        mnemonic.as_str(),
        "adr" | "adrp" | "svc" | "hvc" | "smc" | "brk" | "hlt" | "udf" | "dc" | "mrs" | "msr"
    ) || instruction
        .operands
        .iter()
        .any(|operand| matches!(operand.kind, OperandKind::Other | OperandKind::RegisterList))
        || instruction.operands.iter().any(|operand| {
            operand.kind == OperandKind::Memory
                && operand
                    .memory
                    .as_ref()
                    .map_or(true, |memory| memory.base.is_none())
        })
        || ImageNativeBodyResolver::registers(instruction)
            .iter()
            .any(|register| {
                matches!(
                    register.class,
                    RegisterClass::Unknown | RegisterClass::System
                ) || (register.class == RegisterClass::Vector && (8..=15).contains(&register.index))
            })
    {
        return None;
    }

    if !ImageNativeBodyResolver::registers(instruction)
        .iter()
        .any(|register| register.class == RegisterClass::StackPointer || is_frame_pointer(register))
    {
        return Some(true);
    }

    if let Some(delta) = try_stack_adjust_delta(instruction) {
        *sp_delta += delta;
        return Some(false);
    }

    if is_frame_setup(instruction) {
        return Some(false);
    }

    if try_process_saved_registers(instruction, saved_offsets, written_mask, sp_delta, restored) {
        return Some(false);
    }

    None
}

fn jump(address: u64, size: i32, target: u64) -> DecodedInstruction {
    DecodedInstruction::create(
        address,
        size,
        "b",
        Some(vec![Operand::immediate_value(
            target as i64,
            Some(format!("#0x{target:x}")),
        )]),
        None,
        ConditionCode::None,
        Some(target),
        None,
        0,
        Some(format!("#0x{target:x}")),
    )
}

fn nop(address: u64) -> DecodedInstruction {
    DecodedInstruction::create(
        address,
        4,
        "nop",
        Some(Vec::new()),
        None,
        ConditionCode::None,
        None,
        None,
        0,
        Some(String::new()),
    )
}

fn as_call(branch: &DecodedInstruction) -> DecodedInstruction {
    DecodedInstruction {
        mnemonic: "bl".to_string(),
        raw_word: None,
        bytes: Default::default(),
        ..branch.clone()
    }
}

fn is_lse_load_op_or_swap(mnemonic: &str) -> bool {
    mnemonic.starts_with("ldadd")
        || mnemonic.starts_with("ldclr")
        || mnemonic.starts_with("ldeor")
        || mnemonic.starts_with("ldset")
        || mnemonic.starts_with("ldsmax")
        || mnemonic.starts_with("ldsmin")
        || mnemonic.starts_with("ldumax")
        || mnemonic.starts_with("ldumin")
        || mnemonic.starts_with("swp")
}

fn is_compare_and_swap(mnemonic: &str) -> bool {
    matches!(
        mnemonic,
        "cas"
            | "casa"
            | "casl"
            | "casal"
            | "casb"
            | "casab"
            | "caslb"
            | "casalb"
            | "cash"
            | "casah"
            | "caslh"
            | "casalh"
            | "casp"
            | "caspa"
            | "caspl"
            | "caspal"
    )
}

/// 一条普通指令读、写哪些寄存器（A64 汇编的操作数次序）。
fn uses(instruction: &DecodedInstruction) -> (Vec<Register>, Vec<Register>) {
    let mut reads: Vec<Register> = Vec::new();
    let mut writes: Vec<Register> = Vec::new();
    let mnemonic = instruction.normalized_mnemonic();

    let is_lse_swap_or_op = is_lse_load_op_or_swap(&mnemonic);
    let is_cas = is_compare_and_swap(&mnemonic);
    let destinations: usize = match mnemonic.as_str() {
        "str" | "strb" | "strh" | "stur" | "sturb" | "sturh" | "stp" | "stnp" | "stlr"
        | "stlrb" | "stlrh" | "stlur" | "stlurb" | "stlurh" | "cmp" | "cmn" | "tst" | "ccmp"
        | "ccmn" | "ccmpe" | "ccmne" | "fcmp" | "fcmpe" | "fccmp" | "fccmpe" | "prfm" | "prfum"
        | "dmb" | "dsb" | "isb" | "clrex" | "setf8" | "setf16" | "rmif" | "cfinv" | "axflag"
        | "xaflag" | "nop" | "hint" | "yield" | "wfe" | "wfi" | "sev" | "sevl" | "bti"
        | "paciasp" | "pacibsp" | "autiasp" | "autibsp" | "xpaclri" => 0,
        "ldp" | "ldpsw" | "ldnp" | "ldxp" | "ldaxp" => 2,
        _ => 1,
    };
    let updates = matches!(
        mnemonic.as_str(),
        "movk"
            | "bfi"
            | "bfxil"
            | "bfm"
            | "bfc"
            | "mla"
            | "mls"
            | "fmla"
            | "fmls"
            | "bsl"
            | "bif"
            | "bit"
            | "sli"
            | "sri"
            | "usra"
            | "ssra"
            | "saba"
            | "uaba"
            | "sabal"
            | "uabal"
            | "smlal"
            | "umlal"
            | "smlsl"
            | "umlsl"
            | "sdot"
            | "udot"
            | "xtn2"
            | "shrn2"
            | "rshrn2"
            | "sqxtn2"
            | "uqxtn2"
            | "sqxtun2"
            | "tbx"
            | "ins"
            | "pacia"
            | "pacib"
            | "pacda"
            | "pacdb"
            | "autia"
            | "autib"
            | "autda"
            | "autdb"
            | "xpaci"
            | "xpacd"
    );

    let mut seen = 0usize;
    for operand in &instruction.operands {
        if let Some(register) = operand.register.as_ref() {
            if is_lse_swap_or_op {
                // ldadd*/swp* Rs, Rt, [Xn]: Rs(0) is read, Rt(1) is written.
                if seen == 1 {
                    writes.push(register.clone());
                } else {
                    reads.push(register.clone());
                }
            } else if is_cas {
                // cas* Rs, Rt, [Xn]: Rs(0) is read & written, Rt(1) is read (casp* has 2+2).
                let is_pair = mnemonic.starts_with("casp");
                if seen < (if is_pair { 2 } else { 1 }) {
                    reads.push(register.clone());
                    writes.push(register.clone());
                } else {
                    reads.push(register.clone());
                }
            } else if seen < destinations {
                writes.push(register.clone());
                if updates {
                    reads.push(register.clone());
                }
            } else {
                reads.push(register.clone());
            }

            seen += 1;
        }

        if let Some(memory) = operand.memory.as_ref() {
            if let Some(base) = memory.base.as_ref() {
                reads.push(base.clone());
                if memory.write_back || memory.post_indexed {
                    writes.push(base.clone());
                }
            }

            if let Some(index) = memory.index.as_ref() {
                reads.push(index.clone());
            }
        }
    }

    (reads, writes)
}
