//! Port of `Khymics.Decompiler/Disassembly/InstructionSubstitution.cs`.
//!
//! 对一条指令的等价替换：分析证明了这条指令在这次实例化里的结果（读出来的是常数、条件恒成立 / 恒不成立、
//! 调用的是定长的块拷贝），重新提升时把它换成说同一件事的普通指令。替换发生在建图之前，所以控制流图、栈槽分析、SSA、
//! 来源引擎和语义层看到的都是化简之后的代码——不需要任何一趟去认「运行期才知道大小的拷贝」「按是否值类型选指针」这些形状。
//! 替换只表达事实，不带语义层的猜测：算不出等价指令的（带回写的读、向量目的寄存器……）原样留着。

use std::collections::{BTreeMap, BTreeSet, HashSet};

use indexmap::IndexMap;
use khymics_core::ir::OperandShiftKind;

use super::arm64_instruction_classifier::{Arm64FlowInstructionKind, Arm64InstructionClassifier};
use super::decided_branches::DecidedBranches;
use super::instruction_model::{
    ConditionCode, DecodedInstruction, MemoryOperand, Operand, OperandKind, Register, RegisterClass,
};
use super::native_body_resolver::{ImageNativeBodyResolver, NativeFlow};

/// `abstract record InstructionSubstitution`.
#[derive(Clone)]
pub enum InstructionSubstitution {
    LoadedConstant(LoadedConstant),
    KnownCondition(KnownCondition),
    BlockCopy(BlockCopy),
    BlockClear(BlockClear),
    ResultIsArgument(ResultIsArgument),
    InlinedBody(InlinedBody),
    PrivateReturnBuffer(PrivateReturnBuffer),
    InlinedFlow(InlinedFlow),
    Declined(Declined),
    ReturnFromBuffer(ReturnFromBuffer),
    InvokedCall(InvokedCallLayout),
    CalledMethod(CalledMethod),
    PromotedAccess(PromotedAccess),
}

/// 读指令：第 `Operand` 个目的寄存器读到的是常数（访存宽度内的原始位，符号 / 零扩展按指令自己的规则）；其余目的寄存器照读。
#[derive(Clone, Debug)]
pub struct LoadedConstant {
    pub values: Vec<LoadedValue>,
}

impl LoadedConstant {
    pub fn new(values: Vec<LoadedValue>) -> Self {
        Self { values }
    }
}

/// 条件分支 / 条件选择：指令上写的那个条件恒成立或恒不成立。
#[derive(Clone, Debug)]
pub struct KnownCondition {
    pub holds: bool,
}

impl KnownCondition {
    pub fn new(holds: bool) -> Self {
        Self { holds }
    }
}

/// `bl/b memcpy / memmove`：把 x1 指着的 `Size` 个字节拷到 x0 指着的地方，x0 不变；尾跳 `b` 时随后返回（若方法走私有返回缓冲则按 `ReturnPieces` 装回返回寄存器）。
#[derive(Clone, Debug)]
pub struct BlockCopy {
    pub size: i32,
    pub return_pieces: Option<Vec<RegisterPiece>>,
}

impl BlockCopy {
    pub fn new(size: i32, return_pieces: Option<Vec<RegisterPiece>>) -> Self {
        Self {
            size,
            return_pieces,
        }
    }
}

/// `bl/b memset`（填充值为 0）：把 x0 指着的 `Size` 个字节清零，x0 不变；尾跳 `b` 时随后返回。
#[derive(Clone, Debug)]
pub struct BlockClear {
    pub size: i32,
    pub return_pieces: Option<Vec<RegisterPiece>>,
}

impl BlockClear {
    pub fn new(size: i32, return_pieces: Option<Vec<RegisterPiece>>) -> Self {
        Self {
            size,
            return_pieces,
        }
    }
}

/// 调用没有别的效果，结果 x0 就是 `x{Register} + Displacement`。
#[derive(Clone, Debug)]
pub struct ResultIsArgument {
    pub register: i32,
    pub displacement: i64,
}

impl ResultIsArgument {
    pub fn new(register: i32, displacement: i64) -> Self {
        Self {
            register,
            displacement,
        }
    }
}

/// `bl` 到一个小原生函数：换成那个函数自己的直线体（`ImageNativeBodyResolver`）。体里被调方保存的寄存器改名成虚拟寄存器。
#[derive(Clone, Debug)]
pub struct InlinedBody {
    pub target: u64,
    pub body: Option<Vec<DecodedInstruction>>,
}

impl InlinedBody {
    pub fn new(target: u64, body: Option<Vec<DecodedInstruction>>) -> Self {
        Self { target, body }
    }
}

/// 方法的第一条指令：隐藏的返回缓冲指针（入口时在 `x{Register}`）改指入口 sp 下方远处的一格私有帧槽。
#[derive(Clone, Debug)]
pub struct PrivateReturnBuffer {
    pub register: i32,
}

impl PrivateReturnBuffer {
    pub fn new(register: i32) -> Self {
        Self { register }
    }
}

/// 直接调用换成被调函数自己带控制流的体（`NativeFlow`）。
#[derive(Clone)]
pub struct InlinedFlow {
    pub target: u64,
    pub flow: NativeFlow,
}

impl InlinedFlow {
    pub fn new(target: u64, flow: NativeFlow) -> Self {
        Self { target, flow }
    }
}

/// 这个调用点的并入试过、收回了：占住这个点，指令原样留着。
#[derive(Clone, Debug)]
pub struct Declined {
    pub target: u64,
}

impl Declined {
    pub fn new(target: u64) -> Self {
        Self { target }
    }
}

/// `ret`：返回值从私有帧槽按标准调用约定装进返回寄存器。
#[derive(Clone, Debug)]
pub struct ReturnFromBuffer {
    pub pieces: Vec<RegisterPiece>,
}

impl ReturnFromBuffer {
    pub fn new(pieces: Vec<RegisterPiece>) -> Self {
        Self { pieces }
    }
}

/// `blr method->methodPointer`：目标是一个已知方法的入口，实参已经按它的约定摆好。
#[derive(Clone, Debug)]
pub struct CalledMethod {
    pub token: String,
    pub passed_registers: String,
}

impl CalledMethod {
    pub fn new(token: impl Into<String>, passed_registers: impl Into<String>) -> Self {
        Self {
            token: token.into(),
            passed_registers: passed_registers.into(),
        }
    }
}

/// 帧格提升：这条读 / 写帧的指令的第 i 颗传输寄存器对着的那一格换成伪寄存器 `x{Registers[i]}`。
#[derive(Clone, Debug)]
pub struct PromotedAccess {
    pub registers: Vec<i32>,
}

impl PromotedAccess {
    pub fn new(registers: Vec<i32>) -> Self {
        Self { registers }
    }
}

/// 方案里没生效的帧格提升（指令的身份）。`Failed`：换不成的那几条；`Dropped`：因此留在内存里的全部提升。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnappliedPromotions {
    pub failed: Vec<u64>,
    pub dropped: Vec<u64>,
}

/// 经 invoker 调的那个方法按标准调用约定的摆法。
#[derive(Clone, Debug)]
pub struct InvokedCallLayout {
    /// 方法的身份（类型模型发的，记在调用指令上，语义层凭它绑定），同一个 Token 的摆法相同。
    pub token: String,
    /// 实例方法：obj 进 x0。
    pub has_this: bool,
    /// 每个用户实参的各段从 args 的哪一格、怎么装进哪个寄存器。
    pub arguments: Vec<CellPiece>,
    /// 隐藏的 `MethodInfo*` 实参所在的通用寄存器。
    pub method_register: Option<i32>,
    /// 结果按约定经 x8 指着的内存返回：ret 直接当 x8。
    pub structure_return: bool,
    /// 结果在返回寄存器里的各段，调用之后写进 ret。
    pub results: Vec<ResultPiece>,
}

impl InvokedCallLayout {
    pub fn new(
        token: impl Into<String>,
        has_this: bool,
        arguments: Vec<CellPiece>,
        method_register: Option<i32>,
        structure_return: bool,
        results: Vec<ResultPiece>,
    ) -> Self {
        Self {
            token: token.into(),
            has_this,
            arguments,
            method_register,
            structure_return,
            results,
        }
    }

    /// 被调方按约定读的传参寄存器（逗号分隔）。
    pub fn passed_registers(&self) -> String {
        let mut names: BTreeSet<String> = BTreeSet::new();
        if self.has_this {
            names.insert("x0".to_string());
        }

        for piece in &self.arguments {
            names.insert(format!(
                "{}{}",
                if piece.vector { 'v' } else { 'x' },
                piece.register
            ));
        }

        if let Some(method) = self.method_register {
            names.insert(format!("x{method}"));
        }

        if self.structure_return {
            names.insert("x8".to_string());
        }

        names.into_iter().collect::<Vec<_>>().join(",")
    }
}

/// invoker 实参列第 `Cell` 格装进寄存器的一段。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CellPiece {
    pub cell: i32,
    pub indirect: bool,
    pub offset: i32,
    pub bytes: i32,
    pub vector: bool,
    pub register: i32,
}

impl CellPiece {
    pub fn new(
        cell: i32,
        indirect: bool,
        offset: i32,
        bytes: i32,
        vector: bool,
        register: i32,
    ) -> Self {
        Self {
            cell,
            indirect,
            offset,
            bytes,
            vector,
            register,
        }
    }
}

/// 返回寄存器（通用或浮点）里的一段结果：写到结果缓冲的 `[Offset, Offset + Bytes)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResultPiece {
    pub vector: bool,
    pub register: i32,
    pub offset: i32,
    pub bytes: i32,
}

impl ResultPiece {
    pub fn new(vector: bool, register: i32, offset: i32, bytes: i32) -> Self {
        Self {
            vector,
            register,
            offset,
            bytes,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoadedValue {
    pub operand: i32,
    pub value: u64,
}

impl LoadedValue {
    pub fn new(operand: i32, value: u64) -> Self {
        Self { operand, value }
    }
}

/// 一颗值在寄存器里的一段：通用寄存器 `x{Register}` 装着值的 `[Offset, Offset + Bytes)`。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterPiece {
    pub register: i32,
    pub offset: i32,
    pub bytes: i32,
}

impl RegisterPiece {
    pub fn new(register: i32, offset: i32, bytes: i32) -> Self {
        Self {
            register,
            offset,
            bytes,
        }
    }
}

/// `static class InstructionSubstitutions`.
pub struct InstructionSubstitutions;

impl InstructionSubstitutions {
    /// 一条 4 字节指令的地址区间里放得下几条占 1 字节的合成指令（每条改控制流的指令要独占一个地址）。
    const MAXIMUM_EXPANSION: i32 = 4;

    /// 私有帧槽离入口 sp 的距离：远在任何真实帧之下。
    pub const PRIVATE_FRAME_DISTANCE: i64 = 0x100000;

    const SITE_ADDRESS_BITS: i32 = 40;
    const SITE_LEVELS: i32 = 3;

    /// 展开出来的第 `ordinal` 条指令的身份：父指令的身份加一级路径（低 40 位是原指令地址，其上每 8 位一级）。
    pub fn child_site(site: u64, ordinal: i32) -> Option<u64> {
        if ordinal < 0 || ordinal >= 255 {
            return None;
        }

        for level in 0..Self::SITE_LEVELS {
            let shift = (Self::SITE_ADDRESS_BITS + level * 8) as u32;
            if ((site >> shift) & 0xFF) == 0 {
                return Some(site | ((ordinal as u64 + 1) << shift));
            }
        }

        None
    }

    /// 身份在展开树上的深度（解码出来的指令为 0）。
    pub fn site_depth(site: u64) -> i32 {
        let mut depth = 0;
        for level in 0..Self::SITE_LEVELS {
            let shift = (Self::SITE_ADDRESS_BITS + level * 8) as u32;
            if ((site >> shift) & 0xFF) != 0 {
                depth += 1;
            }
        }

        depth
    }

    /// `site` 是不是 `ancestor` 自己或者它展开出来的指令。
    pub fn is_within(site: u64, ancestor: u64) -> bool {
        let depth = Self::site_depth(ancestor);
        let bits = Self::SITE_ADDRESS_BITS + depth * 8;
        if bits >= 64 {
            site == ancestor
        } else {
            (site & ((1u64 << bits as u32) - 1)) == ancestor
        }
    }

    /// 展开树上的上一级（解码出来的指令没有上一级）。
    pub fn parent_site(site: u64) -> Option<u64> {
        let depth = Self::site_depth(site);
        if depth == 0 {
            return None;
        }

        let bits = (Self::SITE_ADDRESS_BITS + (depth - 1) * 8) as u32;
        Some(site & ((1u64 << bits) - 1))
    }

    /// 并入的带控制流的体放在这之上的合成地址（镜像里没有这么高的地址），每个体一段。
    const ISLAND_BASE: u64 = 1u64 << 44;

    const ISLAND_STRIDE: u64 = ImageNativeBodyResolver::MAXIMUM_FLOW_SPAN * 2;

    /// 这个地址是并入的体用的合成地址（不在方法边界里，但属于这个方法）。
    pub fn is_island_address(address: u64) -> bool {
        address >= Self::ISLAND_BASE
    }

    /// 能当身份用的指令地址（高位要留给路径）。
    pub fn is_site_address(address: u64) -> bool {
        address >> Self::SITE_ADDRESS_BITS == 0
    }

    /// 按方案替换；方案里对不上的地址、换不了的指令原样留着。
    pub fn apply(
        instructions: &[DecodedInstruction],
        plan: &IndexMap<u64, InstructionSubstitution>,
    ) -> Vec<DecodedInstruction> {
        Self::apply_with_unapplied(instructions, plan).0
    }

    /// 按方案替换，并说出方案里没生效的帧格提升（全部生效时为空）。
    pub fn apply_with_unapplied(
        instructions: &[DecodedInstruction],
        plan: &IndexMap<u64, InstructionSubstitution>,
    ) -> (Vec<DecodedInstruction>, Option<UnappliedPromotions>) {
        if plan.is_empty() {
            return (instructions.to_vec(), None);
        }

        let mut failed: BTreeSet<u64> = BTreeSet::new();
        let mut dropped: BTreeSet<u64> = BTreeSet::new();
        let mut current: IndexMap<u64, InstructionSubstitution> = plan.clone();
        loop {
            let mut applied: Vec<u64> = Vec::new();
            let result = apply_all(instructions, &current, &mut applied);
            let done: HashSet<u64> = applied.into_iter().collect();
            let mut missing: HashSet<u64> = HashSet::new();
            let mut registers: HashSet<i32> = HashSet::new();
            for (site, substitution) in &current {
                if let InstructionSubstitution::PromotedAccess(access) = substitution {
                    if !done.contains(site) {
                        missing.insert(*site);
                        registers.extend(
                            access
                                .registers
                                .iter()
                                .filter(|register| **register >= 0)
                                .copied(),
                        );
                    }
                }
            }

            if missing.is_empty() {
                let unapplied = if !failed.is_empty() {
                    if traced() {
                        eprintln!(
                            "[specialize] 帧格提升没生效：换不成的 {} 处（{}），连同组留在内存里的共 {} 处",
                            failed.len(),
                            failed
                                .iter()
                                .take(12)
                                .map(|site| format!("0x{site:X}"))
                                .collect::<Vec<_>>()
                                .join(" "),
                            dropped.len()
                        );
                    }

                    Some(UnappliedPromotions {
                        failed: failed.iter().copied().collect(),
                        dropped: dropped.iter().copied().collect(),
                    })
                } else {
                    None
                };

                return (result, unapplied);
            }

            failed.extend(missing.iter().copied());
            loop {
                let mut grew = false;
                for substitution in current.values() {
                    if let InstructionSubstitution::PromotedAccess(access) = substitution {
                        if access
                            .registers
                            .iter()
                            .any(|register| *register >= 0 && registers.contains(register))
                        {
                            for register in &access.registers {
                                if *register >= 0 {
                                    grew |= registers.insert(*register);
                                }
                            }
                        }
                    }
                }

                if !grew {
                    break;
                }
            }

            let mut rest: IndexMap<u64, InstructionSubstitution> = IndexMap::new();
            for (site, substitution) in &current {
                let drop = if let InstructionSubstitution::PromotedAccess(access) = substitution {
                    missing.contains(site)
                        || access
                            .registers
                            .iter()
                            .any(|register| *register >= 0 && registers.contains(register))
                } else {
                    false
                };

                if drop {
                    dropped.insert(*site);
                } else {
                    rest.insert(*site, substitution.clone());
                }
            }

            current = rest;
        }
    }

    /// 这种大小的块拷贝 / 清零展得开吗（方案制定方据此决定要不要提）。
    pub fn can_expand_block(size: i32, _clear: bool) -> bool {
        chunks(size).is_some()
    }

    /// 帧格提升认的访存指令：是不是读、格宽是不是由指令名定的、读出来是不是符号扩展。
    pub fn promotable_access(mnemonic: &str) -> Option<(bool, Option<i32>, bool)> {
        match mnemonic {
            "ldr" | "ldur" | "ldp" => Some((true, None, false)),
            "str" | "stur" | "stp" => Some((false, None, false)),
            "ldrb" | "ldurb" => Some((true, Some(1), false)),
            "ldrh" | "ldurh" => Some((true, Some(2), false)),
            "ldrsb" | "ldursb" => Some((true, Some(1), true)),
            "ldrsh" | "ldursh" => Some((true, Some(2), true)),
            "ldrsw" | "ldursw" => Some((true, Some(4), true)),
            "strb" | "sturb" => Some((false, Some(1), false)),
            "strh" | "sturh" => Some((false, Some(2), false)),
            _ => None,
        }
    }

    /// 虚拟寄存器从 x32 起（真寄存器到 x30）：提升器按名字管寄存器，调用不破坏它们。
    pub const FIRST_PSEUDO_REGISTER: i32 = 32;

    /// invoker 展开用的虚拟寄存器：排在并入体改名用的那几组（每层 10 个）之后，每层 `INVOKER_REGISTERS` 个。
    const FIRST_INVOKER_REGISTER: i32 =
        Self::FIRST_PSEUDO_REGISTER + (10 * (Self::SITE_LEVELS + 1));

    const INVOKER_REGISTERS: i32 = 5;
}

fn traced() -> bool {
    std::env::var("IL2CPP_TRACE_SPECIALIZE")
        .map(|value| value == "1")
        .unwrap_or(false)
}

/// 这次替换里已经放下的岛（并入的体）：指令、已分出去的段数、还没填回程的（入口地址 → 回程指令在 `placed` 里的下标）。
struct Islands {
    placed: Vec<DecodedInstruction>,
    stubs: IndexMap<u64, usize>,
    count: usize,
}

impl Islands {
    fn new() -> Self {
        Self {
            placed: Vec::new(),
            stubs: IndexMap::new(),
            count: 0,
        }
    }

    fn mark(&self) -> (usize, usize) {
        (self.placed.len(), self.count)
    }

    fn rollback(&mut self, mark: (usize, usize)) {
        self.placed.truncate(mark.0);
        self.count = mark.1;
        let entries: Vec<u64> = self
            .stubs
            .iter()
            .filter(|(_, value)| **value >= mark.0)
            .map(|(key, _)| *key)
            .collect();
        for entry in entries {
            self.stubs.shift_remove(&entry);
        }
    }
}

/// 按方案替换一遍；`promoted` 收下真换成了的帧格提升（指令的身份）。
fn apply_all(
    instructions: &[DecodedInstruction],
    plan: &IndexMap<u64, InstructionSubstitution>,
    promoted: &mut Vec<u64>,
) -> Vec<DecodedInstruction> {
    let mut result: Vec<DecodedInstruction> = Vec::with_capacity(instructions.len());
    let mut islands = Islands::new();
    for instruction in instructions {
        if !InstructionSubstitutions::is_site_address(instruction.address)
            || !plan.contains_key(&instruction.address)
        {
            result.push(instruction.clone());
            continue;
        }

        let mut expanded: Vec<DecodedInstruction> = Vec::new();
        let count = promoted.len();
        let mark = islands.mark();
        let expanded_ok = expand(
            instruction,
            instruction.address,
            plan,
            &mut expanded,
            &mut islands,
            promoted,
        );
        let placed = if expanded_ok {
            settle(instruction, &expanded, &mut islands)
        } else {
            None
        };

        let accepted = match placed {
            Some(placed) if islands.stubs.is_empty() => Some(placed),
            _ => None,
        };

        match accepted {
            Some(placed) => result.extend(placed),
            None => {
                islands.rollback(mark);
                promoted.truncate(count);
                result.push(instruction.clone());
            }
        }
    }

    // 岛的地址在所有真指令之上：接在后面，整个列表仍按地址排。
    let mut placed = std::mem::take(&mut islands.placed);
    placed.sort_by_key(|item| item.address);
    result.extend(placed);
    result
}

/// 把 `instruction`（身份 `site`）按方案展开到底，依次加进 `output`；这一条没有方案或换不了时加它自己。
fn expand(
    instruction: &DecodedInstruction,
    site: u64,
    plan: &IndexMap<u64, InstructionSubstitution>,
    output: &mut Vec<DecodedInstruction>,
    islands: &mut Islands,
    promoted: &mut Vec<u64>,
) -> bool {
    if let Some(InstructionSubstitution::InlinedFlow(flow)) = plan.get(&site) {
        let before = promoted.len();
        if let Some(jump) = spliced(instruction, site, &flow.flow, plan, islands, promoted) {
            output.push(jump);
            return true;
        }

        promoted.truncate(before);
        let mut unchanged = instruction.clone();
        unchanged.site = if site == instruction.address { 0 } else { site };
        output.push(unchanged);
        return false;
    }

    let Some(substitution) = plan.get(&site) else {
        let mut unchanged = instruction.clone();
        unchanged.site = if site == instruction.address { 0 } else { site };
        output.push(unchanged);
        return false;
    };

    let Some(replacement) = replace(instruction, site, substitution) else {
        let mut unchanged = instruction.clone();
        unchanged.site = if site == instruction.address { 0 } else { site };
        output.push(unchanged);
        return false;
    };

    if matches!(substitution, InstructionSubstitution::PromotedAccess(_)) {
        promoted.push(site);
    }

    for (ordinal, item) in replacement.iter().enumerate() {
        if let Some(child) = InstructionSubstitutions::child_site(site, ordinal as i32) {
            let mut moved = item.clone();
            moved.address = 0;
            expand(&moved, child, plan, output, islands, promoted);
        } else {
            output.push(item.clone());
        }
    }

    true
}

/// 把 `call`（身份 `site`）调的函数的体放成一座岛：体整个平移到一段合成地址，体内跳转跟着平移，
/// 返回都去段尾的回程指令。返回替代调用的那条「跳进岛」；放不了时为空（岛上已放的全部撤掉）。
fn spliced(
    call: &DecodedInstruction,
    site: u64,
    flow: &NativeFlow,
    plan: &IndexMap<u64, InstructionSubstitution>,
    islands: &mut Islands,
    promoted: &mut Vec<u64>,
) -> Option<DecodedInstruction> {
    let depth = InstructionSubstitutions::site_depth(site);
    if call.normalized_mnemonic() != "bl"
        || call.size < InstructionSubstitutions::MAXIMUM_EXPANSION - 1
        || depth >= InstructionSubstitutions::SITE_LEVELS
        || flow.body.len() >= 255
    {
        return None;
    }

    let mark = islands.mark();
    let start = InstructionSubstitutions::ISLAND_BASE
        .wrapping_add((islands.count as u64).wrapping_mul(InstructionSubstitutions::ISLAND_STRIDE));
    islands.count += 1;
    let delta = start.wrapping_sub(flow.entry);
    let stub = start
        .wrapping_add(InstructionSubstitutions::ISLAND_STRIDE)
        .wrapping_sub(4);
    let inside: HashSet<u64> = flow.body.iter().map(|item| item.address).collect();
    for ordinal in 0..flow.body.len() {
        let item = &flow.body[ordinal];
        let mut moved = renamed(item, depth);
        moved.address = item.address.wrapping_add(delta);
        if matches!(
            Arm64InstructionClassifier::classify(item),
            Arm64FlowInstructionKind::Conditional | Arm64FlowInstructionKind::DirectBranch
        ) {
            if let Some(target) = Arm64InstructionClassifier::get_target(item) {
                if target != NativeFlow::RETURN_TARGET && !inside.contains(&target) {
                    islands.rollback(mark);
                    return None;
                }

                moved = retargeted(
                    &moved,
                    if target == NativeFlow::RETURN_TARGET {
                        stub
                    } else {
                        target.wrapping_add(delta)
                    },
                );
            }
        }

        let mut local: Vec<DecodedInstruction> = Vec::new();
        let inner = islands.mark();
        let before = promoted.len();
        let child = InstructionSubstitutions::child_site(site, ordinal as i32);
        if let Some(identity) = child {
            expand(&moved, identity, plan, &mut local, islands, promoted);
        } else {
            local.push(moved.clone());
        }

        if let Some(placed) = settle(&moved, &local, islands) {
            islands.placed.extend(placed);
        } else {
            islands.rollback(inner);
            promoted.truncate(before);
            let mut failed = moved.clone();
            failed.site = child.unwrap_or(0);
            islands.placed.push(failed);
        }
    }

    let entry = flow.entry.wrapping_add(delta);
    islands.stubs.insert(entry, islands.placed.len());
    let mut stub_instruction = to_instruction(Synthetic::new("b", vec![imm(0)], Some(0)));
    stub_instruction.address = stub;
    stub_instruction.size = 4;
    islands.placed.push(stub_instruction);
    Some(to_instruction(Synthetic::new(
        "b",
        vec![imm(entry as i64)],
        Some(entry),
    )))
}

/// 放下一条指令的展开（`Place`），并给其中「跳进岛」的各条填上回程。
fn settle(
    original: &DecodedInstruction,
    expanded: &[DecodedInstruction],
    islands: &mut Islands,
) -> Option<Vec<DecodedInstruction>> {
    let placed = place(original, expanded)?;
    for index in 0..placed.len() {
        if placed[index].normalized_mnemonic() == "b" {
            if let Some(entry) = placed[index].branch_target {
                if let Some(stub) = islands.stubs.shift_remove(&entry) {
                    let back = if index + 1 < placed.len() {
                        placed[index + 1].address
                    } else {
                        next_address(original)?
                    };

                    let current = islands.placed[stub].clone();
                    islands.placed[stub] = retargeted(&current, back);
                }
            }
        }
    }

    Some(placed)
}

/// 跳转指令换个目标（最后一个立即数操作数就是目标）。
fn retargeted(instruction: &DecodedInstruction, target: u64) -> DecodedInstruction {
    let mut operands = instruction.operands.clone();
    for index in (0..operands.len()).rev() {
        if operands[index].kind == OperandKind::Immediate {
            operands[index] = imm(target as i64);
            break;
        }
    }

    let text = join_operand_text(&operands);
    let mut result = instruction.clone();
    result.branch_target = Some(target);
    result.operands = operands;
    result.raw_word = None;
    result.bytes.clear();
    result.operand_text = Some(text);
    result
}

/// 展开出来的指令落在原指令占的地址区间里。按「改控制流的指令」切段：每段最后一条独占一个地址。
fn place(
    original: &DecodedInstruction,
    expanded: &[DecodedInstruction],
) -> Option<Vec<DecodedInstruction>> {
    let mut segments: Vec<Vec<DecodedInstruction>> = Vec::new();
    let mut current: Vec<DecodedInstruction> = Vec::new();
    for instruction in expanded {
        current.push(instruction.clone());
        if Arm64InstructionClassifier::classify(instruction) != Arm64FlowInstructionKind::Normal {
            segments.push(std::mem::take(&mut current));
        }
    }

    if !current.is_empty() {
        segments.push(current);
    }

    if segments.is_empty() {
        segments.push(vec![to_instruction(Synthetic::new(
            "nop",
            Vec::new(),
            None,
        ))]);
    }

    if segments.len() as i32
        > std::cmp::min(original.size, InstructionSubstitutions::MAXIMUM_EXPANSION)
    {
        return None;
    }

    let mut placed: Vec<DecodedInstruction> = Vec::with_capacity(segments.len());
    for (index, segment) in segments.iter().enumerate() {
        let address = original.address.wrapping_add(index as u64);
        let size = if index == segments.len() - 1 {
            original.size - index as i32
        } else {
            1
        };

        let last = segment.last()?;
        let mut placed_instruction = last.clone();
        placed_instruction.id = original.id;
        placed_instruction.address = address;
        placed_instruction.size = size;
        placed_instruction.prelude = segment[..segment.len() - 1]
            .iter()
            .map(|before| {
                let mut item = before.clone();
                item.id = original.id;
                item.address = address;
                item.size = size;
                item.prelude = Vec::new();
                item
            })
            .collect();
        placed.push(placed_instruction);
    }

    Some(placed)
}

struct Synthetic {
    mnemonic: String,
    operands: Vec<Operand>,
    branch_target: Option<u64>,
}

impl Synthetic {
    fn new(
        mnemonic: impl Into<String>,
        operands: Vec<Operand>,
        branch_target: Option<u64>,
    ) -> Self {
        Self {
            mnemonic: mnemonic.into(),
            operands,
            branch_target,
        }
    }

    fn text(&self) -> String {
        join_operand_text(&self.operands)
    }
}

fn to_instruction(item: Synthetic) -> DecodedInstruction {
    let text = item.text();
    DecodedInstruction::create(
        0,
        InstructionSubstitutions::MAXIMUM_EXPANSION,
        item.mnemonic,
        Some(item.operands),
        None,
        ConditionCode::None,
        item.branch_target,
        None,
        0,
        Some(text),
    )
}

fn replace(
    instruction: &DecodedInstruction,
    site: u64,
    substitution: &InstructionSubstitution,
) -> Option<Vec<DecodedInstruction>> {
    // 展开要地址区间放：整条指令，或并入体里尾调用拆出来的那条调用（占三个字节）。
    if instruction.size < InstructionSubstitutions::MAXIMUM_EXPANSION - 1 {
        return None;
    }

    let mnemonic = instruction.normalized_mnemonic();
    let mut kept = instruction.clone();
    kept.prelude = Vec::new();
    kept.site = 0;
    match substitution {
        InstructionSubstitution::InlinedBody(inlined)
            if mnemonic == "bl" && inlined.body.is_some() =>
        {
            let depth = InstructionSubstitutions::site_depth(site);
            if depth >= InstructionSubstitutions::SITE_LEVELS {
                return None;
            }

            let body = inlined.body.as_ref()?;
            return Some(body.iter().map(|item| renamed(item, depth)).collect());
        }
        InstructionSubstitution::InvokedCall(layout) if mnemonic == "blr" => {
            return invoked_replace(site, layout);
        }
        InstructionSubstitution::CalledMethod(called) if mnemonic == "blr" => {
            let mut facts = kept.facts.clone().unwrap_or_default();
            facts.insert("managed-call".to_string(), called.token.clone());
            facts.insert(
                "passed-registers".to_string(),
                called.passed_registers.clone(),
            );
            kept.facts = Some(facts);
            return Some(vec![kept]);
        }
        InstructionSubstitution::PromotedAccess(promoted) => {
            return promoted_replace(&kept, &mnemonic, promoted);
        }
        InstructionSubstitution::PrivateReturnBuffer(buffer) => {
            let mut sub = to_instruction(Synthetic::new(
                "sub",
                vec![
                    reg(x(buffer.register)),
                    reg(stack_pointer()),
                    imm(InstructionSubstitutions::PRIVATE_FRAME_DISTANCE),
                ],
                None,
            ));
            let mut facts = IndexMap::new();
            facts.insert("return-buffer".to_string(), "private".to_string());
            sub.facts = Some(facts);
            return Some(vec![sub, kept]);
        }
        InstructionSubstitution::ReturnFromBuffer(returned) if mnemonic == "ret" => {
            let mut result = vec![to_instruction(Synthetic::new(
                "sub",
                vec![
                    reg(x(16)),
                    reg(stack_pointer()),
                    imm(InstructionSubstitutions::PRIVATE_FRAME_DISTANCE),
                ],
                None,
            ))];
            for piece in &returned.pieces {
                let (load, register) = match piece.bytes {
                    8 => ("ldr", x(piece.register)),
                    4 => ("ldr", w(piece.register)),
                    2 => ("ldrh", w(piece.register)),
                    1 => ("ldrb", w(piece.register)),
                    _ => return None,
                };
                result.push(to_instruction(Synthetic::new(
                    load,
                    vec![reg(register), mem(x(16), piece.offset as i64)],
                    None,
                )));
            }

            result.push(kept);
            return Some(result);
        }
        _ => {}
    }

    if let InstructionSubstitution::KnownCondition(decided) = substitution {
        if instruction.address != 0
            && Arm64InstructionClassifier::classify(instruction)
                == Arm64FlowInstructionKind::Conditional
        {
            if let Some(other) = Arm64InstructionClassifier::get_target(instruction) {
                if let Some(settled) = conditional(instruction, &mnemonic, decided.holds) {
                    if settled.len() == 1 {
                        // 判定了的分支断掉另一条出路：记下断的是去哪的，建图之后把只经它才到得了的块拿掉（DecidedBranches）。
                        let severed = if decided.holds {
                            next_address(instruction)?
                        } else {
                            other
                        };
                        let mut settled_instruction = to_instruction(settled.into_iter().next()?);
                        let mut facts = IndexMap::new();
                        facts.insert(DecidedBranches::ATTRIBUTE.to_string(), severed.to_string());
                        settled_instruction.facts = Some(facts);
                        return Some(vec![settled_instruction]);
                    }
                }
            }
        }
    }

    let simple: Option<Vec<Synthetic>> = match substitution {
        InstructionSubstitution::LoadedConstant(loaded) => {
            loaded_replace(instruction, &mnemonic, loaded)
        }
        InstructionSubstitution::KnownCondition(condition) => {
            conditional(instruction, &mnemonic, condition.holds)
        }
        InstructionSubstitution::BlockCopy(copy) if mnemonic == "bl" || mnemonic == "b" => {
            if mnemonic == "b" {
                append_tail_return(copy_sequence(copy.size), copy.return_pieces.as_deref())
            } else {
                copy_sequence(copy.size)
            }
        }
        InstructionSubstitution::BlockClear(clear) if mnemonic == "bl" || mnemonic == "b" => {
            if mnemonic == "b" {
                append_tail_return(clear_sequence(clear.size), clear.return_pieces.as_deref())
            } else {
                clear_sequence(clear.size)
            }
        }
        InstructionSubstitution::ResultIsArgument(result)
            if (mnemonic == "bl" || mnemonic == "b") && result.displacement != i64::MIN =>
        {
            let body = if result.displacement == 0 {
                if result.register == 0 {
                    vec![Synthetic::new("nop", Vec::new(), None)]
                } else {
                    vec![move_reg(x(0), x(result.register))]
                }
            } else {
                vec![Synthetic::new(
                    if result.displacement > 0 {
                        "add"
                    } else {
                        "sub"
                    },
                    vec![
                        reg(x(0)),
                        reg(x(result.register)),
                        imm(result.displacement.abs()),
                    ],
                    None,
                )]
            };
            tail_wrap(body, mnemonic == "b")
        }
        _ => None,
    };

    match simple {
        Some(list) if !list.is_empty() => Some(list.into_iter().map(to_instruction).collect()),
        _ => None,
    }
}

fn invoked_replace(site: u64, layout: &InvokedCallLayout) -> Option<Vec<DecodedInstruction>> {
    let depth = InstructionSubstitutions::site_depth(site);
    if depth >= InstructionSubstitutions::SITE_LEVELS {
        return None;
    }

    // invoker 的五个实参先挪进虚拟寄存器（装被调方法的实参会覆盖 x0–x7），调用之后还要用 ret。
    let scratch = InstructionSubstitutions::FIRST_INVOKER_REGISTER
        + (depth * InstructionSubstitutions::INVOKER_REGISTERS);
    let pointer = x(scratch);
    let method = x(scratch + 1);
    let cells = x(scratch + 2);
    let result_register = x(scratch + 3);
    let cell = x(scratch + 4);
    let mut steps: Vec<Synthetic> = vec![
        move_reg(pointer.clone(), x(0)),
        move_reg(method.clone(), x(1)),
        move_reg(cells.clone(), x(3)),
        move_reg(result_register.clone(), x(4)),
    ];
    if layout.has_this {
        steps.push(move_reg(x(0), x(2)));
    }

    for piece in &layout.arguments {
        if !piece.indirect {
            steps.push(Synthetic::new(
                "ldr",
                vec![
                    reg(x(piece.register)),
                    mem(cells.clone(), 8i64 * i64::from(piece.cell)),
                ],
                None,
            ));
            continue;
        }

        let (load, into) = access(piece.vector, piece.register, piece.bytes, true)?;
        steps.push(Synthetic::new(
            "ldr",
            vec![
                reg(cell.clone()),
                mem(cells.clone(), 8i64 * i64::from(piece.cell)),
            ],
            None,
        ));
        steps.push(Synthetic::new(
            load,
            vec![reg(into), mem(cell.clone(), i64::from(piece.offset))],
            None,
        ));
    }

    if let Some(hidden) = layout.method_register {
        steps.push(move_reg(x(hidden), method.clone()));
    }

    if layout.structure_return {
        steps.push(move_reg(x(8), result_register.clone()));
    }

    let mut stores: Vec<Synthetic> = Vec::new();
    for piece in &layout.results {
        let (store, from) = access(piece.vector, piece.register, piece.bytes, false)?;
        stores.push(Synthetic::new(
            store,
            vec![
                reg(from),
                mem(result_register.clone(), i64::from(piece.offset)),
            ],
            None,
        ));
    }

    let mut result: Vec<DecodedInstruction> = steps.into_iter().map(to_instruction).collect();
    let mut call = to_instruction(Synthetic::new("blr", vec![reg(pointer)], None));
    let mut facts = IndexMap::new();
    facts.insert("managed-call".to_string(), layout.token.clone());
    facts.insert("passed-registers".to_string(), layout.passed_registers());
    call.facts = Some(facts);
    result.push(call);
    result.extend(stores.into_iter().map(to_instruction));
    Some(result)
}

fn append_tail_return(
    body: Option<Vec<Synthetic>>,
    return_pieces: Option<&[RegisterPiece]>,
) -> Option<Vec<Synthetic>> {
    let mut result = body?;
    let has_pieces = return_pieces.map_or(false, |pieces| !pieces.is_empty());
    if has_pieces {
        result.push(Synthetic::new(
            "sub",
            vec![
                reg(x(16)),
                reg(stack_pointer()),
                imm(InstructionSubstitutions::PRIVATE_FRAME_DISTANCE),
            ],
            None,
        ));
        for piece in return_pieces.unwrap_or(&[]) {
            let (load, register) = match piece.bytes {
                8 => ("ldr", x(piece.register)),
                4 => ("ldr", w(piece.register)),
                2 => ("ldrh", w(piece.register)),
                1 => ("ldrb", w(piece.register)),
                _ => return None,
            };
            result.push(Synthetic::new(
                load,
                vec![reg(register), mem(x(16), piece.offset as i64)],
                None,
            ));
        }
    }

    result.push(Synthetic::new("ret", Vec::new(), None));
    Some(result)
}

fn tail_wrap(mut body: Vec<Synthetic>, is_tail: bool) -> Option<Vec<Synthetic>> {
    if is_tail {
        body.push(Synthetic::new("ret", Vec::new(), None));
    }

    Some(body)
}

/// 并进来的体里被调方保存的寄存器（x19–x28）改名成虚拟寄存器。
fn renamed(instruction: &DecodedInstruction, depth: i32) -> DecodedInstruction {
    let mut clean = instruction.clone();
    clean.prelude = Vec::new();
    clean.site = 0;
    let has_callee_saved = ImageNativeBodyResolver::registers(instruction)
        .iter()
        .any(ImageNativeBodyResolver::is_callee_saved);
    if !has_callee_saved {
        return clean;
    }

    let operands: Vec<Operand> = instruction
        .operands
        .iter()
        .map(|operand| {
            if let Some(register) = operand.register.as_ref() {
                let pseudo = pseudo_register(Some(register), depth);
                let mut item = operand.clone();
                item.register = pseudo.clone();
                item.text = pseudo.map(|pseudo| pseudo.name);
                item
            } else if let Some(memory) = operand.memory.as_ref() {
                let mut item = operand.clone();
                let mut moved = memory.clone();
                moved.base = pseudo_register(memory.base.as_ref(), depth);
                moved.index = pseudo_register(memory.index.as_ref(), depth);
                item.memory = Some(moved);
                memory_text(item)
            } else {
                operand.clone()
            }
        })
        .collect();

    clean.operands = operands;
    clean.raw_word = None;
    clean.operand_text = Some(join_operand_text(&clean.operands));
    clean.bytes.clear();
    clean
}

fn pseudo_register(register: Option<&Register>, depth: i32) -> Option<Register> {
    let register = register?;
    if !ImageNativeBodyResolver::is_callee_saved(register) {
        return Some(register.clone());
    }

    let index =
        InstructionSubstitutions::FIRST_PSEUDO_REGISTER + (depth * 10) + (register.index - 19);
    let mut result = register.clone();
    result.index = index;
    result.name = format!("{}{index}", if register.width == 32 { "w" } else { "x" });
    Some(result)
}

fn memory_text(mut operand: Operand) -> Operand {
    let memory = match operand.memory.as_ref() {
        Some(memory) => memory.clone(),
        None => return operand,
    };
    let mut inner = memory
        .base
        .as_ref()
        .map(|base| base.name.clone())
        .unwrap_or_default();
    if let Some(index) = memory.index.as_ref() {
        let extend_name = if memory.extend_kind != OperandShiftKind::None {
            Some(operand_shift_kind_name(memory.extend_kind))
        } else {
            None
        };
        let modifier = match extend_name {
            Some(name) => {
                if memory.shift != 0 {
                    format!(", {name} #{}", memory.shift)
                } else {
                    format!(", {name}")
                }
            }
            None => {
                if memory.shift != 0 {
                    format!(", lsl #{}", memory.shift)
                } else {
                    String::new()
                }
            }
        };
        inner = format!("{inner}, {}{modifier}", index.name);
    } else if memory.displacement != 0 && !memory.post_indexed {
        inner = format!("{inner}, #{}", memory.displacement);
    }

    let text = if memory.post_indexed {
        format!("[{inner}], #{}", memory.displacement)
    } else if memory.write_back {
        format!("[{inner}]!")
    } else {
        format!("[{inner}]")
    };
    operand.text = Some(text);
    operand
}

fn access(vector: bool, index: i32, bytes: i32, load: bool) -> Option<(String, Register)> {
    match (vector, bytes) {
        (false, 8) => Some((if load { "ldr" } else { "str" }.to_string(), x(index))),
        (false, 4) => Some((if load { "ldr" } else { "str" }.to_string(), w(index))),
        (false, 2) => Some((if load { "ldrh" } else { "strh" }.to_string(), w(index))),
        (false, 1) => Some((if load { "ldrb" } else { "strb" }.to_string(), w(index))),
        (true, 8) => Some((
            if load { "ldr" } else { "str" }.to_string(),
            Register::full(
                format!("d{index}"),
                64,
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ),
        )),
        (true, 4) => Some((
            if load { "ldr" } else { "str" }.to_string(),
            Register::full(
                format!("s{index}"),
                32,
                RegisterClass::Vector,
                index,
                None,
                0,
                0,
            ),
        )),
        _ => None,
    }
}

/// 帧格提升：提升了的那几路换成与伪寄存器之间的搬运，没提升的那一路照旧访存（拆成单独一条），变址写回照做。
fn promoted_replace(
    instruction: &DecodedInstruction,
    mnemonic: &str,
    promoted: &PromotedAccess,
) -> Option<Vec<DecodedInstruction>> {
    let (load, narrow, signed) = InstructionSubstitutions::promotable_access(mnemonic)?;
    let operands = &instruction.operands;
    let memory_at = operands
        .iter()
        .position(|operand| operand.kind == OperandKind::Memory)?;
    let expected = if mnemonic == "ldp" || mnemonic == "stp" {
        2
    } else {
        1
    };
    if memory_at as i32 != expected || promoted.registers.len() as i32 != memory_at as i32 {
        return None;
    }

    let memory = operands[memory_at].memory.as_ref()?;
    let base = memory.base.as_ref()?;
    if memory.index.is_some()
        && (memory.write_back
            || memory.post_indexed
            || promoted.registers.iter().any(|register| *register < 0))
    {
        return None;
    }

    let registers: Vec<Option<Register>> = operands[..memory_at]
        .iter()
        .map(|operand| operand.register.clone())
        .collect();
    let vector = !registers.is_empty()
        && registers[0]
            .as_ref()
            .map(|register| register.class == RegisterClass::Vector)
            .unwrap_or(false);
    for register in &registers {
        if vector {
            let register = register.as_ref()?;
            if narrow.is_some()
                || register.class != RegisterClass::Vector
                || register.element_index.is_some()
                || !(register.width == 32 || register.width == 64 || register.width == 128)
                || register.name.len() < 2
                || !matches!(
                    register.name.chars().next(),
                    Some('s') | Some('d') | Some('q')
                )
            {
                return None;
            }

            continue;
        }

        let register = register.as_ref()?;
        if !(register.class == RegisterClass::GeneralPurpose || (!load && register.is_zero()))
            || !(register.width == 32 || register.width == 64)
            || (narrow == Some(4) && register.width != 64)
            || (matches!(narrow, Some(1) | Some(2)) && !signed && register.width != 32)
        {
            return None;
        }
    }

    let first_register = registers[0].as_ref()?;
    let size = narrow.unwrap_or(first_register.width / 8);
    let start = if memory.post_indexed {
        0
    } else {
        memory.displacement
    };
    let mut result: Vec<Synthetic> = Vec::new();
    // 没提升的那一路先做：基址寄存器可能正是另一路的目的寄存器。
    for lane in 0..memory_at {
        if promoted.registers[lane] < 0 {
            let lane_mnemonic = if narrow.is_none() {
                if load { "ldr" } else { "str" }
            } else {
                mnemonic
            };
            let register = registers[lane].as_ref()?;
            result.push(Synthetic::new(
                lane_mnemonic,
                vec![
                    reg(register.clone()),
                    mem(
                        base.clone(),
                        start.wrapping_add(lane as i64 * i64::from(size)),
                    ),
                ],
                None,
            ));
        }
    }

    for lane in 0..memory_at {
        let number = promoted.registers[lane];
        if number < 0 {
            continue;
        }

        let register = registers[lane].as_ref()?;
        if vector {
            let first = register.name.chars().next()?;
            let held = Register::full(
                format!("{first}{number}"),
                register.width,
                RegisterClass::Vector,
                number,
                None,
                0,
                0,
            );
            let lane_operands = if load {
                vec![reg(register.clone()), reg(held)]
            } else {
                vec![reg(held), reg(register.clone())]
            };
            result.push(Synthetic::new("mov", lane_operands, None));
            continue;
        }

        let cell = if size == 8 { x(number) } else { w(number) };
        if !load {
            if matches!(narrow, Some(1) | Some(2)) && !register.is_zero() {
                result.push(Synthetic::new(
                    if narrow == Some(1) { "uxtb" } else { "uxth" },
                    vec![reg(cell), reg(register.clone())],
                    None,
                ));
            } else {
                result.push(move_reg(cell, register.clone()));
            }
        } else if signed {
            let extend = match narrow {
                Some(1) => "sxtb",
                Some(2) => "sxth",
                _ => "sxtw",
            };
            result.push(Synthetic::new(
                extend,
                vec![reg(register.clone()), reg(cell)],
                None,
            ));
        } else {
            result.push(move_reg(register.clone(), cell));
        }
    }

    let mut writeback_delta = memory.displacement;
    if memory.post_indexed && writeback_delta == 0 {
        if let Some(mem_index) = operands
            .iter()
            .position(|operand| operand.kind == OperandKind::Memory)
        {
            if mem_index + 1 < operands.len() {
                if let Some(post_imm) = operands[mem_index + 1].immediate {
                    writeback_delta = post_imm;
                }
            }
        }
    }

    if (memory.write_back || memory.post_indexed) && writeback_delta != 0 {
        if writeback_delta == i64::MIN {
            return None;
        }

        result.push(Synthetic::new(
            if writeback_delta > 0 { "add" } else { "sub" },
            vec![
                reg(base.clone()),
                reg(base.clone()),
                imm(writeback_delta.abs()),
            ],
            None,
        ));
    }

    Some(result.into_iter().map(to_instruction).collect())
}

fn loaded_replace(
    instruction: &DecodedInstruction,
    mnemonic: &str,
    loaded: &LoadedConstant,
) -> Option<Vec<Synthetic>> {
    let operands = &instruction.operands;
    let memory_at = operands
        .iter()
        .position(|operand| operand.kind == OperandKind::Memory)?;
    if memory_at != 1 && memory_at != 2 {
        return None;
    }

    let memory = operands[memory_at].memory.as_ref()?;
    if memory.write_back || memory.post_indexed || loaded.values.is_empty() {
        return None;
    }

    let destinations: Vec<Option<Register>> = operands[..memory_at]
        .iter()
        .map(|operand| operand.register.clone())
        .collect();
    for destination in &destinations {
        match destination {
            Some(register)
                if register.class == RegisterClass::GeneralPurpose
                    && (register.width == 32 || register.width == 64) => {}
            _ => return None,
        }
    }

    // 访存宽度与扩展方式由助记符定（ARM ARM C6.2）。
    let (bits, signed): (i32, bool) = match mnemonic {
        "ldr" | "ldur" | "ldp" => (0, false),
        "ldrb" | "ldurb" => (8, false),
        "ldrh" | "ldurh" => (16, false),
        "ldrsb" | "ldursb" => (8, true),
        "ldrsh" | "ldursh" => (16, true),
        "ldrsw" | "ldursw" => (32, true),
        _ => (-1, false),
    };
    if bits < 0 || (mnemonic == "ldp") != (memory_at == 2) {
        return None;
    }

    let mut constants: BTreeMap<i32, u64> = BTreeMap::new();
    for value in &loaded.values {
        if value.operand < 0
            || value.operand >= memory_at as i32
            || constants.insert(value.operand, value.value).is_some()
        {
            return None;
        }
    }

    let mut result: Vec<Synthetic> = Vec::new();
    // 成对读里没有换成常数的那一颗照读（先读：基址寄存器可能正是另一颗目的寄存器）。
    for index in 0..memory_at {
        if constants.contains_key(&(index as i32)) {
            continue;
        }

        let register = destinations[index].as_ref()?;
        let displacement = memory.displacement + (index as i64 * i64::from(register.width / 8));
        if memory.index.is_some() || memory.base.is_none() {
            return None;
        }

        result.push(Synthetic::new(
            "ldr",
            vec![
                reg(register.clone()),
                mem(memory.base.clone()?, displacement),
            ],
            None,
        ));
    }

    for (index, raw) in &constants {
        let register = destinations[*index as usize].as_ref()?;
        let width = if bits == 0 { register.width } else { bits };
        let mut value = if width >= 64 {
            *raw
        } else {
            *raw & ((1u64 << width as u32) - 1)
        };
        if signed && width < 64 && (value >> (width - 1)) != 0 {
            value |= u64::MAX << (width as u32);
        }

        if register.width < 64 {
            value &= (1u64 << register.width as u32) - 1;
        }

        result.push(move_constant(register.clone(), value));
    }

    Some(result)
}

fn conditional(
    instruction: &DecodedInstruction,
    mnemonic: &str,
    holds: bool,
) -> Option<Vec<Synthetic>> {
    if matches!(mnemonic, "cbz" | "cbnz" | "tbz" | "tbnz") || mnemonic.starts_with("b.") {
        if !holds {
            return Some(vec![Synthetic::new("nop", Vec::new(), None)]);
        }

        return Arm64InstructionClassifier::get_target(instruction)
            .map(|target| vec![Synthetic::new("b", vec![imm(target as i64)], Some(target))]);
    }

    let registers: Vec<Register> = instruction
        .operands
        .iter()
        .filter(|operand| operand.kind == OperandKind::Register)
        .filter_map(|operand| operand.register.clone())
        .collect();
    if registers.is_empty()
        || registers.iter().any(|register| {
            !(register.class == RegisterClass::GeneralPurpose
                || register.class == RegisterClass::Zero)
        })
    {
        return None;
    }

    let destination = &registers[0];
    if destination.is_zero() {
        return Some(vec![Synthetic::new("nop", Vec::new(), None)]);
    }

    let ones: u64 = if destination.width >= 64 {
        u64::MAX
    } else {
        (1u64 << destination.width as u32) - 1
    };
    match mnemonic {
        "csel" | "csinc" | "csinv" | "csneg" if registers.len() == 3 => {
            if holds {
                return Some(vec![move_reg(destination.clone(), registers[1].clone())]);
            }

            let source = &registers[2];
            match mnemonic {
                "csel" => Some(vec![move_reg(destination.clone(), source.clone())]),
                "csinc" => Some(vec![if source.is_zero() {
                    move_constant(destination.clone(), 1)
                } else {
                    Synthetic::new(
                        "add",
                        vec![reg(destination.clone()), reg(source.clone()), imm(1)],
                        None,
                    )
                }]),
                "csinv" => Some(vec![if source.is_zero() {
                    move_constant(destination.clone(), ones)
                } else {
                    Synthetic::new(
                        "mvn",
                        vec![reg(destination.clone()), reg(source.clone())],
                        None,
                    )
                }]),
                _ => Some(vec![if source.is_zero() {
                    move_constant(destination.clone(), 0)
                } else {
                    Synthetic::new(
                        "neg",
                        vec![reg(destination.clone()), reg(source.clone())],
                        None,
                    )
                }]),
            }
        }
        "cset" if registers.len() == 1 => Some(vec![move_constant(
            destination.clone(),
            if holds { 1 } else { 0 },
        )]),
        "csetm" if registers.len() == 1 => Some(vec![move_constant(
            destination.clone(),
            if holds { ones } else { 0 },
        )]),
        "cinc" | "cinv" | "cneg" if registers.len() == 2 => {
            let source = &registers[1];
            if !holds {
                return Some(vec![move_reg(destination.clone(), source.clone())]);
            }

            match mnemonic {
                "cinc" => Some(vec![if source.is_zero() {
                    move_constant(destination.clone(), 1)
                } else {
                    Synthetic::new(
                        "add",
                        vec![reg(destination.clone()), reg(source.clone()), imm(1)],
                        None,
                    )
                }]),
                "cinv" => Some(vec![if source.is_zero() {
                    move_constant(destination.clone(), ones)
                } else {
                    Synthetic::new(
                        "mvn",
                        vec![reg(destination.clone()), reg(source.clone())],
                        None,
                    )
                }]),
                _ => Some(vec![if source.is_zero() {
                    move_constant(destination.clone(), 0)
                } else {
                    Synthetic::new(
                        "neg",
                        vec![reg(destination.clone()), reg(source.clone())],
                        None,
                    )
                }]),
            }
        }
        _ => None,
    }
}

const COPY_SCRATCH_REGISTERS: [i32; 15] = [16, 17, 15, 14, 13, 12, 11, 10, 9, 7, 6, 5, 4, 3, 2];

/// 定长拷贝展开成「先全部读进调用者保存暂存寄存器，再全部写出去」。
fn copy_sequence(size: i32) -> Option<Vec<Synthetic>> {
    let chunks = chunks(size)?;
    let mut loads: Vec<Synthetic> = Vec::with_capacity(chunks.len());
    let mut stores: Vec<Synthetic> = Vec::with_capacity(chunks.len());
    let mut next_reg = 0usize;
    for (offset, bytes) in chunks {
        if bytes == 16 {
            if next_reg + 2 > COPY_SCRATCH_REGISTERS.len() {
                return None;
            }

            let first = x(COPY_SCRATCH_REGISTERS[next_reg]);
            next_reg += 1;
            let second = x(COPY_SCRATCH_REGISTERS[next_reg]);
            next_reg += 1;
            loads.push(Synthetic::new(
                "ldp",
                vec![reg(first.clone()), reg(second.clone()), mem(x(1), offset)],
                None,
            ));
            stores.push(Synthetic::new(
                "stp",
                vec![reg(first), reg(second), mem(x(0), offset)],
                None,
            ));
            continue;
        }

        if next_reg + 1 > COPY_SCRATCH_REGISTERS.len() {
            return None;
        }

        let reg_index = COPY_SCRATCH_REGISTERS[next_reg];
        next_reg += 1;
        let (load, store, register) = match bytes {
            8 => ("ldr", "str", x(reg_index)),
            4 => ("ldr", "str", w(reg_index)),
            2 => ("ldrh", "strh", w(reg_index)),
            _ => ("ldrb", "strb", w(reg_index)),
        };
        loads.push(Synthetic::new(
            load,
            vec![reg(register.clone()), mem(x(1), offset)],
            None,
        ));
        stores.push(Synthetic::new(
            store,
            vec![reg(register), mem(x(0), offset)],
            None,
        ));
    }

    loads.extend(stores);
    Some(loads)
}

fn clear_sequence(size: i32) -> Option<Vec<Synthetic>> {
    let chunks = chunks(size)?;
    let mut result: Vec<Synthetic> = Vec::new();
    for (offset, bytes) in chunks {
        result.push(match bytes {
            16 => Synthetic::new(
                "stp",
                vec![reg(zero(64)), reg(zero(64)), mem(x(0), offset)],
                None,
            ),
            8 => Synthetic::new("str", vec![reg(zero(64)), mem(x(0), offset)], None),
            4 => Synthetic::new("str", vec![reg(zero(32)), mem(x(0), offset)], None),
            2 => Synthetic::new("strh", vec![reg(zero(32)), mem(x(0), offset)], None),
            _ => Synthetic::new("strb", vec![reg(zero(32)), mem(x(0), offset)], None),
        });
    }

    Some(result)
}

/// 把 `size` 个字节切成 16 / 8 / 4 / 2 / 1 的块（从低地址起，先大后小）。
fn chunks(size: i32) -> Option<Vec<(i64, i32)>> {
    if size <= 0 || size > 64 {
        return None;
    }

    let mut chunks: Vec<(i64, i32)> = Vec::new();
    let mut offset: i64 = 0;
    let mut remaining = size;
    for bytes in [16, 8, 4, 2, 1] {
        while remaining >= bytes {
            chunks.push((offset, bytes));
            offset += i64::from(bytes);
            remaining -= bytes;
        }
    }

    Some(chunks)
}

fn x(index: i32) -> Register {
    Register::full(
        format!("x{index}"),
        64,
        RegisterClass::GeneralPurpose,
        index,
        None,
        0,
        0,
    )
}

fn w(index: i32) -> Register {
    Register::full(
        format!("w{index}"),
        32,
        RegisterClass::GeneralPurpose,
        index,
        None,
        0,
        0,
    )
}

fn zero(width: i32) -> Register {
    Register::full(
        if width == 64 { "xzr" } else { "wzr" },
        width,
        RegisterClass::Zero,
        31,
        None,
        0,
        0,
    )
}

fn stack_pointer() -> Register {
    Register::full("sp", 64, RegisterClass::StackPointer, 31, None, 0, 0)
}

fn reg(register: Register) -> Operand {
    Operand::register_value(register)
}

fn imm(value: i64) -> Operand {
    Operand::immediate_value(value, Some(format!("#0x{value:x}")))
}

fn mem(base: Register, displacement: i64) -> Operand {
    let text = if displacement == 0 {
        format!("[{}]", base.name)
    } else {
        format!("[{}, #{}]", base.name, displacement)
    };
    Operand::memory_value(
        MemoryOperand::full(
            Some(base),
            None,
            displacement,
            0,
            false,
            false,
            OperandShiftKind::None,
        ),
        Some(text),
    )
}

fn move_reg(destination: Register, source: Register) -> Synthetic {
    if source.is_zero() {
        return move_constant(destination, 0);
    }

    let width = destination.width;
    Synthetic::new(
        "mov",
        vec![reg(destination), reg(same_width(&source, width))],
        None,
    )
}

fn move_constant(destination: Register, value: u64) -> Synthetic {
    Synthetic::new("mov", vec![reg(destination), imm(value as i64)], None)
}

fn same_width(register: &Register, width: i32) -> Register {
    if register.width == width
        || register.class != RegisterClass::GeneralPurpose
        || register.index < 0
    {
        register.clone()
    } else if width == 64 {
        x(register.index)
    } else {
        w(register.index)
    }
}

fn next_address(instruction: &DecodedInstruction) -> Option<u64> {
    let size = u64::try_from(instruction.size).ok()?;
    instruction.address.checked_add(size)
}

fn join_operand_text(operands: &[Operand]) -> String {
    operands
        .iter()
        .map(|operand| {
            operand
                .text
                .clone()
                .unwrap_or_else(|| operand_kind_name(operand.kind).to_string())
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn operand_kind_name(kind: OperandKind) -> &'static str {
    match kind {
        OperandKind::Register => "Register",
        OperandKind::Immediate => "Immediate",
        OperandKind::Memory => "Memory",
        OperandKind::Condition => "Condition",
        OperandKind::RegisterList => "RegisterList",
        OperandKind::Other => "Other",
    }
}

fn operand_shift_kind_name(kind: OperandShiftKind) -> &'static str {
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
