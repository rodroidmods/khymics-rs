//! Port of `Khymics.Decompiler/Semantics/HelperWrapperBinder.cs` (2,603 lines).
//!
//! 已落地：`Extend`（非 AArch64 早退 + `Context` 全族：`AnchorFromExports` /
//! `Propagate` / `ClassifyByCallSites` / `ClassifyConstrainedCallHelpers` /
//! `ClassifyByCallProtocol` / `ClassifyOutlinedChecks` /
//! `ClassifyOutlinedInitGuards` / `ClassifyOutlinedValueOperators` / `Close`
//! 及其 `Trace`/`ThrowAwareTrace` 调用点与 `_functionEnds` 的 eh_frame 边界表）、
//! `CollectExternalCallTargets`（= `CollectExternalCallSites().Keys`，含
//! `Step`/`DescribeAddress`/`ValueOfSlot`/`ResultReadAfter`/`BitGuardBefore`/
//! `ReadsX0`/`TryDecodeByteOrHalfLoad` 的原始字扫描），以及 `HelperBodyTrace.Read`
//! 本身（C# 逐字读原始指令字、不经解码器，Rust 侧已 1:1 落地于 `helper_body_trace`）。
//! 边界表经 `EhFrameReader::parse` 的 FDE 表构建：同一入口多条 FDE 取最短，
//! 再以 dynsym 大小补缺（C# `FunctionEnds` 181–207）。

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, OnceLock};

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::{EvidenceConfidence, EvidenceRef, EvidenceSet, EvidenceSourceKind};
use khymics_core::model::TypeKey;
use khymics_frontend::binary::eh_frame_reader::EhFrameReader;
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::elf_models::ElfMachine;
use khymics_frontend::disasm::aarch32::decoder::ExarmoArm32Decoder;
use khymics_frontend::disasm::instruction_model::{
    ConditionCode, DecodedInstruction, IInstructionDecoder, MemoryOperand, Operand, OperandKind,
    Register, RegisterClass,
};
use khymics_frontend::disasm::method_boundaries::{IMethodBoundaryProvider, MethodBoundaryMap};

use super::helper_body_trace::{HelperBodyTrace, HelperBodyTraceSource};
use super::helper_operation_map::HelperOperationMap;
use super::outlined_float_aggregate_multiply::OutlinedFloatAggregateMultiply;
use super::runtime_operations::{
    HelperAddressBinding, HelperAddressBindingTable, HelperEffect, HelperIdentity, RuntimeOperation,
};
use super::semantic_resolvers::MetadataUsageKind;

/// metadata usage 槽描述：是否经 GOT、usage 种类。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UsageSlotDescription {
    pub via_got: bool,
    pub kind: MetadataUsageKind,
}

/// 绑定选项（C# `Options`）。
#[derive(Clone, Default)]
pub struct HelperWrapperBinderOptions {
    pub plt_symbols: Option<HashMap<u64, Arc<str>>>,
    pub is_metadata_usage_slot: Option<Arc<dyn Fn(u64) -> bool + Send + Sync>>,
    pub profile_hash: Option<Arc<str>>,
    pub describe_usage_slot: Option<Arc<dyn Fn(u64) -> Option<UsageSlotDescription> + Send + Sync>>,
}

impl std::fmt::Debug for HelperWrapperBinderOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HelperWrapperBinderOptions")
            .field("plt_symbols", &self.plt_symbols)
            .field(
                "is_metadata_usage_slot",
                &self.is_metadata_usage_slot.is_some(),
            )
            .field("profile_hash", &self.profile_hash)
            .field("describe_usage_slot", &self.describe_usage_slot.is_some())
            .finish()
    }
}

/// 外部调用点统计（C# `SiteStatistics`）。
#[derive(Clone, Debug)]
pub struct SiteStatistics {
    pub sites: i32,
    pub usage_slot_arguments: i32,
    pub argument_kinds: Vec<i32>,
    pub result_read: i32,
    pub bit_guards: IndexMap<u32, i32>,
}

pub(crate) const TRACKED_ARGUMENTS: usize = 4;

/// 实参种类（C# `ArgumentKind`）。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum ArgumentKind {
    Other = 0,
    SlotAddress,
    ClassValue,
    MethodValue,
    OtherUsageValue,
    Immediate,
    Zero,
}

const ARGUMENT_KIND_COUNT: usize = 7;

impl SiteStatistics {
    pub fn new() -> Self {
        Self {
            sites: 0,
            usage_slot_arguments: 0,
            argument_kinds: vec![0; TRACKED_ARGUMENTS * ARGUMENT_KIND_COUNT],
            result_read: 0,
            bit_guards: IndexMap::new(),
        }
    }

    pub fn count(&self, register: usize, kind: ArgumentKind) -> i32 {
        self.argument_kinds[register * ARGUMENT_KIND_COUNT + kind as usize]
    }

    fn bump(&mut self, register: usize, kind: ArgumentKind) {
        self.argument_kinds[register * ARGUMENT_KIND_COUNT + kind as usize] += 1;
    }

    /// 至少 90% 的调用点都满足。
    pub fn mostly(&self, register: usize, kind: ArgumentKind) -> bool {
        self.count(register, kind) * 10 >= self.sites * 9
    }
}

#[derive(Clone, Copy, Debug)]
struct RegisterValue {
    kind: ArgumentKind,
    page: u64,
    address: u64,
    is_page: bool,
}

impl RegisterValue {
    const OTHER: Self = Self {
        kind: ArgumentKind::Other,
        page: 0,
        address: 0,
        is_page: false,
    };
}

/// helper 包装绑定器（`il2cpp_object_new` 之类）。
pub struct HelperWrapperBinder;

impl HelperWrapperBinder {
    /// C# `InterfaceInvokerName`（查完接口槽接着尾跳到方法的 helper 名）。
    pub const INTERFACE_INVOKER_NAME: &str = "InterfaceInvoker";

    /// C# `MaximumRounds`（`Close` 收敛轮数上限）。
    const MAXIMUM_ROUNDS: usize = 10;

    pub fn extend(
        image: &ElfImage,
        seed: HelperAddressBindingTable,
        boundaries: &MethodBoundaryMap,
        options: Option<&HelperWrapperBinderOptions>,
    ) -> HelperAddressBindingTable {
        if image.machine == ElfMachine::Arm {
            return Self::extend_arm32(image, seed, boundaries, options);
        }
        // C# early-out preserved: non-AArch64 images keep the seed table.
        if image.machine != ElfMachine::AArch64 {
            return seed;
        }
        let options = options.cloned().unwrap_or_default();
        let mut context = Context::new(image, boundaries, options.clone());
        for address in seed.addresses() {
            if let Some((identity, _)) = seed.try_get_fact(address) {
                context.known.insert(address, identity);
            }
        }
        context.anchor_from_exports();
        let sites = Self::collect_external_call_sites(image, boundaries, Some(&options));
        context.classify_by_call_sites(&sites);
        context.close(sites.keys().copied());
        // 约束调用助手在 Close 认出 Virtual/Box/Throw 后立即按体特征绑定，必须在
        // ClassifyByCallProtocol 之前（C# 72–75 注）。
        context.classify_constrained_call_helpers(&sites);
        // 体形状（有导出锚点）优先；剩下没名字的再按调用点协议认（IsInst、接口派发慢路径）。
        context.classify_by_call_protocol(&sites);
        // 体里调 IsInst 的检查 helper 要等 IsInst 按调用点协议认出来之后再认。
        context.classify_outlined_checks(&sites);
        // 描出来的懒初始化快路径（InitFromCodegen）：位守卫与慢路径内联守卫对齐。
        context.classify_outlined_init_guards(&sites);
        // 描出的 16×float 乘法叶子不在 script.json，也不走 codegen helper 名；按体认。
        context.classify_outlined_value_operators(&sites);

        if context.added.is_empty() {
            return seed;
        }
        let mut merged: Vec<HelperAddressBinding> = Vec::new();
        for address in seed.addresses() {
            if !context.overridden.contains(&address) {
                merged.extend(seed.get_bindings(address).iter().cloned());
            }
        }
        merged.extend(context.added);
        HelperAddressBindingTable::new(merged)
    }

    /// C# `CollectExternalCallTargets`：收集被边界外 `bl` 引用的目标地址。
    pub fn collect_external_call_targets(
        image: &ElfImage,
        boundaries: &MethodBoundaryMap,
    ) -> IndexSet<u64> {
        if image.machine == ElfMachine::Arm {
            return Self::collect_external_call_sites_arm32(image, boundaries, None)
                .keys()
                .copied()
                .collect();
        }
        Self::collect_external_call_sites(image, boundaries, None)
            .keys()
            .copied()
            .collect()
    }

    /// AArch32 `Extend`：与 arm64 同一套 close / classify / propagate / vote，
    /// 但走 A32/T32 体痕迹与调用点扫描，并跳过 arm64 原始字形的专用分类器。
    fn extend_arm32(
        image: &ElfImage,
        seed: HelperAddressBindingTable,
        boundaries: &MethodBoundaryMap,
        options: Option<&HelperWrapperBinderOptions>,
    ) -> HelperAddressBindingTable {
        let options = options.cloned().unwrap_or_default();
        let mut context = Context::new(image, boundaries, options.clone());
        for address in seed.addresses() {
            if let Some((identity, _)) = seed.try_get_fact(address) {
                context.known.insert(address, identity);
            }
        }
        context.anchor_from_exports();
        let sites = Self::collect_external_call_sites_arm32(image, boundaries, Some(&options));
        context.classify_by_call_sites(&sites);
        context.close(sites.keys().copied());
        context.classify_by_call_protocol(&sites);

        if context.added.is_empty() {
            return seed;
        }
        let mut merged: Vec<HelperAddressBinding> = Vec::new();
        for address in seed.addresses() {
            if !context.overridden.contains(&address) {
                merged.extend(seed.get_bindings(address).iter().cloned());
            }
        }
        merged.extend(context.added);
        HelperAddressBindingTable::new(merged)
    }

    /// AArch32 `CollectExternalCallSites`：逐边界解码 A32/T32，跟踪 r0..r3
    /// 的实参种类（含 literal pool / GOT / metadata usage 槽的识别）。
    pub fn collect_external_call_sites_arm32(
        image: &ElfImage,
        boundaries: &MethodBoundaryMap,
        options: Option<&HelperWrapperBinderOptions>,
    ) -> IndexMap<u64, SiteStatistics> {
        let mut sites: IndexMap<u64, SiteStatistics> = IndexMap::new();
        let traced = traced_helper_target();
        let arm_decoder = ExarmoArm32Decoder::arm();
        let thumb_decoder = ExarmoArm32Decoder::thumb();
        for boundary in boundaries.boundaries() {
            let base = boundary.start_address & !1;
            let size = boundary.end_address.saturating_sub(base);
            if size == 0 || size > 16 * 1024 * 1024 {
                continue;
            }
            let owned: Vec<u8>;
            let bytes: &[u8] = match image.read_bytes(base, size as i32) {
                Ok(bytes) => bytes,
                Err(_) => {
                    owned = Self::read_arm32_bytes(image, base, size);
                    &owned
                }
            };
            let thumb = boundary.thumb || (boundary.start_address & 1) != 0;
            let decoder = if thumb { &thumb_decoder } else { &arm_decoder };
            let mut registers = [Arm32SiteValue::Other; 16];
            let decoded = decoder.decode(bytes, boundary.start_address, 0);
            for instruction in &decoded.instructions {
                if let Some((target, arguments)) =
                    Self::step_arm32(image, options, instruction, &mut registers)
                    && boundaries.try_get_method(target).is_none()
                    && Self::is_executable(image, target)
                {
                    let statistics = sites.entry(target).or_insert_with(SiteStatistics::new);
                    statistics.sites += 1;
                    if arguments[0].to_register_value(options).kind == ArgumentKind::SlotAddress {
                        statistics.usage_slot_arguments += 1;
                    }
                    for register in 0..TRACKED_ARGUMENTS {
                        let kind = arguments[register].to_register_value(options).kind;
                        statistics.bump(register, kind);
                    }
                    if Self::arm32_result_read_after(
                        image,
                        instruction.address,
                        boundary.end_address,
                        thumb,
                    ) {
                        statistics.result_read += 1;
                    }
                    if traced == Some(target) {
                        eprintln!(
                            "[helper-site-arm32] 0x{target:X} @0x{:X} r0={:?} r1={:?} r2={:?} r3={:?}",
                            instruction.address,
                            arguments[0].to_register_value(options).kind,
                            arguments[1].to_register_value(options).kind,
                            arguments[2].to_register_value(options).kind,
                            arguments[3].to_register_value(options).kind
                        );
                    }
                }
            }
        }
        sites
    }

    fn read_arm32_bytes(image: &ElfImage, base: u64, size: u64) -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::with_capacity(size as usize);
        let mut address = base;
        let end = base.saturating_add(size);
        while address < end {
            let Some(word) = image.try_read_uint32(address) else {
                break;
            };
            bytes.extend_from_slice(&word.to_le_bytes());
            address = address.wrapping_add(4);
        }
        bytes
    }

    fn load_arm32_address(
        image: &ElfImage,
        options: Option<&HelperWrapperBinderOptions>,
        address: u64,
    ) -> Arm32SiteValue {
        if let Some(options) = options {
            if let Some(described) = options
                .describe_usage_slot
                .as_ref()
                .and_then(|describe| describe(address))
            {
                if described.via_got {
                    if let Some(value) = image.try_read_uint32(address) {
                        return Arm32SiteValue::SlotAddress(value as u64);
                    }
                    return Arm32SiteValue::Other;
                }
                return Arm32SiteValue::Usage(Self::kind_of_usage(described.kind));
            }
            if options
                .is_metadata_usage_slot
                .as_ref()
                .is_some_and(|check| check(address))
            {
                return Arm32SiteValue::Usage(ArgumentKind::OtherUsageValue);
            }
        }
        if let Some(value) = image.try_read_uint32(address) {
            return Arm32SiteValue::Literal(value as u64);
        }
        Arm32SiteValue::Other
    }

    fn load_arm32_slot(
        options: Option<&HelperWrapperBinderOptions>,
        slot: u64,
    ) -> Arm32SiteValue {
        if let Some(options) = options {
            if let Some(described) = options
                .describe_usage_slot
                .as_ref()
                .and_then(|describe| describe(slot))
            {
                return Arm32SiteValue::Usage(Self::kind_of_usage(described.kind));
            }
            if options
                .is_metadata_usage_slot
                .as_ref()
                .is_some_and(|check| check(slot))
            {
                return Arm32SiteValue::Usage(ArgumentKind::OtherUsageValue);
            }
        }
        Arm32SiteValue::Other
    }

    /// 调用返回后两跳内是否读 r0（C# `ResultReadAfter` 的 AArch32 版）。
    fn arm32_result_read_after(
        image: &ElfImage,
        call_address: u64,
        boundary_end: u64,
        thumb: bool,
    ) -> bool {
        let mut address = call_address.wrapping_add(4);
        for _hop in 0..2 {
            if address + 4 > boundary_end {
                return false;
            }
            let mut bytes: Vec<u8> = Vec::with_capacity(8);
            let mut cursor = address;
            while bytes.len() < 8 && cursor + 4 <= boundary_end {
                let Some(word) = image.try_read_uint32(cursor) else {
                    break;
                };
                bytes.extend_from_slice(&word.to_le_bytes());
                cursor += 4;
            }
            if bytes.len() < 4 {
                return false;
            }
            let decoder = if thumb {
                ExarmoArm32Decoder::thumb()
            } else {
                ExarmoArm32Decoder::arm()
            };
            let decoded = decoder.decode(&bytes, address, 1);
            let Some(instruction) = decoded.instructions.first() else {
                return false;
            };
            if instruction.mnemonic == "b" && instruction.condition == ConditionCode::None {
                if let Some(target) = instruction.branch_target
                    && HelperWrapperBinder::is_executable(image, target)
                {
                    address = target;
                    continue;
                }
                return false;
            }
            return arm32_instruction_reads_register(instruction, 0);
        }
        false
    }

    /// 单条 A32/T32 指令的调用点寄存器跟踪；遇到 `bl`/`blx` 返回调用目标与
    /// 传参种类（调用后 r0..r3/r12/lr 清成未知）。
    fn step_arm32(
        image: &ElfImage,
        options: Option<&HelperWrapperBinderOptions>,
        instruction: &DecodedInstruction,
        registers: &mut [Arm32SiteValue; 16],
    ) -> Option<(u64, [Arm32SiteValue; 4])> {
        let mnemonic = instruction.mnemonic.as_str();
        let unconditional = instruction.condition == ConditionCode::None;
        if mnemonic == "nop" || mnemonic == "it" {
            return None;
        }
        if matches!(mnemonic, "dmb" | "dsb" | "isb" | "clrex" | "pld" | "pli") {
            return None;
        }
        if mnemonic == "bx" || (mnemonic == "blx" && instruction.branch_target.is_none()) {
            registers.fill(Arm32SiteValue::Other);
            return None;
        }
        if mnemonic == "bl" || mnemonic == "blx" {
            let arguments = [registers[0], registers[1], registers[2], registers[3]];
            for index in [0usize, 1, 2, 3, 12, 14] {
                registers[index] = Arm32SiteValue::Other;
            }
            return instruction.branch_target.map(|target| (target, arguments));
        }
        if mnemonic == "b" {
            if unconditional {
                registers.fill(Arm32SiteValue::Other);
            }
            return None;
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
                registers.fill(Arm32SiteValue::Other);
            } else {
                for index in restored {
                    registers[index] = Arm32SiteValue::Other;
                }
            }
            return None;
        }
        if matches!(
            mnemonic,
            "push" | "stmdb" | "stmfd" | "stm" | "stmia" | "stmea" | "vpush" | "vstm"
                | "vstmia" | "vstmdb"
        ) || mnemonic.starts_with("str")
            || mnemonic.starts_with("vstr")
            || mnemonic.starts_with("vst")
            || mnemonic.starts_with("vld")
            || mnemonic.starts_with("vldm")
            || mnemonic == "vpop"
        {
            return None;
        }
        if matches!(mnemonic, "mov" | "movs")
            && let Some(destination) =
                instruction.operands.first().and_then(arm32_core_register)
        {
            if destination < 13 {
                let value = match instruction.operands.get(1) {
                    Some(operand) if operand.kind == OperandKind::Register => {
                        arm32_core_register(operand)
                            .map(|source| registers[source])
                            .unwrap_or(Arm32SiteValue::Other)
                    }
                    Some(operand) if operand.kind == OperandKind::Immediate => {
                        let immediate = operand.immediate.unwrap_or(0) as u64 & 0xFFFF_FFFF;
                        if immediate == 0 {
                            Arm32SiteValue::Zero
                        } else {
                            Arm32SiteValue::Immediate(immediate)
                        }
                    }
                    _ => Arm32SiteValue::Other,
                };
                registers[destination] = value;
            }
            return None;
        }
        if (mnemonic == "movw" || mnemonic == "movt")
            && let Some(destination) =
                instruction.operands.first().and_then(arm32_core_register)
        {
            if destination < 13 {
                let immediate = instruction
                    .operands
                    .get(1)
                    .and_then(|operand| operand.immediate)
                    .unwrap_or(0) as u64
                    & 0xFFFF;
                registers[destination] = if mnemonic == "movw" {
                    Arm32SiteValue::Literal(immediate)
                } else {
                    match registers[destination] {
                        Arm32SiteValue::Literal(low) => {
                            Arm32SiteValue::Literal((low & 0xFFFF) | (immediate << 16))
                        }
                        _ => Arm32SiteValue::Other,
                    }
                };
            }
            return None;
        }
        if (mnemonic == "adr" || mnemonic == "adrw")
            && let Some(destination) =
                instruction.operands.first().and_then(arm32_core_register)
        {
            if destination < 13 {
                registers[destination] = instruction
                    .operands
                    .iter()
                    .find(|operand| operand.kind == OperandKind::Immediate)
                    .and_then(|operand| operand.immediate)
                    .map(|address| Arm32SiteValue::Address(address as u64 & 0xFFFF_FFFF))
                    .unwrap_or(Arm32SiteValue::Other);
            }
            return None;
        }
        if matches!(
            mnemonic,
            "add" | "adds" | "addw" | "sub" | "subs" | "subw"
        ) && let Some(destination) =
            instruction.operands.first().and_then(arm32_core_register)
        {
            if destination == 13 {
                return None;
            }
            if destination < 13 {
                let subtract = mnemonic.starts_with("sub");
                let operands = &instruction.operands;
                let pc_source = operands.iter().skip(1).any(arm32_operand_is_pc);
                let (base_operand, second_operand) = if operands.len() >= 3 {
                    (operands.get(1), operands.get(2))
                } else {
                    (operands.first(), operands.get(1))
                };
                let mut value: Option<Arm32SiteValue> = None;
                if pc_source {
                    let other = operands
                        .iter()
                        .skip(1)
                        .find(|operand| !arm32_operand_is_pc(operand));
                    if let Some(other) = other {
                        let offset: Option<i64> = match other.kind {
                            OperandKind::Immediate => other
                                .immediate
                                .map(|immediate| (immediate as i64) & 0xFFFF_FFFF),
                            OperandKind::Register => arm32_core_register(other)
                                .and_then(|index| arm32_site_constant(registers[index]))
                                .map(|value| value as i64),
                            _ => None,
                        };
                        if let Some(offset) = offset {
                            let pc = arm32_pc_relative_address(instruction) as i64;
                            let address = if subtract {
                                pc.wrapping_sub(offset)
                            } else {
                                pc.wrapping_add(offset)
                            };
                            value = Some(Arm32SiteValue::Address((address as u64) & 0xFFFF_FFFF));
                        }
                    }
                } else if let (Some(base_operand), Some(second_operand)) =
                    (base_operand, second_operand)
                {
                    let base_value = (base_operand.kind == OperandKind::Register)
                        .then(|| arm32_core_register(base_operand).map(|index| registers[index]))
                        .flatten();
                    let other: Option<i64> = match second_operand.kind {
                        OperandKind::Immediate => second_operand
                            .immediate
                            .map(|immediate| (immediate as i64) & 0xFFFF_FFFF),
                        OperandKind::Register => arm32_core_register(second_operand)
                            .and_then(|index| arm32_site_constant(registers[index]))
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
                            Arm32SiteValue::Literal(literal) => {
                                Some(Arm32SiteValue::Literal(combine(literal)))
                            }
                            Arm32SiteValue::Address(address) => {
                                Some(Arm32SiteValue::Address(combine(address)))
                            }
                            _ => None,
                        };
                    }
                }
                registers[destination] = value.unwrap_or(Arm32SiteValue::Other);
            }
            return None;
        }
        if mnemonic.starts_with("ldr") && !mnemonic.starts_with("ldrex") {
            let destinations: Vec<usize> = instruction
                .operands
                .iter()
                .filter_map(arm32_core_register)
                .filter(|index| *index < 13)
                .collect();
            if !destinations.is_empty() {
                let mut loaded = Arm32SiteValue::Other;
                let memory = instruction.operands.iter().find_map(arm32_memory_operand_ref);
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
                                .and_then(|index| arm32_site_constant(registers[index]))
                                .map(|offset| {
                                    let shift = memory.shift.clamp(0, 31) as u32;
                                    let scaled = offset.wrapping_shl(shift) & 0xFFFF_FFFF;
                                    if memory.subtract_index {
                                        arm32_pc_relative_address(instruction)
                                            .wrapping_sub(scaled)
                                            & 0xFFFF_FFFF
                                    } else {
                                        arm32_pc_relative_address(instruction)
                                            .wrapping_add(scaled)
                                            & 0xFFFF_FFFF
                                    }
                                })
                        } else {
                            let displacement = memory.displacement as i64 as u64;
                            Some(if memory.subtract_index {
                                arm32_pc_relative_address(instruction)
                                    .wrapping_sub(displacement)
                                    & 0xFFFF_FFFF
                            } else {
                                arm32_pc_relative_address(instruction)
                                    .wrapping_add(displacement)
                                    & 0xFFFF_FFFF
                            })
                        };
                        if let Some(address) = address {
                            loaded = Self::load_arm32_address(image, options, address);
                        }
                    } else if mnemonic == "ldr" && memory.shift == 0 && !memory.subtract_index {
                        let base = memory
                            .base
                            .as_ref()
                            .and_then(arm32_register_physical)
                            .map(|index| registers[index]);
                        if let Some(base) = base {
                            let displacement = memory.displacement as i64;
                            match base {
                                Arm32SiteValue::Address(address) => {
                                    let effective = ((address as i64).wrapping_add(displacement)
                                        as u64)
                                        & 0xFFFF_FFFF;
                                    loaded =
                                        Self::load_arm32_address(image, options, effective);
                                }
                                Arm32SiteValue::Literal(literal) => {
                                    let effective = ((literal as i64).wrapping_add(displacement)
                                        as u64)
                                        & 0xFFFF_FFFF;
                                    loaded =
                                        Self::load_arm32_address(image, options, effective);
                                }
                                Arm32SiteValue::SlotAddress(slot) if displacement == 0 => {
                                    loaded = Self::load_arm32_slot(options, slot);
                                }
                                _ => {}
                            }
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
                    loaded = Arm32SiteValue::Literal(word as u64);
                }
                for (position, destination) in destinations.iter().enumerate() {
                    registers[*destination] = if position == 0 {
                        loaded
                    } else {
                        Arm32SiteValue::Other
                    };
                }
                return None;
            }
        }
        if mnemonic.starts_with('v') || mnemonic == "mrs" || mnemonic == "msr" {
            if mnemonic == "vmov" || mnemonic == "vmovs" || mnemonic == "vmrs" {
                if let Some(destination) =
                    instruction.operands.first().and_then(arm32_core_register)
                    && destination < 13
                {
                    registers[destination] = Arm32SiteValue::Other;
                }
            }
            return None;
        }
        if matches!(mnemonic, "cmp" | "cmn" | "tst" | "teq" | "cbz" | "cbnz") {
            return None;
        }
        if let Some(destination) = arm32_data_destination(instruction) {
            registers[destination] = Arm32SiteValue::Other;
        }
        None
    }

    /// C# `CollectExternalCallSites`（414–494）：逐边界扫描指令字，
    /// 登记边界外的 `bl` 目标并累计 x0..x3 的实参种类直方图。
    pub fn collect_external_call_sites(
        image: &ElfImage,
        boundaries: &MethodBoundaryMap,
        options: Option<&HelperWrapperBinderOptions>,
    ) -> IndexMap<u64, SiteStatistics> {
        let mut sites: IndexMap<u64, SiteStatistics> = IndexMap::new();
        // IL2CPP_TRACE_HELPER_SITES=0xADDR：逐个打印该目标的调用点与实参来源（C# 418–423）。
        let traced = traced_helper_target();
        let mut registers = [RegisterValue::OTHER; 32];
        for boundary in boundaries.boundaries() {
            registers.fill(RegisterValue::OTHER);
            let mut address = boundary.start_address;
            while address + 4 <= boundary.end_address {
                let Some(word) = image.try_read_uint32(address) else {
                    break;
                };
                if word >> 26 == 0b100101 {
                    // bl target
                    let mut imm26 = (word & 0x3FF_FFFF) as i64;
                    if imm26 & (1 << 25) != 0 {
                        imm26 |= 0xFFFF_FFFF_FC00_0000u64 as i64;
                    }
                    let target = address.wrapping_add((imm26 * 4) as u64);
                    if boundaries.try_get_method(target).is_none()
                        && Self::is_executable(image, target)
                    {
                        let statistics = sites.entry(target).or_insert_with(SiteStatistics::new);
                        statistics.sites += 1;
                        if registers[0].kind == ArgumentKind::SlotAddress {
                            statistics.usage_slot_arguments += 1;
                        }
                        for register in 0..TRACKED_ARGUMENTS {
                            let kind = registers[register].kind;
                            statistics.bump(register, kind);
                        }
                        if Self::result_read_after(image, address, boundary.end_address) {
                            statistics.result_read += 1;
                        }
                        if let Some(offset) =
                            Self::bit_guard_before(image, address, boundary.start_address)
                        {
                            *statistics.bit_guards.entry(offset).or_insert(0) += 1;
                        }
                        if traced == Some(target) {
                            eprintln!(
                                "[helper-site] 0x{target:X} @0x{address:X} x0={:?} x1={:?} x2={:?}",
                                registers[0].kind, registers[1].kind, registers[2].kind
                            );
                        }
                    }
                    for register in registers.iter_mut().take(18) {
                        *register = RegisterValue::OTHER;
                    }
                    address = address.wrapping_add(4);
                    continue;
                }
                Self::step(image, options, word, address, &mut registers);
                address = address.wrapping_add(4);
            }
        }
        sites
    }

    fn is_executable(image: &ElfImage, address: u64) -> bool {
        image
            .load_segments
            .iter()
            .any(|segment| segment.is_executable() && segment.contains_memory_address(address))
    }

    /// C# `Step`（496–600）：跟踪 adrp/add/ldr/movz/mov 的寄存器值种类。
    fn step(
        image: &ElfImage,
        options: Option<&HelperWrapperBinderOptions>,
        word: u32,
        address: u64,
        registers: &mut [RegisterValue; 32],
    ) {
        let _ = image;
        let rd = (word & 0x1F) as usize;
        let rn = ((word >> 5) & 0x1F) as usize;

        // adrp xd, page
        if word & 0x9F00_0000 == 0x9000_0000 {
            let immlo = (word >> 29) & 0x3;
            let immhi = (word >> 5) & 0x7_FFFF;
            let mut imm = ((immhi << 2) | immlo) as i64;
            if imm & (1 << 20) != 0 {
                imm |= -0x20_0000;
            }
            registers[rd] = RegisterValue {
                kind: ArgumentKind::Other,
                page: (address & !0xFFF).wrapping_add((imm << 12) as u64),
                address: 0,
                is_page: true,
            };
            return;
        }

        // add xd, xn, #imm（64 位）
        if word & 0xFF80_0000 == 0x9100_0000 {
            let mut immediate = ((word >> 10) & 0xFFF) as u64;
            if (word >> 22) & 1 == 1 {
                immediate <<= 12;
            }
            let basis = registers[rn];
            registers[rd] = if basis.is_page {
                Self::describe_address(options, basis.page.wrapping_add(immediate))
            } else {
                RegisterValue::OTHER
            };
            return;
        }

        // ldr xd, [xn, #imm]（64 位）
        if word & 0xFFC0_0000 == 0xF940_0000 {
            let offset = (((word >> 10) & 0xFFF) as u64) * 8;
            let basis = registers[rn];
            if basis.is_page {
                registers[rd] = Self::describe_address(options, basis.page.wrapping_add(offset));
                return;
            }
            if basis.kind == ArgumentKind::SlotAddress && offset == 0 {
                registers[rd] = Self::value_of_slot(options, basis.address);
                return;
            }
            registers[rd] = RegisterValue::OTHER;
            return;
        }

        // movz wd/xd, #imm16（hw = 0）
        if word & 0x7FE0_0000 == 0x5280_0000 {
            registers[rd] = RegisterValue {
                kind: ArgumentKind::Immediate,
                page: 0,
                address: ((word >> 5) & 0xFFFF) as u64,
                is_page: false,
            };
            return;
        }

        // mov xd, xm / mov wd, wm（orr rd, zr, rm）
        if word & 0x7FE0_FFE0 == 0x2A00_03E0 {
            let rm = ((word >> 16) & 0x1F) as usize;
            registers[rd] = if rm == 31 {
                RegisterValue {
                    kind: ArgumentKind::Zero,
                    page: 0,
                    address: 0,
                    is_page: false,
                }
            } else {
                registers[rm]
            };
            return;
        }

        // 跳转：清 x0..x18（callee-saved x19..x28 保留）。
        if word & 0x1C00_0000 == 0x1400_0000 {
            if word & 0xFC00_0000 == 0x1400_0000 || word & 0xFFFF_FC1F == 0xD65F_0000 {
                for register in registers.iter_mut().take(19) {
                    *register = RegisterValue::OTHER;
                }
            }
            return;
        }

        // 访存 / FP：写 rd 的种类记 Other。
        let is_load_store = word & 0x0A00_0000 == 0x0800_0000;
        if is_load_store {
            let is_load = (word >> 22) & 1 == 1;
            if is_load && rd != 31 {
                registers[rd] = RegisterValue::OTHER;
            }
            return;
        }

        let is_data_processing =
            word & 0x1C00_0000 == 0x1000_0000 || word & 0x0E00_0000 == 0x0A00_0000;
        if is_data_processing && rd != 31 {
            registers[rd] = RegisterValue::OTHER;
        }
    }

    fn describe_address(
        options: Option<&HelperWrapperBinderOptions>,
        address: u64,
    ) -> RegisterValue {
        if let Some(described) = options
            .and_then(|o| o.describe_usage_slot.as_ref())
            .and_then(|f| f(address))
        {
            return if described.via_got {
                RegisterValue {
                    kind: ArgumentKind::SlotAddress,
                    page: 0,
                    address,
                    is_page: false,
                }
            } else {
                RegisterValue {
                    kind: Self::kind_of_usage(described.kind),
                    page: 0,
                    address,
                    is_page: false,
                }
            };
        }
        if options
            .and_then(|o| o.is_metadata_usage_slot.as_ref())
            .is_some_and(|f| f(address))
        {
            return RegisterValue {
                kind: ArgumentKind::SlotAddress,
                page: 0,
                address,
                is_page: false,
            };
        }
        RegisterValue::OTHER
    }

    fn value_of_slot(
        options: Option<&HelperWrapperBinderOptions>,
        slot_or_got: u64,
    ) -> RegisterValue {
        if let Some(described) = options
            .and_then(|o| o.describe_usage_slot.as_ref())
            .and_then(|f| f(slot_or_got))
        {
            return RegisterValue {
                kind: Self::kind_of_usage(described.kind),
                page: 0,
                address: 0,
                is_page: false,
            };
        }
        RegisterValue::OTHER
    }

    fn kind_of_usage(kind: MetadataUsageKind) -> ArgumentKind {
        match kind {
            // C# `MetadataUsageKind.TypeInfo`（Rust 侧同名变体为 `Type`）。
            MetadataUsageKind::Type => ArgumentKind::ClassValue,
            MetadataUsageKind::Method => ArgumentKind::MethodValue,
            // C# 仅区分 TypeInfo / Method / GenericMethod；`GenericMethod` 在
            // Rust 侧并入 `Method` 之外无对应变体，其余 usage 一律 OtherUsageValue。
            _ => ArgumentKind::OtherUsageValue,
        }
    }

    /// C# `ResultReadAfter`（641–671）：`bl` 后两跳内是否读 x0。
    fn result_read_after(image: &ElfImage, call_address: u64, boundary_end: u64) -> bool {
        let mut address = call_address + 4;
        for _hop in 0..2 {
            if address + 4 > boundary_end {
                return false;
            }
            let Some(word) = image.try_read_uint32(address) else {
                return false;
            };
            if word & 0xFC00_0000 == 0x1400_0000 {
                let mut imm26 = (word & 0x3FF_FFFF) as i64;
                if imm26 & (1 << 25) != 0 {
                    imm26 |= 0xFFFF_FFFF_FC00_0000u64 as i64;
                }
                address = address.wrapping_add((imm26 * 4) as u64);
                continue;
            }
            return Self::reads_x0(word);
        }
        false
    }

    /// C# `BitGuardBefore`（674–771）：`bl` 之前 `tbnz wA,#0,L` + `ldrb wA,[xB,#K]` 的 K。
    fn bit_guard_before(image: &ElfImage, call_address: u64, boundary_start: u64) -> Option<u32> {
        let mut moved_from: i32 = -1;
        for back in 1..=3u64 {
            let at = call_address.wrapping_sub(4 * back);
            if at < boundary_start {
                return None;
            }
            let word = image.try_read_uint32(at)?;
            // mov x0, xm（orr x0, xzr, xm）
            if word & 0xFFE0_FFFF == 0xAA00_03E0 {
                moved_from = if moved_from < 0 {
                    ((word >> 16) & 0x1F) as i32
                } else {
                    -2
                };
                continue;
            }
            // tbnz wA, #0, L
            if word & 0xFFF8_0000 == 0x3700_0000 {
                let tested = (word & 0x1F) as i32;
                // 立即数是符号扩展的 i32；负值 ×4 转成 u64 后是巨大值，debug 下
                // 会因 `*` 溢出断言崩溃（release 关闭溢出检查）。C# 的 int 运算
                // 在这里靠 unchecked 回绕，故用 wrapping_mul 与之等价。
                let skip_to = at.wrapping_add(
                    (((((word >> 5) & 0x3FFF) as i32) << 18 >> 18) as i64 as u64)
                        .wrapping_mul(4),
                );
                if skip_to <= call_address || moved_from == -2 {
                    return None;
                }
                let mut between: Vec<i32> = Vec::new();
                for further in 1..=3u64 {
                    let load_at = at.wrapping_sub(4 * further);
                    if load_at < boundary_start {
                        return None;
                    }
                    let load = image.try_read_uint32(load_at)?;
                    if Self::is_branch(load) {
                        return None;
                    }
                    if let Some((load_rt, load_base, load_offset)) =
                        Self::try_decode_byte_or_half_load(load)
                        && load_rt == tested
                    {
                        if (if moved_from < 0 {
                            load_base == 0
                        } else {
                            moved_from == load_base
                        }) && !between.contains(&load_base)
                        {
                            return Some(load_offset);
                        }
                        let mut between_add: Vec<i32> = Vec::new();
                        for step in 1..=3u64 {
                            let add_at = load_at.wrapping_sub(4 * step);
                            if add_at < boundary_start {
                                break;
                            }
                            let Some(add_word) = image.try_read_uint32(add_at) else {
                                break;
                            };
                            if Self::is_branch(add_word) {
                                break;
                            }
                            // add xLoadBase, xB, #K（无移位）
                            if add_word & 0xFFC0_0000 == 0x9100_0000
                                && (add_word & 0x1F) as i32 == load_base
                            {
                                let basis = ((add_word >> 5) & 0x1F) as i32;
                                if (if moved_from < 0 {
                                    basis == 0
                                } else {
                                    moved_from == basis
                                }) && !between.contains(&basis)
                                    && !between_add.contains(&basis)
                                {
                                    return Some(((add_word >> 10) & 0xFFF) + load_offset);
                                }
                                break;
                            }
                            let written = (add_word & 0x1F) as i32;
                            between_add.push(written);
                            if written == load_base {
                                break;
                            }
                        }
                        return None;
                    }
                    between.push((load & 0x1F) as i32);
                    if *between.last().unwrap() == tested {
                        return None;
                    }
                }
                return None;
            }
            // 别的指令写了 x0 或是分支：放弃。
            if word & 0x1F == 0 || Self::is_branch(word) {
                return None;
            }
        }
        None
    }

    fn is_branch(word: u32) -> bool {
        word & 0x7C00_0000 == 0x1400_0000 // b / bl
            || word & 0xFF00_0010 == 0x5400_0000 // b.cond
            || word & 0x7E00_0000 == 0x3400_0000 // cbz / cbnz
            || word & 0x7E00_0000 == 0x3600_0000 // tbz / tbnz
            || word & 0xFE1F_FC1F == 0xD61F_0000 // br / blr / ret
    }

    /// C# `ReadsX0`（782–821）。
    fn reads_x0(word: u32) -> bool {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        if word & 0x7E00_0000 == 0x3400_0000 || word & 0x7E00_0000 == 0x3600_0000 {
            return rd == 0;
        }
        if word & 0x0A00_0000 == 0x0800_0000 {
            let is_load = (word >> 22) & 1 == 1;
            return rn == 0 || (!is_load && rd == 0);
        }
        if word & 0x1C00_0000 == 0x1000_0000 {
            return rn == 0;
        }
        if word & 0x0E00_0000 == 0x0A00_0000 {
            return rn == 0 || rm == 0;
        }
        false
    }

    /// C# `TryDecodeByteOrHalfLoad`（970–991）。
    fn try_decode_byte_or_half_load(word: u32) -> Option<(i32, i32, u32)> {
        if word & 0xFFC0_0000 == 0x3940_0000 {
            return Some((
                (word & 0x1F) as i32,
                ((word >> 5) & 0x1F) as i32,
                (word >> 10) & 0xFFF,
            ));
        }
        if word & 0xFFC0_0000 == 0x7940_0000 {
            return Some((
                (word & 0x1F) as i32,
                ((word >> 5) & 0x1F) as i32,
                ((word >> 10) & 0xFFF) * 2,
            ));
        }
        None
    }
}

/// C# `IL2CPP_HELPER_BIND_TERMINATE=1` 时才绑 `__clang_call_terminate`（见 `classify`）。
fn bind_terminate_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("IL2CPP_HELPER_BIND_TERMINATE")
            .ok()
            .as_deref()
            == Some("1")
    })
}

/// C# `SkippedOperations`：`IL2CPP_HELPER_BINDER_SKIP=throw,terminate` 按操作关掉一类绑定。
fn skipped_operations() -> &'static HashSet<String> {
    static SKIPPED: OnceLock<HashSet<String>> = OnceLock::new();
    SKIPPED.get_or_init(|| {
        std::env::var("IL2CPP_HELPER_BINDER_SKIP")
            .unwrap_or_default()
            .split(',')
            .map(|part| part.trim().to_lowercase())
            .filter(|part| !part.is_empty())
            .collect()
    })
}

/// `IL2CPP_TRACE_HELPER_SITES=0xADDR` 时要逐个打印的外部目标地址（C# 418–423）。
fn traced_helper_target() -> Option<u64> {
    let text = crate::cached_env!("IL2CPP_TRACE_HELPER_SITES")?;
    let hex = text
        .strip_prefix("0x")
        .or_else(|| text.strip_prefix("0X"))?;
    u64::from_str_radix(hex, 16).ok()
}

fn identity_map(arity: i32) -> Vec<i32> {
    (0..arity).collect()
}

/// 各操作的规范实参个数（C# `CanonicalArity` 2580–2602，与会话 resolution 一份同表）。
fn canonical_arity(operation: RuntimeOperation) -> i32 {
    match operation {
        RuntimeOperation::ObjectNew => 1,
        RuntimeOperation::ArrayNew => 2,
        RuntimeOperation::ClassInit => 1,
        RuntimeOperation::TypeInit => 1,
        RuntimeOperation::MetadataInit => 1,
        RuntimeOperation::Box => 2,
        RuntimeOperation::Unbox => 1,
        RuntimeOperation::IsInst => 2,
        RuntimeOperation::CastClass => 2,
        RuntimeOperation::WriteBarrier => 2,
        RuntimeOperation::Throw => 1,
        RuntimeOperation::ExceptionNew => 4,
        RuntimeOperation::IsAssignableFrom => 2,
        RuntimeOperation::CompareExchange => 3,
        RuntimeOperation::Exchange => 2,
        RuntimeOperation::UnwindResume => 1,
        RuntimeOperation::FloatAggregateMultiply => 2,
        RuntimeOperation::NullCheck => 1,
        RuntimeOperation::ArrayStoreCheck => 2,
        _ => 0,
    }
}

/// C# 里 `ArgumentMap.IsDefaultOrEmpty ? IdentityMap(CanonicalArity(op)) : ArgumentMap`。
fn effective_argument_map(identity: &HelperIdentity) -> Vec<i32> {
    if identity.argument_map.is_empty() {
        identity_map(canonical_arity(identity.operation))
    } else {
        identity.argument_map.to_vec()
    }
}

fn helper_identity(
    operation: RuntimeOperation,
    name: &str,
    effects: HelperEffect,
    argument_count: Option<i32>,
    managed_type: Option<TypeKey>,
    argument_map: Vec<i32>,
    message: Option<Arc<str>>,
) -> HelperIdentity {
    HelperIdentity {
        operation,
        name: Arc::from(name),
        effects,
        argument_count,
        return_type: None,
        managed_type,
        argument_map: Arc::from(argument_map),
        message,
    }
}

/// 按调用点数从多到少排出目标（C# `OrderByDescending(pair => pair.Value.Sites)`，稳定排序）。
fn by_sites_desc(sites: &IndexMap<u64, SiteStatistics>) -> Vec<u64> {
    let mut keys: Vec<u64> = sites.keys().copied().collect();
    keys.sort_by_key(|key| std::cmp::Reverse(sites.get(key).unwrap().sites));
    keys
}

/// 一次分类结果（C# `Classified`）。
struct Classified {
    identity: HelperIdentity,
    rule: &'static str,
    detail: String,
}

/// C# `Context`（164–2574）：全程序 helper 识别的会话状态。
struct Context<'a> {
    image: &'a ElfImage,
    boundaries: &'a MethodBoundaryMap,
    options: HelperWrapperBinderOptions,
    plt: HashMap<u64, Arc<str>>,
    function_ends: HashMap<u64, u64>,
    known: IndexMap<u64, HelperIdentity>,
    added: Vec<HelperAddressBinding>,
    overridden: IndexSet<u64>,
}

impl<'a> Context<'a> {
    fn new(
        image: &'a ElfImage,
        boundaries: &'a MethodBoundaryMap,
        options: HelperWrapperBinderOptions,
    ) -> Self {
        let plt = options.plt_symbols.clone().unwrap_or_default();
        let function_ends = if image.machine == ElfMachine::Arm {
            Self::function_ends_arm32(image)
        } else {
            Self::function_ends(image)
        };
        Self {
            image,
            boundaries,
            options,
            plt,
            function_ends,
            known: IndexMap::new(),
            added: Vec::new(),
            overridden: IndexSet::new(),
        }
    }

    /// C# `FunctionEnds`（181–207）：eh_frame FDE 边界（同入口多条取最短），
    /// 再以 dynsym 大小补缺。
    fn function_ends(image: &ElfImage) -> HashMap<u64, u64> {
        let mut ends: HashMap<u64, u64> = HashMap::new();
        let fdes = EhFrameReader::parse(image)
            .map(|result| result.fdes)
            .unwrap_or_default();
        for fde in &fdes {
            if fde.address_range == 0 {
                continue;
            }
            let Ok(end) = fde.end_address() else {
                continue;
            };
            match ends.get(&fde.start_address) {
                Some(&existing) if existing <= end => {}
                _ => {
                    ends.insert(fde.start_address, end);
                }
            }
        }
        for symbol in &image.dynamic_symbols {
            if symbol.value != 0 && symbol.size > 0 && !ends.contains_key(&symbol.value) {
                ends.insert(symbol.value, symbol.value.wrapping_add(symbol.size));
            }
        }
        ends
    }

    /// AArch32 `FunctionEnds`：`.ARM.exidx` 的函数起点表（相邻起点之差即函数尾），
    /// 再以 dynsym 大小补缺。
    fn function_ends_arm32(image: &ElfImage) -> HashMap<u64, u64> {
        let mut ends: HashMap<u64, u64> = HashMap::new();
        let mut starts: Vec<u64> = Vec::new();
        if let Some(section) = image.find_section(".ARM.exidx")
            && let Ok(bytes) = image.read_section(section)
        {
            for (index, chunk) in bytes.chunks_exact(8).enumerate() {
                let word0 = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let word1 = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                if word0 == 0 && word1 == 0 {
                    continue;
                }
                let entry_address = section.address + (index as u64) * 8;
                let offset = (((word0 & 0x7FFF_FFFF) as i32) << 1) >> 1;
                let start = entry_address.wrapping_add(offset as i64 as u64) & 0xFFFF_FFFF;
                starts.push(start);
            }
        }
        starts.sort_unstable();
        starts.dedup();
        for pair in starts.windows(2) {
            ends.insert(pair[0], pair[1]);
        }
        for symbol in &image.dynamic_symbols {
            if symbol.value != 0 && symbol.size > 0 {
                let start = symbol.value & !1;
                let end = start.wrapping_add(symbol.size);
                match ends.get(&start) {
                    Some(&existing) if existing <= end => {}
                    _ => {
                        ends.insert(start, end);
                    }
                }
            }
        }
        ends
    }

    /// C# `Trace`（209–210）。
    fn trace(&self, address: u64) -> HelperBodyTrace {
        if self.image.machine == ElfMachine::Arm {
            return HelperBodyTrace::read_arm32(
                self.image,
                address,
                self.function_ends.get(&address).copied(),
                24,
                None,
            );
        }
        HelperBodyTrace::read(
            self.image,
            address,
            self.function_ends.get(&address).copied(),
            24,
            None,
        )
    }

    /// C# `ThrowAwareTrace`（216–221）。
    fn throw_aware_trace(&self, address: u64) -> HelperBodyTrace {
        let no_return = |target: u64| {
            self.known
                .get(&target)
                .is_some_and(|callee| callee.effects.contains(HelperEffect::NO_RETURN))
        };
        if self.image.machine == ElfMachine::Arm {
            return HelperBodyTrace::read_arm32(
                self.image,
                address,
                self.function_ends.get(&address).copied(),
                24,
                Some(&no_return),
            );
        }
        HelperBodyTrace::read(
            self.image,
            address,
            self.function_ends.get(&address).copied(),
            24,
            Some(&no_return),
        )
    }

    fn is_bindable(&self, address: u64) -> bool {
        !self.known.contains_key(&address)
            && !self.plt.contains_key(&address)
            && HelperWrapperBinder::is_executable(self.image, address)
            && self.boundaries.try_get_method(address).is_none()
    }

    fn bind(
        &mut self,
        address: u64,
        identity: HelperIdentity,
        rule: &str,
        detail: String,
        overwrite: bool,
    ) {
        // IL2CPP_HELPER_BINDER_SKIP=throw,terminate：按操作关掉一类绑定。
        if skipped_operations().contains(&identity.operation.canonical_name().to_lowercase()) {
            return;
        }
        if self.known.contains_key(&address) {
            if !overwrite {
                return;
            }
            self.overridden.insert(address);
            self.added.retain(|binding| binding.address != address);
        }
        self.known.insert(address, identity.clone());
        let evidence = EvidenceSet::new([EvidenceRef {
            source_kind: EvidenceSourceKind::Derived,
            confidence: EvidenceConfidence::Fact,
            rule_id: Arc::from(rule),
            note: Arc::from(detail.as_str()),
            address_start: Some(address),
            address_end: Some(address),
            metadata_token: None,
            image_hash: None,
            unity_profile: self.options.profile_hash.clone(),
        }]);
        self.added.push(HelperAddressBinding {
            address,
            identity,
            confidence: EvidenceConfidence::Fact,
            evidence,
        });
    }

    fn known_keys(&self) -> Vec<u64> {
        self.known.keys().copied().collect()
    }

    // ------------------------------------------------------------------ 1. 导出 C API

    /// C# `AnchorFromExports`（277–310）。
    fn anchor_from_exports(&mut self) {
        for symbol in &self.image.dynamic_symbols {
            if symbol.name.is_empty()
                || symbol.value == 0
                || HelperOperationMap::from_name(Some(&symbol.name)).is_none()
                || !HelperWrapperBinder::is_executable(self.image, symbol.value)
            {
                continue;
            }
            let operation = HelperOperationMap::from_name(Some(&symbol.name)).unwrap();
            let api = helper_identity(
                operation,
                &symbol.name,
                HelperOperationMap::default_effects(operation),
                None,
                None,
                Vec::new(),
                None,
            );
            let refined = match symbol.name.as_str() {
                // il2cpp_get_exception_argument_null(const char* paramName)
                "il2cpp_get_exception_argument_null" => {
                    let mut refined = api.clone();
                    refined.managed_type = Some(TypeKey::new(
                        "mscorlib.dll",
                        "System",
                        "ArgumentNullException",
                    ));
                    refined.argument_map = Arc::from(vec![0]);
                    refined.argument_count = Some(1);
                    Some(refined)
                }
                // il2cpp_gc_wbarrier_set_field(obj, targetAddress, object)：规范实参 (dest, value)。
                "il2cpp_gc_wbarrier_set_field" => {
                    let mut refined = api.clone();
                    refined.argument_map = Arc::from(vec![1, 2]);
                    Some(refined)
                }
                _ => None,
            };
            let overwrite = refined.is_some();
            // 种子表按名字绑的身份没有实参映射 / 异常类型；这里知道得更多就替掉。
            self.bind(
                symbol.value,
                refined.unwrap_or(api),
                "helper.dynsym",
                format!("dynsym {} = {}", symbol.name, operation.canonical_name()),
                overwrite,
            );
        }
        // 导出符号的体 → VM 实现；实现的体若还是转发，继续往下（GenericStore → GC_dirty）。
        let roots = self.known_keys();
        self.propagate(&roots);
    }

    /// C# `Propagate`（316–361）：已知函数的体只调一个东西时，那个东西继承它的操作。
    fn propagate(&mut self, roots: &[u64]) {
        let mut queue: VecDeque<u64> = roots.iter().copied().collect();
        let mut visited: HashSet<u64> = HashSet::new();
        while let Some(address) = queue.pop_front() {
            if !visited.insert(address) {
                continue;
            }
            let Some(identity) = self.known.get(&address).cloned() else {
                continue;
            };
            let trace = self.trace(address);
            let Some(site) = Self::forwardee(&trace, &identity) else {
                continue;
            };
            if self.plt.contains_key(&site.target)
                || !HelperWrapperBinder::is_executable(self.image, site.target)
                || self.boundaries.try_get_method(site.target).is_some()
            {
                continue;
            }
            let mut composed = Self::compose_map(&identity, &site);
            // GenericStore(dest, value) = `*dest = value; SetWriteBarrier(dest)`：value 那一位不能再按寄存器巧合对上。
            if identity.operation == RuntimeOperation::WriteBarrier
                && trace.stores_through_first_argument
                && composed.len() >= 2
            {
                composed = vec![composed[0], -1];
            }
            let mut derived = identity.clone();
            derived.name = Arc::from(format!("{}::impl", identity.name));
            derived.argument_map = Arc::from(composed);
            // 种子表按 4 字节 B 蹦床绑过的实现只有名字没有映射 / 类型：同一操作、这里知道得更多就替掉。
            let refines = self.known.get(&site.target).is_some_and(|existing| {
                existing.operation == derived.operation
                    && existing.argument_map.is_empty()
                    && existing.managed_type.is_none()
                    && (derived.managed_type.is_some() || !derived.argument_map.is_empty())
            });
            if self.known.contains_key(&site.target) && !refines {
                continue;
            }
            self.bind(
                site.target,
                derived,
                "helper.api-body",
                format!(
                    "0x{address:X}（{}）的体调 0x{:X}",
                    identity.display_name(),
                    site.target
                ),
                refines,
            );
            queue.push_back(site.target);
        }
    }

    /// C# `Forwardee`（364–378）：函数的体是不是"只把活交给一个被调方"。
    fn forwardee(
        trace: &HelperBodyTrace,
        identity: &HelperIdentity,
    ) -> Option<super::helper_body_trace::HelperBodyTraceCallSite> {
        if trace.calls.len() != 1 {
            return None;
        }
        let site = trace.calls[0].clone();
        if trace.tail_target.is_some() || trace.returns {
            return Some(site);
        }
        if matches!(
            identity.operation,
            RuntimeOperation::Throw | RuntimeOperation::Terminate
        ) && trace.ends_after_call()
        {
            Some(site)
        } else {
            None
        }
    }

    /// C# `ComposeMap`（384–404）。
    fn compose_map(
        caller: &HelperIdentity,
        site: &super::helper_body_trace::HelperBodyTraceCallSite,
    ) -> Vec<i32> {
        let caller_map = effective_argument_map(caller);
        let mut map: Vec<i32> = Vec::with_capacity(caller_map.len());
        for original in &caller_map {
            let mut register = -1;
            if *original >= 0 {
                for (j, source) in site.arguments.iter().enumerate() {
                    if let HelperBodyTraceSource::Argument(index) = source {
                        if *index == *original {
                            register = j as i32;
                            break;
                        }
                    }
                }
            }
            map.push(register);
        }
        map
    }

    // ------------------------------------------------------------------ 2. 调用点

    /// C# `ClassifyByCallSites`（824–885）。
    fn classify_by_call_sites(&mut self, sites: &IndexMap<u64, SiteStatistics>) {
        if self.options.is_metadata_usage_slot.is_none()
            && self.options.describe_usage_slot.is_none()
        {
            return;
        }
        let trace_sites = crate::cached_env!("IL2CPP_TRACE_HELPER_SITES") == Some("1");
        for target in by_sites_desc(sites) {
            if self.known.contains_key(&target) {
                continue;
            }
            let statistics = sites.get(&target).unwrap();
            // 协议统计要够多调用点，冷路径上描出去的 invoker 没几个；体本身就说明了它是什么。
            if self.image.machine == ElfMachine::AArch64
                && let Some((searched_object, searched_class, searched_slot)) =
                    self.try_interface_search_body(target)
            {
                self.bind(
                    target,
                    helper_identity(
                        RuntimeOperation::Interface,
                        HelperWrapperBinder::INTERFACE_INVOKER_NAME,
                        HelperOperationMap::default_effects(RuntimeOperation::Interface),
                        Some(3),
                        None,
                        vec![searched_object, searched_class, searched_slot, -1, -1, -1, -1, -1],
                        None,
                    ),
                    "helper.body",
                    format!(
                        "0x{target:X}：体里读 x{searched_object} 的 klass，在接口偏移表里找 x{searched_class}，槽号 x{searched_slot}"
                    ),
                    false,
                );
                continue;
            }
            if statistics.sites < 4 {
                continue;
            }
            if trace_sites {
                let kinds: Vec<String> = (0..TRACKED_ARGUMENTS)
                    .map(|register| {
                        let parts: Vec<String> = ALL_ARGUMENT_KINDS
                            .iter()
                            .filter(|kind| statistics.count(register, **kind) > 0)
                            .map(|kind| format!("{:?}:{}", kind, statistics.count(register, *kind)))
                            .collect();
                        format!("x{register}=[{}]", parts.join(","))
                    })
                    .collect();
                eprintln!(
                    "[helper-sites] 0x{target:X} sites={} resultRead={} {}",
                    statistics.sites,
                    statistics.result_read,
                    kinds.join(" ")
                );
            }
            if statistics.usage_slot_arguments * 10 >= statistics.sites * 9 {
                let trace = self.trace(target);
                // 体里不能有别的已知操作（比如先 ClassInit 再读槽），否则不是单纯的懒初始化。
                if trace.calls.iter().any(|call| {
                    self.known
                        .get(&call.target)
                        .is_some_and(|callee| callee.operation != RuntimeOperation::MetadataInit)
                }) {
                    continue;
                }
                self.bind(
                    target,
                    helper_identity(
                        RuntimeOperation::MetadataInit,
                        "initialize_runtime_metadata",
                        HelperOperationMap::default_effects(RuntimeOperation::MetadataInit),
                        Some(1),
                        None,
                        vec![0],
                        None,
                    ),
                    "helper.usage-slot",
                    format!(
                        "0x{target:X}：{}/{} 个调用点传 metadata usage 槽地址",
                        statistics.usage_slot_arguments, statistics.sites
                    ),
                    false,
                );
            }
        }
        let roots = self.known_keys();
        self.propagate(&roots);
    }

    /// C# `ClassifyOutlinedChecks`（893–919）。
    fn classify_outlined_checks(&mut self, sites: &IndexMap<u64, SiteStatistics>) {
        let mut bound = false;
        for target in sites.keys().copied().collect::<Vec<_>>() {
            if !self.is_bindable(target) {
                continue;
            }
            if let Some(store_check) = self.classify_array_store_check(target) {
                self.bind(
                    target,
                    store_check.identity,
                    store_check.rule,
                    store_check.detail,
                    false,
                );
                bound = true;
            } else if let Some(array_load) = self.classify_array_element_load(target) {
                self.bind(
                    target,
                    array_load.identity,
                    array_load.rule,
                    array_load.detail,
                    false,
                );
                bound = true;
            }
        }
        if bound {
            let roots = self.known_keys();
            self.propagate(&roots);
        }
    }

    /// C# `ClassifyOutlinedInitGuards`（926–958）。
    fn classify_outlined_init_guards(&mut self, sites: &IndexMap<u64, SiteStatistics>) {
        for (&target, statistics) in sites.iter() {
            if !self.is_bindable(target) || statistics.bit_guards.is_empty() {
                continue;
            }
            let mut top: Option<(u32, i32)> = None;
            for (&offset, &count) in &statistics.bit_guards {
                if top.is_none_or(|(_, best)| count > best) {
                    top = Some((offset, count));
                }
            }
            let (top_offset, top_value) = top.unwrap();
            if top_value >= 20 && top_value * 2 >= statistics.sites {
                self.bind(
                    target,
                    helper_identity(
                        RuntimeOperation::TypeInit,
                        "Class::InitFromCodegenSlow",
                        HelperOperationMap::default_effects(RuntimeOperation::TypeInit),
                        Some(1),
                        None,
                        vec![0],
                        None,
                    ),
                    "helper.init-guard-slow",
                    format!(
                        "0x{target:X}：托管代码里 {top_value}/{} 处以 [x0 + {top_offset}] 最低位守卫内联调它",
                        statistics.sites
                    ),
                    false,
                );
            }
        }
        for target in sites.keys().copied().collect::<Vec<_>>() {
            if self.is_bindable(target)
                && let Some(guard) = self.classify_outlined_init_guard(target, sites)
            {
                self.bind(target, guard.identity, guard.rule, guard.detail, false);
            }
        }
    }

    /// C# `ClassifyOutlinedInitGuard`（994–1062）。
    fn classify_outlined_init_guard(
        &self,
        entry: u64,
        sites: &IndexMap<u64, SiteStatistics>,
    ) -> Option<Classified> {
        let first = self.image.try_read_uint32(entry)?;
        let (tested_reg, offset, test_at) = if let Some((direct_rt, direct_rn, direct_offset)) =
            HelperWrapperBinder::try_decode_byte_or_half_load(first)
            && direct_rn == 0
        {
            (direct_rt, direct_offset, entry.wrapping_add(4))
        } else if first & 0xFFC0_0000 == 0x9100_0000
            && (first >> 5) & 0x1F == 0
            && let Some(second) = self.image.try_read_uint32(entry.wrapping_add(4))
            && let Some((split_rt, split_rn, split_offset)) =
                HelperWrapperBinder::try_decode_byte_or_half_load(second)
            && split_rn == (first & 0x1F) as i32
        {
            // Unity 2023+：`add xA, x0, #0x135; ldrh wA, [xA]; tbnz wA, #0, R; b 慢路径; R: ret`
            (
                split_rt,
                ((first >> 10) & 0xFFF) + split_offset,
                entry.wrapping_add(8),
            )
        } else {
            return None;
        };
        let test = self.image.try_read_uint32(test_at)?;
        if (test & 0x1F) as i32 != tested_reg {
            return None;
        }
        let branch_imm = ((((test >> 5) & 0x3FFF) as i32) << 18 >> 18) as i64;
        let branch = test_at.wrapping_add((branch_imm * 4) as u64);
        let (return_at, slow_at) = match test & 0xFFF8_0000 {
            0x3700_0000 => (branch, test_at.wrapping_add(4)), // tbnz wA, #0, R; b 慢路径
            0x3600_0000 => (test_at.wrapping_add(4), branch), // tbz wA, #0, S; ret; S: b 慢路径
            _ => (0, 0),
        };
        if return_at == 0
            || self.image.try_read_uint32(return_at) != Some(0xD65F_03C0)
            || self
                .image
                .try_read_uint32(slow_at)
                .is_none_or(|jump| jump & 0xFC00_0000 != 0x1400_0000)
        {
            return None;
        }
        let jump = self.image.try_read_uint32(slow_at)?;
        let slow = slow_at.wrapping_add((((jump & 0x3FF_FFFF) as i32) << 6 >> 6) as i64 as u64 * 4);
        let statistics = sites.get(&slow)?;
        let guarded = statistics.bit_guards.get(&offset).copied().unwrap_or(0);
        if guarded < 20 || guarded * 2 < statistics.sites {
            return None;
        }
        Some(Classified {
            identity: helper_identity(
                RuntimeOperation::TypeInit,
                "Class::InitFromCodegen",
                HelperOperationMap::default_effects(RuntimeOperation::TypeInit),
                Some(1),
                None,
                vec![0],
                None,
            ),
            rule: "helper.outlined-init-guard",
            detail: format!(
                "0x{entry:X}：[x0 + {offset}] 最低位已置即返回，否则尾调 0x{slow:X}（托管代码里 {guarded}/{} 处以同一位守卫内联调它）",
                statistics.sites
            ),
        })
    }

    /// C# `ClassifyConstrainedCallHelpers`（1076–1186）。
    fn classify_constrained_call_helpers(&mut self, sites: &IndexMap<u64, SiteStatistics>) {
        let mut bound_any = false;
        for (&target, statistics) in sites.iter() {
            if !self.is_bindable(target) || statistics.sites < 1 {
                continue;
            }
            let mut calls_virtual = false;
            let mut calls_box = false;
            let mut calls_throw = false;
            for callee in self.body_call_targets(target) {
                match self.resolve_known_operation(callee) {
                    Some(RuntimeOperation::Virtual) => calls_virtual = true,
                    Some(RuntimeOperation::Box) => calls_box = true,
                    Some(RuntimeOperation::Throw) => calls_throw = true,
                    _ => {}
                }
            }
            let has_indirect = self.body_has_indirect_branch(target);
            if calls_virtual && calls_box {
                if has_indirect && statistics.result_read * 10 <= statistics.sites {
                    self.bind(
                        target,
                        helper_identity(
                            RuntimeOperation::ConstrainedCall,
                            "il2cpp_codegen_runtime_constrained_call",
                            HelperOperationMap::default_effects(RuntimeOperation::ConstrainedCall),
                            Some(6),
                            None,
                            vec![0, 1, 2, 3, 4, 5],
                            None,
                        ),
                        "helper.constrained-call",
                        format!(
                            "0x{target:X}：体内调用 Object::GetVirtualMethod 与 Object::Box 并经寄存器间接调 invoker_method，{} 处调用返回 void",
                            statistics.sites
                        ),
                        false,
                    );
                    bound_any = true;
                    continue;
                }
                if !has_indirect && statistics.result_read > 0 {
                    self.bind(
                        target,
                        helper_identity(
                            RuntimeOperation::ConstrainedCallData,
                            "il2cpp_codegen_get_runtime_constrained_call_data",
                            HelperOperationMap::default_effects(
                                RuntimeOperation::ConstrainedCallData,
                            ),
                            Some(5),
                            None,
                            vec![0, 1, 2, 3, 4],
                            None,
                        ),
                        "helper.constrained-call-data",
                        format!(
                            "0x{target:X}：体内调用 Object::GetVirtualMethod 与 Object::Box 且无间接跳转，返回 Il2CppMethodPointer"
                        ),
                        false,
                    );
                    bound_any = true;
                    continue;
                }
            } else if calls_box && calls_throw && has_indirect && statistics.result_read == 0 {
                // 某些构建中 Object::GetVirtualMethod 被内联进 constrained_call 体。
                self.bind(
                    target,
                    helper_identity(
                        RuntimeOperation::ConstrainedCall,
                        "il2cpp_codegen_runtime_constrained_call",
                        HelperOperationMap::default_effects(RuntimeOperation::ConstrainedCall),
                        Some(6),
                        None,
                        vec![0, 1, 2, 3, 4, 5],
                        None,
                    ),
                    "helper.constrained-call",
                    format!(
                        "0x{target:X}：体内调用 Object::Box 与 Throw 并经寄存器间接调 invoker_method，{} 处调用返回 void",
                        statistics.sites
                    ),
                    false,
                );
                bound_any = true;
                continue;
            } else if calls_virtual
                && !calls_box
                && !has_indirect
                && statistics.result_read > 0
                && statistics.count(0, ArgumentKind::ClassValue) > 0
                && statistics.count(1, ArgumentKind::MethodValue) > 0
            {
                self.bind(
                    target,
                    helper_identity(
                        RuntimeOperation::StaticConstrainedCallData,
                        "il2cpp_codegen_get_runtime_static_constrained_call_data",
                        HelperOperationMap::default_effects(
                            RuntimeOperation::StaticConstrainedCallData,
                        ),
                        Some(3),
                        None,
                        vec![0, 1, 2],
                        None,
                    ),
                    "helper.static-constrained-call-data",
                    format!(
                        "0x{target:X}：体内调用 Virtual、无 Box/间接跳转，调用点传 (klass, MethodInfo*, outMethod)"
                    ),
                    false,
                );
                bound_any = true;
            }
        }
        if bound_any {
            let roots = self.known_keys();
            self.propagate(&roots);
        }
    }

    /// C# `ResolveKnownOperation`（1188–1206）。
    fn resolve_known_operation(&self, callee: u64) -> Option<RuntimeOperation> {
        if let Some(direct) = self.known.get(&callee) {
            return Some(direct.operation);
        }
        // 允许一层短蹦床（如内部 inline/wrapper 跳到 Object::GetVirtualMethod 或 Object::Box）。
        if HelperWrapperBinder::is_executable(self.image, callee)
            && self.boundaries.try_get_method(callee).is_none()
        {
            let trace = self.trace(callee);
            if trace.calls.len() == 1 {
                if let Some(inner) = self.known.get(&trace.calls[0].target) {
                    return Some(inner.operation);
                }
            }
        }
        None
    }

    /// C# `ClassifyByCallProtocol`（1208–1280）。
    fn classify_by_call_protocol(&mut self, sites: &IndexMap<u64, SiteStatistics>) {
        if self.options.describe_usage_slot.is_none() {
            return;
        }
        for target in by_sites_desc(sites) {
            let statistics = sites.get(&target).unwrap();
            if self.known.contains_key(&target)
                || statistics.sites < 4
                || statistics.result_read * 2 < statistics.sites
            {
                continue;
            }
            // 不返回的抛出 helper 也传 (对象, klass)：看体是否以调用收尾，绝不能当 IsInst。
            let body = self.trace(target);
            if body.ends_after_call() {
                continue;
            }
            let class_in_x1 = statistics.count(1, ArgumentKind::ClassValue);
            let foreign_in_x1 = statistics.count(1, ArgumentKind::SlotAddress)
                + statistics.count(1, ArgumentKind::Immediate)
                + statistics.count(1, ArgumentKind::MethodValue)
                + statistics.count(1, ArgumentKind::OtherUsageValue);
            let foreign_in_x0 = statistics.count(0, ArgumentKind::SlotAddress)
                + statistics.count(0, ArgumentKind::Immediate)
                + statistics.count(0, ArgumentKind::MethodValue)
                + statistics.count(0, ArgumentKind::ClassValue);
            if statistics.sites >= 20
                && class_in_x1 * 5 >= statistics.sites
                && foreign_in_x1 * 100 < statistics.sites
                && foreign_in_x0 * 50 < statistics.sites
                && statistics.count(2, ArgumentKind::Immediate) * 10 < statistics.sites
            {
                // 同一协议的两种 helper：IsInst 失败返回 null；Castclass 失败调已绑好的抛出 helper。
                let throws = self.body_call_targets(target).iter().any(|callee| {
                    self.known
                        .get(callee)
                        .is_some_and(|known| known.operation == RuntimeOperation::Throw)
                });
                let operation = if throws {
                    RuntimeOperation::CastClass
                } else {
                    RuntimeOperation::IsInst
                };
                self.bind(
                    target,
                    helper_identity(
                        operation,
                        if throws { "Castclass" } else { "Object::IsInst" },
                        HelperOperationMap::default_effects(operation),
                        Some(2),
                        None,
                        vec![0, 1],
                        None,
                    ),
                    "helper.call-protocol",
                    format!(
                        "0x{target:X}：{class_in_x1}/{} 个调用点 x1 传 TypeInfo 槽里的 klass、x0 传对象，返回值被判读{}",
                        statistics.sites,
                        if throws { "；体里调抛出 helper，失败即抛" } else { "" }
                    ),
                    false,
                );
                continue;
            }
            if let Some((object_register, class_register, slot_register)) =
                Self::try_interface_invoke_protocol(statistics)
            {
                // 同一协议的两种 helper：查询（ret 交回）与 invoker（br/blr 经方法指针过去）。
                let invokes = self.body_has_indirect_branch(target);
                self.bind(
                    target,
                    helper_identity(
                        RuntimeOperation::Interface,
                        if invokes {
                            HelperWrapperBinder::INTERFACE_INVOKER_NAME
                        } else {
                            "Class::GetInterfaceInvokeDataFromVTable"
                        },
                        HelperOperationMap::default_effects(RuntimeOperation::Interface),
                        Some(3),
                        None,
                        if invokes {
                            vec![object_register, class_register, slot_register, -1, -1, -1, -1, -1]
                        } else {
                            vec![object_register, class_register, slot_register]
                        },
                        None,
                    ),
                    "helper.call-protocol",
                    format!(
                        "0x{target:X}：{} 个调用点传 (对象 x{object_register}, 接口 klass x{class_register}, 槽号 x{slot_register})，返回值被读{}",
                        statistics.sites,
                        if invokes {
                            "；体里经寄存器跳到方法，是 invoker"
                        } else {
                            "；体里没有经寄存器的跳转，是查询"
                        }
                    ),
                    false,
                );
            }
        }
        let roots = self.known_keys();
        self.propagate(&roots);
    }

    /// C# `ClassifyOutlinedValueOperators`（1287–1316）。
    fn classify_outlined_value_operators(&mut self, sites: &IndexMap<u64, SiteStatistics>) {
        let mut targets: Vec<u64> = Vec::new();
        let mut seen: HashSet<u64> = HashSet::new();
        for target in sites
            .keys()
            .copied()
            .chain(self.boundaries.boundaries().iter().map(|b| b.start_address))
        {
            if seen.insert(target) {
                targets.push(target);
            }
        }
        for target in targets {
            if self.known.contains_key(&target)
                || !HelperWrapperBinder::is_executable(self.image, target)
            {
                continue;
            }
            let end = self.function_ends.get(&target).copied();
            if !OutlinedFloatAggregateMultiply::try_match(self.image, target, end) {
                continue;
            }
            self.bind(
                target,
                helper_identity(
                    RuntimeOperation::FloatAggregateMultiply,
                    "outlined.float4x4_multiply",
                    HelperOperationMap::default_effects(RuntimeOperation::FloatAggregateMultiply),
                    Some(2),
                    Some(TypeKey::new(
                        "UnityEngine.CoreModule.dll",
                        "UnityEngine",
                        "Matrix4x4",
                    )),
                    vec![0, 1],
                    None,
                ),
                "helper.outlined-float4x4",
                format!("0x{target:X}：从 x0/x1 各读 64 字节、向 x8 写 64 字节的 4s 乘加叶子"),
                false,
            );
        }
    }

    /// 整段函数体（按 .eh_frame 边界，没有边界时最多 64 条）的末尾（C# 1319–1337 等处共用）。
    fn body_end(&self, entry: u64) -> u64 {
        self.function_ends
            .get(&entry)
            .copied()
            .unwrap_or_else(|| entry.wrapping_add(64 * 4))
    }

    /// C# `BodyHasIndirectBranch`（1319–1337）。
    fn body_has_indirect_branch(&self, entry: u64) -> bool {
        let end = self.body_end(entry);
        if self.image.machine == ElfMachine::Arm {
            return Self::arm32_body_has_indirect_branch(self.image, entry, end);
        }
        let mut address = entry;
        while address.checked_add(4).is_some_and(|next| next <= end) {
            let Some(word) = self.image.try_read_uint32(address) else {
                return false;
            };
            // BR Xn / BLR Xn。
            if matches!(word & 0xFFFF_FC1F, 0xD61F_0000 | 0xD63F_0000) {
                return true;
            }
            address = address.wrapping_add(4);
        }
        false
    }

    /// AArch32 版 `BodyHasIndirectBranch`：`bx`/`blx` 非 lr 寄存器与 `ldr pc, [...]`。
    fn arm32_body_has_indirect_branch(image: &ElfImage, entry: u64, end: u64) -> bool {
        let size = end.saturating_sub(entry);
        if size < 4 || size > 64 * 1024 {
            return false;
        }
        let bytes = HelperWrapperBinder::read_arm32_bytes(image, entry, size);
        let decoded = ExarmoArm32Decoder::arm().decode(&bytes, entry, 512);
        for instruction in decoded.instructions.iter() {
            let mnemonic = instruction.mnemonic.as_str();
            if (mnemonic == "bx" || mnemonic == "blx")
                && instruction.branch_target.is_none()
                && instruction
                    .operands
                    .first()
                    .and_then(arm32_core_register)
                    .is_some_and(|register| register != 14)
            {
                return true;
            }
            if mnemonic == "ldr"
                && instruction
                    .operands
                    .iter()
                    .any(arm32_operand_is_pc)
            {
                return true;
            }
        }
        false
    }

    /// C# `BodyCallTargets`（1343–1368）：整段函数体里所有 `bl` / 尾跳 `b` 的体外目标。
    fn body_call_targets(&self, entry: u64) -> Vec<u64> {
        let end = self.body_end(entry);
        if self.image.machine == ElfMachine::Arm {
            let mut targets: Vec<u64> = Vec::new();
            let size = end.saturating_sub(entry);
            if size < 4 || size > 64 * 1024 {
                return targets;
            }
            let bytes = HelperWrapperBinder::read_arm32_bytes(self.image, entry, size);
            let decoded = ExarmoArm32Decoder::arm().decode(&bytes, entry, 512);
            for instruction in decoded.instructions.iter() {
                if matches!(instruction.mnemonic.as_str(), "b" | "bl" | "blx")
                    && let Some(target) = instruction.branch_target
                    && (target < entry || target >= end)
                {
                    targets.push(target);
                }
            }
            return targets;
        }
        let mut targets: Vec<u64> = Vec::new();
        let mut address = entry;
        while address.checked_add(4).is_some_and(|next| next <= end) {
            let Some(word) = self.image.try_read_uint32(address) else {
                break;
            };
            if word & 0x7C00_0000 == 0x1400_0000 {
                let mut imm26 = (word & 0x3FF_FFFF) as i64;
                if imm26 & (1 << 25) != 0 {
                    imm26 |= 0xFFFF_FFFF_FC00_0000u64 as i64;
                }
                let target = address.wrapping_add((imm26 * 4) as u64);
                if target < entry || target >= end {
                    targets.push(target);
                }
            }
            address = address.wrapping_add(4);
        }
        targets
    }

    /// C# `BodyStringReferences`（1374–1427）：`adrp`+`add` 取到的可打印常量串（≤64 字节）。
    fn body_string_references(&self, entry: u64) -> Vec<String> {
        let end = self.body_end(entry);
        let mut pages: [Option<u64>; 32] = [None; 32];
        let mut texts: Vec<String> = Vec::new();
        let mut address = entry;
        while address.checked_add(4).is_some_and(|next| next <= end) {
            let Some(word) = self.image.try_read_uint32(address) else {
                break;
            };
            if word & 0x9F00_0000 == 0x9000_0000 {
                let immlo = ((word >> 29) & 3) as i64;
                let immhi = ((word >> 5) & 0x7_FFFF) as i64;
                let mut imm = (immhi << 2) | immlo;
                if imm & (1 << 20) != 0 {
                    imm |= -1i64 << 21;
                }
                pages[(word & 0x1F) as usize] =
                    Some((address & !0xFFF).wrapping_add((imm << 12) as u64));
                address = address.wrapping_add(4);
                continue;
            }
            if word & 0xFF80_0000 == 0x9100_0000 {
                let rd = (word & 0x1F) as usize;
                let rn = ((word >> 5) & 0x1F) as usize;
                let mut imm12 = ((word >> 10) & 0xFFF) as u64;
                if (word >> 22) & 1 != 0 {
                    imm12 <<= 12;
                }
                if let Some(page) = pages[rn] {
                    let candidate = page.wrapping_add(imm12);
                    if rd == rn {
                        pages[rd] = None;
                    }
                    if let Some(text) = self.image.try_read_cstring(candidate, 64)
                        && !text.is_empty()
                        && text.chars().all(|c| (' '..='~').contains(&c))
                    {
                        texts.push(text);
                    }
                }
                address = address.wrapping_add(4);
                continue;
            }
            // 别的写目标寄存器的指令不追踪（保守不清，误取的地址读不出可打印串就被丢掉）。
            address = address.wrapping_add(4);
        }
        texts
    }

    /// C# `IsLibunwindResume`（1434–1435）。
    fn is_libunwind_resume(&self, entry: u64) -> bool {
        self.body_string_references(entry)
            .iter()
            .any(|text| text == "_Unwind_Resume")
    }

    /// C# `TryObjectUnboxLeafBody`（Classifiers.cs 1200–1232）：无导出锚点的
    /// `Object::Unbox(obj)` 2 指令纯叶子体（`[可选 bti c]; add x0, x0, #sizeof(Il2CppObject); ret`），
    /// 对象头大小按指针宽（`PointerSize * 2`）而非写死 0x10。
    fn try_object_unbox_leaf_body(&self, entry: u64) -> Option<u64> {
        let header_size = i64::from(self.image.pointer_size()) * 2;
        if header_size <= 0 || header_size > 0xFFF {
            return None;
        }
        let mut pc = entry;
        let mut w0 = self.image.try_read_uint32(pc)?;
        if w0 == 0xD503_245F {
            pc = pc.wrapping_add(4);
            w0 = self.image.try_read_uint32(pc)?;
        }
        // add x0, x0, #headerSize (sf=1, op=0, S=0, sh=0, Rn=0, Rd=0)
        if w0 & 0xFFC0_03FF != 0x9100_0000 || i64::from((w0 >> 10) & 0xFFF) != header_size {
            return None;
        }
        let w1 = self.image.try_read_uint32(pc.wrapping_add(4))?;
        (w1 == 0xD65F_03C0).then_some(header_size as u64)
    }

    /// C# `TryGetExecutingAssemblyBody`（1443–1512）。
    fn try_get_executing_assembly_body(&self, entry: u64) -> bool {
        let mut words = [0u32; 4];
        for (i, slot) in words.iter_mut().enumerate() {
            let Some(word) = self
                .image
                .try_read_uint32(entry.wrapping_add((i * 4) as u64))
            else {
                return false;
            };
            *slot = word;
        }
        // 1) ldr xA, [x0, #0x18 | #0x20]
        if words[0] & 0xFFC0_0000 != 0xF940_0000 {
            return false;
        }
        let rn0 = ((words[0] >> 5) & 31) as i32;
        let rt0 = (words[0] & 31) as i32;
        let off0 = ((words[0] >> 10) & 0xFFF) << 3;
        if rn0 != 0 || rt0 == 31 || (off0 != 0x18 && off0 != 0x20) {
            return false;
        }
        // 2) ldr xB, [xA, #0]
        if words[1] & 0xFFC0_0000 != 0xF940_0000 {
            return false;
        }
        let rn1 = ((words[1] >> 5) & 31) as i32;
        let rt1 = (words[1] & 31) as i32;
        let off1 = ((words[1] >> 10) & 0xFFF) << 3;
        if rn1 != rt0 || rt1 == 31 || off1 != 0 {
            return false;
        }
        // 3) ldr x0, [xB, #0x10]
        if words[2] & 0xFFC0_0000 != 0xF940_0000 {
            return false;
        }
        let rn2 = ((words[2] >> 5) & 31) as i32;
        let rt2 = (words[2] & 31) as i32;
        let off2 = ((words[2] >> 10) & 0xFFF) << 3;
        if rn2 != rt1 || rt2 != 0 || off2 != 0x10 {
            return false;
        }
        // 4) b target
        if words[3] & 0xFC00_0000 != 0x1400_0000 {
            return false;
        }
        let mut imm26 = (words[3] & 0x03FF_FFFF) as i64;
        if imm26 & (1 << 25) != 0 {
            imm26 |= !((1i64 << 26) - 1);
        }
        let target = entry.wrapping_add(12).wrapping_add((imm26 << 2) as u64);
        target != entry
            && self
                .known
                .get(&target)
                .is_none_or(|known| known.operation == RuntimeOperation::GetExecutingAssembly)
    }

    /// C# `TryAtomicExchangeBody`（1520–1670）：原子独占读写对或 LSE cas/swp 叶子。
    fn try_atomic_exchange_body(&self, entry: u64) -> Option<RuntimeOperation> {
        let cap = entry.wrapping_add(32 * 4);
        let end = self
            .function_ends
            .get(&entry)
            .copied()
            .map(|known| known.min(cap))
            .unwrap_or(cap);
        let mut saw_ret = false;
        let mut bl_count = 0;
        let mut saw_load_ex_x0 = false;
        let mut saw_store_ex_x0_with_x1 = false;
        let mut saw_compare_with_x2 = false;
        let mut saw_lse_cas_x0 = false;
        let mut saw_lse_swp_x0 = false;
        let mut loaded_reg: i32 = -1;
        let mut x1_reg: i32 = 1;
        let mut x2_reg: i32 = 2;
        let mut address = entry;
        while address.checked_add(4).is_some_and(|next| next <= end) {
            let Some(word) = self.image.try_read_uint32(address) else {
                return None;
            };
            if word == 0xD65F_03C0 {
                saw_ret = true;
                break;
            }
            if word & 0x7FE0_FFE0 == 0x2A00_03E0 {
                let rd = (word & 31) as i32;
                let rm = ((word >> 16) & 31) as i32;
                if rm == x1_reg && rd != 31 {
                    x1_reg = rd;
                }
                if rm == x2_reg && rd != 31 {
                    x2_reg = rd;
                }
                address = address.wrapping_add(4);
                continue;
            }
            if word & 0xFC00_0000 == 0x9400_0000 {
                bl_count += 1;
                if bl_count > 1 {
                    return None;
                }
                address = address.wrapping_add(4);
                continue;
            }
            if matches!(word & 0xFFFF_FC1F, 0xD63F_0000 | 0xD61F_0000) {
                return None;
            }
            // 原子指令前若先读 [x1] / [x2]（实参约定不同），不绑。
            if !saw_load_ex_x0
                && !saw_lse_cas_x0
                && !saw_lse_swp_x0
                && word & 0xBFC0_0000 == 0xB940_0000
            {
                let rn = ((word >> 5) & 31) as i32;
                if rn == 1 || rn == 2 {
                    return None;
                }
            }
            if word & 0xBFFF_7C00 == 0x885F_7C00 {
                let rn = ((word >> 5) & 31) as i32;
                if rn == 0 {
                    saw_load_ex_x0 = true;
                    loaded_reg = (word & 31) as i32;
                }
                address = address.wrapping_add(4);
                continue;
            }
            if word & 0xBFE0_7C00 == 0x8800_7C00 {
                let rn = ((word >> 5) & 31) as i32;
                let rt = (word & 31) as i32;
                if rn == 0 && (rt == 1 || rt == x1_reg) {
                    saw_store_ex_x0_with_x1 = true;
                }
                address = address.wrapping_add(4);
                continue;
            }
            if saw_load_ex_x0 && word & 0x7FE0_FC1F == 0x6B00_001F {
                let rn = ((word >> 5) & 31) as i32;
                let rm = ((word >> 16) & 31) as i32;
                if (rn == loaded_reg && (rm == 2 || rm == x2_reg))
                    || (rm == loaded_reg && (rn == 2 || rn == x2_reg))
                {
                    saw_compare_with_x2 = true;
                }
                address = address.wrapping_add(4);
                continue;
            }
            if word & 0xBF20_7C00 == 0x88A0_7C00 {
                let rn = ((word >> 5) & 31) as i32;
                let rt = (word & 31) as i32;
                if rn == 0 && (rt == 1 || rt == x1_reg) {
                    saw_lse_cas_x0 = true;
                }
                address = address.wrapping_add(4);
                continue;
            }
            if word & 0xBF20_FC00 == 0xB820_8000 {
                let rn = ((word >> 5) & 31) as i32;
                let rs = ((word >> 16) & 31) as i32;
                if rn == 0 && (rs == 1 || rs == x1_reg) {
                    saw_lse_swp_x0 = true;
                }
            }
            address = address.wrapping_add(4);
        }
        if !saw_ret {
            return None;
        }
        if saw_lse_cas_x0 || (saw_load_ex_x0 && saw_store_ex_x0_with_x1 && saw_compare_with_x2) {
            return Some(RuntimeOperation::CompareExchange);
        }
        if saw_lse_swp_x0 || (saw_load_ex_x0 && saw_store_ex_x0_with_x1 && !saw_compare_with_x2) {
            return Some(RuntimeOperation::Exchange);
        }
        None
    }

    /// C# `TryInterfaceSearchBody`（1677–1743）。
    fn try_interface_search_body(&self, entry: u64) -> Option<(i32, i32, i32)> {
        const NOT_ARGUMENT: i32 = -1;
        let mut object_register = -1;
        let mut class_register = -1;
        let mut slot_register = -1;
        let mut origin = [NOT_ARGUMENT; 32];
        for register in 0..8 {
            origin[register] = register as i32;
        }
        let mut klass = -1;
        let mut saw_count = false;
        let mut saw_indirect_call = false;
        let cap = entry.wrapping_add(64 * 4);
        let end = self
            .function_ends
            .get(&entry)
            .copied()
            .map(|known| known.min(cap))
            .unwrap_or(cap);
        let mut address = entry;
        while address.checked_add(4).is_some_and(|next| next <= end) {
            let Some(word) = self.image.try_read_uint32(address) else {
                return None;
            };
            let first = (word & 31) as i32;
            let second = ((word >> 5) & 31) as i32;
            let third = ((word >> 16) & 31) as i32;
            let distinct = object_register != class_register
                && object_register != slot_register
                && class_register != slot_register;
            if matches!(word & 0xFFE0_FFE0, 0xAA00_03E0 | 0x2A00_03E0) {
                origin[first as usize] = origin[third as usize];
            } else if word & 0xFFFF_FC00 == 0xF940_0000
                && klass < 0
                && origin[second as usize] != NOT_ARGUMENT
            {
                object_register = origin[second as usize];
                klass = first;
                origin[first as usize] = NOT_ARGUMENT;
            } else if word & 0xFFC0_0000 == 0x7940_0000 && second == klass {
                saw_count = true;
                origin[first as usize] = NOT_ARGUMENT;
            } else if word & 0xFFE0_FC1F == 0xEB00_001F && saw_count && class_register < 0 {
                class_register = if origin[third as usize] != NOT_ARGUMENT {
                    origin[third as usize]
                } else {
                    origin[second as usize]
                };
            } else if word & 0xFFE0_FC00 == 0x0B20_2000
                && class_register >= 0
                && origin[third as usize] != NOT_ARGUMENT
            {
                slot_register = origin[third as usize];
            } else if word & 0xFFFF_FC1F == 0xD61F_0000 && slot_register >= 0 {
                return distinct.then_some((object_register, class_register, slot_register));
            } else if word & 0xFFFF_FC1F == 0xD63F_0000 && slot_register >= 0 {
                saw_indirect_call = true;
            } else if word == 0xD65F_03C0 {
                return (saw_indirect_call && distinct).then_some((
                    object_register,
                    class_register,
                    slot_register,
                ));
            }
            address = address.wrapping_add(4);
        }
        None
    }

    /// C# `TryInterfaceInvokeProtocol`（1749–1770）。
    fn try_interface_invoke_protocol(statistics: &SiteStatistics) -> Option<(i32, i32, i32)> {
        let mut object_register = -1;
        let mut class_register = -1;
        let mut slot_register = -1;
        for register in 0..3 {
            if (statistics.count(register, ArgumentKind::Immediate)
                + statistics.count(register, ArgumentKind::Zero))
                * 10
                >= statistics.sites * 9
            {
                slot_register = register as i32;
            } else if statistics.count(register, ArgumentKind::ClassValue) * 2 >= statistics.sites
                && (statistics.count(register, ArgumentKind::SlotAddress)
                    + statistics.count(register, ArgumentKind::MethodValue))
                    * 100
                    < statistics.sites
            {
                class_register = register as i32;
            } else if statistics.mostly(register, ArgumentKind::Other) {
                object_register = register as i32;
            }
        }
        if statistics.sites >= 20
            && object_register >= 0
            && class_register >= 0
            && slot_register >= 0
        {
            Some((object_register, class_register, slot_register))
        } else {
            None
        }
    }

    // ------------------------------------------------------------------ 3. 收敛

    /// C# `Close`（1774–1833）。
    fn close(&mut self, candidates: impl Iterator<Item = u64>) {
        let mut pending: IndexSet<u64> = candidates.filter(|a| self.is_bindable(*a)).collect();
        for _round in 0..HelperWrapperBinder::MAXIMUM_ROUNDS {
            if pending.is_empty() {
                break;
            }
            let mut progressed = false;
            let mut exception_factory_votes: HashMap<u64, i32> = HashMap::new();
            for candidate in pending.iter().copied().collect::<Vec<_>>() {
                if let Some(guarded) = (self.image.machine == ElfMachine::AArch64)
                    .then(|| {
                        self.classify_null_check(candidate)
                            .or_else(|| self.classify_outlined_class_init(candidate))
                            .or_else(|| self.classify_outlined_unbox(candidate))
                    })
                    .flatten()
                {
                    self.bind(
                        candidate,
                        guarded.identity,
                        guarded.rule,
                        guarded.detail,
                        false,
                    );
                    pending.shift_remove(&candidate);
                    progressed = true;
                    continue;
                }
                let trace = self.throw_aware_trace(candidate);
                match self.classify(&trace) {
                    None => {
                        self.vote_exception_factory(&trace, &mut exception_factory_votes);
                        // 体里调到的目标本身还没名字：也放进待办，下一轮可能就有了。
                        for call in trace.calls.iter() {
                            if self.is_bindable(call.target) && pending.insert(call.target) {
                                progressed = true;
                            }
                        }
                    }
                    Some(classified) => {
                        self.bind(
                            candidate,
                            classified.identity,
                            classified.rule,
                            classified.detail,
                            false,
                        );
                        pending.shift_remove(&candidate);
                        progressed = true;
                    }
                }
            }
            // 导出的 il2cpp_exception_from_name_msg 走 const char* 重载；GetXxxException 一族调内部 StringView 重载。
            // 只有异常构造会传 ("System", "…Exception") 这对常量串：至少两个小函数这样调同一个目标，它就是 Exception::FromNameMsg。
            for (&factory, &votes) in exception_factory_votes.iter().collect::<Vec<_>>() {
                if votes >= 2 && self.is_bindable(factory) {
                    self.bind(
                        factory,
                        helper_identity(
                            RuntimeOperation::ExceptionNew,
                            "Exception::FromNameMsg",
                            HelperOperationMap::default_effects(RuntimeOperation::ExceptionNew),
                            None,
                            None,
                            vec![0, 1, 2, 3],
                            None,
                        ),
                        "helper.exception-factory",
                        format!(
                            "0x{factory:X}：{votes} 个小函数传 (\"System\", \"…Exception\") 常量串对调它"
                        ),
                        false,
                    );
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    /// C# `VoteExceptionFactory`（1835–1858）。
    fn vote_exception_factory(&self, trace: &HelperBodyTrace, votes: &mut HashMap<u64, i32>) {
        if trace.calls.is_empty() || (trace.tail_target.is_none() && !trace.returns) {
            return;
        }
        let last = &trace.calls[trace.calls.len() - 1];
        if self.known.contains_key(&last.target) || last.arguments.len() < 3 {
            return;
        }
        let (
            HelperBodyTraceSource::Address(ns_address),
            HelperBodyTraceSource::Address(name_address),
        ) = (&last.arguments[1], &last.arguments[2])
        else {
            return;
        };
        let (Some(ns), Some(name)) = (
            self.image.try_read_cstring(*ns_address, 64),
            self.image.try_read_cstring(*name_address, 128),
        ) else {
            return;
        };
        if ns.is_empty()
            || name.is_empty()
            || !ns.starts_with("System")
            || !name.ends_with("Exception")
        {
            return;
        }
        *votes.entry(last.target).or_insert(0) += 1;
    }

    /// C# `ClassifyNullCheck`（1867–1898）。
    fn classify_null_check(&self, entry: u64) -> Option<Classified> {
        const COMPARE_AND_BRANCH_ZERO_X0: u32 = 0xB400_0000;
        let first = self.image.try_read_uint32(entry)?;
        if first & 0xFF00_001F != COMPARE_AND_BRANCH_ZERO_X0 {
            return None;
        }
        let second = self.image.try_read_uint32(entry.wrapping_add(4))?;
        if second != 0xD65F_03C0 {
            return None;
        }
        let displacement = (((first >> 5) & 0x7_FFFF) as i32) << 13 >> 11;
        let slow = entry.wrapping_add(displacement as i64 as u64);
        let trace = HelperBodyTrace::read(
            self.image,
            slow,
            self.function_ends.get(&entry).copied(),
            24,
            None,
        );
        if trace.calls.is_empty() {
            return None;
        }
        let thrower = self.known.get(&trace.calls[0].target)?;
        if thrower.operation != RuntimeOperation::Throw {
            return None;
        }
        let managed = thrower.managed_type.as_ref()?;
        if !(managed.namespace.as_ref() == "System"
            && managed.name.as_ref() == "NullReferenceException")
        {
            return None;
        }
        Some(Classified {
            identity: helper_identity(
                RuntimeOperation::NullCheck,
                "NullCheck",
                HelperOperationMap::default_effects(RuntimeOperation::NullCheck),
                Some(1),
                None,
                vec![0],
                None,
            ),
            rule: "helper.null-check",
            detail: format!("0x{entry:X}：cbz x0 → ret，否则 {}", thrower.display_name()),
        })
    }

    /// C# `ClassifyOutlinedClassInit`（1905–1945）。
    fn classify_outlined_class_init(&self, entry: u64) -> Option<Classified> {
        const RETURN: u32 = 0xD65F_03C0;
        let load = self.image.try_read_uint32(entry)?;
        if load & 0xFFC0_03E0 != 0xB940_0000 {
            return None;
        }
        let test = self.image.try_read_uint32(entry.wrapping_add(4))?;
        if test & 0x7F00_0000 != 0x3400_0000 || test >> 31 != 0 || test & 0x1F != load & 0x1F {
            return None;
        }
        let imm = (((test >> 5) & 0x7_FFFF) as i32) << 13 >> 13;
        let branch = entry.wrapping_add(4).wrapping_add((imm as i64 * 4) as u64);
        let (return_at, slow_at) = if test & 0x0100_0000 != 0 {
            (branch, entry.wrapping_add(8)) // cbnz wA, R; b 慢路径
        } else {
            (entry.wrapping_add(8), branch) // cbz wA, S; ret; S: b 慢路径
        };
        if self.image.try_read_uint32(return_at) != Some(RETURN) {
            return None;
        }
        let jump = self.image.try_read_uint32(slow_at)?;
        if jump & 0xFC00_0000 != 0x1400_0000 {
            return None;
        }
        let slow_imm = (((jump & 0x3FF_FFFF) as i32) << 6 >> 6) as i64;
        let slow = slow_at.wrapping_add((slow_imm * 4) as u64);
        let init = self.known.get(&slow)?;
        if init.operation != RuntimeOperation::ClassInit {
            return None;
        }
        Some(Classified {
            identity: helper_identity(
                RuntimeOperation::ClassInit,
                init.display_name(),
                HelperOperationMap::default_effects(RuntimeOperation::ClassInit),
                Some(1),
                None,
                vec![0],
                None,
            ),
            rule: "helper.outlined-class-init",
            detail: format!(
                "0x{entry:X}：[x0 + {}] 非零即返回，否则尾调 0x{slow:X}（{}）",
                ((load >> 10) & 0xFFF) * 4,
                init.display_name()
            ),
        })
    }

    /// C# `ClassifyOutlinedUnbox`（1953–2066）。
    fn classify_outlined_unbox(&self, entry: u64) -> Option<Classified> {
        const INSTANCE: &str = "obj";
        const KLASS: &str = "klass";
        const INSTANCE_KLASS: &str = "obj.klass";
        const OPAQUE: &str = "?";
        let end = self
            .function_ends
            .get(&entry)
            .copied()
            .unwrap_or_else(|| entry.wrapping_add(0x60));
        let mut registers: Vec<String> = vec![OPAQUE.to_string(); 32];
        registers[0] = INSTANCE.to_string();
        registers[1] = KLASS.to_string();
        let mut null_path: Option<u64> = None;
        let mut fail_path: Option<u64> = None;
        let mut compared: Option<String> = None;

        let throws = |path: u64, exception: &str| -> bool {
            let thrown = HelperBodyTrace::read(self.image, path, Some(end), 24, None);
            !thrown.calls.is_empty()
                && self
                    .known
                    .get(&thrown.calls[0].target)
                    .is_some_and(|thrower| {
                        thrower.operation == RuntimeOperation::Throw
                            && thrower.managed_type.as_ref().is_some_and(|managed| {
                                managed.namespace.as_ref() == "System"
                                    && managed.name.as_ref() == exception
                            })
                    })
        };

        let mut address = entry;
        while address < end {
            let Some(instruction) = self.image.try_read_uint32(address) else {
                return None;
            };
            // str x30 / stp / mov x29, sp / paciasp；ldr x30 / ldp / autiasp
            if matches!(
                instruction,
                0xF81F_0FFE
                    | 0xA9BF_7BFD
                    | 0x9100_03FD
                    | 0xD503_233F
                    | 0xF841_07FE
                    | 0xA8C1_7BFD
                    | 0xD503_23BF
            ) {
                address = address.wrapping_add(4);
                continue;
            }
            if instruction & 0xFF00_0000 == 0xB400_0000 {
                // cbz xt, N：对象为空就去抛空引用。
                if null_path.is_some()
                    || compared.is_some()
                    || registers[(instruction & 0x1F) as usize] != INSTANCE
                {
                    return None;
                }
                let disp = (((instruction >> 5) & 0x7_FFFF) as i32) << 13 >> 11;
                null_path = Some(address.wrapping_add(disp as i64 as u64));
                address = address.wrapping_add(4);
                continue;
            }
            if instruction & 0xFFC0_0000 == 0xF940_0000 {
                // ldr xt, [xn, #imm]：对象头第一格是 klass，两个 klass 里各取同一格。
                let source = registers[((instruction >> 5) & 0x1F) as usize].clone();
                let offset = ((instruction >> 10) & 0xFFF) * 8;
                registers[(instruction & 0x1F) as usize] = if source == INSTANCE && offset == 0 {
                    INSTANCE_KLASS.to_string()
                } else if matches!(source.as_str(), INSTANCE_KLASS | KLASS) && offset > 0 {
                    format!("{source}@{offset}")
                } else {
                    OPAQUE.to_string()
                };
                address = address.wrapping_add(4);
                continue;
            }
            if instruction & 0xFFE0_FC1F == 0xEB00_001F {
                // cmp xn, xm（subs xzr, xn, xm）
                let left = registers[((instruction >> 5) & 0x1F) as usize].clone();
                let right = registers[((instruction >> 16) & 0x1F) as usize].clone();
                if null_path.is_none()
                    || compared.is_some()
                    || same_slot_of_both_classes(&left, &right).is_none()
                {
                    return None;
                }
                compared = same_slot_of_both_classes(&left, &right);
                address = address.wrapping_add(4);
                continue;
            }
            if instruction & 0xFF00_001F == 0x5400_0001 {
                // b.ne F：不等去抛无效转换，相等顺下去。
                if compared.is_none() || fail_path.is_some() {
                    return None;
                }
                let disp = (((instruction >> 5) & 0x7_FFFF) as i32) << 13 >> 11;
                fail_path = Some(address.wrapping_add(disp as i64 as u64));
                address = address.wrapping_add(4);
                continue;
            }
            if instruction & 0xFC00_0000 == 0x1400_0000
                && fail_path.is_some()
                && registers[0] == INSTANCE
            {
                // b Object::Unbox：x0 还是对象。
                let disp = (((instruction & 0x3FF_FFFF) as i32) << 6 >> 4) as i64;
                let target = address.wrapping_add(disp as u64);
                let Some(unbox) = self.known.get(&target) else {
                    return None;
                };
                if unbox.operation != RuntimeOperation::Unbox
                    || !throws(null_path.unwrap(), "NullReferenceException")
                    || !throws(fail_path.unwrap(), "InvalidCastException")
                {
                    return None;
                }
                return Some(Classified {
                    identity: helper_identity(
                        RuntimeOperation::Unbox,
                        "UnBox",
                        HelperOperationMap::default_effects(RuntimeOperation::Unbox),
                        Some(2),
                        None,
                        vec![0, 1],
                        None,
                    ),
                    rule: "helper.outlined-unbox",
                    detail: format!(
                        "0x{entry:X}：cbz x0 → 抛空引用；obj->klass 与 klass 的 [{}] 不等 → 抛无效转换；否则尾跳 {}",
                        compared.unwrap(),
                        unbox.display_name()
                    ),
                });
            }
            return None;
        }
        None
    }

    /// C# `ClassifyArrayStoreCheck`（2075–2200）。
    fn classify_array_store_check(&self, entry: u64) -> Option<Classified> {
        const VALUE: &str = "value";
        const KLASS: &str = "klass";
        const ELEMENT: &str = "element";
        const OPAQUE: &str = "?";
        let traced_text = format!("0x{entry:X}");
        let traced = crate::cached_env!("IL2CPP_TRACE_HELPER_SITES")
            == Some(traced_text.as_str());
        let reject = |step: &str| -> Option<Classified> {
            if traced {
                eprintln!("[helper-check] 0x{entry:X} array-store-check unrecognized (step {step})");
            }
            None
        };
        let end = self
            .function_ends
            .get(&entry)
            .copied()
            .unwrap_or_else(|| entry.wrapping_add(0x80));
        let mut registers: Vec<String> = vec![OPAQUE.to_string(); 32];
        registers[0] = "array".to_string();
        registers[1] = VALUE.to_string();
        let mut skip: Option<u64> = None;
        let mut fail: Option<u64> = None;
        let mut checked_instance = false;

        // 从这里起直线走到 ret：不调别的、不写内存（恢复寄存器的读不算）。
        let returns_quietly = |from: u64| -> bool {
            let path = HelperBodyTrace::read(
                self.image,
                from,
                self.function_ends.get(&entry).copied(),
                24,
                None,
            );
            path.returns
                && path.calls.is_empty()
                && !path.opaque
                && !path.stores_through_first_argument
        };

        let mut address = entry;
        while address < end && fail.is_none() {
            let Some(instruction) = self.image.try_read_uint32(address) else {
                return reject("1");
            };
            if matches!(
                instruction,
                0xF81F_0FFE | 0xA9BF_7BFD | 0x9100_03FD | 0xD503_233F
            ) {
                address = address.wrapping_add(4);
                continue;
            }
            if instruction & 0xFF00_0000 == 0xB400_0000 {
                // cbz xt, label：先是「值为空就跳过」，查过 IsInst 之后是「结果为空就失败」。
                let register = (instruction & 0x1F) as usize;
                let disp = (((instruction >> 5) & 0x7_FFFF) as i32) << 13 >> 11;
                let target = address.wrapping_add(disp as i64 as u64);
                if !checked_instance && skip.is_none() && registers[register] == VALUE {
                    skip = Some(target);
                    address = address.wrapping_add(4);
                    continue;
                }
                if checked_instance && register == 0 {
                    fail = Some(target);
                    if !returns_quietly(address.wrapping_add(4)) {
                        return reject("2");
                    }
                    address = address.wrapping_add(4);
                    continue;
                }
                return reject("3");
            }
            if instruction & 0xFFC0_0000 == 0xF940_0000 {
                // ldr xt, [xn, #imm]：对象头第一格是 klass，klass 里再取一格。
                let target_reg = (instruction & 0x1F) as usize;
                let source = registers[((instruction >> 5) & 0x1F) as usize].clone();
                let offset = ((instruction >> 10) & 0xFFF) * 8;
                registers[target_reg] = if source == "array" && offset == 0 {
                    KLASS.to_string()
                } else if source == KLASS {
                    ELEMENT.to_string()
                } else {
                    OPAQUE.to_string()
                };
                address = address.wrapping_add(4);
                continue;
            }
            if instruction & 0xFFE0_FFE0 == 0xAA00_03E0 {
                // mov xd, xm
                let source = registers[((instruction >> 16) & 0x1F) as usize].clone();
                registers[(instruction & 0x1F) as usize] = source;
                address = address.wrapping_add(4);
                continue;
            }
            if instruction & 0xFC00_0000 == 0x9400_0000 && skip.is_some() && !checked_instance {
                let disp = (((instruction & 0x3FF_FFFF) as i32) << 6 >> 4) as i64;
                let target = address.wrapping_add(disp as u64);
                let Some(callee) = self.known.get(&target) else {
                    return reject("4");
                };
                if callee.operation != RuntimeOperation::IsInst
                    || registers[0] != VALUE
                    || registers[1] != ELEMENT
                {
                    return reject("4");
                }
                checked_instance = true;
                for slot in registers.iter_mut().take(19) {
                    *slot = OPAQUE.to_string();
                }
                address = address.wrapping_add(4);
                continue;
            }
            return reject("5");
        }
        let (Some(failure), Some(null_value)) = (fail, skip) else {
            return reject("6");
        };
        if !returns_quietly(null_value) {
            return reject("6");
        }
        let thrown = HelperBodyTrace::read(
            self.image,
            failure,
            self.function_ends.get(&entry).copied(),
            24,
            None,
        );
        if thrown.calls.is_empty() {
            return reject("7");
        }
        let Some(thrower) = self.known.get(&thrown.calls[0].target) else {
            return reject("7");
        };
        if !matches!(
            thrower.operation,
            RuntimeOperation::ExceptionNew | RuntimeOperation::Throw
        ) || thrower.managed_type.as_ref().is_none_or(|managed| {
            !(managed.namespace.as_ref() == "System"
                && managed.name.as_ref() == "ArrayTypeMismatchException")
        }) {
            return reject("7");
        }
        Some(Classified {
            identity: helper_identity(
                RuntimeOperation::ArrayStoreCheck,
                "ArrayElementTypeCheck",
                HelperOperationMap::default_effects(RuntimeOperation::ArrayStoreCheck),
                Some(2),
                None,
                vec![0, 1],
                None,
            ),
            rule: "helper.array-store-check",
            detail: format!(
                "0x{entry:X}：cbz x1 → ret；IsInst(x1, [[x0] + k])，失败 {}",
                thrower.display_name()
            ),
        })
    }

    /// C# `ClassifyArrayElementLoad`（2207–2318）。
    fn classify_array_element_load(&self, entry: u64) -> Option<Classified> {
        const RET_INSTRUCTION: u32 = 0xD65F_03C0;
        let limit = self
            .function_ends
            .get(&entry)
            .copied()
            .unwrap_or_else(|| entry.wrapping_add(64));
        let max_end = limit.min(entry.wrapping_add(64));
        // C# `options.RuntimeLayout?.PointerSize ?? image.PointerSize` + `ManagedArrayType.LayoutFor`。
        let pointer_size = self.image.pointer_size();
        let (array_max_length, array_vector): (i64, i64) = if pointer_size == 4 {
            (12, 16)
        } else {
            (24, 32)
        };
        let length_imm12_w = (array_max_length >= 0
            && (array_max_length & 3) == 0
            && array_max_length < 0x4000)
            .then_some((array_max_length >> 2) as u32);
        let length_imm12_x = (array_max_length >= 0
            && (array_max_length & 7) == 0
            && array_max_length < 0x8000)
            .then_some((array_max_length >> 3) as u32);
        let mut length_reg: i32 = -1;
        let mut compared = false;
        let mut fail_target: Option<u64> = None;
        let mut addr_reg: i32 = -1;
        let mut loaded_element = false;
        let mut returned = false;
        let mut address = entry;
        while address.checked_add(4).is_some_and(|next| next <= max_end) {
            let insn = self.image.try_read_uint32(address)?;
            // 序言 / 尾声栈操作（str x30 / ldr x30 / stp/ldp x29, x30 / mov x29, sp）。
            if insn == 0xF81F_0FFE
                || insn == 0xF841_07FE
                || insn & 0xFFC0_7FFF == 0xA980_7BFD
                || insn & 0xFFC0_7FFF == 0xA8C0_7BFD
                || insn == 0x9100_03FD
            {
                address = address.wrapping_add(4);
                continue;
            }
            // 1) ldr wT/xT, [x0, #Il2CppArray::max_length]（允许 32/64 位加载）。
            if length_reg < 0
                && (insn >> 5) & 0x1F == 0
                && ((insn & 0xFFC0_0000 == 0xB940_0000
                    && length_imm12_w == Some((insn >> 10) & 0xFFF))
                    || (insn & 0xFFC0_0000 == 0xF940_0000
                        && length_imm12_x == Some((insn >> 10) & 0xFFF)))
            {
                length_reg = (insn & 0x1F) as i32;
                address = address.wrapping_add(4);
                continue;
            }
            // 2) cmp w1, wT / cmp x1, xT。
            if length_reg >= 0
                && !compared
                && insn & 0x7FE0_FC1F == 0x6B00_001F
                && (insn >> 5) & 0x1F == 1
                && (insn >> 16) & 0x1F == length_reg as u32
            {
                compared = true;
                address = address.wrapping_add(4);
                continue;
            }
            // 3) b.hs fail（cond == 0b0010）。
            if compared && fail_target.is_none() && insn & 0xFF00_001F == 0x5400_0002 {
                let imm19 = (((insn >> 5) as i32) << 13) >> 13;
                fail_target = Some(address.wrapping_add((imm19 as i64 * 4) as u64));
                address = address.wrapping_add(4);
                continue;
            }
            // 4) add xA, x0, x1, lsl #S（shifted）或 add xA, x0, w1, uxtw/sxtw #S（extended）。
            if fail_target.is_some()
                && addr_reg < 0
                && (insn >> 5) & 0x1F == 0
                && (insn >> 16) & 0x1F == 1
                && ((insn & 0xFFE0_0000 == 0x8B00_0000 && (insn >> 10) & 0x3F <= 3)
                    || (insn & 0xFFE0_E000 == 0x8B20_4000 && (insn >> 10) & 0x7 <= 3)
                    || (insn & 0xFFE0_E000 == 0x8B20_C000 && (insn >> 10) & 0x7 <= 3))
            {
                addr_reg = (insn & 0x1F) as i32;
                address = address.wrapping_add(4);
                continue;
            }
            // 5) ldr{b|h|sb|sh|sw|} {w0|x0|s0|d0}, [xA, #kIl2CppSizeOfArray]。
            if addr_reg >= 0
                && !loaded_element
                && (insn >> 5) & 0x1F == addr_reg as u32
                && insn & 0x1F == 0
                && Self::is_array_data_offset_load(insn, array_vector)
            {
                loaded_element = true;
                address = address.wrapping_add(4);
                continue;
            }
            // 6) ret
            if loaded_element && insn == RET_INSTRUCTION {
                returned = true;
                break;
            }
            return None;
        }
        let failure = fail_target?;
        if !returned {
            return None;
        }
        let thrown = HelperBodyTrace::read(self.image, failure, Some(limit), 24, None);
        let throws_out_of_range = thrown.calls.iter().any(|call| {
            self.known.get(&call.target).is_some_and(|callee| {
                matches!(
                    callee.operation,
                    RuntimeOperation::ExceptionNew | RuntimeOperation::Throw
                ) && callee.managed_type.as_ref().is_some_and(|managed| {
                    managed.namespace.as_ref() == "System"
                        && managed.name.as_ref() == "IndexOutOfRangeException"
                })
            })
        });
        if !throws_out_of_range {
            return None;
        }
        Some(Classified {
            identity: helper_identity(
                RuntimeOperation::ArrayElementLoad,
                "ArrayElementLoad",
                HelperOperationMap::default_effects(RuntimeOperation::ArrayElementLoad),
                Some(2),
                None,
                vec![0, 1],
                None,
            ),
            rule: "helper.array-element-load",
            detail: format!(
                "0x{entry:X}：bounds-checked arr[idx]（[x0+#0x{array_max_length:X}] 越界抛 IndexOutOfRangeException，取 [x0+x1<<S+#0x{array_vector:X}]）"
            ),
        })
    }

    /// C# `IsArrayDataOffsetLoad`（2320–2330）：按数组元素区偏移匹配。
    fn is_array_data_offset_load(insn: u32, array_vector: i64) -> bool {
        if array_vector < 0 {
            return false;
        }
        let opc = insn & 0xFFC0_0000;
        let imm12 = i64::from((insn >> 10) & 0xFFF);
        (matches!(opc, 0x3940_0000 | 0x3980_0000 | 0x39C0_0000)
            && array_vector < 0x1000
            && imm12 == array_vector)
            || (matches!(opc, 0x7940_0000 | 0x7980_0000 | 0x79C0_0000)
                && (array_vector & 1) == 0
                && array_vector < 0x2000
                && imm12 == array_vector >> 1)
            || (matches!(opc, 0xB940_0000 | 0xB980_0000 | 0xBD40_0000)
                && (array_vector & 3) == 0
                && array_vector < 0x4000
                && imm12 == array_vector >> 2)
            || (matches!(opc, 0xF940_0000 | 0xFD40_0000)
                && (array_vector & 7) == 0
                && array_vector < 0x8000
                && imm12 == array_vector >> 3)
    }

    /// C# `Classify`（2332–2497）：按函数体直线轨迹认操作。
    fn classify(&self, trace: &HelperBodyTrace) -> Option<Classified> {
        // `dmb ish; ret`：il2cpp_codegen_memory_barrier()。
        if trace.is_barrier_only {
            return Some(Classified {
                identity: helper_identity(
                    RuntimeOperation::MemoryBarrier,
                    "il2cpp_codegen_memory_barrier",
                    HelperOperationMap::default_effects(RuntimeOperation::MemoryBarrier),
                    Some(0),
                    None,
                    Vec::new(),
                    None,
                ),
                rule: "helper.memory-barrier",
                detail: format!("0x{:X}：体只有 dmb 与 ret", trace.entry),
            });
        }
        let aarch64 = self.image.machine == ElfMachine::AArch64;
        // cleanup 落地点的收尾 `bl _Unwind_Resume(exc)`：按常量串认。
        if aarch64 && trace.opaque && self.is_libunwind_resume(trace.entry) {
            return Some(Classified {
                identity: helper_identity(
                    RuntimeOperation::UnwindResume,
                    "_Unwind_Resume",
                    HelperOperationMap::default_effects(RuntimeOperation::UnwindResume),
                    Some(1),
                    None,
                    vec![0],
                    None,
                ),
                rule: "helper.unwind-resume",
                detail: format!(
                    "0x{:X}：体里引用常量串 \"_Unwind_Resume\"（libunwind 的 _LIBUNWIND_ABORT）",
                    trace.entry
                ),
            });
        }
        // 原子交换 / 比较交换叶子（Interlocked::ExchangePointer / CompareExchangePointer）。
        if let Some(atomic_op) = aarch64
            .then(|| self.try_atomic_exchange_body(trace.entry))
            .flatten()
        {
            let arity = if atomic_op == RuntimeOperation::CompareExchange {
                3
            } else {
                2
            };
            let name = if atomic_op == RuntimeOperation::CompareExchange {
                "il2cpp_codegen_atomic_compare_exchange_pointer"
            } else {
                "Interlocked::ExchangePointer"
            };
            return Some(Classified {
                identity: helper_identity(
                    atomic_op,
                    name,
                    HelperOperationMap::default_effects(atomic_op),
                    Some(arity),
                    None,
                    identity_map(arity),
                    None,
                ),
                rule: if atomic_op == RuntimeOperation::CompareExchange {
                    "helper.atomic-cmpxchg"
                } else {
                    "helper.atomic-xchg"
                },
                detail: format!("0x{:X}：ARM64 原子读改写 [x0]", trace.entry),
            });
        }
        // il2cpp_codegen_get_executing_assembly：method->klass->image->assembly 尾调。
        if aarch64 && self.try_get_executing_assembly_body(trace.entry) {
            return Some(Classified {
                identity: helper_identity(
                    RuntimeOperation::GetExecutingAssembly,
                    "il2cpp_codegen_get_executing_assembly",
                    HelperOperationMap::default_effects(RuntimeOperation::GetExecutingAssembly),
                    Some(1),
                    None,
                    vec![0],
                    None,
                ),
                rule: "helper.get-executing-assembly",
                detail: format!(
                    "0x{:X}：method->klass->image->assembly 尾调 GetAssemblyObject",
                    trace.entry
                ),
            });
        }
        if trace.calls.is_empty() {
            if aarch64
                && let Some(object_header_bytes) = self.try_object_unbox_leaf_body(trace.entry)
            {
                return Some(Classified {
                    identity: helper_identity(
                        RuntimeOperation::Unbox,
                        "Object::Unbox",
                        HelperOperationMap::default_effects(RuntimeOperation::Unbox),
                        Some(1),
                        None,
                        vec![0],
                        None,
                    ),
                    rule: "helper.object-unbox-leaf",
                    detail: format!(
                        "0x{:X}：add x0, x0, #0x{:X}; ret（跳过 Il2CppObject 头返回拆箱载荷地址）",
                        trace.entry, object_header_bytes
                    ),
                });
            }
            return None;
        }
        // `__cxa_begin_catch; std::terminate`：C++ 侧 catch(...) 兜底（默认不绑，见 C# 注）。
        if trace.calls.len() >= 2
            && self
                .plt
                .get(&trace.calls[0].target)
                .is_some_and(|first| first.as_ref() == "__cxa_begin_catch")
            && self
                .plt
                .get(&trace.calls[1].target)
                .is_some_and(|second| TERMINATE_NAMES.contains(&second.as_ref()))
        {
            return if bind_terminate_enabled() {
                Some(Classified {
                    identity: helper_identity(
                        RuntimeOperation::Terminate,
                        "__clang_call_terminate",
                        HelperEffect::NO_RETURN,
                        Some(0),
                        None,
                        Vec::new(),
                        None,
                    ),
                    rule: "helper.terminate",
                    detail: format!(
                        "0x{:X}：__cxa_begin_catch 后 {}",
                        trace.entry,
                        self.plt.get(&trace.calls[1].target).unwrap()
                    ),
                })
            } else {
                None
            };
        }
        // `__cxa_allocate_exception; str ex, [x0]; __cxa_throw`。AArch32 的 Raise
        // 在分配前还会先调一次异常准备函数，所以允许分配落在收尾调用之前任意一位。
        let allocates_exception = if aarch64 {
            self.plt
                .get(&trace.calls[0].target)
                .is_some_and(|allocate| allocate.as_ref() == "__cxa_allocate_exception")
        } else {
            trace.calls[..trace.calls.len() - 1].iter().any(|call| {
                self.plt
                    .get(&call.target)
                    .is_some_and(|allocate| allocate.as_ref() == "__cxa_allocate_exception")
            })
        };
        if trace.calls.len() >= 2
            && allocates_exception
            && self
                .plt
                .get(&trace.calls[trace.calls.len() - 1].target)
                .is_some_and(|cxa_throw| cxa_throw.as_ref() == "__cxa_throw")
            && trace.stores_through_first_argument
        {
            return Some(Classified {
                identity: helper_identity(
                    RuntimeOperation::Throw,
                    "Exception::RaiseInternal",
                    HelperOperationMap::default_effects(RuntimeOperation::Throw),
                    Some(1),
                    None,
                    vec![0],
                    None,
                ),
                rule: "helper.cxa-throw",
                detail: format!(
                    "0x{:X}：__cxa_allocate_exception 后 __cxa_throw",
                    trace.entry
                ),
            });
        }
        // 蹦床 / 单调用包装：`b X`、`str x30; bl X; ldr x30; ret`。
        if trace.calls.len() == 1 && (trace.tail_target.is_some() || trace.returns) {
            let site = &trace.calls[0];
            return self
                .known
                .get(&site.target)
                .map(|target| self.forward(trace, site, target));
        }
        let last = &trace.calls[trace.calls.len() - 1];
        let terminal = self.known.get(&last.target)?;
        // 先 GetCorlib 再尾跳（或调用后返回）FromNameMsg：造异常的小函数。
        if (trace.tail_target.is_some() || trace.returns)
            && terminal.operation == RuntimeOperation::ExceptionNew
        {
            return Some(self.forward(trace, last, terminal));
        }
        if !trace.ends_after_call() && trace.tail_target.is_none() {
            return None;
        }
        if terminal.operation == RuntimeOperation::Terminate {
            let mut identity = terminal.clone();
            identity.name = Arc::from(format!("{}+wrap", terminal.name));
            return Some(Classified {
                identity,
                rule: "helper.wrapper",
                detail: format!("0x{:X} 收尾于 {}", trace.entry, terminal.display_name()),
            });
        }
        if terminal.operation != RuntimeOperation::Throw {
            return None;
        }
        // 收尾于一个已经知道抛什么的抛出 helper：一样。
        if terminal.managed_type.is_some() && terminal.argument_count == Some(0) {
            let mut identity = terminal.clone();
            identity.name = Arc::from(format!("{}+wrap", terminal.name));
            return Some(Classified {
                identity,
                rule: "helper.wrapper",
                detail: format!("0x{:X} 收尾于 {}", trace.entry, terminal.display_name()),
            });
        }
        // 前面造了异常（类型已知）→ `throw new T()`。
        let mut constructed: Option<HelperIdentity> = None;
        if trace.calls.len() >= 2 {
            for call in trace.calls[..trace.calls.len() - 1].iter().rev() {
                if let Some(callee) = self.known.get(&call.target)
                    && callee.operation == RuntimeOperation::ExceptionNew
                    && callee.managed_type.is_some()
                {
                    constructed = Some(callee.clone());
                    break;
                }
            }
        }
        if let Some(constructed) = &constructed
            && let Some(exception_type) = &constructed.managed_type
        {
            return Some(Classified {
                identity: helper_identity(
                    RuntimeOperation::Throw,
                    &format!("raise_{}", exception_type.name),
                    HelperOperationMap::default_effects(RuntimeOperation::Throw),
                    Some(0),
                    Some(exception_type.clone()),
                    Vec::new(),
                    constructed.message.clone(),
                ),
                rule: "helper.throw-new",
                detail: format!(
                    "0x{:X}：造 {} 后 Raise",
                    trace.entry,
                    exception_type.full_name()
                ),
            });
        }
        // Raise 的异常对象来自本函数的某个实参 → `throw ex`。
        let exception_register = if terminal.argument_map.is_empty() || terminal.argument_map[0] < 0
        {
            0
        } else {
            terminal.argument_map[0]
        };
        if exception_register >= 0
            && (exception_register as usize) < last.arguments.len()
            && let HelperBodyTraceSource::Argument(original) =
                last.arguments[exception_register as usize]
        {
            return Some(Classified {
                identity: helper_identity(
                    RuntimeOperation::Throw,
                    "raise_exception",
                    HelperOperationMap::default_effects(RuntimeOperation::Throw),
                    Some(1),
                    None,
                    vec![original],
                    None,
                ),
                rule: "helper.throw-arg",
                detail: format!("0x{:X}：把第 {original} 个实参交给 Raise", trace.entry),
            });
        }
        None
    }

    /// C# `Forward`（2500–2543）：蹦床 / 包装继承目标的操作；目标是 FromNameMsg 时从常量串读出异常类型。
    fn forward(
        &self,
        trace: &HelperBodyTrace,
        site: &super::helper_body_trace::HelperBodyTraceCallSite,
        target: &HelperIdentity,
    ) -> Classified {
        let mut identity = target.clone();
        identity.name = Arc::from(format!(
            "{}+{}",
            target.name,
            if site.is_tail { "b" } else { "bl" }
        ));
        identity.argument_map = Arc::from(Self::compose_map_from_callee(target, site));
        let target_map = effective_argument_map(target);
        if target.operation == RuntimeOperation::ExceptionNew
            && target.managed_type.is_none()
            && let (Some(ns), Some(name)) = (
                self.read_string(site, &target_map, 1, true),
                self.read_string(site, &target_map, 2, true),
            )
        {
            let message_register = if target_map.len() > 3 {
                target_map[3]
            } else {
                3
            };
            let message_source =
                if message_register >= 0 && (message_register as usize) < site.arguments.len() {
                    Some(site.arguments[message_register as usize].clone())
                } else {
                    None
                };
            let (argument_map, argument_count, message) = match &message_source {
                Some(HelperBodyTraceSource::Argument(message_index)) => {
                    (vec![*message_index], Some(1), None)
                }
                Some(HelperBodyTraceSource::Address(literal)) => (
                    Vec::new(),
                    Some(0),
                    self.image
                        .try_read_cstring(*literal, 1024)
                        .map(|text| Arc::from(text.as_str())),
                ),
                _ => (Vec::new(), Some(0), None),
            };
            identity.name = Arc::from(format!("get_{name}"));
            identity.managed_type = Some(TypeKey::new("mscorlib.dll", ns.as_str(), name.as_str()));
            identity.argument_map = Arc::from(argument_map);
            identity.argument_count = argument_count;
            identity.message = message;
            return Classified {
                identity,
                rule: "helper.exception-new",
                detail: format!("0x{:X}：FromNameMsg(\"{ns}\", \"{name}\")", trace.entry),
            };
        }
        // 已经知道类型的造异常 helper 再包一层，消息由这一层写死。
        if target.operation == RuntimeOperation::ExceptionNew
            && target.managed_type.is_some()
            && target.message.is_none()
            && !target.argument_map.is_empty()
        {
            let registered = target.argument_map[0];
            if registered >= 0 && (registered as usize) < site.arguments.len() {
                if let HelperBodyTraceSource::Address(message_address) =
                    &site.arguments[registered as usize]
                    && let Some(fixed_message) = self.image.try_read_cstring(*message_address, 1024)
                {
                    identity.argument_map = Arc::from(Vec::<i32>::new());
                    identity.argument_count = Some(0);
                    identity.message = Some(Arc::from(fixed_message.as_str()));
                }
            }
        }
        Classified {
            detail: format!(
                "0x{:X} → 0x{:X} {}",
                trace.entry,
                site.target,
                target.display_name()
            ),
            identity,
            rule: "helper.wrapper",
        }
    }

    /// C# `ComposeMapFromCallee`（2546–2559）。
    fn compose_map_from_callee(
        callee: &HelperIdentity,
        site: &super::helper_body_trace::HelperBodyTraceCallSite,
    ) -> Vec<i32> {
        let callee_map = effective_argument_map(callee);
        callee_map
            .iter()
            .map(|register| {
                if *register >= 0 && (*register as usize) < site.arguments.len() {
                    match &site.arguments[*register as usize] {
                        HelperBodyTraceSource::Argument(original) => *original,
                        _ => -1,
                    }
                } else {
                    -1
                }
            })
            .collect()
    }

    /// C# `ReadString`（2561–2573）：调用点第 `parameter` 个寄存器装的是常量串地址时读出。
    fn read_string(
        &self,
        site: &super::helper_body_trace::HelperBodyTraceCallSite,
        target_map: &[i32],
        parameter: usize,
        identifier_only: bool,
    ) -> Option<String> {
        let register = if parameter < target_map.len() && target_map[parameter] >= 0 {
            target_map[parameter] as usize
        } else {
            parameter
        };
        if register >= site.arguments.len() {
            return None;
        }
        let HelperBodyTraceSource::Address(address) = &site.arguments[register] else {
            return None;
        };
        let text = self.image.try_read_cstring(*address, 256)?;
        if text.is_empty() {
            return None;
        }
        // C# char.IsLetterOrDigit：Rust is_alphanumeric（字母与数字字符）。
        if identifier_only
            && !text
                .chars()
                .all(|c| c.is_alphanumeric() || matches!(c, '.' | '_' | '`'))
        {
            return None;
        }
        Some(text)
    }
}

/// AArch32 调用点跟踪的寄存器值种类。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm32SiteValue {
    Other,
    Zero,
    Immediate(u64),
    Literal(u64),
    Address(u64),
    SlotAddress(u64),
    Usage(ArgumentKind),
}

impl Arm32SiteValue {
    fn to_register_value(self, options: Option<&HelperWrapperBinderOptions>) -> RegisterValue {
        match self {
            Arm32SiteValue::Other => RegisterValue::OTHER,
            Arm32SiteValue::Zero => RegisterValue {
                kind: ArgumentKind::Zero,
                page: 0,
                address: 0,
                is_page: false,
            },
            Arm32SiteValue::Immediate(value) => RegisterValue {
                kind: ArgumentKind::Immediate,
                page: 0,
                address: value,
                is_page: false,
            },
            Arm32SiteValue::Literal(_) => RegisterValue::OTHER,
            Arm32SiteValue::Address(address) => {
                HelperWrapperBinder::describe_address(options, address)
            }
            Arm32SiteValue::SlotAddress(slot) => RegisterValue {
                kind: ArgumentKind::SlotAddress,
                page: 0,
                address: slot,
                is_page: false,
            },
            Arm32SiteValue::Usage(kind) => RegisterValue {
                kind,
                page: 0,
                address: 0,
                is_page: false,
            },
        }
    }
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

fn arm32_memory_operand_ref(operand: &Operand) -> Option<&MemoryOperand> {
    if operand.kind != OperandKind::Memory {
        return None;
    }
    operand.memory.as_ref()
}

fn arm32_operand_is_pc(operand: &Operand) -> bool {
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

fn arm32_pc_relative_address(instruction: &DecodedInstruction) -> u64 {
    if instruction.thumb {
        (instruction.address + 4) & !3
    } else {
        instruction.address + 8
    }
}

fn arm32_site_constant(value: Arm32SiteValue) -> Option<u64> {
    match value {
        Arm32SiteValue::Literal(literal) => Some(literal & 0xFFFF_FFFF),
        Arm32SiteValue::Address(address) => Some(address & 0xFFFF_FFFF),
        _ => None,
    }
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

/// 这条 A32/T32 指令是否读 `register`（比较、分支、访存地址、存储值等）。
fn arm32_instruction_reads_register(instruction: &DecodedInstruction, register: usize) -> bool {
    let mnemonic = instruction.mnemonic.as_str();
    let is_compare = matches!(mnemonic, "cmp" | "cmn" | "tst" | "teq");
    let is_store = mnemonic.starts_with("str")
        || mnemonic.starts_with("stm")
        || mnemonic == "push"
        || mnemonic.starts_with("vstr")
        || mnemonic.starts_with("vst")
        || mnemonic.starts_with("vpush");
    let writes_first = !is_compare
        && !is_store
        && !matches!(mnemonic, "b" | "bl" | "blx" | "bx" | "cbz" | "cbnz" | "nop" | "it");
    let writes_list = matches!(
        mnemonic,
        "pop" | "ldm" | "ldmia" | "ldmfd" | "ldmdb" | "ldmea" | "ldmib" | "vpop" | "vldm"
            | "vldmia" | "vldmdb"
    );
    for (position, operand) in instruction.operands.iter().enumerate() {
        if operand.kind == OperandKind::RegisterList {
            if writes_list {
                continue;
            }
            if let Some(text) = operand.text.as_ref() {
                for part in text.trim_matches(|c| c == '{' || c == '}').split(',') {
                    if arm32_physical_from_name(&part.trim().to_lowercase()) == Some(register) {
                        return true;
                    }
                }
            }
            continue;
        }
        if operand.kind == OperandKind::Memory {
            if let Some(memory) = operand.memory.as_ref()
                && (memory.base.as_ref().and_then(arm32_register_physical) == Some(register)
                    || memory.index.as_ref().and_then(arm32_register_physical) == Some(register))
            {
                return true;
            }
            continue;
        }
        if operand.kind == OperandKind::Register {
            if writes_first && position == 0 {
                continue;
            }
            if arm32_core_register(operand) == Some(register) {
                return true;
            }
        }
    }
    false
}

/// C# `TerminateNames`（166–169）。
const TERMINATE_NAMES: [&str; 4] = ["_ZSt9terminatev", "abort", "__cxa_rethrow", "__cxa_throw"];

/// 全部实参种类（`IL2CPP_TRACE_HELPER_SITES=1` 打印直方图用）。
const ALL_ARGUMENT_KINDS: [ArgumentKind; 7] = [
    ArgumentKind::Other,
    ArgumentKind::SlotAddress,
    ArgumentKind::ClassValue,
    ArgumentKind::MethodValue,
    ArgumentKind::OtherUsageValue,
    ArgumentKind::Immediate,
    ArgumentKind::Zero,
];

/// C# `SameSlotOfBothClasses`（2053–2056）：两边是 obj.klass 与 klass 的同一格时返回格名。
fn same_slot_of_both_classes(left: &str, right: &str) -> Option<String> {
    const INSTANCE_KLASS: &str = "obj.klass";
    const KLASS: &str = "klass";
    if left.starts_with(&format!("{INSTANCE_KLASS}@"))
        && right == format!("{KLASS}{}", &left[INSTANCE_KLASS.len()..])
    {
        Some(left[INSTANCE_KLASS.len() + 1..].to_string())
    } else if right.starts_with(&format!("{INSTANCE_KLASS}@"))
        && left == format!("{KLASS}{}", &right[INSTANCE_KLASS.len()..])
    {
        Some(right[INSTANCE_KLASS.len() + 1..].to_string())
    } else {
        None
    }
}
