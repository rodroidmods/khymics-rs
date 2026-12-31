//! Port of `Khymics.Decompiler/Disassembly/Arm64JumpTableResolver.cs`.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use khymics_core::ir::{BlockId, SemanticExpression};
use khymics_core::model::{try_add_uint64, try_mul_uint64};

use super::arm64_instruction_classifier::{Arm64FlowInstructionKind, Arm64InstructionClassifier};
use super::arm64_lift_context::Arm64LiftContext;
use super::instruction_model::{DecodedInstruction, OperandKind};
use super::method_boundaries::MethodBoundary;
use super::raw_arm64_decoder::{RawArm64Decoder, RawControlFlow};
use crate::binary::elf_image::ElfImage;

/// 解表得到的原始结果：case 值到目标地址。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedJumpTable {
    pub branch_address: u64,
    pub table_address: u64,
    pub cases: Vec<(i64, u64)>,
}

impl DecodedJumpTable {
    pub fn new(branch_address: u64, table_address: u64, cases: Vec<(i64, u64)>) -> Self {
        Self {
            branch_address,
            table_address,
            cases,
        }
    }
}

/// 分块之后的跳转表：case 值到目标块号，外加 default 块。
#[derive(Clone, Debug)]
pub struct ResolvedJumpTable {
    pub branch_address: u64,
    pub table_address: u64,
    pub cases: Vec<(i64, BlockId)>,
    pub default: BlockId,
    /// 不是机器层读出来的紧凑表，而是结构化层从同一选择子上的比较树收出来的多路分发
    /// （`CompareTreeSwitching`）：`cases` 的值就是选择子的取值（可以稀疏）、`default`
    /// 是其余值的去处，没有上界守卫。这里放的是 case 标签的样板——比较里的一颗常量，
    /// 标签照它的类型写（字符、枚举）。紧凑表为 `None`。
    pub sparse_label: Option<SemanticExpression>,
}

impl ResolvedJumpTable {
    pub fn new(
        branch_address: u64,
        table_address: u64,
        cases: Vec<(i64, BlockId)>,
        default: BlockId,
    ) -> Self {
        Self {
            branch_address,
            table_address,
            cases,
            default,
            sparse_label: None,
        }
    }
}

/// 跨层传递已解出的跳转表。机器层建图时写入（那里才有指令与 [`ElfImage`]），
/// 结构化层的 switch provider 按分支指令地址取回——语义节点的证据里带着这个地址。
#[derive(Clone, Default)]
pub struct JumpTableRegistry {
    tables: Arc<Mutex<HashMap<u64, ResolvedJumpTable>>>,
}

impl JumpTableRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&self, table: ResolvedJumpTable) {
        let mut tables = self
            .tables
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        tables.insert(table.branch_address, table);
    }

    pub fn try_get(&self, branch_address: u64) -> Option<ResolvedJumpTable> {
        let tables = self
            .tables
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        tables.get(&branch_address).cloned()
    }

    /// C# `Interlocked.Increment(ref s_synthetic)`.
    fn next_synthetic() -> u64 {
        static SYNTHETIC: AtomicU64 = AtomicU64::new(0);
        SYNTHETIC.fetch_add(1, Ordering::Relaxed) + 1
    }

    /// 给结构化层收出来的分发（[`ResolvedJumpTable::sparse_label`]）发一个登记用的键。
    /// 表按分支指令地址登记，这种分发没有自己的 `br` 指令（根上那条条件分支的地址在内联
    /// 进别的方法、同一个被调方内联两次时会重复），键取在任何镜像都不会用到的高位区间里，
    /// 全进程不重。
    pub fn allocate_synthetic_address() -> u64 {
        0xFFFF_0000_0000_0000u64 + Self::next_synthetic()
    }

    /// 只改一张表（按分支指令地址找）的 case 目标：尾巴复制给某个分发块单独发了一份拷贝，
    /// 别的表若也指向原块，仍指原块。
    pub fn remap_cases(&self, branch_address: u64, remap: &HashMap<i32, i32>) {
        let mut tables = self
            .tables
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(table) = tables.get(&branch_address) else {
            return;
        };

        let cases = table
            .cases
            .iter()
            .map(|(case, target)| {
                let mapped = remap.get(&target.0).copied().unwrap_or(target.0);
                (*case, BlockId(mapped))
            })
            .collect();
        let default = BlockId(
            remap
                .get(&table.default.0)
                .copied()
                .unwrap_or(table.default.0),
        );

        let updated = ResolvedJumpTable {
            cases,
            default,
            ..table.clone()
        };
        tables.insert(branch_address, updated);
    }

    /// 空 `goto` 跳板折叠会删掉块号。jump table 在机器层按当时的块号登记，
    /// 不跟着改的话结构化层会看到「case 目标不在方法里」，整张表作废。
    /// 折叠把 B 接到 T，这里把表里的 B 一并改成 T。
    /// 会话里攒着很多方法的表，块号是各方法自己的：只改 `branch_addresses`
    /// （当前方法自己的 `br` 指令地址）那几张，同号的别人的表不能碰——按块号是否
    /// 「像本方法的」去猜，会把被调函数模板里同号的 case 目标改到无关的块上，整个
    /// switch 丢掉。
    pub fn remap_blocks(&self, remap: &HashMap<i32, i32>, branch_addresses: &HashSet<u64>) {
        if remap.is_empty() || branch_addresses.is_empty() {
            return;
        }

        fn resolve(id: i32, remap: &HashMap<i32, i32>) -> i32 {
            let mut current = id;
            let mut seen = HashSet::new();
            while seen.insert(current) {
                match remap.get(&current) {
                    Some(next) => current = *next,
                    None => break,
                }
            }
            current
        }

        let mut tables = self
            .tables
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for branch in branch_addresses {
            let Some(table) = tables.get(branch) else {
                continue;
            };

            let cases = table
                .cases
                .iter()
                .map(|(case, target)| (*case, BlockId(resolve(target.0, remap))))
                .collect();
            let updated = ResolvedJumpTable {
                cases,
                default: BlockId(resolve(table.default.0, remap)),
                ..table.clone()
            };
            tables.insert(*branch, updated);
        }
    }
}

/// 按块解出跳转表；实现方持有目标镜像。
pub trait IJumpTableResolver: Send + Sync {
    /// `method_instructions` 是整个方法的指令（按地址）。表基址 `adrp/add` 被编译器提到
    /// 循环外时，窗口里只剩 `ldrh wE, [xT, xIdx, lsl #1]`，得回头在方法里找 `xT`
    /// 最后一次的定义。
    fn try_resolve(
        &self,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
    ) -> Option<DecodedJumpTable>;
}

/// `sealed class ImageJumpTableResolver(ElfImage image)`.
pub struct ImageJumpTableResolver {
    image: Arc<ElfImage>,
}

impl ImageJumpTableResolver {
    pub fn new(image: impl Into<Arc<ElfImage>>) -> Self {
        Self {
            image: image.into(),
        }
    }
}

impl IJumpTableResolver for ImageJumpTableResolver {
    fn try_resolve(
        &self,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
    ) -> Option<DecodedJumpTable> {
        if self.image.machine == crate::binary::elf_models::ElfMachine::Arm {
            return super::aarch32::jump_table::Aarch32JumpTableResolver::try_resolve(
                &self.image,
                block_instructions,
                method,
                method_instructions,
            );
        }
        Arm64JumpTableResolver::try_resolve(
            &self.image,
            block_instructions,
            method,
            method_instructions,
        )
    }
}

/// 识别 clang 在 ARM64 上发的紧凑跳转表：
/// ```text
///   cmp   wIdx, #count      / b.hi default
///   adrp  xT, page          / add xT, xT, #offset     ; 偏移表
///   adr   xB, base                                    ; 目标基址
///   ldrb  wE, [xT, xIdx]                              ; 取一项
///   add   xB, xB, wE, lsl #2                          ; 目标 = 基址 + 项×4
///   br    xB
/// ```
/// 表项以指令数计，宽度随方法体大小变化（LLVM 的 JumpTableDest8 / 16 / 32）：
/// `ldrb` 一字节、`ldrh` 两字节（`[xT, xIdx, lsl #1]`）、`ldrsw` 四字节有符号
/// （`[xT, xIdx, lsl #2]`）。宽度必须照取数指令来：把两字节表当一字节读，每个 case
/// 都会落到方法开头附近某个碰巧存在的块上，整段 switch 体从入口不可达，SSA 里读到的
/// 全是入口 live-in。每一项都必须从目标二进制读出并落在方法体内，否则整表判失败——
/// 宁可保留显式的"间接分支未解析"，也不发一个猜出来的 switch。
pub struct Arm64JumpTableResolver;

impl Arm64JumpTableResolver {
    /// 解出 case 值到目标地址的映射。块号要等分块完成才知道，所以这里只出地址。
    pub fn try_resolve(
        image: &ElfImage,
        block_instructions: &[DecodedInstruction],
        method: &MethodBoundary,
        method_instructions: Option<&[DecodedInstruction]>,
    ) -> Option<DecodedJumpTable> {
        if block_instructions.is_empty() {
            return None;
        }

        let flow =
            method_instructions.map(|instructions| InstructionFlow::new(instructions, Some(image)));
        let mut shape = Self::match_with_flow(block_instructions, None, Some(image), flow.as_ref());
        if shape.is_none() {
            if let Some(flow) = flow.as_ref() {
                let branch_address = block_instructions.last()?.address;
                if let Some(bound) = flow.bound_reaching(branch_address) {
                    // 窗口里没有限定上界的 cmp：它和 br 隔着别的条件分支，或按地址排在别的
                    // br 之前（b.hi 由 tbz 跳进来）。按控制流往回走，所有路径上最后一次写
                    // 标志位的都得是同一条 cmp。
                    shape = Self::match_with_flow(
                        block_instructions,
                        Some(bound),
                        Some(image),
                        Some(flow),
                    );
                }
            }
        }

        let mut shape = shape?;

        if !shape.is_direct_branch_slots && shape.table_address == 0 {
            // 表基址不在窗口里：循环里的 switch 常把 `adrp/add` 提到循环外，块布局还可能
            // 把它排到 br 之后。
            let table_register = shape.table_register.as_ref()?;
            let hoisted = flow.as_ref().and_then(|flow| {
                flow.page_address_reaching(block_instructions[0].address, table_register)
            })?;
            shape.table_address = hoisted;
        }

        let jump_base = if shape.jump_base != 0 {
            shape.jump_base
        } else {
            shape.table_address
        };

        let mut cases: Vec<(i64, u64)> = Vec::with_capacity(shape.entry_count.max(0) as usize);
        if shape.is_direct_branch_slots {
            // 直接 PC 相对分支槽表（`adr xB, slots; add xB, xB, xIdx, lsl #2; br xB`）：
            // 每个槽位于 `jumpBase + index * entryScale`，落在方法体内（若是直接 `b target`
            // 则进一步解析其目标）。
            for index in 0..shape.entry_count {
                let slot_disp = try_mul_uint64(index as u64, shape.entry_scale as u64)?;
                let slot_address = try_add_uint64(jump_base, slot_disp)?;

                if slot_address < method.start_address || slot_address >= method.end_address {
                    return None;
                }

                let mut target = slot_address;
                if let Some(slot_word) = image.try_read_uint32(slot_address) {
                    let (control_flow, branch_dest) =
                        RawArm64Decoder::classify_control_flow(slot_word, slot_address);
                    if control_flow == RawControlFlow::Branch
                        && branch_dest >= method.start_address
                        && branch_dest < method.end_address
                    {
                        target = branch_dest;
                    }
                }

                cases.push((i64::from(index) + shape.case_bias, target));
            }
        } else if shape.is_absolute_pointer {
            for index in 0..shape.entry_count {
                let ptr_disp = try_mul_uint64(index as u64, shape.entry_width as u64)?;
                let ptr_addr = try_add_uint64(shape.table_address, ptr_disp)?;
                let target = image.try_read_relocated_pointer(ptr_addr)?;

                if target < method.start_address || target >= method.end_address {
                    return None;
                }

                cases.push((i64::from(index) + shape.case_bias, target));
            }
        } else {
            let size = shape.entry_count.wrapping_mul(shape.entry_width);
            let entries = match image.read_bytes(shape.table_address, size) {
                Ok(entries) => entries,
                // C# `catch (InvalidDataException) { return null; }`.
                Err(_) => return None,
            };

            for index in 0..shape.entry_count {
                let offset = (index.wrapping_mul(shape.entry_width)).max(0) as usize;
                let entry = read_entry(entries, offset, shape.entry_width, shape.signed_entries);
                let computed = jump_base as i128 + (entry as i128) * (shape.entry_scale as i128);
                if computed < 0 || computed > u64::MAX as i128 {
                    return None;
                }

                let target = computed as u64;

                // 自证：每个目标都必须落在本方法体内，有一个越界就整表作废。
                if target < method.start_address || target >= method.end_address {
                    return None;
                }

                cases.push((i64::from(index) + shape.case_bias, target));
            }
        }

        if cases.is_empty() {
            None
        } else {
            Some(DecodedJumpTable::new(
                shape.branch_address,
                shape.table_address,
                cases,
            ))
        }
    }

    /// 只做形态识别，不读镜像。支持：
    /// 1) LLVM 紧凑偏移表（`adr xB; ldrb/ldrsb/ldrh/ldrsh/ldrsw/ldr wE; add xB, xB, wE, lsl #2; br xB`）；
    /// 2) 表基址相对 32 位偏移表（`adrp/add xT; ldrsw xE, [xT, xIdx, lsl #2]; add xB, xT, xE; br xB`）；
    /// 3) 64 位绝对指针表（`adrp/add xT; ldr xB, [xT, xIdx, lsl #3]; br xB`）；
    /// 同时兼容 PAC 间接分支 `braa / brab / braaz / brabz`。
    pub fn match_shape(
        block: &[DecodedInstruction],
        known_bound: Option<FlowBound>,
        image: Option<&ElfImage>,
    ) -> Option<TableShape> {
        Self::match_with_flow(block, known_bound, image, None)
    }

    fn match_with_flow(
        block: &[DecodedInstruction],
        known_bound: Option<FlowBound>,
        image: Option<&ElfImage>,
        flow: Option<&InstructionFlow<'_>>,
    ) -> Option<TableShape> {
        let branch = block.last()?;
        let branch_mnemonic = branch.normalized_mnemonic();
        if !matches!(
            branch_mnemonic.as_str(),
            "br" | "braa" | "brab" | "braaz" | "brabz"
        ) || branch.operands.is_empty()
        {
            return None;
        }

        let branch_register = branch.operands[0].text.clone().unwrap_or_default();
        let mut jump_base: Option<u64> = None;
        let mut compares: Vec<i32> = Vec::new();
        let mut load: i32 = -1;
        let mut add_after_load: i32 = -1;
        let mut add_to_branch: i32 = -1;

        for index in 0..block.len().saturating_sub(1) {
            let position = index as i32;
            let instruction = &block[index];
            let text = texts(instruction);
            let mnemonic = instruction.normalized_mnemonic();

            if mnemonic == "adr"
                && text.len() >= 2
                && same_register(&text[0], &branch_register)
                && try_immediate(&text[1]).is_some()
            {
                // JumpTableDest 展开成 adr xD / 取一项 / add xD, xD, wE, lsl #2 / br xD：
                // 目标基址是写 br 寄存器的那条 adr。
                jump_base = try_immediate(&text[1]);
            } else if mnemonic == "cmp"
                && known_bound.is_none()
                && text.len() >= 2
                && try_immediate(&text[1]).is_some()
            {
                compares.push(position);
            } else if matches!(
                mnemonic.as_str(),
                "ldrb" | "ldrsb" | "ldrh" | "ldrsh" | "ldrsw"
            ) && (load < 0 || is_indexed_table_load(instruction))
            {
                load = position;
            } else if mnemonic == "ldr" && is_indexed_table_load(instruction) {
                load = position;
            } else if mnemonic == "add"
                && text.len() >= 3
                && same_register(&text[0], &branch_register)
            {
                add_to_branch = position;
                if load >= 0 {
                    add_after_load = position;
                }
            }
        }

        // 形态 4：直接 PC 相对分支槽表（无 ldr，如 `adr xB, table; add xB, xB, xIdx, lsl #2; br xB`）。
        if load < 0 {
            if let Some(direct_base) = jump_base {
                if add_to_branch >= 0 {
                    let add_instruction = &block[add_to_branch as usize];
                    let add_text = texts(add_instruction);
                    let index_register = if add_text.len() >= 3 {
                        if same_register(&add_text[1], &branch_register) {
                            add_text[2]
                                .split(',')
                                .next()
                                .unwrap_or("")
                                .trim()
                                .to_string()
                        } else {
                            add_text[1].trim().to_string()
                        }
                    } else {
                        String::new()
                    };
                    let index_register = if index_register.is_empty() {
                        None
                    } else {
                        Some(index_register)
                    };

                    let mut direct_count = known_bound.map(|bound| bound.count);
                    let mut direct_compare: i32 = -1;
                    if direct_count.is_none() {
                        direct_compare = find_matching_compare(
                            block,
                            add_to_branch,
                            index_register.as_deref(),
                            &compares,
                        );
                        if direct_compare >= 0 {
                            let compare_text = texts(&block[direct_compare as usize]);
                            if let Some(bound) =
                                compare_text.get(1).and_then(|text| try_immediate(text))
                            {
                                direct_count =
                                    Some(entry_count_for_guard(block, direct_compare, bound));
                            }
                        }
                    }

                    let direct_scale = parse_add_entry_scale(add_instruction, 1);
                    if let Some(count) = direct_count {
                        if count > 0 && count <= 4096 && matches!(direct_scale, 4 | 8 | 16) {
                            let direct_bias = match known_bound {
                                Some(bound) => bound.bias,
                                None if direct_compare >= 0 => {
                                    resolve_bias(block, direct_compare, flow)
                                }
                                None => 0,
                            };
                            return Some(TableShape {
                                branch_address: branch.address,
                                table_address: direct_base,
                                jump_base: direct_base,
                                entry_count: count,
                                case_bias: direct_bias,
                                entry_width: direct_scale,
                                signed_entries: false,
                                table_register: None,
                                entry_scale: direct_scale,
                                is_absolute_pointer: false,
                                is_direct_branch_slots: true,
                            });
                        }
                    }

                    return None;
                }
            }
        }

        if load < 0 {
            return None;
        }

        let Some(table_register) = base_register(&block[load as usize]) else {
            return None;
        };

        let mut count = known_bound.map(|bound| bound.count);
        let mut compare: i32 = -1;
        if count.is_none() {
            let index_register = load_index_register(&block[load as usize]);
            compare = find_matching_compare(block, load, index_register.as_deref(), &compares);
            if compare >= 0 {
                let compare_text = texts(&block[compare as usize]);
                if let Some(bound) = compare_text.get(1).and_then(|text| try_immediate(text)) {
                    count = Some(entry_count_for_guard(block, compare, bound));
                }
            }
        }

        let count = count?;
        if !(count > 0 && count <= 4096) {
            return None;
        }

        let load_instruction = &block[load as usize];
        let load_text = texts(load_instruction);
        let loaded = load_instruction.normalized_mnemonic();
        let mut is_absolute_pointer = false;
        let mut entry_scale = 1i32;
        let entry_width: i32;
        let signed_entries: bool;

        if loaded == "ldr" {
            let dest_text = load_text
                .first()
                .map(|text| text.trim().to_string())
                .unwrap_or_default();
            let is64_bit_load = dest_text.starts_with('x') || dest_text.starts_with('X');
            if is64_bit_load
                && same_register(&dest_text, &branch_register)
                && jump_base.is_none()
                && add_after_load < 0
            {
                is_absolute_pointer = true;
                entry_width = 8;
                signed_entries = false;
                entry_scale = 1;
            } else if !is64_bit_load {
                entry_width = 4;
                signed_entries = false;
            } else {
                return None;
            }
        } else {
            entry_width = match loaded.as_str() {
                "ldrh" | "ldrsh" => 2,
                "ldrsw" => 4,
                _ => 1,
            };
            signed_entries = matches!(loaded.as_str(), "ldrsb" | "ldrsh" | "ldrsw");
        }

        // 无 adr 时：仅接受 64 位绝对指针表或表基址相对偏移表（add xB, xT, xE [, lsl #s]）。
        let resolved_jump_base = jump_base.unwrap_or(0);
        if !is_absolute_pointer && jump_base.is_none() {
            if add_after_load < 0 {
                return None;
            }

            let add_instruction = &block[add_after_load as usize];
            let add_text = texts(add_instruction);
            let uses_table_base = add_text.len() >= 3
                && (same_register(&add_text[1], &table_register)
                    || same_register(&add_text[2], &table_register));
            if !uses_table_base {
                return None;
            }

            entry_scale = parse_add_entry_scale(add_instruction, 1);
        } else if !is_absolute_pointer && add_after_load >= 0 {
            // AArch64 `add xB, xB, xE` 无移位时缩放必为 1（字节偏移表），带 `lsl #2` /
            // `uxtw #2` / `sxtw #2` 才是 4。
            entry_scale = parse_add_entry_scale(&block[add_after_load as usize], 1);
        }

        // 表基址：取数指令基址寄存器在它之前最后一次的 adrp/add（或 GOT 间接加载）。
        let (table, written) = page_address_before(block, load, &table_register, image);
        if written && table.is_none() {
            return None;
        }

        let table_bias = match known_bound {
            Some(bound) => bound.bias,
            None if compare >= 0 => resolve_bias(block, compare, flow),
            None => 0,
        };

        Some(TableShape {
            branch_address: branch.address,
            table_address: table.unwrap_or(0),
            jump_base: resolved_jump_base,
            entry_count: count,
            case_bias: table_bias,
            entry_width,
            signed_entries,
            table_register: Some(table_register),
            entry_scale,
            is_absolute_pointer,
            is_direct_branch_slots: false,
        })
    }
}

/// `TableShape`。
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TableShape {
    /// `table_address` 为 0 表示窗口里没有 `adrp/add`，要按 `table_register` 回头找。
    pub branch_address: u64,
    pub table_address: u64,
    pub jump_base: u64,
    pub entry_count: i32,
    pub case_bias: i64,
    pub entry_width: i32,
    pub signed_entries: bool,
    pub table_register: Option<String>,
    pub entry_scale: i32,
    pub is_absolute_pointer: bool,
    pub is_direct_branch_slots: bool,
}

impl TableShape {
    pub fn new(
        branch_address: u64,
        table_address: u64,
        jump_base: u64,
        entry_count: i32,
        case_bias: i64,
    ) -> Self {
        Self {
            branch_address,
            table_address,
            jump_base,
            entry_count,
            case_bias,
            entry_width: 1,
            signed_entries: false,
            table_register: None,
            entry_scale: 4,
            is_absolute_pointer: false,
            is_direct_branch_slots: false,
        }
    }
}

/// 沿控制流找到的索引上界：`cmp` 的立即数 + 1 与 case 偏置。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlowBound {
    pub count: i32,
    pub bias: i64,
}

impl FlowBound {
    pub fn new(count: i32, bias: i64) -> Self {
        Self { count, bias }
    }
}

fn read_entry(entries: &[u8], offset: usize, width: i32, signed: bool) -> i64 {
    match width {
        1 => {
            let value = entries.get(offset).copied().unwrap_or(0);
            if signed {
                value as i8 as i64
            } else {
                i64::from(value)
            }
        }
        2 => match entries.get(offset..offset + 2) {
            Some(slice) => {
                let bytes = [slice[0], slice[1]];
                if signed {
                    i64::from(i16::from_le_bytes(bytes))
                } else {
                    i64::from(u16::from_le_bytes(bytes))
                }
            }
            None => 0,
        },
        8 => match entries.get(offset..offset + 8) {
            Some(slice) => {
                let mut bytes = [0u8; 8];
                bytes.copy_from_slice(slice);
                i64::from_le_bytes(bytes)
            }
            None => 0,
        },
        _ => match entries.get(offset..offset + 4) {
            Some(slice) => {
                let bytes = [slice[0], slice[1], slice[2], slice[3]];
                if signed {
                    i64::from(i32::from_le_bytes(bytes))
                } else {
                    i64::from(u32::from_le_bytes(bytes))
                }
            }
            None => 0,
        },
    }
}

/// `register` 在 `end`（不含）之前最后一次的定义求出的地址：支持 `adrp/add`、`adr`
/// 以及 GOT 间接取表基址（`adrp xT, got_page; ldr xT, [xT, #got_off]`）。
/// 返回 `(address, written)`。
fn page_address_before(
    instructions: &[DecodedInstruction],
    end: i32,
    register: &str,
    image: Option<&ElfImage>,
) -> (Option<u64>, bool) {
    let mut written = false;
    let mut offset: Option<u64> = None;
    for index in (0..end).rev() {
        let instruction = &instructions[index as usize];
        if !writes_register(instruction, register) {
            continue;
        }

        written = true;
        let text = texts(instruction);
        let mnemonic = instruction.normalized_mnemonic();
        if offset.is_none()
            && mnemonic == "add"
            && text.len() >= 3
            && same_register(&text[1], register)
            && try_immediate(&text[2]).is_some()
        {
            offset = try_immediate(&text[2]);
            continue;
        }

        if mnemonic == "adr" && text.len() >= 2 && try_immediate(&text[1]).is_some() {
            let direct = try_immediate(&text[1]).unwrap_or(0);
            return (try_add_uint64(direct, offset.unwrap_or(0)), written);
        }

        if mnemonic == "adrp" && text.len() >= 2 && try_immediate(&text[1]).is_some() {
            let page = try_immediate(&text[1]).unwrap_or(0);
            return (try_add_uint64(page, offset.unwrap_or(0)), written);
        }

        // GOT 间接跳转表基址：`adrp xT, got_page; ldr xT, [xT, #got_off]`。
        if mnemonic == "ldr" {
            if let Some(image) = image {
                if let Some(got_base) = base_register(instruction) {
                    let got_memory = instruction
                        .operands
                        .iter()
                        .find(|operand| operand.kind == OperandKind::Memory)
                        .and_then(|operand| operand.memory.as_ref())
                        .filter(|memory| memory.index.is_none());
                    if let Some(got_memory) = got_memory {
                        let (got_page, _) =
                            page_address_before(instructions, index, &got_base, Some(image));
                        if let Some(got_page) = got_page {
                            let got_slot =
                                (got_page as i64).wrapping_add(got_memory.displacement) as u64;
                            if let Some(table_address) = image.try_get_relocation_target(got_slot) {
                                return (
                                    try_add_uint64(table_address, offset.unwrap_or(0)),
                                    written,
                                );
                            }
                        }
                    }
                }
            }
        }

        return (None, written);
    }

    (None, written)
}

/// case 值的偏置：比较寄存器在 `cmp` 之前最后一次的定义是 `sub/add #k {, lsl #12}` 或
/// 超过 12 位的寄存器常量偏置（`movz/movk wK, #imm; sub wI, wX, wK`）；寄存器之间的
/// `mov` 顺着追。严格限制在当前基本块内回溯：遇到分支/返回/调用或 CFG 汇合点立即停止，
/// 绝不跨基本块把无关块的 sub/add 算成 CaseBias。
fn index_bias(
    block: &[DecodedInstruction],
    compare: i32,
    is_join_point: Option<&dyn Fn(i32) -> bool>,
) -> i64 {
    let mut register = texts(&block[compare as usize])
        .first()
        .cloned()
        .unwrap_or_default();

    for index in (0..compare).rev() {
        if is_join_point.is_some_and(|callback| callback(index + 1)) {
            return 0;
        }

        let instruction = &block[index as usize];
        if Arm64InstructionClassifier::classify(instruction) != Arm64FlowInstructionKind::Normal {
            return 0;
        }

        if !writes_register(instruction, &register) {
            continue;
        }

        let text = texts(instruction);
        let shift = if text.len() >= 4 && text[3].eq_ignore_ascii_case("lsl #12") {
            12
        } else {
            0
        };
        let mnemonic = instruction.normalized_mnemonic();

        if matches!(mnemonic.as_str(), "sub" | "subs") && text.len() >= 3 {
            if let Some(subtracted) = try_immediate(&text[2]) {
                if subtracted <= ((i64::MAX as u64) >> shift) {
                    return (subtracted << shift) as i64;
                }
            }

            if is_general_register(&text[2]) {
                if let Some(value) =
                    try_resolve_register_constant(block, index, &text[2], is_join_point)
                {
                    return value;
                }
            }
        }

        if matches!(mnemonic.as_str(), "add" | "adds") && text.len() >= 3 {
            if let Some(added) = try_immediate(&text[2]) {
                if added <= ((i64::MAX as u64) >> shift) {
                    return -((added << shift) as i64);
                }
            }

            if is_general_register(&text[2]) {
                if let Some(value) =
                    try_resolve_register_constant(block, index, &text[2], is_join_point)
                {
                    if value != i64::MIN {
                        return -value;
                    }
                }
            }
        }

        if mnemonic == "mov" && text.len() >= 2 && is_general_register(&text[1]) {
            register = text[1].clone();
            continue;
        }

        return 0;
    }

    0
}

fn try_resolve_register_constant(
    block: &[DecodedInstruction],
    before_index: i32,
    register: &str,
    is_join_point: Option<&dyn Fn(i32) -> bool>,
) -> Option<i64> {
    let mut movks: Vec<(u64, i32)> = Vec::new();
    for i in (0..before_index).rev() {
        if is_join_point.is_some_and(|callback| callback(i + 1)) {
            return None;
        }

        let ins = &block[i as usize];
        if Arm64InstructionClassifier::classify(ins) != Arm64FlowInstructionKind::Normal {
            return None;
        }
        if !writes_register(ins, register) {
            continue;
        }

        let mnemonic = ins.normalized_mnemonic();
        let text = texts(ins);
        if mnemonic == "movk" && text.len() >= 2 && try_immediate(&text[1]).is_some() {
            let k_imm = try_immediate(&text[1]).unwrap_or(0);
            let k_shift = if text.len() >= 3 {
                parse_shift_amount(&text[2])
            } else {
                0
            };
            movks.push((k_imm & 0xFFFF, k_shift));
            continue;
        }

        if matches!(mnemonic.as_str(), "mov" | "movz" | "movn") && text.len() >= 2 {
            if let Some(base_val) = try_immediate_signed(&text[1]) {
                let b_shift = if text.len() >= 3 {
                    parse_shift_amount(&text[2])
                } else {
                    0
                };
                let mut acc = if mnemonic == "movn" {
                    !((base_val as u64) << b_shift)
                } else {
                    (base_val as u64) << b_shift
                };
                for &(imm, sh) in movks.iter().rev() {
                    acc = (acc & !(0xFFFFu64 << sh)) | (imm << sh);
                }

                let value = if register.starts_with('w') || register.starts_with('W') {
                    i64::from(acc as u32 as i32)
                } else {
                    acc as i64
                };
                return Some(value);
            }
        }

        return None;
    }

    None
}

fn parse_shift_amount(text: &str) -> i32 {
    let Some(hash) = text.find('#') else {
        return 0;
    };

    let number = text[hash + 1..].trim();
    let parsed = if number.len() >= 2 && number[..2].eq_ignore_ascii_case("0x") {
        i32::from_str_radix(&number[2..], 16)
    } else {
        number.parse::<i32>()
    };

    match parsed {
        Ok(shift) if (0..64).contains(&shift) => shift,
        _ => 0,
    }
}

fn try_immediate_signed(text: &str) -> Option<i64> {
    let mut span = text.trim();
    if let Some(rest) = span.strip_prefix('#') {
        span = rest;
    }

    let negative = span.starts_with('-');
    if negative {
        span = &span[1..];
    }

    if span.len() >= 2 && span[..2].eq_ignore_ascii_case("0x") {
        if let Ok(hex) = u64::from_str_radix(&span[2..], 16) {
            let value = hex as i64;
            return Some(if negative {
                value.wrapping_neg()
            } else {
                value
            });
        }
    }

    if let Ok(dec) = span.parse::<i64>() {
        return Some(if negative { -dec } else { dec });
    }

    None
}

/// 这条指令写不写 `register`（w/x 同号算同一个）：目的寄存器是第一个操作数，成对取数还
/// 写第二个；独占存写状态寄存器 Operands[0]，LSE 原子读写写 Operands[1]；存储、比较、
/// 测试、分支、返回、屏障不写目标寄存器。
fn writes_register(instruction: &DecodedInstruction, register: &str) -> bool {
    let mnemonic = instruction.normalized_mnemonic();
    if matches!(
        mnemonic.as_str(),
        "cmp"
            | "cmn"
            | "tst"
            | "ccmp"
            | "ccmn"
            | "fcmp"
            | "fcmpe"
            | "fccmp"
            | "fccmpe"
            | "prfm"
            | "ret"
            | "retaa"
            | "retab"
            | "msr"
            | "dc"
            | "ic"
            | "at"
            | "tlbi"
            | "setf8"
            | "setf16"
            | "rmif"
            | "cfinv"
            | "axflag"
            | "xaflag"
            | "nop"
            | "yield"
            | "dmb"
            | "dsb"
            | "isb"
            | "clrex"
            | "b"
            | "bl"
            | "br"
            | "blr"
            | "braa"
            | "brab"
            | "braaz"
            | "brabz"
            | "blraa"
            | "blrab"
            | "blraaz"
            | "blrabz"
            | "brk"
            | "bti"
    ) || mnemonic.starts_with("b.")
        || mnemonic.starts_with("bc.")
        || mnemonic.starts_with("tb")
        || mnemonic.starts_with("cb")
        || instruction.operands.is_empty()
    {
        return false;
    }

    let text = texts(instruction);
    if mnemonic.starts_with("stxr")
        || mnemonic.starts_with("stlxr")
        || matches!(mnemonic.as_str(), "stxp" | "stlxp")
    {
        return text
            .first()
            .is_some_and(|first| same_register(first, register));
    }

    if mnemonic.starts_with("st") {
        return false;
    }

    if mnemonic.starts_with("ldadd")
        || mnemonic.starts_with("ldclr")
        || mnemonic.starts_with("ldeor")
        || mnemonic.starts_with("ldset")
        || mnemonic.starts_with("ldsmax")
        || mnemonic.starts_with("ldsmin")
        || mnemonic.starts_with("ldumax")
        || mnemonic.starts_with("ldumin")
        || mnemonic.starts_with("swp")
    {
        return text
            .get(1)
            .is_some_and(|second| same_register(second, register));
    }

    if text
        .first()
        .is_some_and(|first| same_register(first, register))
    {
        return true;
    }

    (mnemonic.starts_with("ldp") || matches!(mnemonic.as_str(), "ldnp" | "ldxp" | "ldaxp"))
        && text
            .get(1)
            .is_some_and(|second| same_register(second, register))
}

fn texts(instruction: &DecodedInstruction) -> Vec<String> {
    instruction
        .operands
        .iter()
        .map(|operand| operand.text.clone().unwrap_or_default())
        .collect()
}

/// 通用寄存器 `wN` / `xN`（N 为 0–30）。
fn is_general_register(text: &str) -> bool {
    register_number(text).is_some()
}

/// 同一个通用寄存器：`w8` 与 `x8` 是同一个（写 w 清零高 32 位）。
fn same_register(left: &str, right: &str) -> bool {
    match (register_number(left), register_number(right)) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

fn register_number(text: &str) -> Option<i32> {
    let span = text.trim();
    let mut chars = span.chars();
    let first = chars.next()?;
    if !matches!(first, 'w' | 'x' | 'W' | 'X') {
        return None;
    }

    let rest = &span[first.len_utf8()..];
    if rest.is_empty() || !rest.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }

    let number = rest.parse::<i32>().ok()?;
    (number <= 30).then_some(number)
}

/// `[x24, x11, lsl #1]` 里的基址寄存器。
fn base_register(load: &DecodedInstruction) -> Option<String> {
    for operand in &load.operands {
        let text = operand.text.clone().unwrap_or_default();
        if !text.starts_with('[') {
            continue;
        }

        let inner = text.trim_start_matches('[').trim_end_matches(']');
        let register = match inner.find(',') {
            Some(comma) => inner[..comma].trim(),
            None => inner.trim(),
        };
        return (!register.is_empty()).then(|| register.to_string());
    }

    None
}

/// 判断 `ldr` 是否是带索引寄存器的查表加载（`[xT, xIdx, lsl #N]`），排除普通常量位移加载。
fn is_indexed_table_load(instruction: &DecodedInstruction) -> bool {
    for operand in &instruction.operands {
        if operand
            .memory
            .as_ref()
            .is_some_and(|memory| memory.base.is_some() && memory.index.is_some())
        {
            return true;
        }

        let text = operand.text.clone().unwrap_or_default();
        if !text.starts_with('[') {
            continue;
        }

        let inner = text.trim_start_matches('[').trim_end_matches(']');
        let parts: Vec<&str> = inner.split(',').collect();
        if parts.len() >= 2 && is_general_register(parts[1]) {
            return true;
        }
    }

    false
}

/// 按紧跟在 `cmp` 后的守卫分支决定表项个数：
/// `b.hs / b.cs / b.ge / b.lo / b.cc / b.lt` 对应 `[0, bound)`（共 `bound` 项）；
/// `b.hi / b.gt / b.ls / b.le` 或未观察到守卫时沿用 `[0, bound]`（共 `bound + 1` 项）。
fn entry_count_for_guard(
    instructions: &[DecodedInstruction],
    compare_index: i32,
    bound: u64,
) -> i32 {
    if bound > 4096 {
        return 0;
    }

    let mut index = compare_index + 1;
    while index < instructions.len() as i32 && index <= compare_index + 3 {
        let mnemonic = instructions[index as usize].normalized_mnemonic();
        if matches!(
            mnemonic.as_str(),
            "b.hs"
                | "b.cs"
                | "b.ge"
                | "b.lo"
                | "b.cc"
                | "b.lt"
                | "bc.hs"
                | "bc.cs"
                | "bc.ge"
                | "bc.lo"
                | "bc.cc"
                | "bc.lt"
        ) {
            return bound as i32;
        }

        if matches!(
            mnemonic.as_str(),
            "b.hi" | "b.gt" | "b.ls" | "b.le" | "bc.hi" | "bc.gt" | "bc.ls" | "bc.le"
        ) {
            return bound as i32 + 1;
        }

        if matches!(mnemonic.as_str(), "cmp" | "cmn" | "tst" | "adds" | "subs") {
            break;
        }

        index += 1;
    }

    bound as i32 + 1
}

/// `[x24, x11, lsl #1]` 里的索引寄存器。
fn load_index_register(load: &DecodedInstruction) -> Option<String> {
    for operand in &load.operands {
        if let Some(index) = operand
            .memory
            .as_ref()
            .and_then(|memory| memory.index.as_ref())
        {
            return Some(index.canonical_name());
        }

        let text = operand.text.clone().unwrap_or_default();
        if !text.starts_with('[') {
            continue;
        }

        let inner = text.trim_start_matches('[').trim_end_matches(']');
        let parts: Vec<&str> = inner.split(',').collect();
        if parts.len() >= 2 && is_general_register(parts[1]) {
            return Some(parts[1].trim().to_string());
        }
    }

    None
}

/// 在窗口内顺着简单搬运/零扩展追踪索引寄存器，找最后一条真正约束该索引寄存器的 `cmp`。
fn find_matching_compare(
    block: &[DecodedInstruction],
    use_index: i32,
    index_register: Option<&str>,
    compares: &[i32],
) -> i32 {
    if compares.is_empty() {
        return -1;
    }

    let Some(index_register) = index_register.filter(|register| !register.is_empty()) else {
        return compares[compares.len() - 1];
    };

    // 顺着定义追踪 indexRegister 的等价源寄存器集合（如 `mov x8, x9`、`ubfx/and/uxtw` 等）。
    let mut aliases: HashSet<i32> = HashSet::new();
    if let Some(start_number) = register_number(index_register) {
        aliases.insert(start_number);
    }

    let mut current = index_register.to_string();
    for i in (0..use_index).rev() {
        let ins = &block[i as usize];
        if !writes_register(ins, &current) {
            continue;
        }

        let mnemonic = ins.normalized_mnemonic();
        let t = texts(ins);
        if matches!(
            mnemonic.as_str(),
            "mov"
                | "uxtw"
                | "sxtw"
                | "uxtb"
                | "uxth"
                | "sxtb"
                | "sxth"
                | "ubfx"
                | "sbfx"
                | "ubfiz"
                | "and"
        ) && t.len() >= 2
        {
            if let Some(source_number) = register_number(&t[1]) {
                aliases.insert(source_number);
                current = t[1].clone();
                continue;
            }
        }

        break;
    }

    // 从后往前选最后一条（位于 useIndex 之前）匹配索引寄存器或其别名的 cmp，避免调度进来的
    // 无关 `cmp x19, #0` 截断 switch。
    for &cmp_index in compares.iter().rev() {
        if cmp_index >= use_index {
            continue;
        }

        let cmp_text = texts(&block[cmp_index as usize]);
        if let Some(first) = cmp_text.first() {
            if let Some(cmp_register) = register_number(first) {
                if aliases.contains(&cmp_register) {
                    return cmp_index;
                }
            }
        }
    }

    // 若窗口内未追踪到显式别名，仅在没有更早的无关 cmp 干扰（仅剩 1 条 cmp 且位于
    // useIndex 之前）时回退。
    let before_use: Vec<i32> = compares
        .iter()
        .copied()
        .filter(|compare| *compare < use_index)
        .collect();
    if before_use.len() == 1 {
        before_use[0]
    } else {
        -1
    }
}

fn resolve_bias(
    block: &[DecodedInstruction],
    compare: i32,
    flow: Option<&InstructionFlow<'_>>,
) -> i64 {
    let local = index_bias(block, compare, None);
    if local != 0 || flow.is_none() {
        return local;
    }

    flow.unwrap()
        .index_bias_at_address(block[compare as usize].address)
}

fn parse_add_entry_scale(add_instruction: &DecodedInstruction, default_scale: i32) -> i32 {
    let modifier = Arm64LiftContext::extract_register_modifier(&add_instruction.operands);
    if !modifier.is_none() && (0..=4).contains(&modifier.amount) {
        return 1 << modifier.amount;
    }

    let text = match add_instruction.operand_text.as_deref() {
        Some(text) if !text.trim().is_empty() => text.to_string(),
        _ => add_instruction
            .operands
            .iter()
            .map(|operand| operand.text.clone().unwrap_or_default())
            .collect::<Vec<String>>()
            .join(", "),
    };

    if !text.trim().is_empty() {
        if let Some(hash) = text.rfind('#') {
            let raw = text[hash + 1..].trim();
            let parsed = if raw.len() >= 2 && raw[..2].eq_ignore_ascii_case("0x") {
                i32::from_str_radix(&raw[2..], 16)
            } else {
                raw.parse::<i32>()
            };
            if let Ok(shift) = parsed {
                if (0..=4).contains(&shift) {
                    return 1 << shift;
                }
            }
        }
    }

    default_scale
}

/// `InstructionSubstitutions.IsIslandAddress` (the substitution module is not
/// ported yet, so the two-line constant lives here).
fn is_island_address(address: u64) -> bool {
    address >= (1u64 << 44)
}

/// 方法指令上的控制流（还没切块）：顺序落下 + 直接分支。到达定义按路径走，不按地址：
/// 地址顺序不是控制流顺序，`adrp` 可能排在 `br` 之后，`cmp` 可能隔着别的 `br`。所有
/// 路径的答案一致才算数。
struct InstructionFlow<'a> {
    instructions: &'a [DecodedInstruction],
    image: Option<&'a ElfImage>,
    index_by_address: HashMap<u64, usize>,
    jumps_to: HashMap<usize, Vec<usize>>,
}

impl<'a> InstructionFlow<'a> {
    const MAXIMUM_VISITED: usize = 4096;

    fn new(instructions: &'a [DecodedInstruction], image: Option<&'a ElfImage>) -> Self {
        let mut index_by_address: HashMap<u64, usize> = HashMap::new();
        for (index, instruction) in instructions.iter().enumerate() {
            index_by_address.insert(instruction.address, index);
        }

        let mut jumps_to: HashMap<usize, Vec<usize>> = HashMap::new();
        for (index, instruction) in instructions.iter().enumerate() {
            let kind = Arm64InstructionClassifier::classify(instruction);
            if matches!(
                kind,
                Arm64FlowInstructionKind::Conditional | Arm64FlowInstructionKind::DirectBranch
            ) {
                if let Some(target) = Arm64InstructionClassifier::get_target(instruction) {
                    if let Some(&destination) = index_by_address.get(&target) {
                        jumps_to.entry(destination).or_default().push(index);
                    }
                }
            }
        }

        Self {
            instructions,
            image,
            index_by_address,
            jumps_to,
        }
    }

    fn predecessors(&self, index: usize) -> Vec<usize> {
        let mut result = Vec::new();

        // 仅在同一代码区域且正向合理间距内才存在直落前驱，避免拼接进来的外联岛/克隆块与
        // 主方法间伪造直落边。
        if index > 0 {
            let previous_kind = Arm64InstructionClassifier::classify(&self.instructions[index - 1]);
            if !matches!(
                previous_kind,
                Arm64FlowInstructionKind::DirectBranch
                    | Arm64FlowInstructionKind::IndirectBranch
                    | Arm64FlowInstructionKind::Return
            ) {
                let previous = &self.instructions[index - 1];
                let current = &self.instructions[index];
                if current.address >= previous.next_address()
                    && current.address - previous.next_address() < 0x10000
                    && is_island_address(previous.address) == is_island_address(current.address)
                {
                    result.push(index - 1);
                }
            }
        }

        if let Some(sources) = self.jumps_to.get(&index) {
            result.extend(sources.iter().copied());
        }

        result
    }

    /// 从 `branch` 往回，每条路径上最后一次写标志位都是同一条 `cmp wI, #imm`。调用、
    /// 别的写标志指令、走到入口都算没找到。
    fn bound_reaching(&self, branch: u64) -> Option<FlowBound> {
        let start = *self.index_by_address.get(&branch)?;

        let mut found: Option<usize> = None;
        let mut seen: HashSet<usize> = HashSet::new();
        let mut pending: Vec<usize> = Vec::new();
        for predecessor in self.predecessors(start) {
            pending.push(predecessor);
        }
        if pending.is_empty() {
            return None;
        }

        while let Some(index) = pending.pop() {
            if !seen.insert(index) {
                continue;
            }

            if seen.len() > Self::MAXIMUM_VISITED {
                return None;
            }

            let instruction = &self.instructions[index];
            if matches!(
                Arm64InstructionClassifier::classify(instruction),
                Arm64FlowInstructionKind::DirectCall | Arm64FlowInstructionKind::IndirectCall
            ) {
                return None;
            }

            if writes_flags(instruction) {
                let text = texts(instruction);
                let mnemonic = instruction.normalized_mnemonic();
                let is_cmp_imm =
                    mnemonic == "cmp" && text.len() >= 2 && try_immediate(&text[1]).is_some();
                let is_subs_imm =
                    mnemonic == "subs" && text.len() >= 3 && try_immediate(&text[2]).is_some();
                if (!is_cmp_imm && !is_subs_imm) || found.is_some_and(|other| other != index) {
                    return None;
                }

                found = Some(index);
                continue;
            }

            let predecessors = self.predecessors(index);
            let predecessor_count = predecessors.len();
            for predecessor in predecessors {
                pending.push(predecessor);
            }

            if predecessor_count == 0 {
                return None;
            }
        }

        let compare = found?;
        let compare_texts = texts(&self.instructions[compare]);
        let imm_text = if self.instructions[compare].normalized_mnemonic() == "subs"
            && compare_texts.len() >= 3
        {
            compare_texts.get(2)
        } else {
            compare_texts.get(1)
        };

        let bound = try_immediate(imm_text?)?;
        if bound >= 4096 {
            return None;
        }

        Some(FlowBound {
            count: entry_count_for_guard(self.instructions, compare as i32, bound),
            bias: self.index_bias_reaching(compare),
        })
    }

    /// 跨基本块到达定义解析跳转表索引偏置（`sub w8, w0, #bias` / `add w8, w0, #neg`）：
    /// Clang 常在 `sub w8, w0, #bias` 与 `cmp w8, #N; b.hi default` 之间插入空判/守卫
    /// 分支，单块回扫在块边界截断返回 0 会造成静默偏移错 case。本方法沿 CFG 前驱工作表
    /// 跨块回溯，要求所有到达路径给出一致偏置（任一路径冲突或未定义则保守退回 0）。
    fn index_bias_reaching(&self, compare_index: usize) -> i64 {
        if compare_index >= self.instructions.len() {
            return 0;
        }

        let compare_instruction = &self.instructions[compare_index];
        let compare_texts = texts(compare_instruction);
        if compare_texts.is_empty() {
            return 0;
        }

        // `subs wDst, wSrc, #imm` 首操作数是目标寄存器，比较源是 compareTexts[1]；
        // `cmp wSrc, #imm` 首操作数即比较源。
        let initial_register = if matches!(
            compare_instruction.normalized_mnemonic().as_str(),
            "subs" | "adds"
        ) && compare_texts.len() >= 3
        {
            compare_texts[1].clone()
        } else {
            compare_texts[0].clone()
        };

        let mut agreed_bias: Option<i64> = None;
        let mut visited: HashSet<(usize, String)> = HashSet::new();
        let mut pending: Vec<(usize, String)> = Vec::new();
        for predecessor in self.predecessors(compare_index) {
            pending.push((predecessor, initial_register.clone()));
        }

        if pending.is_empty() {
            return 0;
        }

        while let Some((index, register)) = pending.pop() {
            if !visited.insert((index, register.clone())) {
                continue;
            }

            if visited.len() > Self::MAXIMUM_VISITED {
                return 0;
            }

            let instruction = &self.instructions[index];
            let callee_saved = matches!(register_number(&register), Some(19..=29));
            if !callee_saved
                && matches!(
                    Arm64InstructionClassifier::classify(instruction),
                    Arm64FlowInstructionKind::DirectCall | Arm64FlowInstructionKind::IndirectCall
                )
            {
                return 0;
            }

            if writes_register(instruction, &register) {
                let text = texts(instruction);
                let shift = if text.len() >= 4 && text[3].eq_ignore_ascii_case("lsl #12") {
                    12
                } else {
                    0
                };
                let mnemonic = instruction.normalized_mnemonic();
                let path_bias: i64;

                if matches!(mnemonic.as_str(), "sub" | "subs") && text.len() >= 3 {
                    if let Some(subtracted) = try_immediate(&text[2]) {
                        if subtracted <= ((i64::MAX as u64) >> shift) {
                            path_bias = (subtracted << shift) as i64;
                        } else {
                            return 0;
                        }
                    } else if is_general_register(&text[2]) {
                        match try_resolve_register_constant(
                            self.instructions,
                            index as i32,
                            &text[2],
                            None,
                        ) {
                            Some(value) => path_bias = value,
                            None => return 0,
                        }
                    } else {
                        return 0;
                    }
                } else if matches!(mnemonic.as_str(), "add" | "adds") && text.len() >= 3 {
                    if let Some(added) = try_immediate(&text[2]) {
                        if added <= ((i64::MAX as u64) >> shift) {
                            path_bias = -((added << shift) as i64);
                        } else {
                            return 0;
                        }
                    } else if is_general_register(&text[2]) {
                        match try_resolve_register_constant(
                            self.instructions,
                            index as i32,
                            &text[2],
                            None,
                        ) {
                            Some(value) if value != i64::MIN => path_bias = -value,
                            _ => return 0,
                        }
                    } else {
                        return 0;
                    }
                } else if matches!(mnemonic.as_str(), "mov" | "uxtw")
                    && text.len() >= 2
                    && is_general_register(&text[1])
                {
                    for predecessor in self.predecessors(index) {
                        pending.push((predecessor, text[1].clone()));
                    }

                    continue;
                } else {
                    return 0;
                }

                if let Some(previous) = agreed_bias {
                    if previous != path_bias {
                        return 0;
                    }
                }

                agreed_bias = Some(path_bias);
                continue;
            }

            let predecessors = self.predecessors(index);
            let predecessor_count = predecessors.len();
            for predecessor in predecessors {
                pending.push((predecessor, register.clone()));
            }

            if predecessor_count == 0 {
                return 0;
            }
        }

        agreed_bias.unwrap_or(0)
    }

    fn index_bias_at_address(&self, compare_address: u64) -> i64 {
        match self.index_by_address.get(&compare_address) {
            Some(&index) => self.index_bias_reaching(index),
            None => 0,
        }
    }

    fn writes_flags(instruction: &DecodedInstruction) -> bool {
        matches!(
            instruction.normalized_mnemonic().as_str(),
            "cmp"
                | "cmn"
                | "tst"
                | "ccmp"
                | "ccmn"
                | "fcmp"
                | "fcmpe"
                | "fccmp"
                | "fccmpe"
                | "adds"
                | "subs"
                | "ands"
                | "bics"
                | "adcs"
                | "sbcs"
                | "negs"
                | "ngcs"
        )
    }

    /// `address` 之前（按控制流）基址寄存器的到达定义：每条路径上最后一次写都得是同一对
    /// `adrp/add`。x19–x29 跨调用不变（AAPCS64；省帧指针时 x29 就是普通的被调保存寄存器），
    /// 别的寄存器遇到调用算没找到。
    fn page_address_reaching(&self, address: u64, register: &str) -> Option<u64> {
        let start = *self.index_by_address.get(&address)?;

        let mut found: Option<u64> = None;
        let mut seen: HashSet<usize> = HashSet::new();
        let mut pending: Vec<usize> = Vec::new();
        for predecessor in self.predecessors(start) {
            pending.push(predecessor);
        }
        let callee_saved = matches!(register_number(register), Some(19..=29));

        while let Some(index) = pending.pop() {
            if !seen.insert(index) {
                continue;
            }

            if seen.len() > Self::MAXIMUM_VISITED {
                return None;
            }

            let instruction = &self.instructions[index];
            if !callee_saved
                && matches!(
                    Arm64InstructionClassifier::classify(instruction),
                    Arm64FlowInstructionKind::DirectCall | Arm64FlowInstructionKind::IndirectCall
                )
            {
                return None;
            }

            if writes_register(instruction, register) {
                let (value, _) =
                    page_address_before(self.instructions, index as i32 + 1, register, self.image);
                let value = value?;
                if found.is_some_and(|other| other != value) {
                    return None;
                }

                found = Some(value);
                continue;
            }

            // 没有前驱的只可能是入口（没定义就读，不认），或还没解出的跳转表目标、落地点
            // （这条路径答不了，答案靠别的路径和读表自证）。
            let predecessors = self.predecessors(index);
            let predecessor_count = predecessors.len();
            for predecessor in predecessors {
                pending.push(predecessor);
            }

            if predecessor_count == 0 && index == 0 {
                return None;
            }
        }

        found
    }
}

fn writes_flags(instruction: &DecodedInstruction) -> bool {
    InstructionFlow::writes_flags(instruction)
}

fn try_immediate(text: &str) -> Option<u64> {
    let mut span = text.trim();
    if let Some(rest) = span.strip_prefix('#') {
        span = rest;
    }

    if span.starts_with('-') {
        return None;
    }

    if span.len() >= 2 && span[..2].eq_ignore_ascii_case("0x") {
        u64::from_str_radix(&span[2..], 16).ok()
    } else {
        span.parse::<u64>().ok()
    }
}
