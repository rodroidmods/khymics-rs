//! Port of `Khymics.Decompiler/Disassembly/NoReturnAnalysis.cs`.
//!
//! 证明哪些函数不可能正常返回。这是纯目标侧事实：只看指令与 `.eh_frame` 给出的
//! 函数边界，不依赖符号名，也不给任何 helper 猜语义。
//!
//! 一个函数"可能返回"当且仅当从入口可以到达下列之一：
//! - `ret` / `eret`；
//! - `br`（间接跳转，目标未知，可能跳到会返回的函数）；
//! - 越出函数边界的跳转，且目标函数可能返回；
//! - 在**非调用**指令之后掉出函数尾（边界可疑，保守处理）。
//!
//! 紧跟在 `bl`/`blr` 之后掉出函数尾**不算**返回：那里既没有 epilogue 也没有
//! `ret`，控制流不可能沿正常路径回到调用者。这正是编译器为 noreturn 调用生成的收尾。

use std::collections::{HashMap, HashSet, VecDeque};

use indexmap::IndexMap;

use super::aarch32::decoder::ExarmoArm32Decoder;
use super::instruction_model::{ConditionCode, DecodedInstruction, IInstructionDecoder, OperandKind};
use super::raw_arm64_decoder::{RawArm64Decoder, RawControlFlow};
use crate::binary::eh_frame_reader::EhFrameReader;
use crate::binary::elf_image::ElfImage;
use crate::binary::elf_models::ElfMachine;
use crate::binary::lsda_reader::LsdaTable;

/// `enum NoReturnProof`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoReturnProof {
    /// 函数体内根本到不了任何返回点。
    NoReachableReturn,

    /// 唯一的出口是尾跳转到另一个已证不返回的函数。
    TailBranchToNoReturn,

    /// 动态导入的 PLT 桩，导入的符号是 Itanium C++ ABI / C 运行时声明为不返回的函数
    /// （`__cxa_throw`、`__cxa_rethrow`、`_Unwind_Resume`、`abort`……）。
    AbiNoReturnImport,

    /// 函数展开项（FDE）末尾最后一条指令直接 `bl callee`（`callAddr + 4 == fde.EndAddress`），
    /// 且该调用点无任何 LSDA 捕获着陆垫：按 DWARF / AAPCS64 展开不变量，若 `callee` 正常返回将直接越过
    /// FDE 终点落入相邻无关函数序言，故编译器已在生成期静态证明 `callee` 必不返回。
    FdeTailCallTrap,
}

/// `sealed record NoReturnAnalysisResult`.
#[derive(Clone, Debug)]
pub struct NoReturnAnalysisResult {
    pub functions: IndexMap<u64, NoReturnProof>,
    pub analyzed_functions: i32,
    pub skipped_functions: i32,
}

impl NoReturnAnalysisResult {
    pub fn empty() -> Self {
        Self {
            functions: IndexMap::new(),
            analyzed_functions: 0,
            skipped_functions: 0,
        }
    }

    /// C# `Addresses`.
    pub fn addresses(&self) -> HashSet<u64> {
        self.functions.keys().copied().collect()
    }
}

#[derive(Default)]
struct InspectOutcome {
    proof: Option<NoReturnProof>,
    dependencies: HashSet<u64>,
    tail_traps: HashSet<u64>,
    mid_calls: HashSet<u64>,
}

/// `NoReturnAnalysis`.
pub struct NoReturnAnalysis;

impl NoReturnAnalysis {
    pub const DEFAULT_MAXIMUM_FUNCTION_BYTES: i32 = 64 * 1024;

    /// ABI 声明为不返回的导入函数名（C++ ABI 的抛出 / 展开、C 运行时的终止）。
    pub fn abi_no_return_imports() -> &'static HashSet<&'static str> {
        static IMPORTS: std::sync::OnceLock<HashSet<&'static str>> = std::sync::OnceLock::new();
        IMPORTS.get_or_init(|| {
            [
                "__cxa_throw",
                "__cxa_rethrow",
                "__cxa_bad_cast",
                "__cxa_bad_typeid",
                "__cxa_throw_bad_array_new_length",
                "__cxa_throw_bad_new_array_length",
                "__cxa_pure_virtual",
                "__cxa_deleted_virtual",
                "__cxa_call_unexpected",
                "__clang_call_terminate",
                "_Unwind_Resume",
                "_ZSt9terminatev",
                "abort",
                "exit",
                "_exit",
                "_Exit",
                "quick_exit",
                "thrd_exit",
                "__stack_chk_fail",
                "__fortify_fatal",
                "__android_log_assert",
                "__ubsan_handle_builtin_unreachable",
                "__assert2",
                "__assert_fail",
                "err",
                "errx",
                "verr",
                "verrx",
                "pthread_exit",
                "longjmp",
                "siglongjmp",
            ]
            .into_iter()
            .collect()
        })
    }

    pub fn from_eh_frame(
        image: &ElfImage,
        maximum_function_bytes: i32,
        import_stubs: Option<&HashMap<u64, String>>,
    ) -> NoReturnAnalysisResult {
        let fdes = EhFrameReader::parse(image)
            .map(|result| result.fdes)
            .unwrap_or_default();
        let imports = Self::abi_no_return_imports();
        let mut seeds: Vec<u64> = match import_stubs {
            Some(stubs) => stubs
                .iter()
                .filter(|(_, name)| imports.contains(name.as_str()))
                .map(|(address, _)| normalize_address(image, *address))
                .collect(),
            None => Vec::new(),
        };
        Self::add_exported_no_return_seeds(image, &mut seeds);

        let mut lsda_addresses: HashMap<u64, u64> = HashMap::new();
        for fde in &fdes {
            if let Some(lsda) = fde.lsda_address {
                if lsda != 0 {
                    lsda_addresses.entry(fde.start_address).or_insert(lsda);
                }
            }
        }

        let functions: Vec<(u64, u64)> = fdes
            .iter()
            .map(|fde| (fde.start_address, fde.address_range))
            .collect();
        Self::analyze(
            image,
            functions,
            maximum_function_bytes,
            Some(&seeds),
            Some(&lsda_addresses),
        )
    }

    /// AArch32 `NoReturnAnalysis`：`.ARM.exidx` 给函数边界，A32 指令解码给控制流。
    /// 种子是 ABI 不返回的 PLT 导入与 helper 绑定表里带 `NO_RETURN` 的操作；
    /// 其余函数按“体里直接 b/bl 到已证不返回目标”逐轮筛出候选，再解码做可达性验证。
    pub fn from_arm32(
        image: &ElfImage,
        maximum_function_bytes: i32,
        import_stubs: Option<&HashMap<u64, String>>,
        helper_no_return: &[u64],
    ) -> NoReturnAnalysisResult {
        let imports = Self::abi_no_return_imports();
        let mut proven: IndexMap<u64, NoReturnProof> = IndexMap::new();
        if let Some(stubs) = import_stubs {
            for (address, name) in stubs {
                if imports.contains(name.as_str()) {
                    proven.insert(normalize_address(image, *address), NoReturnProof::AbiNoReturnImport);
                }
            }
        }
        let mut exported_seeds: Vec<u64> = Vec::new();
        Self::add_exported_no_return_seeds(image, &mut exported_seeds);
        for address in exported_seeds {
            proven
                .entry(normalize_address(image, address))
                .or_insert(NoReturnProof::AbiNoReturnImport);
        }
        for &address in helper_no_return {
            proven.insert(normalize_address(image, address), NoReturnProof::NoReachableReturn);
        }
        let mut ranges: IndexMap<u64, u64> = IndexMap::new();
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
                let start = (entry_address.wrapping_add(offset as i64 as u64) & 0xFFFF_FFFF) & !1;
                starts.push(start);
            }
        }
        starts.sort_unstable();
        starts.dedup();
        for pair in starts.windows(2) {
            ranges.insert(pair[0], pair[1]);
        }
        let mut thumb_starts: HashSet<u64> = HashSet::new();
        for symbol in image
            .dynamic_symbols
            .iter()
            .chain(image.static_symbols.iter())
        {
            if symbol.value == 0 {
                continue;
            }
            let start = normalize_address(image, symbol.value);
            if symbol.value & 1 != 0 {
                thumb_starts.insert(start);
            }
        }
        for symbol in image
            .dynamic_symbols
            .iter()
            .chain(image.static_symbols.iter())
        {
            if symbol.value == 0 || symbol.size == 0 {
                continue;
            }
            let start = normalize_address(image, symbol.value);
            let end = start.wrapping_add(symbol.size);
            match ranges.get(&start) {
                Some(&existing) if existing <= end => {}
                _ => {
                    ranges.insert(start, end);
                }
            }
        }
        let maximum = maximum_function_bytes.max(0) as u64;
        let mut analyzed = 0i32;
        // 一次扫描建立「被调用目标 -> 调用方函数」的反向表；原来每轮都重扫全部
        // exidx 区间（最多 24 轮 × 全部代码字），在全量 APK 上会吃掉几分钟启动时间。
        let initial_proven: HashSet<u64> = proven.keys().copied().collect();
        let mut reverse_callers: IndexMap<u64, Vec<u64>> = IndexMap::new();
        for (&start, &end) in ranges.iter() {
            let thumb = thumb_starts.contains(&start);
            let size = end.saturating_sub(start);
            if thumb {
                if size < 2 || size > maximum {
                    continue;
                }
            } else if size < 4 || size > maximum || size % 4 != 0 {
                continue;
            }
            let Ok(bytes) = image.read_bytes(start, size as i32) else {
                continue;
            };
            if thumb {
                for target in Self::arm32_thumb_branch_targets(bytes, start) {
                    let target = normalize_address(image, target);
                    if initial_proven.contains(&target) || ranges.contains_key(&target) {
                        reverse_callers.entry(target).or_default().push(start);
                    }
                }
                continue;
            }
            for (index, chunk) in bytes.chunks_exact(4).enumerate() {
                let word = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if (word >> 25) & 7 != 0b101 {
                    continue;
                }
                let mut imm24 = (word & 0x00FF_FFFF) as i32;
                if imm24 & 0x0080_0000 != 0 {
                    imm24 |= !0x00FF_FFFF;
                }
                let address = start.wrapping_add((index as u64) * 4);
                let target = normalize_address(
                    image,
                    address
                        .wrapping_add(8)
                        .wrapping_add((imm24 as i64 * 4) as u64)
                        & 0xFFFF_FFFF,
                );
                if initial_proven.contains(&target) || ranges.contains_key(&target) {
                    reverse_callers.entry(target).or_default().push(start);
                }
            }
        }
        let mut pending_targets: VecDeque<u64> = proven.keys().copied().collect();
        let mut pending_functions: VecDeque<u64> = VecDeque::new();
        let mut queued: HashSet<u64> = HashSet::new();
        while !pending_targets.is_empty() || !pending_functions.is_empty() {
            while let Some(target) = pending_targets.pop_front() {
                if let Some(callers) = reverse_callers.get(&target) {
                    for &caller in callers {
                        if proven.contains_key(&caller) {
                            continue;
                        }
                        if queued.insert(caller) {
                            pending_functions.push_back(caller);
                        }
                    }
                }
            }
            queued.clear();
            while let Some(start) = pending_functions.pop_front() {
                if proven.contains_key(&start) {
                    continue;
                }
                let end = ranges.get(&start).copied().unwrap_or(start + 4);
                let thumb = thumb_starts.contains(&start);
                let size = end.saturating_sub(start);
                if thumb {
                    if size < 2 || size > maximum {
                        continue;
                    }
                } else if size < 4 || size > maximum || size % 4 != 0 {
                    continue;
                }
                analyzed += 1;
                if let Some(proof) =
                    Self::arm32_function_no_return(image, start, end, &proven, thumb)
                {
                    proven.insert(start, proof);
                    pending_targets.push_back(start);
                }
            }
        }
        NoReturnAnalysisResult {
            functions: proven,
            analyzed_functions: analyzed,
            skipped_functions: 0,
        }
    }

    fn arm32_thumb_branch_targets(bytes: &[u8], start: u64) -> Vec<u64> {
        let limit = (bytes.len() / 2 + 2) as i32;
        let decoded = ExarmoArm32Decoder::thumb().decode(bytes, start, limit);
        let mut targets: Vec<u64> = Vec::new();
        for instruction in &decoded.instructions {
            let mnemonic = instruction.mnemonic.as_str();
            if !matches!(mnemonic, "b" | "bl" | "blx" | "b.w" | "bl.w" | "blx.w") {
                continue;
            }
            if let Some(target) = instruction.branch_target {
                targets.push(target & !1);
            }
        }
        targets
    }

    fn arm32_calls_any(
        image: &ElfImage,
        start: u64,
        end: u64,
        proven: &IndexMap<u64, NoReturnProof>,
    ) -> bool {
        let mut address = start;
        while address + 4 <= end {
            let Some(word) = image.try_read_uint32(address) else {
                break;
            };
            if (word >> 25) & 7 == 0b101 {
                let mut imm24 = (word & 0x00FF_FFFF) as i32;
                if imm24 & 0x0080_0000 != 0 {
                    imm24 |= !0x00FF_FFFF;
                }
                let target = normalize_address(
                    image,
                    address
                        .wrapping_add(8)
                        .wrapping_add((imm24 as i64 * 4) as u64)
                        & 0xFFFF_FFFF,
                );
                if proven.contains_key(&target) {
                    return true;
                }
            }
            address += 4;
        }
        false
    }

    fn arm32_function_no_return(
        image: &ElfImage,
        start: u64,
        end: u64,
        proven: &IndexMap<u64, NoReturnProof>,
        thumb: bool,
    ) -> Option<NoReturnProof> {
        let size = end.saturating_sub(start);
        if size < 2 || size > 64 * 1024 {
            return None;
        }
        let Ok(bytes) = image.read_bytes(start, size as i32) else {
            return None;
        };
        let limit = (bytes.len() / if thumb { 2 } else { 4 } + 2) as i32;
        let decoded = if thumb {
            ExarmoArm32Decoder::thumb().decode(bytes, start, limit)
        } else {
            ExarmoArm32Decoder::arm().decode(bytes, start, limit)
        };
        if decoded.instructions.is_empty() {
            return None;
        }
        let mut index_by_address: HashMap<u64, usize> = HashMap::new();
        for (index, instruction) in decoded.instructions.iter().enumerate() {
            index_by_address.insert(instruction.address, index);
        }
        let mut queue: VecDeque<u64> = VecDeque::new();
        let mut visited: HashSet<u64> = HashSet::new();
        queue.push_back(start);
        let mut tail_to_noreturn = false;
        while let Some(address) = queue.pop_front() {
            if !visited.insert(address) {
                continue;
            }
            let Some(&index) = index_by_address.get(&address) else {
                return None;
            };
            let instruction = &decoded.instructions[index];
            let mnemonic = instruction.mnemonic.as_str();
            let conditional = instruction.condition != ConditionCode::None;
            let next = normalize_address(image, instruction.next_address());
            match mnemonic {
                "bx" => {
                    return None;
                }
                "blx" | "bl" | "blx.w" | "bl.w" => {
                    let Some(target) = instruction.branch_target else {
                        return None;
                    };
                    let target = normalize_address(image, target);
                    if proven.contains_key(&target) && !conditional {
                        continue;
                    }
                    queue.push_back(next);
                }
                "b" | "b.w" => {
                    let Some(target) = instruction.branch_target else {
                        return None;
                    };
                    let target = normalize_address(image, target);
                    if target >= start && target < end {
                        queue.push_back(target);
                    } else if proven.contains_key(&target) {
                        tail_to_noreturn = true;
                    } else if !conditional {
                        return None;
                    }
                    if conditional {
                        queue.push_back(next);
                    }
                }
                "pop" | "ldm" | "ldmia" | "ldmfd" | "ldmdb" | "ldmea" | "ldmib" => {
                    if conditional || arm32_instruction_restores_pc(instruction) {
                        return None;
                    }
                    queue.push_back(next);
                }
                "cbz" | "cbnz" => {
                    if let Some(target) = instruction.branch_target {
                        let target = normalize_address(image, target);
                        if target >= start && target < end {
                            queue.push_back(target);
                        } else {
                            return None;
                        }
                    }
                    queue.push_back(next);
                }
                _ => {
                    queue.push_back(next);
                }
            }
        }
        Some(if tail_to_noreturn {
            NoReturnProof::TailBranchToNoReturn
        } else {
            NoReturnProof::NoReachableReturn
        })
    }

    fn add_exported_no_return_seeds(image: &ElfImage, seeds: &mut Vec<u64>) {
        let imports = Self::abi_no_return_imports();
        for symbol in image
            .dynamic_symbols
            .iter()
            .chain(image.static_symbols.iter())
        {
            if symbol.value == 0 || symbol.name.is_empty() {
                continue;
            }

            let stripped = symbol.name.split('@').next().unwrap_or("");
            if imports.contains(stripped) {
                let address = normalize_address(image, symbol.value);
                if !seeds.contains(&address) {
                    seeds.push(address);
                }
            }
        }
    }

    pub fn analyze(
        image: &ElfImage,
        functions: impl IntoIterator<Item = (u64, u64)>,
        maximum_function_bytes: i32,
        abi_no_return_imports: Option<&[u64]>,
        lsda_by_function: Option<&HashMap<u64, u64>>,
    ) -> NoReturnAnalysisResult {
        // ARM32（A32/T32）的指令长度与编码都不是 ARM64 的那一套，这里按 ARM64
        // 字解码的证明不能用于 arm32：返回空结果（保守：没有已证明的不返回函数）。
        if image.machine == ElfMachine::Arm {
            return NoReturnAnalysisResult::empty();
        }
        let maximum = maximum_function_bytes as u64;

        let mut ranges: IndexMap<u64, u32> = IndexMap::new();
        let mut skipped = 0i32;
        for (start, size) in functions {
            if size < 4 || size > maximum || size % 4 != 0 {
                skipped += 1;
                continue;
            }

            // 同一入口出现多条 FDE 时取最小范围：多出来的部分不能假定属于该函数。
            let length = size as u32;
            match ranges.get(&start) {
                Some(&existing) if existing <= length => {}
                _ => {
                    ranges.insert(start, length);
                }
            }
        }

        let mut proven: IndexMap<u64, NoReturnProof> = IndexMap::new();
        let mut dependents: HashMap<u64, HashSet<u64>> = HashMap::new();
        let mut settled: VecDeque<u64> = VecDeque::new();
        if let Some(stubs) = abi_no_return_imports {
            for &stub in stubs {
                if !proven.contains_key(&stub) {
                    proven.insert(stub, NoReturnProof::AbiNoReturnImport);
                    settled.push_back(stub);
                }
            }
        }

        /// One function of the first pass: `inspect` only reads `proven`, so
        /// the pass can run on a seed snapshot and still keep every
        /// dependency for the fixpoint below.
        fn inspect_range(
            image: &ElfImage,
            start: u64,
            size: u32,
            proven: &IndexMap<u64, NoReturnProof>,
            lsda_by_function: Option<&HashMap<u64, u64>>,
        ) -> (u64, InspectOutcome) {
            let mut has_unparsed_lsda = false;
            let mut lsda: Option<LsdaTable> = None;
            if let Some(map) = lsda_by_function {
                if let Some(&address) = map.get(&start) {
                    let end = start.saturating_add(size as u64);
                    lsda = EhFrameReader::try_read_lsda(image, address, start, end);
                    has_unparsed_lsda = lsda.is_none();
                }
            }

            let outcome = inspect(image, start, size, proven, lsda.as_ref(), has_unparsed_lsda);
            (start, outcome)
        }

        let entries: Vec<(u64, u32)> = ranges.iter().map(|(&start, &size)| (start, size)).collect();
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(entries.len());
        // Read-only seed snapshot shared by the workers (references are Copy,
        // so the `move` closures capture the snapshot, not `proven` itself).
        let proven_snapshot: &IndexMap<u64, NoReturnProof> = &proven;
        let inspected: Vec<(u64, InspectOutcome)> =
            if workers > 1 && entries.len() >= 32 {
                let chunk = entries.len().div_ceil(workers);
                std::thread::scope(|scope| {
                    let handles: Vec<_> = entries
                        .chunks(chunk)
                        .map(|chunk| {
                            scope.spawn(move || {
                                chunk
                                    .iter()
                                    .map(|&(start, size)| {
                                        inspect_range(
                                            image,
                                            start,
                                            size,
                                            proven_snapshot,
                                            lsda_by_function,
                                        )
                                    })
                                    .collect::<Vec<_>>()
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|handle| handle.join().expect("no-return worker"))
                        .collect()
                })
            } else {
                entries
                    .iter()
                    .map(|&(start, size)| {
                        inspect_range(image, start, size, &proven, lsda_by_function)
                    })
                    .collect()
            };

        let mut fde_tail_trap_votes: HashMap<u64, i32> = HashMap::new();
        let mut mid_call_votes: HashMap<u64, i32> = HashMap::new();
        let mut may_return_entries: HashSet<u64> = HashSet::new();
        for (start, outcome) in inspected {
            for dependency in outcome.dependencies {
                dependents.entry(dependency).or_default().insert(start);
            }

            for trap in outcome.tail_traps {
                *fde_tail_trap_votes.entry(trap).or_default() += 1;
            }
            for mid in outcome.mid_calls {
                *mid_call_votes.entry(mid).or_default() += 1;
            }

            if let Some(proof) = outcome.proof {
                proven.insert(start, proof);
                settled.push_back(start);
            } else {
                may_return_entries.insert(start);
            }
        }

        // Seed proven FDE-tail trap targets (such as poisoned PLT stubs for __stack_chk_fail / __cxa_throw
        // and veneers wrapping them) when they lie in an executable segment with non-zero code, are not
        // themselves an in-image FDE with a reachable return, and overwhelmingly appear at FDE tails
        // (`callAddr + 4 == fde.EndAddress` — allowing rare mid-FDE cold trap blocks whose linear successor
        // happens to be the function epilogue before the stub is proven noreturn).
        for (trap_target, tail_votes) in fde_tail_trap_votes {
            let mid_votes = mid_call_votes.get(&trap_target).copied().unwrap_or(0);
            let is_proven_tail_trap =
                tail_votes >= 1 && (mid_votes == 0 || (tail_votes >= 4 && tail_votes > mid_votes * 2));
            if !is_proven_tail_trap
                || proven.contains_key(&trap_target)
                || may_return_entries.contains(&trap_target)
                || !is_valid_executable_target(image, trap_target)
                || !image
                    .try_read_uint32(trap_target)
                    .is_some_and(|word| word != 0)
            {
                continue;
            }

            if !proven.contains_key(&trap_target) {
                proven.insert(trap_target, NoReturnProof::FdeTailCallTrap);
                settled.push_back(trap_target);
            }
        }

        while let Some(address) = settled.pop_front() {
            let callers = match dependents.get(&address) {
                Some(callers) => callers,
                None => continue,
            };

            for &caller in callers {
                if proven.contains_key(&caller) {
                    continue;
                }
                let size = match ranges.get(&caller) {
                    Some(&size) => size,
                    None => continue,
                };

                let (_, outcome) =
                    inspect_range(image, caller, size, &proven, lsda_by_function);
                if let Some(proof) = outcome.proof {
                    proven.insert(caller, proof);
                    settled.push_back(caller);
                }
            }
        }

        NoReturnAnalysisResult {
            functions: proven,
            analyzed_functions: ranges.len() as i32,
            skipped_functions: skipped,
        }
    }
}

fn arm32_instruction_restores_pc(instruction: &DecodedInstruction) -> bool {
    for operand in &instruction.operands {
        if operand.kind == OperandKind::RegisterList
            && let Some(text) = operand.text.as_ref()
        {
            for part in text.trim_matches(|c| c == '{' || c == '}').split(',') {
                if part.trim().eq_ignore_ascii_case("pc") {
                    return true;
                }
            }
        }
    }
    false
}

fn inspect(
    image: &ElfImage,
    start: u64,
    size: u32,
    proven: &IndexMap<u64, NoReturnProof>,
    lsda: Option<&LsdaTable>,
    has_unparsed_lsda: bool,
) -> InspectOutcome {
    let mut dependencies: HashSet<u64> = HashSet::new();
    let mut tail_traps: HashSet<u64> = HashSet::new();
    let mut mid_calls: HashSet<u64> = HashSet::new();
    let body = match image.read_bytes(start, size as i32) {
        Ok(body) => body,
        Err(_) => {
            return InspectOutcome {
                proof: None,
                dependencies,
                tail_traps,
                mid_calls,
            };
        }
    };
    if body.len() < size as usize {
        return InspectOutcome {
            proof: None,
            dependencies,
            tail_traps,
            mid_calls,
        };
    }

    let count = (size / 4) as i32;
    let reaches_return = compute_arm64_return_reachability(body, start, size, count, proven);
    let mut visited = vec![false; count as usize];
    let mut pending: Vec<i32> = Vec::new();
    pending.push(0);
    let mut may_return = false;
    let mut leaves_via_tail_branch = false;

    while let Some(index) = pending.pop() {
        if index < 0 || index >= count || visited[index as usize] {
            continue;
        }

        visited[index as usize] = true;
        let address = start.wrapping_add((index as u64) * 4);
        let offset = index as usize * 4;
        let word = u32::from_le_bytes([
            body[offset],
            body[offset + 1],
            body[offset + 2],
            body[offset + 3],
        ]);

        // ARM64 陷阱指令 `brk #imm` (0xD4200000) / `udf #imm` (0x00000001..0x0000FFFF) 是不返回终结符；
        // 全零字 0x00000000 可能是零填充/未映射区，绝不当陷阱处理（保守视作可能返回）。
        if word == 0 {
            may_return = true;
            continue;
        }

        if (word & 0xFFE0_001F) == 0xD420_0000 || (word & 0xFFFF_0000) == 0x0000_0000 {
            continue;
        }

        // 逐条看整个镜像：只要控制流类别，不建 DecodedInstruction（见 ClassifyControlFlow）。
        let (flow, destination) = RawArm64Decoder::classify_control_flow(word, address);
        let is_last = index + 1 >= count;

        match flow {
            RawControlFlow::Return | RawControlFlow::IndirectBranch => {
                may_return = true;
                continue;
            }
            RawControlFlow::Call | RawControlFlow::IndirectCall => {
                let mut covered_by_landing_pad = false;
                // 若函数声明了 LSDA 但解析失败，保守认为异常可能被未解析的 catch 捕获并正常返回，绝不误判为 noreturn！
                if has_unparsed_lsda {
                    may_return = true;
                    covered_by_landing_pad = true;
                } else if let Some(lsda) = lsda {
                    // 若该调用处于 LSDA try 区间内，即使被调方是 __cxa_throw/noreturn，异常也会沿异常边落入本函数的 catch 落地点并可能正常返回！
                    for site in &lsda.call_sites {
                        if site.landing_pad != 0 && site.covers(address) {
                            covered_by_landing_pad = true;
                            if site.landing_pad >= start
                                && site.landing_pad - start < size as u64
                            {
                                pending.push(((site.landing_pad - start) / 4) as i32);
                            } else {
                                may_return = true;
                            }
                        }
                    }
                }

                if flow == RawControlFlow::Call {
                    let canonical_call = resolve_veneer_target(image, destination);
                    dependencies.insert(destination);
                    if canonical_call != destination {
                        dependencies.insert(canonical_call);
                    }

                    if !covered_by_landing_pad && size >= 8 && is_last {
                        tail_traps.insert(destination);
                        if canonical_call != destination {
                            tail_traps.insert(canonical_call);
                        }
                    } else if !is_last && reaches_return[(index + 1) as usize] {
                        mid_calls.insert(destination);
                        if canonical_call != destination {
                            mid_calls.insert(canonical_call);
                        }
                    }

                    if proven.contains_key(&destination) || proven.contains_key(&canonical_call) {
                        continue;
                    }
                }

                // 尾部的调用后面既无 epilogue 也无 ret，控制流回不到调用者。
                if !is_last {
                    pending.push(index + 1);
                }

                continue;
            }
            _ => {}
        }

        let unconditional = flow == RawControlFlow::Branch;
        if unconditional || flow == RawControlFlow::ConditionalBranch {
            if destination >= start && destination - start < size as u64 {
                pending.push(((destination - start) / 4) as i32);
            } else {
                let canonical_branch = resolve_veneer_target(image, destination);
                dependencies.insert(destination);
                if canonical_branch != destination {
                    dependencies.insert(canonical_branch);
                }

                if proven.contains_key(&destination) || proven.contains_key(&canonical_branch) {
                    leaves_via_tail_branch = true;
                } else {
                    may_return = true;
                }
            }

            if unconditional {
                continue;
            }
        }

        if is_last {
            // 普通指令之后掉出函数尾：边界可疑，保守认为可能返回。
            may_return = true;
            continue;
        }

        pending.push(index + 1);
    }

    let proof = if may_return {
        None
    } else if leaves_via_tail_branch {
        Some(NoReturnProof::TailBranchToNoReturn)
    } else {
        Some(NoReturnProof::NoReachableReturn)
    };
    InspectOutcome {
        proof,
        dependencies,
        tail_traps,
        mid_calls,
    }
}

/// Computes intra-FDE backward reachability to any instruction that can return or tail-exit the FDE,
/// distinguishing cold post-`ret` trap clusters (`.Lchk_fail: bl __stack_chk_fail; .Lnull: bl raise_null`)
/// from genuinely returning mid-function calls.
fn compute_arm64_return_reachability(
    body: &[u8],
    start: u64,
    size: u32,
    count: i32,
    proven: &IndexMap<u64, NoReturnProof>,
) -> Vec<bool> {
    let mut reaches_return = vec![false; count as usize];
    let mut has_backward_branch = false;
    for _pass in 0..8 {
        let mut changed = false;
        for index in (0..count as usize).rev() {
            if reaches_return[index] {
                continue;
            }

            let offset = index * 4;
            let word = u32::from_le_bytes([
                body[offset],
                body[offset + 1],
                body[offset + 2],
                body[offset + 3],
            ]);
            if word == 0 {
                reaches_return[index] = true;
                changed = true;
                continue;
            }

            if (word & 0xFFE0_001F) == 0xD420_0000 || (word & 0xFFFF_0000) == 0 {
                continue;
            }

            let address = start.wrapping_add((index as u64) * 4);
            let (flow, destination) = RawArm64Decoder::classify_control_flow(word, address);
            let mut next_reaches = false;
            match flow {
                RawControlFlow::Return | RawControlFlow::IndirectBranch => {
                    next_reaches = true;
                }
                RawControlFlow::Branch | RawControlFlow::ConditionalBranch => {
                    if destination >= start && destination - start < size as u64 {
                        let dest_index = ((destination - start) / 4) as usize;
                        if dest_index <= index {
                            has_backward_branch = true;
                        }
                        if dest_index < reaches_return.len() && reaches_return[dest_index] {
                            next_reaches = true;
                        }
                    } else if !proven.contains_key(&destination) {
                        next_reaches = true;
                    }

                    if !next_reaches && flow == RawControlFlow::ConditionalBranch {
                        next_reaches = index + 1 >= count as usize || reaches_return[index + 1];
                    }
                }
                RawControlFlow::Call => {
                    if !proven.contains_key(&destination)
                        && index + 1 < count as usize
                        && reaches_return[index + 1]
                    {
                        next_reaches = true;
                    }
                }
                RawControlFlow::IndirectCall => {
                    if index + 1 < count as usize && reaches_return[index + 1] {
                        next_reaches = true;
                    }
                }
                RawControlFlow::None => {
                    next_reaches = index + 1 >= count as usize || reaches_return[index + 1];
                }
            }

            if next_reaches {
                reaches_return[index] = true;
                changed = true;
            }
        }

        if !changed || !has_backward_branch {
            break;
        }
    }
    reaches_return
}

fn normalize_address(image: &ElfImage, address: u64) -> u64 {
    if image.machine == ElfMachine::Arm {
        address & !1
    } else {
        address
    }
}

fn is_valid_executable_target(image: &ElfImage, address: u64) -> bool {
    if address == 0 {
        return false;
    }
    if image.machine == ElfMachine::AArch64 && (address & 3) != 0 {
        return false;
    }
    if !image.load_segments.is_empty() {
        for segment in &image.load_segments {
            if segment.is_executable()
                && segment.memory_size != 0
                && segment.contains_memory_address(address)
            {
                return true;
            }
        }
        return false;
    }
    if image.pointer_size() == 8 && address >= 0x0001_0000_0000_0000 {
        return false;
    }
    image.read_bytes(address, 1).is_ok()
}

fn resolve_veneer_target(image: &ElfImage, address: u64) -> u64 {
    if !is_valid_executable_target(image, address) {
        return address;
    }
    let mut visited: Vec<u64> = vec![address];
    let mut current = address;
    for _hop in 0..4 {
        let Some(next) = decode_single_veneer_hop(image, current) else {
            break;
        };
        if next == current || !is_valid_executable_target(image, next) || visited.contains(&next) {
            break;
        }
        visited.push(next);
        current = next;
    }
    current
}

fn decode_single_veneer_hop(image: &ElfImage, address: u64) -> Option<u64> {
    if image.machine != ElfMachine::AArch64 {
        return None;
    }
    let mut words = [0u32; 6];
    let mut word_count = 0usize;
    for index in 0..words.len() {
        let Some(word) = image.try_read_uint32(address.wrapping_add((index * 4) as u64)) else {
            break;
        };
        words[index] = word;
        word_count += 1;
    }
    if word_count == 0 {
        return None;
    }

    let mut peeled = 0usize;
    while peeled < 2 && peeled < word_count && is_arm64_landing_pad(words[peeled]) {
        peeled += 1;
    }
    let remaining = word_count - peeled;
    if remaining == 0 {
        return None;
    }
    let pc = address.wrapping_add((peeled * 4) as u64);
    let w0 = words[peeled];

    if (w0 & 0xFC00_0000) == 0x1400_0000 {
        let imm26 = (((w0 & 0x03FF_FFFF) as i32) << 6 >> 6) as i64 * 4;
        if imm26 < 0 && (-imm26) as u64 > pc {
            return None;
        }
        let candidate = pc.wrapping_add(imm26 as u64);
        if candidate != address && is_valid_executable_target(image, candidate) {
            return Some(candidate);
        }
        return None;
    }

    if remaining < 2 {
        return None;
    }
    let w1 = words[peeled + 1];

    if let Some((adr_reg, adr_target)) = decode_arm64_adr(pc, w0)
        && (adr_reg == 16 || adr_reg == 17)
        && is_arm64_indirect_branch_to_reg(w1, adr_reg)
        && adr_target != address
        && is_valid_executable_target(image, adr_target)
    {
        return Some(adr_target);
    }

    if remaining < 3 {
        return None;
    }
    let w2 = words[peeled + 2];

    if let Some((adrp_reg, page)) = decode_arm64_adrp(pc, w0)
        && (adrp_reg == 16 || adrp_reg == 17)
    {
        if (w1 & 0xFF80_0000) == 0x9100_0000
            && (w1 & 31) == adrp_reg
            && ((w1 >> 5) & 31) == adrp_reg
            && is_arm64_indirect_branch_to_reg(w2, adrp_reg)
        {
            let shift = if (w1 >> 22) & 1 != 0 { 12 } else { 0 };
            let imm12 = (((w1 >> 10) & 0xFFF) as u64) << shift;
            let candidate = page.wrapping_add(imm12);
            if candidate != address && is_valid_executable_target(image, candidate) {
                return Some(candidate);
            }
            return None;
        }

        if (w1 & 0xFFC0_0000) == 0xF940_0000 && ((w1 >> 5) & 31) == adrp_reg {
            let target_reg = w1 & 31;
            if target_reg == 16 || target_reg == 17 {
                let mut got_slot: Option<u64> = None;
                if is_arm64_indirect_branch_to_reg(w2, target_reg) {
                    got_slot =
                        Some(page.wrapping_add(((w1 >> 10) & 0xFFF) as u64 * 8));
                } else if remaining >= 4 {
                    let w3 = words[peeled + 3];
                    if ((w2 & 0xFF80_0000) == 0x9100_0000 || w2 == 0xD503_201F)
                        && is_arm64_plt_branch(w3, target_reg, adrp_reg)
                    {
                        got_slot =
                            Some(page.wrapping_add(((w1 >> 10) & 0xFFF) as u64 * 8));
                    }
                }

                if let Some(got_slot) = got_slot
                    && let Some(target) = resolve_in_image_got_target(image, address, got_slot)
                {
                    return Some(target);
                }
            }
        }
    }

    None
}

fn is_arm64_landing_pad(word: u32) -> bool {
    word == 0xD503_201F
        || (word & 0xFFFF_FF3F) == 0xD503_241F
        || matches!(word, 0xD503_233F | 0xD503_237F | 0xD503_211F | 0xD503_215F)
}

fn decode_arm64_adr(pc: u64, word: u32) -> Option<(u32, u64)> {
    if (word & 0x9F00_0000) != 0x1000_0000 {
        return None;
    }
    let rd = word & 31;
    let immlo = ((word >> 29) & 3) as i64;
    let immhi = (((word << 8) as i32) >> 13) as i64;
    let byte_delta = (immhi << 2) | immlo;
    if byte_delta < 0 && (-byte_delta) as u64 > pc {
        return None;
    }
    Some((rd, pc.wrapping_add(byte_delta as u64)))
}

fn decode_arm64_adrp(pc: u64, word: u32) -> Option<(u32, u64)> {
    if (word & 0x9F00_0000) != 0x9000_0000 {
        return None;
    }
    let rd = word & 31;
    let immlo = ((word >> 29) & 3) as i64;
    let immhi = (((word << 8) as i32) >> 13) as i64;
    let byte_delta = ((immhi << 2) | immlo) << 12;
    let base_page = pc & !0xFFF;
    if byte_delta < 0 && (-byte_delta) as u64 > base_page {
        return None;
    }
    Some((rd, base_page.wrapping_add(byte_delta as u64)))
}

fn is_arm64_indirect_branch_to_reg(word: u32, register: u32) -> bool {
    ((word >> 5) & 31) == register
        && matches!(
            word & 0xFFFF_FC1F,
            0xD61F_0000 | 0xD61F_081F | 0xD61F_0C1F
        )
}

fn is_arm64_plt_branch(word: u32, target_reg: u32, auth_reg: u32) -> bool {
    is_arm64_indirect_branch_to_reg(word, target_reg)
        || (((word >> 5) & 31) == target_reg
            && (word & 31) == auth_reg
            && matches!(word & 0xFFFF_FC00, 0xD71F_0800 | 0xD71F_0C00))
}

fn resolve_in_image_got_target(
    image: &ElfImage,
    stub_address: u64,
    got_slot: u64,
) -> Option<u64> {
    let candidate = image
        .try_get_relocation_target(got_slot)
        .filter(|target| *target != 0)
        .or_else(|| {
            if is_got_plt_slot(image, got_slot) {
                None
            } else {
                image
                    .read_pointer(got_slot)
                    .ok()
                    .filter(|pointer| *pointer != 0)
            }
        })?;
    if candidate == stub_address
        || !is_valid_executable_target(image, candidate)
        || is_plt_resolver_header(image, candidate)
    {
        return None;
    }
    Some(candidate)
}

fn is_got_plt_slot(image: &ElfImage, slot: u64) -> bool {
    image.sections.iter().any(|section| {
        section.name == ".got.plt"
            && slot >= section.address
            && slot - section.address < section.size
    })
}

fn is_plt_resolver_header(image: &ElfImage, address: u64) -> bool {
    image.sections.iter().any(|section| {
        (section.name == ".plt" || section.name == ".plt.sec")
            && address >= section.address
            && address - section.address < std::cmp::min(32, section.size)
    })
}
