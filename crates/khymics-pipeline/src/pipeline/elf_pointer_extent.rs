//! Port of `Khymics.Decompiler/Pipeline/ElfPointerExtent.cs` (510 lines).
//!
//! 按机器码判：被调函数经某个传参寄存器（x0–x8）收到的指针 p，它（连同它原样再交给的直接被调方）
//! 只碰 [p, p + 范围) 这一段。
//!
//! 栈槽分析遇到「帧地址交给调用」只能把那颗对象往上一直算到下一个逃逸地址（被调方按它自己的类型
//! 读写，大小这里不知道），区间里本方法自己的溢出格因此都不提升。被调方实际碰到哪儿是它自己的
//! 机器码说了算：从入口顺着控制流走，带着「装着 p + 常数」的寄存器集合——经它们的立即数位移访存
//! 记下末端；`add / sub #imm`、`mov` 传下去；直接调用把它交出去时递归问被调方；写掉的寄存器拿走。
//! 指针被当值存起来、交给间接调用或跳转、按寄存器下标访问、做别的运算、往负位移读写，都说不清
//! （null）。`ret` 时 x0 / x1 还装着它：单看被调方分不出那是不是返回值（void 方法里 x0 留着什么都
//! 无所谓），记成「可能原样带回」，由调用方看这次调用的结果有没有人用再定。
//! 汇合处同一颗寄存器两边位移不同也说不清。只解码 A64 的寄存器与访存编码，与 Unity 版本无关；
//! 导入函数（PLT 桩）一律说不清。
//!
//! NOTE(port) — 访问缝（lead 接线时处理，本文件按 canonical 公开面写）：
//! - C# 直接用 `Arm64RegisterAccess.Classify(word, address)`（`Disassembly/Arm64RegisterAccess.cs`）。
//!   Rust 前端对应面 `khymics_frontend::disasm::arm64_register_access::{Arm64RegisterAccess,
//!   Arm64RegisterFlow}` 目前是 `pub(crate)`（仅 frontend crate 内可见），`khymics-pipeline` 还够不着。
//!   本文件按该面公开后写：lead 需把该模块的 enum/struct/`classify` 由 `pub(crate)` 改为 `pub`
//!   （字段本来就是 `pub`）。接线前本 crate 编不过的唯一原因就是这一处。
//! - `PointerExtent` 用 canonical 落盘面
//!   `khymics_passes::analysis::pointer_extent::PointerExtent { bytes: i64, in_x0, in_x1 }`。
//! - 注册名寄存器集合 C# 用 `Dictionary<int, long>`，Rust 用 `BTreeMap`（迭代序确定；结果是
//!   `max`/集合冲突判定，与迭代序无关）。
//!
//! 算术口径：C# 未用 `checked` 的 `long` 加法按 unchecked 用 `wrapping_add`；地址 `+4` 同理。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::elf_plt_symbols::ElfPltSymbols;
use khymics_frontend::disasm::arm64_register_access::{Arm64RegisterAccess, Arm64RegisterFlow};
use khymics_passes::analysis::pointer_extent::PointerExtent;

/// C# `s_trace`：`IL2CPP_TRACE_PTREXTENT=1` 时每个答案打一行结果与原因。
fn trace_enabled() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| khymics_passes::cached_env!("IL2CPP_TRACE_PTREXTENT") == Some("1"))
}

fn fmt_opt(value: Option<i64>) -> String {
    value.map(|v| v.to_string()).unwrap_or_default()
}

/// C# `MemoryAccess` 记录结构体（本文件私有，字段序与 C# 一致）。
#[derive(Clone, Copy, Debug)]
struct MemoryAccess {
    base: i32,
    offset: i64,
    size: i32,
    store: bool,
    data: i32,
    data2: Option<i32>,
    writeback: bool,
    post_index: bool,
    index: bool,
}

/// C# `internal sealed class ElfPointerExtent(image, importName = null, maximumInstructions = 4096)`。
pub struct ElfPointerExtent {
    image: Arc<ElfImage>,
    import_name: Option<Arc<dyn Fn(u64) -> Option<String> + Send + Sync>>,
    maximum_instructions: i32,
    answers: Mutex<HashMap<(u64, i32), Option<PointerExtent>>>,
}

impl ElfPointerExtent {
    const MAXIMUM_DEPTH: usize = 8;

    /// C# 主构造。
    pub fn new(
        image: Arc<ElfImage>,
        import_name: Option<Arc<dyn Fn(u64) -> Option<String> + Send + Sync>>,
        maximum_instructions: i32,
    ) -> Self {
        Self {
            image,
            import_name,
            maximum_instructions,
            answers: Mutex::new(HashMap::new()),
        }
    }

    /// C# `ForImage(image)`：导入名取镜像自己的 PLT 重定位。
    pub fn for_image(image: Arc<ElfImage>) -> Self {
        let imports = ElfPltSymbols::from_image(&image);
        let import_name: Arc<dyn Fn(u64) -> Option<String> + Send + Sync> =
            Arc::new(move |address| imports.get(&address).cloned());
        Self::new(image, Some(import_name), 4096)
    }

    /// 只给镜像的简形（`maximumInstructions = 4096`、无导入名表）。
    pub fn simple(image: Arc<ElfImage>) -> Self {
        Self::new(image, None, 4096)
    }

    /// `register` 是传参寄存器名（`x0`–`x8`，C# 也认 `w0`–`w8` 首字母）；不是的、或说不清时为 null。
    pub fn extent(&self, target: u64, register: &str) -> Option<PointerExtent> {
        let bytes = register.as_bytes();
        if bytes.len() == 2 && matches!(bytes[0], b'x' | b'w') && (b'0'..=b'8').contains(&bytes[1])
        {
            return self.extent_by_register(target, i32::from(bytes[1] - b'0'));
        }
        None
    }

    /// C# `Extent(ulong target, int register)` 重载（Rust 无重载，单列此名）。
    pub fn extent_by_register(&self, target: u64, register: i32) -> Option<PointerExtent> {
        {
            let answers = self
                .answers
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(&cached) = answers.get(&(target, register)) {
                return cached;
            }
        }

        let trace = trace_enabled();
        let mut why: Vec<String> = Vec::new();
        let answer = self.scan(
            target,
            register,
            &mut HashSet::new(),
            if trace { Some(&mut why) } else { None },
        );

        if trace {
            let known = match answer {
                Some(known) => {
                    if known.may_return() {
                        format!(
                            "{}（可能带回 x0+{} x1+{}）",
                            known.bytes,
                            fmt_opt(known.in_x0),
                            fmt_opt(known.in_x1)
                        )
                    } else {
                        format!("{}", known.bytes)
                    }
                }
                None => "说不清".to_string(),
            };
            let reasons: Vec<&str> = why.iter().take(4).map(|s| s.as_str()).collect();
            eprintln!(
                "[ptr-extent] 0x{target:X} x{register} → {known} {}",
                reasons.join(" ")
            );
        }

        self.answers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry((target, register))
            .or_insert(answer);
        answer
    }

    fn query(
        &self,
        target: u64,
        register: i32,
        active: &mut HashSet<(u64, i32)>,
        why: Option<&mut Vec<String>>,
    ) -> Option<PointerExtent> {
        {
            let answers = self
                .answers
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(&known) = answers.get(&(target, register)) {
                return known;
            }
        }

        if active.len() >= Self::MAXIMUM_DEPTH || !active.insert((target, register)) {
            if let Some(why) = why {
                why.push(format!("递归@0x{target:X}"));
            }
            return None;
        }

        let answer = self.scan(target, register, active, why);
        active.remove(&(target, register));
        self.answers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry((target, register))
            .or_insert(answer);
        answer
    }

    fn scan(
        &self,
        entry: u64,
        register: i32,
        active: &mut HashSet<(u64, i32)>,
        mut why: Option<&mut Vec<String>>,
    ) -> Option<PointerExtent> {
        if let Some(import_name) = &self.import_name {
            if let Some(import) = import_name(entry) {
                if let Some(why) = why.as_mut() {
                    why.push(format!("导入:{import}"));
                }
                return None;
            }
        }

        active.insert((entry, register));
        let result = self.scan_inner(entry, register, active, &mut why);
        active.remove(&(entry, register));
        result
    }

    fn scan_inner(
        &self,
        entry: u64,
        register: i32,
        active: &mut HashSet<(u64, i32)>,
        why: &mut Option<&mut Vec<String>>,
    ) -> Option<PointerExtent> {
        let mut end: i64 = 0;
        let mut in_x0: Option<i64> = None;
        let mut in_x1: Option<i64> = None;
        let mut count: i32 = 0;
        let mut seen: HashMap<u64, BTreeMap<i32, i64>> = HashMap::new();
        let mut pending: Vec<(u64, BTreeMap<i32, i64>)> =
            vec![(entry, BTreeMap::from([(register, 0)]))];

        while let Some((mut address, mut state)) = pending.pop() {
            while !state.is_empty() {
                let mut merged_state: Option<BTreeMap<i32, i64>> = None;
                if let Some(before) = seen.get(&address) {
                    // 汇合：两边都带着的寄存器位移要相同；只一边带着的照样带（可能是这颗指针就得按它算）。
                    let mut merged = before.clone();
                    let mut conflict = false;
                    for (&tracked, &offset) in &state {
                        if let Some(&other) = merged.get(&tracked) {
                            if other != offset {
                                conflict = true;
                                break;
                            }
                        }
                        merged.insert(tracked, offset);
                    }
                    if conflict {
                        if let Some(why) = why.as_mut() {
                            why.push(format!("位移不一致@0x{address:X}"));
                        }
                        return None;
                    }
                    if merged.len() == before.len() {
                        break;
                    }
                    merged_state = Some(merged);
                }
                if let Some(merged) = merged_state {
                    state = merged;
                }

                seen.insert(address, state.clone());
                count += 1;
                if count > self.maximum_instructions {
                    if let Some(why) = why.as_mut() {
                        why.push("指令太多".to_string());
                    }
                    return None;
                }

                let word = match self.image.try_read_uint32(address) {
                    Some(word) => word,
                    None => {
                        if let Some(why) = why.as_mut() {
                            why.push(format!("不认识@0x{address:X}"));
                        }
                        return None;
                    }
                };
                let access = Arm64RegisterAccess::classify(word, address);
                if access.flow == Arm64RegisterFlow::Unknown {
                    if let Some(why) = why.as_mut() {
                        why.push(format!("不认识@0x{address:X}"));
                    }
                    return None;
                }

                if !self.step(
                    word, &access, &mut state, &mut end, &mut in_x0, &mut in_x1, active, why,
                ) {
                    return None;
                }

                match access.flow {
                    Arm64RegisterFlow::Next | Arm64RegisterFlow::Call => {
                        address = address.wrapping_add(4);
                    }
                    Arm64RegisterFlow::ConditionalJump => {
                        pending.push((access.target, state.clone()));
                        address = address.wrapping_add(4);
                    }
                    Arm64RegisterFlow::Jump => {
                        address = access.target;
                    }
                    Arm64RegisterFlow::Return | Arm64RegisterFlow::Trap => {
                        state.clear();
                    }
                    _ => {
                        if let Some(why) = why.as_mut() {
                            why.push(format!("间接跳转@0x{address:X}"));
                        }
                        return None;
                    }
                }
            }
        }

        Some(PointerExtent::new(end, in_x0, in_x1))
    }

    /// 一条指令对「装着 p + 位移」的寄存器集合的作用。返回 false 表示说不清（指针逃出了可数的用法）。
    #[allow(clippy::too_many_arguments)]
    fn step(
        &self,
        word: u32,
        access: &Arm64RegisterAccess,
        state: &mut BTreeMap<i32, i64>,
        end: &mut i64,
        in_x0: &mut Option<i64>,
        in_x1: &mut Option<i64>,
        active: &mut HashSet<(u64, i32)>,
        why: &mut Option<&mut Vec<String>>,
    ) -> bool {
        let reads = tracked_reads(access.general_reads, state);

        if let Some(memory) = memory_access(word) {
            if memory.index {
                if state.contains_key(&memory.base) {
                    push_why(why, "下标访问".to_string());
                    return false;
                }
            } else if let Some(&base_offset) = state.get(&memory.base) {
                let at =
                    base_offset.wrapping_add(if memory.post_index { 0 } else { memory.offset });
                if at < 0 {
                    push_why(why, "负位移".to_string());
                    return false;
                }
                *end = (*end).max(at.wrapping_add(i64::from(memory.size)));
                if memory.writeback {
                    state.insert(memory.base, base_offset.wrapping_add(memory.offset));
                }
            }

            // 指针本身被当数据存出去：别处可以经它访问，说不清。
            if memory.store
                && (state.contains_key(&memory.data)
                    || memory
                        .data2
                        .is_some_and(|second| state.contains_key(&second)))
            {
                push_why(why, "指针被存起来".to_string());
                return false;
            }

            for written in bits(access.general_writes) {
                if !(memory.writeback && written == memory.base) {
                    state.remove(&written);
                }
            }
            return true;
        }

        if let Some((destination, source, delta, flags_only)) = add_sub_immediate(word) {
            if flags_only {
                return true;
            }
            if let Some(&source_offset) = state.get(&source) {
                state.insert(destination, source_offset.wrapping_add(delta));
                return true;
            }
            state.remove(&destination);
            return true;
        }

        if let Some((destination, source)) = move_register(word) {
            if let Some(&moved) = state.get(&source) {
                state.insert(destination, moved);
            } else {
                state.remove(&destination);
            }
            return true;
        }

        // 判空（cbz / cbnz）与只设标志的比较不碰内存。
        if is_compare_only(word) {
            return true;
        }

        if access.flow == Arm64RegisterFlow::Call {
            let mut comes_back: BTreeMap<i32, i64> = BTreeMap::new();
            let tracked: Vec<(i32, i64)> = state
                .iter()
                .filter(|&(&key, _)| key <= 8)
                .map(|(&key, &offset)| (key, offset))
                .collect();
            for (key, offset) in tracked {
                let callee = if offset < 0 {
                    None
                } else {
                    // why 在 query 里可能被借出，query 需要 &mut Vec 视图；这里重新物化。
                    let mut query_why_storage: Vec<String> = Vec::new();
                    let query_why = if why.is_some() {
                        Some(&mut query_why_storage)
                    } else {
                        None
                    };
                    let result = self.query(access.target, key, active, query_why);
                    if let Some(outer_why) = why.as_mut() {
                        outer_why.extend(query_why_storage);
                    }
                    result
                };
                let Some(callee) = callee else {
                    push_why(why, format!("被调方说不清@0x{:X}", access.target));
                    return false;
                };
                *end = (*end).max(offset.wrapping_add(callee.bytes));
                for (result_register, delta) in [(0, callee.in_x0), (1, callee.in_x1)] {
                    let Some(moved) = delta else {
                        continue;
                    };
                    if let Some(&other) = comes_back.get(&result_register) {
                        if other != offset.wrapping_add(moved) {
                            push_why(why, "几颗指针都可能带回".to_string());
                            return false;
                        }
                    }
                    comes_back.insert(result_register, offset.wrapping_add(moved));
                }
            }

            // 调用方保存的寄存器在调用之后不作数了；被调方可能原样带回的在 x0 / x1 里接着算。
            let clobbered: Vec<i32> = state
                .keys()
                .copied()
                .filter(|key| *key <= 18 || *key == 30)
                .collect();
            for key in clobbered {
                state.remove(&key);
            }
            for (result_register, offset) in comes_back {
                state.insert(result_register, offset);
            }
            return true;
        }

        if access.flow == Arm64RegisterFlow::IndirectCall {
            if state.keys().any(|key| *key <= 8) {
                push_why(why, "交给间接调用".to_string());
                return false;
            }
            let clobbered: Vec<i32> = state
                .keys()
                .copied()
                .filter(|key| *key <= 18 || *key == 30)
                .collect();
            for key in clobbered {
                state.remove(&key);
            }
            return true;
        }

        if access.flow == Arm64RegisterFlow::Return
            && (state.contains_key(&0) || state.contains_key(&1))
        {
            let returned: Vec<(i32, i64)> = state
                .iter()
                .filter(|&(&key, _)| key <= 1)
                .map(|(&key, &offset)| (key, offset))
                .collect();
            for (result_register, offset) in returned {
                let slot: &mut Option<i64> = if result_register == 0 {
                    &mut *in_x0
                } else {
                    &mut *in_x1
                };
                if let Some(other) = *slot {
                    if other != offset {
                        push_why(why, "各处带回的位移不一致".to_string());
                        return false;
                    }
                }
                *slot = Some(offset);
            }
            return true;
        }

        if access.flow == Arm64RegisterFlow::Jump && !state.is_empty() {
            if let Some(import_name) = &self.import_name {
                if import_name(access.target).is_some() {
                    push_why(why, "尾调用导入".to_string());
                    return false;
                }
            }
        }

        if !reads.is_empty() {
            push_why(why, format!("别的用法 0x{word:08X}"));
            return false;
        }

        for written in bits(access.general_writes) {
            state.remove(&written);
        }
        true
    }
}

fn push_why(why: &mut Option<&mut Vec<String>>, message: String) {
    if let Some(why) = why.as_mut() {
        why.push(message);
    }
}

fn tracked_reads(reads: u32, state: &BTreeMap<i32, i64>) -> Vec<i32> {
    bits(reads)
        .into_iter()
        .filter(|index| state.contains_key(index))
        .collect()
}

fn bits(mask: u32) -> Vec<i32> {
    (0..31)
        .filter(|&index| mask & (1u32 << index) != 0)
        .collect()
}

/// A64 的寄存器访存：无符号立即数、非缩放 / 前后变址、寄存器下标、成对。
fn memory_access(word: u32) -> Option<MemoryAccess> {
    let rn = ((word >> 5) & 0x1F) as i32;
    let rt = (word & 0x1F) as i32;
    let size = (word >> 30) as i32;
    let vector = (word >> 26) & 1 != 0;
    let opc = ((word >> 22) & 3) as i32;
    let data = if vector { -1 } else { rt };

    // 无符号立即数位移：size 111 V 01 opc imm12 Rn Rt
    if word & 0x3B00_0000 == 0x3900_0000 {
        let (bytes, store) = scalar_access(size, vector, opc);
        if bytes == 0 {
            return None;
        }
        let imm12 = i64::from((word >> 10) & 0xFFF);
        return Some(MemoryAccess {
            base: rn,
            offset: imm12 * i64::from(bytes),
            size: bytes,
            store,
            data,
            data2: None,
            writeback: false,
            post_index: false,
            index: false,
        });
    }

    // 非缩放立即数 / 前后变址 / 下标：size 111 V 00 opc ...
    if word & 0x3B00_0000 == 0x3800_0000 {
        let (bytes, store) = scalar_access(size, vector, opc);
        if bytes == 0 {
            return None;
        }
        if word & 0x0020_0C00 == 0x0020_0800 {
            return Some(MemoryAccess {
                base: rn,
                offset: 0,
                size: bytes,
                store,
                data,
                data2: None,
                writeback: false,
                post_index: false,
                index: true,
            });
        }
        if word & 0x0020_0000 != 0 {
            return None;
        }
        let imm9 = i64::from((((word >> 12) & 0x1FF) as i32) << 23 >> 23);
        let mode = (word >> 10) & 3;
        return Some(match mode {
            0 | 2 => MemoryAccess {
                base: rn,
                offset: imm9,
                size: bytes,
                store,
                data,
                data2: None,
                writeback: false,
                post_index: false,
                index: false,
            },
            1 => MemoryAccess {
                base: rn,
                offset: imm9,
                size: bytes,
                store,
                data,
                data2: None,
                writeback: true,
                post_index: true,
                index: false,
            },
            _ => MemoryAccess {
                base: rn,
                offset: imm9,
                size: bytes,
                store,
                data,
                data2: None,
                writeback: true,
                post_index: false,
                index: false,
            },
        });
    }

    // 成对：opc 101 V idx L imm7 Rt2 Rn Rt（idx 001 后变址、010 位移、011 前变址、000 不分配）
    if word & 0x3800_0000 == 0x2800_0000 {
        let index = (word >> 23) & 7;
        if !matches!(index, 0 | 1 | 2 | 3) {
            return None;
        }
        let pair_opc = (word >> 30) as i32;
        let bytes: i32 = if vector {
            match pair_opc {
                0 => 4,
                1 => 8,
                2 => 16,
                _ => 0,
            }
        } else {
            match pair_opc {
                0 => 4,
                1 => 4,
                2 => 8,
                _ => 0,
            }
        };
        if bytes == 0 {
            return None;
        }
        let load = (word >> 22) & 1 != 0;
        let imm7 = i64::from((((word >> 15) & 0x7F) as i32) << 25 >> 25) * i64::from(bytes);
        let rt2 = ((word >> 10) & 0x1F) as i32;
        let data2 = if vector { None } else { Some(rt2) };
        return Some(match index {
            1 => MemoryAccess {
                base: rn,
                offset: imm7,
                size: bytes * 2,
                store: !load,
                data,
                data2,
                writeback: true,
                post_index: true,
                index: false,
            },
            3 => MemoryAccess {
                base: rn,
                offset: imm7,
                size: bytes * 2,
                store: !load,
                data,
                data2,
                writeback: true,
                post_index: false,
                index: false,
            },
            _ => MemoryAccess {
                base: rn,
                offset: imm7,
                size: bytes * 2,
                store: !load,
                data,
                data2,
                writeback: false,
                post_index: false,
                index: false,
            },
        });
    }

    None
}

/// 单寄存器访存的字节数与读写方向；预取等不访存的编码为 0。
fn scalar_access(size: i32, vector: bool, opc: i32) -> (i32, bool) {
    if vector {
        let quad = size == 0 && opc & 2 != 0;
        return (if quad { 16 } else { 1 << size }, opc & 1 == 0);
    }
    if size == 3 && opc == 2 {
        return (0, false);
    }
    (1 << size, opc == 0)
}

/// `add / sub (s) Rd, Rn, #imm{, lsl #12}`；Rd 是 zr 的 adds / subs 是只设标志的比较。
fn add_sub_immediate(word: u32) -> Option<(i32, i32, i64, bool)> {
    if word & 0x1F80_0000 != 0x1100_0000 {
        return None;
    }
    let subtract = (word >> 30) & 1 != 0;
    let sets_flags = (word >> 29) & 1 != 0;
    let shift = if (word >> 22) & 1 != 0 { 12 } else { 0 };
    let imm = i64::from((word >> 10) & 0xFFF) << shift;
    let rd = (word & 0x1F) as i32;
    let rn = ((word >> 5) & 0x1F) as i32;
    let is64 = word >> 31 != 0;
    if sets_flags && rd == 31 {
        return Some((rd, rn, 0, true));
    }
    // 32 位的地址运算把指针截断了：结果不再是这颗指针。
    Some(if is64 {
        (rd, rn, if subtract { -imm } else { imm }, false)
    } else {
        (rd, 32, 0, false)
    })
}

/// `mov Xd, Xm`（orr Xd, xzr, Xm）。
fn move_register(word: u32) -> Option<(i32, i32)> {
    if word & 0xFFE0_FFE0 == 0xAA00_03E0 {
        Some(((word & 0x1F) as i32, ((word >> 16) & 0x1F) as i32))
    } else {
        None
    }
}

/// 判空跳转（cbz / cbnz）与 Rd 为 zr 的 subs / adds（寄存器形）：只读值、不访存。
fn is_compare_only(word: u32) -> bool {
    word & 0x7E00_0000 == 0x3400_0000
        || (word & 0x5F20_001F == 0x4B00_001F && (word >> 29) & 1 != 0)
}
