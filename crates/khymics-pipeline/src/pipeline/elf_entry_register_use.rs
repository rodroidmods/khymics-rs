//! Port of `Khymics.Decompiler/Pipeline/ElfEntryRegisterUse.cs` (343 lines).
//!
//! 按机器码判被调函数入口上哪几个传参寄存器（x0–x8、v0–v7）的值会被用到。
//!
//! 从入口顺着控制流往下走，带着「到这里还原封不动的入口寄存器」这个集合：
//! 指令读到其中哪颗，哪颗就是被用了；写掉的从集合里拿走；条件分支两边都走，
//! 汇合处取并集。集合空了，或者剩下的都已经算读了，这条路就不用再走。
//! `bl` 按 AAPCS64 办：被调方读哪几颗看它自己的入口（递归），回来之后调用方
//! 保存的寄存器都不作数了，只有被它原样带回的返回寄存器还算原值；
//! `b` 接着往目标走（尾调用也一样——那边读的就是这边传的）。`blr` / `br`、
//! 不认识的编码、读不到的地址：剩下的全算读。走到 `ret` 时还原封不动的返回
//! 寄存器记成「原样带回」——调用方读结果时那就是它传进去的值。
//!
//! 只解码寄存器读写（`Arm64RegisterAccess`），不看 Unity 版本；导入函数
//! （PLT 桩是一次间接跳转，看不出来）按名字查平台定死的原型，别的名字一概不认。
//! 指令看多了就说判不出。
//!
//! NOTE(port) — `Arm64RegisterAccess` 可见性缝：`khymics-frontend` 的
//! `disasm::arm64_register_access::{Arm64RegisterAccess, Arm64RegisterFlow}`
//! 现声明为 `pub(crate)`，本 crate（pipeline）看不见。接线时把该文件的两处
//! `pub(crate)` 改为 `pub`（字段与 `classify` 已是 `pub`），本文件即按规范路径
//! 直接调用，不另立本地镜像（避免 600 行解码逻辑双份漂移）。

use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::elf_plt_symbols::ElfPltSymbols;
use khymics_frontend::disasm::arm64_jump_table_resolver::Arm64JumpTableResolver;
use khymics_frontend::disasm::arm64_register_access::{Arm64RegisterAccess, Arm64RegisterFlow};
use khymics_frontend::disasm::instruction_model::IInstructionDecoder;
use khymics_frontend::disasm::method_boundaries::MethodBoundary;
use khymics_passes::semantics::semantic_resolvers::{EntryRegisterUse, IEntryRegisterUse};

/// 导入名查询（C# `Func<ulong, string?>`）。
pub type ImportNameLookup = Arc<dyn Fn(u64) -> Option<String> + Send + Sync>;
/// 托管签名传参寄存器上界（C# `Func<ulong, (uint General, uint Vector)?>`，
/// 见 `ManagedEntryRegisterBound::try_bound`）。
pub type SignatureBoundLookup = Arc<dyn Fn(u64) -> Option<(u32, u32)> + Send + Sync>;
/// 间接尾调用目标签名寄存器掩码（C# `Func<ulong, ulong, (uint, uint)?>`，
/// 见 `ManagedEntryRegisterBound::try_delegate_indirect_bound`）。
pub type IndirectTargetBoundLookup = Arc<dyn Fn(u64, u64) -> Option<(u32, u32)> + Send + Sync>;

const GENERALS: u32 = 0x1FF;
const VECTORS: u32 = 0xFF;
const RETURN_GENERALS: u32 = 0x3;
const RETURN_VECTORS: u32 = 0xF;
const VECTOR_SHIFT: u32 = 16;
const EVERYTHING: u32 = GENERALS | (VECTORS << VECTOR_SHIFT);

/// 只为护住调用栈：一条「入口寄存器还没死就又调下去」的链长不到这个数。
const MAXIMUM_DEPTH: usize = 64;

/// 解跳转表时往回看的指令条数：`cmp / b.hi / adrp / add / adr / ldrb / add / br`
/// 八条，中间常夹几条别的。
const JUMP_TABLE_WINDOW: u64 = 24;

/// C# `ElfEntryRegisterUse`（实现 `IEntryRegisterUse`）。
pub struct ElfEntryRegisterUse {
    image: Arc<ElfImage>,
    import_name: Option<ImportNameLookup>,
    maximum_instructions: i32,
    decoder: Option<Arc<dyn IInstructionDecoder + Send + Sync>>,
    signature_bound: Option<SignatureBoundLookup>,
    indirect_target_bound: Option<IndirectTargetBoundLookup>,
    /// AArch32 镜像：本分析按 ARM64 编码逐字解码，对 arm32 无法给出可靠答案，
    /// 一律回 `None`（调用方按「判不出」保守处理）。
    arm32: bool,
    /// 直接问到的入口的答案（C# `_answers`）。
    answers: Mutex<HashMap<u64, Option<EntryRegisterUse>>>,
    /// 一路上没碰到递归算出来的：从哪个入口问到它都是这个结果，可以给别的入口当被调方用
    /// （C# `_settled`）。
    settled: Mutex<HashMap<u64, Option<EntryRegisterUse>>>,
}

impl ElfEntryRegisterUse {
    /// C# 主构造 `(ElfImage, Func<ulong,string?>?, int = 1024, IInstructionDecoder?,
    /// Func<ulong,(uint,uint)?>?, Func<ulong,ulong,(uint,uint)?>?)`。
    pub fn new(
        image: Arc<ElfImage>,
        import_name: Option<ImportNameLookup>,
        maximum_instructions: i32,
        decoder: Option<Arc<dyn IInstructionDecoder + Send + Sync>>,
        signature_bound: Option<SignatureBoundLookup>,
        indirect_target_bound: Option<IndirectTargetBoundLookup>,
    ) -> Self {
        let arm32 = image.machine == khymics_frontend::binary::elf_models::ElfMachine::Arm;
        Self {
            image,
            import_name,
            maximum_instructions,
            decoder,
            signature_bound,
            indirect_target_bound,
            arm32,
            answers: Mutex::new(HashMap::new()),
            settled: Mutex::new(HashMap::new()),
        }
    }

    /// 导入函数的名字取镜像自己的 PLT 重定位。
    ///
    /// `decoder`：解跳转表用的完整解码器（见 `JumpTableTargets`）；没有就把 `br`
    /// 一律当成目标不明。`signature_bound`：可选的托管签名传参寄存器上界
    /// （`ManagedEntryRegisterBound`）。`indirect_target_bound`：可选的内联委托等
    /// 间接尾调用（`br`）目标签名寄存器掩码。
    ///
    /// C# `ForImage(ElfImage, IInstructionDecoder?, Func<...>?, Func<...>?)`。
    pub fn for_image(
        image: Arc<ElfImage>,
        decoder: Option<Arc<dyn IInstructionDecoder + Send + Sync>>,
        signature_bound: Option<SignatureBoundLookup>,
        indirect_target_bound: Option<IndirectTargetBoundLookup>,
    ) -> Self {
        let imports: HashMap<u64, String> = ElfPltSymbols::from_image(&image).into_iter().collect();
        let imports = Arc::new(imports);
        let import_name: ImportNameLookup =
            Arc::new(move |address: u64| imports.get(&address).cloned());
        Self::new(
            image,
            Some(import_name),
            1024,
            decoder,
            signature_bound,
            indirect_target_bound,
        )
    }

    fn answer(&self, entry: u64) -> Option<EntryRegisterUse> {
        let mut why: Option<Vec<String>> = if trace() { Some(Vec::new()) } else { None };
        let (use_result, _truncated) = self.use_entry(entry, &mut HashSet::new(), &mut why);
        if let Some(why) = &why {
            let verdict = match use_result {
                Some(known) => format!(
                    "x={:X} v={:X} 带回 x={:X} v={:X} 写过 x={:X} v={:X}",
                    known.general,
                    known.vector,
                    known.returned_general,
                    known.returned_vector,
                    known.written_general,
                    known.written_vector,
                ),
                None => "判不出".to_string(),
            };
            let reasons = if why.is_empty() {
                String::new()
            } else {
                format!("  {}", distinct_take(why, 6).join(" "))
            };
            eprintln!("[entry-use] 0x{entry:X} {verdict}{reasons}");
        }
        use_result
    }

    fn use_entry(
        &self,
        entry: u64,
        active: &mut HashSet<u64>,
        why: &mut Option<Vec<String>>,
    ) -> (Option<EntryRegisterUse>, bool) {
        if let Some(settled) = self
            .settled
            .lock()
            .expect("entry-use settled cache poisoned")
            .get(&entry)
            .copied()
        {
            return (settled, false);
        }

        if let Some(import) = self.import_name.as_ref().and_then(|f| f(entry)) {
            let imported = Self::import_use(&import);
            if imported.is_none() {
                if let Some(why) = why.as_mut() {
                    why.push(format!("导入:{import}"));
                }
            }
            self.settled
                .lock()
                .expect("entry-use settled cache poisoned")
                .insert(entry, imported);
            return (imported, false);
        }

        if active.len() >= MAXIMUM_DEPTH || !active.insert(entry) {
            if let Some(why) = why.as_mut() {
                let reason = if active.contains(&entry) {
                    format!("递归@0x{entry:X}")
                } else {
                    format!("太深@0x{entry:X}")
                };
                why.push(reason);
            }
            let bounded =
                self.signature_bound
                    .as_ref()
                    .and_then(|f| f(entry))
                    .map(|(general, vector)| EntryRegisterUse {
                        general: general & GENERALS,
                        vector: vector & VECTORS,
                        returned_general: 0,
                        returned_vector: 0,
                        written_general: RETURN_GENERALS,
                        written_vector: RETURN_VECTORS,
                    });
            return (bounded, true);
        }

        let (use_result, truncated) = self.scan(entry, active, why);
        active.remove(&entry);
        if !truncated {
            self.settled
                .lock()
                .expect("entry-use settled cache poisoned")
                .insert(entry, use_result);
        }
        (use_result, truncated)
    }

    fn scan(
        &self,
        entry: u64,
        active: &mut HashSet<u64>,
        why: &mut Option<Vec<String>>,
    ) -> (Option<EntryRegisterUse>, bool) {
        let mut truncated = false;
        let mut read: u32 = 0;
        let mut returned: u32 = 0;
        let mut written: u32 = 0;
        let mut count: i32 = 0;
        let mut seen: HashMap<u64, u32> = HashMap::new();
        let mut pending: Vec<(u64, u32)> = Vec::new();
        pending.push((entry, EVERYTHING));
        while let Some((path_address, path_intact)) = pending.pop() {
            let mut address = path_address;
            let mut intact = path_intact;
            loop {
                // 每颗寄存器各走各的：这一处已经带着它走过，或者它已经算读了，就不用再带。
                let before = seen.get(&address).copied().unwrap_or(0);
                intact &= !(before | read);
                if intact == 0 {
                    break;
                }

                seen.insert(address, before | intact);
                count += 1;
                if count > self.maximum_instructions {
                    if let Some(why) = why.as_mut() {
                        why.push(format!("指令太多@0x{entry:X}"));
                    }
                    return (self.bounded_use(entry), truncated);
                }

                let access = match self
                    .image
                    .try_read_uint32(address)
                    .map(|word| Arm64RegisterAccess::classify(word, address))
                    .filter(|access| access.flow != Arm64RegisterFlow::Unknown)
                {
                    Some(access) => access,
                    None => {
                        if let Some(why) = why.as_mut() {
                            why.push(format!("不认识@0x{address:X}"));
                        }
                        read |= intact;
                        break;
                    }
                };

                read |= intact & Self::pack(access.general_reads, access.vector_reads);
                intact &= !Self::pack(access.general_writes, access.vector_writes);
                written |= Self::pack(access.general_writes, access.vector_writes);

                if access.flow == Arm64RegisterFlow::Next {
                    address = address.wrapping_add(4);
                    continue;
                }

                if access.flow == Arm64RegisterFlow::ConditionalJump {
                    pending.push((access.target, intact));
                    address = address.wrapping_add(4);
                    continue;
                }

                if access.flow == Arm64RegisterFlow::Jump
                    && self
                        .import_name
                        .as_ref()
                        .and_then(|f| f(access.target))
                        .is_none()
                    && (access.target == entry
                        || self
                            .signature_bound
                            .as_ref()
                            .and_then(|f| f(access.target))
                            .is_none())
                {
                    address = access.target;
                    continue;
                }

                if matches!(
                    access.flow,
                    Arm64RegisterFlow::Jump | Arm64RegisterFlow::Call
                ) {
                    let (known, cut) = self.use_entry(access.target, active, &mut *why);
                    truncated |= cut;
                    let Some(callee) = known else {
                        if let Some(why) = why.as_mut() {
                            why.push(format!("被调方判不出@0x{address:X}"));
                        }
                        read |= intact;
                        break;
                    };

                    read |= intact & Self::pack(callee.general, callee.vector);
                    intact &= Self::pack(callee.returned_general, callee.returned_vector);
                    written |= Self::pack(callee.written_general, callee.written_vector);
                    if access.flow == Arm64RegisterFlow::Call {
                        address = address.wrapping_add(4);
                        continue;
                    }

                    returned |= intact;
                    break;
                }

                if access.flow == Arm64RegisterFlow::Return {
                    returned |= intact;
                } else if access.flow == Arm64RegisterFlow::IndirectJump
                    && let Some(cases) = self.jump_table_targets(entry, address)
                {
                    // switch 的跳转表：每个 case 的目标都接着走，和条件分支一样
                    // （default 那一路是前面的 b.hi，已经在走了）。
                    for target in cases {
                        pending.push((target, intact));
                    }
                } else if access.flow == Arm64RegisterFlow::IndirectJump
                    && let Some(mask) = self
                        .indirect_target_bound
                        .as_ref()
                        .and_then(|f| f(entry, address))
                {
                    read |= intact & Self::pack(mask.0, mask.1);
                } else if access.flow != Arm64RegisterFlow::Trap {
                    if let Some(why) = why.as_mut() {
                        why.push(format!("间接@0x{address:X}"));
                    }
                    read |= intact;
                }

                break;
            }
        }

        if let Some((general, vector)) = self.signature_bound.as_ref().and_then(|f| f(entry)) {
            read &= Self::pack(general, vector);
        }

        returned &= !read;
        (
            Some(EntryRegisterUse {
                general: read & GENERALS,
                vector: (read >> VECTOR_SHIFT) & VECTORS,
                returned_general: returned & RETURN_GENERALS,
                returned_vector: (returned >> VECTOR_SHIFT) & RETURN_VECTORS,
                written_general: written & RETURN_GENERALS,
                written_vector: (written >> VECTOR_SHIFT) & RETURN_VECTORS,
            }),
            truncated,
        )
    }

    /// 截断（太深/递归/指令太多）时的签名上界答案。
    fn bounded_use(&self, entry: u64) -> Option<EntryRegisterUse> {
        self.signature_bound
            .as_ref()
            .and_then(|f| f(entry))
            .map(|(general, vector)| EntryRegisterUse {
                general: general & GENERALS,
                vector: vector & VECTORS,
                returned_general: 0,
                returned_vector: 0,
                written_general: RETURN_GENERALS,
                written_vector: RETURN_VECTORS,
            })
    }

    fn pack(general: u32, vector: u32) -> u32 {
        (general & GENERALS) | ((vector & VECTORS) << VECTOR_SHIFT)
    }

    /// `br` 是 clang 的紧凑跳转表（switch）时各 case 的目标；不是（经指针的尾调用）
    /// 或解不出为 `None`——那时照旧把还没死的入口寄存器全算读。认表用解方法体时的
    /// 同一份实现（`Arm64JumpTableResolver`：上界取自 `cmp`、表项从镜像里读、
    /// 目标必须在函数里），这里只给它 `br` 之前的一段指令。
    fn jump_table_targets(&self, entry: u64, branch: u64) -> Option<Vec<u64>> {
        let decoder = self.decoder.as_ref()?;
        if branch < entry {
            return None;
        }

        let start = if branch - entry >= (JUMP_TABLE_WINDOW - 1) * 4 {
            branch - (JUMP_TABLE_WINDOW - 1) * 4
        } else {
            entry
        };
        let size = i32::try_from(branch.wrapping_add(4).wrapping_sub(start)).ok()?;
        let bytes = self.image.read_bytes(start, size).ok()?;
        // C# 默认 `maxInstructions = 0`（不限条数）。
        let window = decoder.decode(bytes, start, 0).instructions;
        if window.is_empty() || window.last().map(|i| i.address) != Some(branch) {
            return None;
        }

        // 函数到哪里结束这里不知道：目标不许落在入口之前，也不许离入口太远
        // （1 MiB 以外的不是同一个函数）。
        let table = Arm64JumpTableResolver::try_resolve(
            &self.image,
            &window,
            &MethodBoundary::new(entry, entry.wrapping_add(1 << 20)),
            None,
        )?;
        let mut seen: HashSet<u64> = HashSet::new();
        let mut targets: Vec<u64> = Vec::new();
        for (_case, target) in table.cases {
            if seen.insert(target) {
                targets.push(target);
            }
        }
        Some(targets)
    }

    /// 原型由平台定死的导入函数各收几个整数 / 浮点实参（C 库的内存、字串、线程、
    /// 时间、数学函数，C++ 的分配与异常 ABI）。PLT 桩自己是一次间接跳转，看不出来；
    /// 变参的（`snprintf`、`__android_log_print`）和不在这张表里的照旧判不出。
    fn import_use(name: &str) -> Option<EntryRegisterUse> {
        if let Some(count) = import_arguments().get(name) {
            return Some(EntryRegisterUse::new(
                (1u32 << count.0) - 1,
                (1u32 << count.1) - 1,
                0,
                0,
            ));
        }

        // Android NDK libc++ 容器抛异常辅助（`__throw_length_error` /
        // `__throw_out_of_range` 等）：仅收 this（x0），不读浮点寄存器。
        if name.starts_with("_ZNKSt6__ndk1") && name.contains("__throw_") && name.ends_with("Ev") {
            return Some(EntryRegisterUse::new(1, 0, 0, 0));
        }

        None
    }
}

impl IEntryRegisterUse for ElfEntryRegisterUse {
    /// C# `EntryUse(target)`（`_answers.GetOrAdd`）。
    fn entry_use(&self, target: u64) -> Option<EntryRegisterUse> {
        if self.arm32 {
            return None;
        }
        if let Some(cached) = self
            .answers
            .lock()
            .expect("entry-use answers cache poisoned")
            .get(&target)
            .copied()
        {
            return cached;
        }
        let computed = self.answer(target);
        self.answers
            .lock()
            .expect("entry-use answers cache poisoned")
            .insert(target, computed);
        computed
    }
}

fn import_arguments() -> &'static HashMap<String, (u32, u32)> {
    static TABLE: OnceLock<HashMap<String, (u32, u32)>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table: HashMap<String, (u32, u32)> = HashMap::new();
        fn add(table: &mut HashMap<String, (u32, u32)>, general: u32, vector: u32, names: &str) {
            for name in names.split(' ').filter(|name| !name.is_empty()) {
                table.insert(name.to_string(), (general, vector));
            }
        }

        add(&mut table, 0, 0, "abort __cxa_end_catch __cxa_rethrow __stack_chk_fail __cxa_pure_virtual _ZSt9terminatev pthread_self sched_yield __errno getpid getpagesize");
        add(&mut table, 1, 0, "free malloc strlen wcslen strdup _Znwm _Znam _ZdlPv _ZdaPv __cxa_allocate_exception __cxa_free_exception __cxa_begin_catch _Unwind_Resume");
        add(&mut table, 1, 0, "__cxa_guard_acquire __cxa_guard_release __cxa_guard_abort pthread_mutex_lock pthread_mutex_unlock pthread_mutex_trylock pthread_mutex_destroy");
        add(&mut table, 1, 0, "pthread_getspecific pthread_cond_signal pthread_cond_broadcast pthread_cond_destroy pthread_key_delete pthread_detach");
        add(&mut table, 1, 0, "pthread_rwlock_rdlock pthread_rwlock_wrlock pthread_rwlock_unlock sem_post sem_wait usleep time exit getenv");
        add(&mut table, 2, 0, "strcmp strcpy strchr strrchr strstr calloc realloc memalign pthread_setspecific pthread_equal pthread_cond_wait pthread_mutex_init pthread_cond_init");
        add(&mut table, 2, 0, "pthread_key_create pthread_once pthread_join pthread_kill clock_gettime gettimeofday nanosleep");
        add(&mut table, 3, 0, "memcpy memmove memset memcmp memchr strncmp strncpy strlcpy wmemcpy wmemmove wmemset wmemcmp __cxa_throw __cxa_atexit pthread_cond_timedwait posix_memalign");
        add(&mut table, 4, 0, "qsort");
        add(&mut table, 5, 0, "bsearch");
        add(&mut table, 0, 1, "acos acosf asin atan atanf cos cosf exp exp2f expf log log10 log10f log2 logb logf sin sinf tan tanf");
        add(&mut table, 0, 2, "atan2 atan2f fmod fmodf pow powf hypot");
        add(&mut table, 1, 1, "ldexpf scalbn modf");
        add(&mut table, 2, 1, "sincos sincosf");
        table
    })
}

fn distinct_take(items: &[String], limit: usize) -> Vec<String> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut out: Vec<String> = Vec::new();
    for item in items {
        if out.len() >= limit {
            break;
        }
        if seen.insert(item.as_str()) {
            out.push(item.clone());
        }
    }
    out
}

/// IL2CPP_TRACE_ENTRYUSE=1：每个问到的入口打一行结果，连同保守算成读的原因。
fn trace() -> bool {
    static TRACE: OnceLock<bool> = OnceLock::new();
    *TRACE.get_or_init(|| khymics_passes::cached_env!("IL2CPP_TRACE_ENTRYUSE") == Some("1"))
}
