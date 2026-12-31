//! Port of `Khymics.Decompiler/Benchmarking/ScriptMethodClones.cs`.
//!
//! il2cpp 把程序集拆进多个编译单元，并给跨单元复用的辅助方法标了 `inline`：
//! clang 未内联时在调用方编译单元落出完整本地副本，其地址不在 script.json 方法表里，但机器码与原方法
//! 按绝对目标归一化所有 PC 相对指令后逐条完全一致。
//!
//! 归一化保持完整语义等价（绝不抹除目标）：
//! - 函数内相对跳转保持原 32 位编码（相对偏移完全相同）；
//! - 外部 `bl` / 尾调 `b` 归一化为「操作码 + 绝对目标地址」；
//! - `adrp` / `adr` / `ldr literal` 归一化为「操作码与目的寄存器 + 绝对页/地址（函数内则相对起点）」。
//! 仅当完整函数（长度 ≥ 16 字节、按 `.eh_frame` FDE 定界）与 script.json 中**唯一**一条方法定义完全一致时才绑定，
//! 共享泛型 / ICF 合并项记为歧义永不误绑。索引惰性构建，无未知调用时零开销。

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use khymics_frontend::binary::eh_frame_reader::EhFrameReader;
use khymics_frontend::binary::elf_image::ElfImage;
use khymics_frontend::binary::elf_models::ElfSectionType;

/// NOTE(port): C# 的记录在同文件夹的 `ScriptMethodCatalog.cs`（sibling 端口，lead 接线后应替换为
/// `crate::benchmarking::script_method_catalog::ScriptMethodRecord`）。此处按源文件字面抽出字段与 `Method` 计算属性，
/// 枚举顺序与 C# `record` 位置参数一致：Address / Name / Signature / Token / ImageName / TypeSignature，
/// 以及 init 属性 MethodDefinitionIndex / ClassArguments / MethodArguments。
/// NOTE(port): canonical record home is `crate::benchmarking::script_method_catalog::ScriptMethodRecord`
/// (landed in the B/V/C wave with identical fields/constructors); re-exported here so
/// existing `script_method_clones::ScriptMethodRecord` paths keep working unchanged.
pub use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

/// `Func<ScriptMethodRecord, (string ReturnType, int ParamCount, bool HasPointerParam, bool IsStatic)?>`
/// 的 Rust 形状。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MethodShape {
    pub return_type: &'static str,
    pub param_count: i32,
    pub has_pointer_param: bool,
    pub is_static: bool,
}

const MINIMUM_BYTES: u64 = 16;

#[derive(Clone, Debug)]
struct IndexedFunction {
    start: u64,
    end: u64,
    unique_record: Option<ScriptMethodRecord>,
}

#[derive(Clone, Debug)]
struct CanonicalFunction {
    start: u64,
    end: u64,
    tokens: Vec<u64>,
    init_entries: Vec<u64>,
    global_symbols: Vec<u64>,
    non_leaf_calls: Vec<u64>,
    leaf_call_count: i32,
    unique_record: Option<ScriptMethodRecord>,
}

type BoundsMap = HashMap<u64, u64>;
type ShapeFn = dyn Fn(&ScriptMethodRecord) -> Option<MethodShape> + Send + Sync;

#[derive(Default)]
struct LazyIndexes {
    bounds: Option<BoundsMap>,
    index: Option<HashMap<u64, Vec<IndexedFunction>>>,
    canonical_index: Option<HashMap<u64, Vec<CanonicalFunction>>>,
    metadata_call_index: Option<HashMap<u64, Vec<CanonicalFunction>>>,
    bss_ranges: Option<Vec<(u64, u64)>>,
    got_ranges: Option<Vec<(u64, u64)>>,
}

/// 跨编译单元副本匹配器（C# `ScriptMethodClones` sealed class）。
pub struct ScriptMethodClones {
    image: Arc<ElfImage>,
    records: Vec<ScriptMethodRecord>,
    is_runtime_helper: Option<Arc<dyn Fn(u64) -> bool + Send + Sync>>,
    describe_method: Option<Arc<ShapeFn>>,
    precomputed_bounds: Option<BoundsMap>,
    gate: Mutex<()>,
    cache: Mutex<HashMap<u64, Option<ScriptMethodRecord>>>,
    indexes: Mutex<LazyIndexes>,
}

impl ScriptMethodClones {
    /// C# 主构造：`(ElfImage, records, isRuntimeHelper?, describeMethod?, precomputedBounds?)`。
    /// C# 的具名参数允许后三个都省略；这里用 `None` 保持同一形状。
    pub fn new(
        image: Arc<ElfImage>,
        records: impl IntoIterator<Item = ScriptMethodRecord>,
        is_runtime_helper: Option<Arc<dyn Fn(u64) -> bool + Send + Sync>>,
        describe_method: Option<Arc<ShapeFn>>,
        precomputed_bounds: Option<BoundsMap>,
    ) -> Self {
        Self {
            image,
            records: records
                .into_iter()
                .filter(|record| record.address != 0)
                .collect(),
            is_runtime_helper,
            describe_method,
            precomputed_bounds,
            gate: Mutex::new(()),
            cache: Mutex::new(HashMap::new()),
            indexes: Mutex::new(LazyIndexes::default()),
        }
    }

    /// 在并行导出启动前一次性预热只读索引，避免多个工作线程在单方法时间预算内排队等待首次建索引。
    pub fn warmup(&self) {
        self.ensure_index();
        self.ensure_canonical_index();
    }

    pub fn try_resolve(&self, address: u64) -> Option<ScriptMethodRecord> {
        if address == 0 {
            return None;
        }

        if let Some(cached) = self
            .cache
            .lock()
            .expect("clone cache poisoned")
            .get(&address)
        {
            return cached.clone();
        }

        self.ensure_index();
        let resolved = self.resolve_core(address);
        let _ = self
            .cache
            .lock()
            .expect("clone cache poisoned")
            .entry(address)
            .or_insert_with(|| resolved.clone());
        resolved
    }

    fn ensure_index(&self) {
        {
            let indexes = self.indexes.lock().expect("clone indexes poisoned");
            if indexes.index.is_some() {
                return;
            }
        }

        let _guard = self.gate.lock().expect("clone gate poisoned");

        {
            let indexes = self.indexes.lock().expect("clone indexes poisoned");
            if indexes.index.is_some() {
                return;
            }
        }

        let bounds = match &self.precomputed_bounds {
            Some(precomputed) => precomputed.clone(),
            None => {
                // C# 在这里直接 `EhFrameReader.Parse(_image).Fdes`：读失败是抛 `InvalidDataException`
                // 的硬错误。Rust 侧读不出时记为空边界表（所有记录都绑不上），不编造边界。
                let mut grouped: HashMap<u64, u64> = HashMap::new();
                if let Ok(result) = EhFrameReader::parse(&self.image) {
                    for fde in &result.fdes {
                        let end = fde.start_address.wrapping_add(fde.address_range);
                        grouped
                            .entry(fde.start_address)
                            .and_modify(|current| *current = (*current).min(end))
                            .or_insert(end);
                    }
                }
                grouped
            }
        };

        let mut built: HashMap<u64, Vec<IndexedFunction>> = HashMap::new();
        for (start, items) in group_records_by_address(&self.records) {
            let Some(&end) = bounds.get(&start) else {
                continue;
            };
            let Some(hash) = try_hash_function(&self.image, start, end) else {
                continue;
            };
            let unique = if items.len() == 1 {
                Some(items[0].clone())
            } else {
                None
            };
            built.entry(hash).or_default().push(IndexedFunction {
                start,
                end,
                unique_record: unique,
            });
        }

        let mut indexes = self.indexes.lock().expect("clone indexes poisoned");
        indexes.bounds = Some(bounds);
        indexes.index = Some(built);
    }

    fn resolve_core(&self, address: u64) -> Option<ScriptMethodRecord> {
        // 已被 HelperWrapperBinder 识别为 il2cpp 运行时助手（如 outlined NullCheck / ClassInit / WriteBarrier / Throw）的地址
        // 绝不能被跨编译单元副本匹配劫持到恰好同字节的内部 BCL 方法（例如 System.Linq.Expressions.Interpreter.Instruction.NullCheck）。
        if self
            .is_runtime_helper
            .as_ref()
            .is_some_and(|helper| helper(address))
        {
            return None;
        }

        let (end, bucket) = {
            let indexes = self.indexes.lock().expect("clone indexes poisoned");
            let bounds = indexes.bounds.as_ref()?;
            let index = indexes.index.as_ref()?;
            let end = *bounds.get(&address)?;
            let hash = try_hash_function(&self.image, address, end)?;
            let bucket = index.get(&hash)?.clone();
            (end, bucket)
        };

        let mut matched: Option<ScriptMethodRecord> = None;
        let mut ambiguous = false;
        for candidate in &bucket {
            if candidate.end - candidate.start != end - address
                || !normalized_equal(&self.image, address, end, candidate.start, candidate.end)
            {
                continue;
            }

            // 命中了 ICF / 共享泛型多义项，或命中了第二个不同的方法定义：拒绝绑定。
            let Some(unique) = &candidate.unique_record else {
                ambiguous = true;
                break;
            };

            if let Some(existing) = &matched
                && existing.method() != unique.method()
            {
                ambiguous = true;
                break;
            }

            matched = Some(unique.clone());
        }

        if ambiguous {
            return None;
        }

        if let Some(found) = matched {
            return Some(found);
        }

        self.resolve_canonical_core(address, end)
    }

    /// 第二阶段：跨编译单元 `_inline` 副本归一化。
    /// il2cpp 在不同编译单元生成的同方法副本可能仅差三处：
    /// 1) 各自编译单元的 `.bss` `s_Il2CppMethodInitialized` 标志位地址及 `cbnz`/`tbnz`；
    /// 2) 本单元直接 `adrp+add` 寻址元数据槽 vs 跨单元经 `.got` `adrp+ldr` 间接取同一元数据槽；
    /// 3) 因此多/少保存一个 callee-saved 寄存器导致的序言/尾声与寄存器号差异。
    /// 提取初始化元数据列表、解析后的非 BSS 全局符号集合、全部外部调用绝对目标及去序言/寄存器号后的体指令序列，
    /// 仅当与 script.json 中唯一方法定义 100% 逐项一致时才绑定。
    fn resolve_canonical_core(&self, address: u64, end: u64) -> Option<ScriptMethodRecord> {
        self.ensure_canonical_index();
        let trace = khymics_passes::cached_env!("IL2CPP_TRACE_CLONES") == Some("1");
        let Some(parsed) = try_build_canonical_tokens(self, address, end) else {
            if trace {
                eprintln!("[clones] 0x{address:X}..0x{end:X}: TryBuildCanonicalTokens=false");
            }
            return None;
        };

        // 第二阶段剥离了寄存器号与序言/尾声；零符号身份的纯算术叶函数（无元数据初始化、无全局符号、无任何调用）
        // 在剥离寄存器号后会与无关程序集的 internal 辅助方法（例如 Mathf.RoundToInt(float) 撞上
        // ComputedTransitionUtils.ConvertTransitionTime(TimeValue)）产生灾难性误绑，必须拒绝。
        if parsed.init_entries.is_empty()
            && parsed.global_symbols.is_empty()
            && parsed.non_leaf_calls.is_empty()
            && parsed.leaf_call_count == 0
        {
            if trace {
                eprintln!(
                    "[clones] 0x{address:X}: skip canonical match for zero-identity leaf (len={})",
                    parsed.tokens.len()
                );
            }
            return None;
        }

        let query_reads_args = reads_input_arg_registers(&self.image, address, end);
        let tokens = parsed.tokens.clone();
        let bucket = {
            let indexes = self.indexes.lock().expect("clone indexes poisoned");
            indexes
                .canonical_index
                .as_ref()
                .and_then(|index| index.get(&canonical_hash(&tokens)).cloned())
        };
        let Some(bucket) = bucket else {
            if trace {
                let head: Vec<String> = tokens.iter().take(6).map(|t| format!("0x{t:X}")).collect();
                eprintln!(
                    "[clones] 0x{address:X}..0x{end:X}: no hash bucket (len={}, hash=0x{:X}, tok0..5={})",
                    tokens.len(),
                    canonical_hash(&tokens),
                    head.join(",")
                );
            }
            return self.resolve_by_metadata_and_calls_core(address, end, &parsed, trace);
        };

        let mut matches: Vec<ScriptMethodRecord> = Vec::new();
        let mut saw_ambiguous_address = false;
        for candidate in &bucket {
            if candidate.tokens != tokens
                || reads_input_arg_registers(&self.image, candidate.start, candidate.end)
                    != query_reads_args
            {
                continue;
            }

            let Some(unique) = &candidate.unique_record else {
                saw_ambiguous_address = true;
                continue;
            };

            if !matches.iter().any(|m| m.method() == unique.method()) {
                matches.push(unique.clone());
            }
        }

        if saw_ambiguous_address || matches.is_empty() {
            if trace {
                eprintln!(
                    "[clones] 0x{address:X}: matched=null (ambig={saw_ambiguous_address}, count={})",
                    matches.len()
                );
            }
            return if saw_ambiguous_address {
                None
            } else {
                self.resolve_by_metadata_and_calls_core(address, end, &parsed, trace)
            };
        }

        if matches.len() == 1 {
            if trace {
                eprintln!("[clones] 0x{address:X}: matched={}", matches[0].method());
            }
            return Some(matches[0].clone());
        }

        let disambiguated = self.disambiguate_identical_code(address, end, &matches);
        if trace {
            let names: Vec<String> = matches.iter().map(|m| m.method().to_string()).collect();
            eprintln!(
                "[clones] 0x{address:X}: disambiguated={} from [{}]",
                disambiguated
                    .as_ref()
                    .map_or("null".to_string(), |m| m.method().to_string()),
                names.join(", ")
            );
        }
        disambiguated
    }

    /// 第三阶段：跨编译单元叶内联差异副本识别。
    /// 同一 C++ inline 方法在调用方单元与原定义单元可能唯一差在某个极短无调用叶辅助（如值类型小 .ctor）
    /// 一边被内联、另一边保留为 `bl leaf`。当两份函数拥有 ≥ 2 条完全一致的元数据初始化序列、
    /// ≥ 2 个完全一致的全局非 BSS 符号集合、≥ 1 条完全一致的非叶外部调用序列，且至少一侧存在叶调用、
    /// 并在 script.json 中命中唯一非多义方法定义时，判定为同一方法副本。
    fn resolve_by_metadata_and_calls_core(
        &self,
        address: u64,
        end: u64,
        parsed: &CanonicalFunction,
        trace: bool,
    ) -> Option<ScriptMethodRecord> {
        if parsed.init_entries.len() < 4
            || parsed.global_symbols.len() < 2
            || parsed.non_leaf_calls.is_empty()
        {
            return None;
        }

        let sig_hash = hash_metadata_and_calls(
            &parsed.init_entries,
            &parsed.global_symbols,
            &parsed.non_leaf_calls,
        );
        let bucket = {
            let indexes = self.indexes.lock().expect("clone indexes poisoned");
            indexes
                .metadata_call_index
                .as_ref()
                .and_then(|index| index.get(&sig_hash).cloned())?
        };

        let query_reads_args = reads_input_arg_registers(&self.image, address, end);
        let mut matches: Vec<ScriptMethodRecord> = Vec::new();
        let mut saw_ambiguous = false;
        for candidate in &bucket {
            if candidate.init_entries != parsed.init_entries
                || candidate.global_symbols != parsed.global_symbols
                || candidate.non_leaf_calls != parsed.non_leaf_calls
            {
                continue;
            }

            let Some(unique) = &candidate.unique_record else {
                saw_ambiguous = true;
                break;
            };

            if parsed.leaf_call_count == 0 && candidate.leaf_call_count == 0 {
                continue;
            }

            if reads_input_arg_registers(&self.image, candidate.start, candidate.end)
                != query_reads_args
            {
                continue;
            }

            if !matches.iter().any(|m| m.method() == unique.method()) {
                matches.push(unique.clone());
            }
        }

        if saw_ambiguous || matches.len() != 1 {
            if trace {
                eprintln!(
                    "[clones] 0x{address:X}: pass3 matched=null (ambig={saw_ambiguous}, count={}, init={}, globals={}, nonLeaf={}, leaf={})",
                    matches.len(),
                    parsed.init_entries.len(),
                    parsed.global_symbols.len(),
                    parsed.non_leaf_calls.len(),
                    parsed.leaf_call_count
                );
            }
            return None;
        }

        if trace {
            eprintln!(
                "[clones] 0x{address:X}: pass3 matched={} (init={}, globals={}, nonLeaf={}, leaf={})",
                matches[0].method(),
                parsed.init_entries.len(),
                parsed.global_symbols.len(),
                parsed.non_leaf_calls.len(),
                parsed.leaf_call_count
            );
        }
        Some(matches[0].clone())
    }

    /// 纯无调用、无分支、无全局引用的极短叶函数（如小结构体 `.ctor`，长度 ≤ 64 字节、末尾为 `ret`）。
    fn is_tiny_leaf_helper(&self, target: u64) -> bool {
        let Some(end) = self.bounds_end(target) else {
            return false;
        };
        let byte_length = end - target;
        if !(4..=64).contains(&byte_length) || byte_length & 3 != 0 {
            return false;
        }
        let Ok(bytes) = self.image.read_bytes(target, byte_length as i32) else {
            return false;
        };
        let count = bytes.len() / 4;
        if count == 0 {
            return false;
        }
        if read_u32_le(&bytes[(count - 1) * 4..]) != 0xD65F_03C0 {
            return false;
        }
        for i in 0..count - 1 {
            let w = read_u32_le(&bytes[i * 4..]);
            // 拒绝任何分支 / 调用 / 间接跳转 / adrp 全局引用
            if (w & 0x7C00_0000) == 0x1400_0000 // b / bl
                || (w & 0xFE00_0000) == 0xD600_0000 // br / blr / ret
                || (w & 0xFF00_0010) == 0x5400_0000 // b.cond
                || (w & 0x7E00_0000) == 0x3400_0000 // cbz / cbnz
                || (w & 0x7E00_0000) == 0x3600_0000 // tbz / tbnz
                || (w & 0x9F00_0000) == 0x9000_0000
            {
                // adrp
                return false;
            }
        }
        true
    }

    fn bounds_end(&self, address: u64) -> Option<u64> {
        self.indexes
            .lock()
            .expect("clone indexes poisoned")
            .bounds
            .as_ref()
            .and_then(|bounds| bounds.get(&address).copied())
    }

    /// 多个方法定义拥有 100% 相同的规范化机器码、初始化元数据、全局符号与外部调用（语义完全等价）时的确定性消歧：
    /// 1. 若函数体根本不读任何入参寄存器（纯常量/静态字段读取器，如 `Vector3.get_zero` 与若干仅写 `return Vector3.zero;`
    ///    的实例包装方法），且候选中恰好只有唯一一个无用户形参的静态方法，选该静态方法；
    /// 2. 若全部候选都声明在同一类型上且参数个数与返回类型相同（如 `Vector3.get_normalized()` 与内部 `Vector3.Normalize(Vector3*)`），
    ///    优先唯一不带原始指针形参的属性 getter / 实例方法。
    fn disambiguate_identical_code(
        &self,
        address: u64,
        end: u64,
        matches: &[ScriptMethodRecord],
    ) -> Option<ScriptMethodRecord> {
        if !reads_input_arg_registers(&self.image, address, end) {
            let static_zero_arg: Vec<&ScriptMethodRecord> = matches
                .iter()
                .filter(|m| {
                    is_static_zero_arg_signature(&m.signature)
                        || (m.signature.is_empty()
                            && self.describe_method.as_ref().is_some_and(|describe| {
                                describe(m)
                                    .is_some_and(|shape| shape.is_static && shape.param_count == 0)
                            }))
                })
                .collect();
            if static_zero_arg.len() == 1 {
                return Some(static_zero_arg[0].clone());
            }
        }

        let first_type = matches[0].method().declaring_type.clone();
        if matches
            .iter()
            .all(|m| m.method().declaring_type == first_type)
        {
            let mut parsed: Vec<Option<SignatureShape>> = Vec::with_capacity(matches.len());
            for m in matches {
                let sig = parse_signature_shape(&m.signature).or_else(|| {
                    self.describe_method
                        .as_ref()
                        .and_then(|describe| describe(m))
                        .map(|shape| SignatureShape {
                            return_type: shape.return_type.to_string(),
                            param_count: shape.param_count,
                            has_pointer_param: shape.has_pointer_param,
                        })
                });
                parsed.push(sig);
            }
            if parsed.iter().all(|p| p.is_some()) {
                let first = parsed[0].as_ref().expect("all some");
                let same_shape = parsed.iter().all(|p| {
                    let p = p.as_ref().expect("all some");
                    p.return_type == first.return_type && p.param_count == first.param_count
                });
                if same_shape {
                    let by_name = |record: &ScriptMethodRecord| {
                        record.method().name.as_ref().starts_with("get_")
                    };
                    let non_pointer_getters: Vec<&ScriptMethodRecord> = matches
                        .iter()
                        .zip(parsed.iter())
                        .filter(|(record, sig)| {
                            !sig.as_ref().expect("all some").has_pointer_param && by_name(record)
                        })
                        .map(|(record, _)| record)
                        .collect();
                    if non_pointer_getters.len() == 1 {
                        return Some(non_pointer_getters[0].clone());
                    }

                    let non_pointer: Vec<&ScriptMethodRecord> = matches
                        .iter()
                        .zip(parsed.iter())
                        .filter(|(_, sig)| !sig.as_ref().expect("all some").has_pointer_param)
                        .map(|(record, _)| record)
                        .collect();
                    if non_pointer.len() == 1 {
                        return Some(non_pointer[0].clone());
                    }

                    // Unity 6000+ 在值类型上新增了 `static R Foo(in T value)` 重载，与实例属性 `readonly R get_foo()`
                    // 在 AAPCS64 下签名完全同形（均接收 `T*` 于 x0、返回同型 R）且体指令逐条等价；
                    // 二者语义 100% 等价，择唯一的 `get_*` 属性读取器可避免退回 call.unknown 并还原自然属性写法。
                    if parsed.iter().all(|p| {
                        p.as_ref().expect("all some").has_pointer_param == first.has_pointer_param
                    }) {
                        let getters: Vec<&ScriptMethodRecord> =
                            matches.iter().filter(|record| by_name(record)).collect();
                        if getters.len() == 1 {
                            return Some(getters[0].clone());
                        }
                    }
                }
            }
        }

        None
    }

    fn ensure_canonical_index(&self) {
        {
            let indexes = self.indexes.lock().expect("clone indexes poisoned");
            if indexes.canonical_index.is_some() {
                return;
            }
        }

        let _guard = self.gate.lock().expect("clone gate poisoned");

        {
            let indexes = self.indexes.lock().expect("clone indexes poisoned");
            if indexes.canonical_index.is_some() {
                return;
            }
        }

        let bss_ranges: Vec<(u64, u64)> = self
            .image
            .sections
            .iter()
            .filter(|s| s.section_type == ElfSectionType::NO_BITS && s.size > 0)
            .map(|s| (s.address, s.address.wrapping_add(s.size)))
            .collect();
        let mut got_ranges: Vec<(u64, u64)> = self
            .image
            .got_ranges
            .iter()
            .map(|r| (r.start, r.start.wrapping_add(r.size)))
            .collect();
        if got_ranges.is_empty() {
            got_ranges = self
                .image
                .sections
                .iter()
                .filter(|s| (s.name == ".got" || s.name == ".got.plt") && s.size > 0)
                .map(|s| (s.address, s.address.wrapping_add(s.size)))
                .collect();
        }

        let bounds = {
            let indexes = self.indexes.lock().expect("clone indexes poisoned");
            indexes.bounds.clone()
        };

        let mut built_canonical: HashMap<u64, Vec<CanonicalFunction>> = HashMap::new();
        let mut built_metadata_call: HashMap<u64, Vec<CanonicalFunction>> = HashMap::new();
        if let Some(bounds) = &bounds {
            // 先装范围再建索引：TryBuildCanonicalTokens 要读它们（C# 里同一把 `_gate` 下赋值）。
            {
                let mut indexes = self.indexes.lock().expect("clone indexes poisoned");
                indexes.bss_ranges = Some(bss_ranges.clone());
                indexes.got_ranges = Some(got_ranges.clone());
            }
            for (start, items) in group_records_by_address(&self.records) {
                let Some(&end) = bounds.get(&start) else {
                    continue;
                };
                let Some(mut parsed) = try_build_canonical_tokens(self, start, end) else {
                    continue;
                };
                parsed.unique_record = if items.len() == 1 {
                    Some(items[0].clone())
                } else {
                    None
                };
                let hash = canonical_hash(&parsed.tokens);
                built_canonical
                    .entry(hash)
                    .or_default()
                    .push(parsed.clone());

                if parsed.init_entries.len() >= 4
                    && parsed.global_symbols.len() >= 2
                    && !parsed.non_leaf_calls.is_empty()
                {
                    let sig_hash = hash_metadata_and_calls(
                        &parsed.init_entries,
                        &parsed.global_symbols,
                        &parsed.non_leaf_calls,
                    );
                    built_metadata_call
                        .entry(sig_hash)
                        .or_default()
                        .push(parsed);
                }
            }
        }

        let mut indexes = self.indexes.lock().expect("clone indexes poisoned");
        if indexes.bss_ranges.is_none() {
            indexes.bss_ranges = Some(bss_ranges);
        }
        if indexes.got_ranges.is_none() {
            indexes.got_ranges = Some(got_ranges);
        }
        indexes.metadata_call_index = Some(built_metadata_call);
        indexes.canonical_index = Some(built_canonical);
    }

    fn is_bss_address(&self, address: u64) -> bool {
        let indexes = self.indexes.lock().expect("clone indexes poisoned");
        indexes
            .bss_ranges
            .as_ref()
            .is_some_and(|ranges| ranges.iter().any(|&(s, e)| address >= s && address < e))
    }

    fn is_got_address(&self, address: u64) -> bool {
        let indexes = self.indexes.lock().expect("clone indexes poisoned");
        indexes
            .got_ranges
            .as_ref()
            .is_some_and(|ranges| ranges.iter().any(|&(s, e)| address >= s && address < e))
    }

    fn try_resolve_got(&self, slot: u64) -> Option<u64> {
        match self.image.try_get_relocation_target(slot) {
            Some(target) if target != 0 => Some(target),
            _ => match self.image.try_read_pointer(slot) {
                Some(target) if target != 0 => Some(target),
                _ => None,
            },
        }
    }
}

fn group_records_by_address(records: &[ScriptMethodRecord]) -> Vec<(u64, Vec<ScriptMethodRecord>)> {
    // C# 的 `_records.GroupBy(r => r.Address)` 是 O(n)；线性查找分组是 O(n²)，
    // 记录数上万时建索引要跑几十秒。按首次出现顺序分组保持遍历顺序一致。
    let mut positions: HashMap<u64, usize> = HashMap::new();
    let mut groups: Vec<(u64, Vec<ScriptMethodRecord>)> = Vec::new();
    for record in records {
        match positions.get(&record.address) {
            Some(&index) => groups[index].1.push(record.clone()),
            None => {
                positions.insert(record.address, groups.len());
                groups.push((record.address, vec![record.clone()]));
            }
        }
    }
    groups
}

#[derive(Clone, Debug)]
struct SignatureShape {
    return_type: String,
    param_count: i32,
    has_pointer_param: bool,
}

fn is_static_zero_arg_signature(signature: &str) -> bool {
    let Some(open) = signature.find('(') else {
        return false;
    };
    let Some(close) = signature.rfind(')') else {
        return false;
    };
    if close <= open {
        return false;
    }
    let inner = signature[open + 1..close].trim();
    inner.is_empty() || inner == "const MethodInfo* method" || inner == "const MethodInfo*"
}

fn parse_signature_shape(signature: &str) -> Option<SignatureShape> {
    let open = signature.find('(')?;
    let close = signature.rfind(')')?;
    if open == 0 || close <= open {
        return None;
    }
    let prefix = signature[..open].trim();
    let last_space = prefix.rfind(' ')?;
    if last_space == 0 {
        return None;
    }
    let ret_type = prefix[..last_space].trim().to_string();
    let parts: Vec<&str> = signature[open + 1..close]
        .split(',')
        .map(|part| part.trim())
        .filter(|part| !part.is_empty())
        .filter(|part| !part.starts_with("const MethodInfo*"))
        .collect();
    let has_ptr = parts.iter().any(|p| p.contains('*'));
    Some(SignatureShape {
        return_type: ret_type,
        param_count: parts.len() as i32,
        has_pointer_param: has_ptr,
    })
}

fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

/// 粗略而保守地判定函数是否在写入前读取了任何 AAPCS64 入参寄存器（`x0..x7` / `v0..v7`）。
/// 返回 `false` 仅当在首个调用/分支前没有任何指令以未写入的 `x0..x7` / `v0..v7` 为源操作数，
/// 或整段函数体中所有对 `x0..x7` / `v0..v7` 的访问都在其被定值之后。
fn reads_input_arg_registers(image: &ElfImage, start: u64, end: u64) -> bool {
    if end <= start || end - start > 512 {
        return true;
    }
    let Ok(bytes) = image.read_bytes(start, (end - start) as i32) else {
        return true;
    };

    // 仅允许极简静态读取器（如 Vector3.get_zero）的指令子集：任何未识别指令保守视为读取入参。
    let mut written_gpr: u32 = 0; // bit r = 1 表示 x{r} 已被先写
    let count = bytes.len() / 4;
    for i in 0..count {
        let w = read_u32_le(&bytes[i * 4..]);
        if w == 0xD65F_03C0 {
            // ret
            continue;
        }

        if is_callee_saved_stack_op(w)
            || ((w & 0xFFC0_0000) == 0xD100_0000 && (w & 0x3FF) == 0x3FF)
            || ((w & 0xFFC0_0000) == 0x9100_0000 && (w & 0x3FF) == 0x3FF)
        {
            continue;
        }

        // adrp xD, page
        if (w & 0x9F00_0000) == 0x9000_0000 {
            written_gpr |= 1u32 << (w & 0x1F);
            continue;
        }

        // movz wD/xD, #imm
        if (w & 0x7F80_0000) == 0x5280_0000 {
            written_gpr |= 1u32 << (w & 0x1F);
            continue;
        }

        // add xD, xN, #imm12
        if (w & 0xFFC0_0000) == 0x9100_0000 {
            let rn = ((w >> 5) & 0x1F) as u32;
            if rn < 8 && (written_gpr & (1u32 << rn)) == 0 {
                return true;
            }
            written_gpr |= 1u32 << (w & 0x1F);
            continue;
        }

        // ldr / ldrb / strb / ldr s (unsigned offset): base Rn must not be unwritten x0..x7
        if (w & 0x3B00_0000) == 0x3900_0000 {
            let rn = ((w >> 5) & 0x1F) as u32;
            if rn < 8 && (written_gpr & (1u32 << rn)) == 0 {
                return true;
            }
            let is_load = ((w >> 22) & 1) != 0;
            let is_simd = ((w >> 26) & 1) != 0;
            let rt = (w & 0x1F) as u32;
            if !is_load && !is_simd && rt < 8 && (written_gpr & (1u32 << rt)) == 0 {
                return true;
            }
            if is_load && !is_simd {
                written_gpr |= 1u32 << rt;
            }
            continue;
        }

        // ldp s/d/q, [xN, #imm]
        if (w & 0x3E40_0000) == 0x2C40_0000 {
            let rn = ((w >> 5) & 0x1F) as u32;
            if rn < 8 && (written_gpr & (1u32 << rn)) == 0 {
                return true;
            }
            continue;
        }

        // cbz/cbnz/tbz/tbnz
        if (w & 0x7E00_0000) == 0x3400_0000 || (w & 0x7E00_0000) == 0x3600_0000 {
            let rt = (w & 0x1F) as u32;
            if rt < 8 && (written_gpr & (1u32 << rt)) == 0 {
                return true;
            }
            continue;
        }

        // bl target (uses x0..x7 if not written? Inside init guard only x0 is passed, already written by adrp+add/ldr)
        if (w & 0xFC00_0000) == 0x9400_0000 {
            if (written_gpr & 1) == 0 {
                return true;
            }
            continue;
        }

        return true;
    }

    false
}

fn hash_metadata_and_calls(
    init_entries: &[u64],
    global_symbols: &[u64],
    non_leaf_calls: &[u64],
) -> u64 {
    const OFFSET_BASIS: u64 = 14695_9810_3934_6656_037;
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = OFFSET_BASIS
        ^ ((init_entries.len() as u64) << 32)
        ^ ((global_symbols.len() as u64) << 16)
        ^ (non_leaf_calls.len() as u64);
    h = h.wrapping_mul(PRIME);
    for &item in init_entries {
        h ^= item;
        h = h.wrapping_mul(PRIME);
    }
    h ^= 0xCC01_0000_0000_0000;
    h = h.wrapping_mul(PRIME);
    for &item in global_symbols {
        h ^= item;
        h = h.wrapping_mul(PRIME);
    }
    h ^= 0xCC02_0000_0000_0000;
    h = h.wrapping_mul(PRIME);
    for &item in non_leaf_calls {
        h ^= item;
        h = h.wrapping_mul(PRIME);
    }
    h
}

fn canonical_hash(tokens: &[u64]) -> u64 {
    const OFFSET_BASIS: u64 = 14695_9810_3934_6656_037;
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = OFFSET_BASIS ^ (tokens.len() as u64);
    h = h.wrapping_mul(PRIME);
    for &token in tokens {
        h ^= token;
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// 清除指令覆写的通用寄存器上残留的 `adrp` 页基址，防止寄存器复用作普通对象指针后把 `[xR, #0]` 误认成静态全局地址。
fn clear_written_adrp_pages(
    w: u32,
    adrp_page: &mut [Option<u64>; 32],
    resolved_reg: Option<&mut [Option<u64>; 32]>,
) {
    fn clear(reg: i32, adrp_page: &mut [Option<u64>; 32], resolved_reg: &mut dyn FnMut(i32)) {
        if (0..31).contains(&reg) {
            adrp_page[reg as usize] = None;
            resolved_reg(reg);
        }
    }

    fn clear_without_resolved(
        reg: i32,
        adrp_page: &mut [Option<u64>; 32],
        resolved_reg: &mut Option<&mut [Option<u64>; 32]>,
    ) {
        clear(reg, adrp_page, &mut |r| {
            if let Some(resolved) = resolved_reg.as_mut() {
                resolved[r as usize] = None;
            }
        });
    }

    let mut resolved_holder = resolved_reg;
    // Data processing (immediate): bit[28:26] == 100 (adrp 已在调用前处理)
    if (w & 0x1C00_0000) == 0x1000_0000 {
        clear_without_resolved((w & 0x1F) as i32, adrp_page, &mut resolved_holder);
        return;
    }

    // Data processing (register): bit[27:25] == 101
    if (w & 0x0E00_0000) == 0x0A00_0000 {
        clear_without_resolved((w & 0x1F) as i32, adrp_page, &mut resolved_holder);
        return;
    }

    // Load/Store (bit[27] == 1, bit[25] == 0): 非 SIMD 的加载与回写基址
    if (w & 0x0A00_0000) == 0x0800_0000 {
        let is_simd = ((w >> 26) & 1) != 0;
        // Load/store register pair (bit[29:27] == x01 → bit[29] & bit[28:27] == 01)
        if (w & 0x3A00_0000) == 0x2800_0000 {
            let is_load = ((w >> 22) & 1) != 0;
            if is_load && !is_simd {
                clear_without_resolved((w & 0x1F) as i32, adrp_page, &mut resolved_holder);
                clear_without_resolved(((w >> 10) & 0x1F) as i32, adrp_page, &mut resolved_holder);
            }

            // pre-index (11) or post-index (01) writeback updates Rn
            if ((w >> 23) & 1) != 0 {
                clear_without_resolved(((w >> 5) & 0x1F) as i32, adrp_page, &mut resolved_holder);
            }

            return;
        }

        // Single register load/store (unsigned offset / pre/post/unscaled / reg offset)
        if (w & 0x3B00_0000) == 0x3900_0000 || (w & 0x3B20_0000) == 0x3800_0000 {
            let opc = (w >> 22) & 3;
            let is_load = opc != 0;
            if is_load && !is_simd {
                clear_without_resolved((w & 0x1F) as i32, adrp_page, &mut resolved_holder);
            }

            // pre/post-index writeback on unscaled/imm9 form: bit[24]==0 && bit[11:10] is 01 or 11
            if (w & 0x0100_0000) == 0 && ((w >> 10) & 1) != 0 {
                clear_without_resolved(((w >> 5) & 0x1F) as i32, adrp_page, &mut resolved_holder);
            }
        }
    }
}

fn try_build_canonical_tokens(
    clones: &ScriptMethodClones,
    start: u64,
    end: u64,
) -> Option<CanonicalFunction> {
    if end <= start {
        return None;
    }
    let byte_length = end - start;
    if byte_length < MINIMUM_BYTES || byte_length & 3 != 0 || byte_length > 8192 {
        return None;
    }
    let bytes = clones.image.read_bytes(start, byte_length as i32).ok()?;
    let count = bytes.len() / 4;
    let words: Vec<u32> = (0..count).map(|i| read_u32_le(&bytes[i * 4..])).collect();

    // 第 1 遍：跟踪 adrp 页基址，识别所有标准 s_Il2CppMethodInitialized 守卫块（含内联辅助带入的多处 .bss 守卫），
    // 并收集解析后的全局非 BSS 符号。
    let mut adrp_page: [Option<u64>; 32] = [None; 32];
    let mut resolved_reg: [Option<u64>; 32] = [None; 32];
    let mut bss_load_reg: i32 = -1;
    let mut bss_flag_addr: u64 = 0;
    let mut bss_load_idx: i32 = -1;
    let mut active_guard_branch_idx: i32 = -1;
    let mut active_skip_idx: i32 = -1;
    let mut guard_ranges: Vec<(i32, i32, i32)> = Vec::new();

    let mut global_symbols: BTreeSet<u64> = BTreeSet::new();
    let mut init_entries: Vec<u64> = Vec::new();
    let mut body_start_idx: i32 = 0;

    for i in 0..count {
        let i32_idx = i as i32;
        if active_skip_idx >= 0 && i32_idx >= active_skip_idx {
            active_guard_branch_idx = -1;
            active_skip_idx = -1;
        }

        let w = words[i];
        let pc = start.wrapping_add((i as u64) * 4);
        // adrp xD, page
        if (w & 0x9F00_0000) == 0x9000_0000 {
            let rd = (w & 0x1F) as usize;
            let immlo = (w >> 29) & 0x3;
            let immhi = (w >> 5) & 0x7_FFFF;
            let imm21 = sign_extend(((immhi << 2) | immlo) as u64, 21);
            adrp_page[rd] = Some(((pc & !0xFFF) as i64).wrapping_add(imm21 << 12) as u64);
            resolved_reg[rd] = None;
            continue;
        }

        // add xD, xN, #imm12
        if (w & 0xFFC0_0000) == 0x9100_0000 {
            let rd = (w & 0x1F) as i32;
            let rn = ((w >> 5) & 0x1F) as i32;
            if rn != 31 && adrp_page[rn as usize].is_some() {
                let page = adrp_page[rn as usize].unwrap();
                let addr = page.wrapping_add(((w >> 10) & 0xFFF) as u64);
                if rd != 31 {
                    adrp_page[rd as usize] = None;
                    resolved_reg[rd as usize] = Some(addr);
                }
                if !clones.is_bss_address(addr) {
                    global_symbols.insert(addr);
                }
            } else if rd != 31 {
                adrp_page[rd as usize] = None;
                resolved_reg[rd as usize] = None;
            }
            continue;
        }

        // ldr xD, [xN, #imm12*8]
        if (w & 0xFFC0_0000) == 0xF940_0000 {
            let rd = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            if rn != 31 && adrp_page[rn].is_some() {
                let page = adrp_page[rn].unwrap();
                let slot = page.wrapping_add((((w >> 10) & 0xFFF) as u64) << 3);
                adrp_page[rd] = None;
                if clones.is_got_address(slot)
                    && let Some(got_target) = clones.try_resolve_got(slot)
                {
                    resolved_reg[rd] = Some(got_target);
                    if !clones.is_bss_address(got_target) {
                        global_symbols.insert(got_target);
                    }
                } else {
                    resolved_reg[rd] = Some(slot);
                    if !clones.is_bss_address(slot) {
                        global_symbols.insert(slot);
                    }
                }
            } else {
                adrp_page[rd] = None;
                resolved_reg[rd] = None;
            }
            continue;
        }

        // ldrb wD, [xN, #imm12] — 识别 .bss 标志读（不限于入口前 16 条：内联辅助会带入多处 .bss 守卫）
        if (w & 0xFFC0_0000) == 0x3940_0000 {
            let rd = (w & 0x1F) as i32;
            let rn = ((w >> 5) & 0x1F) as i32;
            if active_guard_branch_idx < 0 && rn != 31 && adrp_page[rn as usize].is_some() {
                let page = adrp_page[rn as usize].unwrap();
                let addr = page.wrapping_add(((w >> 10) & 0xFFF) as u64);
                if clones.is_bss_address(addr) {
                    bss_load_reg = rd;
                    bss_flag_addr = addr;
                    bss_load_idx = i32_idx;
                }
            }
            adrp_page[rd as usize] = None;
            resolved_reg[rd as usize] = None;
            continue;
        }

        // cbnz wT, skip / tbnz wT, #0, skip（跳过初始化块）
        // 以及入口处的反向极性 cbz wT, initStart / tbz wT, #0, initStart（跨过复制的快速路径跳进初始化块，末尾 strb 写同一 .bss 标志后即正文）。
        if active_guard_branch_idx < 0 && bss_load_idx >= 0 && i32_idx - bss_load_idx <= 4 {
            let rt = (w & 0x1F) as i32;
            let mut target: Option<u64> = None;
            let mut jumps_to_init = false;
            if (w & 0xFF00_0000) == 0x3500_0000 && rt == bss_load_reg {
                let imm19 = sign_extend(((w >> 5) & 0x7_FFFF) as u64, 19);
                target = Some(((pc as i64).wrapping_add(imm19 << 2)) as u64);
            } else if (w & 0xFFF8_0000) == 0x3700_0000 && rt == bss_load_reg {
                let imm14 = sign_extend(((w >> 5) & 0x3FFF) as u64, 14);
                target = Some(((pc as i64).wrapping_add(imm14 << 2)) as u64);
            } else if bss_load_idx < 16
                && guard_ranges.is_empty()
                && (w & 0xFF00_0000) == 0x3400_0000
                && rt == bss_load_reg
            {
                let imm19 = sign_extend(((w >> 5) & 0x7_FFFF) as u64, 19);
                target = Some(((pc as i64).wrapping_add(imm19 << 2)) as u64);
                jumps_to_init = true;
            } else if bss_load_idx < 16
                && guard_ranges.is_empty()
                && (w & 0xFFF8_0000) == 0x3600_0000
                && rt == bss_load_reg
            {
                let imm14 = sign_extend(((w >> 5) & 0x3FFF) as u64, 14);
                target = Some(((pc as i64).wrapping_add(imm14 << 2)) as u64);
                jumps_to_init = true;
            }

            if let Some(branch_target) = target
                && branch_target > pc
                && branch_target < end
                && (branch_target - start) & 3 == 0
            {
                let target_idx = ((branch_target - start) / 4) as i32;
                if !jumps_to_init {
                    // 验证跳转前最后一条写回的是同一 .bss 标志（strb w, [xBss, #off]）
                    if target_idx >= i32_idx + 3 {
                        let last_word = words[(target_idx - 1) as usize];
                        if (last_word & 0xFFC0_0000) == 0x3900_0000 {
                            let srn = ((last_word >> 5) & 0x1F) as i32;
                            let soff = ((last_word >> 10) & 0xFFF) as u64;
                            if srn != 31
                                && adrp_page[srn as usize].is_some()
                                && adrp_page[srn as usize].unwrap().wrapping_add(soff)
                                    == bss_flag_addr
                            {
                                active_guard_branch_idx = i32_idx;
                                active_skip_idx = target_idx;
                                if guard_ranges.is_empty() && bss_load_idx < 16 {
                                    body_start_idx = target_idx;
                                }
                                guard_ranges.push((i32_idx, target_idx, bss_load_idx));
                                bss_load_idx = -1;
                            }
                        }
                    }
                } else if target_idx <= i32_idx + 6 {
                    // 正向扫描 init 块直至写回同一 .bss 标志的 strb，之后即正文起点。
                    let limit = (count as i32).min(target_idx + 96);
                    let mut k = target_idx;
                    while k < limit {
                        let kw = words[k as usize];
                        if (kw & 0xFFC0_0000) == 0x3900_0000 {
                            let srn = ((kw >> 5) & 0x1F) as i32;
                            let soff = ((kw >> 10) & 0xFFF) as u64;
                            if srn != 31
                                && adrp_page[srn as usize].is_some()
                                && adrp_page[srn as usize].unwrap().wrapping_add(soff)
                                    == bss_flag_addr
                                && k >= target_idx + 2
                            {
                                active_guard_branch_idx = target_idx - 1;
                                active_skip_idx = k + 1;
                                body_start_idx = k + 1;
                                guard_ranges.push((target_idx - 1, k + 1, bss_load_idx));
                                bss_load_idx = -1;
                                break;
                            }
                        }
                        k += 1;
                    }
                }
            }
        }

        // bl target（在任意守卫块内记录 (target, x0)）
        if (w & 0xFC00_0000) == 0x9400_0000 {
            let imm26 = sign_extend((w & 0x03FF_FFFF) as u64, 26);
            let target = ((pc as i64).wrapping_add(imm26 << 2)) as u64;
            if active_guard_branch_idx >= 0
                && i32_idx > active_guard_branch_idx
                && i32_idx < active_skip_idx
            {
                init_entries.push(target);
                if let Some(init_sym) = resolved_reg[0] {
                    init_entries.push(init_sym);
                }
            }

            // caller-saved x0..x18 清空
            for r in 0..=18 {
                adrp_page[r] = None;
                resolved_reg[r] = None;
            }
            continue;
        }

        // 其它任何覆写通用寄存器的指令（如 `mov x22, x0`、`ldp`、`ldr w`、算术/位运算等）必须清掉该寄存器上残留的 adrp 页基址，
        // 否则后续 `[x22, #0]`（例如读数组对象头）会被误算成 `.bss` 页基址并污染 globalSymbols。
        clear_written_adrp_pages(w, &mut adrp_page, Some(&mut resolved_reg));
    }

    let is_inside_guard = |idx: i32| -> bool {
        guard_ranges
            .iter()
            .any(|&(branch_start, skip_end, load_idx)| {
                idx == load_idx || (idx >= branch_start && idx < skip_end)
            })
    };

    // 第 2 遍：为 [bodyStartIdx, count) 生成规范化指令流（忽略序言/尾声、全部 .bss 守卫、纯寄存器搬移、adrp/GOT 物化与寄存器号）。
    let capacity = count + global_symbols.len() + init_entries.len() + 4;
    let mut body_tokens: Vec<u64> = Vec::with_capacity(capacity);
    let mut external_calls: i32 = 0;
    let mut non_leaf_calls: Vec<u64> = Vec::new();
    let mut leaf_call_count: i32 = 0;
    let mut post_adrp: [Option<u64>; 32] = [None; 32];

    // 先放初始化元数据摘要 + 全局非 BSS 符号集合（两者都是确定性排序/保序的绝对地址）。
    body_tokens.push(0xAA01_0000_0000_0000 | (init_entries.len() as u64));
    body_tokens.extend_from_slice(&init_entries);

    body_tokens.push(0xAA02_0000_0000_0000 | (global_symbols.len() as u64));
    body_tokens.extend(global_symbols.iter().copied());

    body_tokens.push(0xAA03_0000_0000_0000);
    let mut body_op_count: i32 = 0;
    for i in body_start_idx..count as i32 {
        if is_inside_guard(i) {
            continue;
        }

        let w = words[i as usize];
        let pc = start.wrapping_add((i as u64) * 4);

        // 忽略 adrp 及基于 adrp 的 add / GOT-ldr（已由 globalSymbols 精确表达）
        if (w & 0x9F00_0000) == 0x9000_0000 {
            let rd = (w & 0x1F) as usize;
            let immlo = (w >> 29) & 0x3;
            let immhi = (w >> 5) & 0x7_FFFF;
            let imm21 = sign_extend(((immhi << 2) | immlo) as u64, 21);
            post_adrp[rd] = Some(((pc & !0xFFF) as i64).wrapping_add(imm21 << 12) as u64);
            continue;
        }

        if (w & 0xFFC0_0000) == 0x9100_0000 {
            let rd = (w & 0x1F) as i32;
            let rn = ((w >> 5) & 0x1F) as i32;
            if rn != 31 && post_adrp[rn as usize].is_some() {
                if rd != 31 {
                    post_adrp[rd as usize] = None;
                }
                continue;
            }

            if rd != 31 {
                post_adrp[rd as usize] = None;
            }

            // 忽略 add sp, sp, #imm 栈帧恢复
            if rd == 31 && rn == 31 {
                continue;
            }
        }

        if (w & 0xFFC0_0000) == 0xD100_0000 && (w & 0x3FF) == 0x3FF {
            // sub sp, sp, #imm 栈帧分配
            continue;
        }

        if (w & 0xFFC0_0000) == 0xF940_0000 {
            let rd = (w & 0x1F) as usize;
            let rn = ((w >> 5) & 0x1F) as usize;
            if rn != 31 && post_adrp[rn].is_some() {
                let page = post_adrp[rn].unwrap();
                let slot = page.wrapping_add((((w >> 10) & 0xFFF) as u64) << 3);
                post_adrp[rd] = None;
                if clones.is_got_address(slot) {
                    continue;
                }
            } else {
                post_adrp[rd] = None;
            }
        }

        // 忽略纯寄存器搬移 mov xD/wD, xM/wM (orr Rd, xzr/wzr, Rm)
        if (w & 0x7FE0_FFE0) == 0x2A00_03E0 {
            let rd = (w & 0x1F) as i32;
            if rd != 31 {
                post_adrp[rd as usize] = None;
            }
            continue;
        }

        // 忽略尾声/序言 callee-saved 栈存取（stp/ldp/str/ldr 基址为 sp 且寄存器为 x19..x30）
        if is_callee_saved_stack_op(w) {
            clear_written_adrp_pages(w, &mut post_adrp, None);
            continue;
        }

        // 外部 bl / 尾调 b
        if (w & 0x7C00_0000) == 0x1400_0000 {
            let imm26 = sign_extend((w & 0x03FF_FFFF) as u64, 26);
            let target = ((pc as i64).wrapping_add(imm26 << 2)) as u64;
            if (w & 0x8000_0000) == 0 && target >= start && target < end {
                body_tokens.push(if target >= pc {
                    0xBB01_0000_0000_0001
                } else {
                    0xBB01_0000_0000_0002
                });
            } else {
                external_calls += 1;
                if clones.is_tiny_leaf_helper(target) {
                    leaf_call_count += 1;
                } else {
                    non_leaf_calls.push(target);
                }
                body_tokens.push(0xBB02_0000_0000_0000 | ((w & 0xFC00_0000) as u64));
                body_tokens.push(target);
            }

            if (w & 0x8000_0000) != 0 {
                for page in post_adrp.iter_mut().take(19) {
                    *page = None;
                }
            }

            body_op_count += 1;
            continue;
        }

        clear_written_adrp_pages(w, &mut post_adrp, None);

        // b.cond / cbz / cbnz / tbz / tbnz：保留操作码+条件+方向（抹寄存器号和具体位移）
        if (w & 0xFF00_0010) == 0x5400_0000 {
            let imm19 = sign_extend(((w >> 5) & 0x7_FFFF) as u64, 19);
            body_tokens.push(
                0xBB03_0000_0000_0000 | ((w & 0xF) as u64) | if imm19 >= 0 { 0x100 } else { 0x200 },
            );
            body_op_count += 1;
            continue;
        }

        if (w & 0x7E00_0000) == 0x3400_0000 {
            let imm19 = sign_extend(((w >> 5) & 0x7_FFFF) as u64, 19);
            // 统一 32/64 位 cbz/cbnz（不区分寄存器号）
            body_tokens.push(
                0xBB04_0000_0000_0000
                    | (((w >> 24) & 0xFF) as u64)
                    | if imm19 >= 0 { 0x1000 } else { 0x2000 },
            );
            body_op_count += 1;
            continue;
        }

        if (w & 0x7E00_0000) == 0x3600_0000 {
            let imm14 = sign_extend(((w >> 5) & 0x3FFF) as u64, 14);
            body_tokens.push(
                0xBB05_0000_0000_0000
                    | (((w >> 19) & 0x1FFF) as u64)
                    | if imm14 >= 0 { 0x10_0000 } else { 0x20_0000 },
            );
            body_op_count += 1;
            continue;
        }

        // 无符号立即数偏移 load/store（保留操作码、宽度、符号与完整 12 位偏移，仅抹 Rt/Rn）
        if (w & 0x3B00_0000) == 0x3900_0000 {
            body_tokens.push(0xBB06_0000_0000_0000 | ((w & 0xFFFF_FC00) as u64));
            body_op_count += 1;
            continue;
        }

        // ret
        if w == 0xD65F_03C0 {
            body_tokens.push(0xBBFF_0000_0000_0000);
            body_op_count += 1;
            continue;
        }

        // 其它指令：保留操作码与立即数字段，抹去通用/浮点目标与源寄存器号（低 10 位）
        body_tokens.push(0xBB07_0000_0000_0000 | ((w & 0xFFFF_FC00) as u64));
        body_op_count += 1;
    }

    // 必须有至少 1 个全局非 BSS 符号或外部调用，且体长度足够，杜绝极短 getter 误撞。
    if (global_symbols.is_empty() && external_calls == 0) || body_op_count < 4 {
        return None;
    }

    Some(CanonicalFunction {
        start,
        end,
        tokens: body_tokens,
        init_entries,
        global_symbols: global_symbols.into_iter().collect(),
        non_leaf_calls,
        leaf_call_count,
        unique_record: None,
    })
}

fn is_callee_saved_stack_op(w: u32) -> bool {
    let rn = (w >> 5) & 0x1F;
    if rn != 31 {
        return false;
    }

    // stp / ldp with base sp: bits[29:27]=101 (GPR) or 001/101 (SIMD)
    if (w & 0x3A00_0000) == 0x2800_0000 {
        let rt = (w & 0x1F) as i32;
        let rt2 = ((w >> 10) & 0x1F) as i32;
        return is_callee_saved_reg(rt) && is_callee_saved_reg(rt2);
    }

    // str / ldr pre/post-indexed or unsigned-offset with base sp
    if (w & 0x3B20_0400) == 0x3800_0400 || (w & 0x3B00_0000) == 0x3900_0000 {
        let rt = (w & 0x1F) as i32;
        return is_callee_saved_reg(rt);
    }

    false
}

fn is_callee_saved_reg(reg: i32) -> bool {
    (19..=30).contains(&reg)
}

fn try_hash_function(image: &ElfImage, start: u64, end: u64) -> Option<u64> {
    if end <= start {
        return None;
    }
    let byte_length = end - start;
    if byte_length < MINIMUM_BYTES || byte_length & 3 != 0 || byte_length > i32::MAX as u64 {
        return None;
    }
    let bytes = image.read_bytes(start, byte_length as i32).ok()?;

    const OFFSET_BASIS: u64 = 14695_9810_3934_6656_037;
    const PRIME: u64 = 1_099_511_628_211;
    let mut h = OFFSET_BASIS ^ byte_length;
    h = h.wrapping_mul(PRIME);

    for offset in (0..bytes.len()).step_by(4) {
        let word = read_u32_le(&bytes[offset..]);
        let (normalized_word, target) =
            normalize_instruction(word, start + offset as u64, start, end);
        h ^= normalized_word as u64;
        h = h.wrapping_mul(PRIME);
        if target != 0 {
            h ^= target;
            h = h.wrapping_mul(PRIME);
        }
    }

    Some(h)
}

fn normalized_equal(image: &ElfImage, start_a: u64, end_a: u64, start_b: u64, end_b: u64) -> bool {
    let byte_length = end_a - start_a;
    if byte_length != end_b - start_b || byte_length > i32::MAX as u64 {
        return false;
    }
    let Ok(bytes_a) = image.read_bytes(start_a, byte_length as i32) else {
        return false;
    };
    let Ok(bytes_b) = image.read_bytes(start_b, byte_length as i32) else {
        return false;
    };

    for offset in (0..bytes_a.len()).step_by(4) {
        let word_a = read_u32_le(&bytes_a[offset..]);
        let word_b = read_u32_le(&bytes_b[offset..]);
        let norm_a = normalize_instruction(word_a, start_a + offset as u64, start_a, end_a);
        let norm_b = normalize_instruction(word_b, start_b + offset as u64, start_b, end_b);
        if norm_a != norm_b {
            return false;
        }
    }

    true
}

fn normalize_instruction(word: u32, pc: u64, start: u64, end: u64) -> (u32, u64) {
    // b (000101) / bl (100101)
    if (word & 0x7C00_0000) == 0x1400_0000 {
        let imm26 = sign_extend((word & 0x03FF_FFFF) as u64, 26);
        let target = ((pc as i64).wrapping_add(imm26 << 2)) as u64;
        if (word & 0x8000_0000) == 0 && target >= start && target < end {
            return (word, 0);
        }
        return (word & 0xFC00_0000, target);
    }

    // adr (op=0, bits[28:24]=10000) / adrp (op=1, bits[28:24]=10000)
    if (word & 0x1F00_0000) == 0x1000_0000 {
        let immlo = (word >> 29) & 0x3;
        let immhi = (word >> 5) & 0x7_FFFF;
        let imm21 = sign_extend(((immhi << 2) | immlo) as u64, 21);
        if (word & 0x8000_0000) != 0 {
            let page = (((pc & !0xFFF) as i64).wrapping_add(imm21 << 12)) as u64;
            return (word & 0x9F00_001F, page);
        }

        let target = ((pc as i64).wrapping_add(imm21)) as u64;
        return if target >= start && target < end {
            (word & 0x9F00_001F, (target - start) | (1u64 << 63))
        } else {
            (word & 0x9F00_001F, target)
        };
    }

    // ldr (literal): bits[29:27]=011, bit[25]=0, bit[24]=0 => (word & 0x3B000000) == 0x18000000
    if (word & 0x3B00_0000) == 0x1800_0000 {
        let imm19 = sign_extend(((word >> 5) & 0x7_FFFF) as u64, 19);
        let target = ((pc as i64).wrapping_add(imm19 << 2)) as u64;
        return if target >= start && target < end {
            (word & 0xFF00_001F, (target - start) | (1u64 << 63))
        } else {
            (word & 0xFF00_001F, target)
        };
    }

    (word, 0)
}

fn sign_extend(value: u64, bits: u32) -> i64 {
    let shift = 64 - bits;
    ((value << shift) as i64) >> shift
}
