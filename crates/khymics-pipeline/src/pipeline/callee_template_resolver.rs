//! Port of `Khymics.Decompiler/Pipeline/CalleeTemplateResolver.cs` (2,302 lines).
//!
//! 反内联的外部事实：访问掩码、类型嵌套 / 继承 / 程序集关系来自 global-metadata；候选方法的代码地址
//! 来自同一二进制（script.json 的地址表是 methodPointers / genericMethodPointers 按实例化展开的结果）；
//! 模板体由本会话惰性提升、按地址缓存。会话构造完管道之后再 [`CalleeTemplateResolver::attach`]。
//!
//! `ScriptMethodRecord` 用 canonical 的
//! `crate::benchmarking::script_method_catalog::ScriptMethodRecord`。
//!
//! NOTE(port) — 真正的接缝（其余均为 1:1 直译）：
//! - 会话面：C# 直接持有并发构造的 `NativeDecompilerSession`（313+ 方法面）并调用
//!   `TryReadCode` / `NestedLiftDepth` / `AnalyzeSemanticRecord` / `StructureSemanticRecord` /
//!   `IsLeafReader`，且每次提升前用当时线程的 `ActiveCancellation` 令牌
//!   `ThrowIfCancellationRequested()`。Rust 的 sibling 会话（`crate::pipeline::native_decompiler_session`，
//!   在飞）落盘时以本文件的 [`CalleeTemplateSession`] trait 实现这些面（令牌留在会话内部、
//!   trait 方法只进不出）；C# 靠「抛特定异常 → 记 null / InvalidOperation → transient」的失败分类
//!   在 Rust 侧收敛为 `Option`（失败返回 `None` 即记缓存，transient 只剩提升中 / 嵌套过深两路），
//!   会话实现须把那些失败吞成 `None` 而不是 panic。
//! - 友元程序集：C# 构造时从 `adapters.CustomAttributes.GetInternalsVisibleTo()` 取数；Rust 的
//!   `FactDbSemanticAdapters.custom_attributes` 只是不透明的 `Arc<()>` 槽、无访问器。canonical
//!   替身是构造参数 `internals_visible_to`（`CustomAttributeCatalog::get_internals_visible_to()`
//!   的结果照形状传入，键是镜像下标），lead 接线时从 catalog 现取现传。
//! - 按 token 取字段：C# `adapters.OutliningFieldByToken` 在 Rust 是
//!   `fact_db_semantic_adapters` 的 `pub(crate)` 方法，本 crate 够不着；这里按同一算法
//!   （facts 里 token 唯一 + 声明类型程序集相符才算）用公共面复刻，见 `field_definition_by_token_local`。
//!   canonical 替身：把适配器的 `field_definition_by_token` 提为 `pub`。
//! - `Arm64MemoryOperand::try_range` 在 frontend 是 `pub(crate)`，本 crate 够不着；
//!   `arm64_memory_try_range` 按 frontend 原文件逐字复刻。canonical 替身：把该类型提为 `pub`。
//! - `StructuredBody` 的固有方法 [`CalleeTemplateResolver::structured_body`] 返回
//!   `Option<StructuredStatement>`；trait 面 `ICalleeOutliningFacts::structured_body` 以
//!   `Arc` 包装转发到它。
//! - C# 的 `ConcurrentDictionary` 本地缓存字段在 Rust 是 `Mutex<HashMap>`；方法面按 trait 的
//!   `&self` 收，缓存全走内部锁（house 惯例）。

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticMethod, TypeConstraint,
};
use khymics_core::model::{FieldKey, MethodKey, TypeKey};
use khymics_frontend::disasm::arm64_jump_table_resolver::ResolvedJumpTable;
use khymics_frontend::disasm::arm64_memory_operand::Arm64MemoryOperand;
use khymics_frontend::disasm::method_boundaries::IMethodBoundaryProvider;
use khymics_frontend::metadata::fact_models::{
    FieldDefinition, MethodDefinition, TypeDefinition, TypeModel,
};
use khymics_frontend::metadata::metadata_members::{
    DefinitionRange, MetadataMemberModel, MetadataMethodMember,
};
use khymics_passes::semantics::callee_outlining_facts::{
    ICalleeOutliningFacts, OutliningCandidate, OutliningMember,
};
use khymics_passes::semantics::fact_db_semantic_adapters::FactDbSemanticAdapters;
use khymics_passes::semantics::semantic_resolvers::{
    IInstanceFieldLookup, is_primitive_value_type,
};
use khymics_passes::structuring::structured_ast::StructuredStatement;
use khymics_passes::structuring::value_function_templates::ValueFunctionTemplates;

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

/// C# `ConcurrentDictionary<ulong, SemanticMethod?>`（会话跨 worker 共享的那份）。
pub struct CalleeBodyCacheInner {
    pub entries: HashMap<u64, Option<SemanticMethod>>,
    pub blocks: usize,
}

impl CalleeBodyCacheInner {
    pub fn new() -> Self {
        Self {
            entries: HashMap::default(),
            blocks: 0,
        }
    }

    /// 存一个体；满了就不存（不逐出）。逐出会让原本常驻的体之后被重提，
    /// 而重提可能撞上递归保护 / 嵌套上限而拿不到体，输出就随调度变了。
    pub fn store(&mut self, address: u64, body: Option<SemanticMethod>, blocks: usize) -> bool {
        if self.entries.contains_key(&address) {
            return false;
        }
        if self.entries.len() >= MAX_CACHED_BODY_ENTRIES || self.blocks + blocks > MAX_CACHED_BODY_BLOCKS
        {
            return false;
        }
        self.entries.insert(address, body);
        self.blocks += blocks;
        true
    }
}
pub type CalleeBodyCache = Arc<Mutex<CalleeBodyCacheInner>>;
/// C# `ConcurrentDictionary<ulong, StructuredStatement.Block?>`。
pub struct CalleeStructuredBodyCacheInner {
    pub entries: HashMap<u64, Option<StructuredStatement>>,
    pub blocks: usize,
}
pub type CalleeStructuredBodyCache = Arc<Mutex<CalleeStructuredBodyCacheInner>>;
/// 每个被调方模板体提升时登记进会话跳转表注册表的表（按方法地址）。
/// 注册表是每个并行 worker 私有的，模板体却跨 worker 共享：别的 worker 复用
/// 缓存体时要把这些表补登记进自己的注册表，否则模板里的 switch 找不到表。
pub type CalleeJumpTableCache = Arc<Mutex<HashMap<u64, Vec<ResolvedJumpTable>>>>;

/// 会话面（C# `NativeDecompilerSession` 在本文件用到的子集）：
///
/// - `try_read_code` ← `TryReadCode(address, out word)`；
/// - `nested_lift_depth` ← `NestedLiftDepth`（会话侧 = 访问器提升集合 + 本解析器 `active_nesting_count`）；
/// - `analyze_semantic_record` ← `AnalyzeSemanticRecord(record, token)`；
/// - `structure_semantic_record` ← `StructureSemanticRecord(record, semantic, token)`；
/// - `is_leaf_reader` ← `IsLeafReader(address, out receiverOnly, out reads)`，`None` 即「不是」。
pub trait CalleeTemplateSession: Send + Sync {
    /// Non-AArch64 images (arm32/x64): `touch_of` scans ARM64 encodings, so it cannot judge.
    fn is_arm64(&self) -> bool {
        false
    }
    fn try_read_code(&self, address: u64) -> Option<u32>;
    fn nested_lift_depth(&self) -> i32;
    fn analyze_semantic_record(&self, record: &ScriptMethodRecord) -> Option<SemanticMethod>;
    fn structure_semantic_record(
        &self,
        record: &ScriptMethodRecord,
        semantic: &SemanticMethod,
    ) -> Option<StructuredStatement>;
    fn is_leaf_reader(&self, address: u64) -> Option<(bool, Vec<(i64, i32)>)>;
    fn snapshot_jump_tables(&self, addresses: &[u64]) -> Vec<ResolvedJumpTable>;
    fn register_jump_tables(&self, tables: &[ResolvedJumpTable]);
}

const MAX_CANDIDATE_BYTES: i32 = 640;
const MAX_CANDIDATES: usize = 16;

/// <summary>候选声明类型的上限（成员声明类型、外层、嵌在里面的类型合计）：嵌套类型多的类（一堆状态机 / 显示类）不逐个枚举到底。</summary>
const MAX_NESTED_OWNERS: usize = 32;
const MAX_NESTING: i32 = 2;

// ECMA-335 II.23.1.10 MethodAttributes / II.23.1.11 MethodImplAttributes / II.23.1.15 TypeAttributes
const METHOD_ACCESS_MASK: i32 = 0x0007;
const METHOD_STATIC: i32 = 0x0010;
const METHOD_FINAL: i32 = 0x0020;
const METHOD_VIRTUAL: i32 = 0x0040;
const METHOD_ABSTRACT: i32 = 0x0400;
const METHOD_RT_SPECIAL_NAME: i32 = 0x1000;
const IMPL_AGGRESSIVE_INLINING: i32 = 0x0100;
const TYPE_SEALED: u32 = 0x0100;
const FIELD_ACCESS_MASK: i32 = 0x0007;
const FIELD_INIT_ONLY: i32 = 0x0020;
const FIELD_STATIC: i32 = 0x0010;

const MAX_CACHED_BODY_ENTRIES: usize = 4096;
/// 缓存里所有体加起来的块数上限（按语义体的块数计）：大方法一个体就几 MB，
/// 只按条数封顶挡不住内存涨到十几 GB。
const MAX_CACHED_BODY_BLOCKS: usize = 60_000;

/// <summary>AArch64 <c>ret</c>（<c>RET X30</c>）。</summary>
const RETURN_INSTRUCTION: u32 = 0xD65F03C0;

/// `InstanceOffsetFields.ObjectHeader`（passes 侧常量未对 pipeline 公开出此名；值同 C#）。
const OBJECT_HEADER: i64 = 16;

thread_local! {
    /// 正在提升的方法地址（递归保护）。按线程记：并行导出时两个 worker 同时提升同一个
    /// 被调方法不是递归，共享一张表会把其中一个当成递归、拿不到体（输出随调度变）。
    static LIFTING: std::cell::RefCell<HashSet<u64>> = std::cell::RefCell::new(HashSet::default());
}

fn lifting_contains(address: u64) -> bool {
    LIFTING.with(|set| set.borrow().contains(&address))
}

fn lifting_insert(address: u64) {
    LIFTING.with(|set| {
        set.borrow_mut().insert(address);
    });
}

fn lifting_remove(address: u64) {
    LIFTING.with(|set| {
        set.borrow_mut().remove(&address);
    });
}

fn lifting_len() -> i32 {
    LIFTING.with(|set| set.borrow().len() as i32)
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .expect("callee template resolver lock poisoned")
}

/// 跨 worker 的提升去重：同一个地址只让一个线程提升，别的线程等它落进共享缓存。
pub(crate) struct LiftInFlight {
    done: Mutex<bool>,
    cv: Condvar,
}

/// 等别的线程提升完的上限；超时就不等了（自己提升，最坏退回重复提升）。
pub(crate) const LIFT_WAIT: std::time::Duration = std::time::Duration::from_millis(3000);

pub(crate) static C_LIFT_CALLS: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.calls");
pub(crate) static C_LIFT_HIT: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.hit");
pub(crate) static C_LIFT_TIME: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.time");
pub(crate) static C_LIFT_FULL: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.full");
pub(crate) static C_LIFT_WAIT: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.wait");
pub(crate) static C_STRUCT_TIME: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.struct_time");
pub(crate) static C_STRUCT_FULL: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.struct_full");
pub(crate) static C_LIFT_ENTRIES: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.entries");
pub(crate) static C_SEED_INSERT: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.seed_insert");
pub(crate) static C_SEED_REJECT: khymics_core::prof::Counter =
    khymics_core::prof::Counter::new("lift.seed_reject");

fn lift_in_flight() -> &'static Mutex<HashMap<u64, Arc<LiftInFlight>>> {
    static IN_FLIGHT: OnceLock<Mutex<HashMap<u64, Arc<LiftInFlight>>>> = OnceLock::new();
    IN_FLIGHT.get_or_init(|| Mutex::new(HashMap::default()))
}

/// 认领某个地址的提升；已被别的线程认领时返回它的完成信号。
pub(crate) fn claim_lift(address: u64) -> Result<(), Arc<LiftInFlight>> {
    let mut map = lock(lift_in_flight());
    if let Some(existing) = map.get(&address) {
        return Err(existing.clone());
    }
    map.insert(
        address,
        Arc::new(LiftInFlight {
            done: Mutex::new(false),
            cv: Condvar::new(),
        }),
    );
    Ok(())
}

/// 认领者提升完（成功或失败）后放行等待的线程。
pub(crate) fn finish_lift(address: u64) {
    let entry = lock(lift_in_flight()).remove(&address);
    if let Some(entry) = entry {
        *lock(&entry.done) = true;
        entry.cv.notify_all();
    }
}

/// 等别的线程提升完；超时返回。
pub(crate) fn wait_lift(entry: &LiftInFlight, timeout: std::time::Duration) {
    let guard = lock(&entry.done);
    if *guard {
        return;
    }
    let _ = entry.cv.wait_timeout(guard, timeout);
}

fn range_end(range: DefinitionRange) -> i32 {
    range.start + range.count
}

fn trim_dll(name: &str) -> &str {
    if name.len() >= 4
        && name
            .get(name.len() - 4..)
            .is_some_and(|tail| tail.eq_ignore_ascii_case(".dll"))
    {
        &name[..name.len() - 4]
    } else {
        name
    }
}

fn trace_level() -> i32 {
    static LEVEL: OnceLock<i32> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        std::env::var("IL2CPP_TRACE_OUTLINE")
            .ok()
            .and_then(|text| text.trim().parse::<i32>().ok())
            .unwrap_or(0)
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CandidateTouch {
    No,
    Unknown,
    Direct,
    // 入口处的 x0（实例方法的 this、静态方法的第一个实参）上的读写：同一位移经别的基址读（委托对象的 `[x8, #0x40]`）只是 Direct。
    Receiver,
}

#[derive(Clone, Copy, Default)]
struct CandidateQuery {
    forwarder: bool,
    constructor: bool,
    value_method: bool,
    returning: bool,
    wrapper: bool,
}

/// 反内联的外部事实：访问掩码、类型嵌套 / 继承 / 程序集关系来自 global-metadata；候选方法的代码地址
/// 来自同一二进制（script.json 的地址表是 methodPointers / genericMethodPointers 按实例化展开的结果）；
/// 模板体由本会话惰性提升、按地址缓存。会话构造完管道之后再 [`CalleeTemplateResolver::attach`]。
pub struct CalleeTemplateResolver {
    adapters: Arc<FactDbSemanticAdapters>,
    model: Option<Arc<MetadataMemberModel>>,
    boundaries: Arc<dyn IMethodBoundaryProvider + Send + Sync>,
    records: HashMap<(String, u32), Vec<ScriptMethodRecord>>,
    // 按 token 分开记：FieldKey 的相等把「一边没有 token」算作同一个字段，带 token 解出来的结果不能让同名、没带 token 的键捡走
    // （声明类型的键只有短名时，那可能是另一个同名嵌套类型的字段）。
    fields_cache: Mutex<HashMap<(TypeKey, Arc<str>, Option<u32>), Option<OutliningMember>>>,
    methods_cache: Mutex<HashMap<MethodKey, Option<OutliningMember>>>,
    caller_types: Mutex<HashMap<MethodKey, Option<i32>>>,
    bodies: CalleeBodyCache,
    structured_bodies: CalleeStructuredBodyCache,
    jump_tables: CalleeJumpTableCache,
    by_address: Mutex<HashMap<u64, ScriptMethodRecord>>,
    pure_cache: Mutex<HashMap<i32, Option<Vec<OutliningMember>>>>,
    candidates_cache: Mutex<HashMap<(i32, String, String), Vec<OutliningCandidate>>>,
    forwarders_cache: Mutex<HashMap<(i32, i32, i32), Vec<OutliningCandidate>>>,
    type_chains: Mutex<HashMap<i32, Arc<[i32]>>>,
    types_by_assembly_and_namespace: Mutex<Option<HashMap<(String, String), Vec<TypeDefinition>>>>,
    model_matches: bool,
    friend_assemblies_by_image: Vec<(String, HashSet<String>)>,
    session: Mutex<Option<Arc<dyn CalleeTemplateSession>>>,
}

impl CalleeTemplateResolver {
    /// 该解析器实际使用的方法体缓存。并行导出 worker 各自持有独立解析器/缓存时，
    /// 会话侧的访问器分析（`analyze_accessor_semantic`）也走这一份，避免跨 worker 共享可变缓存。
    pub fn body_cache(&self) -> CalleeBodyCache {
        self.bodies.clone()
    }

    pub fn cache_stats(&self) -> (usize, usize, usize, usize, usize) {
        (
            lock(&self.bodies).entries.len(),
            lock(&self.structured_bodies).entries.len(),
            lock(&self.by_address).len(),
            lock(&self.fields_cache).len(),
            lock(&self.candidates_cache).len(),
        )
    }

    /// C# `CalleeTemplateResolver(adapters, model, boundaries, records, sharedBodies, sharedStructuredBodies)`；
    /// `internals_visible_to` 是上文 NOTE(port) 的接缝（`None` 即 C# 的 `CustomAttributes` 为空），
    /// 键为镜像下标、值为该镜像的友元程序集名表。
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        adapters: Arc<FactDbSemanticAdapters>,
        model: Option<Arc<MetadataMemberModel>>,
        boundaries: Arc<dyn IMethodBoundaryProvider + Send + Sync>,
        records: impl IntoIterator<Item = ScriptMethodRecord>,
        shared_bodies: Option<CalleeBodyCache>,
        shared_structured_bodies: Option<CalleeStructuredBodyCache>,
        shared_jump_tables: Option<CalleeJumpTableCache>,
        internals_visible_to: Option<std::collections::HashMap<i32, Vec<String>>>,
    ) -> Self {
        let mut by_key: HashMap<(String, u32), Vec<ScriptMethodRecord>> = HashMap::default();
        for record in records {
            if record.address == 0 || record.token.is_none() {
                continue;
            }
            let token = record.token.expect("token checked above");
            let key = (trim_dll(&record.image_name).to_string(), token);
            by_key.entry(key).or_default().push(record);
        }

        let mut friend_assemblies_by_image: Vec<(String, HashSet<String>)> = Vec::new();
        if let (Some(model_ref), Some(attributes)) = (&model, &internals_visible_to) {
            // C# 遍历 GetInternalsVisibleTo() 的 (imageIndex, friends)。
            let mut entries: Vec<(&i32, &Vec<String>)> = attributes.iter().collect();
            entries.sort_by_key(|(index, _)| **index);
            for (image_index, friends) in entries {
                if *image_index >= 0
                    && (*image_index as usize) < model_ref.images.len()
                    && !friends.is_empty()
                {
                    friend_assemblies_by_image.push((
                        trim_dll(&model_ref.images[*image_index as usize].name).to_string(),
                        friends.iter().cloned().collect(),
                    ));
                }
            }
        }

        // 成员表与事实库按同一张 metadata 表编号；抽查名字，对不上就不用标志位（不触发）。
        let model_matches = match &model {
            Some(model_ref) if !model_ref.methods.is_empty() => {
                let middle = model_ref.methods.len() / 2;
                adapters
                    .facts()
                    .methods()
                    .get(&(middle as i32))
                    .is_some_and(|probe| probe.value.name == model_ref.methods[middle].name)
            }
            _ => false,
        };

        Self {
            adapters,
            model,
            boundaries,
            records: by_key,
            fields_cache: Mutex::new(HashMap::default()),
            methods_cache: Mutex::new(HashMap::default()),
            caller_types: Mutex::new(HashMap::default()),
            bodies: shared_bodies
                .unwrap_or_else(|| Arc::new(Mutex::new(CalleeBodyCacheInner::new()))),
            structured_bodies: shared_structured_bodies.unwrap_or_else(|| {
                Arc::new(Mutex::new(CalleeStructuredBodyCacheInner {
                    entries: HashMap::default(),
                    blocks: 0,
                }))
            }),
            jump_tables: shared_jump_tables
                .unwrap_or_else(|| Arc::new(Mutex::new(HashMap::default()))),
            by_address: Mutex::new(HashMap::default()),
            pure_cache: Mutex::new(HashMap::default()),
            candidates_cache: Mutex::new(HashMap::default()),
            forwarders_cache: Mutex::new(HashMap::default()),
            type_chains: Mutex::new(HashMap::default()),
            types_by_assembly_and_namespace: Mutex::new(None),
            model_matches,
            friend_assemblies_by_image,
            session: Mutex::new(None),
        }
    }

    /// C# `internal int ActiveNestingCount`。
    pub fn active_nesting_count(&self) -> i32 {
        lifting_len()
    }

    pub fn attach(&self, session: Arc<dyn CalleeTemplateSession>) {
        *lock(&self.session) = Some(session);
    }

    fn session_arc(&self) -> Option<Arc<dyn CalleeTemplateSession>> {
        lock(&self.session).clone()
    }

    fn model_ref(&self) -> Option<&MetadataMemberModel> {
        self.model.as_deref()
    }

    fn model_type_at(
        &self,
        index: i32,
    ) -> Option<&khymics_frontend::metadata::metadata_members::MetadataTypeMembers> {
        self.model_ref().and_then(|model| model.type_at(index))
    }

    fn fact_method(&self, index: i32) -> Option<MethodDefinition> {
        self.adapters
            .facts()
            .methods()
            .get(&index)
            .map(|fact| fact.value.clone())
    }

    fn fact_field(&self, index: i32) -> Option<FieldDefinition> {
        self.adapters
            .facts()
            .fields()
            .get(&index)
            .map(|fact| fact.value.clone())
    }

    fn outlining_type_value(&self, key: &TypeKey) -> Option<TypeDefinition> {
        self.adapters.outlining_type(key).map(|fact| fact.value)
    }

    fn outlining_type_at_value(&self, index: i32) -> Option<TypeDefinition> {
        self.adapters
            .outlining_type_at(index)
            .map(|fact| fact.value)
    }

    fn outlining_type_model_value(&self, type_index: i32) -> Option<TypeModel> {
        self.adapters
            .outlining_type_model(type_index)
            .map(|fact| fact.value)
    }

    fn field_definition_by_token_local(
        &self,
        assembly: &str,
        token: u32,
    ) -> Option<FieldDefinition> {
        self.adapters.field_definition_by_token(assembly, token)
    }

    fn find_method_definition(&self, method: &MethodKey) -> Option<MethodDefinition> {
        if let Some(token) = method.token {
            if !method.name.is_empty() {
                let matches: Vec<MethodDefinition> = self
                    .adapters
                    .facts()
                    .find_methods(Some(token), &method.name)
                    .into_iter()
                    .map(|fact| fact.value)
                    .filter(|definition| {
                        method.declaring_type.assembly.is_empty()
                            || Self::same_assembly_str(
                                &self
                                    .adapters
                                    .outlining_assembly(definition.declaring_type_index),
                                &method.declaring_type.assembly,
                            )
                    })
                    .collect();
                if matches.len() == 1 {
                    return matches.into_iter().next();
                }
            }
        }

        // 没有 token（getter 映射等折叠新造的调用）：声明类型上同名方法唯一才算。
        let owner = self.outlining_type_value(&method.declaring_type)?;
        let mut found: Option<MethodDefinition> = None;
        for index in owner.methods.start..range_end(owner.methods) {
            if let Some(fact) = self.fact_method(index) {
                if fact.name == *method.name {
                    if found.is_some() {
                        return None;
                    }
                    found = Some(fact);
                }
            }
        }
        found
    }

    fn caller_type(&self, caller: &MethodKey) -> Option<i32> {
        if let Some(cached) = lock(&self.caller_types).get(caller).copied() {
            return cached;
        }
        let result = self
            .find_method_definition(caller)
            .map(|definition| definition.declaring_type_index)
            .or_else(|| {
                self.outlining_type_value(&caller.declaring_type)
                    .map(|definition| definition.index)
            });
        lock(&self.caller_types).insert(caller.clone(), result);
        result
    }

    /// <summary>C 是 D 本身，或嵌套在 D 里（任意层）。</summary>
    fn same_or_nested(&self, ty: i32, target: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::default();
        let mut current: Option<i32> = Some(ty);
        while let Some(index) = current {
            if !seen.insert(index) {
                break;
            }
            if index == target {
                return true;
            }
            current = self
                .adapters
                .outlining_type_at(index)
                .and_then(|fact| fact.value.declaring_type_index);
        }
        false
    }

    /// <summary>C 或包住 C 的某一层类型就是 D 或派生自 D。</summary>
    fn family(&self, ty: i32, target: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::default();
        let mut current: Option<i32> = Some(ty);
        while let Some(index) = current {
            if !seen.insert(index) {
                break;
            }
            if self.type_chain(index).contains(&target) {
                return true;
            }
            current = self
                .adapters
                .outlining_type_at(index)
                .and_then(|fact| fact.value.declaring_type_index);
        }
        false
    }

    fn same_assembly(&self, ty: i32, target: i32) -> bool {
        let left = self.adapters.outlining_assembly(ty);
        let right = self.adapters.outlining_assembly(target);
        self.can_access_internals(&left, &right)
    }

    fn other_assembly(&self, ty: i32, target: i32) -> bool {
        let left = self.adapters.outlining_assembly(ty);
        let right = self.adapters.outlining_assembly(target);
        !left.is_empty() && !right.is_empty() && !self.can_access_internals(&left, &right)
    }

    fn can_access_internals(&self, caller_assembly: &str, target_assembly: &str) -> bool {
        if Self::same_assembly_str(caller_assembly, target_assembly) {
            return true;
        }
        if caller_assembly.is_empty() || target_assembly.is_empty() {
            return false;
        }
        let wanted = trim_dll(target_assembly);
        self.friend_assemblies_by_image
            .iter()
            .find(|(image, _)| image.eq_ignore_ascii_case(wanted))
            .is_some_and(|(_, friends)| Self::friend_grants(friends, caller_assembly))
    }

    fn friend_grants(friends: &HashSet<String>, assembly: &str) -> bool {
        // 同 FriendAssemblies.Grants 的名单口径（本 crate 引不进 indexmap，名单存 HashSet 后逐项比）。
        let normalized = trim_dll(assembly);
        friends.iter().any(|friend| {
            let candidate = trim_dll(friend.split(',').next().unwrap_or(friend).trim());
            candidate.eq_ignore_ascii_case(normalized)
        })
    }

    fn same_assembly_str(left: &str, right: &str) -> bool {
        !left.is_empty()
            && !right.is_empty()
            && trim_dll(left).eq_ignore_ascii_case(trim_dll(right))
    }

    /// <summary>自己 + 基类链（泛型基类经 GENERICINSTdirect 落回定义）。</summary>
    fn type_chain(&self, ty: i32) -> Arc<[i32]> {
        if let Some(cached) = lock(&self.type_chains).get(&ty).cloned() {
            return cached;
        }
        let mut chain: Vec<i32> = Vec::new();
        let mut seen: HashSet<i32> = HashSet::default();
        let mut current: Option<i32> = Some(ty);
        while let Some(index) = current {
            if !seen.insert(index) {
                break;
            }
            let Some(definition_fact) = self.adapters.outlining_type_at(index) else {
                break;
            };
            let definition = definition_fact.value;
            chain.push(index);
            current = definition.parent_type_index;
            if current.is_none() {
                if let Some(spec) = definition.parent_type_spec_index {
                    if let Some(model_fact) = self.adapters.outlining_type_model(spec) {
                        current = model_fact
                            .value
                            .type_definition_index
                            .or(model_fact.value.generic_definition_index);
                    }
                }
            }
        }
        let chain: Arc<[i32]> = Arc::from(chain);
        lock(&self.type_chains).insert(ty, chain.clone());
        chain
    }

    fn accessible_from(&self, ty: i32, member: &OutliningMember) -> Option<bool> {
        if member.access_mask < 0 {
            return None;
        }
        let target = member.declaring_type;
        let accessible: Option<bool> = match member.access_mask {
            6 => Some(true),
            0 | 1 => Some(self.same_or_nested(ty, target)),
            2 => Some(
                self.same_or_nested(ty, target)
                    || (self.family(ty, target) && self.same_assembly(ty, target)),
            ),
            3 => Some(self.same_or_nested(ty, target) || self.same_assembly(ty, target)),
            4 => Some(self.family(ty, target)),
            5 => Some(self.family(ty, target) || self.same_assembly(ty, target)),
            _ => None,
        };
        if accessible == Some(true) {
            Some(self.type_accessible_from(ty, target))
        } else {
            accessible
        }
    }

    /// <summary>
    /// 成员再公开，声明它的类型（或包住它的某一层）访问不到也用不了：<c>Yodo1JSON.Parser.Parse</c> 的 Parser 是 private 嵌套类。
    /// 最外层是 internal（可见性位 0）的，别的程序集也用不了（System 的 <c>SystemNetworkCredential</c>）；程序集名缺失的不设限。
    /// </summary>
    fn type_accessible_from(&self, ty: i32, target: i32) -> bool {
        let mut seen: HashSet<i32> = HashSet::default();
        let mut current: Option<i32> = Some(target);
        while let Some(index) = current {
            if !seen.insert(index) {
                break;
            }
            let Some(definition_fact) = self.adapters.outlining_type_at(index) else {
                break;
            };
            let definition = definition_fact.value;
            if definition.declaring_type_index.is_none()
                && definition.visibility == Some(0)
                && self.other_assembly(ty, index)
            {
                return false;
            }
            if let (Some(outer), Some(visibility)) =
                (definition.declaring_type_index, definition.visibility)
            {
                let blocked = match visibility {
                    3 => !self.same_or_nested(ty, outer),
                    4 => !self.family(ty, outer),
                    5 => !self.same_assembly(ty, index),
                    6 => !(self.family(ty, outer) && self.same_assembly(ty, index)),
                    7 => !(self.family(ty, outer) || self.same_assembly(ty, index)),
                    _ => false,
                };
                if blocked {
                    return false;
                }
            }
            current = definition.declaring_type_index;
        }
        true
    }

    /// <summary>
    /// 访问不到的静态字段（internal 的类型或成员）被内联进来时，那个访问器不一定在字段的声明类型上：
    /// <c>CredentialCache.DefaultCredentials</c> 的体是 <c>return SystemNetworkCredential.defaultCredential;</c>，
    /// SystemNetworkCredential 是 internal，公开的访问器在同一程序集的另一个类型上（g3 VoodooWebProxy 的 CS0122）。
    /// 同一镜像里找无参的静态方法（Candidate 再要求从调用方访问得到），返回类型是字段的类型、它的某个基类（不含 object）或这些类型实现的接口；
    /// 体是不是读这个字段由随后的 TouchOf 与模板比对决定，这里只按签名收窄。
    /// </summary>
    fn cross_type_accessors(
        &self,
        caller: &MethodKey,
        trigger: &OutliningMember,
    ) -> Vec<OutliningCandidate> {
        let Some(model) = self.model_ref() else {
            return Vec::new();
        };
        if trigger.index < 0 || trigger.index as usize >= model.fields.len() {
            return Vec::new();
        }
        let Some(field_type_fact) = self
            .adapters
            .outlining_type_model(model.fields[trigger.index as usize].type_index)
        else {
            return Vec::new();
        };
        let Some(field_type) = field_type_fact.value.type_definition_index else {
            return Vec::new();
        };
        let Some(image) = model
            .images
            .iter()
            .find(|image| {
                trigger.declaring_type >= image.type_start
                    && trigger.declaring_type < image.type_start + image.type_count
            })
            .cloned()
        else {
            return Vec::new();
        };

        let mut accepted: HashSet<i32> = HashSet::default();
        for ty in self.type_chain(field_type).iter().copied() {
            let Some(members) = model.type_at(ty) else {
                continue;
            };
            if members.namespace == "System" && members.name == "Object" {
                continue;
            }
            accepted.insert(ty);
            for slot in members.interfaces.start..range_end(members.interfaces) {
                if slot >= 0 && (slot as usize) < model.interface_type_indices.len() {
                    if let Some(model_fact) = self
                        .adapters
                        .outlining_type_model(model.interface_type_indices[slot as usize])
                    {
                        if let Some(implemented) = model_fact.value.type_definition_index {
                            accepted.insert(implemented);
                        }
                    }
                }
            }
        }

        let mut result: Vec<OutliningCandidate> = Vec::new();
        for ty in image.type_start..image.type_start + image.type_count {
            if ty == trigger.declaring_type {
                continue;
            }
            let Some(definition_fact) = self.adapters.outlining_type_at(ty) else {
                continue;
            };
            let definition = definition_fact.value;
            for index in definition.methods.start..range_end(definition.methods) {
                if index as usize >= model.methods.len() {
                    continue;
                }
                let method = &model.methods[index as usize];
                if i32::from(method.flags) & METHOD_STATIC != 0
                    && method.parameter_count == 0
                    && self
                        .adapters
                        .outlining_type_model(method.return_type_index)
                        .and_then(|fact| fact.value.type_definition_index)
                        .is_some_and(|returned| accepted.contains(&returned))
                {
                    if let Some(candidate) = self.candidate(
                        caller,
                        &definition,
                        index,
                        None,
                        CandidateQuery {
                            returning: true,
                            ..CandidateQuery::default()
                        },
                    ) {
                        if !candidate.is_overridable {
                            result.push(candidate);
                        }
                    }
                }
            }
        }
        result
    }

    /// <summary>
    /// 候选方法的声明类型：成员声明类型，加上接收者静态类型到它的那段继承链，成员都要从那里访问得到。
    /// 虚方法再往上走：调到的是覆写，内联进来的方法体在声明这个槽的基类上（<c>UpdateBase.Dispose</c> 里的 <c>OnDispose()</c>，调用方按接收者定成了 <c>Effect.OnDispose</c>）。
    /// </summary>
    fn candidate_owners(
        &self,
        trigger: &OutliningMember,
        receiver_type: Option<&TypeKey>,
    ) -> Vec<TypeDefinition> {
        let mut types: Vec<i32> = vec![trigger.declaring_type];
        let mut nested_owners: HashSet<i32> = HashSet::default();
        // 包住成员声明类型的那几层：私有嵌套类型的成员只有外层的方法碰得到（<c>Yodo1JSON.Deserialize</c> 里的 <c>Parser.Parse</c>）。
        let mut outer = self
            .adapters
            .outlining_type_at(trigger.declaring_type)
            .and_then(|fact| fact.value.declaring_type_index);
        while let Some(index) = outer {
            if types.contains(&index) {
                break;
            }
            types.push(index);
            outer = self
                .adapters
                .outlining_type_at(index)
                .and_then(|fact| fact.value.declaring_type_index);
        }

        // 嵌在成员声明类型里面的类型：私有成员的可访问域是声明类型的整段程序文本，嵌套类型也在其中（C# 规范「可访问域」）——
        // `UniTask<T>.Awaiter.GetResult` 读的是外层 `UniTask<T>` 的私有字段 source / result / token，内联进调用方之后触发点落在外层的成员上。
        if let Some(model) = self.model_ref() {
            let mut next = 0usize;
            while next < types.len() && types.len() < MAX_NESTED_OWNERS {
                if (next > 0 && !nested_owners.contains(&types[next]))
                    || model.type_at(types[next]).is_none()
                {
                    next += 1;
                    continue;
                }
                let outer_type = model
                    .type_at(types[next])
                    .expect("type checked above")
                    .clone();
                for entry in outer_type.nested_types.start..range_end(outer_type.nested_types) {
                    if types.len() >= MAX_NESTED_OWNERS {
                        break;
                    }
                    if entry >= 0 && (entry as usize) < model.nested_type_indices.len() {
                        let nested = model.nested_type_indices[entry as usize];
                        if !types.contains(&nested) {
                            types.push(nested);
                            nested_owners.insert(nested);
                        }
                    }
                }
                next += 1;
            }
        }

        if let Some(static_type) = receiver_type {
            if let Some(receiver_definition) = self.outlining_type_value(static_type) {
                for ty in self.type_chain(receiver_definition.index).iter().copied() {
                    if ty == trigger.declaring_type {
                        break;
                    }
                    types.push(ty);
                }
            }
        }

        let mut result: Vec<TypeDefinition> = Vec::new();
        let mut seen_types: HashSet<i32> = HashSet::default();
        for ty in &types {
            if !seen_types.insert(*ty) {
                continue;
            }
            // 候选的体要碰得到触发成员：成员从候选的声明类型必须可访问。
            if let Some(definition_fact) = self.adapters.outlining_type_at(*ty) {
                if self.accessible_from(*ty, trigger) == Some(true) {
                    result.push(definition_fact.value);
                }
            }
        }

        if !trigger.is_method {
            return result;
        }
        let Some(slot) = trigger.slot else {
            return result;
        };

        for ty in self.type_chain(trigger.declaring_type).iter().copied().skip(1) {
            let Some(parent_fact) = self.adapters.outlining_type_at(ty) else {
                break;
            };
            let parent = parent_fact.value;
            let mut declares_slot = false;
            for index in parent.methods.start..range_end(parent.methods) {
                if let Some(fact) = self.fact_method(index) {
                    if fact.slot.map(i32::from) == Some(slot) && fact.name == trigger.name.as_ref()
                    {
                        declares_slot = true;
                        break;
                    }
                }
            }
            if !declares_slot {
                break;
            }
            result.push(parent);
        }
        result
    }

    /// <summary>
    /// 候选的机器码碰不碰触发成员：字段按位移扫读写和取址，方法按目标扫 <c>bl</c> / <c>b</c>。扫一遍指令，不用提升候选。
    /// 上限要在这之后才截：小方法多于上限的类（BattleManager），先按体积截断会把真正碰这个成员的候选截掉，模板再对也比不到（<c>StopSound</c> 的体留在了调用方）。
    /// 字段扫不到就是没碰（泛型类的布局按实参变，不算）。方法扫不到说明不了什么：泛型方法的实例、经寄存器的调用都不在这张目标表里，只是排在后面。
    /// </summary>
    fn touch_of(
        &self,
        candidate: &OutliningCandidate,
        trigger: &OutliningMember,
    ) -> CandidateTouch {
        let Some(session) = self.session_arc() else {
            return CandidateTouch::Unknown;
        };
        if !session.is_arm64() {
            return CandidateTouch::Unknown;
        }
        let Some(owner) = self.outlining_type_at_value(trigger.declaring_type) else {
            return CandidateTouch::Unknown;
        };
        let model_generic_ok = self
            .model_type_at(trigger.declaring_type)
            .is_some_and(|members| members.generic_container_index < 0);
        if !model_generic_ok {
            return CandidateTouch::Unknown;
        }
        let model = self
            .model_ref()
            .expect("model type present implies model present");

        let mut targets: Option<HashSet<u64>> = None;
        let mut offset: i64 = 0;
        if trigger.is_method {
            if trigger.index as usize >= model.methods.len() {
                return CandidateTouch::Unknown;
            }
            let owner_assembly = owner.assembly_name.clone();
            let Some(records) = self.records.get(&(
                trim_dll(&owner_assembly).to_string(),
                model.methods[trigger.index as usize].token,
            )) else {
                return CandidateTouch::Unknown;
            };
            targets = Some(records.iter().map(|record| record.address).collect());
        } else if let Some(field) = self.fact_field(trigger.index) {
            match field.offset {
                Some(known) if known >= 0 => offset = i64::from(known),
                _ => return CandidateTouch::Unknown,
            }
        } else {
            return CandidateTouch::Unknown;
        }

        // 字段按位移扫到的读写分两档：基址是入口处的 x0（还没被改写）时是 Receiver，别的基址只是 Direct——位移相同的别的对象的字段
        // （g3 FakeMediationCallbacks 每个 InvokeOnXxx 都经委托对象读 `[x8, #0x40]`，与 0x40 上的事件字段同位移）。候选按档排、上限之后才截，
        // 只按 Direct 排时体积小的同类方法占满上限，真正经 this 读这个字段的 InvokeOnRewardedAdHidden 被截掉。
        let mut touched = CandidateTouch::No;
        let mut receiver_live = true;
        let end = candidate.address.wrapping_add(candidate.code_bytes as u64);
        let mut at = candidate.address;
        while at < end {
            let Some(word) = session.try_read_code(at) else {
                return CandidateTouch::Unknown;
            };
            if let Some(target_set) = &targets {
                if (word & 0x7C00_0000) == 0x1400_0000
                    && target_set.contains(&branch_target(at, word))
                {
                    return CandidateTouch::Direct;
                }
            } else if let Some((start, width)) = Arm64MemoryOperand::try_range(word) {
                let width = i64::from(width);
                // 值类型的字段表可能按装箱布局记，未装箱时差一个对象头。
                if (offset >= start && offset < start + width)
                    || (offset - OBJECT_HEADER >= start && offset - OBJECT_HEADER < start + width)
                {
                    if receiver_live && (word >> 5 & 0x1F) == 0 {
                        return CandidateTouch::Receiver;
                    }
                    touched = CandidateTouch::Direct;
                }
            }
            receiver_live &= !writes_x0(word);
            at += 4;
        }

        if targets.is_none() {
            touched
        } else {
            CandidateTouch::Unknown
        }
    }

    fn types_in_assembly_namespace(
        &self,
        assembly_name: &str,
        namespace: &str,
    ) -> Vec<TypeDefinition> {
        let mut cache = lock(&self.types_by_assembly_and_namespace);
        if cache.is_none() {
            let mut map: HashMap<(String, String), Vec<TypeDefinition>> = HashMap::default();
            for fact in self.adapters.facts().types().values() {
                let def = &fact.value;
                map.entry((def.assembly_name.clone(), def.namespace.clone()))
                    .or_default()
                    .push(def.clone());
            }
            *cache = Some(map);
        }
        cache
            .as_ref()
            .expect("cache built above")
            .get(&(assembly_name.to_string(), namespace.to_string()))
            .cloned()
            .unwrap_or_default()
    }

    fn peel_type_modifiers(&self, type_index: Option<i32>) -> Option<TypeModel> {
        let index = type_index?;
        let mut model = self.outlining_type_model_value(index)?;
        for _ in 0..8 {
            if model.kind != 0x1F && model.kind != 0x20 {
                break;
            }
            let Some(inner) = model.element_type_index else {
                break;
            };
            let Some(next) = self.outlining_type_model_value(inner) else {
                break;
            };
            model = next;
        }
        Some(model)
    }

    /// <summary>元数据层面的 O(1) 返回类型粗筛：仅排除可证明大类互斥的返回类型（开放泛型/byref 保守放行）。</summary>
    fn metadata_return_types_compatible(
        &self,
        invoked_return_index: Option<i32>,
        candidate_return_index: Option<i32>,
    ) -> bool {
        let Some(left) = self.peel_type_modifiers(invoked_return_index) else {
            return true;
        };
        let Some(right) = self.peel_type_modifiers(candidate_return_index) else {
            return true;
        };
        if left.by_ref
            || right.by_ref
            || left.kind == 0x13
            || left.kind == 0x1E
            || right.kind == 0x13
            || right.kind == 0x1E
        {
            return true;
        }
        if left.kind == 0x11
            && right.kind == 0x11
            && !self.is_enum_model(&left)
            && !self.is_enum_model(&right)
        {
            return left.type_definition_index.is_none()
                || right.type_definition_index.is_none()
                || left.type_definition_index == right.type_definition_index;
        }
        let left_group = self.coarse_kind_group(&left);
        let right_group = self.coarse_kind_group(&right);
        left_group == right_group || left_group == 0 || right_group == 0
    }

    fn is_enum_model(&self, model: &TypeModel) -> bool {
        if model.kind != 0x11 {
            return false;
        }
        let Some(def_idx) = model.type_definition_index else {
            return false;
        };
        let Some(type_fact) = self.adapters.facts().types().get(&def_idx) else {
            return false;
        };
        let Some(parent_idx) = type_fact.value.parent_type_index else {
            return false;
        };
        self.adapters
            .facts()
            .types()
            .get(&parent_idx)
            .is_some_and(|parent| parent.value.namespace == "System" && parent.value.name == "Enum")
    }

    fn coarse_kind_group(&self, model: &TypeModel) -> i32 {
        match model.kind {
            0x01 => 1,                             // void
            0x02..=0x0B | 0x18 | 0x19 => 2,        // bool/char/integers/nint/nuint
            0x0C | 0x0D => 3,                      // float/double
            0x0E | 0x12 | 0x14 | 0x1C | 0x1D => 4, // string/class/object/arrays
            0x11 => {
                if self.is_enum_model(model) { 2 } else { 5 } // enum -> int group; struct -> struct group
            }
            0x0F | 0x1B => 6, // pointers
            _ => 0,           // generic inst (0x15) / unknown -> conservative
        }
    }

    /// <summary>跨类型静态公开包装的形参兼容性粗筛：候选的静态形参中必须至少有一个能承接被调方法的接收者或某个实参。</summary>
    fn cross_type_wrapper_parameters_compatible(
        &self,
        owner: &TypeDefinition,
        invoked: &MethodDefinition,
        candidate: &MethodDefinition,
    ) -> bool {
        if candidate.parameter_type_indices.is_empty() {
            return false;
        }
        if invoked.is_static != Some(true) {
            for param_index in candidate.parameter_type_indices.iter() {
                let Some(model) = self.peel_type_modifiers(Some(*param_index)) else {
                    return true;
                };
                if model.kind == 0x13 || model.kind == 0x1E || model.kind == 0x1C {
                    return true;
                }
                if model.type_definition_index == Some(owner.index)
                    || model.generic_definition_index == Some(owner.index)
                {
                    return true;
                }
            }
            return false;
        }
        if invoked.parameter_type_indices.is_empty() {
            return true;
        }
        for cand_param_index in candidate.parameter_type_indices.iter() {
            for inv_param_index in invoked.parameter_type_indices.iter() {
                if self.metadata_return_types_compatible(
                    Some(*inv_param_index),
                    Some(*cand_param_index),
                ) {
                    return true;
                }
            }
        }
        false
    }

    /// <summary>
    /// 公开包装（<see cref="StructuredInlinedValueMethodPass.PublicWrapper"/> / <c>RewriteTransformingPublicWrappers</c>）
    /// 必须在机器码层面实际调用 <paramref name="triggerTargets"/>（直接 B/BL、1 跳 B/ADRP+ADD+BR veneer 桩、或间接 BLR/BR）。
    /// 对绝不触及目标且无间接调用的无关方法在 O(1) 字节扫描阶段即排除，避免无谓全量提升整个命名空间的数百个静态方法。
    /// </summary>
    fn wrapper_may_call_trigger(
        &self,
        candidate: &OutliningCandidate,
        trigger_targets: &HashSet<u64>,
        direct_touch: &mut bool,
    ) -> bool {
        *direct_touch = false;
        let Some(session) = self.session_arc() else {
            return true;
        };
        let end = candidate.address.wrapping_add(candidate.code_bytes as u64);
        let mut has_indirect = false;
        let mut at = candidate.address;
        while at < end {
            let Some(word) = session.try_read_code(at) else {
                return true;
            };
            // B / BL (imm26 << 2)
            if (word & 0x7C00_0000u32) == 0x1400_0000u32 {
                let target = branch_target(at, word);
                if trigger_targets.contains(&target) {
                    *direct_touch = true;
                    return true;
                }
                // 兼容链接器生成的 1 跳范围扩展 veneer 桩（单条 B 或 ADRP+ADD+BR）。
                if (target < candidate.address || target >= end)
                    && !lock(&self.by_address).contains_key(&target)
                    && self
                        .try_resolve_veneer_target(target)
                        .is_some_and(|veneer_target| trigger_targets.contains(&veneer_target))
                {
                    *direct_touch = true;
                    return true;
                }
                at += 4;
                continue;
            }
            // BLR Xn / BR Xn（虚分派 / 函数指针 / RGCTX 间接调用）
            if (word & 0xFFFF_FC1F) == 0xD63F_0000 || (word & 0xFFFF_FC1F) == 0xD61F_0000 {
                has_indirect = true;
            }
            at += 4;
        }
        has_indirect
    }

    fn try_resolve_veneer_target(&self, address: u64) -> Option<u64> {
        let session = self.session_arc()?;
        let w0 = session.try_read_code(address)?;
        // 单条 B imm26
        if (w0 & 0xFC00_0000u32) == 0x1400_0000u32 {
            return Some(branch_target(address, w0));
        }
        // 典型 AArch64 范围扩展桩：ADRP x16/x17, page; ADD x16/x17, x16/x17, #imm12; BR x16/x17
        if (w0 & 0x9F00_0000u32) == 0x9000_0000u32 {
            let w1 = session.try_read_code(address.wrapping_add(4))?;
            let w2 = session.try_read_code(address.wrapping_add(8))?;
            if (w1 & 0xFFC0_0000u32) == 0x9100_0000u32 && (w2 & 0xFFFF_FC1Fu32) == 0xD61F_0000u32 {
                let rd = w0 & 0x1F;
                let rn1 = (w1 >> 5) & 0x1F;
                let rd1 = w1 & 0x1F;
                let rn2 = (w2 >> 5) & 0x1F;
                if rd == rn1 && rd == rd1 && rd == rn2 {
                    let immlo = (w0 >> 29) & 0x3u32;
                    let immhi = (w0 >> 5) & 0x7_FFFFu32;
                    let page_offset = ((((immhi << 2) | immlo) as i32) << 11 >> 11) as i64;
                    let page_base =
                        (address & !0xFFFu64).wrapping_add(page_offset.wrapping_shl(12) as u64);
                    let imm12 = u64::from((w1 >> 10) & 0xFFF);
                    return Some(page_base.wrapping_add(imm12));
                }
            }
        }
        None
    }

    /// <param name="query.forwarder">
    /// 转发包装（`Forwarders`）：只要有返回值的静态方法；重载由调用点按实参类型定，不按同名同元数排除。
    /// </param>
    /// <param name="query.wrapper">公开包装（`PublicWrappers`）：有没有返回值都行，覆写不覆写都行。</param>
    #[allow(clippy::too_many_arguments)]
    fn candidate(
        &self,
        caller: &MethodKey,
        owner: &TypeDefinition,
        index: i32,
        receiver_type: Option<&TypeKey>,
        query: CandidateQuery,
    ) -> Option<OutliningCandidate> {
        let model = self.model_ref()?;
        if index as usize >= model.methods.len() {
            return None;
        }
        let fact = self.fact_method(index)?;
        let metadata = &model.methods[index as usize];
        let flags = i32::from(metadata.flags);
        // 构造函数（RTSpecialName 的实例 .ctor）只作内联构造的候选；别的候选里一律不要特殊名方法。
        let special_rejected = if query.constructor {
            (flags & METHOD_RT_SPECIAL_NAME) == 0
                || (flags & (METHOD_STATIC | METHOD_ABSTRACT)) != 0
                || fact.name != ".ctor"
        } else {
            (flags & (METHOD_RT_SPECIAL_NAME | METHOD_ABSTRACT)) != 0
        };
        let generic_rejected = (metadata.generic_container_index >= 0 || fact.generic_arity > 0)
            && !(!query.forwarder
                && !query.constructor
                && !query.value_method
                && !query.returning
                && !query.wrapper
                && self.is_inferable_generic_static(metadata, &fact));
        let shape_rejected = !query.wrapper
            && if query.returning {
                self.returns_void(&fact)
            } else if query.value_method {
                (flags & (METHOD_STATIC | METHOD_VIRTUAL)) != 0
                    || self.returns_void(&fact)
                    || fact.parameters.count == 0
            } else if query.forwarder {
                (flags & METHOD_STATIC) == 0 || self.returns_void(&fact)
            } else {
                !self.returns_void(&fact)
            };
        if special_rejected || generic_rejected || shape_rejected {
            return None;
        }

        let member = OutliningMember::new(
            owner.index,
            index,
            true,
            flags & METHOD_ACCESS_MASK,
            fact.name.clone(),
            fact.slot.map(i32::from),
            false,
        );
        let owner_type_flags = self.model_type_at(owner.index).map(|members| members.flags);
        let overridable = (flags & METHOD_VIRTUAL) != 0
            && (flags & METHOD_FINAL) == 0
            && owner_type_flags.is_none_or(|owner_flags| (owner_flags & TYPE_SEALED) == 0);
        // 可覆写的方法只会写成 base.M()（由 IsNearestBaseImplementation 把关），不经接收者类型决议。
        // 公开包装（wrapper: true）经体核验后可以转发含 ref/out/in 形参的内部调用（如 Quaternion.ToAngleAxis）。
        if self.is_accessible(caller, &member) != Some(true)
            || (!query.wrapper && self.has_by_ref_parameter(&fact))
            || (!query.forwarder
                && !query.value_method
                && !query.wrapper
                && self.hidden_by_derived_type(
                    owner,
                    &fact,
                    if overridable { None } else { receiver_type },
                ))
        {
            return None;
        }

        if trace_level() >= 3
            && self
                .select_record(owner, metadata.token, receiver_type)
                .is_none()
        {
            eprintln!("[outline]   {}: no instantiation selected", fact.name);
        }

        let record = self.select_record(owner, metadata.token, receiver_type)?;
        let boundary = self.boundaries.try_get_method(record.address)?;
        if boundary.start_address != record.address || boundary.size() > MAX_CANDIDATE_BYTES as u64
        {
            return None;
        }

        lock(&self.by_address).insert(record.address, record.clone());

        let owner_key = self.adapters.outlining_type_key(owner.index);
        let declaring = match receiver_type {
            Some(constructed)
                if constructed.is_constructed()
                    && TypeKey::same_definition(
                        constructed,
                        owner_key.as_ref().unwrap_or(constructed),
                    ) =>
            {
                constructed.clone()
            }
            _ => owner_key.unwrap_or_else(|| record.method().declaring_type),
        };
        let mut method_key = MethodKey::new(declaring, fact.name.clone());
        if let Some(token) = fact.token {
            method_key = method_key.with_token(token);
        }
        Some(OutliningCandidate::new(
            method_key,
            member,
            record.address,
            (flags & METHOD_STATIC) != 0,
            overridable,
            (i32::from(metadata.implementation_flags) & IMPL_AGGRESSIVE_INLINING) != 0,
            boundary.size() as i32,
            Arc::from(Vec::<TypeConstraint>::new()),
            !query.forwarder && self.has_same_arity_overload(owner, &fact),
        ))
    }

    /// <summary>声明类型上有同名同元数的重载：写成 <c>recv.M(args)</c> 后决议到谁要看实参的静态类型，匹配完才知道。</summary>
    fn has_same_arity_overload(&self, owner: &TypeDefinition, method: &MethodDefinition) -> bool {
        for index in owner.methods.start..range_end(owner.methods) {
            if index != method.index {
                if let Some(other) = self.fact_method(index) {
                    if other.name == method.name
                        && other.parameters.count == method.parameters.count
                    {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// <summary>
    /// 写成 <c>recv.M(args)</c> 后 C# 重载决议可能落到别的方法：接收者静态类型到声明类型之间的派生类型里又声明了同名方法（隐藏 / 覆写）。保守起见不写回。
    /// </summary>
    fn hidden_by_derived_type(
        &self,
        owner: &TypeDefinition,
        method: &MethodDefinition,
        receiver_type: Option<&TypeKey>,
    ) -> bool {
        let Some(receiver) = receiver_type else {
            return false;
        };
        let Some(start) = self.outlining_type_value(receiver) else {
            return false;
        };
        for ty in self.type_chain(start.index).iter().copied() {
            if ty == owner.index {
                return false;
            }
            let Some(derived_fact) = self.adapters.outlining_type_at(ty) else {
                return true;
            };
            let derived = derived_fact.value;
            for index in derived.methods.start..range_end(derived.methods) {
                if let Some(other) = self.fact_method(index) {
                    if other.name == method.name {
                        return true;
                    }
                }
            }
        }
        false
    }

    /// <summary>按区域比对写回的只有无返回值的方法（IL2CPP_TYPE_VOID = 0x01）；有返回值的只走转发包装。</summary>
    fn returns_void(&self, method: &MethodDefinition) -> bool {
        method
            .return_type_index
            .and_then(|return_type| self.outlining_type_model_value(return_type))
            .is_some_and(|model| model.kind == 0x01)
    }

    /// <summary>
    /// 泛型的静态方法、每个类型形参都直接是某个形参的类型（<c>ThrowArgumentNullException&lt;T&gt;(T value, string paramName)</c>）：
    /// 写回成调用时不用写类型实参，C# 从实参推得出。模板取它的引用共享体（<see cref="SelectRecord"/>）：内联进调用方的那一份
    /// 在实参是引用类型时与引用共享体逐句相同；实参是值类型的特化体自然比不上模板。
    /// </summary>
    fn is_inferable_generic_static(
        &self,
        metadata: &MetadataMethodMember,
        method: &MethodDefinition,
    ) -> bool {
        if (i32::from(metadata.flags) & METHOD_STATIC) == 0
            || method.generic_arity <= 0
            || method.parameter_type_indices.is_empty()
        {
            return false;
        }
        let mut positions: HashSet<i32> = HashSet::default();
        for type_index in method.parameter_type_indices.iter() {
            if let Some(model) = self.outlining_type_model_value(*type_index) {
                if model.kind == 0x1E && !model.by_ref {
                    if let Some(parameter) = model.generic_parameter_index {
                        if let Some(position) = self
                            .adapters
                            .facts()
                            .generic_parameter_positions()
                            .get(&parameter)
                        {
                            positions.insert(*position);
                        }
                    }
                }
            }
        }
        positions.len() as i32 == method.generic_arity
    }

    fn has_by_ref_parameter(&self, method: &MethodDefinition) -> bool {
        !method.parameter_type_indices.is_empty()
            && method.parameter_type_indices.iter().any(|type_index| {
                self.outlining_type_model_value(*type_index)
                    .is_some_and(|model| model.by_ref || model.kind == 0x10)
            })
    }

    /// <summary>
    /// 接收者的静态类型。IR 上常是不带实参的 <c>List`1</c>；接收者是字段时按元数据的字段类型补上实参。
    /// </summary>
    fn receiver_type(&self, receiver: Option<&SemanticExpression>) -> Option<TypeKey> {
        let key: Option<TypeKey> = receiver.and_then(|expression| match &expression.ty {
            TypeConstraint::ManagedReference { ty: Some(ty), .. } => Some(ty.clone()),
            TypeConstraint::ManagedValue { ty, .. } => Some(ty.clone()),
            TypeConstraint::ManagedByRef { ty: Some(ty), .. } => Some(ty.clone()),
            _ => None,
        });
        if let Some(existing) = &key {
            if existing.is_constructed() {
                return key;
            }
        }
        if let Some(expression) = receiver {
            if let SemanticExpressionKind::Field { key: field_key, .. } = &expression.kind {
                if let Some(member) = self.resolve_field(field_key) {
                    if let Some(definition) = self.fact_field(member.index) {
                        if let Some(type_index) = definition.type_index {
                            if let Some(declared) =
                                self.adapters.outlining_type_key_for_type_index(type_index)
                            {
                                if declared.is_constructed() {
                                    return Some(declared);
                                }
                            }
                        }
                    }
                }
            }
        }
        key
    }

    // ---- 实例化选择 ----

    /// <summary>
    /// 候选方法在二进制里的那份代码。非泛型：唯一一份。泛型：值类型实参取确切实例化；引用类型实参
    /// 取共享实例化（实参全是 object 的那份）；实参不明时也只取共享那份。2022.2+ 完全共享
    /// （<c>__Il2CppFullySharedGenericType</c>）按运行时类大小寻址，与内联副本对不上，不取。
    /// </summary>
    fn select_record(
        &self,
        owner: &TypeDefinition,
        token: u32,
        receiver_type: Option<&TypeKey>,
    ) -> Option<ScriptMethodRecord> {
        let image = trim_dll(&self.adapters.outlining_assembly(owner.index)).to_string();
        let records = self.records.get(&(image, token))?;
        if records.is_empty() {
            return None;
        }

        if !self.is_generic_type(owner) {
            // 非泛型类型上的泛型方法有好几份实例：取引用共享的那一份（方法实参全是 object）。
            if records.len() == 1 {
                return records.first().cloned();
            }
            return records
                .iter()
                .find(|record| {
                    Self::method_instantiation_arguments(&record.name).is_some_and(|arguments| {
                        !arguments.is_empty()
                            && arguments.iter().all(|argument| argument == "object")
                    })
                })
                .cloned();
        }

        let mut wanted: Option<Vec<Vec<String>>> = None;
        if let Some(constructed) = receiver_type.filter(|ty| ty.is_constructed()) {
            let mut spellings: Vec<Vec<String>> = Vec::new();
            let mut complete = true;
            for argument in constructed.arguments() {
                match self.spellings(argument, 0) {
                    Some(options) => spellings.push(options),
                    None => {
                        complete = false;
                        break;
                    }
                }
            }
            if complete {
                wanted = Some(spellings);
            }
            if trace_level() >= 3 {
                let wanted_text = match &wanted {
                    Some(options) => options
                        .iter()
                        .map(|entry| entry.join("|"))
                        .collect::<Vec<_>>()
                        .join("; "),
                    None => "?".to_string(),
                };
                let available: Vec<String> = records
                    .iter()
                    .take(6)
                    .map(|record| {
                        Self::instantiation_arguments(&record.name)
                            .unwrap_or_default()
                            .join(",")
                    })
                    .collect();
                eprintln!(
                    "[outline]   实例化 {} 要 [{}]，有 {} …",
                    owner.name,
                    wanted_text,
                    available.join(" ")
                );
            }
        }

        let mut fallback: Option<ScriptMethodRecord> = None;
        for record in records {
            let Some(arguments) = Self::instantiation_arguments(&record.name) else {
                continue;
            };
            let method_args = Self::method_instantiation_arguments(&record.name);
            let method_is_generic = method_args.as_ref().is_some_and(|args| !args.is_empty());
            let method_is_ref_shared = !method_is_generic
                || method_args
                    .as_ref()
                    .is_some_and(|args| args.iter().all(|argument| argument == "object"));

            if let Some(wanted_list) = &wanted {
                if arguments.len() == wanted_list.len()
                    && arguments
                        .iter()
                        .zip(wanted_list.iter())
                        .all(|(argument, options)| options.contains(argument))
                {
                    // 双重泛型 C<T>.M<U>：类型实参对齐后，优先取方法级引用共享实例（U = object），不随意拿值特化体替代。
                    if method_is_ref_shared {
                        return Some(record.clone());
                    }
                    if fallback.is_none() {
                        fallback = Some(record.clone());
                    }
                }
                continue;
            }

            if arguments.iter().all(|argument| argument == "object") {
                if method_is_ref_shared {
                    return Some(record.clone());
                }
                if fallback.is_none() {
                    fallback = Some(record.clone());
                }
            }
        }
        fallback
    }

    /// <summary>
    /// 实参在 il2cpp 共享规则下的拼法（与 script.json 的实例化名同一套）：引用类型共享成 object；
    /// 枚举共享成同底层类型的 <c>XxxEnum</c>；基元用 C# 关键字；其余值类型照写（嵌套写 <c>外层.内层</c>）。
    /// </summary>
    fn spellings(&self, argument: &TypeKey, depth: i32) -> Option<Vec<String>> {
        if depth > 4 {
            return None;
        }
        let definition = self.outlining_type_value(argument)?;
        // 值类型 / 枚举按 Il2CppTypeDefinition.bitfield 的 valuetype / enum 位判（元数据标志）。
        let flags = self.model_type_at(definition.index);
        let is_value_type = flags
            .map(|members| members.is_value_type())
            .unwrap_or_else(|| self.adapters.outlining_is_value_type(&definition));
        if !is_value_type {
            return Some(vec!["object".to_string()]);
        }
        let is_enum = flags
            .map(|members| members.is_enum())
            .unwrap_or_else(|| self.adapters.outlining_is_enum(&definition));
        if is_enum {
            return self.enum_underlying(&definition).map(|underlying| {
                vec![format!("{underlying}Enum"), self.simple_name(&definition)]
            });
        }
        if definition.namespace == "System" {
            if let Some(keyword) = keyword(&definition.name) {
                return Some(vec![keyword.to_string()]);
            }
        }
        let name = self.simple_name(&definition);
        if !self.is_generic_type(&definition) {
            return Some(vec![name]);
        }
        if argument.arguments().is_empty() {
            return None;
        }
        let mut inner: Vec<String> = Vec::new();
        for nested in argument.arguments() {
            let options = self.spellings(nested, depth + 1)?;
            let first = options.first()?;
            inner.push(first.clone());
        }
        Some(vec![format!("{}<{}>", name, inner.join(", "))])
    }

    /// <summary>
    /// 这个类型定义是不是泛型的：元数据里它有没有泛型容器（<c>Il2CppTypeDefinition.genericContainerIndex</c>）。
    /// 嵌在泛型类型里的类型自己的名字不带元数（<c>UniTask`1.Awaiter</c>、<c>Dictionary`2.Enumerator</c>），可它带着外层的形参、
    /// 每组实参各有一份代码，script 名把实参写在最里层名字后面（<c>UniTask.Awaiter&lt;bool&gt;$$GetResult</c>）。没有模型时才退回看名字。
    /// </summary>
    fn is_generic_type(&self, definition: &TypeDefinition) -> bool {
        match self.model_type_at(definition.index) {
            Some(metadata) => metadata.generic_container_index >= 0,
            None => definition.name.contains('`'),
        }
    }

    fn simple_name(&self, definition: &TypeDefinition) -> String {
        let mut name = strip_arity(&definition.name).to_string();
        let mut seen: HashSet<i32> = HashSet::default();
        seen.insert(definition.index);
        let mut current = definition.declaring_type_index;
        while let Some(outer) = current {
            if !seen.insert(outer) {
                break;
            }
            let Some(parent_fact) = self.adapters.outlining_type_at(outer) else {
                break;
            };
            let parent = parent_fact.value;
            name = format!("{}.{}", strip_arity(&parent.name), name);
            current = parent.declaring_type_index;
        }
        name
    }

    /// <summary>枚举的底层类型：它唯一的实例字段的元素类型（ECMA-335 II.14.3）。</summary>
    fn enum_underlying(&self, definition: &TypeDefinition) -> Option<String> {
        for index in definition.fields.start..range_end(definition.fields) {
            if let Some(field) = self.fact_field(index) {
                if let Some(type_index) = field.type_index {
                    if let Some(model) = self.outlining_type_model_value(type_index) {
                        if (model.attributes & FIELD_STATIC) == 0 {
                            return match model.kind {
                                0x04 => Some("SByte".to_string()),
                                0x05 => Some("Byte".to_string()),
                                0x06 => Some("Int16".to_string()),
                                0x07 => Some("UInt16".to_string()),
                                0x08 => Some("Int32".to_string()),
                                0x09 => Some("UInt32".to_string()),
                                0x0A => Some("Int64".to_string()),
                                0x0B => Some("UInt64".to_string()),
                                _ => None,
                            };
                        }
                    }
                }
            }
        }
        None
    }

    /// <summary>script 名 <c>Ns.Type&lt;a, b&gt;$$M</c> 里的类型实参（按顶层逗号切）。</summary>
    /// <summary>实例记录名里方法名后面那组 <c>&lt;…&gt;</c>（泛型方法的实参）；没有为 null。只认顶层全是简单名字的（<c>M&lt;object, int&gt;</c>）。</summary>
    pub fn method_instantiation_arguments(script_name: &str) -> Option<Vec<String>> {
        let separator = script_name.rfind("$$")?;
        if !script_name.ends_with('>') {
            return None;
        }
        let method = &script_name[separator + 2..];
        let open = method.find('<')?;
        // 编译器起的名字以 `<` 开头（<Start>b__0），那组不是实参。
        if open == 0 || method[open + 1..].contains('<') {
            return None;
        }
        Some(
            method[open + 1..method.len() - 1]
                .split(',')
                .map(|argument| argument.trim().to_string())
                .collect(),
        )
    }

    pub fn instantiation_arguments(script_name: &str) -> Option<Vec<String>> {
        let separator = script_name.rfind("$$");
        let owner = match separator {
            Some(at) => &script_name[..at],
            None => script_name,
        };
        if !owner.ends_with('>') {
            return None;
        }
        let mut depth: i32 = 0;
        let mut open: Option<usize> = None;
        for index in (0..owner.len()).rev() {
            match owner.as_bytes()[index] {
                b'>' => depth += 1,
                b'<' => {
                    depth -= 1;
                    if depth == 0 {
                        open = Some(index);
                        break;
                    }
                }
                _ => {}
            }
        }
        let open = open?;
        if open == 0 {
            return None;
        }
        let mut result: Vec<String> = Vec::new();
        let mut start = open + 1;
        let mut depth: i32 = 0;
        for index in start..owner.len() - 1 {
            match owner.as_bytes()[index] {
                b'<' => depth += 1,
                b'>' => depth -= 1,
                b',' if depth == 0 => {
                    result.push(owner[start..index].trim().to_string());
                    start = index + 1;
                }
                _ => {}
            }
        }
        result.push(owner[start..owner.len() - 1].trim().to_string());
        Some(result)
    }

    // ---- 模板体 ----

    /// <param name="transient">这次给不出体只是因为正在提升（递归）或嵌套太深，以后再问可能拿得到。</param>
    /// 顶层分析（`analyze_record(.., structure = true)`）已经把这个地址的语义体算出来了：
    /// 放进提升缓存，之后被调方再要这个体就是命中，不用再跑一整条管线。
    /// 两条路径都走 `analyze_record`（只有 `structure` 标志不同，`request.export` 无人读取），
    /// 所以这里的体与提升算出来的一致；跳转表照提升路径同样登记。
    pub fn seed_lifted(&self, address: u64, semantic: &SemanticMethod) {
        let blocks = semantic.blocks.len();
        {
            let mut bodies = lock(&self.bodies);
            if bodies.entries.contains_key(&address) {
                return;
            }
            // 预留一半预算给真正的提升：种子体只填「条数 < 一半」且「块数 <= 2/3」的空间，
            // 免得像早先那样把提升缓存挤满、之后每个请求都重跑整条管线。
            if bodies.entries.len() >= MAX_CACHED_BODY_ENTRIES / 3
                || bodies.blocks + blocks > MAX_CACHED_BODY_BLOCKS / 3
                || !bodies.store(address, Some(semantic.clone()), blocks)
            {
                C_SEED_REJECT.count();
                return;
            }
            C_SEED_INSERT.count();
        }
        if let Some(session) = self.session_arc() {
            let addresses = semantic_indirect_branch_addresses(semantic);
            if !addresses.is_empty() {
                let tables = session.snapshot_jump_tables(&addresses);
                if !tables.is_empty() {
                    lock(&self.jump_tables).insert(address, tables);
                }
            }
        }
    }

    fn lift(&self, record: &ScriptMethodRecord) -> (Option<SemanticMethod>, bool) {
        let Some(session) = self.session_arc() else {
            return (None, false);
        };
        C_LIFT_CALLS.count();
        if let Some(cached) = lock(&self.bodies).entries.get(&record.address).cloned() {
            C_LIFT_HIT.count();
            if cached.is_some() {
                let tables = lock(&self.jump_tables).get(&record.address).cloned();
                if let Some(tables) = tables {
                    session.register_jump_tables(&tables);
                }
            }
            return (cached, false);
        }
        if lifting_contains(record.address) || session.nested_lift_depth() >= MAX_NESTING {
            return (None, true);
        }
        // 别的 worker 正在提升同一个地址：等它落进共享缓存，别重复提升。
        let claimed = match claim_lift(record.address) {
            Ok(()) => true,
            Err(entry) => {
                wait_lift(&entry, LIFT_WAIT);
                if let Some(cached) = lock(&self.bodies).entries.get(&record.address).cloned() {
                    if cached.is_some() {
                        let tables = lock(&self.jump_tables).get(&record.address).cloned();
                        if let Some(tables) = tables {
                            session.register_jump_tables(&tables);
                        }
                    }
                    return (cached, false);
                }
                false
            }
        };
        // C# 此处先 ThrowIfCancellationRequested()（抛 OperationCanceled，不在捕获名单内、直接上抛）；
        // Rust 侧令牌留在会话内部，见文件头 NOTE(port)。
        lifting_insert(record.address);
        let body = C_LIFT_TIME.time(|| session.analyze_semantic_record(record));
        if let Some(method) = &body {
            let addresses = semantic_indirect_branch_addresses(method);
            if !addresses.is_empty() {
                let tables = session.snapshot_jump_tables(&addresses);
                if tables.len() < addresses.len() {
                }
                if !tables.is_empty() {
                    lock(&self.jump_tables).insert(record.address, tables);
                }
            }
        }
        {
            let blocks = body.as_ref().map_or(0, |method| method.blocks.len());
            let mut bodies = lock(&self.bodies);
            if !bodies.store(record.address, body.clone(), blocks) {
                C_LIFT_FULL.count();
            }
            C_LIFT_ENTRIES.add_nanos(bodies.entries.len() as u64);
        }
        lifting_remove(record.address);
        if claimed {
            finish_lift(record.address);
        }
        (body, false)
    }

    /// <summary>“读任何地方”：不是只以 this 为基址的叶子读取器，任何写都可能改变它的值。</summary>
    fn everywhere() -> OutliningMember {
        OutliningMember::new(-1, -1, false, 6, "*", None, false)
    }

    /// <summary>
    /// 叶子读取器按位移读到的字段：声明类型链上偏移落在 [位移, 位移 + 宽度) 里的实例字段。
    /// 有一次读对不上任何已知偏移的字段，就退回整条类型链的全部字段（保守）。
    /// </summary>
    fn fields_read(&self, ty: i32, reads: &[(i64, i32)]) -> Vec<OutliningMember> {
        let all = self.fields_of_chain(ty);
        if reads.is_empty() {
            return all;
        }
        let mut result: Vec<OutliningMember> = Vec::new();
        for (offset, width) in reads {
            let mut hit = false;
            for member in &all {
                if let Some(fact) = self.fact_field(member.index) {
                    if let Some(field_offset) = fact.offset {
                        let field_offset = i64::from(field_offset);
                        if field_offset >= *offset
                            && field_offset < offset + i64::from(*width)
                            && !self.is_static_field_model(&fact)
                        {
                            if !result.contains(member) {
                                result.push(member.clone());
                            }
                            hit = true;
                        }
                    }
                }
            }
            if !hit {
                return all;
            }
        }
        result
    }

    fn is_static_field_model(&self, field: &FieldDefinition) -> bool {
        field.type_index.is_some_and(|type_index| {
            self.outlining_type_model_value(type_index)
                .is_some_and(|model| (model.attributes & FIELD_STATIC) != 0)
        })
    }

    fn fields_of_chain(&self, ty: i32) -> Vec<OutliningMember> {
        let mut fields: Vec<OutliningMember> = Vec::new();
        for index in self.type_chain(ty).iter().copied() {
            let Some(definition_fact) = self.adapters.outlining_type_at(index) else {
                continue;
            };
            let definition = definition_fact.value;
            for field in definition.fields.start..range_end(definition.fields) {
                if let Some(fact) = self.fact_field(field) {
                    fields.push(OutliningMember::new(
                        index,
                        field,
                        false,
                        -1,
                        fact.name.clone(),
                        None,
                        false,
                    ));
                }
            }
        }
        if fields.is_empty() {
            vec![Self::everywhere()]
        } else {
            fields
        }
    }

    /// <inheritdoc cref="ICalleeOutliningFacts.StructuredBody"/>
    // NOTE(port): 返回 `Option<StructuredStatement>`（C# 为 `StructuredStatement.Block?`），
    // trait 面 `ICalleeOutliningFacts::structured_body` 以 `Arc` 包装转发到这里。
    pub fn structured_body(&self, candidate: &OutliningCandidate) -> Option<StructuredStatement> {
        let Some(session) = self.session_arc() else {
            return None;
        };
        let record = lock(&self.by_address).get(&candidate.address).cloned()?;

        if let Some(cached) = lock(&self.structured_bodies)
            .entries
            .get(&record.address)
            .cloned()
        {
            if cached.is_some() {
                let tables = lock(&self.jump_tables).get(&record.address).cloned();
                if let Some(tables) = tables {
                    session.register_jump_tables(&tables);
                }
            }
            return cached;
        }

        // 优先复用已缓存（或本次提升并缓存）的 SemanticMethod 直接结构化，避免把整条
        // Disassembly + SSA + Specialize(最高252轮) + Unmerge + Semantic(405趟) + Emit 完整重跑 2~3 遍。
        let (semantic, transient) = self.lift(&record);
        let Some(semantic) = semantic else {
            if !transient
                && lock(&self.structured_bodies).entries.len() < MAX_CACHED_BODY_ENTRIES
            {
                lock(&self.structured_bodies)
                    .entries
                    .insert(record.address, None);
            }
            return None;
        };

        if lifting_contains(record.address) || session.nested_lift_depth() >= MAX_NESTING {
            return None;
        }

        // C# 此处先 ThrowIfCancellationRequested()，见文件头 NOTE(port)。
        lifting_insert(record.address);
        let blocks = semantic.blocks.len();
        let structured_body =
            C_STRUCT_TIME.time(|| session.structure_semantic_record(&record, &semantic));
        {
            let mut structured = lock(&self.structured_bodies);
            if structured.entries.len() < MAX_CACHED_BODY_ENTRIES
                && structured.blocks + blocks <= MAX_CACHED_BODY_BLOCKS
            {
                structured
                    .entries
                    .insert(record.address, structured_body.clone());
                structured.blocks += blocks;
            } else {
                C_STRUCT_FULL.count();
            }
        }
        lifting_remove(record.address);
        structured_body
    }
}

/// 语义体里间接分支语句证据上的指令地址（跳转表按这些地址登记）。
fn semantic_indirect_branch_addresses(method: &SemanticMethod) -> Vec<u64> {
    let mut addresses: Vec<u64> = Vec::new();
    for block in method.blocks.iter() {
        for statement in block.statements.iter() {
            if !matches!(
                statement.kind,
                khymics_core::ir::SemanticStatementKind::IndirectBranch { .. }
            ) {
                continue;
            }
            for item in statement.evidence.items() {
                if let Some(address) = item.address_start {
                    if !addresses.contains(&address) {
                        addresses.push(address);
                    }
                }
            }
        }
    }
    addresses
}

fn strip_arity(name: &str) -> &str {
    match name.find('`') {
        Some(tick) if tick > 0 => &name[..tick],
        _ => name,
    }
}

fn keyword(name: &str) -> Option<&'static str> {
    match name {
        "Boolean" => Some("bool"),
        "Char" => Some("char"),
        "SByte" => Some("sbyte"),
        "Byte" => Some("byte"),
        "Int16" => Some("short"),
        "UInt16" => Some("ushort"),
        "Int32" => Some("int"),
        "UInt32" => Some("uint"),
        "Int64" => Some("long"),
        "UInt64" => Some("ulong"),
        "Single" => Some("float"),
        "Double" => Some("double"),
        "IntPtr" | "UIntPtr" | "Decimal" => match name {
            "IntPtr" => Some("IntPtr"),
            "UIntPtr" => Some("UIntPtr"),
            _ => Some("Decimal"),
        },
        _ => None,
    }
}

/// B / BL 立即数目标：`at + sign_extend26(word & 0x3FFFFFF) * 4`（C# 的 unchecked 写法）。
fn branch_target(at: u64, word: u32) -> u64 {
    let imm = ((word & 0x03FF_FFFF).wrapping_shl(6) as i32) >> 6;
    at.wrapping_add((i64::from(imm) * 4) as u64)
}

fn sign_extend(value: u32, bits: i32) -> i64 {
    let shift = 64 - bits;
    ((i64::from(value)) << shift) >> shift
}

/// <summary>
/// 这条指令可能改写 x0：调用（返回值、调用者保存寄存器）、目标寄存器字段是 0 的读（读写类看 L 位）和数据处理（比较写 xzr，不算）。
/// 宁可多算：多算只是少给一档 Receiver。
/// </summary>
fn writes_x0(word: u32) -> bool {
    if (word & 0x7C00_0000) == 0x1400_0000 || (word & 0xFFFF_FC1F) == 0xD63F_0000 {
        // BL / B、BLR：B 不返回，BL / BLR 之后 x0 是返回值。
        return (word & 0x8000_0000) != 0 || (word & 0xFFFF_FC1F) == 0xD63F_0000;
    }
    if (word & 0x0A00_0000) == 0x0800_0000 {
        // 读写类：只有读改写目标寄存器（成对读的第二个目标在 [14:10]）。
        let load = (word >> 22 & 1) == 1;
        return load
            && ((word & 0x1F) == 0
                || (word & 0x3A00_0000) == 0x2800_0000 && (word >> 10 & 0x1F) == 0);
    }
    if (word & 0x1C00_0000) == 0x1400_0000
        || (word & 0x1C00_0000) == 0x1000_0000 && (word & 0x1F) == 31
    {
        return false;
    }
    (word & 0x1F) == 0
}

fn receiver_cache_part(receiver_type: Option<&TypeKey>) -> String {
    match receiver_type {
        Some(ty) => {
            let arguments: Vec<String> = ty
                .arguments()
                .iter()
                .map(|argument| argument.to_string())
                .collect();
            format!("{}|{}", ty, arguments.join(","))
        }
        None => "|".to_string(),
    }
}

impl ICalleeOutliningFacts for CalleeTemplateResolver {
    fn resolve_field(&self, field: &FieldKey) -> Option<OutliningMember> {
        let cache_key = (
            field.declaring_type.clone(),
            field.name.clone(),
            field.token,
        );
        if let Some(cached) = lock(&self.fields_cache).get(&cache_key).cloned() {
            return cached;
        }

        fn member_of(
            resolver: &CalleeTemplateResolver,
            definition: &TypeDefinition,
            found: &FieldDefinition,
        ) -> OutliningMember {
            let model = found
                .type_index
                .and_then(|type_index| resolver.outlining_type_model_value(type_index));
            OutliningMember::new(
                definition.index,
                found.index,
                false,
                model
                    .as_ref()
                    .map_or(-1, |model| model.attributes & FIELD_ACCESS_MASK),
                found.name.clone(),
                None,
                model.is_some_and(|model| (model.attributes & FIELD_INIT_ONLY) != 0),
            )
        }

        let mut result: Option<OutliningMember> = None;
        // 键上的 token 就是字段的身份：声明类型的键按名字说不清是哪个类型（同名的嵌套类型）时也找得到。
        if let Some(exact_token) = field.token {
            if let Some(exact) =
                self.field_definition_by_token_local(&field.declaring_type.assembly, exact_token)
            {
                if exact.name == *field.name {
                    if let Some(declaring_fact) =
                        self.adapters.outlining_type_at(exact.declaring_type_index)
                    {
                        result = Some(member_of(self, &declaring_fact.value, &exact));
                    }
                }
            }
        }
        if result.is_none() {
            if let Some(owner) = self.outlining_type_value(&field.declaring_type) {
                for ty in self.type_chain(owner.index).iter().copied() {
                    let Some(definition_fact) = self.adapters.outlining_type_at(ty) else {
                        break;
                    };
                    let definition = definition_fact.value;
                    for index in definition.fields.start..range_end(definition.fields) {
                        if result.is_some() {
                            break;
                        }
                        if let Some(fact) = self.fact_field(index) {
                            if fact.name != *field.name {
                                continue;
                            }
                            if let (Some(token), Some(own)) = (field.token, fact.token) {
                                if own != token {
                                    continue;
                                }
                            }
                            result = Some(member_of(self, &definition, &fact));
                        }
                    }
                    if result.is_some() {
                        break;
                    }
                }
            }
        }

        lock(&self.fields_cache).insert(cache_key, result.clone());
        result
    }

    fn resolve_method(&self, method: &MethodKey) -> Option<OutliningMember> {
        if let Some(cached) = lock(&self.methods_cache).get(method).cloned() {
            return cached;
        }
        let result = self.find_method_definition(method).map(|definition| {
            let access = if self.model_matches
                && definition.index >= 0
                && (definition.index as usize)
                    < self.model_ref().map_or(0, |model| model.methods.len())
            {
                let model = self
                    .model_ref()
                    .expect("model matches implies model present");
                i32::from(model.methods[definition.index as usize].flags) & METHOD_ACCESS_MASK
            } else {
                -1
            };
            OutliningMember::new(
                definition.declaring_type_index,
                definition.index,
                true,
                access,
                definition.name.clone(),
                definition.slot.map(i32::from),
                false,
            )
        });
        lock(&self.methods_cache).insert(method.clone(), result.clone());
        result
    }

    fn is_accessible(&self, caller: &MethodKey, member: &OutliningMember) -> Option<bool> {
        self.caller_type(caller)
            .and_then(|ty| self.accessible_from(ty, member))
    }

    fn is_type_accessible(&self, caller: &MethodKey, ty: &TypeKey) -> Option<bool> {
        let site = self.caller_type(caller)?;
        let definition = self.outlining_type_value(ty)?;
        Some(self.type_accessible_from(site, definition.index))
    }

    fn is_writable(&self, caller: &MethodKey, member: &OutliningMember) -> Option<bool> {
        let ctor_caller = (caller.name.as_ref() == ".ctor" || caller.name.as_ref() == ".cctor")
            && self.caller_type(caller) == Some(member.declaring_type);
        if member.is_init_only && !ctor_caller {
            Some(false)
        } else {
            self.is_accessible(caller, member)
        }
    }

    fn is_strict_subclass(&self, caller: &MethodKey, type_index: i32) -> bool {
        match self.caller_type(caller) {
            Some(ty) => {
                ty != type_index
                    && self
                        .type_chain(ty)
                        .iter()
                        .skip(1)
                        .any(|index| *index == type_index)
            }
            None => false,
        }
    }

    fn is_nearest_base_implementation(
        &self,
        caller: &MethodKey,
        candidate: &OutliningCandidate,
    ) -> bool {
        let Some(ty) = self.caller_type(caller) else {
            return false;
        };
        for index in self.type_chain(ty).iter().copied().skip(1) {
            if index == candidate.member.declaring_type {
                return true;
            }
            let Some(definition_fact) = self.adapters.outlining_type_at(index) else {
                return false;
            };
            let definition = definition_fact.value;
            for method in definition.methods.start..range_end(definition.methods) {
                if let Some(fact) = self.fact_method(method) {
                    if fact.name == candidate.member.name.as_ref()
                        && (fact.slot.is_none()
                            || candidate.member.slot.is_none()
                            || fact.slot.map(i32::from) == candidate.member.slot)
                    {
                        // 中间类型自己声明了同名方法（覆写或隐藏）：base.M() 会先落到它。
                        return false;
                    }
                }
            }
        }
        false
    }

    fn candidates(
        &self,
        caller: &MethodKey,
        trigger: &OutliningMember,
        receiver: Option<&SemanticExpression>,
    ) -> Vec<OutliningCandidate> {
        let Some(caller_type) = self.caller_type(caller) else {
            return Vec::new();
        };
        if !self.model_matches {
            return Vec::new();
        }
        let receiver_type = self.receiver_type(receiver);
        let key = (
            caller_type,
            trigger.identity(),
            receiver_cache_part(receiver_type.as_ref()),
        );
        if let Some(cached) = lock(&self.candidates_cache).get(&key).cloned() {
            return cached;
        }

        let mut result: Vec<OutliningCandidate> = Vec::new();
        for definition in self.candidate_owners(trigger, receiver_type.as_ref()) {
            for index in definition.methods.start..range_end(definition.methods) {
                if let Some(candidate) = self.candidate(
                    caller,
                    &definition,
                    index,
                    receiver_type.as_ref(),
                    CandidateQuery::default(),
                ) {
                    result.push(candidate);
                }
            }
        }

        let mut scored: Vec<(OutliningCandidate, CandidateTouch)> = result
            .into_iter()
            .map(|candidate| {
                let touch = self.touch_of(&candidate, trigger);
                (candidate, touch)
            })
            .filter(|(_, touch)| *touch != CandidateTouch::No)
            .collect();
        scored.sort_by(|left, right| {
            right
                .1
                .cmp(&left.1)
                .then_with(|| right.0.aggressive_inlining.cmp(&left.0.aggressive_inlining))
                .then_with(|| left.0.code_bytes.cmp(&right.0.code_bytes))
                .then_with(|| left.0.member.index.cmp(&right.0.member.index))
        });
        let ordered: Vec<OutliningCandidate> = scored
            .into_iter()
            .map(|(candidate, _)| candidate)
            .take(MAX_CANDIDATES)
            .collect();
        lock(&self.candidates_cache).insert(key, ordered.clone());
        if trace_level() >= 2 {
            let receiver_text = receiver_type
                .as_ref()
                .map_or_else(|| "-".to_string(), |ty| ty.to_string());
            let argument_names: Vec<String> = receiver_type.as_ref().map_or_else(Vec::new, |ty| {
                ty.arguments()
                    .iter()
                    .map(|argument| argument.name.to_string())
                    .collect()
            });
            eprintln!(
                "[outline] 候选集 {}（接收者 {}<{}>）：{} 个",
                trigger.name,
                receiver_text,
                argument_names.join(","),
                ordered.len()
            );
        }
        ordered
    }

    fn returning_methods(
        &self,
        caller: &MethodKey,
        trigger: &OutliningMember,
        receiver: Option<&SemanticExpression>,
    ) -> Vec<OutliningCandidate> {
        let Some(caller_type) = self.caller_type(caller) else {
            return Vec::new();
        };
        if !self.model_matches {
            return Vec::new();
        }
        let receiver_type = self.receiver_type(receiver);
        let key = (
            caller_type,
            format!("returning:{}", trigger.identity()),
            receiver_cache_part(receiver_type.as_ref()),
        );
        if let Some(cached) = lock(&self.candidates_cache).get(&key).cloned() {
            return cached;
        }

        let mut result: Vec<OutliningCandidate> = Vec::new();
        for definition in self.candidate_owners(trigger, receiver_type.as_ref()) {
            for index in definition.methods.start..range_end(definition.methods) {
                if index != trigger.index {
                    if let Some(candidate) = self.candidate(
                        caller,
                        &definition,
                        index,
                        receiver_type.as_ref(),
                        CandidateQuery {
                            returning: true,
                            ..CandidateQuery::default()
                        },
                    ) {
                        if !candidate.is_overridable {
                            result.push(candidate);
                        }
                    }
                }
            }
        }

        let ordered_candidates =
            |resolver: &Self, candidates: Vec<OutliningCandidate>| -> Vec<OutliningCandidate> {
                let mut scored: Vec<(OutliningCandidate, CandidateTouch)> = candidates
                    .into_iter()
                    .map(|candidate| {
                        let touch = resolver.touch_of(&candidate, trigger);
                        (candidate, touch)
                    })
                    .filter(|(_, touch)| *touch != CandidateTouch::No)
                    .collect();
                scored.sort_by(|left, right| {
                    right
                        .1
                        .cmp(&left.1)
                        .then_with(|| left.0.code_bytes.cmp(&right.0.code_bytes))
                        .then_with(|| left.0.member.index.cmp(&right.0.member.index))
                });
                scored.into_iter().map(|(candidate, _)| candidate).collect()
            };

        let mut ordered = ordered_candidates(self, result);
        // 别的程序集里访问不到的静态字段，导出放宽不了，源码只能经那个程序集里某个公开的访问器读到（见 CrossTypeAccessors）；
        // 排在声明类型自己的候选后面。
        if !trigger.is_method
            && receiver_type.is_none()
            && self.is_accessible(caller, trigger) == Some(false)
            && self.other_assembly(caller_type, trigger.declaring_type)
        {
            ordered.extend(ordered_candidates(
                self,
                self.cross_type_accessors(caller, trigger),
            ));
        }

        let taken: Vec<OutliningCandidate> = ordered.into_iter().take(MAX_CANDIDATES).collect();
        lock(&self.candidates_cache).insert(key, taken.clone());
        if trace_level() >= 2 {
            let names: Vec<String> = taken
                .iter()
                .map(|candidate| {
                    format!(
                        "{}.{}",
                        candidate.method.declaring_type.name, candidate.method.name
                    )
                })
                .collect();
            eprintln!(
                "[outline] 有返回值的候选集 {}：{} 个（{}）",
                trigger.name,
                taken.len(),
                names.join(", ")
            );
        }
        taken
    }

    fn base_type(&self, ty: &TypeKey) -> Option<TypeKey> {
        let definition = self.outlining_type_value(ty)?;
        let chain = self.type_chain(definition.index);
        // C# 模式 `[_, var parent, ..]`。
        let parent = *chain.get(1)?;
        self.adapters.outlining_type_key(parent)
    }

    fn constructors(&self, caller: &MethodKey, ty: &TypeKey) -> Vec<OutliningCandidate> {
        if !self.model_matches {
            return Vec::new();
        }
        let Some(caller_type) = self.caller_type(caller) else {
            return Vec::new();
        };
        let Some(definition) = self.outlining_type_value(ty) else {
            return Vec::new();
        };
        let receiver_part = {
            let arguments: Vec<String> = ty
                .arguments()
                .iter()
                .map(|argument| argument.to_string())
                .collect();
            format!("{}|{}", ty, arguments.join(","))
        };
        let key = (
            caller_type,
            format!("ctor:{}", definition.index),
            receiver_part,
        );
        if let Some(cached) = lock(&self.candidates_cache).get(&key).cloned() {
            return cached;
        }

        let mut result: Vec<OutliningCandidate> = Vec::new();
        for index in definition.methods.start..range_end(definition.methods) {
            if let Some(candidate) = self.candidate(
                caller,
                &definition,
                index,
                Some(ty),
                CandidateQuery {
                    constructor: true,
                    ..CandidateQuery::default()
                },
            ) {
                result.push(candidate);
            }
        }

        // 体大的先试：写得多的构造更具体（空的默认构造留到最后）。
        result.sort_by(|left, right| right.code_bytes.cmp(&left.code_bytes));
        lock(&self.candidates_cache).insert(key, result.clone());
        result
    }

    fn static_functions(&self, caller: &MethodKey, ty: &TypeKey) -> Vec<OutliningCandidate> {
        if !self.model_matches {
            return Vec::new();
        }
        let Some(caller_type) = self.caller_type(caller) else {
            return Vec::new();
        };
        let Some(definition) = self.outlining_type_value(ty) else {
            return Vec::new();
        };
        let key = (
            caller_type,
            format!("static:{}", definition.index),
            ty.to_string(),
        );
        if let Some(cached) = lock(&self.candidates_cache).get(&key).cloned() {
            return cached;
        }

        let mut result: Vec<OutliningCandidate> = Vec::new();
        for index in definition.methods.start..range_end(definition.methods) {
            // 与转发包装同一套筛选：有返回值的静态方法，可访问、没有 ref 形参、体量小。
            if let Some(candidate) = self.candidate(
                caller,
                &definition,
                index,
                None,
                CandidateQuery {
                    forwarder: true,
                    ..CandidateQuery::default()
                },
            ) {
                result.push(candidate);
            }
        }

        lock(&self.candidates_cache).insert(key, result.clone());
        result
    }

    fn named_getter(
        &self,
        caller: &MethodKey,
        field: &OutliningMember,
        owner: &TypeKey,
    ) -> Option<MethodKey> {
        if !self.model_matches || self.caller_type(caller).is_none() || field.is_method {
            return None;
        }
        let definition = self.outlining_type_at_value(field.declaring_type)?;
        let model = self.model_ref()?;

        fn plain(name: &str) -> String {
            let stripped = name
                .strip_prefix("m_")
                .unwrap_or_else(|| name.trim_start_matches('_'));
            stripped.to_lowercase()
        }

        let plain_name = plain(&field.name);
        for index in definition.methods.start..range_end(definition.methods) {
            if (index as usize) < model.methods.len() {
                if let Some(fact) = self.fact_method(index) {
                    if fact.parameters.count == 0
                        && fact.name.starts_with("get_")
                        && plain(&fact.name[4..]) == plain_name
                    {
                        let access =
                            i32::from(model.methods[index as usize].flags) & METHOD_ACCESS_MASK;
                        let member = OutliningMember::new(
                            definition.index,
                            index,
                            true,
                            access,
                            fact.name.clone(),
                            fact.slot.map(i32::from),
                            false,
                        );
                        if self.is_accessible(caller, &member) == Some(true) {
                            let mut key = MethodKey::new(owner.clone(), fact.name.clone());
                            if let Some(token) = fact.token {
                                key = key.with_token(token);
                            }
                            return Some(key);
                        }
                    }
                }
            }
        }
        None
    }

    fn is_abstract_type(&self, ty: &TypeKey) -> bool {
        self.model_matches
            && self
                .outlining_type_value(ty)
                .and_then(|definition| {
                    self.model_type_at(definition.index)
                        .map(|members| members.flags)
                })
                .is_some_and(|flags| (flags & 0x80) != 0)
    }

    fn declared_constructor_parameters(
        &self,
        caller: &MethodKey,
        ty: &TypeKey,
    ) -> Vec<Arc<[Arc<str>]>> {
        if !self.model_matches || self.caller_type(caller).is_none() {
            return Vec::new();
        }
        let Some(definition) = self.outlining_type_value(ty) else {
            return Vec::new();
        };
        let Some(model) = self.model_ref() else {
            return Vec::new();
        };
        let mut result: Vec<Arc<[Arc<str>]>> = Vec::new();
        for index in definition.methods.start..range_end(definition.methods) {
            if index as usize >= model.methods.len() {
                continue;
            }
            let Some(fact) = self.fact_method(index) else {
                continue;
            };
            let flags = i32::from(model.methods[index as usize].flags);
            if fact.name == ".ctor"
                && (flags & METHOD_STATIC) == 0
                && !fact.parameter_names.is_empty()
            {
                let member = OutliningMember::new(
                    definition.index,
                    index,
                    true,
                    flags & METHOD_ACCESS_MASK,
                    fact.name.clone(),
                    fact.slot.map(i32::from),
                    false,
                );
                if self.is_accessible(caller, &member) == Some(true) {
                    result.push(Arc::from(
                        fact.parameter_names
                            .iter()
                            .map(|name| Arc::from(name.as_str()))
                            .collect::<Vec<Arc<str>>>(),
                    ));
                }
            }
        }
        result
    }

    fn identity_getter(
        &self,
        caller: &MethodKey,
        owner: &TypeKey,
        result: &TypeKey,
    ) -> Option<OutliningCandidate> {
        if !self.model_matches || self.caller_type(caller).is_none() {
            return None;
        }
        let Some(definition) = self.outlining_type_value(owner) else {
            return None;
        };
        let session = self.session_arc()?;
        let mut found: Option<OutliningCandidate> = None;
        for index in definition.methods.start.max(0)..range_end(definition.methods) {
            // 体是一条 ret（不是同样 4 字节的尾调用 `b 别的方法`）：x0 原样带回，返回的就是 this。
            if let Some(candidate) = self.candidate(
                caller,
                &definition,
                index,
                None,
                CandidateQuery {
                    returning: true,
                    ..CandidateQuery::default()
                },
            ) {
                if !candidate.is_static
                    && !candidate.is_overridable
                    && candidate.code_bytes == 4
                    && session.try_read_code(candidate.address) == Some(RETURN_INSTRUCTION)
                {
                    if let Some(fact) = self.fact_method(index) {
                        if fact.parameters.count == 0 {
                            if let Some(returned) = fact.return_type_index {
                                if let Some(model) = self.outlining_type_model_value(returned) {
                                    if let Some(returned_definition) = model.type_definition_index {
                                        if let Some(key) =
                                            self.adapters.outlining_type_key(returned_definition)
                                        {
                                            if TypeKey::same_definition(&key, result) {
                                                if found.is_some() {
                                                    return None;
                                                }
                                                found = Some(candidate);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        found
    }

    fn value_methods(&self, caller: &MethodKey, ty: &TypeKey) -> Vec<OutliningCandidate> {
        if !self.model_matches {
            return Vec::new();
        }
        let Some(caller_type) = self.caller_type(caller) else {
            return Vec::new();
        };
        let Some(definition) = self.outlining_type_value(ty) else {
            return Vec::new();
        };
        if <FactDbSemanticAdapters as IInstanceFieldLookup>::is_value_type(
            self.adapters.as_ref(),
            ty,
            None,
        ) != Some(true)
        {
            return Vec::new();
        }
        let key = (
            caller_type,
            format!("value:{}", definition.index),
            ty.to_string(),
        );
        if let Some(cached) = lock(&self.candidates_cache).get(&key).cloned() {
            return cached;
        }

        let mut result: Vec<OutliningCandidate> = Vec::new();
        for index in definition.methods.start..range_end(definition.methods) {
            if let Some(candidate) = self.candidate(
                caller,
                &definition,
                index,
                None,
                CandidateQuery {
                    value_method: true,
                    ..CandidateQuery::default()
                },
            ) {
                result.push(candidate);
            }
        }
        lock(&self.candidates_cache).insert(key, result.clone());
        result
    }

    fn may_be_value_function_template(&self, candidate: &OutliningCandidate) -> bool {
        if !self.model_matches || candidate.member.index < 0 {
            return true;
        }
        let Some(def) = self.fact_method(candidate.member.index) else {
            return true;
        };
        let Some(ret_index) = def.return_type_index else {
            return false;
        };
        let Some(ret_model) = self.outlining_type_model_value(ret_index) else {
            return false;
        };

        // ValueFunctionTemplates.Extract 仅接受返回 float/double 或全同宽浮点字段值类型（Vector2/3/4/Quaternion/Color/Matrix4x4 等）的方法；
        // 直接排除 ToString/Equals/GetHashCode/op_Equality 等返回 bool/int/string/object/class 的方法，避免白白执行完整语义提升。
        let mut float_like_return = ret_model.kind == 0x0C || ret_model.kind == 0x0D;
        if !float_like_return {
            if ret_model.kind == 0x11 {
                if let Some(ret_def) = ret_model.type_definition_index {
                    if let Some(ret_key) = self.adapters.outlining_type_key(ret_def) {
                        let lookup: &dyn IInstanceFieldLookup = self.adapters.as_ref();
                        float_like_return =
                            ValueFunctionTemplates::float_fields(&ret_key, lookup).is_some();
                    }
                }
            }
        }
        if !float_like_return {
            return false;
        }

        // 含引用/字符串/数组/byref 形参的方法无法仅靠浮点算术与值字段读构成纯值模板。
        for p_idx in def.parameter_type_indices.iter() {
            if let Some(p_model) = self.outlining_type_model_value(*p_idx) {
                if p_model.by_ref
                    || matches!(p_model.kind, 0x0E | 0x0F | 0x10 | 0x12 | 0x14 | 0x1C | 0x1D)
                {
                    return false;
                }
            }
        }

        // O(1) 原生 AArch64 指令预检：Extract 严格要求单基本块（Blocks.Count == 1）。
        // 仅放行可由 ClassInitGuardFolding / MetadataInit 折回单块的短前向跳过（跳过 2..6 条含 BL 的初始化守卫），
        // 其余任何条件分支、向后循环跳、间接跳转或长前向跳注定产生 ≥2 块，直接剪枝（零 Capstone 分配）。
        let Some(session) = self.session_arc() else {
            return true;
        };
        let start = candidate.address;
        let end = start.wrapping_add(candidate.code_bytes as u64);
        let mut offset: i32 = 0;
        while offset + 4 <= candidate.code_bytes {
            let pc = start.wrapping_add(offset as u64);
            let Some(insn) = session.try_read_code(pc) else {
                return true;
            };
            // BR (indirect branch / jump table)
            if (insn & 0xFFFF_FC1Fu32) == 0xD61F_0000u32 {
                return false;
            }
            let mut rel_bytes: i64 = 0;
            let mut is_cond_branch = false;
            if (insn & 0xFF00_0010u32) == 0x5400_0000u32 {
                // B.cond (imm19 << 2)
                rel_bytes = sign_extend((insn >> 5) & 0x7_FFFF, 19) << 2;
                is_cond_branch = true;
            } else if (insn & 0x7E00_0000u32) == 0x3400_0000u32 {
                // CBZ / CBNZ (imm19 << 2)
                rel_bytes = sign_extend((insn >> 5) & 0x7_FFFF, 19) << 2;
                is_cond_branch = true;
            } else if (insn & 0x7E00_0000u32) == 0x3600_0000u32 {
                // TBZ / TBNZ (imm14 << 2)
                rel_bytes = sign_extend((insn >> 5) & 0x3FFF, 14) << 2;
                is_cond_branch = true;
            } else if (insn & 0xFC00_0000u32) == 0x1400_0000u32 {
                // B (imm26 << 2)
                rel_bytes = sign_extend(insn & 0x03FF_FFFF, 26) << 2;
                let target = pc.wrapping_add(rel_bytes as u64);
                if target >= start && target < end {
                    return false;
                }
                offset += 4;
                continue;
            }

            if is_cond_branch {
                // 仅放行短前向 cctor/metadata 初始化守卫（跳过 2..6 条指令且区间内含 BL）。
                if rel_bytes < 8 || rel_bytes > 24 {
                    return false;
                }
                let mut has_bl_in_guard = false;
                let guard_end = pc.wrapping_add(rel_bytes as u64);
                let mut probe = pc + 4;
                while probe < guard_end && probe + 4 <= end {
                    if let Some(inner) = session.try_read_code(probe) {
                        if (inner & 0xFC00_0000u32) == 0x9400_0000u32 {
                            has_bl_in_guard = true;
                            break;
                        }
                    }
                    probe += 4;
                }
                if !has_bl_in_guard {
                    return false;
                }
            }
            offset += 4;
        }
        true
    }

    fn matches_metadata_return_type(
        &self,
        candidate: &OutliningCandidate,
        expected_value_type: &TypeKey,
    ) -> bool {
        if !self.model_matches || candidate.member.index < 0 {
            return true;
        }
        let Some(fact) = self.fact_method(candidate.member.index) else {
            return true;
        };
        let Some(ret_index) = fact.return_type_index else {
            return true;
        };
        let Some(ret_model) = self.outlining_type_model_value(ret_index) else {
            return true;
        };

        // 开放泛型参数 VAR (0x13) / MVAR (0x1E) 在实例化后可能匹配目标值类型，保守放行。
        if ret_model.kind == 0x13 || ret_model.kind == 0x1E {
            return true;
        }
        let def_index = if ret_model.kind == 0x15 {
            ret_model
                .generic_definition_index
                .or(ret_model.type_definition_index)
        } else if ret_model.kind == 0x11 {
            ret_model.type_definition_index
        } else {
            None
        };
        let Some(def) = def_index else {
            return false;
        };
        let Some(ret_key) = self.adapters.outlining_type_key(def) else {
            return false;
        };
        TypeKey::same_definition(&ret_key, expected_value_type)
    }

    fn is_metadata_return_compatible(
        &self,
        candidate: &OutliningCandidate,
        expected_type: &TypeConstraint,
    ) -> bool {
        if matches!(
            expected_type,
            TypeConstraint::Unknown { .. }
                | TypeConstraint::Conflict { .. }
                | TypeConstraint::NativePointer { .. }
                | TypeConstraint::ManagedByRef { .. }
        ) || !self.model_matches
            || candidate.member.index < 0
        {
            return true;
        }
        let Some(fact) = self.fact_method(candidate.member.index) else {
            return true;
        };
        let Some(ret_index) = fact.return_type_index else {
            return true;
        };
        let Some(mut ret_model) = self.outlining_type_model_value(ret_index) else {
            return true;
        };

        // 剥离 CMOD_REQD (0x1F) / CMOD_OPT (0x20)
        for _ in 0..8 {
            if ret_model.kind != 0x1F && ret_model.kind != 0x20 {
                break;
            }
            let Some(inner) = ret_model.element_type_index else {
                break;
            };
            let Some(next) = self.outlining_type_model_value(inner) else {
                break;
            };
            ret_model = next;
        }

        // 开放泛型参数或 ref 返回保守放行。
        if ret_model.by_ref || ret_model.kind == 0x13 || ret_model.kind == 0x1E {
            return true;
        }

        match expected_type {
            TypeConstraint::ManagedValue {
                ty: expected_val, ..
            } if !is_primitive_value_type(expected_val) => {
                let def_index = if ret_model.kind == 0x15 {
                    ret_model
                        .generic_definition_index
                        .or(ret_model.type_definition_index)
                } else if ret_model.kind == 0x11 {
                    ret_model.type_definition_index
                } else {
                    None
                };
                def_index.is_some_and(|def| {
                    self.adapters
                        .outlining_type_key(def)
                        .is_some_and(|ret_key| TypeKey::same_definition(&ret_key, expected_val))
                })
            }
            TypeConstraint::Float { .. } => matches!(ret_model.kind, 0x0C | 0x0D | 0x11 | 0x15),
            TypeConstraint::Integer { width, .. } if *width == 1 => !matches!(
                ret_model.kind,
                0x01 | 0x0C | 0x0D | 0x0E | 0x12 | 0x14 | 0x1D
            ),
            TypeConstraint::ManagedReference { ty: Some(ty), .. }
                if ty.full_name() == "System.String" =>
            {
                matches!(ret_model.kind, 0x0E | 0x12 | 0x15 | 0x1C)
            }
            _ => true,
        }
    }

    fn forwarders(&self, caller: &MethodKey, trigger: &OutliningMember) -> Vec<OutliningCandidate> {
        if !self.model_matches || !trigger.is_method {
            return Vec::new();
        }
        let Some(caller_type) = self.caller_type(caller) else {
            return Vec::new();
        };
        let key = (caller_type, trigger.declaring_type, trigger.index);
        if let Some(cached) = lock(&self.forwarders_cache).get(&key).cloned() {
            return cached;
        }
        let Some(definition) = self.outlining_type_at_value(trigger.declaring_type) else {
            return Vec::new();
        };
        let mut result: Vec<OutliningCandidate> = Vec::new();
        for index in definition.methods.start..range_end(definition.methods) {
            if index != trigger.index {
                if let Some(candidate) = self.candidate(
                    caller,
                    &definition,
                    index,
                    None,
                    CandidateQuery {
                        forwarder: true,
                        ..CandidateQuery::default()
                    },
                ) {
                    result.push(candidate);
                }
            }
        }
        lock(&self.forwarders_cache).insert(key, result.clone());
        result
    }

    fn public_wrappers(
        &self,
        caller: &MethodKey,
        trigger: &OutliningMember,
    ) -> Vec<OutliningCandidate> {
        if !self.model_matches || !trigger.is_method {
            return Vec::new();
        }
        let Some(caller_type) = self.caller_type(caller) else {
            return Vec::new();
        };
        let Some(owner) = self.outlining_type_at_value(trigger.declaring_type) else {
            return Vec::new();
        };
        let Some(invoked) = self.fact_method(trigger.index) else {
            return Vec::new();
        };
        let key = (
            caller_type,
            format!("wrappers:{}", trigger.identity()),
            String::new(),
        );
        if let Some(cached) = lock(&self.candidates_cache).get(&key).cloned() {
            return cached;
        }

        let arity = invoked.parameters.count
            + if invoked.is_static == Some(true) {
                0
            } else {
                1
            };
        let invoked_returns_void = self.returns_void(&invoked);
        let plain: Option<String> = trigger
            .name
            .strip_prefix("Internal_")
            .map(|rest| rest.to_string());
        let mut trigger_targets: Option<HashSet<u64>> = None;
        if self.session_arc().is_some() {
            if let Some(model) = self.model_ref() {
                if trigger.index >= 0 && (trigger.index as usize) < model.methods.len() {
                    if let Some(trigger_records) = self.records.get(&(
                        trim_dll(&owner.assembly_name).to_string(),
                        model.methods[trigger.index as usize].token,
                    )) {
                        if !trigger_records.is_empty() {
                            trigger_targets = Some(
                                trigger_records
                                    .iter()
                                    .map(|record| record.address)
                                    .collect(),
                            );
                        }
                    }
                }
            }
        }

        let same_namespace_types =
            self.types_in_assembly_namespace(&owner.assembly_name, &owner.namespace);
        let mut result: Vec<(OutliningCandidate, bool, bool)> = Vec::new();
        for definition in &same_namespace_types {
            let same_owner = definition.index == owner.index;
            for index in definition.methods.start..range_end(definition.methods) {
                if index == trigger.index {
                    continue;
                }
                let Some(fact) = self.fact_method(index) else {
                    continue;
                };
                if fact.parameters.count + if fact.is_static == Some(true) { 0 } else { 1 } != arity
                {
                    continue;
                }
                if !same_owner && fact.is_static != Some(true) {
                    continue;
                }
                if self.returns_void(&fact) != invoked_returns_void {
                    continue;
                }
                if !invoked_returns_void
                    && !self.metadata_return_types_compatible(
                        invoked.return_type_index,
                        fact.return_type_index,
                    )
                {
                    continue;
                }

                // 跨类型的静态公开包装（如 NetworkWriterExtensions.WriteUInt(this NetworkWriter, uint)）
                // 形参列表必须至少包含一个与被调方法接收者（实例方法）或任一形参（静态方法）大类兼容的形参，
                // 避免把同命名空间内完全无关的静态工具方法（如 SortingLayer / GL / LightmapSettings）纳入候选。
                if !same_owner
                    && !self.cross_type_wrapper_parameters_compatible(&owner, &invoked, &fact)
                {
                    continue;
                }

                let Some(candidate) = self.candidate(
                    caller,
                    definition,
                    index,
                    None,
                    CandidateQuery {
                        wrapper: true,
                        ..CandidateQuery::default()
                    },
                ) else {
                    continue;
                };

                let is_plain_internal_alias =
                    same_owner && plain.as_ref().is_some_and(|plain| fact.name == *plain);
                let mut direct_touch = false;
                if !is_plain_internal_alias {
                    if let Some(targets) = &trigger_targets {
                        if !self.wrapper_may_call_trigger(&candidate, targets, &mut direct_touch) {
                            continue;
                        }
                    }
                }
                result.push((
                    candidate,
                    same_owner,
                    direct_touch || is_plain_internal_alias,
                ));
            }
        }

        result.sort_by(|left, right| {
            right
                .2
                .cmp(&left.2)
                .then_with(|| right.1.cmp(&left.1))
                .then_with(|| left.0.code_bytes.cmp(&right.0.code_bytes))
                .then_with(|| left.0.member.index.cmp(&right.0.member.index))
        });
        let ordered: Vec<OutliningCandidate> = result
            .into_iter()
            .map(|(candidate, _, _)| candidate)
            .collect();
        lock(&self.candidates_cache).insert(key, ordered.clone());
        ordered
    }

    fn constructor_has_parameters(&self, candidate: &OutliningCandidate) -> bool {
        self.fact_method(candidate.member.index)
            .is_some_and(|fact| fact.parameters.count > 0)
    }

    fn body(&self, candidate: &OutliningCandidate) -> Option<SemanticMethod> {
        let record = lock(&self.by_address).get(&candidate.address).cloned()?;
        let (lifted, _) = self.lift(&record);
        let body = lifted?;

        // 提升出的体要与元数据签名一致（静态性、形参个数），否则写回的调用对不上声明。
        let declared = self
            .fact_method(candidate.member.index)
            .map_or(-1, |fact| fact.parameters.count);
        let lifted_parameter_count = body
            .parameters
            .iter()
            .filter(|parameter| matches!(&parameter.kind, SemanticExpressionKind::Parameter { index, .. } if *index >= 0))
            .count() as i32;
        if body.is_static == candidate.is_static && lifted_parameter_count == declared {
            Some(body)
        } else {
            None
        }
    }

    fn lifted_body(&self, address: u64) -> Option<SemanticMethod> {
        lock(&self.bodies).entries.get(&address).cloned().flatten()
    }

    fn member_body(&self, member: &OutliningMember) -> Option<SemanticMethod> {
        if !member.is_method || !self.model_matches {
            return None;
        }
        let model = self.model_ref()?;
        if member.index < 0 || member.index as usize >= model.methods.len() {
            return None;
        }
        let owner = self.outlining_type_at_value(member.declaring_type)?;
        let token = model.methods[member.index as usize].token;
        let record = self.select_record(&owner, token, None)?;
        self.lift(&record).0
    }

    fn structured_body(&self, candidate: &OutliningCandidate) -> Option<Arc<StructuredStatement>> {
        CalleeTemplateResolver::structured_body(self, candidate).map(Arc::new)
    }

    fn pure_reads(&self, invocation: &SemanticExpression) -> Option<Vec<OutliningMember>> {
        // Rust trait 面收的是通用表达式；C# 形参类型本身即 Call。非 Call 返回 None。
        let SemanticExpressionKind::Call {
            method: Some(method),
            ..
        } = &invocation.kind
        else {
            return None;
        };
        let touched = self.resolve_method(method)?;

        if let Some(cached) = lock(&self.pure_cache).get(&touched.index).cloned() {
            return cached;
        }

        // 判据是被调方法自己的机器码：叶子读取器（只有读与寄存器运算）。只以 this 为基址时，
        // 读到的范围保守地取声明类型链上的全部字段；否则当作读任何地方。
        let mut result: Option<Vec<OutliningMember>> = None;
        if let Some(session) = self.session_arc() {
            if self.model_matches {
                if let Some(owner) = self.outlining_type_at_value(touched.declaring_type) {
                    if let Some(model) = self.model_ref() {
                        if touched.index >= 0
                            && (touched.index as usize) < model.methods.len()
                            && model.methods[touched.index as usize].generic_container_index < 0
                        {
                            if let Some(record) = self.select_record(
                                &owner,
                                model.methods[touched.index as usize].token,
                                None,
                            ) {
                                if let Some((receiver_only, reads)) =
                                    session.is_leaf_reader(record.address)
                                {
                                    result = Some(if receiver_only {
                                        self.fields_read(owner.index, &reads)
                                    } else {
                                        vec![Self::everywhere()]
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }

        lock(&self.pure_cache).insert(touched.index, result.clone());
        if trace_level() >= 2 {
            let footprint = match &result {
                Some(members) => members
                    .iter()
                    .map(|member| member.name.to_string())
                    .collect::<Vec<_>>()
                    .join(","),
                None => "否".to_string(),
            };
            eprintln!("[outline] pure read {}: {}", method, footprint);
        }
        result
    }
}
