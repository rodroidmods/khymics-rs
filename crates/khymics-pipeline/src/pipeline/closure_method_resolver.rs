//! Port of `Khymics.Decompiler/Pipeline/ClosureMethodResolver.cs`。
//!
//! 按 usage 名找回闭包方法并分析出语义 IR。会话构造完管道之后再 `attach`，
//! 避免构造期循环依赖。
//!
//! NOTE(port): C# 直接持有具体的 `NativeDecompilerSession` 并调用其
//! `Methods` / `Adapters.EnclosingTypeOfMethodAt` / `AnalyzeSemantic` /
//! `AnalyzeNativeFunction` / `AnalyzeNativeFloatLanes` / `ActiveCancellation`。
//! Rust 侧收口为 [`NativeDecompilerSessionSeam`] trait（并行波次的
//! `NativeDecompilerSession` 实现本 trait 后以 `Arc<dyn ...>` 注入）。
//! C# 的分型 catch 列表映射到 `PipelineError`：取消直接上抛语义在
//! `IClosureMethodResolver` 的 `Option` 面上无处安放，按未命中且不毒缓存
//! 处理；`InvalidOperationException` 视为「递归降低中、事实尚未物化」的
//! 可重试失败（闭包面），原生函数面的确定性失败集含它、照样负缓存
//! （与 C# 两处 catch 列表的字面差异一致）。

use rustc_hash::{FxHashMap as HashMap, FxHashSet as HashSet};
use std::sync::{Arc, Mutex};

thread_local! {
    /// C# 的 `_hosts` 栈与 `_analyzing` 防重入集是单线程解析器上的实例字段；并行 worker
    /// 共用一个解析器，共享栈会让 `current_host()` 读到别的 worker 的宿主（泛型闭包按宿主
    /// 实例挑错那一份），共享防重入集会把别的 worker 正在解析的同一个闭包当成递归（拿不到
    /// 体），输出随调度变。按线程记。
    static HOSTS: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
    static ANALYZING: std::cell::RefCell<HashSet<u64>> =
        std::cell::RefCell::new(HashSet::default());
}

use khymics_core::ir::{SemanticMethod, TypeConstraint};
use khymics_core::model::{CancellationToken, TypeKey};
use khymics_frontend::metadata::fact_db_virtual_dispatch_resolver::try_parse_usage_name;
use khymics_passes::semantics::compiler_generated_names::{ClosureNameMatcher, CompilerGeneratedNames};
use khymics_passes::semantics::display_class_lambda_folding::DisplayClassLambdaFolding;
use khymics_passes::semantics::semantic_dump::SemanticDump;
use khymics_passes::semantics::semantic_resolvers::IClosureMethodResolver;

use crate::benchmarking::script_method_catalog::ScriptMethodRecord;

use super::pipeline_contracts::PipelineResult;

/// NOTE(port): `NativeDecompilerSession` 的缝面（见文件头）。
/// `methods` 对应 C# `session.Methods`（`ScriptMethodRecord` 序列）；
/// `enclosing_type_of_method_at` 对应 `session.Adapters.EnclosingTypeOfMethodAt`；
/// 三个 `analyze_*` 对应会话的同名内部分析入口，均可返回 `None`（查不到）；
/// `active_cancellation` 对应 `session.ActiveCancellation`。
pub trait NativeDecompilerSessionSeam: Send + Sync {
    fn methods_shared(&self) -> Arc<[ScriptMethodRecord]>;
    fn enclosing_type_of_method_at(&self, address: u64) -> Option<TypeKey>;
    fn analyze_semantic(
        &self,
        address: u64,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>>;
    fn analyze_native_function(
        &self,
        address: u64,
        return_type: Option<&TypeConstraint>,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>>;
    fn analyze_native_float_lanes(
        &self,
        address: u64,
        lane_count: i32,
        cancellation_token: &CancellationToken,
    ) -> PipelineResult<Option<SemanticMethod>>;
    fn active_cancellation(&self) -> CancellationToken;
}

/// C# `internal sealed class ClosureMethodResolver : IClosureMethodResolver`。
pub struct ClosureMethodResolver {
    session: Mutex<Option<Arc<dyn NativeDecompilerSessionSeam>>>,
    catalog: Mutex<Option<Arc<ClosureCatalog>>>,
    cache: Mutex<HashMap<String, Option<SemanticMethod>>>,
    natives: Mutex<HashMap<(u64, String), Option<SemanticMethod>>>,
}

/// Precomputed name index over the session's script method catalog. The fuzzy
/// closure lookup used to clone the whole catalog and re-normalize every record
/// name on each scan; the index is built once per catalog snapshot.
struct ClosureCatalog {
    records: Arc<[ScriptMethodRecord]>,
    normalized: Vec<String>,
    exact_index: HashMap<String, Vec<usize>>,
    definition_index: HashMap<String, Vec<usize>>,
}

impl ClosureCatalog {
    fn new(records: Arc<[ScriptMethodRecord]>) -> Self {
        let mut normalized = Vec::with_capacity(records.len());
        let mut exact_index: HashMap<String, Vec<usize>> = HashMap::default();
        let mut definition_index: HashMap<String, Vec<usize>> = HashMap::default();
        for (index, record) in records.iter().enumerate() {
            let name = CompilerGeneratedNames::normalize(&record.name);
            let definition = CompilerGeneratedNames::normalize(&without_instantiation(&record.name));
            exact_index.entry(name.clone()).or_default().push(index);
            definition_index.entry(definition.clone()).or_default().push(index);
            normalized.push(name);
        }
        Self {
            records,
            normalized,
            exact_index,
            definition_index,
        }
    }

    fn exact_matches(&self, key: &str) -> Vec<ScriptMethodRecord> {
        self.exact_index
            .get(key)
            .map(|indices| indices.iter().map(|index| self.records[*index].clone()).collect())
            .unwrap_or_default()
    }

    fn definition_matches(&self, key: &str) -> Vec<ScriptMethodRecord> {
        self.definition_index
            .get(key)
            .map(|indices| indices.iter().map(|index| self.records[*index].clone()).collect())
            .unwrap_or_default()
    }

    fn fuzzy_matches(&self, matcher: &ClosureNameMatcher) -> Vec<ScriptMethodRecord> {
        self.records
            .iter()
            .enumerate()
            .filter(|(index, record)| matcher.matches(&record.name, &self.normalized[*index]))
            .map(|(_, record)| record.clone())
            .collect()
    }
}

impl Default for ClosureMethodResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl ClosureMethodResolver {
    pub fn new() -> Self {
        Self {
            session: Mutex::new(None),
            catalog: Mutex::new(None),
            cache: Mutex::new(HashMap::default()),
            natives: Mutex::new(HashMap::default()),
        }
    }

    pub fn cache_stats(&self) -> (usize, usize) {
        (
            self.cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            self.natives
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
        )
    }

    pub fn with_session(session: Arc<dyn NativeDecompilerSessionSeam>) -> Self {
        let resolver = Self::new();
        resolver.attach(session);
        resolver
    }

    /// 会话构造完管道之后再挂上，避免构造期循环依赖。
    pub fn attach(&self, session: Arc<dyn NativeDecompilerSessionSeam>) {
        *self
            .session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(session);
    }

    fn session(&self) -> Option<Arc<dyn NativeDecompilerSessionSeam>> {
        self.session
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn catalog(&self, session: &Arc<dyn NativeDecompilerSessionSeam>) -> Arc<ClosureCatalog> {
        let records = session.methods_shared();
        if let Some(cached) = self
            .catalog
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .filter(|catalog| Arc::ptr_eq(&catalog.records, &records))
        {
            return cached.clone();
        }
        let built = Arc::new(ClosureCatalog::new(records));
        *self
            .catalog
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(built.clone());
        built
    }

    pub fn enter_host(&self, script_name: &str) {
        HOSTS.with(|hosts| hosts.borrow_mut().push(script_name.to_string()));
    }

    pub fn exit_host(&self) {
        HOSTS.with(|hosts| {
            hosts.borrow_mut().pop();
        });
    }

    fn current_host(&self) -> Option<String> {
        HOSTS.with(|hosts| hosts.borrow().last().cloned())
    }

    fn is_analyzing(&self, address: u64) -> bool {
        ANALYZING.with(|set| set.borrow().contains(&address))
    }

    fn mark_analyzing(&self, address: u64) {
        ANALYZING.with(|set| {
            set.borrow_mut().insert(address);
        });
    }

    fn unmark_analyzing(&self, address: u64) {
        ANALYZING.with(|set| {
            set.borrow_mut().remove(&address);
        });
    }

    fn resolve_native_impl(
        &self,
        address: u64,
        lane_count: Option<i32>,
        return_type: Option<&TypeConstraint>,
    ) -> Option<SemanticMethod> {
        let session = self.session()?;
        let (key, failure_context): ((u64, String), String) = match lane_count {
            Some(lanes) => {
                if !(2..=4).contains(&lanes) {
                    return None;
                }
                (
                    (address, format!("lanes:{lanes}")),
                    format!("原生多浮点函数 0x{address:X} ({lanes} lanes)"),
                )
            }
            None => (
                (
                    address,
                    return_type
                        .map(|ty| SemanticDump::type_name(ty))
                        .unwrap_or_default(),
                ),
                format!("原生函数 0x{address:X}"),
            ),
        };
        if let Some(cached) = self
            .natives
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&key)
        {
            return cached.clone();
        }

        if self.is_analyzing(address) {
            return None;
        }
        self.mark_analyzing(address);
        let result = match lane_count {
            Some(lanes) => {
                session.analyze_native_float_lanes(address, lanes, &session.active_cancellation())
            }
            None => session.analyze_native_function(
                address,
                return_type,
                &session.active_cancellation(),
            ),
        };
        self.unmark_analyzing(address);
        match result {
            Ok(semantic) => {
                self.natives
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .insert(key, semantic.clone());
                semantic
            }
            Err(error) if error.is_cancelled() => None,
            Err(error) => {
                let (type_name, message) = error.type_and_message();
                trace(&format!(
                    "{failure_context} 分析失败：{type_name}: {message}"
                ));
                self.natives
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .insert(key, None);
                None
            }
        }
    }

    /// script 名里的泛型实参段，按出现顺序连起来：跟在标识符字符后面的 `<…>`（括号配平）。
    /// 编译器名里打头的 `<Name>`（`.<ReturnSelf>d__2`、`$$<M>b__0`）前面不是标识符字符，不算。
    pub fn instantiation(script_name: &str) -> String {
        let mut out = String::new();
        for (start, end) in instantiation_spans(script_name) {
            out.push_str(&script_name[start..end]);
        }
        out
    }

    /// 候选里 usage 那个泛型方法（`definition`，见 `generic_definition`）的几份实例：
    /// 去掉实例段后同一个全名、至少两份时，实例段与宿主相同的那一个的下标；
    /// 不止一个或没有就是 `None`。按名字的模糊匹配还会带进同类型里别的闭包，先按定义筛掉。
    pub fn same_instance(names: &[String], definition: &str, instance: &str) -> Option<usize> {
        // 转储里的 script 名可能是规整过的（`__c__DisplayClass43_1`），usage 还是原样（`<>c__DisplayClass43_1`）。
        let definition = CompilerGeneratedNames::normalize(definition);
        let instances: Vec<usize> = names
            .iter()
            .enumerate()
            .filter(|(_, name)| {
                CompilerGeneratedNames::normalize(&simple_key(&without_instantiation(name)))
                    == definition
            })
            .map(|(index, _)| index)
            .collect();
        if instances.len() == 1 {
            return instances.first().copied();
        }

        if instances.len() < 2 {
            return None;
        }
        let distinct_names: Vec<String> = instances
            .iter()
            .map(|index| without_instantiation(&names[*index]))
            .collect();
        let mut unique_names: Vec<&str> = Vec::new();
        for name in &distinct_names {
            if !unique_names.contains(&name.as_str()) {
                unique_names.push(name.as_str());
            }
        }
        if unique_names.len() != 1 {
            return None;
        }

        let hits: Vec<usize> = instances
            .iter()
            .copied()
            .filter(|index| Self::instantiation(&names[*index]) == instance)
            .collect();
        if hits.len() == 1 {
            return hits.first().copied();
        }

        // 非泛型宿主里的泛型局部函数 / 闭包（例如 `void M() { void Local<T>() { ... } }`）：
        // 宿主没有类型实参，局部函数本身既有共享引用实例（`<object>`）也有完全共享实例（`<__Il2CppFullySharedGenericType>`）。
        // 优先取纯引用共享实例（无 FGS 盒装/memcpy 协议噪声），其次取唯一的非 FGS 实例。
        if instance.is_empty() {
            let object_shared: Vec<usize> = instances
                .iter()
                .copied()
                .filter(|index| is_pure_object_instantiation(&Self::instantiation(&names[*index])))
                .collect();
            if object_shared.len() == 1 {
                return object_shared.first().copied();
            }

            let non_fgs: Vec<usize> = instances
                .iter()
                .copied()
                .filter(|index| {
                    !Self::instantiation(&names[*index]).contains("__Il2CppFullySharedGenericType")
                })
                .collect();
            if non_fgs.len() == 1 {
                return non_fgs.first().copied();
            }
        }

        None
    }

    /// usage 里的泛型定义（`Outer.<>c__DisplayClass15_0`1` 与 `<M>b__0`0`）：去掉元数标记，
    /// 只留最内层类型名与方法名——状态机的 usage 不带中间那层嵌套类型
    /// （`Outer.<M>d__2`1`，script 名里是 `Outer.Inner.<M>d__2<object>`）。
    pub fn generic_definition(full_name: &str, method_name: &str) -> String {
        simple_key(&format!(
            "{}.$${}",
            strip_arity(full_name),
            strip_arity(method_name)
        ))
    }
}

impl IClosureMethodResolver for ClosureMethodResolver {
    fn resolve_closure(
        &self,
        metadata_method_usage: &str,
        enclosing_type: &TypeKey,
    ) -> Option<SemanticMethod> {
        let session = self.session()?;
        if metadata_method_usage.trim().is_empty() {
            return None;
        }

        // 同一个 usage 名（命名空间 + 编译器类型名）可能在几个外层类型里各有一个（Benchmark01.<Start>d__10 与
        // Benchmark01_UGUI.<Start>d__10）：缓存要连外层类型一起作键，否则后来的宿主会拿到别人的 MoveNext。
        let instance = self
            .current_host()
            .map(|host| Self::instantiation(&host))
            .unwrap_or_default();
        let cache_key = format!("{metadata_method_usage}|{enclosing_type}|{instance}");
        if let Some(cached) = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&cache_key)
        {
            return cached.clone();
        }

        let Some((_, full_name, method_name)) = try_parse_usage_name(metadata_method_usage) else {
            self.cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(cache_key, None);
            return None;
        };

        let type_name = match full_name.rfind('.') {
            Some(dot) => &full_name[dot + 1..],
            None => &full_name[..],
        }
        .to_string();
        let ordinal = CompilerGeneratedNames::closure_ordinal(&method_name);
        // 从状态机 / 显示类的 MoveNext 里解析闭包时，enclosing 是 d__ / <>c，
        // 真正的 b__ 在外层类型或 <>c 上。编译器类型名对不上就把 enclosing 拿掉。
        let mut enclosing: Option<String> = Some(enclosing_type.name.to_string());
        if DisplayClassLambdaFolding::is_state_machine_name(Some(&enclosing_type.name))
            || DisplayClassLambdaFolding::is_display_class_name(Some(&enclosing_type.name))
        {
            enclosing = None;
        }

        let catalog = self.catalog(&session);
        // usage 里的类型是全路径（`PlayerManager.<>c__DisplayClass25_0`），script 名就是 `全路径$$方法名`。
        // 先按整名精确对，别的类型里同号的显示类（`Foo.<>c__DisplayClass25_0$$<Bar>b__0`）就不会混进来；
        // 从状态机 MoveNext 里解析时 enclosing 被拿掉，只剩这一层能把它们分开。
        let exact = CompilerGeneratedNames::normalize(&format!("{full_name}.$${method_name}"));
        let mut matches: Vec<ScriptMethodRecord> = catalog.exact_matches(&exact);
        // 泛型闭包 / 泛型局部函数：usage 带着全路径与元数（`Outer.<>c__DisplayClass32_1`2::<M>b__1`），
        // script 名里是实参表（`Outer.<>c__DisplayClass32_1<T1, T2>$$<M>b__1`）。按「去掉元数与实参表后的整名」
        // 精确对，别的类型里同号显示类（`Other.<>c__DisplayClass32_1$$<Other>b__1`）不会混进来。
        if matches.len() != 1 {
            let full_definition = CompilerGeneratedNames::normalize(&format!(
                "{}.$${}",
                strip_arity(&full_name),
                strip_arity(&method_name)
            ));
            let definition_matches = catalog.definition_matches(&full_definition);
            if !definition_matches.is_empty() {
                matches = definition_matches;
            }
        }

        // 编译器类型嵌在宿主类型里：script 名是「宿主全名.编译器类型$$方法」，先按这个整名对。
        if matches.is_empty()
            && enclosing
                .as_ref()
                .map(|name| !name.is_empty())
                .unwrap_or(false)
        {
            let nested = CompilerGeneratedNames::normalize(&format!(
                "{}.{}.$${}",
                enclosing_full_name(enclosing_type),
                type_name,
                method_name
            ));
            let nested_matches = catalog.exact_matches(&nested);
            if nested_matches.len() == 1 {
                matches = nested_matches;
            }
        }

        if matches.is_empty() {
            let matcher = ClosureNameMatcher::new(
                &type_name,
                &method_name,
                &ordinal,
                enclosing.as_deref(),
            );
            matches = catalog.fuzzy_matches(&matcher);
        }

        if matches.is_empty() {
            let matcher = ClosureNameMatcher::new(&type_name, &method_name, &ordinal, None);
            matches = catalog.fuzzy_matches(&matcher);
        }

        // 只有方法表的转储里编译器类型的 script 名不带外层类型（`<SpawnEnemySoldier>d__13$$MoveNext`）：两个宿主各有一个同名状态机时
        // 名字分不开。metadata 里嵌套类型记着外层类型，按入口地址找回方法定义，留下声明类型嵌在这个宿主里的那个。
        if matches.len() > 1
            && enclosing
                .as_ref()
                .map(|name| !name.is_empty())
                .unwrap_or(false)
        {
            let hosted: Vec<ScriptMethodRecord> = matches
                .iter()
                .filter(|record| {
                    session
                        .enclosing_type_of_method_at(record.address)
                        .map(|outer| TypeKey::same_definition(&outer, enclosing_type))
                        .unwrap_or(false)
                })
                .cloned()
                .collect();
            if hosted.len() == 1 {
                matches = hosted;
            }
        }

        // 同一个闭包 / 状态机的几份泛型实例（`<ReturnSelf>d__2<object>` 与 `<…__Il2CppFullySharedGenericType>`）：
        // Roslyn 把方法级类型参数搬到编译器生成的类型上，宿主实例的实参就是它的实参，按宿主挑那一份。
        if matches.len() > 1 {
            let names: Vec<String> = matches.iter().map(|record| record.name.clone()).collect();
            if let Some(pick) = Self::same_instance(
                &names,
                &Self::generic_definition(&full_name, &method_name),
                &instance,
            ) {
                matches = vec![matches[pick].clone()];
            }
        }

        if matches.len() != 1 {
            let shown: Vec<String> = matches
                .iter()
                .take(6)
                .map(|record| record.name.clone())
                .collect();
            trace(&format!(
                "闭包 {metadata_method_usage} 匹配到 {} 个方法，不解析：{}；宿主实例 {instance}",
                matches.len(),
                shown.join(" | ")
            ));
            self.cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(cache_key, None);
            return None;
        }

        let address = matches[0].address;
        if self.is_analyzing(address) {
            // 正在分析中（递归）：这次给不出体，但不能把失败缓存住——外层分析完之后再问就能拿到。
            trace(&format!(
                "闭包 {metadata_method_usage} 正在分析中，暂不解析"
            ));
            return None;
        }

        self.mark_analyzing(address);
        let result = session.analyze_semantic(address, &session.active_cancellation());
        self.unmark_analyzing(address);
        match result {
            Ok(semantic) => {
                // A semantic pass may legitimately return null while its input is
                // still being materialized (for example when a nested state-machine
                // query re-enters the host method).  Do not turn that transient
                // result into a permanent negative cache entry: a later pass can
                // resolve the same closure after the host's facts are available.
                // Deterministic lookup failures above are still cached, but only a
                // successful semantic body is reusable here.
                if semantic.is_some() {
                    self.cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .insert(cache_key, semantic.clone());
                }
                semantic
            }
            Err(error) if error.is_cancelled() => None,
            Err(error) => {
                let (type_name, message) = error.type_and_message();
                if type_name == "InvalidOperationException" {
                    trace(&format!(
                        "闭包 {metadata_method_usage} 分析暂不可用：{message}"
                    ));
                    // InvalidOperationException is also used by recursive lowering
                    // while facts are still being materialized.  It is retryable and
                    // must not poison this session's closure cache.
                    None
                } else {
                    trace(&format!(
                        "闭包 {metadata_method_usage} 分析失败：{type_name}: {message}"
                    ));
                    // These failures are deterministic for this immutable session, so
                    // remember the negative result and avoid repeating an expensive
                    // semantic pass on every late closure stage.
                    self.cache
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .insert(cache_key, None);
                    None
                }
            }
        }
    }

    fn resolve_native_function(&self, address: u64) -> Option<SemanticMethod> {
        self.resolve_native_impl(address, None, None)
    }

    fn resolve_native_function_typed(
        &self,
        address: u64,
        return_type: Option<&TypeConstraint>,
    ) -> Option<SemanticMethod> {
        self.resolve_native_impl(address, None, return_type)
    }

    fn resolve_native_float_lanes(&self, address: u64, lane_count: i32) -> Option<SemanticMethod> {
        if self.session().is_none() || !(2..=4).contains(&lane_count) {
            return None;
        }
        self.resolve_native_impl(address, Some(lane_count), None)
    }
}

fn trace_enabled() -> bool {
    khymics_passes::cached_env!("IL2CPP_TRACE_CLOSURE") == Some("1")
}

fn trace(message: &str) {
    if trace_enabled() {
        eprintln!("[closure] {message}");
    }
}

fn strip_arity(text: &str) -> String {
    // Regex `\`\d+` -> "" 的手写等价（C# 用 Regex.Replace）。
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        if character == '`'
            && chars
                .peek()
                .map(|next| next.is_ascii_digit())
                .unwrap_or(false)
        {
            while chars
                .peek()
                .map(|next| next.is_ascii_digit())
                .unwrap_or(false)
            {
                chars.next();
            }
        } else {
            out.push(character);
        }
    }
    out
}

fn is_pure_object_instantiation(instantiation: &str) -> bool {
    if instantiation.len() < 3 || !instantiation.starts_with('<') || !instantiation.ends_with('>') {
        return false;
    }
    instantiation[1..instantiation.len() - 1]
        .split(',')
        .all(|part| part.trim() == "object")
}

fn simple_key(script_name: &str) -> String {
    let separator = script_name.find("$$");
    let (type_part, method_part) = match separator {
        Some(index) => (&script_name[..index], &script_name[index..]),
        None => (script_name, ""),
    };
    let simple_type = match type_part.rfind('.') {
        Some(dot) => &type_part[dot + 1..],
        None => type_part,
    };
    format!("{simple_type}{method_part}")
}

fn without_instantiation(script_name: &str) -> String {
    let mut builder = String::with_capacity(script_name.len());
    let mut next = 0;
    for (start, end) in instantiation_spans(script_name) {
        builder.push_str(&script_name[next..start]);
        next = end;
    }
    builder.push_str(&script_name[next..]);
    builder
}

fn instantiation_spans(script_name: &str) -> Vec<(usize, usize)> {
    let bytes = script_name.as_bytes();
    let mut spans = Vec::new();
    let mut index = 1;
    while index < bytes.len() {
        if bytes[index] != b'<'
            || !(bytes[index - 1].is_ascii_alphanumeric() || bytes[index - 1] == b'_')
        {
            index += 1;
            continue;
        }

        let mut depth: i32 = 0;
        let mut end = index;
        while end < bytes.len() {
            match bytes[end] {
                b'<' => depth += 1,
                b'>' => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                break;
            }
            end += 1;
        }
        if end >= bytes.len() {
            break;
        }

        spans.push((index, end + 1));
        index = end + 1;
    }
    spans
}

/// 宿主类型的全名（命名空间 + 名字，嵌套分隔符统一成点）。
fn enclosing_full_name(ty: &TypeKey) -> String {
    let name = ty.name.replace('+', ".").replace('/', ".");
    if ty.namespace.is_empty() {
        name
    } else {
        format!("{}.{}", ty.namespace, name)
    }
}

