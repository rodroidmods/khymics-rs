//! Port of `Khymics.Decompiler/Semantics/UnknownCallCensus.cs`.
//!
//! 全镜像范围内没认出名字的直接调用目标的普查。stripped 的 libil2cpp.so 里 `il2cpp_codegen_*` 一类 helper
//! 没有符号，每个方法各自猜形状认不完；但同一个目标地址会被成百上千个调用点调到——按地址汇总调用点的
//! 证据，一个地址定一次名，整个镜像生效。
//!
//! NOTE(port): C# 用 `ConcurrentDictionary`；Rust 用 `Mutex<IndexMap<…>>`（普查表只在导出期写、
//! 结束时读一次，单进程串行语义等价）。`Current` 用进程级 `OnceLock<Mutex<…>>` 桥接 C# 的静态属性。

use std::sync::{Arc, Mutex, OnceLock};

use indexmap::{IndexMap, IndexSet};
use khymics_core::evidence::EvidenceSet;

pub struct UnknownCallCensusEntry {
    inner: Mutex<UnknownCallCensusEntryInner>,
}

#[derive(Default)]
struct UnknownCallCensusEntryInner {
    sites: i32,
    residual: i32,
    result_used: i32,
    callers: IndexSet<String>,
    residual_callers: IndexSet<String>,
    arities: IndexMap<i32, i32>,
}

impl UnknownCallCensusEntry {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(UnknownCallCensusEntryInner::default()),
        }
    }

    pub fn sites(&self) -> i32 {
        self.inner.lock().expect("census lock").sites
    }

    pub fn residual(&self) -> i32 {
        self.inner.lock().expect("census lock").residual
    }

    pub fn result_used(&self) -> i32 {
        self.inner.lock().expect("census lock").result_used
    }

    pub fn callers(&self) -> Vec<String> {
        self.inner
            .lock()
            .expect("census lock")
            .callers
            .iter()
            .cloned()
            .collect()
    }

    pub fn residual_callers(&self) -> Vec<String> {
        self.inner
            .lock()
            .expect("census lock")
            .residual_callers
            .iter()
            .cloned()
            .collect()
    }

    pub fn arities(&self) -> Vec<(i32, i32)> {
        self.inner
            .lock()
            .expect("census lock")
            .arities
            .iter()
            .map(|(key, value)| (*key, *value))
            .collect()
    }

    pub(crate) fn record(&self, caller: &str, arity: i32, result_used: bool) {
        let mut inner = self.inner.lock().expect("census lock");
        inner.sites += 1;
        if result_used {
            inner.result_used += 1;
        }
        inner.callers.insert(caller.to_string());
        *inner.arities.entry(arity).or_insert(0) += 1;
    }

    pub(crate) fn record_residual(&self, caller: &str) {
        let mut inner = self.inner.lock().expect("census lock");
        inner.residual += 1;
        inner.residual_callers.insert(caller.to_string());
    }
}

impl Default for UnknownCallCensusEntry {
    fn default() -> Self {
        Self::new()
    }
}

pub struct UnknownCallCensus {
    entries: Mutex<IndexMap<u64, Arc<UnknownCallCensusEntry>>>,
    sites: Mutex<IndexMap<u64, (u64, String)>>,
}

static CURRENT: OnceLock<Mutex<Option<Arc<UnknownCallCensus>>>> = OnceLock::new();

impl UnknownCallCensus {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(IndexMap::new()),
            sites: Mutex::new(IndexMap::new()),
        }
    }

    /// 当前进程里正在导出的镜像的普查表；单方法反编译时为 null，不记。
    pub fn current() -> Option<Arc<UnknownCallCensus>> {
        CURRENT
            .get_or_init(|| Mutex::new(None))
            .lock()
            .expect("census lock")
            .clone()
    }

    pub fn set_current(current: Option<Arc<UnknownCallCensus>>) {
        *CURRENT
            .get_or_init(|| Mutex::new(None))
            .lock()
            .expect("census lock") = current;
    }

    /// 全部条目的快照（地址、条目）。
    pub fn entries(&self) -> Vec<(u64, Arc<UnknownCallCensusEntry>)> {
        self.entries
            .lock()
            .expect("census lock")
            .iter()
            .map(|(address, entry)| (*address, entry.clone()))
            .collect()
    }

    pub fn entry_count(&self) -> usize {
        self.entries.lock().expect("census lock").len()
    }

    fn entry_for(&self, target: u64) -> Arc<UnknownCallCensusEntry> {
        self.entries
            .lock()
            .expect("census lock")
            .entry(target)
            .or_insert_with(|| Arc::new(UnknownCallCensusEntry::new()))
            .clone()
    }

    /// `site_addresses`：调用指令地址；产物里残留的 intrinsic 凭它对回目标地址。
    pub fn record(
        &self,
        target: u64,
        caller: &str,
        arity: i32,
        result_used: bool,
        site_addresses: &[u64],
    ) {
        self.entry_for(target).record(caller, arity, result_used);
        let mut sites = self.sites.lock().expect("census lock");
        for site in site_addresses {
            sites
                .entry(*site)
                .or_insert_with(|| (target, caller.to_string()));
        }
    }

    /// 产物里仍以占位调用形式留下的一处 `call.unknown`。
    pub fn record_residual(&self, evidence: &EvidenceSet) {
        for address in Self::site_addresses(evidence) {
            let site = self
                .sites
                .lock()
                .expect("census lock")
                .get(&address)
                .cloned();
            if let Some((target, caller)) = site {
                self.entry_for(target).record_residual(&caller);
                return;
            }
        }
    }

    pub fn site_addresses(evidence: &EvidenceSet) -> Vec<u64> {
        let mut result: Vec<u64> = Vec::new();
        for item in evidence.items() {
            if let Some(address) = item.address_start
                && !result.contains(&address)
            {
                result.push(address);
            }
        }
        result
    }

    /// 按残留数、再按调用点数降序的一份文本报告。
    pub fn render(&self) -> String {
        self.render_with(80)
    }

    pub fn render_with(&self, top: usize) -> String {
        let entries = self.entries();
        let total_sites: i32 = entries.iter().map(|(_, entry)| entry.sites()).sum();
        let total_residual: i32 = entries.iter().map(|(_, entry)| entry.residual()).sum();
        let mut lines = vec![format!(
            "未识别的直接调用目标：{} 个地址，{} 个调用点，产物残留 {} 处",
            entries.len(),
            total_sites,
            total_residual
        )];

        let mut sorted: Vec<&(u64, Arc<UnknownCallCensusEntry>)> = entries.iter().collect();
        sorted.sort_by(|left, right| {
            right
                .1
                .residual()
                .cmp(&left.1.residual())
                .then_with(|| right.1.sites().cmp(&left.1.sites()))
        });
        for (address, entry) in sorted.into_iter().take(top) {
            let mut arities: Vec<(i32, i32)> = entry.arities();
            arities.sort_by(|left, right| right.1.cmp(&left.1));
            let arities_text = arities
                .iter()
                .map(|(arity, count)| format!("{}×{}", arity, count))
                .collect::<Vec<_>>()
                .join(",");
            lines.push(format!(
                "0x{:X}  残留 {}（{} 方法）  调用点 {}  方法 {}  结果被读 {}  实参个数 {}",
                address,
                entry.residual(),
                entry.residual_callers().len(),
                entry.sites(),
                entry.callers().len(),
                entry.result_used(),
                arities_text
            ));
        }

        lines.join("\n")
    }
}

impl Default for UnknownCallCensus {
    fn default() -> Self {
        Self::new()
    }
}
