//! Port of `Khymics.Decompiler/Pipeline/StageHits.cs`。
//!
//! `IL2CPP_TRACE_STAGEHITS=1`：进程结束时打出语义层每个阶段（`Trace` 点）跑过几个方法、
//! 真正改动过几个（按 `SemanticDump` 的文本比），用来找从不起作用的阶段。
//! 与结构化层的 `PassHits` 同一用途；每个阶段都要渲染整份 IR，只在专门的度量运行里开。
//!
//! NOTE(port): C# 在静态构造里挂 `AppDomain.CurrentDomain.ProcessExit` 钩子；
//! Rust 无等价进程退出钩子面，改为显式 [`StageHits::dump`]（由宿主在退出前调用，
//! 或用 `std::process::exit` 前的收尾代码调用）。计数表同为进程级静态。

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};

/// C# `internal static class StageHits`。
pub struct StageHits;

struct Counts {
    // (runs, hits)
    entries: BTreeMap<String, (i64, i64)>,
}

fn counts() -> &'static Mutex<Counts> {
    static COUNTS: OnceLock<Mutex<Counts>> = OnceLock::new();
    COUNTS.get_or_init(|| {
        Mutex::new(Counts {
            entries: BTreeMap::new(),
        })
    })
}

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| khymics_passes::cached_env!("IL2CPP_TRACE_STAGEHITS") == Some("1"))
}

impl StageHits {
    /// C# `Enabled`（`IL2CPP_TRACE_STAGEHITS == "1"`，类型初始化时读一次）。
    pub fn enabled() -> bool {
        enabled()
    }

    /// C# `Note(stage, changed)`。
    pub fn note(stage: &str, changed: bool) {
        let mut counts = counts()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let entry = counts.entries.entry(stage.to_string()).or_insert((0, 0));
        entry.0 += 1;
        if changed {
            entry.1 += 1;
        }
    }

    /// C# ProcessExit 钩子体的显式面：按 Hits 升序打印到 stderr。
    pub fn dump() {
        if !enabled() {
            return;
        }
        let mut rows: Vec<(String, (i64, i64))> = counts()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entries
            .iter()
            .map(|(name, value)| (name.clone(), *value))
            .collect();
        rows.sort_by_key(|(_, value)| value.1);
        for (name, (runs, hits)) in rows {
            eprintln!("[stage-hit] {name} {hits} {runs}");
        }
    }

    /// 当前计数快照（按阶段名序，供测试 / 宿主自取；C# 无此面，属 NOTE(port) 增补）。
    pub fn snapshot() -> Vec<(String, i64, i64)> {
        counts()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entries
            .iter()
            .map(|(name, (runs, hits))| (name.clone(), *runs, *hits))
            .collect()
    }
}
