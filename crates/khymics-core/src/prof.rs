//! Env-gated (`KHYMICS_PROF=1`) lightweight counters used to locate hot paths.
//! Disabled: one relaxed atomic load per call site.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

static STATE: AtomicU64 = AtomicU64::new(0);

#[inline]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var("KHYMICS_PROF").ok().as_deref() == Some("1");
            STATE.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

pub struct Counter {
    pub name: &'static str,
    nanos: AtomicU64,
    calls: AtomicU64,
}

impl Counter {
    pub const fn new(name: &'static str) -> Self {
        Self {
            name,
            nanos: AtomicU64::new(0),
            calls: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn time<T>(&self, f: impl FnOnce() -> T) -> T {
        if !enabled() {
            return f();
        }
        let start = Instant::now();
        let result = f();
        self.nanos
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
        result
    }

    #[inline]
    pub fn count(&self) {
        if enabled() {
            self.calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[inline]
    pub fn add_nanos(&self, nanos: u64) {
        if enabled() {
            self.nanos.fetch_add(nanos, Ordering::Relaxed);
            self.calls.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn report(&self) {
        let calls = self.calls.load(Ordering::Relaxed);
        if calls == 0 {
            return;
        }
        let nanos = self.nanos.load(Ordering::Relaxed);
        eprintln!(
            "[prof {:>30}] {:>9.1} ms {:>10} calls",
            self.name,
            nanos as f64 / 1e6,
            calls
        );
    }
}

pub fn report_activity() {
    crate::model::activity::report_activity_totals();
}

pub fn report(counters: &[&Counter]) {
    if !enabled() {
        return;
    }
    for counter in counters {
        counter.report();
    }
}

pub static CORE_COUNTERS: &[&Counter] = &[
    &crate::ir::semantic_expression_walk::C_ALL_STATEMENT,
    &crate::ir::semantic_expression_walk::C_ALL,
    &crate::ir::semantic_expression_walk::C_CHILDREN,
    &crate::ir::semantic_expression_walk::C_ROOTS,
    &crate::ir::semantic_expression_walk::C_FOR_EACH_STATEMENT,
    &crate::ir::semantic_expression_map::C_MAP_CORE,
    &crate::ir::semantic_expression_map::C_MAP_STATEMENT,
    &crate::ir::semantic_expression_map::C_MAP_METHOD,
    &crate::evidence::C_EV_EMPTY,
    &crate::evidence::C_EV_NEW,
    &crate::evidence::C_EV_UNION,
    &crate::evidence::C_EV_ADD,
    &crate::ir::semantic_invariant_verifier::C_VERIFY,
];
