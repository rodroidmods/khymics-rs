//! Process-wide activity tracking and the hang watchdog.
//!
//! Every method analysis running on a worker thread registers a slot with a
//! human-readable label (type::method + token). Long-running phases and passes
//! update the slot's phase/detail and bump its generation counter. A background
//! watchdog thread reports any slot that stops making progress for longer than
//! the threshold, so a deadlock / infinite loop is visible immediately instead
//! of looking like a slow export:
//!
//! ```text
//! [hang-watch] TRRunnerPawn::Update token=0x6000B34 addr=0x13EC9E8 — no progress
//! for 25s in phase 'semantic' (detail: outlinedCleanup) (method started 40s ago)
//! ```
//!
//! Environment:
//! - `KHYMICS_HANG_WATCH_SECS`  threshold in seconds (default 20; `0` disables).
//! - `KHYMICS_HANG_ABORT_SECS`  if > 0, abort the process once a slot has been
//!   stuck this long (useful for unattended batch runs).

use std::cell::RefCell;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use super::CancellationToken;

struct SlotInner {
    label: String,
    phase: &'static str,
    detail: String,
    generation: u64,
    started: Instant,
    updated: Instant,
    warned_generation: u64,
    warned_at: Option<Instant>,
}

struct Slot {
    inner: Mutex<SlotInner>,
}

static REGISTRY: OnceLock<Mutex<Vec<Arc<Slot>>>> = OnceLock::new();
static WATCHDOG: OnceLock<()> = OnceLock::new();

thread_local! {
    static CURRENT: RefCell<Option<Arc<Slot>>> = const { RefCell::new(None) };
}

fn registry() -> &'static Mutex<Vec<Arc<Slot>>> {
    REGISTRY.get_or_init(|| Mutex::new(Vec::new()))
}

fn env_secs(name: &str) -> Option<f64> {
    let raw = std::env::var(name).ok()?;
    raw.trim().parse::<f64>().ok()
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Starts the watchdog thread once (no-op when disabled).
pub fn ensure_watchdog_started() {
    WATCHDOG.get_or_init(|| {
        let watch_secs = env_secs("KHYMICS_HANG_WATCH_SECS").unwrap_or(20.0);
        if !(watch_secs > 0.0) || !watch_secs.is_finite() {
            return;
        }
        let abort_secs = env_secs("KHYMICS_HANG_ABORT_SECS").filter(|v| *v > 0.0 && v.is_finite());
        let watch = Duration::from_secs_f64(watch_secs);
        let abort = abort_secs.map(Duration::from_secs_f64);
        let _ = std::thread::Builder::new()
            .name("khymics-hang-watch".into())
            .spawn(move || watchdog_loop(watch, abort));
    });
}

fn watchdog_loop(watch: Duration, abort: Option<Duration>) {
    loop {
        std::thread::sleep(Duration::from_millis(500));
        let now = Instant::now();
        let slots: Vec<Arc<Slot>> = lock(registry()).clone();
        for slot in slots {
            let mut inner = lock(&slot.inner);
            let idle = now.saturating_duration_since(inner.updated);
            if idle < watch {
                continue;
            }
            let generation = inner.generation;
            let repeat_due = inner.warned_generation != generation
                || inner
                    .warned_at
                    .is_none_or(|at| now.saturating_duration_since(at) >= watch);
            if repeat_due {
                let detail = if inner.detail.is_empty() {
                    String::new()
                } else {
                    format!(" (detail: {})", inner.detail)
                };
                eprintln!(
                    "[hang-watch] {} — no progress for {:.0}s in phase '{}'{} (method started {:.0}s ago)",
                    inner.label,
                    idle.as_secs_f64(),
                    inner.phase,
                    detail,
                    now.saturating_duration_since(inner.started).as_secs_f64()
                );
                inner.warned_generation = generation;
                inner.warned_at = Some(now);
            }
            if let Some(limit) = abort
                && idle >= limit
            {
                let detail = if inner.detail.is_empty() {
                    String::new()
                } else {
                    format!(" (detail: {})", inner.detail)
                };
                eprintln!(
                    "[hang-watch] aborting process: {} stuck {:.0}s in phase '{}'{}",
                    inner.label,
                    idle.as_secs_f64(),
                    inner.phase,
                    detail
                );
                drop(inner);
                std::process::abort();
            }
        }
    }
}

/// Registers the current thread as working on `label`; the returned guard
/// unregisters on drop (including unwind).
pub fn begin_method(label: String) -> ActivityGuard {
    ensure_watchdog_started();
    let now = Instant::now();
    let slot = Arc::new(Slot {
        inner: Mutex::new(SlotInner {
            label,
            phase: "start",
            detail: String::new(),
            generation: 0,
            started: now,
            updated: now,
            warned_generation: u64::MAX,
            warned_at: None,
        }),
    });
    lock(registry()).push(slot.clone());
    let previous = CURRENT.with(|cell| cell.borrow_mut().replace(slot.clone()));
    // Nested begin_method on the same thread (should not happen in practice):
    // keep only the innermost slot registered.
    if let Some(previous) = previous {
        lock(registry()).retain(|entry| !Arc::ptr_eq(entry, &previous));
    }
    ActivityGuard { slot }
}

pub struct ActivityGuard {
    slot: Arc<Slot>,
}

impl Drop for ActivityGuard {
    fn drop(&mut self) {
        let slot = self.slot.clone();
        let _ = CURRENT.try_with(|cell| {
            let mut borrow = cell.borrow_mut();
            if borrow
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &slot))
            {
                *borrow = None;
            }
        });
        lock(registry()).retain(|entry| !Arc::ptr_eq(entry, &slot));
    }
}

/// Updates the current thread's phase/detail and bumps its progress counter.
/// Cheap no-op when no method is registered on this thread.
static ACTIVITY_TOTALS: OnceLock<Mutex<std::collections::HashMap<(String, String), (u64, u64)>>> =
    OnceLock::new();

pub fn report_activity_totals() {
    let Some(totals) = ACTIVITY_TOTALS.get() else {
        return;
    };
    let Ok(totals) = totals.lock() else {
        return;
    };
    let mut rows: Vec<((String, String), u64, u64)> = totals
        .iter()
        .map(|(key, (nanos, calls))| (key.clone(), *nanos, *calls))
        .collect();
    rows.sort_by_key(|(_, nanos, _)| std::cmp::Reverse(*nanos));
    for ((phase, detail), nanos, calls) in rows.iter().take(80) {
        eprintln!(
            "[activity-total {:>10} {:>28}] {:>9.1} ms {:>8} calls",
            phase,
            detail,
            *nanos as f64 / 1e6,
            calls
        );
    }
}

pub fn update(phase: &'static str, detail: &str) {
    CURRENT.with(|cell| {
        let borrow = cell.borrow();
        let Some(slot) = borrow.as_ref() else {
            return;
        };
        let mut inner = lock(&slot.inner);
        if crate::prof::enabled() {
            let now = Instant::now();
            let elapsed = now.saturating_duration_since(inner.updated).as_nanos() as u64;
            if !inner.phase.is_empty() && elapsed > 0 {
                let key = (inner.phase.to_string(), inner.detail.clone());
                if let Some(totals) = ACTIVITY_TOTALS
                    .get_or_init(|| Mutex::new(std::collections::HashMap::new()))
                    .lock()
                    .ok()
                    .as_mut()
                {
                    let entry = totals.entry(key).or_insert((0, 0));
                    entry.0 += elapsed;
                    entry.1 += 1;
                }
            }
            inner.updated = now;
        }
        inner.phase = phase;
        inner.detail.clear();
        inner.detail.push_str(detail);
        inner.generation = inner.generation.wrapping_add(1);
        inner.updated = Instant::now();
    });
}

/// Sets the phase with no detail (keeps the last detail? no — clears it).
pub fn enter_phase(phase: &'static str) {
    update(phase, "");
}

/// Sets the phase and records an address as detail without allocating when no
/// method is registered on this thread.
pub fn set_phase_at(phase: &'static str, address: u64) {
    CURRENT.with(|cell| {
        let borrow = cell.borrow();
        let Some(slot) = borrow.as_ref() else {
            return;
        };
        let mut inner = lock(&slot.inner);
        inner.phase = phase;
        inner.detail.clear();
        use std::fmt::Write as _;
        let _ = write!(inner.detail, "0x{address:X}");
        inner.generation = inner.generation.wrapping_add(1);
        inner.updated = Instant::now();
    });
}

/// Bumps progress without changing the visible phase/detail (used as a pure
/// liveness tick inside long loops).
pub fn tick() {
    CURRENT.with(|cell| {
        let borrow = cell.borrow();
        let Some(slot) = borrow.as_ref() else {
            return;
        };
        let mut inner = lock(&slot.inner);
        inner.generation = inner.generation.wrapping_add(1);
        inner.updated = Instant::now();
    });
}

thread_local! {
    static CANCELLATION: RefCell<Option<CancellationToken>> = const { RefCell::new(None) };
}

/// Installs `token` as the current thread's cancellation token until the guard
/// is dropped, restoring the previous one (C# `AsyncLocal<CancellationToken>`).
pub struct CancellationGuard {
    previous: Option<CancellationToken>,
}

impl Drop for CancellationGuard {
    fn drop(&mut self) {
        let previous = self.previous.take();
        let _ = CANCELLATION.try_with(|cell| {
            *cell.borrow_mut() = previous;
        });
    }
}

/// Enters a cancellation scope for the current thread.
pub fn enter_cancellation(token: CancellationToken) -> CancellationGuard {
    let previous = CANCELLATION.with(|cell| cell.borrow_mut().replace(token));
    CancellationGuard { previous }
}

/// Panics with `CancellationError` when the current thread's token has been
/// cancelled; the pipeline boundary turns that into `PipelineError::Cancelled`
/// so a method over its time budget stops instead of stalling the export.
pub fn check_cancelled() {
    let cancelled = CANCELLATION.with(|cell| {
        let borrow = cell.borrow();
        borrow
            .as_ref()
            .and_then(|token| token.throw_if_cancellation_requested().err())
    });
    if let Some(error) = cancelled {
        std::panic::panic_any(error);
    }
}
