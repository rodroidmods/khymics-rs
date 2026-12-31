//! Debug-only heap accounting: a counting global allocator (installed by the
//! CLI) plus per-method / per-pass live-byte deltas when `IL2CPP_TRACE_MEM=1`.
//!
//! The counters are relaxed atomics; when tracing is off the allocator only
//! pays one relaxed load + branch per allocation.

use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, Ordering};

pub static ENABLED: AtomicBool = AtomicBool::new(false);
pub static LIVE: AtomicIsize = AtomicIsize::new(0);
pub static PEAK: AtomicIsize = AtomicIsize::new(0);
pub static ALLOCS: AtomicU64 = AtomicU64::new(0);
pub static FREES: AtomicU64 = AtomicU64::new(0);
/// 诊断：按大小分桶的存活字节数（桶 = size.next_power_of_two().trailing_zeros()）。
pub static BUCKETS: [AtomicIsize; 32] = [const { AtomicIsize::new(0) }; 32];

#[inline]
fn bucket_of(size: usize) -> usize {
    if size <= 8 {
        0
    } else {
        (usize::BITS - (size - 1).leading_zeros()) as usize
    }
}

pub fn init_from_env() {
    if std::env::var("IL2CPP_TRACE_MEM").ok().as_deref() == Some("1") {
        ENABLED.store(true, Ordering::Relaxed);
    }
}

#[inline]
pub fn on_alloc(size: usize) {
    BUCKETS[bucket_of(size)].fetch_add(size as isize, Ordering::Relaxed);
    let live = LIVE.fetch_add(size as isize, Ordering::Relaxed) + size as isize;
    let mut peak = PEAK.load(Ordering::Relaxed);
    while live > peak {
        match PEAK.compare_exchange_weak(peak, live, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => break,
            Err(current) => peak = current,
        }
    }
    ALLOCS.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn on_dealloc(size: usize) {
    BUCKETS[bucket_of(size)].fetch_sub(size as isize, Ordering::Relaxed);
    LIVE.fetch_sub(size as isize, Ordering::Relaxed);
    FREES.fetch_add(1, Ordering::Relaxed);
}

#[inline]
pub fn on_realloc(old: usize, new: usize) {
    if new >= old {
        on_alloc(new - old);
    } else {
        on_dealloc(old - new);
    }
}

#[inline]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

#[inline]
pub fn live() -> isize {
    LIVE.load(Ordering::Relaxed)
}

#[inline]
pub fn allocs() -> u64 {
    ALLOCS.load(Ordering::Relaxed)
}

#[inline]
pub fn frees() -> u64 {
    FREES.load(Ordering::Relaxed)
}

#[inline]
pub fn peak() -> isize {
    PEAK.load(Ordering::Relaxed)
}

pub fn summary() -> String {
    let mut buckets = String::new();
    for (index, bucket) in BUCKETS.iter().enumerate() {
        let bytes = bucket.load(Ordering::Relaxed);
        if bytes.abs() > 1024 * 1024 {
            buckets.push_str(&format!(" 2^{}={}MB", index, bytes / 1_048_576));
        }
    }
    format!(
        "live={}MB peak={}MB allocs={} frees={} buckets:{}",
        live() / 1_048_576,
        peak() / 1_048_576,
        ALLOCS.load(Ordering::Relaxed),
        FREES.load(Ordering::Relaxed),
        buckets
    )
}
