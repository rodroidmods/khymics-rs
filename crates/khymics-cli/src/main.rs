//! `khymics` binary entry point (port of `Khymics.Decompiler.Cli/Program.cs`
//! `Main`): a thin shim that delegates to [`program::run`].
//!
//! `mod input_package_resolver` is the sibling port of
//! `Khymics.Decompiler.Cli/InputPackageResolver.cs` (C# class
//! `ResolvedGameInput`); it is declared here so `program` can resolve
//! one-shot container inputs (`.apk`/`.aab`/`.xapk`/`.apks`/`.zip`/游戏目录).

mod input_package_resolver;
mod pe_loader;
mod program;

/// mimalloc-backed global allocator with optional live-byte accounting
/// (`IL2CPP_TRACE_MEM=1`): one relaxed atomic load per allocation when off.
struct CountingAllocator;

unsafe impl std::alloc::GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let ptr = unsafe { mimalloc::MiMalloc.alloc(layout) };
        if khymics_pipeline::mem_trace::enabled() && !ptr.is_null() {
            khymics_pipeline::mem_trace::on_alloc(layout.size());
        }
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: std::alloc::Layout) -> *mut u8 {
        let ptr = unsafe { mimalloc::MiMalloc.alloc_zeroed(layout) };
        if khymics_pipeline::mem_trace::enabled() && !ptr.is_null() {
            khymics_pipeline::mem_trace::on_alloc(layout.size());
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        if khymics_pipeline::mem_trace::enabled() {
            khymics_pipeline::mem_trace::on_dealloc(layout.size());
        }
        unsafe { mimalloc::MiMalloc.dealloc(ptr, layout) };
    }

    unsafe fn realloc(
        &self,
        ptr: *mut u8,
        layout: std::alloc::Layout,
        new_size: usize,
    ) -> *mut u8 {
        let new_ptr = unsafe { mimalloc::MiMalloc.realloc(ptr, layout, new_size) };
        if khymics_pipeline::mem_trace::enabled() && !new_ptr.is_null() {
            khymics_pipeline::mem_trace::on_realloc(layout.size(), new_size);
        }
        new_ptr
    }
}

#[global_allocator]
static ALLOC: CountingAllocator = CountingAllocator;

fn main() {
    khymics_pipeline::mem_trace::init_from_env();
    khymics_core::model::activity::ensure_watchdog_started();
    // Run on a large-stack thread: semantic passes recurse over deeply nested
    // expressions/blocks and overflow the default main-thread stack (8 MiB
    // POSIX / 1 MiB Windows) on real game methods. The C# runtime grows its
    // thread stack on demand; mirror that here.
    let worker = match std::thread::Builder::new()
        .name("khymics-main".into())
        .stack_size(512 * 1024 * 1024)
        .spawn(program::run)
    {
        Ok(worker) => worker,
        Err(error) => {
            eprintln!("{error}");
            std::process::exit(1);
        }
    };
    match worker.join() {
        Ok(code) => {
            use std::io::Write as _;
            if khymics_pipeline::mem_trace::enabled() {
                eprintln!("[mem] exit {}", khymics_pipeline::mem_trace::summary());
            }
            khymics_pipeline::report_prof();
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            std::process::exit(code);
        }
        // Worker panicked outside `program::run`'s own catch (e.g. inside
        // clap parsing): mirror the C# `Main` catch — report once, exit 1 —
        // instead of `resume_unwind`, which would print a second panic
        // report on this thread and exit 101.
        Err(payload) => {
            use std::io::Write as _;
            if let Some(text) = payload.downcast_ref::<&str>() {
                eprintln!("{text}");
            } else if let Some(text) = payload.downcast_ref::<String>() {
                eprintln!("{text}");
            } else {
                eprintln!("Unexpected panic in worker thread.");
            }
            let _ = std::io::stdout().flush();
            let _ = std::io::stderr().flush();
            std::process::exit(1);
        }
    }
}
