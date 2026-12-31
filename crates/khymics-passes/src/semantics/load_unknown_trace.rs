//! Port of `Khymics.Decompiler/Semantics/LoadUnknownTrace.cs`.

/// 诊断（默认关，`<c>IL2CPP_TRACE_LOADUNKNOWN=1</c>`）：`<c>load.unknown</c>` 这个名字是在**哪个折叠 pass**
/// 里被造出来的。放成函数是为了在不动语句结构的前提下替换字面量（字面量可能嵌在参数表里）。
pub struct LoadUnknownTrace;

impl LoadUnknownTrace {
    /// 标签模式：把生产点写进名字本身，于是**存活到发射**的那些残差自己带着来源标签，
    /// 直接在产物里 grep 就能看出是哪个生产点漏出来的。
    pub fn name_with_site(site: &str, name: &str) -> String {
        if is_enabled() {
            format!("{name}:{site}")
        } else {
            name.to_string()
        }
    }

    pub fn name(site: &str) -> String {
        if is_enabled() {
            eprintln!("[loadunknown] site={site}");
        }
        "load.unknown".to_string()
    }
}

fn is_enabled() -> bool {
    crate::cached_env!("IL2CPP_TRACE_LOADUNKNOWN") == Some("1")
}
