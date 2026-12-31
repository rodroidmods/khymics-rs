//! Port of `Khymics.Decompiler/Structuring/PassHits.cs` (39 lines):
//! `IL2CPP_TRACE_PASSHITS=1`：进程结束时打出每一趟 resugaring 真正改动过多少个
//! 方法（按打印出来的文本比），用来找从不起作用的趟。
//!
//! NOTE(port): C# 静态构造里 `AppDomain.CurrentDomain.ProcessExit` 的打印钩子在
//! Rust std 无等价面；等价面为公开的 `dump()`（钩子本体逐字移植），须由装配点在
//! 进程退出前调用。同样，C# `pass.GetType().Name` 在 Rust 的 trait 对象
//! `Arc<dyn IStructuredResugaringPass>` 上没有反射等价面，故 `note` 的第一参落为
//! 显式 `pass_name: &str`（装配点传入具体趟的类型名，与 C# `GetType().Name` 等价）。
//! NOTE(port): `Emit.CSharpTypeRenderer.RenderName(TypeConstraint) -> String` 在
//! Rust 侧尚未落地（Emit 波次未移植）；此处 exact-signature 本地桩
//! `csharp_type_render_name` 暂用 `semantics::semantic_dump::type_name`，Emit 落地
//! 后换为 `CSharpTypeRenderer::render_name`。指纹只在同一进程内做前后相等比较，
//! 桩的文本差异不影响命中判定（仅要求「类型变了 → 文本变」）。

use std::sync::{Mutex, OnceLock};

use indexmap::IndexMap;
use khymics_core::ir::TypeConstraint;

use super::structured_ast::StructuredStatement;
use super::structured_dump::StructuredDump;
use super::structured_expression_walk::StructuredExpressionWalk;

/// C# `PassHits`（internal static）。
pub struct PassHits;

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::cached_env!("IL2CPP_TRACE_PASSHITS") == Some("1"))
}

fn hits() -> &'static Mutex<IndexMap<String, i32>> {
    static HITS: OnceLock<Mutex<IndexMap<String, i32>>> = OnceLock::new();
    HITS.get_or_init(|| Mutex::new(IndexMap::new()))
}

impl PassHits {
    /// C# `Note(IStructuredResugaringPass pass, Block before, Block after)`；
    /// `pass` 落为等价面 `pass_name: &str`（见文件头 NOTE）。
    pub fn note(pass_name: &str, before: &StructuredStatement, after: &StructuredStatement) {
        if enabled() && Self::fingerprint(before) != Self::fingerprint(after) {
            let mut hits = hits()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *hits.entry(pass_name.to_string()).or_insert(0) += 1;
        }
    }

    /// C# ProcessExit 钩子本体：按命中次数降序把每趟的命中数打到 stderr。
    /// NOTE(port): 钩子注册无 std 等价面，装配点须在进程退出前调用本函数（见文件头）。
    pub fn dump() {
        if !enabled() {
            return;
        }
        let mut entries: Vec<(String, i32)> = hits()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(|(name, count)| (name.clone(), *count))
            .collect();
        entries.sort_by(|left, right| right.1.cmp(&left.1));
        for (name, count) in entries.iter() {
            eprintln!("[pass-hit] {name} {count}");
        }
    }

    /// C# `Fingerprint`：结构文本加上每个表达式写出来的 C# 类型：只改类型的趟
    /// （局部重定型、枚举定型、ref / out 方向）在纯结构文本上看不出变化，不带
    /// 类型比会把它们记成零命中。
    fn fingerprint(body: &StructuredStatement) -> String {
        format!(
            "{}\n{}",
            StructuredDump::render(body),
            StructuredExpressionWalk::all(body)
                .iter()
                .map(|node| Self::csharp_type_render_name(&node.ty))
                .collect::<Vec<_>>()
                .join(",")
        )
    }

    /// NOTE(port): `Emit.CSharpTypeRenderer::render_name(ty: &TypeConstraint) -> String`
    /// 的 exact-signature 桩（Emit 波次落地后替换，见文件头）。
    fn csharp_type_render_name(ty: &TypeConstraint) -> String {
        crate::semantics::semantic_dump::type_name(ty)
    }
}
