//! Port of `Khymics.Decompiler/Benchmarking/BenchmarkReportWriter.cs`
//! (95 lines): render the layered benchmark + cutover decision as the
//! Markdown report, byte-for-byte the same lines (full-width colons,
//! table shape, `## 门禁失败` / `## 净提升` sections, `- 无` empty markers).
//!
//! NOTE(port): C# `StringBuilder.AppendLine` emits `Environment.NewLine`
//! (`\r\n` on Windows); this port joins with `\n`, like the rest of the Rust
//! ports. `{value:P2}` (invariant) is `format!("{:.2} %", value * 100.0)` —
//! both round half-to-even on the exact binary value, and the invariant
//! percent pattern carries a space before `%` (e.g. `12.50 %`), reproduced
//! verbatim by [`percent`].

use std::path::Path;

use crate::verification::verification_models::{CutoverDecision, LayeredBenchmarkResult};

/// C# `public static class BenchmarkReportWriter`.
pub struct BenchmarkReportWriter;

impl BenchmarkReportWriter {
    /// C# `Render(LayeredBenchmarkResult benchmark, CutoverDecision decision)`.
    pub fn render(benchmark: &LayeredBenchmarkResult, decision: &CutoverDecision) -> String {
        let mut text = String::new();
        text.push_str("# C# IL2CPP 分层基准\n");
        text.push('\n');
        text.push_str(&format!("- schema：`{}`\n", benchmark.schema));
        text.push_str(&format!(
            "- 冻结语料指纹：`{}`\n",
            benchmark.corpus_fingerprint
        ));
        text.push_str(&format!("- 输入指纹：`{}`\n", benchmark.input_fingerprint));
        text.push_str(&format!("- 输出指纹：`{}`\n", benchmark.output_fingerprint));
        text.push_str(&format!("- 逐方法身份数：{}\n", benchmark.methods.len()));
        text.push_str(&format!(
            "- 切换结论：{}\n",
            if decision.accepted {
                "通过"
            } else {
                "拒绝"
            }
        ));
        text.push('\n');
        text.push_str("| 游戏 | 覆盖率 | 指令记账 | Opaque | CFG 边 | 调用召回 | 字符串召回 | 语法 | 结构编译 | 确定性 |\n");
        text.push_str("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        // C# iterates Coverage.Keys.Order(Ordinal); BTreeMap keys are already ordinal-ordered.
        for game in benchmark.coverage.keys() {
            let coverage = &benchmark.coverage[game];
            let arm = benchmark.arm.get(game);
            let recall = benchmark.recall.get(game);
            let emission = benchmark.emission.get(game);
            text.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
                game,
                percent(coverage.ratio()),
                percent(arm.map(|m| m.accounting_ratio()).unwrap_or(0.0)),
                percent(arm.map(|m| m.opaque_ratio()).unwrap_or(0.0)),
                percent(arm.map(|m| m.edge_coverage_ratio()).unwrap_or(0.0)),
                percent(recall.map(|m| m.call_recall).unwrap_or(0.0)),
                percent(recall.map(|m| m.string_recall).unwrap_or(0.0)),
                percent(emission.map(|m| m.syntax_clean_ratio()).unwrap_or(0.0)),
                percent(emission.map(|m| m.roslyn_clean_ratio()).unwrap_or(0.0)),
                percent(emission.map(|m| m.determinism_ratio()).unwrap_or(0.0)),
            ));
        }

        text.push('\n');
        text.push_str("## 门禁失败\n");
        text.push('\n');
        if decision.failures.is_empty() {
            text.push_str("- 无\n");
        } else {
            for failure in &decision.failures {
                text.push_str("- ");
                text.push_str(failure);
                text.push('\n');
            }
        }

        text.push('\n');
        text.push_str("## 净提升\n");
        text.push('\n');
        if decision.improvements.is_empty() {
            text.push_str("- 无\n");
        } else {
            for improvement in &decision.improvements {
                text.push_str("- ");
                text.push_str(improvement);
                text.push('\n');
            }
        }

        text
    }

    /// C# `Write(string path, LayeredBenchmarkResult benchmark,
    /// CutoverDecision decision)`: create the parent directory, write the
    /// rendered report as UTF-8 without BOM.
    pub fn write(
        path: &Path,
        benchmark: &LayeredBenchmarkResult,
        decision: &CutoverDecision,
    ) -> Result<(), String> {
        let full_path: std::path::PathBuf = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map_err(|e| e.to_string())?
                .join(path)
        };
        if let Some(directory) = full_path.parent() {
            std::fs::create_dir_all(directory).map_err(|e| e.to_string())?;
        }
        std::fs::write(&full_path, Self::render(benchmark, decision)).map_err(|e| e.to_string())
    }
}

/// C# `Percent(double value) => value.ToString("P2", CultureInfo.InvariantCulture)`:
/// the invariant percent pattern is `n.n %` (with a space before `%`).
fn percent(value: f64) -> String {
    format!("{:.2} %", value * 100.0)
}
