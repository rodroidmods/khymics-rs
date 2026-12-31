//! Port of `Khymics.Decompiler/Structuring/UnreachableBlockCensus.cs` (80 lines):
//! 一个方法里「从普通入口不可达」的块按性质拆开数。
//!
//! NOTE(port): C# `[GeneratedRegex(@"基本块 B(\d+) ")]` 在本仓无 regex 依赖，
//! 以等价手写扫描承接（找 `基本块 B`、其后连续数字、再跟一个空格）。

use std::collections::HashSet;

use super::control_flow_graph::StructuredEdgeKind;
use super::structured_ast::{StructuredMethod, StructuringFallback};

/// C# `UnreachableBlockCensus` 记录。
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UnreachableBlockCensus {
    /// 只经异常边可达，已发出（结构化 try 覆盖到，或显式控制流布局全部补上）。
    pub emitted_landing: i32,
    /// 只经异常边可达，结构化结果里没有任何已覆盖的边碰到它——真丢。
    pub dropped_landing: i32,
    /// 带异常边的方法里，正常与异常边都到不了的死块。
    pub orphan_in_exception_method: i32,
    /// 间接分支没解析出跳转表的方法里，到不了的块。
    pub behind_unresolved_indirect: i32,
    /// 其余到不了的块（已解析跳转表留下的孤儿等）。
    pub other_dead: i32,
}

impl UnreachableBlockCensus {
    /// C# `ExceptionReachableNote`。
    const EXCEPTION_REACHABLE_NOTE: &'static str = "经 LSDA 异常边可达";

    /// C# `Total`。
    pub fn total(&self) -> i32 {
        self.emitted_landing
            + self.dropped_landing
            + self.orphan_in_exception_method
            + self.behind_unresolved_indirect
            + self.other_dead
    }

    /// C# `Of`。
    pub fn of(method: &StructuredMethod) -> Self {
        let mut landing: Vec<i32> = Vec::new();
        let mut dead: i32 = 0;
        for diagnostic in method.diagnostics.iter() {
            if diagnostic.code.as_ref() != "STR_CFG_UNREACHABLE"
                || Self::block_id(&diagnostic.message).is_none()
            {
                continue;
            }

            if diagnostic.message.contains(Self::EXCEPTION_REACHABLE_NOTE) {
                landing.push(Self::block_id(&diagnostic.message).expect("checked above"));
            } else {
                dead += 1;
            }
        }

        let mut dropped: i32 = 0;
        if method.fallback == StructuringFallback::Structured && !landing.is_empty() {
            let mut touched: HashSet<i32> = HashSet::new();
            if let Some(coverage) = &method.edge_coverage {
                for edge in coverage.covered_edges.iter() {
                    touched.insert(edge.source);
                    touched.insert(edge.target);
                }
            }

            dropped = landing.iter().filter(|id| !touched.contains(id)).count() as i32;
        }

        let indirect = method
            .diagnostics
            .iter()
            .any(|item| item.code.as_ref() == "STR_CFG_INDIRECT_UNRESOLVED");
        let exceptional = !landing.is_empty()
            || method.edge_coverage.as_ref().is_some_and(|coverage| {
                coverage
                    .source_edges
                    .iter()
                    .any(|edge| edge.kind == StructuredEdgeKind::Exception)
            });
        Self {
            emitted_landing: landing.len() as i32 - dropped,
            dropped_landing: dropped,
            orphan_in_exception_method: if !indirect && exceptional { dead } else { 0 },
            behind_unresolved_indirect: if indirect { dead } else { 0 },
            other_dead: if !indirect && !exceptional { dead } else { 0 },
        }
    }

    /// C# `[GeneratedRegex(@"基本块 B(\d+) ")] BlockId()` 的等价扫描。
    fn block_id(message: &str) -> Option<i32> {
        let start = message.find("基本块 B")? + "基本块 B".len();
        let rest = &message[start..];
        let digits_end = rest.find(|character: char| !character.is_ascii_digit())?;
        if digits_end == 0 || rest.as_bytes().get(digits_end) != Some(&b' ') {
            return None;
        }
        rest[..digits_end].parse::<i32>().ok()
    }
}
