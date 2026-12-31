//! Port of `Khymics.Decompiler/Semantics/SemanticJumpTables.cs`.
//!
//! switch 的尾巴是带证据地址的 `br`：登记在表里才有 case 去向。
//! NOTE(port): C# 的 `ReferenceEquals(found, table)` 用登记键（`branch_address`）
//! 相等近似——Rust 的 `JumpTableRegistry::try_get` 返回克隆，没有对象身份。

use indexmap::IndexSet;
use khymics_core::ir::{SemanticBlock, SemanticStatement, SemanticStatementKind};
use khymics_frontend::disasm::arm64_jump_table_resolver::JumpTableRegistry;

pub struct SemanticJumpTables;

impl SemanticJumpTables {
    /// 最后一条不是带登记的间接分支时返回空表（不是 null）；登记了但有目标不在
    /// `blocks` 里返回 `None`——调用方按「没有表」处理，CFG 的边由证据决定。
    pub fn targets(
        block: &SemanticBlock,
        registry: Option<&JumpTableRegistry>,
        blocks: &IndexSet<i32>,
    ) -> Option<Vec<i32>> {
        let last = block.statements.last()?;
        if !matches!(last.kind, SemanticStatementKind::IndirectBranch { .. }) {
            return Some(Vec::new());
        }
        let branch = last;
        let registry = registry?;
        let targets = Self::registered(branch, registry)?;
        if targets.iter().all(|target| blocks.contains(target)) {
            Some(targets)
        } else {
            None
        }
    }

    /// 这条间接分支登记的全部 case 目标（不论在不在界内）；没登记返回 `None`。
    pub fn registered(
        branch: &SemanticStatement,
        registry: &JumpTableRegistry,
    ) -> Option<Vec<i32>> {
        let mut found: Option<u64> = None;
        let mut found_targets: Vec<i32> = Vec::new();
        for item in branch.evidence.items() {
            let Some(address) = item.address_start else {
                continue;
            };
            let Some(table) = registry.try_get(address) else {
                continue;
            };
            if found.is_some_and(|known| known != table.branch_address) {
                return None;
            }
            found = Some(table.branch_address);
            let mut targets: Vec<i32> = table.cases.iter().map(|(_, target)| target.0).collect();
            if table.sparse_label.is_some() {
                targets.push(table.default.0);
            }
            found_targets = targets;
        }
        found.map(|_| {
            let mut result: Vec<i32> = Vec::new();
            for target in found_targets {
                if !result.contains(&target) {
                    result.push(target);
                }
            }
            result
        })
    }
}
