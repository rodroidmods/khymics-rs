//! Port of `Khymics.Decompiler/Structuring/StructuredLocalNumbering.cs` (46 lines):
//! 新局部的编号与原局部同段分配。

use std::collections::HashMap;

use khymics_core::ir::{SemanticExpressionKind, SemanticLocalRenumbering};

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;

/// 新局部的编号与原局部同段：lambda 块图的局部各占一段编号（`SemanticLocalRenumbering::bucket`），作用域归一化只声明
/// 自己段里的局部；新编号落到段外就没人给它安排声明。段满了不分配（那个局部不拆）。
pub struct StructuredLocalNumbering {
    top: HashMap<i32, i32>,
}

impl StructuredLocalNumbering {
    /// C# 主构造：按编号段分组求每段已有最大局部编号。
    pub fn new(body: &StructuredStatement) -> Self {
        let mut top: HashMap<i32, i32> = HashMap::new();
        for expression in StructuredExpressionWalk::all(body) {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                let bucket = SemanticLocalRenumbering::bucket(*id);
                let entry = top.entry(bucket).or_insert(*id);
                if *id > *entry {
                    *entry = *id;
                }
            }
        }
        Self { top }
    }

    pub fn allocate(&mut self, original: i32) -> Option<i32> {
        let bucket = SemanticLocalRenumbering::bucket(original);
        let limit = if bucket == 0 {
            SemanticLocalRenumbering::NESTED_BASE
        } else {
            bucket
                .wrapping_add(1)
                .wrapping_mul(SemanticLocalRenumbering::RANGE_SIZE)
        };
        let value = self
            .top
            .get(&bucket)
            .copied()
            .unwrap_or_else(|| bucket.wrapping_mul(SemanticLocalRenumbering::RANGE_SIZE))
            .wrapping_add(1);
        if value >= limit {
            return None;
        }

        self.top.insert(bucket, value);
        Some(value)
    }

    /// 在外层方法所在的 0 号编号段内分配下一个不冲突的局部编号，避免被嵌套 lambda 的高段编号（`>= NestedBase`）带偏导致冲突或漏声明。
    pub fn next_outer_id(existing_ids: impl IntoIterator<Item = i32>) -> i32 {
        let mut max = 0;
        for id in existing_ids {
            if SemanticLocalRenumbering::bucket(id) == 0 && id > max {
                max = id;
            }
        }

        max + 1
    }
}
