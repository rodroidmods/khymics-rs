//! Port of `Khymics.Decompiler/Structuring/StructuredIntegerBitsPass.cs` (28 lines):
//! 结构化收尾时算一次位（`IntegerBitsFolding`）：代入之后才连到一起的掩码与窄值、移位（`t = x & m; y = t << 8` 在语义层是两句，
//! 以及到这里还没被别的趟认走的位域指令——按手册写成移位与掩码之后，大部分掩码都是空操作。
//!
//! NOTE(port): C# 普查来自 `StructuredComponentwiseVectorPass.Count(body)`
//! （`StructuredComponentwiseVectorPass.cs:127-430`，该趟尚未移植）；本文件按原式
//! 逐字移植其中对本趟有影响的 Writes/Values 普查面为本地 `StructuredComponentwiseVectorPass::count`（P3-11 回接真实 Census）
//! （整颗赋值、值类型字段写按其根计两次、for/foreach/using/catch 定义、
//! ref/out 实参、值类型接收者实例调用、`pre_inc`/`post_inc` 等、
//! lambda 捕获均按原文计数）。C# 普查的 `Parameters`/`ReadBeforeDefinition`/
//! `SettledAtDefinition`/`HasHeapMutation`/`WrittenFieldNames` 本趟不读，
//! Order 段（定义先后）不影响 Writes/Values，故此处省略（待
//! `StructuredComponentwiseVectorPass` 落地后换回其 `Count`）。

use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{SemanticExpression, SemanticExpressionKind, SemanticStatement};

use crate::semantics::arm64_bitfield_semantics::Arm64BitfieldSemantics;
use crate::semantics::integer_bits_folding::IntegerBitsFolding;

use super::structured_ast::StructuredStatement;
use super::structured_componentwise_vector_pass::StructuredComponentwiseVectorPass;
use super::structured_expression_map::StructuredExpressionMap;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredIntegerBitsPass : IStructuredResugaringPass`。
pub struct StructuredIntegerBitsPass;

impl Default for StructuredIntegerBitsPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredIntegerBitsPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredIntegerBitsPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        // 只写过一次的局部（ref / out 实参、值类型接收者上的调用都按两次算）按那次写的值的类型判高位。
        let census = StructuredComponentwiseVectorPass::count(&body);
        let definitions: IndexMap<i32, Arc<SemanticExpression>> = census
            .values
            .iter()
            .filter(|(id, _)| census.writes.get(*id).copied().unwrap_or(0) == 1)
            .map(|(id, value)| (*id, value.clone()))
            .collect();
        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        let result = StructuredExpressionMap::map(
            &body,
            &|expression: Arc<SemanticExpression>| {
                let target = if matches!(&expression.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "arm64.ubfx" | "arm64.sbfx" | "arm64.ubfiz" | "arm64.sbfiz" | "arm64.bfi" | "arm64.bfxil"))
                    && let Some(lowered) = Arm64BitfieldSemantics::lower(&expression)
                {
                    lowered
                } else {
                    expression
                };
                IntegerBitsFolding::rewrite_with(&target, Some(&definitions))
            },
            none,
        );
        Box::new(result)
    }
}

// NOTE(port): Census 面已回接真实 `StructuredComponentwiseVectorPass::count`（P3-11）。
