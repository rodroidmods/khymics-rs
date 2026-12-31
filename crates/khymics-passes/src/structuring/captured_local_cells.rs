//! Port of `Khymics.Decompiler/Structuring/CapturedLocalCells.cs` (101 lines):
//! 嵌套 lambda 块图结构化期间，体里被写的外层局部（捕获）当内存单元。
//!
//! `decode` 里 C# 对 StructuredBody 的那一臂现经核心 IR 的
//! `SemanticExpressionMap` lambda 面（map_lambda 穿过结构化体）落地，与 C#
//! 注释「嵌套 lambda 的直线体、块图、结构化体都进去」一致。
//! NOTE(port): `encode` 的 C# 返回同一引用（无外层写时原样返回 `graph`）；
//! Rust 侧 `SemanticMethod` 按值返回，无写时返回 `graph.clone()` 的等价方法。

use std::collections::HashSet;
use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};
use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticLocalRenumbering,
    SemanticMethod, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::{FieldKey, TypeKey};

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;

/// C# `CapturedLocalCells`（internal static）。
pub struct CapturedLocalCells;

impl CapturedLocalCells {
    fn cell_type() -> TypeKey {
        TypeKey::new("<captured>", "", "<captured>")
    }

    /// 块图里直接赋过值的外层局部换成单元，返回单元名 → 原局部。
    /// 单元连同更里层 lambda 的直线体与块图一起换（同一个变量各层看到的是同一个单元）。
    /// C# `Encode(graph, enclosingBuckets, out cells)`。
    pub fn encode(
        graph: &SemanticMethod,
        enclosing_buckets: &IndexSet<i32>,
    ) -> (SemanticMethod, IndexMap<String, SemanticExpression>) {
        let mut written: IndexMap<i32, SemanticExpression> = IndexMap::new();
        for statement in graph
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
        {
            Self::collect_writes(statement, &mut written);
        }

        let mut foreign: IndexMap<String, SemanticExpression> = IndexMap::new();
        for (id, local) in written.iter() {
            if enclosing_buckets.contains(&SemanticLocalRenumbering::bucket(*id)) {
                foreign.insert(Self::name(*id), local.clone());
            }
        }
        let cells = foreign;
        if cells.is_empty() {
            return (graph.clone(), cells);
        }

        let ids: HashSet<i32> = cells
            .values()
            .filter_map(|local| match &local.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            })
            .collect();
        let encoded = SemanticExpressionMap::map_method(graph, &|expression| {
            if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                && ids.contains(id)
            {
                Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Field {
                        key: FieldKey::new(Self::cell_type(), Self::name(*id)),
                        receiver: None,
                        is_static: true,
                    },
                    ty: expression.ty.clone(),
                    evidence: expression.evidence.clone(),
                })
            } else {
                expression
            }
        });

        (encoded, cells)
    }

    /// 结构化体里的单元换回原局部；嵌套 lambda 的直线体、块图、结构化体都进去。
    /// C# `Decode(body, cells)`。
    pub fn decode(
        body: &StructuredStatement,
        cells: &IndexMap<String, SemanticExpression>,
    ) -> StructuredStatement {
        if cells.is_empty() {
            return body.clone();
        }

        let back = |expression: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Field {
                key,
                receiver: None,
                is_static: true,
            } = &expression.kind
                && key.declaring_type == Self::cell_type()
                && let Some(local) = cells.get(&*key.name)
            {
                return Arc::new(local.clone());
            }

            expression
        };
        StructuredExpressionMap::map_block(
            body,
            &back,
            None::<&fn(&khymics_core::ir::SemanticStatement) -> khymics_core::ir::SemanticStatement>,
        )
    }

    fn name(id: i32) -> String {
        format!("<{id}>")
    }

    /// 这条语句直接赋值的局部。按引用 / out 实参、sret、取地址、更里层 lambda 体里的写不在此列：拷贝合并与 web 拆分本来就钉住
    /// 这些局部，未读赋值删除只删直接赋值。
    fn collect_writes(
        statement: &khymics_core::ir::SemanticStatement,
        written: &mut IndexMap<i32, SemanticExpression>,
    ) {
        if let SemanticStatementKind::Assign { target, .. } = &statement.kind
            && let Some(local) = Self::written_local(target.as_ref())
            && let SemanticExpressionKind::Local { id, .. } = &local.kind
        {
            written.entry(*id).or_insert_with(|| local.clone());
        }
    }

    /// 赋值写到的局部：局部本身，或值类型局部的字段（`sum.z = …` 写的也是 sum 这个变量；引用类型的字段写的是堆上的对象，不算）。
    /// g2 Extensions.GetSum 的 `ForEach(v => sum += v)` 拆成三条分量写，以前 sum 不当单元，体里往后没人读 sum.z，
    /// 那条写被当成未读赋值删掉，只剩 x、y 两条（错码）。
    fn written_local(target: &SemanticExpression) -> Option<SemanticExpression> {
        match &target.kind {
            SemanticExpressionKind::Local { .. } => Some(target.clone()),
            SemanticExpressionKind::Field {
                receiver: Some(receiver),
                is_static: false,
                ..
            } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => {
                Self::written_local(receiver.as_ref())
            }
            _ => None,
        }
    }
}
