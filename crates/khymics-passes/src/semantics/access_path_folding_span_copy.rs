//! Port of `Khymics.Decompiler/Semantics/AccessPaths/AccessPathFolding.SpanCopy.cs`.
//!
//! `SemanticDefinitions::structurally_equal`（foundation，已落地）按 C# 签名引用。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk, SemanticMethod,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use super::access_path_facts::AccessPathFacts;
use super::access_path_folding::AccessPathFolding;
use super::access_path_resolver::AccessPathResolver;
use super::linear_address::AddressEvaluator;

/// 单值 `str q`（compound 单值形式）一次写的字节数。
const QUAD_WIDTH: i32 = 16;

impl AccessPathFolding {
    /// 值类型逐段拷贝：`str q, [dst + off(f)]` 写的是 `src.f` 起的 16 字节，dst 与 src 同类型、同偏移。
    pub(crate) fn try_field_span_copy(
        statement: &SemanticStatement,
        method: &SemanticMethod,
        facts: &AccessPathFacts,
        evaluator: &mut AddressEvaluator,
        resolver: &mut AccessPathResolver,
    ) -> Option<Vec<SemanticStatement>> {
        let SemanticStatementKind::StoreIntrinsic {
            name,
            arguments,
            access_width,
            ..
        } = &statement.kind
        else {
            return None;
        };
        if name.as_ref() != "store.compound" {
            return None;
        }
        let mut offset: i64 = 0;
        match arguments.len() {
            2 => {}
            3 => {
                let off = AccessPathFacts::try_integer(&arguments[2])?;
                if AccessPathFacts::try_integer(&arguments[1]).is_some() {
                    return None;
                }
                offset = off;
            }
            _ => return None,
        }
        let mut value = Arc::new(arguments[0].clone());
        if let SemanticExpressionKind::Local { id, .. } = &value.kind
            && let Some(carried) = facts.single_definition(*id)
        {
            value = carried;
        }
        let copy_width = if *access_width > 0 {
            *access_width
        } else {
            QUAD_WIDTH
        };
        let SemanticExpressionKind::Field {
            key: source_field,
            receiver: Some(source),
            ..
        } = &value.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id: source_id, .. } = &source.kind else {
            return None;
        };
        let TypeConstraint::ManagedValue {
            ty: struct_type, ..
        } = &source.ty
        else {
            return None;
        };
        if !Self::is_read_only_source(method, facts, *source_id) {
            return None;
        }
        let base_expr = Arc::new(arguments[1].clone());
        let (address, _) = evaluator.evaluate_with_displacement(&base_expr, offset);
        let address = address?;
        let destination_expr = resolver.resolve(&address, &value.ty, &statement.evidence)?;
        let SemanticExpressionKind::Field {
            key: destination_field,
            receiver: Some(destination),
            ..
        } = &destination_expr.kind
        else {
            return None;
        };
        // `SemanticDefinitions::structurally_equal`（foundation）。
        if super::semantic_definitions::SemanticDefinitions::structurally_equal(destination, source)
        {
            return None;
        }
        if destination_field.name != source_field.name
            || !super::access_path_facts::same_type(
                Some(&destination_field.declaring_type),
                Some(&source_field.declaring_type),
            )
        {
            return None;
        }
        let start = resolver.offset_of_name(struct_type, &source_field.name)?;
        let fields = resolver.fields_in_span(struct_type, start, copy_width)?;
        Some(
            fields
                .iter()
                .map(|field| SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key: field.key.clone(),
                                receiver: Some(destination.clone()),
                                is_static: false,
                            },
                            ty: field.ty.clone(),
                            evidence: statement.evidence.clone(),
                        }),
                        value: Arc::new(SemanticExpression {
                            kind: SemanticExpressionKind::Field {
                                key: field.key.clone(),
                                receiver: Some(source.clone()),
                                is_static: false,
                            },
                            ty: field.ty.clone(),
                            evidence: statement.evidence.clone(),
                        }),
                    },
                    evidence: statement.evidence.clone(),
                })
                .collect(),
        )
    }

    /// 局部只写一次，且每次出现要么是那次定义，要么是字段读的接收者。
    pub(crate) fn is_read_only_source(
        method: &SemanticMethod,
        facts: &AccessPathFacts,
        local: i32,
    ) -> bool {
        if facts.assign_count(local) != 1 {
            return false;
        }
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind {
                    if !matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && SemanticExpressionWalk::all(Some(target))
                            .iter()
                            .any(|item| {
                                matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                            })
                    {
                        return false;
                    }
                    // 整颗值拷出去（dst = src）只是读，不改 src。
                    if let SemanticExpressionKind::Local { id, .. } = &value.kind
                        && *id == local
                    {
                        continue;
                    }
                    if !Self::only_field_receiver(value, local) {
                        return false;
                    }
                    continue;
                }
                if SemanticExpressionWalk::roots(statement)
                    .iter()
                    .any(|root| !Self::only_field_receiver(root, local))
                {
                    return false;
                }
            }
        }
        true
    }

    pub(crate) fn only_field_receiver(expression: &Arc<SemanticExpression>, local: i32) -> bool {
        let all = SemanticExpressionWalk::all(Some(expression));
        let mut receivers: HashSet<usize> = HashSet::new();
        for item in &all {
            if let SemanticExpressionKind::Field {
                receiver: Some(receiver),
                ..
            } = &item.kind
                && let SemanticExpressionKind::Local { id, .. } = &receiver.kind
                && *id == local
            {
                receivers.insert(Arc::as_ptr(receiver) as usize);
            }
        }
        all.iter().all(|item| {
            !matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                || receivers.contains(&(Arc::as_ptr(item) as usize))
        })
    }
}
