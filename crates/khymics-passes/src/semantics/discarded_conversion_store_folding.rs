//! Port of `Khymics.Decompiler/Semantics/DiscardedConversionStoreFolding.cs`.

use std::sync::Arc;

use indexmap::IndexMap;

use khymics_core::ir::{
    ManagedArrayType, SemanticBlock, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionMap, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};
use khymics_core::model::TypeKey;

/// C# `DiscardedConversionStoreFoldingResult`（`SemanticMethod Method, int Folded`）。
pub struct DiscardedConversionStoreFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

/// 值类型数组初始化里，下一次 `op_Implicit(常量)` 常常排在上一次元素存储之前，
/// 结果没人读，存储却还拿着第一次构造出来的那颗值。紧挨着的数组元素赋值改用这次转换。
pub struct DiscardedConversionStoreFolding;

impl DiscardedConversionStoreFolding {
    pub fn apply(method: SemanticMethod) -> DiscardedConversionStoreFoldingResult {
        let (working, retyped_folded) = retype_new_array_locals(method);
        let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
        let mut folded = retyped_folded;
        for block in &working.blocks {
            let mut statements: Vec<SemanticStatement> = block.statements.to_vec();
            let mut changed = false;
            let mut index = 0usize;
            while index < statements.len() {
                let is_conversion = matches!(&statements[index].kind,
                    SemanticStatementKind::Expression { value }
                    if is_discarded_conversion(value));
                if !is_conversion {
                    index += 1;
                    continue;
                }
                let call = match &statements[index].kind {
                    SemanticStatementKind::Expression { value } => value.clone(),
                    _ => unreachable!(),
                };
                let mut store = index + 1;
                while store < statements.len() && is_discarded_length_query(&statements[store]) {
                    store += 1;
                }
                let rewrites = store < statements.len()
                    && matches!(&statements[store].kind,
                        SemanticStatementKind::Assign { target, value }
                        if matches!(&target.kind, SemanticExpressionKind::ArrayElement { .. })
                            && is_stale_store_value(value)
                            && conversion_feeds(&call, target));
                if !rewrites {
                    index += 1;
                    continue;
                }
                if let SemanticStatementKind::Assign { value, .. } = &mut statements[store].kind {
                    *value = call.clone();
                }
                statements.remove(index);
                changed = true;
                folded += 1;
                // index stays: the removed slot now holds the next statement (C# `index--` + loop `index++`)
            }
            let mut i = statements.len();
            while i > 0 {
                i -= 1;
                if is_discarded_length_query(&statements[i]) {
                    statements.remove(i);
                    changed = true;
                    folded += 1;
                }
            }
            if changed {
                rewritten.insert(
                    block.id,
                    SemanticBlock::with_exception_successors(
                        block.id,
                        statements,
                        block.exception_successors.clone(),
                    ),
                );
            }
        }
        if folded == 0 {
            DiscardedConversionStoreFoldingResult {
                method: working,
                folded: 0,
            }
        } else {
            let result = if rewritten.is_empty() {
                working
            } else {
                super::semantic_reachability::SemanticReachability::keep_reachable(
                    &working, &rewritten,
                )
            };
            DiscardedConversionStoreFoldingResult {
                method: result,
                folded,
            }
        }
    }
}

fn retype_new_array_locals(method: SemanticMethod) -> (SemanticMethod, i32) {
    let mut types: IndexMap<i32, TypeConstraint> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            let SemanticExpressionKind::NewArray { .. } = &value.kind else {
                continue;
            };
            if ManagedArrayType::is_array(&target.ty) {
                continue;
            }
            if let Some(array_type) = array_type_of(value) {
                types.insert(*id, array_type);
            }
        }
    }
    if types.is_empty() {
        return (method, 0);
    }
    let count = types.len() as i32;
    let retyped =
        SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
            let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
                return expression;
            };
            let Some(ty) = types.get(id) else {
                return expression;
            };
            Arc::new(SemanticExpression {
                kind: expression.kind.clone(),
                ty: ty.clone(),
                evidence: expression.evidence.clone(),
            })
        });
    (retyped, count)
}

fn array_type_of(created: &SemanticExpression) -> Option<TypeConstraint> {
    let SemanticExpressionKind::NewArray { element_type, .. } = &created.kind else {
        return None;
    };
    if ManagedArrayType::is_array(&created.ty) {
        return Some(created.ty.clone());
    }
    if element_type.name.is_empty() {
        return None;
    }
    let element = TypeConstraint::ManagedReference {
        ty: Some(element_type.clone()),
        evidence: created.evidence.clone(),
    };
    let rank = created.new_array_rank();
    let key = ManagedArrayType::try_create_rank(&element, rank)?;
    Some(TypeConstraint::ManagedReference {
        ty: Some(key),
        evidence: created.evidence.clone(),
    })
}

fn is_discarded_conversion(call: &SemanticExpression) -> bool {
    matches!(&call.kind, SemanticExpressionKind::Call { display_name, .. }
        if display_name.as_ref() == "op_Implicit" || display_name.as_ref() == "op_Explicit")
        && matches!(call.ty, TypeConstraint::ManagedValue { .. })
}

fn is_discarded_length_query(statement: &SemanticStatement) -> bool {
    matches!(&statement.kind, SemanticStatementKind::Expression { value }
        if matches!(&value.kind, SemanticExpressionKind::Call { display_name, .. }
            if matches!(display_name.as_ref(), "GetLength" | "GetUpperBound" | "GetLowerBound")))
}

fn is_stale_store_value(value: &SemanticExpression) -> bool {
    matches!(
        value.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::ArrayElement { .. }
    )
}

fn conversion_feeds(call: &SemanticExpression, element: &SemanticExpression) -> bool {
    let TypeConstraint::ManagedValue { ty: produced, .. } = &call.ty else {
        return true;
    };
    let TypeConstraint::ManagedValue { ty: stored, .. } = &element.ty else {
        return true;
    };
    TypeKey::same_definition(produced, stored)
}
