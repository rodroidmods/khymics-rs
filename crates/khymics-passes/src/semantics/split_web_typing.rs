//! Port of `Khymics.Decompiler/Semantics/SplitWebTyping.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, TypeConstraint,
};
use khymics_core::model::TypeKey;

use super::semantic_resolvers::IInstanceFieldLookup;

/// 汇合时共用一个寄存器的几颗值拆成各自的局部之后，按各段自己的定义定类型。
pub struct SplitWebTyping;

impl SplitWebTyping {
    pub fn apply(
        before: SemanticMethod,
        after: SemanticMethod,
        lookup: Option<&dyn IInstanceFieldLookup>,
    ) -> SemanticMethod {
        if std::ptr::eq(&before, &after) {
            return after;
        }
        let counts_before: IndexMap<i32, usize> = assignments(&before)
            .iter()
            .map(|(id, values)| (*id, values.len()))
            .collect();
        let context = after.method.declaring_type.clone();
        let mut narrowed: IndexMap<i32, TypeConstraint> = IndexMap::new();
        for (id, values) in assignments(&after) {
            if counts_before.get(&id).copied().unwrap_or(0) == values.len() {
                continue;
            }
            if let TypeConstraint::ManagedValue { ty: value_type, .. } = &values[0].ty
                && !is_primitive(value_type)
                && values.iter().all(|value| {
                    matches!(&value.ty, TypeConstraint::ManagedValue { ty: other, .. } if other == value_type)
                })
            {
                narrowed.insert(id, values[0].ty.clone());
                continue;
            }
            // 引用收窄要查超类型闭包，没有字段查询就不做。
            let Some(lookup) = lookup else { continue };
            let TypeConstraint::ManagedReference {
                ty: Some(wanted), ..
            } = &values[0].ty
            else {
                continue;
            };
            if values.iter().any(|value| {
                !matches!(&value.ty, TypeConstraint::ManagedReference { ty: Some(other), .. } if other == wanted)
            }) {
                continue;
            }
            let _ = lookup;
            narrowed.insert(id, values[0].ty.clone());
        }

        // 引用：每次出现都得是能装下 T 的引用类型，换成 T 只是收窄。值类型：每次出现都还是合并出来的标量 / 没定型（或已是 T）。
        let mut remove: IndexSet<i32> = IndexSet::new();
        for block in &after.blocks {
            for statement in block.statements.iter() {
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    let SemanticExpressionKind::Local { id, .. } = &expr.kind else {
                        continue;
                    };
                    let Some(wanted_ty) = narrowed.get(id) else {
                        continue;
                    };
                    let keeps = match wanted_ty {
                        TypeConstraint::ManagedReference {
                            ty: Some(wanted), ..
                        } => {
                            matches!(&expr.ty, TypeConstraint::ManagedReference { ty: Some(held), .. }
                                if held == wanted
                                    || lookup.is_some_and(|l| l.is_assignable_to(wanted, held, Some(&context)) == Some(true)))
                        }
                        TypeConstraint::ManagedValue { ty: wanted, .. } => {
                            matches!(
                                expr.ty,
                                TypeConstraint::Float { .. } | TypeConstraint::Unknown { .. }
                            ) || matches!(&expr.ty, TypeConstraint::ManagedValue { ty: held, .. }
                                    if held == wanted || !is_primitive(held))
                        }
                        _ => false,
                    };
                    if !keeps {
                        remove.insert(*id);
                    }
                }
            }
        }
        for id in remove {
            narrowed.shift_remove(&id);
        }

        if narrowed.is_empty() {
            return after;
        }
        SemanticExpressionMap::map_method(&after, &|expression: Arc<SemanticExpression>| {
            let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
                return expression;
            };
            let Some(ty) = narrowed.get(id) else {
                return expression;
            };
            Arc::new(SemanticExpression {
                kind: expression.kind.clone(),
                ty: ty.clone(),
                evidence: expression.evidence.clone(),
            })
        })
    }
}

/// 基元按标量处理（`System.Single` 这颗值类型就是 float），不在这里换。
fn is_primitive(ty: &TypeKey) -> bool {
    ty.namespace.as_ref() == "System"
        && matches!(
            ty.name.as_ref(),
            "Boolean"
                | "Char"
                | "SByte"
                | "Byte"
                | "Int16"
                | "UInt16"
                | "Int32"
                | "UInt32"
                | "Int64"
                | "UInt64"
                | "Single"
                | "Double"
                | "IntPtr"
                | "UIntPtr"
        )
}

fn assignments(method: &SemanticMethod) -> IndexMap<i32, Vec<Arc<SemanticExpression>>> {
    let mut result: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                result.entry(*id).or_default().push(value.clone());
            }
        }
    }
    result
}
