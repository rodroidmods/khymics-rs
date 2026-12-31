//! Port of `Khymics.Decompiler/Semantics/ConstantReferenceRetyping.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionMap, SemanticExpressionWalk,
    SemanticMethod, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;

/// 托管引用只能是 null 或堆上的对象指针：只装得到非零整数常量的局部不可能是引用，
/// 标成引用的那些出现处降回整数。拷贝闭包求最大不动点；整颗赋过 0 的不动（可能是 null）。
pub struct ConstantReferenceRetyping;

impl ConstantReferenceRetyping {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut referenced: IndexSet<i32> = IndexSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    definitions.entry(*id).or_default().push(value.clone());
                }
                for expr in SemanticExpressionWalk::all_statement(statement) {
                    if let SemanticExpressionKind::Local { id, .. } = &expr.kind
                        && matches!(expr.ty, TypeConstraint::ManagedReference { .. })
                    {
                        referenced.insert(*id);
                    }
                }
            }
        }

        // 只装非零常量或拷自同类（最大不动点）。
        let mut constant: IndexSet<i32> = definitions.keys().copied().collect();
        let mut changed = true;
        while changed {
            changed = false;
            for local in constant.clone().into_iter().collect::<Vec<_>>() {
                let holds = definitions[&local].iter().all(|value| {
                    match SemanticConstants::try_int64(value) {
                        Some(bits) => bits != 0,
                        None => matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if constant.contains(source)),
                    }
                });
                if !holds {
                    constant.shift_remove(&local);
                    changed = true;
                }
            }
        }

        // 只装得到整数的局部：整数常量、整数运算、返回整数的已解析调用、整数形参/字段读，或拷自同类（最大不动点）。
        let mut integral: IndexSet<i32> = definitions.keys().copied().collect();
        changed = true;
        while changed {
            changed = false;
            for local in integral.clone().into_iter().collect::<Vec<_>>() {
                let holds = definitions[&local].iter().all(|value| {
                    SemanticConstants::try_int64(value).is_some()
                        || matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if integral.contains(source))
                        || integer_leaf(value)
                        || integer_arithmetic(value, &integral)
                        || integer_call(value)
                });
                if !holds {
                    integral.shift_remove(&local);
                    changed = true;
                }
            }
        }

        // 拷贝闭包里真有一次整数运算的（最小不动点）。
        let mut computed: IndexSet<i32> = IndexSet::new();
        changed = true;
        while changed {
            changed = false;
            for local in integral.clone() {
                if !computed.contains(&local)
                    && definitions[&local].iter().any(|value| {
                        integer_arithmetic(value, &integral)
                            || integer_call(value)
                            || matches!(&value.kind, SemanticExpressionKind::Local { id: source, .. } if computed.contains(source))
                    })
                {
                    computed.insert(local);
                    changed = true;
                }
            }
        }
        // 拷贝两头一起算。
        changed = true;
        while changed {
            changed = false;
            for local in integral.clone() {
                if computed.contains(&local) {
                    for value in &definitions[&local] {
                        if let SemanticExpressionKind::Local { id: source, .. } = &value.kind
                            && integral.contains(source)
                            && !computed.contains(source)
                        {
                            computed.insert(*source);
                            changed = true;
                        }
                    }
                }
            }
        }

        constant.extend(computed.iter().copied());
        constant.retain(|id| referenced.contains(id));
        if constant.is_empty() {
            return method;
        }
        // 自底向上：局部先降回整数，接着它们的指针加法（运算数里已没有引用）也是整数加法。
        SemanticExpressionMap::map_method(&method, &|expression: Arc<SemanticExpression>| {
            let int64_unknown =
                |evidence: &khymics_core::evidence::EvidenceSet| TypeConstraint::Integer {
                    width: 64,
                    signedness: Signedness::Unknown,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                };
            match &expression.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(expression.ty, TypeConstraint::ManagedReference { .. })
                        && constant.contains(id) =>
                {
                    Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: int64_unknown(&expression.evidence),
                        evidence: expression.evidence.clone(),
                    })
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
                    if name.as_ref() == "ptr.add"
                        && arguments.len() == 2
                        && matches!(expression.ty, TypeConstraint::ManagedReference { .. })
                        && arguments.iter().any(|a| {
                            matches!(a.kind, SemanticExpressionKind::Local { id, .. } if constant.contains(&id))
                        })
                        && arguments.iter().all(|a| {
                            SemanticExpressionWalk::all(Some(&Arc::new(a.clone()))).iter().all(|item| {
                                !matches!(
                                    item.ty,
                                    TypeConstraint::ManagedReference { .. }
                                        | TypeConstraint::ManagedByRef { .. }
                                )
                            })
                        }) =>
                {
                    Arc::new(SemanticExpression {
                        kind: expression.kind.clone(),
                        ty: int64_unknown(&expression.evidence),
                        evidence: expression.evidence.clone(),
                    })
                }
                _ => expression,
            }
        })
    }
}

/// 已解析的调用、元数据说它返回整数。
fn integer_call(value: &SemanticExpression) -> bool {
    matches!(
        &value.kind,
        SemanticExpressionKind::Call {
            method: Some(_),
            ..
        }
    ) && matches!(value.ty, TypeConstraint::Integer { .. })
}

/// 元数据说是整数的形参、字段读。
fn integer_leaf(value: &SemanticExpression) -> bool {
    matches!(
        value.kind,
        SemanticExpressionKind::Parameter { .. } | SemanticExpressionKind::Field { .. }
    ) && matches!(value.ty, TypeConstraint::Integer { .. })
}

fn integer_arithmetic(value: &Arc<SemanticExpression>, integral: &IndexSet<i32>) -> bool {
    let is_op = matches!(
        value.kind,
        SemanticExpressionKind::Binary { .. } | SemanticExpressionKind::Unary { .. }
    ) && matches!(value.ty, TypeConstraint::Integer { .. });
    let is_ptr_add = matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. }
        if name.as_ref() == "ptr.add" && arguments.len() == 2);
    (is_op || is_ptr_add)
        && SemanticExpressionWalk::all(Some(value))
            .iter()
            .all(|item| not_reference(item, integral))
}

fn not_reference(item: &SemanticExpression, integral: &IndexSet<i32>) -> bool {
    !matches!(
        item.ty,
        TypeConstraint::ManagedReference { .. } | TypeConstraint::ManagedByRef { .. }
    ) || matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if integral.contains(id))
}
