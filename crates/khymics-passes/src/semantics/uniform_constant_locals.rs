//! Port of `Khymics.Decompiler/Semantics/UniformConstantLocals.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatement, SemanticStatementKind,
    TypeConstraint,
};

use super::semantic_constants::SemanticConstants;

/// 每次赋值都是同一个整数常量的局部（沿拷贝闭包求）：读点到达的定义都只能是这个常量，读就是这个常量。
pub struct UniformConstantLocals;

impl UniformConstantLocals {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        let mut definitions: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
        let mut conflict: IndexSet<i32> = IndexSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                if let SemanticStatementKind::Assign { target, value } = &statement.kind
                    && let SemanticExpressionKind::Local { id, .. } = &target.kind
                {
                    definitions.entry(*id).or_default().push(value.clone());
                }
                collect_escaped_writes(statement, &mut conflict);
            }
        }
        // 格：没有值（只见过拷贝）→ 一个常量 → 冲突；乐观迭代到不动点。
        let mut values: IndexMap<i32, Option<i64>> = IndexMap::new();
        let mut changed = true;
        while changed {
            changed = false;
            for (local, defs) in definitions.clone() {
                if conflict.contains(&local) {
                    continue;
                }
                let mut met: Option<i64> = None;
                let mut bad = false;
                for value in &defs {
                    let next: Option<i64> =
                        if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
                            match SemanticConstants::try_int64(value) {
                                Some(bits) => Some(bits),
                                None => {
                                    bad = true;
                                    break;
                                }
                            }
                        } else if let SemanticExpressionKind::Local { id: source, .. } = &value.kind
                            && definitions.contains_key(source)
                            && !conflict.contains(source)
                        {
                            values.get(source).copied().flatten()
                        } else {
                            bad = true;
                            break;
                        };
                    if let Some(known) = next {
                        if met.is_some_and(|previous| previous != known) {
                            bad = true;
                            break;
                        }
                        met = Some(known);
                    }
                }
                if bad {
                    conflict.insert(local);
                    changed = true;
                } else if met != values.get(&local).copied().flatten() {
                    // C# compares `met != value_.GetValueOrDefault(local)` where missing = null.
                    if met.is_some() || values.contains_key(&local) {
                        values.insert(local, met);
                        changed = true;
                    }
                }
            }
        }
        let constants: IndexMap<i32, i64> = values
            .iter()
            .filter_map(|(id, value)| value.map(|bits| (*id, bits)))
            .filter(|(id, _)| !conflict.contains(id) && definitions[id].len() >= 2)
            .collect();
        if constants.is_empty() {
            return method;
        }
        SemanticExpressionMap::map_read_method(&method, &|expression: Arc<SemanticExpression>| {
            let SemanticExpressionKind::Local { id, .. } = &expression.kind else {
                return expression;
            };
            if !matches!(
                expression.ty,
                TypeConstraint::Integer { .. } | TypeConstraint::Unknown { .. }
            ) {
                return expression;
            }
            let Some(bits) = constants.get(id) else {
                return expression;
            };
            Arc::new(SemanticExpression::constant(
                ConstValue::I64(*bits),
                expression.ty.clone(),
                expression.evidence.clone(),
            ))
        })
    }
}

fn collect_escaped_writes(statement: &SemanticStatement, escaped: &mut IndexSet<i32>) {
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
        && !matches!(target.kind, SemanticExpressionKind::Local { .. })
    {
        let mut current = target.clone();
        while let SemanticExpressionKind::Field {
            receiver: Some(receiver),
            ..
        } = &current.kind
        {
            current = receiver.clone();
        }
        if matches!(current.ty, TypeConstraint::ManagedValue { .. })
            && let SemanticExpressionKind::Local { id, .. } = &current.kind
        {
            escaped.insert(*id);
        }
    }
    for expr in SemanticExpressionWalk::all_statement(statement) {
        match &expr.kind {
            SemanticExpressionKind::AddressOf { target } => {
                for loc in SemanticExpressionWalk::all(Some(target)) {
                    if let SemanticExpressionKind::Local { id, .. } = &loc.kind {
                        escaped.insert(*id);
                    }
                }
            }
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "&" | "ref" | "out" | "addr") =>
            {
                if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                    escaped.insert(*id);
                }
            }
            SemanticExpressionKind::Call {
                structure_return,
                parameter_types,
                arguments,
                ..
            } => {
                if let Some(sret) = structure_return
                    && let SemanticExpressionKind::Local { id, .. } = &sret.kind
                {
                    escaped.insert(*id);
                }
                for (i, pty) in parameter_types.iter().enumerate() {
                    if matches!(pty, TypeConstraint::ManagedByRef { .. })
                        && i < arguments.len()
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[i].kind
                    {
                        escaped.insert(*id);
                    }
                }
            }
            SemanticExpressionKind::NewObject {
                parameter_types,
                arguments,
                ..
            } => {
                for (i, pty) in parameter_types.iter().enumerate() {
                    if matches!(pty, TypeConstraint::ManagedByRef { .. })
                        && i < arguments.len()
                        && let SemanticExpressionKind::Local { id, .. } = &arguments[i].kind
                    {
                        escaped.insert(*id);
                    }
                }
            }
            SemanticExpressionKind::RuntimeIntrinsic {
                structure_return: Some(sret),
                ..
            } => {
                if let SemanticExpressionKind::Local { id, .. } = &sret.kind {
                    escaped.insert(*id);
                }
            }
            SemanticExpressionKind::Lambda { body, graph, .. } => {
                let mut inners: Vec<&SemanticStatement> = body.iter().collect();
                if let Some(graph) = graph {
                    for block in graph.blocks.iter() {
                        inners.extend(block.statements.iter());
                    }
                }
                for inner in inners {
                    if let SemanticStatementKind::Assign { target, .. } = &inner.kind
                        && let SemanticExpressionKind::Local { id, .. } = &target.kind
                    {
                        escaped.insert(*id);
                    }
                    collect_escaped_writes(inner, escaped);
                }
            }
            _ => {}
        }
    }
}
