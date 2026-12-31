//! Port of `Khymics.Decompiler/Semantics/UpperHalfIndexFolding.cs`.

use std::sync::Arc;

use indexmap::{IndexMap, IndexSet};

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticBlock, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticMethod, SemanticStatementKind, Signedness, TypeConstraint,
};

use super::semantic_constants::SemanticConstants;
use super::semantic_reachability::SemanticReachability;

const HALF: i64 = 1 << 32;

/// 下标放在高 32 位的局部族整族搬到「除以 2³²」的空间：`v >> s` 写成 `(long)j << (32 − s)`。
pub struct UpperHalfIndexFolding;

#[derive(Clone)]
struct Form {
    source: Option<i32>,
    addend: i64,
    shifted: Option<Arc<SemanticExpression>>,
}

impl UpperHalfIndexFolding {
    pub fn apply(method: SemanticMethod) -> SemanticMethod {
        apply_result(method).method
    }
}

/// C# `{struct}Result` — 内部；公开 `apply` 保持既有签名。
pub struct UpperHalfIndexFoldingResult {
    pub method: SemanticMethod,
    pub folded: i32,
}

pub fn apply_result(method: SemanticMethod) -> UpperHalfIndexFoldingResult {
    let mut assignments: IndexMap<i32, Vec<Arc<SemanticExpression>>> = IndexMap::new();
    for block in &method.blocks {
        for statement in block.statements.iter() {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assignments.entry(*id).or_default().push(value.clone());
            }
        }
    }
    // 加数常先装进寄存器：每次赋值都是同一个常量、或这样的局部之间的拷贝时，按那个常量算。
    let definitions = constant_locals(&assignments);

    // 候选：每次赋值都是允许的形状（族内引用先不核对）。
    let mut family: IndexSet<i32> = assignments
        .iter()
        .filter(|(_, values)| values.iter().all(|v| shape_of(v, &definitions).is_some()))
        .map(|(id, _)| *id)
        .collect();
    if family.is_empty() {
        return UpperHalfIndexFoldingResult { method, folded: 0 };
    }

    // 不动点：引用到族外局部的赋值、族成员的不合用法，都把成员剔出去。
    let mut changed = true;
    while changed && !family.is_empty() {
        changed = false;
        for id in family.clone() {
            if assignments[&id].iter().any(|value| {
                matches!(shape_of(value, &definitions), Some(Form { source: Some(source), .. }) if !family.contains(&source))
            }) {
                family.shift_remove(&id);
                changed = true;
            }
        }
        let mut misused: IndexSet<i32> = IndexSet::new();
        for block in &method.blocks {
            for statement in block.statements.iter() {
                collect_misuses(statement, &family, &mut misused, &definitions);
            }
        }
        if !misused.is_empty() {
            for id in &misused {
                family.shift_remove(id);
            }
            changed = true;
        }
    }

    // 至少一处右移用法，才说明它确实是按下标用的。
    let shifted = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|s| SemanticExpressionWalk::all_statement(s))
        .any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Binary { operator, left, .. }
                if operator.as_ref() == ">>"
                    && matches!(&left.kind, SemanticExpressionKind::Local { id, .. } if family.contains(id)))
                || packed_high(&node, &family).is_some()
        });
    if family.is_empty() || !shifted {
        return UpperHalfIndexFoldingResult { method, folded: 0 };
    }

    let next_id = method
        .blocks
        .iter()
        .flat_map(|b| b.statements.iter())
        .flat_map(|s| SemanticExpressionWalk::all_statement(s))
        .filter_map(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => Some(*id),
            _ => None,
        })
        .max()
        .unwrap_or(0)
        + 1;
    let evidence = EvidenceSet::empty();
    let index_ty = TypeConstraint::Integer {
        width: 32,
        signedness: Signedness::Signed,
        evidence: evidence.clone(),
        is_character: false,
        is_zero_literal: false,
    };
    let mut next = next_id;
    let mut scaled: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for id in &family {
        scaled.insert(
            *id,
            Arc::new(SemanticExpression::local(
                next,
                None,
                index_ty.clone(),
                evidence.clone(),
            )),
        );
        next += 1;
    }
    let mut folded = 0i32;
    let mut rewritten: IndexMap<i32, SemanticBlock> = IndexMap::new();
    for block in &method.blocks {
        let mut statements: Option<Vec<khymics_core::ir::SemanticStatement>> = None;
        for (position, statement) in block.statements.iter().enumerate() {
            let next_stmt = if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
                && scaled.contains_key(id)
            {
                let counter = scaled[id].clone();
                khymics_core::ir::SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: counter,
                        value: divided(value, &scaled, &index_ty, &definitions),
                    },
                    evidence: statement.evidence.clone(),
                }
            } else {
                SemanticExpressionMap::map_statement(statement, &|expression: Arc<
                    SemanticExpression,
                >| {
                    unshift(expression, &scaled)
                })
            };
            if !std::ptr::eq(&next_stmt, statement) {
                let list = statements.get_or_insert_with(|| block.statements.to_vec());
                list[position] = next_stmt;
                folded += 1;
            }
        }
        if let Some(list) = statements {
            rewritten.insert(
                block.id,
                SemanticBlock::with_exception_successors(
                    block.id,
                    list,
                    block.exception_successors.clone(),
                ),
            );
        }
    }
    if folded == 0 {
        UpperHalfIndexFoldingResult { method, folded: 0 }
    } else {
        UpperHalfIndexFoldingResult {
            method: SemanticReachability::keep_reachable(&method, &rewritten),
            folded,
        }
    }
}

/// 一次赋值的形状：2³² 倍数常量、`x << 32`、族内局部加 2³² 倍数常量 / 拷贝。
fn shape_of(
    value: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<Form> {
    match &value.kind {
        SemanticExpressionKind::Constant { .. } => {
            let bits = SemanticConstants::try_int64(value)?;
            if bits % HALF == 0 {
                Some(Form {
                    source: None,
                    addend: bits / HALF,
                    shifted: None,
                })
            } else {
                None
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "<<" && SemanticConstants::try_int64(right) == Some(32) => {
            Some(Form {
                source: None,
                addend: 0,
                shifted: Some(left.clone()),
            })
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" => {
            if let SemanticExpressionKind::Local { id, .. } = &left.kind
                && let Some(times) = multiple(right, definitions)
                && !matches!(&right.kind, SemanticExpressionKind::Local { id: other, .. } if other == id)
            {
                Some(Form {
                    source: Some(*id),
                    addend: times,
                    shifted: None,
                })
            } else if let SemanticExpressionKind::Local { id, .. } = &right.kind
                && let Some(times) = multiple(left, definitions)
                && !matches!(&left.kind, SemanticExpressionKind::Local { id: other, .. } if other == id)
            {
                Some(Form {
                    source: Some(*id),
                    addend: times,
                    shifted: None,
                })
            } else {
                None
            }
        }
        SemanticExpressionKind::Local { id, .. } if multiple(value, definitions).is_none() => {
            Some(Form {
                source: Some(*id),
                addend: 0,
                shifted: None,
            })
        }
        _ => None,
    }
}

/// 每次赋值都是同一个常量、或互相拷贝的这种局部：局部号 → 那个常量（不动点）。
fn constant_locals(
    assignments: &IndexMap<i32, Vec<Arc<SemanticExpression>>>,
) -> IndexMap<i32, Arc<SemanticExpression>> {
    let mut values: IndexMap<i32, Arc<SemanticExpression>> = IndexMap::new();
    for (id, list) in assignments {
        if list.iter().all(|v| {
            matches!(
                v.kind,
                SemanticExpressionKind::Constant { .. } | SemanticExpressionKind::Local { .. }
            )
        }) && let Some(first) = list
            .iter()
            .find(|v| matches!(v.kind, SemanticExpressionKind::Constant { .. }))
        {
            values.insert(*id, first.clone());
        }
    }
    let mut changed = true;
    while changed {
        changed = false;
        for id in values.keys().copied().collect::<Vec<_>>() {
            let known = values[&id].clone();
            let holds = assignments[&id].iter().all(|value| match &value.kind {
                SemanticExpressionKind::Constant { .. } => {
                    SemanticConstants::try_int64(value) == SemanticConstants::try_int64(&known)
                }
                SemanticExpressionKind::Local { id: other, .. } => {
                    values.get(other).is_some_and(|copied| {
                        SemanticConstants::try_int64(copied) == SemanticConstants::try_int64(&known)
                    })
                }
                _ => false,
            });
            if !holds {
                values.shift_remove(&id);
                changed = true;
            }
        }
    }
    values
}

/// 2³² 的倍数常量（或定成这样的常量的局部）除以 2³² 的商。
fn multiple(
    value: &SemanticExpression,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Option<i64> {
    let resolved: Arc<SemanticExpression> = if let SemanticExpressionKind::Local { id, .. } =
        &value.kind
        && let Some(defined) = definitions.get(id)
    {
        defined.clone()
    } else {
        Arc::new(value.clone())
    };
    if !matches!(resolved.kind, SemanticExpressionKind::Constant { .. }) {
        return None;
    }
    let bits = SemanticConstants::try_int64(&resolved)?;
    if bits % HALF == 0 {
        Some(bits / HALF)
    } else {
        None
    }
}

fn collect_misuses(
    statement: &khymics_core::ir::SemanticStatement,
    family: &IndexSet<i32>,
    misused: &mut IndexSet<i32>,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) {
    if let SemanticStatementKind::Assign { target, value } = &statement.kind
        && let SemanticExpressionKind::Local { id, .. } = &target.kind
        && family.contains(id)
    {
        // 定义式里的族成员是允许的；x << 32 里的 x 不是族成员，单独扫。
        if let Some(Form {
            shifted: Some(shifted),
            ..
        }) = shape_of(value, definitions)
        {
            scan(&shifted, family, misused);
        }
        return;
    }
    for root in SemanticExpressionWalk::roots(statement) {
        scan(&root, family, misused);
    }
    if let SemanticStatementKind::Assign { target, .. } = &statement.kind
        && !matches!(target.kind, SemanticExpressionKind::Local { .. })
    {
        scan(target, family, misused);
    }
}

fn scan(expression: &SemanticExpression, family: &IndexSet<i32>, misused: &mut IndexSet<i32>) {
    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
        && operator.as_ref() == ">>"
        && let SemanticExpressionKind::Local { id, .. } = &left.kind
        && family.contains(id)
        && SemanticConstants::try_int64(right).is_some_and(|bits| bits > 0 && bits <= 32)
    {
        return;
    }
    if matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "|")
        && let Some((_, low)) = packed_high(expression, family)
    {
        scan(&low, family, misused);
        return;
    }
    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
        && family.contains(id)
    {
        misused.insert(*id);
        return;
    }
    if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
        return;
    }
    for child in SemanticExpressionWalk::children(expression) {
        scan(&child, family, misused);
    }
}

/// `x | v`（v 在族里）：高半来自族成员。
fn packed_high(
    expression: &SemanticExpression,
    family: &IndexSet<i32>,
) -> Option<(i32, Arc<SemanticExpression>)> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if operator.as_ref() != "|" {
        return None;
    }
    if let SemanticExpressionKind::Local { id, .. } = &right.kind
        && family.contains(id)
    {
        Some((*id, left.clone()))
    } else if let SemanticExpressionKind::Local { id, .. } = &left.kind
        && family.contains(id)
    {
        Some((*id, right.clone()))
    } else {
        None
    }
}

fn divided(
    value: &Arc<SemanticExpression>,
    scaled: &IndexMap<i32, Arc<SemanticExpression>>,
    index_ty: &TypeConstraint,
    definitions: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    let form = shape_of(value, definitions).expect("family member shape");
    if let Some(shifted) = form.shifted {
        return if matches!(shifted.ty, TypeConstraint::Integer { width: 32, .. }) {
            shifted
        } else {
            Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Unary {
                    operator: Arc::from("truncate"),
                    operand: shifted.clone(),
                },
                index_ty.clone(),
                shifted.evidence.clone(),
            ))
        };
    }
    let constant = Arc::new(SemanticExpression::constant(
        ConstValue::I64(form.addend),
        index_ty.clone(),
        value.evidence.clone(),
    ));
    match form.source {
        Some(source) => {
            if form.addend == 0 {
                scaled[&source].clone()
            } else {
                Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: scaled[&source].clone(),
                        right: constant,
                    },
                    index_ty.clone(),
                    value.evidence.clone(),
                ))
            }
        }
        None => constant,
    }
}

/// `v >> s`（v = j << 32）写成 `(long)j << (32 − s)`；`x | v` 的高半同理搬走。
fn unshift(
    expression: Arc<SemanticExpression>,
    scaled: &IndexMap<i32, Arc<SemanticExpression>>,
) -> Arc<SemanticExpression> {
    if matches!(&expression.kind, SemanticExpressionKind::Binary { operator, .. } if operator.as_ref() == "|")
    {
        let family_keys: IndexSet<i32> = scaled.keys().copied().collect();
        if let Some((high, low)) = packed_high(&expression, &family_keys) {
            let evidence = expression.evidence.clone();
            let int32 = TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            };
            let moved = Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("<<"),
                    left: Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Unary {
                            operator: Arc::from("zero_extend"),
                            operand: scaled[&high].clone(),
                        },
                        expression.ty.clone(),
                        evidence.clone(),
                    )),
                    right: Arc::new(SemanticExpression::constant(
                        ConstValue::I32(32),
                        int32,
                        evidence.clone(),
                    )),
                },
                expression.ty.clone(),
                evidence.clone(),
            ));
            // C# `packed with { Left = low, Right = moved }`
            return Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("|"),
                    left: low,
                    right: moved,
                },
                expression.ty.clone(),
                evidence,
            ));
        }
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return expression;
    };
    if operator.as_ref() != ">>" {
        return expression;
    }
    let SemanticExpressionKind::Local { id, .. } = &left.kind else {
        return expression;
    };
    let Some(counter) = scaled.get(id) else {
        return expression;
    };
    let Some(bits) = SemanticConstants::try_int64(right) else {
        return expression;
    };
    let evidence = expression.evidence.clone();
    let wide = Arc::new(SemanticExpression::new(
        SemanticExpressionKind::Unary {
            operator: Arc::from("sign_extend"),
            operand: counter.clone(),
        },
        expression.ty.clone(),
        evidence.clone(),
    ));
    if bits == 32 {
        wide
    } else {
        let int32 = TypeConstraint::Integer {
            width: 32,
            signedness: Signedness::Signed,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        };
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from("<<"),
                left: wide,
                right: Arc::new(SemanticExpression::constant(
                    ConstValue::I64(32 - bits),
                    int32,
                    evidence.clone(),
                )),
            },
            expression.ty.clone(),
            evidence,
        ))
    }
}
