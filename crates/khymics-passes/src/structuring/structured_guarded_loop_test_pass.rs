//! Port of `Khymics.Decompiler/Structuring/StructuredGuardedLoopTestPass.cs` (449 lines):
//! 守卫下的 LFTR 写回：`for (long i = 0L; segments != i; i++)`（RopeVisual，前面有 `if (segments < 1) return;`）是 LLVM 把
//! `i < n` 换成了 `i != n`——只有在它证明了循环入口处 n ≥ 初值之后才这么换。i 从常数 S 起一步一步加 1、体里不写 i、
//! 循环里不写 n、支配这个循环的条件给出 n ≥ S 时，两种写法每次求值都一样，写回 `i < n`；计数器带常数偏移（`i - 1 != n`）按仿射式同理。
//!
//! 下界事实沿结构树收集：外层 if 的条件（含 `&&` 的各项）在 then 臂成立，取反后在 else 臂成立；
//! `if (n < k) { … 离开 }`（then 臂不会落出、没有 else）之后的同块语句里 n ≥ k。被写（赋值、ref / out 实参）即失效；
//! 进循环时，循环里会写的变量的事实全部失效。n 只认局部与形参，比较只认有符号整数。
//! 赋值本身也给下界（值按赋值之前的事实算）：`n = Math.Max(1, …)` 之后 n ≥ 1（TrackSection 的 `for (int i = 0; num != i; i++)`），
//! `n = arr.Length` 之后 n ≥ 0（ECMA-335 数组长度非负）。值读的变量之后才由退出得到下界时
//! （`num = Math.Min(8, count); if (count < 1) return;`，Car / VoxelRideVisuals 的接触点循环），按新事实重算同块里还有效的赋值。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, ManagedArrayType, SemanticExpression, SemanticExpressionKind,
    SemanticExpressionWalk as CoreExpressionWalk, SemanticStatement, SemanticStatementKind,
    Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredGuardedLoopTestPass : IStructuredResugaringPass`。
pub struct StructuredGuardedLoopTestPass;

impl Default for StructuredGuardedLoopTestPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredGuardedLoopTestPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredGuardedLoopTestPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(block(&body, HashMap::new()))
    }
}

/// <summary>局部按编号、形参按下标。</summary>
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    parameter: bool,
    id: i32,
}

fn key_of(expression: &SemanticExpression) -> Option<Key> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(Key {
            parameter: false,
            id: *id,
        }),
        SemanticExpressionKind::Parameter { index, .. } if *index >= 0 => Some(Key {
            parameter: true,
            id: *index,
        }),
        // 截到不比自己窄的宽度是空操作，就是那个值（g2 TerrainGLBExporter 的 `i != (int)num8`：读 w8 时插的截断留在了已定成 i32 的局部上）。
        // 真正收窄的截断不算：64 位值的下界推不出截断之后的下界。
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "truncate" => {
            if let TypeConstraint::Integer { width, .. } = &expression.ty
                && let TypeConstraint::Integer { width: own, .. } = &operand.ty
                && *own <= *width
            {
                key_of(operand)
            } else {
                None
            }
        }
        _ => None,
    }
}

type FactsMap = HashMap<Key, i64>;

fn block(block: &StructuredStatement, facts_in: FactsMap) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    let mut facts = facts_in;
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    // 同块里还有效的赋值：变量 → 值（它和值读的变量此后都没再被写）。
    let mut assigned: HashMap<Key, Arc<SemanticExpression>> = HashMap::new();
    for statement in statements.iter() {
        // 标签处别处可能 goto 进来，前面的守卫不再支配后面。
        if matches!(statement, StructuredStatement::Label { .. }) {
            facts = HashMap::new();
            assigned.clear();
        }

        output.push(statement_rewrite(statement, &facts, Some(&assigned)));
        let before = facts.clone();
        let written = written(statement);
        facts = kill(&facts, &written);
        let stale: Vec<Key> = assigned
            .iter()
            .filter(|(key, value)| written.contains(key) || !reads(value).is_disjoint(&written))
            .map(|(key, _)| *key)
            .collect();
        for key in stale {
            assigned.remove(&key);
        }

        if let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
            && let SemanticStatementKind::Assign { target, value } = &semantic.kind
            && let Some(defined) = key_of(target)
        {
            if let Some(lower) = lower_bound(value, &before) {
                facts.insert(defined, lower);
            }
            if !reads(value).contains(&defined) {
                assigned.insert(defined, value.clone());
            }
        }

        // if (n < k) { 离开 }：之后 n ≥ k。
        if let StructuredStatement::If {
            condition,
            then,
            otherwise: None,
            ..
        } = statement
            && !falls_through(then)
        {
            facts = refresh(&add(&facts, facts_of(condition, true)), Some(&assigned));
        }
    }
    with_statements(block, output)
}

/// <summary>新事实之后，同块里还有效的赋值按它重算一次下界（进 if 的两臂、过了退出之后都要）。</summary>
fn refresh(facts: &FactsMap, assigned: Option<&HashMap<Key, Arc<SemanticExpression>>>) -> FactsMap {
    match assigned {
        None => facts.clone(),
        Some(assigned) => {
            let found: Vec<(Key, i64)> = assigned
                .iter()
                .filter_map(|(key, value)| lower_bound(value, facts).map(|lower| (*key, lower)))
                .collect();
            add(facts, found)
        }
    }
}

fn statement_rewrite(
    statement: &StructuredStatement,
    facts: &FactsMap,
    assigned: Option<&HashMap<Key, Arc<SemanticExpression>>>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => block(statement, facts.clone()),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(block(
                then,
                refresh(&add(facts, facts_of(condition, false)), assigned),
            )),
            otherwise: otherwise.as_ref().map(|otherwise| {
                Box::new(block(
                    otherwise,
                    refresh(&add(facts, facts_of(condition, true)), assigned),
                ))
            }),
            evidence: evidence.clone(),
        },
        StructuredStatement::For { body, evidence, .. } => {
            let inside = kill(facts, &written(statement));
            let rewritten = match statement {
                StructuredStatement::For {
                    initializer,
                    condition,
                    iterator,
                    body,
                    evidence,
                    extra_initializers,
                    extra_iterators,
                } => StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: condition.clone(),
                    iterator: iterator.clone(),
                    body: Box::new(block(body, inside)),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                },
                _ => unreachable!("matched For above"),
            };
            let _ = (body, evidence);
            test(&rewritten, facts, &written(statement)).unwrap_or(rewritten)
        }
        StructuredStatement::While {
            condition,
            body,
            evidence,
            ..
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(block(body, kill(facts, &written(statement)))),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(block(body, kill(facts, &written(statement)))),
            condition: condition.clone(),
            evidence: evidence.clone(),
        },
        StructuredStatement::ForEach {
            item,
            collection,
            body,
            evidence,
            typed_item,
        } => StructuredStatement::ForEach {
            item: item.clone(),
            collection: collection.clone(),
            body: Box::new(block(body, kill(facts, &written(statement)))),
            evidence: evidence.clone(),
            typed_item: *typed_item,
        },
        StructuredStatement::Using {
            resource,
            initializer,
            body,
            evidence,
            is_lock,
        } => StructuredStatement::Using {
            resource: resource.clone(),
            initializer: initializer.clone(),
            body: Box::new(block(body, facts.clone())),
            evidence: evidence.clone(),
            is_lock: *is_lock,
        },
        StructuredStatement::Switch {
            selector,
            cases,
            default,
            evidence,
        } => StructuredStatement::Switch {
            selector: selector.clone(),
            cases: Arc::from(
                cases
                    .iter()
                    .map(|item| match item {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(block(body, facts.clone())),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(block(default, facts.clone())),
            evidence: evidence.clone(),
        },
        StructuredStatement::Try {
            body,
            handler,
            evidence,
            exception,
            catch_type,
            is_finally,
            catches,
            finally,
            is_fault,
        } => {
            let body_written = written(body);
            StructuredStatement::Try {
                body: Box::new(block(body, facts.clone())),
                handler: Box::new(block(handler, kill(facts, &body_written))),
                evidence: evidence.clone(),
                exception: exception.clone(),
                catch_type: catch_type.clone(),
                is_finally: *is_finally,
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Box::new(block(&clause.body, kill(facts, &body_written))),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(block(fin, kill(facts, &body_written)))),
                is_fault: *is_fault,
            }
        }
        other => other.clone(),
    }
}

/// <summary>`for (i = S; n != i; i = i + 1)`、体里不写 i、循环里不写 n、n ≥ S：写回 `i < n`。</summary>
fn test(
    loop_stmt: &StructuredStatement,
    facts: &FactsMap,
    written_set: &HashSet<Key>,
) -> Option<StructuredStatement> {
    let StructuredStatement::For {
        initializer,
        condition,
        body,
        ..
    } = loop_stmt
    else {
        return None;
    };
    let SemanticStatementKind::Assign {
        target: variable,
        value: initial,
    } = &initializer.kind
    else {
        return None;
    };
    let SemanticExpressionKind::Local {
        id: variable_id, ..
    } = &variable.kind
    else {
        return None;
    };
    if !matches!(initial.kind, SemanticExpressionKind::Constant { .. }) {
        return None;
    }
    let start = SemanticConstants::try_int64(initial)?;
    let iterator = match loop_stmt {
        StructuredStatement::For { iterator, .. } => iterator,
        _ => unreachable!(),
    };
    if !is_unit_step(iterator, *variable_id) {
        return None;
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    if operator.as_ref() != "!="
        || is_unsupported_compare_type(left)
        || is_unsupported_compare_type(right)
    {
        return None;
    }
    let (counter, offset, bound) = match counter_offset(left, *variable_id) {
        Some((counter, offset)) => (counter, offset, right.clone()),
        None => match counter_offset(right, *variable_id) {
            Some((counter, offset)) => (counter, offset, left.clone()),
            None => return None,
        },
    };
    let key = key_of(&bound)?;
    if written_set.contains(&key) || writes_in_body(body, *variable_id) {
        return None;
    }
    let lower = *facts.get(&key)?;
    if lower < start.wrapping_add(offset) {
        return None;
    }

    // i + c 从 S + c 起每圈加 1、n ≥ S + c：i + c != n 每次求值都等于 i + c < n，即 i < n - c（常数挪到上界一侧）。
    let limit: Arc<SemanticExpression> = if offset == 0 {
        bound.clone()
    } else {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if offset < 0 { "+" } else { "-" }),
                left: bound.clone(),
                right: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: ConstValue::I64(offset.abs()),
                        written_to_register: false,
                    },
                    ty: bound.ty.clone(),
                    evidence: condition.evidence.clone(),
                }),
            },
            ty: bound.ty.clone(),
            evidence: condition.evidence.clone(),
        })
    };
    let new_condition = Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from("<"),
            left: counter,
            right: limit,
        },
        ty: condition.ty.clone(),
        evidence: condition.evidence.clone(),
    });
    Some(match loop_stmt {
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
            ..
        } => StructuredStatement::For {
            initializer: initializer.clone(),
            condition: new_condition,
            iterator: iterator.clone(),
            body: body.clone(),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        },
        _ => unreachable!(),
    })
}

/// <summary>
/// 计数器加一个常数偏移：`i`、`i + c`、`i - c`（TrackTerrain.UpdateTrackMeshes 的 `i - 1 != num`，源码 `i < num + 1`）。
/// 计数器的写法见 `IsCounter`。
/// </summary>
fn counter_offset(
    expression: &SemanticExpression,
    id: i32,
) -> Option<(Arc<SemanticExpression>, i64)> {
    if is_counter(expression, id) {
        return Some((Arc::new(expression.clone()), 0));
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "-") || !is_counter(left, id) {
        return None;
    }
    if !matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
        return None;
    }
    let amount = SemanticConstants::try_int64(right)?;
    if !(-1024 < amount && amount < 1024) {
        return None;
    }
    let offset = if operator.as_ref() == "+" {
        amount
    } else {
        -amount
    };
    Some((left.clone(), offset))
}

/// <summary>
/// 计数器本身，或它截成的更窄整数：加宽到 64 位的计数器与 int 上界比（Car.FixedUpdate 的 `length != (int)i`），
/// 收回 int 在这之后（StructuredWidenedCounterPass）。从 S ≤ n 起一步一步加到 n 就停，截断前后是同一个值。
/// </summary>
fn is_counter(expression: &SemanticExpression, id: i32) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Local { id: local_id, .. } => *local_id == id,
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "truncate" => {
            matches!(&operand.kind, SemanticExpressionKind::Local { id: local_id, .. } if *local_id == id)
        }
        _ => false,
    }
}

/// <summary>
/// 值的下界：常量；整数 `Math.Max`（语义层由 smax 合成）不低于任一已知下界的那一臂；数组长度 ≥ 0；已有事实的局部 / 形参。
/// </summary>
fn lower_bound(value: &SemanticExpression, facts: &FactsMap) -> Option<i64> {
    // 常量
    if matches!(value.kind, SemanticExpressionKind::Constant { .. })
        && !matches!(
            &value.ty,
            TypeConstraint::Integer {
                signedness: Signedness::Unsigned,
                ..
            }
        )
        && let Some(number) = SemanticConstants::try_int64(value)
    {
        return Some(number);
    }
    if let SemanticExpressionKind::Call {
        method: Some(method),
        display_name,
        receiver: None,
        arguments,
        ..
    } = &value.kind
        && method.declaring_type.namespace.as_ref() == "System"
        && method.declaring_type.name.as_ref() == "Math"
        && arguments.len() == 2
    {
        if display_name.as_ref() == "Max" {
            return match (
                lower_bound(&arguments[0], facts),
                lower_bound(&arguments[1], facts),
            ) {
                (Some(a), Some(b)) => Some(a.max(b)),
                (Some(a), None) => Some(a),
                (None, Some(b)) => Some(b),
                _ => None,
            };
        }
        if display_name.as_ref() == "Min" {
            // Math.Min 不低于两臂下界里较小的那个（两臂都得知道）。
            return match (
                lower_bound(&arguments[0], facts),
                lower_bound(&arguments[1], facts),
            ) {
                (Some(a), Some(b)) => Some(a.min(b)),
                _ => None,
            };
        }
        return None;
    }
    if let SemanticExpressionKind::Field { key, .. } = &value.kind
        && key.name.as_ref() == "Length"
        && ManagedArrayType::rank_of_name(&key.declaring_type.name) >= 1
    {
        return Some(0);
    }
    if let Some(key) = key_of(value) {
        return facts.get(&key).copied();
    }
    None
}

/// <summary>值读到的局部 / 形参。</summary>
fn reads(value: &SemanticExpression) -> HashSet<Key> {
    let wrapped = Arc::new(value.clone());
    CoreExpressionWalk::all(Some(&wrapped))
        .iter()
        .filter_map(|node| key_of(node))
        .collect()
}

fn is_unsupported_compare_type(expression: &SemanticExpression) -> bool {
    matches!(
        &expression.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        } | TypeConstraint::Float { .. }
            | TypeConstraint::ManagedValue { .. }
            | TypeConstraint::ManagedReference { .. }
            | TypeConstraint::Conflict { .. }
    )
}

fn is_unit_step(iterator: &SemanticStatement, id: i32) -> bool {
    let SemanticStatementKind::Assign { target, value } = &iterator.kind else {
        return false;
    };
    let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
        return false;
    };
    if *target_id != id {
        return false;
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    else {
        return false;
    };
    operator.as_ref() == "+"
        && ((matches!(&left.kind, SemanticExpressionKind::Local { id: left_id, .. } if *left_id == id)
            && is_one(right))
            || (matches!(&right.kind, SemanticExpressionKind::Local { id: right_id, .. } if *right_id == id)
                && is_one(left)))
}

fn is_one(expression: &SemanticExpression) -> bool {
    matches!(expression.kind, SemanticExpressionKind::Constant { .. })
        && SemanticConstants::try_int64(expression) == Some(1)
}

fn writes_in_body(body: &StructuredStatement, id: i32) -> bool {
    written(body).contains(&Key {
        parameter: false,
        id,
    })
}

/// <summary>条件（或取反后）成立时给出的下界：`n >= k` → n ≥ k，`n > k` → n ≥ k + 1，`&&` 取并。</summary>
fn facts_of(condition: &SemanticExpression, negated: bool) -> Vec<(Key, i64)> {
    match &condition.kind {
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "!" => {
            facts_of(operand, !negated)
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if (operator.as_ref() == "&&" && !negated) || (operator.as_ref() == "||" && negated) => {
            let mut out = facts_of(left, negated);
            out.extend(facts_of(right, negated));
            out
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "<" | "<=" | ">" | ">=")
            && !is_unsupported_compare_type(left)
            && !is_unsupported_compare_type(right) =>
        {
            // 统一成 x OP k。
            let (x, k, mut op): (&SemanticExpression, &SemanticExpression, &str) =
                if matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
                    (left.as_ref(), right.as_ref(), operator.as_ref())
                } else {
                    (
                        right.as_ref(),
                        left.as_ref(),
                        match operator.as_ref() {
                            "<" => ">",
                            "<=" => ">=",
                            ">" => "<",
                            _ => "<=",
                        },
                    )
                };
            let Some(key) = key_of(x) else {
                return Vec::new();
            };
            if !matches!(k.kind, SemanticExpressionKind::Constant { .. }) {
                return Vec::new();
            }
            let Some(value) = SemanticConstants::try_int64(k) else {
                return Vec::new();
            };
            if negated {
                op = match op {
                    "<" => ">=",
                    "<=" => ">",
                    ">" => "<=",
                    _ => "<",
                };
            }
            if op == ">=" {
                vec![(key, value)]
            } else if op == ">" && value < i64::MAX {
                vec![(key, value + 1)]
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    }
}

fn add(facts: &FactsMap, found: Vec<(Key, i64)>) -> FactsMap {
    let mut out = facts.clone();
    for (key, lower) in found {
        match out.get(&key) {
            Some(known) if *known >= lower => {}
            _ => {
                out.insert(key, lower);
            }
        }
    }
    out
}

fn kill(facts: &FactsMap, written_set: &HashSet<Key>) -> FactsMap {
    if written_set.is_empty() {
        return facts.clone();
    }
    let mut out = facts.clone();
    for key in written_set {
        out.remove(key);
    }
    out
}

/// <summary>语句里写到的局部 / 形参：赋值目标，ref / out 实参（也算写），以及 for / foreach / using / catch 声明的变量。</summary>
fn written(statement: &StructuredStatement) -> HashSet<Key> {
    let mut written_set: HashSet<Key> = HashSet::new();
    for expression in StructuredExpressionWalk::all(statement) {
        if let SemanticExpressionKind::Call {
            arguments,
            parameter_types,
            ..
        } = &expression.kind
            && !parameter_types.is_empty()
        {
            let count = arguments.len().min(parameter_types.len());
            for index in 0..count {
                if matches!(
                    &parameter_types[index],
                    TypeConstraint::ManagedByRef {
                        direction: khymics_core::ir::ByRefDirection::In,
                        ..
                    }
                ) {
                    continue;
                }
                if matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
                    && let Some(key) = key_of(&arguments[index])
                {
                    written_set.insert(key);
                }
            }
        }
    }
    collect(statement, &mut written_set);
    written_set
}

fn collect(statement: &StructuredStatement, written_set: &mut HashSet<Key>) {
    match statement {
        StructuredStatement::Semantic { statement, .. } => {
            if let SemanticStatementKind::Assign { target, .. } = &statement.kind
                && let Some(target_key) = key_of(target)
            {
                written_set.insert(target_key);
            }
        }
        StructuredStatement::Block { statements, .. } => {
            for child in statements.iter() {
                collect(child, written_set);
            }
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            collect(then, written_set);
            if let Some(otherwise) = otherwise {
                collect(otherwise, written_set);
            }
        }
        StructuredStatement::While { body, .. } | StructuredStatement::DoWhile { body, .. } => {
            collect(body, written_set);
        }
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            evidence,
            ..
        } => {
            collect(
                &StructuredStatement::Semantic {
                    statement: initializer.clone(),
                    evidence: evidence.clone(),
                },
                written_set,
            );
            collect(
                &StructuredStatement::Semantic {
                    statement: iterator.clone(),
                    evidence: evidence.clone(),
                },
                written_set,
            );
            collect(body, written_set);
        }
        StructuredStatement::ForEach { item, body, .. } => {
            if let Some(variable) = item
                && let SemanticExpressionKind::Local { id, .. } = &variable.kind
            {
                written_set.insert(Key {
                    parameter: false,
                    id: *id,
                });
            }
            collect(body, written_set);
        }
        StructuredStatement::Using { resource, body, .. } => {
            if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                written_set.insert(Key {
                    parameter: false,
                    id: *id,
                });
            }
            collect(body, written_set);
        }
        StructuredStatement::Switch { cases, default, .. } => {
            for item in cases.iter() {
                if let StructuredStatement::SwitchCase { body, .. } = item {
                    collect(body, written_set);
                }
            }
            collect(default, written_set);
        }
        StructuredStatement::Try {
            body,
            handler,
            exception,
            ..
        } => {
            collect(body, written_set);
            collect(handler, written_set);
            if let Some(exception) = exception
                && let SemanticExpressionKind::Local { id, .. } = &exception.kind
            {
                written_set.insert(Key {
                    parameter: false,
                    id: *id,
                });
            }
        }
        _ => {}
    }
}

/// <summary>块能不能正常落出：末句是 return / throw / break / continue / goto 就不能（只看末句，保守）。</summary>
fn falls_through(block: &StructuredStatement) -> bool {
    let statements = statements_of(block);
    statements.is_empty()
        || match &statements[statements.len() - 1] {
            StructuredStatement::Semantic { statement, .. } => !matches!(
                statement.kind,
                SemanticStatementKind::Return { .. } | SemanticStatementKind::Throw { .. }
            ),
            StructuredStatement::Break { .. }
            | StructuredStatement::Continue { .. }
            | StructuredStatement::Goto { .. } => false,
            StructuredStatement::Block { .. } => falls_through(&statements[statements.len() - 1]),
            _ => true,
        }
}

fn statements_of(statement: &StructuredStatement) -> &[StructuredStatement] {
    match statement {
        StructuredStatement::Block { statements, .. } => statements,
        _ => &[],
    }
}

fn with_statements(
    block: &StructuredStatement,
    statements: Vec<StructuredStatement>,
) -> StructuredStatement {
    match block {
        StructuredStatement::Block { evidence, .. } => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        },
        _ => StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: block.evidence().clone(),
        },
    }
}
