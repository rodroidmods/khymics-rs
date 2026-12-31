//! Port of `Khymics.Decompiler/Structuring/StructuredHighWordCounterPass.cs` (248 lines):
//! LLVM 的高半字计数器写回 int 计数器。int 下标要符号扩展成 64 位去寻址时，IndVars / LSR 常不留 i 本身，改留 `w = (long)i << 32`：
//! 每圈 `w += 1L << 32`，用到下标的地方读 `w >> 32`（算术右移恰好是 `(long)i`）。
//! TMP_TextSelector_A 的 `long num7 = (long)firstCharacterIndex << 32; for (…) { … characterInfo[num7 >> 32] …; num7 += 4294967296L; }`，
//! 源码 `characterInfo[wInfo.firstCharacterIndex + i]`；CameraBloom 倒着走的 `w = (n << 32) + (1L << 32)`、`w += -4294967296L`。
//!
//! 判据只看整份体里这个 64 位局部的读写：每次写都是整句赋值，值是 `x << 32`（x 是 32 位整数）、`(x << 32) ± c·2^32`、
//! `w ± c·2^32` 或常数 `c·2^32`；每次读都是 `w >> 32`（步进里读自己除外）；不作实参交出去、不在 lambda 里出现、
//! 不是 foreach / using / catch 声明的变量。于是任何时刻 w 的低 32 位都是 0、高 32 位是一个 int v——左移 32 位把模 2^32 的加减原样搬进高半字——
//! 写成 `v = x`、`v = x ± c`、`v = v ± c`、`v = c`，读成 `(long)v`。改写是精确的，不看名字、类型名或版本。
//!
//! NOTE(port): C# 截断臂的 `ReferenceEquals(inner, word)` 在 Rust 值语义下以
//! 结构相等（`inner == word`）表达：上一臂刚插入的 `sign_extend(word)` 里 inner
//! 与词典中的 word 同值同证据；原树里 64 位的 w 本体与 32 位 word 不同型，不会误配。

use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

const HALF_BITS: i64 = 32;

/// C# `StructuredHighWordCounterPass : IStructuredResugaringPass`。
pub struct StructuredHighWordCounterPass;

impl Default for StructuredHighWordCounterPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredHighWordCounterPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredHighWordCounterPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut assignments: HashMap<i32, Vec<SemanticStatement>> = HashMap::new();
        collect(&body, &mut assignments);
        let counts = StructuredExpressionWalk::count_locals(&body);
        let mut reads: HashMap<i32, i32> = HashMap::new();
        for node in StructuredExpressionWalk::all(&body) {
            if let Some(id) = high_word_of(&node) {
                *reads.entry(id).or_insert(0) += 1;
            }
        }

        let mut narrowed: HashMap<i32, SemanticExpression> = HashMap::new();
        for (id, assigned) in assignments.iter() {
            let target = match &assigned[0].kind {
                SemanticStatementKind::Assign { target, .. } => (**target).clone(),
                _ => continue,
            };
            if !matches!(
                &target.ty,
                TypeConstraint::Integer {
                    width: 64,
                    is_character: false,
                    ..
                }
            ) {
                continue;
            }
            let word = SemanticExpression {
                kind: target.kind.clone(),
                ty: TypeConstraint::Integer {
                    width: 32,
                    signedness: Signedness::Signed,
                    evidence: target.evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence: target.evidence.clone(),
            };
            let steps = assigned
                .iter()
                .filter(|assign| match &assign.kind {
                    SemanticStatementKind::Assign { value, .. } => is_step(value, *id),
                    _ => false,
                })
                .count() as i32;
            // 每次出现都得是上面几种之一：整句赋值的目标、步进里读自己、`w >> 32`。多出来的（实参、比较、别的运算）说明它不只是高半字。
            if assigned.iter().any(|assign| match &assign.kind {
                SemanticStatementKind::Assign { value, .. } => {
                    narrowed_value(value, &word).is_none()
                }
                _ => true,
            }) || counts.get(id).copied().unwrap_or(0)
                != assigned.len() as i32 + steps + reads.get(id).copied().unwrap_or(0)
            {
                continue;
            }
            narrowed.insert(*id, word);
        }

        if narrowed.is_empty() {
            return body;
        }

        // 先改读（`w >> 32` → `(long)v`，外面紧跟截回 32 位的直接是 v），再改赋值：值里不会有自己的 `w >> 32`（那样就不是上面几种写法）。
        let mapped = StructuredExpressionMap::map_block(
            &body,
            &|node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
                if let Some(id) = high_word_of(&node)
                    && let Some(word) = narrowed.get(&id)
                {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Unary {
                            operator: Arc::from("sign_extend"),
                            operand: Arc::new(word.clone()),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
                match &node.kind {
                    SemanticExpressionKind::Unary { operator, operand }
                        if matches!(operator.as_ref(), "truncate" | "cast" | "int_convert")
                            && matches!(&node.ty, TypeConstraint::Integer { width: 32, .. }) =>
                    {
                        if let SemanticExpressionKind::Unary {
                            operator: inner_op,
                            operand: inner,
                        } = &operand.kind
                            && inner_op.as_ref() == "sign_extend"
                            && let SemanticExpressionKind::Local { id, .. } = &inner.kind
                            && let Some(word) = narrowed.get(id)
                            && **inner == *word
                        {
                            return Arc::new(word.clone());
                        }
                        node
                    }
                    _ => node,
                }
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let result = map_assignments(
            &mapped,
            &|assign: &SemanticStatement| -> SemanticStatement {
                match &assign.kind {
                    SemanticStatementKind::Assign { target, value } if matches!(&target.kind, SemanticExpressionKind::Local { id, .. } if narrowed.contains_key(id)) =>
                    {
                        let id = match &target.kind {
                            SemanticExpressionKind::Local { id, .. } => *id,
                            _ => unreachable!("checked above"),
                        };
                        let word = narrowed.get(&id).expect("checked above");
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(word.clone()),
                                value: Arc::new(
                                    narrowed_value(value, word).expect("checked in candidate scan"),
                                ),
                            },
                            evidence: assign.evidence.clone(),
                        }
                    }
                    _ => assign.clone(),
                }
            },
        );
        Box::new(result)
    }
}

/// <summary>`w >> 32`（算术右移、移位数是常数 32）里的 w。</summary>
fn high_word_of(node: &SemanticExpression) -> Option<i32> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &node.kind
    else {
        return None;
    };
    if operator.as_ref() != ">>" {
        return None;
    }
    let SemanticExpressionKind::Local { id, .. } = &left.kind else {
        return None;
    };
    match SemanticConstants::try_int64(right) {
        Some(count) if count == HALF_BITS => Some(*id),
        _ => None,
    }
}

/// <summary>步进 `w ± c·2^32`（读自己一次）。</summary>
fn is_step(value: &SemanticExpression, id: i32) -> bool {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    else {
        return false;
    };
    if !matches!(operator.as_ref(), "+" | "-") {
        return false;
    }
    (matches!(&left.kind, SemanticExpressionKind::Local { id: left_id, .. } if *left_id == id)
        && high(right).is_some())
        || (operator.as_ref() == "+"
            && matches!(&right.kind, SemanticExpressionKind::Local { id: right_id, .. } if *right_id == id)
            && high(left).is_some())
}

/// <summary>
/// 赋给 w 的值换成赋给 v 的值：`x << 32` → x；`(x << 32) ± c·2^32` → `x ± c`；`w ± c·2^32` → `v ± c`；
/// `c·2^32` → c。认不出给 null。
/// </summary>
fn narrowed_value(
    value: &SemanticExpression,
    word: &SemanticExpression,
) -> Option<SemanticExpression> {
    if let Some(constant) = high(value) {
        return Some(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I32(constant),
                written_to_register: false,
            },
            ty: word.ty.clone(),
            evidence: value.evidence.clone(),
        });
    }
    if let Some(shifted) = base(value, word) {
        return Some(shifted);
    }
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "+" | "-") {
        return None;
    }
    if let Some(right_high) = high(right)
        && let Some(left_base) = base(left, word)
    {
        let amount = if operator.as_ref() == "+" {
            right_high
        } else {
            right_high.wrapping_neg()
        };
        return Some(offset(left_base, amount, &word.ty, &value.evidence));
    }
    if operator.as_ref() == "+"
        && let Some(first) = high(left)
        && let Some(second) = base(right, word)
    {
        return Some(offset(second, first, &word.ty, &value.evidence));
    }
    None
}

/// <summary>步进或初值的「底」：w 自己（换成 v），或 32 位整数左移 32 位（取那个整数）。</summary>
fn base(expression: &SemanticExpression, word: &SemanticExpression) -> Option<SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => {
            let word_id = match &word.kind {
                SemanticExpressionKind::Local { id, .. } => *id,
                _ => return None,
            };
            if *id == word_id {
                Some(word.clone())
            } else {
                None
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "<<" => match SemanticConstants::try_int64(right) {
            Some(count) if count == HALF_BITS => {
                if matches!(
                    &left.ty,
                    TypeConstraint::Integer {
                        width: 32,
                        is_character: false,
                        ..
                    }
                ) {
                    Some((**left).clone())
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    }
}

/// <summary>低 32 位全 0 的整数常量 `c·2^32` 的高半字 c（按 int 读）。</summary>
fn high(expression: &SemanticExpression) -> Option<i32> {
    if !matches!(expression.kind, SemanticExpressionKind::Constant { .. }) {
        return None;
    }
    let value = SemanticConstants::try_int64(expression)?;
    if (value & 0xFFFF_FFFF) != 0 {
        return None;
    }
    Some((value >> HALF_BITS) as i32)
}

/// <summary>`root ± |c|`，模 2^32；c 是 int.MinValue 时照写加法（两种写法同值）。</summary>
fn offset(
    root: SemanticExpression,
    offset: i32,
    ty: &TypeConstraint,
    evidence: &EvidenceSet,
) -> SemanticExpression {
    if offset == 0 {
        return root;
    }
    let negate = offset < 0 && offset != i32::MIN;
    SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(if negate { "-" } else { "+" }),
            left: Arc::new(root),
            right: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I32(if negate { -offset } else { offset }),
                    written_to_register: false,
                },
                ty: ty.clone(),
                evidence: evidence.clone(),
            }),
        },
        ty: ty.clone(),
        evidence: evidence.clone(),
    }
}

/// <summary>整句赋给局部的语句（含 for 的初值 / 步进），按目标分组。</summary>
fn collect(
    statement: &StructuredStatement,
    assignments: &mut HashMap<i32, Vec<SemanticStatement>>,
) {
    match statement {
        StructuredStatement::Semantic { statement, .. }
            if matches!(statement.kind, SemanticStatementKind::Assign { .. }) =>
        {
            add(statement, assignments);
        }
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            ..
        } => {
            add(initializer, assignments);
            add(iterator, assignments);
            collect(body, assignments);
        }
        _ => {
            for child in children(statement) {
                collect(&child, assignments);
            }
        }
    }

    fn add(assign: &SemanticStatement, assignments: &mut HashMap<i32, Vec<SemanticStatement>>) {
        let SemanticStatementKind::Assign { target, .. } = &assign.kind else {
            return;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return;
        };
        assignments.entry(*id).or_default().push(assign.clone());
    }
}

fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    match statement {
        StructuredStatement::Block { statements, .. } => statements.iter().cloned().collect(),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut children = vec![(**then).clone()];
            if let Some(otherwise) = otherwise {
                children.push((**otherwise).clone());
            }
            children
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => vec![(**body).clone()],
        StructuredStatement::Switch { cases, default, .. } => {
            let mut children: Vec<StructuredStatement> = cases
                .iter()
                .map(|arm| match arm {
                    StructuredStatement::SwitchCase { body, .. } => (**body).clone(),
                    other => other.clone(),
                })
                .collect();
            children.push((**default).clone());
            children
        }
        StructuredStatement::Try { body, handler, .. } => {
            vec![(**body).clone(), (**handler).clone()]
        }
        _ => Vec::new(),
    }
}

/// <summary>把树里每句整句赋值（含 for 的初值 / 步进）交给 `map`，其余形状不变。</summary>
fn map_assignments<F>(statement: &StructuredStatement, map: &F) -> StructuredStatement
where
    F: Fn(&SemanticStatement) -> SemanticStatement,
{
    match statement {
        StructuredStatement::Semantic {
            statement,
            evidence,
            ..
        } if matches!(statement.kind, SemanticStatementKind::Assign { .. }) => {
            StructuredStatement::Semantic {
                statement: map(statement),
                evidence: evidence.clone(),
            }
        }
        StructuredStatement::Block {
            statements,
            evidence,
        } => StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .map(|item| map_assignments(item, map))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        },
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(map_assignments(then, map)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(map_assignments(otherwise, map))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
            ..
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(map_assignments(body, map)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(map_assignments(body, map)),
            condition: condition.clone(),
            evidence: evidence.clone(),
        },
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            body,
            evidence,
            extra_initializers,
            extra_iterators,
        } => StructuredStatement::For {
            initializer: map(initializer),
            condition: condition.clone(),
            iterator: map(iterator),
            body: Box::new(map_assignments(body, map)),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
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
            body: Box::new(map_assignments(body, map)),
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
            body: Box::new(map_assignments(body, map)),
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
                    .map(|arm| match arm {
                        StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } => StructuredStatement::SwitchCase {
                            matches: matches.clone(),
                            body: Box::new(map_assignments(body, map)),
                            evidence: evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(map_assignments(default, map)),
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
        } => StructuredStatement::Try {
            body: Box::new(map_assignments(body, map)),
            handler: Box::new(map_assignments(handler, map)),
            evidence: evidence.clone(),
            exception: exception.clone(),
            catch_type: catch_type.clone(),
            is_finally: *is_finally,
            catches: catches.clone(),
            finally: finally.clone(),
            is_fault: *is_fault,
        },
        other => other.clone(),
    }
}
