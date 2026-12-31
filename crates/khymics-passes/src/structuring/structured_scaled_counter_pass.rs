//! Port of `Khymics.Decompiler/Structuring/StructuredScaledCounterPass.cs` (315 lines):
//! 没有伙伴下标的字节偏移计数器换回元素下标。LLVM 的强度削弱把 `arr[i]` 的 i 换成每圈加一个元素宽 s 的偏移 p，源码里的 i 没了，
//! 只剩 p：g1 BloomComponent.Prepare 的 `for (long j = 0; j != 128; j += 8) { … m_BlurBuffer1[(int)(j / 8)] … }`（源码
//! `for (int i = 0; i < kMaxPyramidBlurLevel; i++)`），blockdefenders DynamicTail.Update 的
//! `num = 0; do { … positions[num / 12 + 1] … num += 12; } while (num < tailPoints * 12 - 12);`（源码 `i < tailPoints - 1`）。
//! 有伙伴下标的那种由 `StructuredPairedInductionPass` 先收。
//!
//! 判据：p 是整数局部，循环前紧挨着（或 for 的初值）赋常数 p0，循环里只写一次、就是顶层的步进 `p = p + s`（s ≥ 2 的常数，或 for 的迭代器），
//! p0 是 s 的倍数；循环里别的每处读都是 `p / s` 或 `(p ± c) / s`（c 是 s 的倍数），循环条件里的读是 p 与 E 的比较，
//! E 按语法是 s 的倍数（常数、`X * s`、`X << k`、它们的和差与加宽转换）、循环里不写 E 读的局部、E 不调用；
//! p 在初值与这条循环之外不出现，不在 lambda 里、不在 try 里赋值。
//! 于是 p 始终等于 s·i：初值写 p0 / s、步进写 1，`p / s` 换成 i，`p op E` 换成 `i op E / s`（s > 0 时比较方向不变、整除精确）。
//! E 里的乘法在机器上可能按 32 位回绕，换成 E / s 之后不回绕：那个乘法是强度削弱自己造的（源码的 int 运算溢出在 il2cpp 的 C++ 里是未定义行为，
//! LLVM 才这样改写），与 `StructuredWidenedCounterPass` 的 nsw 论据相同。判据只看数据流与运算，不看名字。
//!
//! C# 类声明为 `public sealed class StructuredScaledCounterPass : IStructuredResugaringPass`
//! （无 `IControlFlowRewrite` 标记），故 Rust 只实现 `IStructuredResugaringPass`。
//!
//! NOTE(port): C# `alreadyScaled` 是按引用相等（`ReferenceEqualityComparer.Instance`）的
//! `HashSet<SemanticExpression>`；Rust 侧以节点 `Arc` 的指针地址存入 `RefCell<HashSet<usize>>`，
//! 化简出的下标节点在自底向上比较里仍是同一块 `Arc` 分配，语义同引用身份。
//! `changed` 是 `Cell<bool>`，使 `Visit`/`Scaled` 能以 `&self` 递归（与 `MapChildren` 的
//! `Fn` 闭包签名相容）。

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_local_writes::StructuredLocalWrites;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredScaledCounterPass`（`IStructuredResugaringPass`）。
pub struct StructuredScaledCounterPass;

impl Default for StructuredScaledCounterPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredScaledCounterPass {
    pub fn new() -> Self {
        Self
    }
}

/// C# `Rewrite` 里的闭包状态（`pinned` / `counts` / `changed`）。
struct Runner {
    pinned: HashSet<i32>,
    counts: IndexMap<i32, i32>,
    changed: Cell<bool>,
}

/// C# `Scaled(...)` 的返回 `(Loop, Initial?)`。
struct ScaledResult {
    loop_stmt: StructuredStatement,
    initial: Option<StructuredStatement>,
}

impl IStructuredResugaringPass for StructuredScaledCounterPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut pinned: HashSet<i32> = HashSet::new();
        for node in StructuredExpressionWalk::all(&body) {
            if matches!(node.kind, SemanticExpressionKind::Lambda { .. }) {
                for inner in SemanticExpressionWalk::all(Some(&node)) {
                    if let SemanticExpressionKind::Local { id, .. } = &inner.kind {
                        pinned.insert(*id);
                    }
                }
            }
        }
        let runner = Runner {
            pinned,
            counts: StructuredExpressionWalk::count_locals(&body),
            changed: Cell::new(false),
        };
        let result = runner.visit(&body);
        if runner.changed.get() {
            Box::new(result)
        } else {
            body
        }
    }
}

impl Runner {
    fn visit(&self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: block_statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = block_statements
            .iter()
            .map(|statement| self.nested(statement))
            .collect();
        for index in 0..statements.len() {
            if let Some(rewritten) = self.scaled(&statements, index) {
                statements[index] = rewritten.loop_stmt;
                if let Some(initial) = rewritten.initial {
                    statements[index - 1] = initial;
                }
                self.changed.set(true);
            }
        }
        StructuredStatement::Block {
            statements: Arc::from(statements),
            evidence: evidence.clone(),
        }
    }

    fn nested(&self, statement: &StructuredStatement) -> StructuredStatement {
        if matches!(statement, StructuredStatement::Try { .. }) {
            statement.clone()
        } else {
            StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
                self.visit(child)
            })
        }
    }

    /// C# `Scaled(statements, index)` 局部函数。
    fn scaled(&self, statements: &[StructuredStatement], index: usize) -> Option<ScaledResult> {
        let loop_stmt = &statements[index];
        // for 的初值就在循环里；while / do-while 看紧挨着的前一句。
        let (initial, step, condition, loop_body, is_for): (
            Option<SemanticStatement>,
            Option<SemanticStatement>,
            Arc<SemanticExpression>,
            &StructuredStatement,
            bool,
        ) = match loop_stmt {
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                ..
            } => (
                Some(initializer.clone()),
                Some(iterator.clone()),
                condition.clone(),
                body.as_ref(),
                true,
            ),
            StructuredStatement::While {
                condition, body, ..
            } => (
                previous(statements, index),
                None,
                condition.clone(),
                body.as_ref(),
                false,
            ),
            StructuredStatement::DoWhile {
                body, condition, ..
            } => (
                previous(statements, index),
                None,
                condition.clone(),
                body.as_ref(),
                false,
            ),
            _ => return None,
        };

        let initial = initial?;
        let SemanticStatementKind::Assign {
            target: counter_target,
            value: start,
        } = &initial.kind
        else {
            return None;
        };
        let (counter_id, counter_ty) = match &counter_target.kind {
            SemanticExpressionKind::Local { id, .. } => {
                if !matches!(
                    &counter_target.ty,
                    TypeConstraint::Integer { width, .. } if *width > 1
                ) {
                    return None;
                }
                (*id, counter_target.ty.clone())
            }
            _ => return None,
        };
        let counter: SemanticExpression = (**counter_target).clone();
        if self.pinned.contains(&counter_id)
            || !matches!(start.kind, SemanticExpressionKind::Constant { .. })
        {
            return None;
        }
        let origin = SemanticConstants::try_int64(start)?;

        // 循环体里只写一次 p，就是顶层的步进（for 的迭代器另算）。
        let mut step = step;
        let mut step_at: i32 = -1;
        let StructuredStatement::Block {
            statements: body_statements,
            ..
        } = loop_body
        else {
            return None;
        };
        if step.is_none() {
            for position in 0..body_statements.len() {
                if !StructuredLocalWrites::writes(&body_statements[position], counter_id) {
                    continue;
                }
                if step_at >= 0 {
                    return None;
                }
                let assign = match &body_statements[position] {
                    StructuredStatement::Semantic {
                        statement:
                            assign @ SemanticStatement {
                                kind: SemanticStatementKind::Assign { target, .. },
                                ..
                            },
                        ..
                    } if local_id(target) == Some(counter_id) => assign.clone(),
                    _ => return None,
                };
                step_at = position as i32;
                step = Some(assign);
            }
        } else if StructuredLocalWrites::writes(loop_body, counter_id) {
            return None;
        }

        let step = step?;
        // p0 可以带一个余数 r（0 ≤ r < s，p0 ≥ 0）：p 始终是 s·i + r，往上走、不会变负，p / s 仍是 i（g3 DataManager 的 `for (long j = 8; j != 88; j += 16) … [(int)(j / 16)]`）。
        let stride = stride_of(&step, counter_id)?;
        if stride < 2 || (origin < 0 && origin % stride != 0) {
            return None;
        }
        let residue = origin % stride;

        // 循环（含初值、步进）之外不出现 p：换完之后 p 的值变了，外面的读会错。
        let in_loop = StructuredExpressionWalk::count_locals(loop_stmt)
            .get(&counter_id)
            .copied()
            .unwrap_or(0)
            + if is_for { 0 } else { 1 };
        if self.counts.get(&counter_id).copied().unwrap_or(0) != in_loop {
            return None;
        }

        // 要换掉的读：除去初值的那次写、步进的写与读，其余每处。
        let written = written(loop_body, &step);
        let remaining = in_loop - 3;
        let converted = Cell::new(0i32);
        // 记录已由 Read 将 `p / stride` 化简成 `p` 的节点，防止外层自底向上比较再次将另一侧除以 stride（双重除步长）！
        let already_scaled: RefCell<HashSet<usize>> = RefCell::new(HashSet::new());

        let read = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let Some(index_expr) = quotient(&node, counter_id, stride, residue) {
                converted.set(converted.get() + 1);
                already_scaled
                    .borrow_mut()
                    .insert(Arc::as_ptr(&index_expr) as usize);
                return index_expr;
            }
            node
        };
        let compare = |node: Arc<SemanticExpression>| -> Arc<SemanticExpression> {
            if let SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } = &node.kind
                && matches!(operator.as_ref(), "<" | "<=" | ">" | ">=" | "==" | "!=")
            {
                if local_id(left) == Some(counter_id)
                    && !already_scaled
                        .borrow()
                        .contains(&(Arc::as_ptr(left) as usize))
                    && invariant(right, &written)
                    && let Some(bound) = bound(right, stride, residue)
                {
                    converted.set(converted.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: left.clone(),
                            right: bound,
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
                if local_id(right) == Some(counter_id)
                    && !already_scaled
                        .borrow()
                        .contains(&(Arc::as_ptr(right) as usize))
                    && invariant(left, &written)
                    && let Some(other) = bound(left, stride, residue)
                {
                    converted.set(converted.get() + 1);
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: other,
                            right: right.clone(),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
            }
            read(node)
        };

        let new_condition = SemanticExpressionMap::map(condition.clone(), &compare);
        let body_without_step = if step_at >= 0 {
            let StructuredStatement::Block {
                statements: body_stmts,
                evidence: body_evidence,
            } = loop_body
            else {
                return None;
            };
            StructuredStatement::Block {
                statements: Arc::from(
                    body_stmts
                        .iter()
                        .enumerate()
                        .filter(|(position, _)| *position != step_at as usize)
                        .map(|(_, statement)| statement.clone())
                        .collect::<Vec<_>>(),
                ),
                evidence: body_evidence.clone(),
            }
        } else {
            loop_body.clone()
        };
        let new_body = StructuredExpressionMap::map(
            &body_without_step,
            &read,
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        if converted.get() != remaining {
            return None;
        }

        let one = SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: ConstValue::I32(1),
                written_to_register: false,
            },
            ty: TypeConstraint::Integer {
                width: 32,
                signedness: Signedness::Signed,
                evidence: step.evidence.clone(),
                is_character: false,
                is_zero_literal: false,
            },
            evidence: step.evidence.clone(),
        };
        let step_value_evidence = match &step.kind {
            SemanticStatementKind::Assign { value, .. } => value.evidence.clone(),
            _ => step.evidence.clone(),
        };
        let new_step = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: counter_target.clone(),
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: Arc::from("+"),
                        left: Arc::new(counter.clone()),
                        right: Arc::new(one),
                    },
                    ty: counter_ty.clone(),
                    evidence: step_value_evidence,
                }),
            },
            evidence: step.evidence.clone(),
        };
        let (new_value, _) = match &start.kind {
            SemanticExpressionKind::Constant { value, .. } => {
                (rebox(value, (origin - residue) / stride), ())
            }
            _ => return None,
        };
        let new_initial = SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: counter_target.clone(),
                value: Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Constant {
                        value: new_value,
                        written_to_register: match &start.kind {
                            SemanticExpressionKind::Constant {
                                written_to_register,
                                ..
                            } => *written_to_register,
                            _ => false,
                        },
                    },
                    ty: start.ty.clone(),
                    evidence: start.evidence.clone(),
                }),
            },
            evidence: initial.evidence.clone(),
        };

        match loop_stmt {
            StructuredStatement::For {
                condition: _,
                body: _,
                evidence,
                extra_initializers,
                extra_iterators,
                ..
            } => Some(ScaledResult {
                loop_stmt: StructuredStatement::For {
                    initializer: new_initial,
                    condition: new_condition,
                    iterator: new_step,
                    body: Box::new(new_body),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                },
                initial: None,
            }),
            StructuredStatement::While { evidence, .. } => Some(ScaledResult {
                loop_stmt: StructuredStatement::While {
                    condition: new_condition,
                    body: Box::new(insert_step(&new_body, step_at, &new_step)),
                    evidence: evidence.clone(),
                },
                initial: initial_statement(statements, index, new_initial),
            }),
            StructuredStatement::DoWhile { evidence, .. } => Some(ScaledResult {
                loop_stmt: StructuredStatement::DoWhile {
                    body: Box::new(insert_step(&new_body, step_at, &new_step)),
                    condition: new_condition,
                    evidence: evidence.clone(),
                },
                initial: initial_statement(statements, index, new_initial),
            }),
            _ => None,
        }
    }
}

/// C# `Insert(body, at, step)`。
fn insert_step(
    body: &StructuredStatement,
    at: i32,
    step: &SemanticStatement,
) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence,
    } = body
    else {
        return body.clone();
    };
    let mut items: Vec<StructuredStatement> = statements.iter().cloned().collect();
    let position = if at < 0 { 0 } else { at as usize };
    let position = position.min(items.len());
    items.insert(
        position,
        StructuredStatement::Semantic {
            statement: step.clone(),
            evidence: step.evidence.clone(),
        },
    );
    StructuredStatement::Block {
        statements: Arc::from(items),
        evidence: evidence.clone(),
    }
}

fn previous(statements: &[StructuredStatement], index: usize) -> Option<SemanticStatement> {
    if index > 0 {
        if let StructuredStatement::Semantic {
            statement:
                assign @ SemanticStatement {
                    kind: SemanticStatementKind::Assign { .. },
                    ..
                },
            ..
        } = &statements[index - 1]
        {
            return Some(assign.clone());
        }
    }
    None
}

/// `statements[index - 1] is Semantic init ? init with { Statement = newInitial } : null`。
fn initial_statement(
    statements: &[StructuredStatement],
    index: usize,
    new_initial: SemanticStatement,
) -> Option<StructuredStatement> {
    if index == 0 {
        return None;
    }
    match &statements[index - 1] {
        StructuredStatement::Semantic { evidence, .. } => Some(StructuredStatement::Semantic {
            statement: new_initial,
            evidence: evidence.clone(),
        }),
        _ => None,
    }
}

/// <summary>步进 `p + s` / `s + p` 的 s。</summary>
fn stride_of(step: &SemanticStatement, counter: i32) -> Option<i64> {
    let SemanticStatementKind::Assign { value, .. } = &step.kind else {
        return None;
    };
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &value.kind
    else {
        return None;
    };
    if operator.as_ref() != "+" {
        return None;
    }
    if local_id(left) == Some(counter) {
        return SemanticConstants::try_int64(right);
    }
    if local_id(right) == Some(counter) {
        return SemanticConstants::try_int64(left);
    }
    None
}

/// <summary>
/// 比较的另一边换成 i 的界：没有余数时是 E / s（`Divided`）；有余数 r 时只认常数 E，且 E - r 是 s 的倍数（s·i + r op E 恰是 i op (E - r) / s）。
/// </summary>
fn bound(
    expression: &Arc<SemanticExpression>,
    stride: i64,
    residue: i64,
) -> Option<Arc<SemanticExpression>> {
    if residue == 0 {
        divided(expression, stride)
    } else if matches!(expression.kind, SemanticExpressionKind::Constant { .. })
        && let Some(value) = SemanticConstants::try_int64(expression)
        && (value - residue) % stride == 0
    {
        Some(Arc::new(with_const_value(
            expression,
            rebox(&const_value_of(expression), (value - residue) / stride),
        )))
    } else {
        None
    }
}

/// <summary>
/// `p / s` → p；`(p ± c) / s`（c 是 s 的倍数）→ `p ± c / s`。别的为 null。
/// 有余数时 p ± c 可能变负、截断方向就不对了，只认加非负的 c。
/// </summary>
fn quotient(
    node: &Arc<SemanticExpression>,
    counter: i32,
    stride: i64,
    residue: i64,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &node.kind
    else {
        return None;
    };
    if operator.as_ref() != "/" || !matches!(right.kind, SemanticExpressionKind::Constant { .. }) {
        return None;
    }
    let by = SemanticConstants::try_int64(right)?;
    if by != stride {
        return None;
    }
    if local_id(left) == Some(counter) {
        return Some(left.clone());
    }
    if let SemanticExpressionKind::Binary {
        operator: shifted_op,
        left: shifted_left,
        right: offset,
    } = &left.kind
        && matches!(shifted_op.as_ref(), "+" | "-")
        && local_id(shifted_left) == Some(counter)
        && matches!(offset.kind, SemanticExpressionKind::Constant { .. })
        && let Some(amount) = SemanticConstants::try_int64(offset)
        && amount % stride == 0
        && (residue == 0
            || (if shifted_op.as_ref() == "+" {
                amount
            } else {
                amount.wrapping_neg()
            }) >= 0)
    {
        return Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: shifted_op.clone(),
                left: shifted_left.clone(),
                right: Arc::new(with_const_value(
                    offset,
                    rebox(&const_value_of(offset), amount / stride),
                )),
            },
            ty: left.ty.clone(),
            evidence: left.evidence.clone(),
        }));
    }
    None
}

/// <summary>E / s，E 按语法是 s 的倍数时（常数、<c>X * s</c>、<c>X &lt;&lt; k</c>、它们的和差、加宽转换）；否则 null。</summary>
fn divided(expression: &Arc<SemanticExpression>, stride: i64) -> Option<Arc<SemanticExpression>> {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. } => {
            let value = SemanticConstants::try_int64(expression)?;
            if value % stride != 0 {
                return None;
            }
            Some(Arc::new(with_const_value(
                expression,
                rebox(&const_value_of(expression), value / stride),
            )))
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "*" => {
            if matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && SemanticConstants::try_int64(right) == Some(stride)
            {
                return Some(left.clone());
            }
            if matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && SemanticConstants::try_int64(left) == Some(stride)
            {
                return Some(right.clone());
            }
            None
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "<<" => {
            let bits = SemanticConstants::try_int64(right)?;
            if bits > 0 && bits < 63 && (1i64.checked_shl(bits as u32) == Some(stride)) {
                Some(left.clone())
            } else {
                None
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => {
            let new_left = divided(left, stride)?;
            let new_right = divided(right, stride)?;
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: new_left,
                    right: new_right,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }))
        }
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(operator.as_ref(), "cast" | "sign_extend" | "int_convert") =>
        {
            let outer = match &expression.ty {
                TypeConstraint::Integer { width, .. } => *width,
                _ => return None,
            };
            let inner = match &operand.ty {
                TypeConstraint::Integer { width, .. } => *width,
                _ => return None,
            };
            if outer < inner {
                return None;
            }
            let new_operand = divided(operand, stride)?;
            Some(Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: new_operand,
                },
                ty: expression.ty.clone(),
                evidence: expression.evidence.clone(),
            }))
        }
        _ => None,
    }
}

/// <summary>E 在循环里不变：只读常数、形参和循环里不写的局部、字段（不调用、不读数组元素）。</summary>
fn invariant(expression: &Arc<SemanticExpression>, written: &HashSet<i32>) -> bool {
    SemanticExpressionWalk::all(Some(expression))
        .iter()
        .all(|node| match &node.kind {
            SemanticExpressionKind::Local { id, .. } => !written.contains(id),
            SemanticExpressionKind::Call { .. }
            | SemanticExpressionKind::ArrayElement { .. }
            | SemanticExpressionKind::RuntimeIntrinsic { .. } => false,
            _ => true,
        })
}

/// <summary>循环体与步进里被写的局部。</summary>
fn written(body: &StructuredStatement, step: &SemanticStatement) -> HashSet<i32> {
    let mut result: HashSet<i32> = StructuredExpressionWalk::count_locals(body)
        .keys()
        .copied()
        .filter(|id| StructuredLocalWrites::writes(body, *id))
        .collect();
    if let SemanticStatementKind::Assign { target, .. } = &step.kind
        && let Some(id) = local_id(target)
    {
        result.insert(id);
    }
    result
}

/// <summary>新值按原来的装箱种类装（立即数从哪种寄存器来的痕迹）。</summary>
fn rebox(original: &ConstValue, value: i64) -> ConstValue {
    match original {
        ConstValue::I32(_) => ConstValue::I32(value as i32),
        ConstValue::U32(_) => ConstValue::U32(value as u32),
        ConstValue::U64(_) => ConstValue::U64(value as u64),
        ConstValue::I16(_) => ConstValue::I16(value as i16),
        ConstValue::U16(_) => ConstValue::U16(value as u16),
        ConstValue::U8(_) => ConstValue::U8(value as u8),
        ConstValue::I8(_) => ConstValue::I8(value as i8),
        ConstValue::Char(_) => {
            ConstValue::Char(char::from_u32((value as u16) as u32).unwrap_or('\0'))
        }
        _ => ConstValue::I64(value),
    }
}

fn const_value_of(expression: &SemanticExpression) -> ConstValue {
    match &expression.kind {
        SemanticExpressionKind::Constant { value, .. } => value.clone(),
        _ => ConstValue::I64(0),
    }
}

/// 克隆常量表达式并换上新装箱值（C# `constant with { Value = … }`）。
fn with_const_value(expression: &SemanticExpression, value: ConstValue) -> SemanticExpression {
    let mut cloned: SemanticExpression = expression.clone();
    if let SemanticExpressionKind::Constant { value: slot, .. } = &mut cloned.kind {
        *slot = value;
    }
    cloned
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}
