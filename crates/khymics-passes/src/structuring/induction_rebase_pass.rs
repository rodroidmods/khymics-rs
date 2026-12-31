//! Port of `Khymics.Decompiler/Structuring/InductionRebasePass.cs` (418 lines):
//! 把循环变量的基准挪回源码的 0（寄存器分配常把索引和某个偏置合在一个寄存器里递增）：
//! `for (int i = 4; i - 4 < cards.Length; i++) { int num = i - 3; … cards[i - 4] … }` →
//! `for (int i = 0; i < cards.Length; i++) { int num = i + 1; … cards[i] … }`（MenuGemsAdd、MenuShop、ObjectBender，源码都从 0 数）。
//!
//! LLVM 的强度削减让计数器直接参与寻址：元素在 `base + 32 + 8i` = `base + 8(i + 4)`，计数器就成了 i + 4，还原出的下标、条件、
//! 实参都带着 `- 4`（16 字节元素是 2，int 数组是 8；轮转出来的还有 `k + 1 < n`）。
//! 判据：初值是整数常数、步进只是 `k = k ± 常数`、条件一侧是 `k ± e` 另一侧不读 k；循环走完之后 k 不再被读——k 只在这条 for 里出现，
//! 或之后要用先整句重写（同一个寄存器局部常被下一条 for 接着当计数器）——、体里不写 k、体里没有标签 / goto（跳进跳出的路径看到的不是定基后的值）、
//! 没有 lambda（捕获的读不归这里改写）。改写是精确的：新计数器是 k + e，初值加 e，每处读 k 换成「新计数器 - e」再与外层的常数偏移合并，
//! 步进不变（模运算下 (j - e) ± s + e ≡ j ± s）。只在改完之后带常数偏移的读变少时改。
//! 循环之后同一块里还读 k（TournamentManager.AnyRankRewardReady 的 `for (; i + 1 < n; i++) { if (a[i + 1] == 1) break; } return i + 1 < n;`）
//! 也行：k 只出现在这一块里、循环之后不再写 k、那几句里没有标签和 lambda——循环之后 k 恒等于「新计数器 - e」，那几句的读一样换掉。
//!
//! 条件里的计数器不带偏移、偏移只在体里（旋转回来的倒数循环 `for (int i = list.Count; i > 0; i--) { int index = i - 1; … }`，
//! CoinsScreen.StepGemParticles，源码 `for (int i = list.Count - 1; i >= 0; i--)`）时，偏移取体里出现最多的那个，且要有一处在体的顶层
//! （每一圈都算一次 k + e，新计数器的值原程序都算过）；初值不是常数时写成 `初值 + e`（仍只求值一次）。大小比较两边的常数合并
//! （`j + 1 > 0` → `j >= 0`）与 clang 一样不考虑有符号溢出：LSR 造出这个带偏移的计数器时就假定了计数器不回绕（nsw）。
//!
//! C# 类声明为 `public sealed class InductionRebasePass : IStructuredResugaringPass`
//! （无 `IControlFlowRewrite` 标记），故 Rust 只实现 `IStructuredResugaringPass`。
//!
//! NOTE(port): C# `Map` 局部函数既改条件 / 体、又在循环之后还要用 k 时作整句重写映射
//! （`After`）；Rust 侧收成私有值 `RebaseMap`（`counter` / `shift` / `integer`），
//! `apply` 即原 `Map` 的逐行移植，两处共用。`long` 溢出处（`-shift`、`Math.Abs` 等）
//! 用 `wrapping_*` 对齐 C# 未检查(long) 运算；`Fit` 的守卫仍先于取绝对值判断的地方照原样。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::SemanticExpressionMap as CoreSemanticExpressionMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_liveness::StructuredLiveness;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `InductionRebasePass`（`IStructuredResugaringPass`）。
pub struct InductionRebasePass;

impl Default for InductionRebasePass {
    fn default() -> Self {
        Self
    }
}

impl InductionRebasePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for InductionRebasePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let scope = Scope {
            counts: StructuredExpressionWalk::count_locals(&body),
            liveness: StructuredLiveness::new(&body),
        };
        Box::new(rewrite_block(&body, &scope))
    }
}

/// <summary>整个方法里各局部的出现次数，以及原树上的活跃性。</summary>
struct Scope<'a> {
    counts: IndexMap<i32, i32>,
    liveness: StructuredLiveness<'a>,
}

/// C# `RewriteBlock(block, scope)`。
fn rewrite_block(block: &StructuredStatement, scope: &Scope<'_>) -> StructuredStatement {
    let StructuredStatement::Block {
        statements: original_statements,
        ..
    } = block
    else {
        return block.clone();
    };
    // 活跃性按原树里的语句对象查（体里的循环先改过，外层的 For 会是新对象）。
    let mut statements: Vec<StructuredStatement> = original_statements
        .iter()
        .map(|original| {
            StructuredRewrite::map_children(original, JumpScope::root(None), &|child, _| {
                rewrite_block(child, scope)
            })
        })
        .collect();
    for index in 0..statements.len() {
        if !matches!(statements[index], StructuredStatement::For { .. }) {
            continue;
        }
        let rebased = {
            let before: Vec<StructuredStatement> = statements[..index].to_vec();
            let following: Vec<StructuredStatement> = statements[index + 1..].to_vec();
            try_rebase(
                &statements[index].clone(),
                &original_statements[index],
                scope,
                &before,
                &following,
            )
        };
        let Some(rebased) = rebased else {
            continue;
        };

        // 循环变量在循环之后还要用时，for 前面留着一句同值的初值（声明放在循环外，for 的初值发射时省掉）：一起改成新初值。
        // 那句是前面最近一次写计数器的语句，其间不读它（读到的还是旧值，不能改）。
        // C#: `((SemanticExpression.Local)loop.Initializer.Target).Id`，loop 是改写后的 For（初值目标不变）。
        let counter_id = match &statements[index] {
            StructuredStatement::For {
                initializer:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, .. },
                        ..
                    },
                ..
            } => match local_id(target) {
                Some(id) => id,
                None => continue,
            },
            _ => continue,
        };
        let loop_initializer_value: Arc<SemanticExpression> = match &statements[index] {
            StructuredStatement::For {
                initializer:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { value, .. },
                        ..
                    },
                ..
            } => value.clone(),
            _ => continue,
        };
        let previous = if index > 0 {
            statements[..index]
                .iter()
                .rposition(|statement| {
                    StructuredExpressionWalk::count_locals(statement).contains_key(&counter_id)
                })
                .map(|position| position as i32)
                .unwrap_or(-1)
        } else {
            -1
        };
        if previous >= 0 {
            let previous_index = previous as usize;
            let replacement = match &statements[previous_index] {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind:
                                SemanticStatementKind::Assign {
                                    target,
                                    value: initial,
                                },
                            evidence: inner_evidence,
                        },
                    evidence,
                } if local_id(target) == Some(counter_id)
                    && same_constant(initial, &loop_initializer_value) =>
                {
                    Some(StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: target.clone(),
                                value: rebased.loop_initializer_value.clone(),
                            },
                            evidence: inner_evidence.clone(),
                        },
                        evidence: evidence.clone(),
                    })
                }
                _ => None,
            };
            if let Some(replacement) = replacement {
                statements[previous_index] = replacement;
            }
        }

        statements[index] = rebased.loop_stmt.clone();
        if let Some(map) = &rebased.after {
            for after in (index + 1)..statements.len() {
                statements[after] = StructuredExpressionMap::map(
                    &statements[after],
                    &|node| map.apply(node),
                    None::<&fn(&SemanticStatement) -> SemanticStatement>,
                );
            }
        }
    }

    if statements
        .iter()
        .zip(original_statements.iter())
        .all(|(first, second)| first == second)
    {
        block.clone()
    } else {
        StructuredStatementFactory::block(statements)
    }
}

fn same_constant(left: &SemanticExpression, right: &SemanticExpression) -> bool {
    matches!(left.kind, SemanticExpressionKind::Constant { .. })
        && matches!(right.kind, SemanticExpressionKind::Constant { .. })
        && match (
            SemanticConstants::try_int64(left),
            SemanticConstants::try_int64(right),
        ) {
            (Some(a), Some(b)) => a == b,
            _ => false,
        }
}

/// <summary>
/// 循环之后的读也换（见类说明）：k 的全部出现都在这一块里，之后那几句不写 k、没有标签与 lambda。
/// </summary>
fn following_reads_rewritable(
    counter: i32,
    loop_stmt: &StructuredStatement,
    before: &[StructuredStatement],
    following: &[StructuredStatement],
    scope: &Scope<'_>,
) -> bool {
    let in_block = StructuredExpressionWalk::count_locals(loop_stmt)
        .get(&counter)
        .copied()
        .unwrap_or(0)
        + before
            .iter()
            .map(|statement| {
                StructuredExpressionWalk::count_locals(statement)
                    .get(&counter)
                    .copied()
                    .unwrap_or(0)
            })
            .sum::<i32>()
        + following
            .iter()
            .map(|statement| {
                StructuredExpressionWalk::count_locals(statement)
                    .get(&counter)
                    .copied()
                    .unwrap_or(0)
            })
            .sum::<i32>();
    scope.counts.get(&counter).copied().unwrap_or(0) == in_block
        && following.iter().all(|statement| {
            !StructuredLocalWrites::writes(statement, counter)
                && !has_jump(statement)
                && !StructuredExpressionWalk::all(statement)
                    .iter()
                    .any(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
        })
}

/// C# `TryRebase` 返回的 `(Loop, After?)`。
struct Rebased {
    loop_stmt: StructuredStatement,
    loop_initializer_value: Arc<SemanticExpression>,
    after: Option<RebaseMap>,
}

/// C# `Map` 局部函数（见文件头 NOTE(port)）。
#[derive(Clone)]
struct RebaseMap {
    counter: SemanticExpression,
    shift: i64,
    integer: TypeConstraint,
}

impl RebaseMap {
    fn apply(&self, node: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let counter_id = local_id(&self.counter).unwrap_or(i32::MIN);
        // 旧计数器 = 新计数器 - shift：每处读先换成 j + (-shift)，再在外层的 ± 常数上合并（自底向上，父节点看到的已是换过的子节点）。
        if let Some(id) = local_id(&node)
            && id == counter_id
        {
            return shifted(&node, self.shift.wrapping_neg(), &node.ty.clone());
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &node.kind
            && matches!(operator.as_ref(), "+" | "-")
        {
            // `k ± const` 外层再套 ± 常数：合并到计数器偏移里。
            if let SemanticExpressionKind::Constant { .. } = &right.kind
                && let Some(shifted_delta) = delta(left, counter_id)
                && let Some(amount) = SemanticConstants::try_int64(right)
            {
                let combined = if operator.as_ref() == "+" {
                    shifted_delta.delta.wrapping_add(amount)
                } else {
                    shifted_delta.delta.wrapping_sub(amount)
                };
                return shifted(&shifted_delta.local, combined, &node.ty.clone());
            }
            // `const + k±d`：同样合并。
            if operator.as_ref() == "+"
                && let SemanticExpressionKind::Constant { .. } = &left.kind
                && let Some(added) = delta(right, counter_id)
                && let Some(amount_before) = SemanticConstants::try_int64(left)
            {
                return shifted(
                    &added.local,
                    added.delta.wrapping_add(amount_before),
                    &node.ty.clone(),
                );
            }
        }

        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &node.kind
            && matches!(operator.as_ref(), "<" | "<=" | ">" | ">=")
        {
            // 大小比较：k + d op c 写成 k op (c - d)（不考虑有符号溢出，见类注释）；c - d 放不进计数器的宽度就不合。
            // 合完之后 j > -1 写成 j >= 0（源码惯用写法）。
            if let Some(moved) = delta(left, counter_id)
                && matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && let Some(limit_value) = SemanticConstants::try_int64(right)
                && let Some(merged) = fit(
                    in_width_local(limit_value, &moved.local).wrapping_sub(moved.delta),
                    &self.integer,
                )
            {
                if operator.as_ref() == ">" && merged == -1 {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: Arc::from(">="),
                            left: Arc::new(moved.local.clone()),
                            right: Arc::new(with_const_value(
                                right,
                                box_value(0, &const_value_of(right)),
                            )),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Arc::new(moved.local.clone()),
                        right: Arc::new(with_const_value(
                            right,
                            box_value(merged, &const_value_of(right)),
                        )),
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }

            // 另一侧也带常数偏移：k + d op e ± c 写成 k op e ± (c - d)，两边的常数约掉（LFTR 写回的上界一侧带着偏移，
            // g2 ScreenSpaceOutline 的 `for (j = 2; j < count + 1; j++) { … list[j - 1] … }` 定基成 `for (j = 1; j < count; j++)`）。
            if let Some(shifted_counter) = delta(left, counter_id)
                && let SemanticExpressionKind::Binary {
                    operator: bound_op,
                    left: bound_left,
                    right: extra,
                } = &right.kind
                && matches!(bound_op.as_ref(), "+" | "-")
                && matches!(extra.kind, SemanticExpressionKind::Constant { .. })
                && !reads_arc(bound_left, counter_id)
                && let Some(extra_value) = SemanticConstants::try_int64(extra)
            {
                let rest = if bound_op.as_ref() == "+" {
                    extra_value.wrapping_sub(shifted_counter.delta)
                } else {
                    extra_value
                        .wrapping_neg()
                        .wrapping_sub(shifted_counter.delta)
                };
                if rest == 0 {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: Arc::new(shifted_counter.local.clone()),
                            right: bound_left.clone(),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
                if rest != i64::MIN
                    && let Some(abs_rest) = fit(rest.abs(), &self.integer)
                {
                    return Arc::new(SemanticExpression {
                        kind: SemanticExpressionKind::Binary {
                            operator: operator.clone(),
                            left: Arc::new(shifted_counter.local.clone()),
                            right: Arc::new(SemanticExpression {
                                kind: SemanticExpressionKind::Binary {
                                    operator: Arc::from(if rest > 0 { "+" } else { "-" }),
                                    left: bound_left.clone(),
                                    right: Arc::new(with_const_value(
                                        extra,
                                        box_value(abs_rest, &const_value_of(extra)),
                                    )),
                                },
                                ty: right.ty.clone(),
                                evidence: right.evidence.clone(),
                            }),
                        },
                        ty: node.ty.clone(),
                        evidence: node.evidence.clone(),
                    });
                }
            }
        }

        // 相等比较两边同减一个常数仍是同一个真值（模运算下 k + d == c 当且仅当 k == c - d）：`if (j + 4 == 4)` 写成 `if (j == 0)`。
        if let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &node.kind
            && matches!(operator.as_ref(), "==" | "!=")
        {
            let on_left = delta(left, counter_id);
            let offset = on_left.clone().or_else(|| delta(right, counter_id));
            let compared: Option<&Arc<SemanticExpression>> = if on_left.is_some() {
                Some(right)
            } else {
                Some(left)
            };
            if let Some(found) = offset
                && let Some(compared_expr) = compared
                && matches!(compared_expr.kind, SemanticExpressionKind::Constant { .. })
                && let Some(value) = SemanticConstants::try_int64(compared_expr)
            {
                let new_value = box_value(
                    in_width_local(value.wrapping_sub(found.delta), &found.local),
                    &const_value_of(compared_expr),
                );
                return Arc::new(SemanticExpression {
                    kind: SemanticExpressionKind::Binary {
                        operator: operator.clone(),
                        left: Arc::new(found.local.clone()),
                        right: Arc::new(with_const_value(compared_expr, new_value)),
                    },
                    ty: node.ty.clone(),
                    evidence: node.evidence.clone(),
                });
            }
        }

        node
    }
}

/// C# `TryRebase`。
fn try_rebase(
    loop_stmt: &StructuredStatement,
    original: &StructuredStatement,
    scope: &Scope<'_>,
    before: &[StructuredStatement],
    following: &[StructuredStatement],
) -> Option<Rebased> {
    let StructuredStatement::For {
        initializer,
        condition,
        iterator,
        body,
        evidence: loop_evidence,
        extra_initializers,
        extra_iterators,
    } = loop_stmt
    else {
        return None;
    };
    let SemanticStatementKind::Assign {
        target: counter_target,
        value: start,
    } = &initializer.kind
    else {
        return None;
    };
    let counter_id = local_id(counter_target)?;
    let counter: SemanticExpression = (**counter_target).clone();
    let integer = match &counter.ty {
        TypeConstraint::Integer {
            width: 32 | 64,
            signedness,
            ..
        } if *signedness != Signedness::Unsigned => counter.ty.clone(),
        _ => return None,
    };
    if !is_step(iterator, counter_id) {
        return None;
    }
    let SemanticExpressionKind::Binary {
        operator: compare_op,
        left: compare_left,
        right: compare_right,
    } = &condition.kind
    else {
        return None;
    };
    if !matches!(compare_op.as_ref(), "<" | "<=" | ">" | ">=" | "!=") {
        return None;
    }
    if matches!(
        &compare_left.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    ) || matches!(
        &compare_right.ty,
        TypeConstraint::Integer {
            signedness: Signedness::Unsigned,
            ..
        }
    ) {
        return None;
    }
    // (shift, bound)：条件一侧带偏移，或计数器本身在条件里、偏移在体里出现最多处。
    let (shift, bound): (i64, Arc<SemanticExpression>) =
        if let Some(left_shift) = offset(compare_left, counter_id) {
            (left_shift, compare_right.clone())
        } else if let Some(right_shift) = offset(compare_right, counter_id) {
            (right_shift, compare_left.clone())
        } else if is_counter(compare_left, counter_id)
            && let Some(from_left) = body_shift(body, counter_id)
        {
            (from_left, compare_right.clone())
        } else if is_counter(compare_right, counter_id)
            && let Some(from_right) = body_shift(body, counter_id)
        {
            (from_right, compare_left.clone())
        } else {
            return None;
        };
    if reads_arc(&bound, counter_id) {
        return None;
    }
    if StructuredLocalWrites::writes(body, counter_id) {
        return None;
    }
    let counts_differ = scope.counts.get(&counter_id).copied().unwrap_or(0)
        != StructuredExpressionWalk::count_locals(loop_stmt)
            .get(&counter_id)
            .copied()
            .unwrap_or(0);
    if counts_differ
        && scope.liveness.live_after(original, counter_id)
        && !following_reads_rewritable(counter_id, loop_stmt, before, following, scope)
    {
        return None;
    }
    if has_jump(body) {
        return None;
    }
    if StructuredExpressionWalk::all(body)
        .iter()
        .any(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
    {
        return None;
    }
    let rebased_start = rebased_start(start, shift, &counter, &integer)?;

    let map = RebaseMap {
        counter: counter.clone(),
        shift,
        integer: integer.clone(),
    };
    let condition_mapped =
        CoreSemanticExpressionMap::map(condition.clone(), &|node| map.apply(node));
    let body_mapped = StructuredExpressionMap::map(
        body,
        &|node| map.apply(node),
        None::<&fn(&SemanticStatement) -> SemanticStatement>,
    );
    // 改完从 0 数、条件也干净了（`for (int j = 1; j - 1 < n; j++) { a[j - 1] … a[j] … }` → `for (j = 0; j < n; j++) { a[j] … a[j + 1] … }`）：
    // 带偏移的读哪怕多几处也是源码的写法。
    let bare = StructuredStatement::Block {
        statements: Arc::from([] as [StructuredStatement; 0]),
        evidence: body.evidence().clone(),
    };
    // 已经从 0 数、条件也干净（`for (j = 0; j < n; j++) { a[j] … a[j + 1] … }`）：体里 j + 1 再多也是源码的写法，挪了条件反而带上偏移。
    if SemanticConstants::try_int64(start) == Some(0) && offsets(condition, &bare, counter_id) == 0
    {
        return None;
    }
    let from_zero = SemanticConstants::try_int64(&rebased_start) == Some(0)
        && offsets(&condition_mapped, &bare, counter_id) == 0
        // 体里一处带偏移的读都没有时（变量本身传了出去）没有 j - 1 可省，不改基准。
        && offsets(condition, body, counter_id) > offsets(condition, &bare, counter_id);
    if !from_zero
        && offsets(&condition_mapped, &body_mapped, counter_id)
            >= offsets(condition, body, counter_id)
    {
        return None;
    }

    let live = counts_differ && scope.liveness.live_after(original, counter_id);
    let new_initializer = SemanticStatement {
        kind: SemanticStatementKind::Assign {
            target: counter_target.clone(),
            value: rebased_start.clone(),
        },
        evidence: initializer.evidence.clone(),
    };
    let new_body = without_counter_copy(&body_mapped, &counter, scope);
    Some(Rebased {
        loop_stmt: StructuredStatement::For {
            initializer: new_initializer,
            condition: condition_mapped,
            iterator: iterator.clone(),
            body: Box::new(new_body),
            evidence: loop_evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        },
        loop_initializer_value: rebased_start,
        after: if live { Some(map) } else { None },
    })
}

/// <summary>
/// 定基后体的顶层只剩一句计数器的拷贝 `index = i`（原来是 `index = i - 1`）：index 在整个方法里只出现在这条 for 的体里、
/// 只有这一次定义、这句之前没被读，计数器在体里又不被写——读 index 就是读 i，换掉、拷贝删掉（源码 `list[i]`）。
/// </summary>
fn without_counter_copy(
    body: &StructuredStatement,
    counter: &SemanticExpression,
    scope: &Scope<'_>,
) -> StructuredStatement {
    let StructuredStatement::Block {
        statements,
        evidence: body_evidence,
    } = body
    else {
        return body.clone();
    };
    let counter_id = match local_id(counter) {
        Some(id) => id,
        None => return body.clone(),
    };
    let at = match statements.iter().position(|statement| {
        matches!(statement, StructuredStatement::Semantic { .. })
            && match statement {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { target, value },
                            ..
                        },
                    ..
                } => {
                    matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && local_id(value) == Some(counter_id)
                }
                _ => false,
            }
    }) {
        Some(position) => position,
        None => return body.clone(),
    };
    let copy_target: SemanticExpression = match &statements[at] {
        StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, .. },
                    ..
                },
            ..
        } => (**target).clone(),
        _ => return body.clone(),
    };
    let copy_id = match local_id(&copy_target) {
        Some(id) => id,
        None => return body.clone(),
    };
    let (copy_width, copy_signed, copy_char) = match &copy_target.ty {
        TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } => (*width, *signedness, *is_character),
        _ => return body.clone(),
    };
    let (counter_width, counter_signed, counter_char) = match &counter.ty {
        TypeConstraint::Integer {
            width,
            signedness,
            is_character,
            ..
        } => (*width, *signedness, *is_character),
        _ => return body.clone(),
    };
    if copy_width != counter_width || copy_signed != counter_signed || copy_char != counter_char {
        return body.clone();
    }
    if scope.counts.get(&copy_id).copied().unwrap_or(0)
        != StructuredExpressionWalk::count_locals(body)
            .get(&copy_id)
            .copied()
            .unwrap_or(0)
    {
        return body.clone();
    }
    let rest_statements: Vec<StructuredStatement> = statements
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != at)
        .map(|(_, statement)| statement.clone())
        .collect();
    let rest_without = StructuredStatement::Block {
        statements: Arc::from(rest_statements.clone()),
        evidence: body_evidence.clone(),
    };
    if StructuredLocalWrites::writes(&rest_without, copy_id) {
        return body.clone();
    }
    if statements[..at]
        .iter()
        .any(|statement| StructuredExpressionWalk::count_locals(statement).contains_key(&copy_id))
    {
        return body.clone();
    }
    let rest = StructuredStatementFactory::block(rest_statements);
    StructuredExpressionMap::map(
        &rest,
        &|node| {
            if local_id(&node) == Some(copy_id) {
                Arc::new(counter.clone())
            } else {
                node
            }
        },
        None::<&fn(&SemanticStatement) -> SemanticStatement>,
    )
}

/// <summary>
/// 定基后的初值：常数初值加 e（放不进计数器的宽度就不改，int 计数器的初值仍得是 int）；别的初值写成 `初值 ± e`，
/// 初值本身是 `x ± c` 时并进那个常数。
/// </summary>
fn rebased_start(
    start: &Arc<SemanticExpression>,
    shift: i64,
    counter: &SemanticExpression,
    integer: &TypeConstraint,
) -> Option<Arc<SemanticExpression>> {
    let width = match integer {
        TypeConstraint::Integer { width, .. } => *width,
        _ => return None,
    };
    if let SemanticExpressionKind::Constant {
        value: constant_value,
        ..
    } = &start.kind
    {
        let first = SemanticConstants::try_int64(start)?;
        let fitted = fit(in_width(first, width).wrapping_add(shift), integer)?;
        return Some(Arc::new(with_const_value(
            start,
            box_value(fitted, constant_value),
        )));
    }

    if let SemanticExpressionKind::Binary {
        operator,
        left,
        right: amount,
    } = &start.kind
        && matches!(operator.as_ref(), "+" | "-")
        && matches!(amount.kind, SemanticExpressionKind::Constant { .. })
        && let Some(already) = SemanticConstants::try_int64(amount)
    {
        let base = if operator.as_ref() == "+" {
            in_width(already, width)
        } else {
            in_width(already, width).wrapping_neg()
        };
        let total = base.wrapping_add(shift);
        if total == 0 {
            return Some(left.clone());
        }
        // C# `Math.Abs(total)` 在 total == long.MinValue 时抛溢出；此处以返回 None 代替（见文件头 NOTE(port)）。
        let magnitude = fit(total.wrapping_abs(), integer)?;
        if total == i64::MIN {
            return None;
        }
        return Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if total > 0 { "+" } else { "-" }),
                left: left.clone(),
                right: Arc::new(with_const_value(
                    amount,
                    box_value(magnitude, &const_value_of(amount)),
                )),
            },
            ty: start.ty.clone(),
            evidence: start.evidence.clone(),
        }));
    }

    Some(Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(if shift > 0 { "+" } else { "-" }),
            left: start.clone(),
            right: literal(shift.wrapping_abs(), counter),
        },
        ty: start.ty.clone(),
        evidence: start.evidence.clone(),
    }))
}

fn is_counter(side: &SemanticExpression, counter: i32) -> bool {
    local_id(side) == Some(counter)
}

/// <summary>
/// 条件里计数器不带偏移时，体里读计数器出现最多的那个非零偏移；要有一处在体的顶层语句里（每一圈都算），否则不定基。
/// </summary>
fn body_shift(body: &StructuredStatement, counter: i32) -> Option<i64> {
    // offsets：各非零偏移按出现次数分组（C# GroupBy 首现序 + OrderByDescending(Count).ThenBy(Abs) 稳定排序）。
    let mut groups: Vec<(i64, i32)> = Vec::new();
    for node in StructuredExpressionWalk::all(body) {
        if let Some(found) = delta(&node, counter)
            && found.delta != 0
        {
            if let Some(entry) = groups.iter_mut().find(|(key, _)| *key == found.delta) {
                entry.1 += 1;
            } else {
                groups.push((found.delta, 1));
            }
        }
    }
    groups.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| (a.0 as i128).abs().cmp(&(b.0 as i128).abs()))
    });
    let ordered: Vec<i64> = groups.into_iter().map(|(key, _)| key).collect();

    let StructuredStatement::Block { statements, .. } = body else {
        return None;
    };
    let mut top_level: HashSet<i64> = HashSet::new();
    for statement in statements.iter() {
        let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        else {
            continue;
        };
        for node in khymics_core::ir::SemanticExpressionWalk::all_statement(semantic) {
            if let Some(found) = delta(&node, counter) {
                top_level.insert(found.delta);
            }
        }
    }
    let chosen = ordered
        .iter()
        .copied()
        .find(|candidate| top_level.contains(candidate))
        .unwrap_or(0);
    if chosen != 0 { Some(chosen) } else { None }
}

/// <summary>步进只是 `k = k ± 常数`（或 `k = 常数 + k`）：定基不改步长，原样留着。</summary>
fn is_step(iterator: &SemanticStatement, counter: i32) -> bool {
    let SemanticStatementKind::Assign { target, value } = &iterator.kind else {
        return false;
    };
    if local_id(target) != Some(counter) {
        return false;
    }
    match &value.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => {
            (local_id(left) == Some(counter)
                && matches!(right.kind, SemanticExpressionKind::Constant { .. }))
                || (operator.as_ref() == "+"
                    && matches!(left.kind, SemanticExpressionKind::Constant { .. })
                    && local_id(right) == Some(counter))
        }
        _ => false,
    }
}

/// <summary>`k + c` / `k - c` / `c + k` 里的常数偏移（带符号）；别的形状或偏移为 0 返回空。</summary>
fn offset(side: &SemanticExpression, counter: i32) -> Option<i64> {
    match delta(side, counter) {
        Some(found) if found.delta != 0 => Some(found.delta),
        _ => None,
    }
}

#[derive(Clone)]
struct DeltaFound {
    local: SemanticExpression,
    delta: i64,
}

fn delta(expression: &SemanticExpression, counter: i32) -> Option<DeltaFound> {
    match &expression.kind {
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if matches!(operator.as_ref(), "+" | "-") => {
            // k + c / k - c
            if let Some(id) = local_id(left)
                && id == counter
                && matches!(right.kind, SemanticExpressionKind::Constant { .. })
                && let Some(value) = SemanticConstants::try_int64(right)
            {
                let local: SemanticExpression = (**left).clone();
                let value = in_width_local(value, &local);
                return Some(DeltaFound {
                    local,
                    delta: if operator.as_ref() == "+" {
                        value
                    } else {
                        value.wrapping_neg()
                    },
                });
            }
            // c + k
            if operator.as_ref() == "+"
                && matches!(left.kind, SemanticExpressionKind::Constant { .. })
                && let Some(id) = local_id(right)
                && id == counter
                && let Some(value) = SemanticConstants::try_int64(left)
            {
                let local: SemanticExpression = (**right).clone();
                return Some(DeltaFound {
                    local: local.clone(),
                    delta: in_width_local(value, &local),
                });
            }
            None
        }
        _ => None,
    }
}

fn shifted(
    local: &SemanticExpression,
    delta_value: i64,
    ty: &TypeConstraint,
) -> Arc<SemanticExpression> {
    if delta_value == 0 {
        return Arc::new(local.clone());
    }
    if delta_value > 0 {
        return Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(local.clone()),
                right: literal(delta_value, local),
            },
            ty: ty.clone(),
            evidence: local.evidence.clone(),
        });
    }
    if delta_value == i64::MIN {
        return Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("+"),
                left: Arc::new(local.clone()),
                right: literal(delta_value, local),
            },
            ty: ty.clone(),
            evidence: local.evidence.clone(),
        });
    }
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from("-"),
            left: Arc::new(local.clone()),
            right: literal(delta_value.wrapping_neg(), local),
        },
        ty: ty.clone(),
        evidence: local.evidence.clone(),
    })
}

fn literal(value: i64, local: &SemanticExpression) -> Arc<SemanticExpression> {
    let const_value = if matches!(&local.ty, TypeConstraint::Integer { width: 32, .. })
        && (i32::MIN as i64..=i32::MAX as i64).contains(&value)
    {
        ConstValue::I32(value as i32)
    } else {
        ConstValue::I64(value)
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Constant {
            value: const_value,
            written_to_register: false,
        },
        ty: local.ty.clone(),
        evidence: local.evidence.clone(),
    })
}

/// <summary>
/// 常数按计数器的宽度读成有符号数：w 寄存器的 `mov w8, #-1` 落成的立即数是 `0xFFFFFFFF`，32 位计数器上就是 -1
/// （运算本来就按 2^32 取模，换成同余的小数值不改值）。
/// </summary>
fn in_width(value: i64, width: i32) -> i64 {
    if width == 32 {
        value as i32 as i64
    } else {
        value
    }
}

fn in_width_local(value: i64, local: &SemanticExpression) -> i64 {
    in_width(
        value,
        if matches!(&local.ty, TypeConstraint::Integer { width: 32, .. }) {
            32
        } else {
            64
        },
    )
}

/// <summary>定基后的初值放不进计数器的宽度就不改（int 计数器的初值仍得是 int）。</summary>
fn fit(value: i64, integer: &TypeConstraint) -> Option<i64> {
    let width = match integer {
        TypeConstraint::Integer { width, .. } => *width,
        _ => return None,
    };
    if width == 64 || (i32::MIN as i64..=i32::MAX as i64).contains(&value) {
        Some(value)
    } else {
        None
    }
}

fn box_value(value: i64, like: &ConstValue) -> ConstValue {
    match like {
        ConstValue::I32(_) => ConstValue::I32(value as i32),
        ConstValue::U32(_) if value >= 0 => ConstValue::U32(value as u32),
        ConstValue::U64(_) if value >= 0 => ConstValue::U64(value as u64),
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

fn has_jump(statement: &StructuredStatement) -> bool {
    if matches!(
        statement,
        StructuredStatement::Label { .. } | StructuredStatement::Goto { .. }
    ) {
        return true;
    }

    // 块的「子块」就是它自己：直接看里面的语句。
    if let StructuredStatement::Block { statements, .. } = statement {
        return statements.iter().any(has_jump);
    }

    let found = Cell::new(false);
    let _ = StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
        if has_jump(child) {
            found.set(true);
        }
        child.clone()
    });
    found.get()
}

fn reads_arc(expression: &Arc<SemanticExpression>, counter: i32) -> bool {
    khymics_core::ir::SemanticExpressionWalk::all(Some(expression))
        .iter()
        .any(|node| local_id(node) == Some(counter))
}

/// <summary>条件与体里带常数偏移的计数器读（`k ± c`）有几处。</summary>
fn offsets(condition: &Arc<SemanticExpression>, body: &StructuredStatement, counter: i32) -> i32 {
    let in_condition = khymics_core::ir::SemanticExpressionWalk::all(Some(condition))
        .iter()
        .filter(|node| delta(node, counter).is_some())
        .count() as i32;
    let in_body = StructuredExpressionWalk::all(body)
        .iter()
        .filter(|node| delta(node, counter).is_some())
        .count() as i32;
    in_condition + in_body
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}
