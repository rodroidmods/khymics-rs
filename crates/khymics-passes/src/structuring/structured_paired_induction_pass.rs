//! Port of `Khymics.Decompiler/Structuring/StructuredPairedInductionPass.cs` (640 lines):
//! 与下标并行走的字节偏移写回下标。LLVM 的强度削弱给 `arr[i]` 另起一个每圈加一个元素宽的偏移 p，下标 i 只留给循环条件：
//! CardsObject 的 `p = 32; i = -1; while (true) { i++; if (i >= _cards.Length) break; OpenCard(_cards[(int)((p - 32) / 24)].CardObject); p += 24; }`，
//! 源码 `for (int i = 0; i < _cards.Length; i++) OpenCard(_cards[i].CardObject);`。
//!
//! p 与 i 在循环里各只在顶层写一次（`p = p + a`、`i = i ± 1`，常数步长），循环前同一块里最近的写是常数初值，循环里没有
//! 标签（别处带着别的值跳进来），continue 不跳过步进（它所在那句之后没有步进；for 的步进照走），也没有 lambda 读它们。
//! goto 只会跳出（里面没有标签），与 break 一样不碍事。于是每圈同一位置上两者走过的步数只差这一圈里谁先走：
//! 第 u 句里 n_p = n_i + [p 的步进在 u 之前] − [i 的步进在 u 之前]（条件在每圈开头或结尾求值，差为 0），
//! `(p − c) / |a|`（|a| 是 2 的幂时也写成 `>>`）就是 i 的仿射式 `±i + K`——初值之差 p0 − c 被 |a| 整除时才算，
//! 那样每一圈 p − c 都是 |a| 的整数倍，除法是精确的。与常数比相等的 `p == K`（LSR 把 `i == 0` 也改成了比偏移）同样写成比 i。写回之后 p 只剩初值和步进时一并删掉。判据只看初值、步长、语句次序和用法，不看名字。
//!
//! 同步走的拷贝计数器 d 同理：与 i 步长相同、各在顶层走一次，进循环时 d − i 是循环里不变的 K（循环前 `d = i + E`，或 `d = E` 而 i 的初值是常数 c，
//! K = E − c；E 只读常量、形参与循环里不写的局部），第 u 句处 d 就是 `i + K + a·Δ(u)`。CameraBloom 的
//! `num5 = num4 + 1; while (num4 >= 0) { num6 = num5; num5--; …; num4--; }` 成 `num6 = num4 + 1`（源码 `bloomPyramid[i + 1]`），
//! 高半字计数器写回之后的 TMP_TextSelector_A `index = first; for (i = 0; …; i++) { …info[index]…; index++; }` 成 `info[first + i]`。
//!
//! C# 类声明为 `public sealed class StructuredPairedInductionPass : IStructuredResugaringPass`
//! （无 `IControlFlowRewrite` 标记），故 Rust 只实现 `IStructuredResugaringPass`；内嵌的
//! `Rewriter` / `Cursor` / `Iteration` / `Relation` / `Lockstep` 记录收成同文件私有类型。
//!
//! NOTE(port): C# 写回后删初值 / 步进用按引用相等的 `HashSet<object>`（`dead`）；Rust 语句是值，
//! `Remove` 以结构相等（`PartialEq`）匹配 `dead` 列表。`counts == 3 * group.Count()` 的守卫保证
//! 该偏移在全树里除初值、步进与步进里的一次读外别无出现，结构相等的误伤面与原判据同界。
//! C# `Rewrite` 的 `Substitution` 委托带 `ref bool found`；Rust 侧以 `Cell<bool>` 传递。
//! `long` 溢出处用 `wrapping_*` / `i128`（`Compared` 的 `(Int128)` 中间量）对齐。

use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;

use indexmap::IndexMap;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredPairedInductionPass`（`IStructuredResugaringPass`）。
pub struct StructuredPairedInductionPass;

impl Default for StructuredPairedInductionPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredPairedInductionPass {
    pub fn new() -> Self {
        Self
    }
}

/// C# `Cursor(Id, Initial, Step)` 记录。
#[derive(Clone)]
struct Cursor {
    id: i32,
    initial: StructuredStatement,
    step: StructuredStatement,
}

/// <summary>一圈里的顶层语句（for 的步进算最后一句）与条件在圈里的位置。</summary>
struct Iteration {
    items: Vec<StructuredStatement>,
    #[allow(dead_code)] // C# record component mirror; Rust port uses condition_at only
    condition: Arc<SemanticExpression>,
    condition_at: i32,
}

impl IStructuredResugaringPass for StructuredPairedInductionPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let mut rewriter = Rewriter {
            cursors: Vec::new(),
        };
        let rewritten = rewriter.block(&body);
        if rewriter.cursors.is_empty() {
            return body;
        }

        // 偏移只剩初值和步进（每个循环各写一次初值、写一次步进、步进里再读一次；尾部复制出的副本各算一份）：整个删掉。
        let counts = StructuredExpressionWalk::count_locals(&rewritten);
        let mut groups: IndexMap<i32, Vec<&Cursor>> = IndexMap::new();
        for cursor in rewriter.cursors.iter() {
            groups.entry(cursor.id).or_default().push(cursor);
        }
        let mut dead: Vec<StructuredStatement> = Vec::new();
        for (id, group) in groups.iter() {
            if counts.get(id).copied().unwrap_or(0) == 3 * group.len() as i32 {
                for cursor in group.iter() {
                    dead.push(cursor.initial.clone());
                    dead.push(cursor.step.clone());
                }
            }
        }
        if dead.is_empty() {
            Box::new(rewritten)
        } else {
            Box::new(remove(&rewritten, &dead))
        }
    }
}

/// C# `Rewriter` 类。
struct Rewriter {
    cursors: Vec<Cursor>,
}

/// 一处顶层步进：位置、步长、局部（值）。
#[derive(Clone)]
struct StepInfo {
    position: usize,
    amount: i64,
    local: SemanticExpression,
}

impl Rewriter {
    fn block(&mut self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements: block_statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut statements: Vec<StructuredStatement> = block_statements
            .iter()
            .map(|statement| self.statement(statement))
            .collect();
        for index in 0..statements.len() {
            if let Some(paired) = self.pair(&statements, index) {
                statements[index] = paired;
            }
        }
        if statements == block_statements.as_ref() {
            block.clone()
        } else {
            StructuredStatement::Block {
                statements: Arc::from(statements),
                evidence: evidence.clone(),
            }
        }
    }

    fn statement(&mut self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(self.block(then)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(self.block(otherwise))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.block(body)),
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
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                body: Box::new(self.block(body)),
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
                                evidence: case_evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(self.block(body)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.block(default)),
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
                body: Box::new(self.block(body)),
                handler: Box::new(self.block(handler)),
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

    fn pair(
        &mut self,
        statements: &[StructuredStatement],
        index: usize,
    ) -> Option<StructuredStatement> {
        let loop_stmt = &statements[index];
        let iteration = iteration_of(loop_stmt)?;
        if entries(loop_stmt) {
            return None;
        }

        // continue 跳过它所在那句之后的步进（for 的步进照走）；两个步进都在它前面时不受影响。
        let continues: Vec<usize> = iteration
            .items
            .iter()
            .enumerate()
            .filter(|(_, item)| continues_in(item))
            .map(|(position, _)| position)
            .collect();
        let for_step: Option<usize> = if matches!(loop_stmt, StructuredStatement::For { .. }) {
            iteration.items.len().checked_sub(1)
        } else {
            None
        };
        let survives = |step_at: usize| -> bool {
            Some(step_at) == for_step || continues.iter().all(|at| step_at < *at)
        };

        let mut steps: IndexMap<i32, StepInfo> = IndexMap::new();
        let mut repeated: HashSet<i32> = HashSet::new();
        for position in 0..iteration.items.len() {
            let Some(step) = step_of(&iteration.items[position]) else {
                continue;
            };
            let id = local_id(&step.local).unwrap_or(i32::MIN);
            if steps.contains_key(&id) {
                repeated.insert(id);
            } else {
                steps.insert(
                    id,
                    StepInfo {
                        position,
                        amount: step.amount,
                        local: step.local,
                    },
                );
            }
        }

        // 步进之外一圈里再有写（含按引用传出）、有 lambda 读它，就不是规则的归纳变量。for 的初始化在圈外，不算。
        let regular: Vec<(i32, StepInfo)> = steps
            .into_iter()
            .filter(|(id, _)| {
                !repeated.contains(id)
                    && iteration
                        .items
                        .iter()
                        .map(|statement| writes(statement, *id))
                        .sum::<i32>()
                        == 1
                    && !iteration
                        .items
                        .iter()
                        .any(|statement| lambda_reads(statement, *id))
            })
            .collect();

        let initial: Option<(i32, i64)> = match loop_stmt {
            StructuredStatement::For {
                initializer:
                    SemanticStatement {
                        kind: SemanticStatementKind::Assign { target, value },
                        ..
                    },
                ..
            } if matches!(value.kind, SemanticExpressionKind::Constant { .. }) => {
                match SemanticConstants::try_int64(value) {
                    Some(declared_start) => match local_id(target) {
                        Some(id) => Some((id, declared_start)),
                        None => None,
                    },
                    None => None,
                }
            }
            _ => None,
        };

        for (cursor_id, cursor) in regular.iter() {
            // 偏移的步进是 for 的步进时删不掉它，也不动。
            if cursor.amount.wrapping_abs() < 2
                || Some(cursor.position) == for_step
                || !survives(cursor.position)
            {
                continue;
            }
            let Some((cursor_start_value, cursor_start_statement)) =
                initial_value(statements, index, *cursor_id)
            else {
                continue;
            };
            for (index_id, counter) in regular.iter() {
                if *index_id == *cursor_id || counter.amount == 0 || !survives(counter.position) {
                    continue;
                }
                let index_start: i64 = match initial {
                    Some((own_id, own_value)) if own_id == *index_id => own_value,
                    _ => match initial_value(statements, index, *index_id) {
                        Some((value, _)) => value,
                        None => continue,
                    },
                };
                let relation = Relation {
                    cursor: *cursor_id,
                    cursor_start: cursor_start_value,
                    cursor_step: cursor.amount,
                    cursor_at: cursor.position as i32,
                    index_local: counter.local.clone(),
                    index_start,
                    index_step: counter.amount,
                    index_at: counter.position as i32,
                };
                if let Some(rewritten) = rewrite_loop(
                    loop_stmt,
                    &iteration,
                    cursor.position,
                    counter.position,
                    &|expression, position, found| relation.substitute(expression, position, found),
                ) {
                    self.cursors.push(Cursor {
                        id: *cursor_id,
                        initial: cursor_start_statement.clone(),
                        step: iteration.items[cursor.position].clone(),
                    });
                    return Some(rewritten);
                }
            }
        }

        // 同步走的拷贝计数器：步长与 i 相同（逐个走），读处写成 i 加上进循环时的差。
        for (copy_id, copy) in regular.iter() {
            if Some(copy.position) == for_step || !survives(copy.position) {
                continue;
            }
            for (index_id, counter) in regular.iter() {
                if *index_id == *copy_id
                    || counter.amount != copy.amount
                    || !survives(counter.position)
                {
                    continue;
                }
                let Some((difference, origin)) = difference_of(
                    statements,
                    index,
                    loop_stmt,
                    &copy.local,
                    &counter.local,
                    initial,
                ) else {
                    continue;
                };
                let relation = Lockstep {
                    copy: *copy_id,
                    copy_at: copy.position as i32,
                    index_local: counter.local.clone(),
                    index_at: counter.position as i32,
                    step_amount: copy.amount,
                    difference,
                };
                if let Some(rewritten) = rewrite_loop(
                    loop_stmt,
                    &iteration,
                    copy.position,
                    counter.position,
                    &|expression, position, found| relation.substitute(expression, position, found),
                ) {
                    self.cursors.push(Cursor {
                        id: *copy_id,
                        initial: origin,
                        step: iteration.items[copy.position].clone(),
                    });
                    return Some(rewritten);
                }
            }
        }

        None
    }
}

/// <summary>
/// 进循环时拷贝计数器 d 与 i 的差 K：循环前同一块里最近一次写 d 是 `d = i` / `d = i + E` / `d = E + i` / `d = i - c`（那之后到循环 i 不再被写），
/// 或 `d = E` 而 i 的初值是常数 c（K = E − c）。E 只读常量、形参与循环里、初值之后都不写的局部，运算不会抛——读处每圈重新求值它。
/// i 不比 d 窄：关系在 d 的宽度上（模 2^w）成立，i 更宽时取它的低位也一样（高半字计数器收窄成 int 之后，LLVM 的循环变量常还是 64 位）；
/// d 更宽时 i 会先回绕，不收。给回 K 与那句初值。
/// </summary>
fn difference_of(
    statements: &[StructuredStatement],
    at: usize,
    loop_stmt: &StructuredStatement,
    copy: &SemanticExpression,
    index: &SemanticExpression,
    initial: Option<(i32, i64)>,
) -> Option<(Arc<SemanticExpression>, StructuredStatement)> {
    let copy_id = local_id(copy)?;
    let index_id = local_id(index)?;
    let width = match &copy.ty {
        TypeConstraint::Integer { width, .. } => *width,
        _ => return None,
    };
    let other = match &index.ty {
        TypeConstraint::Integer { width, .. } => *width,
        _ => return None,
    };
    if width > other {
        return None;
    }

    let mut position: i32 = at as i32 - 1;
    while position >= 0 {
        let statement = &statements[position as usize];
        if let StructuredStatement::Semantic { .. } = statement
            && assign_target_local_id(statement) == Some(copy_id)
        {
            break;
        }
        if entries(statement) || writes(statement, copy_id) > 0 {
            return None;
        }
        position -= 1;
    }
    if position < 0 {
        return None;
    }
    let statement = statements[position as usize].clone();
    let value: Arc<SemanticExpression> = match &statement {
        StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { value, .. },
                    ..
                },
            ..
        } => value.clone(),
        _ => return None,
    };
    let between: Vec<&StructuredStatement> =
        statements[(position as usize + 1)..at].iter().collect();
    let unchanged = |expression: &Arc<SemanticExpression>| -> bool {
        invariant(expression)
            && SemanticExpressionWalk::all(Some(expression))
                .iter()
                .filter(|node| matches!(node.kind, SemanticExpressionKind::Local { .. }))
                .all(|local| {
                    let id = local_id(local).unwrap_or(i32::MIN);
                    writes(loop_stmt, id) == 0 && between.iter().all(|item| writes(item, id) == 0)
                })
    };
    let constant = |number: i64| -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: if width <= 32 {
                    ConstValue::I32(number as i32)
                } else {
                    ConstValue::I64(number)
                },
                written_to_register: false,
            },
            ty: copy.ty.clone(),
            evidence: value.evidence.clone(),
        })
    };
    let difference: Option<Arc<SemanticExpression>> = match &value.kind {
        SemanticExpressionKind::Local { id, .. } if *id == index_id => Some(constant(0)),
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" && local_id(left) == Some(index_id) && unchanged(right) => {
            Some(right.clone())
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "-"
            && local_id(left) == Some(index_id)
            && matches!(right.kind, SemanticExpressionKind::Constant { .. }) =>
        {
            match SemanticConstants::try_int64(right) {
                Some(subtracted) => Some(constant(subtracted.wrapping_neg())),
                None => None,
            }
        }
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } if operator.as_ref() == "+" && local_id(right) == Some(index_id) && unchanged(left) => {
            Some(left.clone())
        }
        _ => None,
    };
    if let Some(difference) = difference {
        // 初值读的是 i 当时的值：那之后到循环 i 不再被写（for 的初始化也不重置它；中间的标签上面已经挡住）。
        let reset_by_for = matches!(loop_stmt, StructuredStatement::For { initializer: SemanticStatement { kind: SemanticStatementKind::Assign { target, .. }, .. }, .. } if local_id(target) == Some(index_id));
        if between.iter().all(|item| writes(item, index_id) == 0) && !reset_by_for {
            return Some((difference, statement));
        }
        return None;
    }

    let start_const: i64 = match initial {
        Some((own_id, own_value)) if own_id == index_id => own_value,
        _ => initial_value(statements, at, index_id)?.0,
    };
    // 读到 i 的初值（`d = i * 2`）过不了 Unchanged：i 在循环里有步进。
    if !unchanged(&value) {
        return None;
    }
    if start_const == 0 {
        return Some((value.clone(), statement));
    }
    if matches!(value.kind, SemanticExpressionKind::Constant { .. })
        && let Some(number) = SemanticConstants::try_int64(&value)
    {
        return Some((constant(number.wrapping_sub(start_const)), statement));
    }
    Some((
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from(if start_const > 0 { "-" } else { "+" }),
                left: value.clone(),
                right: constant(start_const.wrapping_abs()),
            },
            ty: copy.ty.clone(),
            evidence: value.evidence.clone(),
        }),
        statement,
    ))
}

/// <summary>只读常量、形参、局部，二元运算不会抛（整数除法 / 取余除外）：每圈重新求值看不出差别。</summary>
fn invariant(expression: &SemanticExpression) -> bool {
    match &expression.kind {
        SemanticExpressionKind::Constant { .. }
        | SemanticExpressionKind::Parameter { .. }
        | SemanticExpressionKind::Local { .. } => true,
        SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } => {
            !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                && invariant(left)
                && invariant(right)
        }
        _ => false,
    }
}

/// C# `Substitution` 委托（带 `ref bool found`，Rust 以 `Cell<bool>` 表）。
type Substitution<'a> =
    &'a dyn Fn(Arc<SemanticExpression>, i32, &Cell<bool>) -> Arc<SemanticExpression>;

/// <summary>按语句位置改写（两个步进那两句不动）；一处都没写就返回 null。</summary>
fn rewrite_loop(
    loop_stmt: &StructuredStatement,
    iteration: &Iteration,
    cursor_at: usize,
    index_at: usize,
    substitute: Substitution<'_>,
) -> Option<StructuredStatement> {
    let found = Cell::new(false);
    let condition_mapped = |condition: &Arc<SemanticExpression>| -> Arc<SemanticExpression> {
        SemanticExpressionMap::map(condition.clone(), &|expression| {
            substitute(expression, iteration.condition_at, &found)
        })
    };
    let body_mapped = |body: &StructuredStatement| -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = body
        else {
            return body.clone();
        };
        StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .enumerate()
                    .map(|(position, item)| {
                        if position == cursor_at || position == index_at {
                            item.clone()
                        } else {
                            StructuredExpressionMap::map(
                                item,
                                &|expression| substitute(expression, position as i32, &found),
                                None::<&fn(&SemanticStatement) -> SemanticStatement>,
                            )
                        }
                    })
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    };
    let rewritten = match loop_stmt {
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition_mapped(condition),
            body: Box::new(body_mapped(body)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(body_mapped(body)),
            condition: condition_mapped(condition),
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
            initializer: initializer.clone(),
            condition: condition_mapped(condition),
            iterator: iterator.clone(),
            body: Box::new(body_mapped(body)),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        },
        _ => loop_stmt.clone(),
    };
    if found.get() { Some(rewritten) } else { None }
}

fn iteration_of(loop_stmt: &StructuredStatement) -> Option<Iteration> {
    match loop_stmt {
        StructuredStatement::While {
            condition, body, ..
        } => {
            let StructuredStatement::Block { statements, .. } = body.as_ref() else {
                return None;
            };
            Some(Iteration {
                items: statements.iter().cloned().collect(),
                condition: condition.clone(),
                condition_at: -1,
            })
        }
        StructuredStatement::DoWhile {
            body, condition, ..
        } => {
            let StructuredStatement::Block { statements, .. } = body.as_ref() else {
                return None;
            };
            Some(Iteration {
                items: statements.iter().cloned().collect(),
                condition: condition.clone(),
                condition_at: statements.len() as i32,
            })
        }
        StructuredStatement::For {
            condition,
            iterator,
            body,
            ..
        } => {
            let StructuredStatement::Block { statements, .. } = body.as_ref() else {
                return None;
            };
            let mut items: Vec<StructuredStatement> = statements.iter().cloned().collect();
            items.push(StructuredStatement::Semantic {
                statement: iterator.clone(),
                evidence: iterator.evidence.clone(),
            });
            Some(Iteration {
                items,
                condition: condition.clone(),
                condition_at: -1,
            })
        }
        _ => None,
    }
}

/// <summary>
/// p = p0 + a·n_p，i = i0 + b·n_i（|b| 是游标每圈跨过的元素数，逐元素走时 b = ±1）。位置 u 上 n_p = n_i + Δ(u)，
/// Δ(u) = [p 的步进在 u 之前] − [i 的步进在 u 之前]。
/// </summary>
struct Relation {
    cursor: i32,
    cursor_start: i64,
    cursor_step: i64,
    cursor_at: i32,
    index_local: SemanticExpression,
    index_start: i64,
    index_step: i64,
    index_at: i32,
}

impl Relation {
    fn substitute(
        &self,
        expression: Arc<SemanticExpression>,
        position: i32,
        found: &Cell<bool>,
    ) -> Arc<SemanticExpression> {
        let delta = i64::from((self.cursor_at < position) as i32)
            - i64::from((self.index_at < position) as i32);
        if let Some(compared) = self.compared(&expression, delta) {
            found.set(true);
            return compared;
        }

        // 游标一圈可以跨好几颗元素（ProFlareBatch 的 p += 48 走 12 字节的 Vector3，下标 i += 4）：a = m·d，
        // 下标每圈走的元素数 |b| 正好是 |m| 时，(p − c) / d 就是 ±i + K。
        let (bias, divisor) = self.scaled(&expression);
        let (Some(bias), Some(divisor)) = (bias, divisor) else {
            return expression;
        };
        if self.cursor_step % divisor != 0
            || (self.cursor_step / divisor).unsigned_abs() != self.index_step.unsigned_abs()
            || self.cursor_start.wrapping_sub(bias) % divisor != 0
        {
            return expression;
        }

        // (p − c) / d = (p0 − c) / d + m·n_p，m = a / d；n_p = (i − i0) / b + Δ，斜率 m / b = ±1。
        let multiple = self.cursor_step / divisor;
        let slope = multiple / self.index_step;
        let offset = (self.cursor_start.wrapping_sub(bias)) / divisor
            - slope.wrapping_mul(self.index_start)
            + multiple.wrapping_mul(delta);
        found.set(true);
        self.affine(slope, offset, &expression)
    }

    /// <summary>
    /// `p == K` / `p != K`（K 是常数，哪边都行）：p = p0 + a·n_p，相等就是 n_p = (K − p0) / a——不整除时永远不等，不碰；
    /// n_p = b·(i − i0) + Δ，于是是 `i == i0 + b·((K − p0) / a − Δ)`（UINavbar 的 `num == 32` 是源码的 `i == 0`）。
    /// 算出的值放不进 i 的类型时也不碰。
    /// </summary>
    fn compared(
        &self,
        expression: &Arc<SemanticExpression>,
        delta: i64,
    ) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "==" | "!=") {
            return None;
        }
        let other: &Arc<SemanticExpression> = if local_id(left) == Some(self.cursor) {
            right
        } else if local_id(right) == Some(self.cursor) {
            left
        } else {
            return None;
        };
        if !matches!(other.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let target = SemanticConstants::try_int64(other)?;
        if ((target as i128 - self.cursor_start as i128) % self.cursor_step as i128) != 0 {
            return None;
        }
        let value = self.index_start as i128
            + self.index_step as i128
                * (((target as i128 - self.cursor_start as i128) / self.cursor_step as i128)
                    - delta as i128);
        let (lowest, highest): (i128, i128) = match &self.index_local.ty {
            TypeConstraint::Integer { width, .. } if *width <= 32 => {
                (i32::MIN as i128, i32::MAX as i128)
            }
            _ => (i64::MIN as i128, i64::MAX as i128),
        };
        if value < lowest || value > highest {
            return None;
        }
        Some(Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: operator.clone(),
                left: Arc::new(self.index_local.clone()),
                right: Arc::new(self.index_constant(value as i64, expression)),
            },
            ty: expression.ty.clone(),
            evidence: expression.evidence.clone(),
        }))
    }

    /// <summary>
    /// `(p − c) / d`、`(p + (−c)) / d`、`(p − c) >> k`（d = 2^k），偏移不带数组头时就是 `p / d`：返回 c 与 d。
    /// </summary>
    fn scaled(&self, expression: &Arc<SemanticExpression>) -> (Option<i64>, Option<i64>) {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return (None, None);
        };
        if !matches!(operator.as_ref(), "/" | ">>") {
            return (None, None);
        }
        let Some(right_value) = SemanticConstants::try_int64(right) else {
            return (None, None);
        };
        let bias: Option<i64> = if local_id(left) == Some(self.cursor) {
            Some(0)
        } else if let SemanticExpressionKind::Binary {
            operator: shifted_op,
            left: shifted_left,
            right: offset,
        } = &left.kind
            && matches!(shifted_op.as_ref(), "-" | "+")
            && local_id(shifted_left) == Some(self.cursor)
            && matches!(offset.kind, SemanticExpressionKind::Constant { .. })
        {
            match SemanticConstants::try_int64(offset) {
                Some(amount) => Some(if shifted_op.as_ref() == "-" {
                    amount
                } else {
                    amount.wrapping_neg()
                }),
                None => None,
            }
        } else {
            None
        };
        let divisor: Option<i64> = if operator.as_ref() == "/" {
            if right_value > 0 {
                Some(right_value)
            } else {
                None
            }
        } else if (0..63).contains(&right_value) {
            Some(1i64 << (right_value as u32))
        } else {
            None
        };
        (bias, divisor)
    }

    fn affine(
        &self,
        slope: i64,
        offset: i64,
        template: &Arc<SemanticExpression>,
    ) -> Arc<SemanticExpression> {
        if slope < 0 {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("-"),
                    left: Arc::new(self.index_constant(offset, template)),
                    right: Arc::new(self.index_local.clone()),
                },
                ty: self.index_local.ty.clone(),
                evidence: template.evidence.clone(),
            });
        }
        if offset == 0 {
            return Arc::new(self.index_local.clone());
        }
        if offset > 0 {
            return Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: Arc::new(self.index_local.clone()),
                    right: Arc::new(self.index_constant(offset, template)),
                },
                ty: self.index_local.ty.clone(),
                evidence: template.evidence.clone(),
            });
        }
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("-"),
                left: Arc::new(self.index_local.clone()),
                right: Arc::new(self.index_constant(offset.wrapping_neg(), template)),
            },
            ty: self.index_local.ty.clone(),
            evidence: template.evidence.clone(),
        })
    }

    /// <summary>按 i 的类型写的常数。</summary>
    fn index_constant(&self, value: i64, template: &Arc<SemanticExpression>) -> SemanticExpression {
        let const_value = match &self.index_local.ty {
            TypeConstraint::Integer { width, .. } if *width <= 32 => ConstValue::I32(value as i32),
            _ => ConstValue::I64(value),
        };
        SemanticExpression {
            kind: SemanticExpressionKind::Constant {
                value: const_value,
                written_to_register: false,
            },
            ty: self.index_local.ty.clone(),
            evidence: template.evidence.clone(),
        }
    }
}

/// <summary>
/// 拷贝计数器 d 与 i 每圈各走一次、步长都是 `Step`：第 u 句处 d − i = K + Step·Δ(u)，
/// Δ(u) = [d 的步进在 u 之前] − [i 的步进在 u 之前]（条件在每圈开头或结尾求值，差为 0）。K 是进循环时的差。
/// </summary>
struct Lockstep {
    copy: i32,
    copy_at: i32,
    index_local: SemanticExpression,
    index_at: i32,
    step_amount: i64,
    difference: Arc<SemanticExpression>,
}

impl Lockstep {
    fn substitute(
        &self,
        expression: Arc<SemanticExpression>,
        position: i32,
        found: &Cell<bool>,
    ) -> Arc<SemanticExpression> {
        if local_id(&expression) != Some(self.copy) {
            return expression;
        }
        let local_template: SemanticExpression = (*expression).clone();
        found.set(true);
        let offset = self.step_amount.wrapping_mul(
            i64::from((self.copy_at < position) as i32)
                - i64::from((self.index_at < position) as i32),
        );
        if matches!(
            self.difference.kind,
            SemanticExpressionKind::Constant { .. }
        ) && let Some(constant) = SemanticConstants::try_int64(&self.difference)
        {
            return plus(
                Arc::new(self.index_local.clone()),
                constant.wrapping_add(offset),
                &local_template,
            );
        }

        // 不是常数的差写在前面（源码多是 `first + i`）。按 d 的类型算（i 可以更宽，取低位）。
        plus(
            Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Binary {
                    operator: Arc::from("+"),
                    left: self.difference.clone(),
                    right: Arc::new(self.index_local.clone()),
                },
                ty: local_template.ty.clone(),
                evidence: local_template.evidence.clone(),
            }),
            offset,
            &local_template,
        )
    }
}

fn plus(
    root: Arc<SemanticExpression>,
    offset: i64,
    template: &SemanticExpression,
) -> Arc<SemanticExpression> {
    if offset == 0 {
        return root;
    }
    let abs_offset = offset.wrapping_abs();
    let const_value = match &template.ty {
        TypeConstraint::Integer { width, .. } if *width <= 32 => ConstValue::I32(abs_offset as i32),
        _ => ConstValue::I64(abs_offset),
    };
    Arc::new(SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from(if offset > 0 { "+" } else { "-" }),
            left: root,
            right: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: const_value,
                    written_to_register: false,
                },
                ty: template.ty.clone(),
                evidence: template.evidence.clone(),
            }),
        },
        ty: template.ty.clone(),
        evidence: template.evidence.clone(),
    })
}

/// <summary>顶层的 `x = x + C` / `x = C + x` / `x = x - C`（C 是非零整数常数）。</summary>
fn step_of(statement: &StructuredStatement) -> Option<StepInfo> {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, value },
                ..
            },
        ..
    } = statement
    else {
        return None;
    };
    let target_id = local_id(target)?;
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
    let (variable, amount) = if operator.as_ref() == "+"
        && matches!(left.kind, SemanticExpressionKind::Constant { .. })
    {
        (right, left)
    } else {
        (left, right)
    };
    if local_id(variable) != Some(target_id)
        || !matches!(amount.kind, SemanticExpressionKind::Constant { .. })
    {
        return None;
    }
    let amount_value = SemanticConstants::try_int64(amount)?;
    if amount_value == 0 {
        return None;
    }
    Some(StepInfo {
        position: 0,
        amount: if operator.as_ref() == "+" {
            amount_value
        } else {
            amount_value.wrapping_neg()
        },
        local: (**target).clone(),
    })
}

/// <summary>
/// 循环前同一块里最近一次写这个局部：得是常数赋值，而且它到循环之间没有别的写、没有标签 / goto（不然别处可能带着别的值跳进来）。
/// </summary>
fn initial_value(
    statements: &[StructuredStatement],
    loop_index: usize,
    id: i32,
) -> Option<(i64, StructuredStatement)> {
    if loop_index == 0 {
        return None;
    }
    for at in (0..loop_index).rev() {
        let statement = &statements[at];
        if assign_target_local_id(statement) == Some(id) {
            let value = match statement {
                StructuredStatement::Semantic {
                    statement:
                        SemanticStatement {
                            kind: SemanticStatementKind::Assign { value, .. },
                            ..
                        },
                    ..
                } => value.clone(),
                _ => return None,
            };
            if matches!(value.kind, SemanticExpressionKind::Constant { .. }) {
                match SemanticConstants::try_int64(&value) {
                    Some(constant) => return Some((constant, statement.clone())),
                    None => return None,
                }
            }
            return None;
        }
        if entries(statement) || writes(statement, id) > 0 {
            return None;
        }
    }
    None
}

fn assign_target_local_id(statement: &StructuredStatement) -> Option<i32> {
    let StructuredStatement::Semantic {
        statement:
            SemanticStatement {
                kind: SemanticStatementKind::Assign { target, .. },
                ..
            },
        ..
    } = statement
    else {
        return None;
    };
    local_id(target)
}

/// <summary>写这个局部的次数：赋值目标，或按引用传给调用。</summary>
fn writes(statement: &StructuredStatement, id: i32) -> i32 {
    semantics_of(statement)
        .iter()
        .filter(|semantic| {
            let SemanticStatementKind::Assign { target, .. } = &semantic.kind else {
                return SemanticExpressionWalk::all_statement(semantic)
                    .iter()
                    .filter(|node| matches!(node.kind, SemanticExpressionKind::Call { .. }))
                    .any(|call| call_passes_by_ref(call, id));
            };
            local_id(target) == Some(id)
                || SemanticExpressionWalk::all_statement(semantic)
                    .iter()
                    .filter(|node| matches!(node.kind, SemanticExpressionKind::Call { .. }))
                    .any(|call| call_passes_by_ref(call, id))
        })
        .count() as i32
}

fn call_passes_by_ref(call: &SemanticExpression, id: i32) -> bool {
    let SemanticExpressionKind::Call {
        arguments,
        parameter_types,
        ..
    } = &call.kind
    else {
        return false;
    };
    !parameter_types.is_empty()
        && arguments.iter().enumerate().any(|(index, argument)| {
            local_id(argument) == Some(id)
                && index < parameter_types.len()
                && matches!(parameter_types[index], TypeConstraint::ManagedByRef { .. })
        })
}

fn lambda_reads(statement: &StructuredStatement, id: i32) -> bool {
    StructuredExpressionWalk::all(statement)
        .iter()
        .filter(|node| matches!(node.kind, SemanticExpressionKind::Lambda { .. }))
        .any(|lambda| {
            SemanticExpressionWalk::all(Some(lambda))
                .iter()
                .any(|node| local_id(node) == Some(id))
        })
}

fn semantics_of(statement: &StructuredStatement) -> Vec<SemanticStatement> {
    match statement {
        StructuredStatement::Semantic { statement, .. } => vec![statement.clone()],
        StructuredStatement::Block { statements, .. } => {
            statements.iter().flat_map(semantics_of).collect()
        }
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            let mut output = semantics_of(then);
            if let Some(otherwise) = otherwise {
                output.extend(semantics_of(otherwise));
            }
            output
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => semantics_of(body),
        StructuredStatement::For {
            initializer,
            iterator,
            body,
            ..
        } => {
            let mut output = semantics_of(body);
            output.push(initializer.clone());
            output.push(iterator.clone());
            output
        }
        StructuredStatement::Switch { cases, default, .. } => {
            let mut output: Vec<SemanticStatement> = cases
                .iter()
                .flat_map(|item| match item {
                    StructuredStatement::SwitchCase { body, .. } => semantics_of(body),
                    other => semantics_of(other),
                })
                .collect();
            output.extend(semantics_of(default));
            output
        }
        StructuredStatement::Try { body, handler, .. } => {
            let mut output = semantics_of(body);
            output.extend(semantics_of(handler));
            output
        }
        _ => Vec::new(),
    }
}

/// <summary>
/// 标签 / 分派器：别处可能带着别的值跳进来。goto 只会跳到标签上，里面没有标签时它是出口（与 break 一样），不碍事。
/// </summary>
fn entries(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Label { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(entries),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            entries(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| entries(otherwise))
        }
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. }
        | StructuredStatement::Using { body, .. } => entries(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => entries(body),
                other => entries(other),
            }) || entries(default)
        }
        StructuredStatement::Try { body, handler, .. } => entries(body) || entries(handler),
        _ => false,
    }
}

/// <summary>这句里有本循环的 continue（内层循环自己的不算）。</summary>
fn continues_in(statement: &StructuredStatement) -> bool {
    match statement {
        StructuredStatement::Continue { .. } => true,
        StructuredStatement::Block { statements, .. } => statements.iter().any(continues_in),
        StructuredStatement::If {
            then, otherwise, ..
        } => {
            continues_in(then)
                || otherwise
                    .as_ref()
                    .is_some_and(|otherwise| continues_in(otherwise))
        }
        StructuredStatement::Using { body, .. } => continues_in(body),
        StructuredStatement::Switch { cases, default, .. } => {
            cases.iter().any(|item| match item {
                StructuredStatement::SwitchCase { body, .. } => continues_in(body),
                other => continues_in(other),
            }) || continues_in(default)
        }
        StructuredStatement::Try { body, handler, .. } => {
            continues_in(body) || continues_in(handler)
        }
        _ => false,
    }
}

fn remove(block: &StructuredStatement, dead: &[StructuredStatement]) -> StructuredStatement {
    fn visit(block: &StructuredStatement, dead: &[StructuredStatement]) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        StructuredStatement::Block {
            statements: Arc::from(
                statements
                    .iter()
                    .filter(|statement| !dead.contains(statement))
                    .map(|statement| nested(statement, dead))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    }
    fn nested(
        statement: &StructuredStatement,
        dead: &[StructuredStatement],
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Block { .. } => visit(statement, dead),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => StructuredStatement::If {
                condition: condition.clone(),
                then: Box::new(visit(then, dead)),
                otherwise: otherwise
                    .as_ref()
                    .map(|otherwise| Box::new(visit(otherwise, dead))),
                evidence: evidence.clone(),
            },
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(visit(body, dead)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(visit(body, dead)),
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
                initializer: initializer.clone(),
                condition: condition.clone(),
                iterator: iterator.clone(),
                body: Box::new(visit(body, dead)),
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
                body: Box::new(visit(body, dead)),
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
                body: Box::new(visit(body, dead)),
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
                                evidence: case_evidence,
                                includes_default,
                            } => StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(visit(body, dead)),
                                evidence: case_evidence.clone(),
                                includes_default: *includes_default,
                            },
                            other => other.clone(),
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(visit(default, dead)),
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
                body: Box::new(visit(body, dead)),
                handler: Box::new(visit(handler, dead)),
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
    visit(block, dead)
}

fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}
