//! Port of `Khymics.Decompiler/Structuring/StructuredRedundantForGuardPass.cs` (274 lines):
//! 去掉 for 外面与它首轮测试相同的守卫：`if (shards.Count >= 1) { for (int i = 0; i < shards.Count; i++) { … } }`
//! （g3 RFShard.SetShardNeibs）。clang 把 for 旋转成「守卫 + do-while」，`ForLoopResugaringPass` 借守卫把 do-while 写回 for（首轮测试
//! 由守卫保证成立），守卫却留着——机器码只测一次，现在的写法反而多求值一次上界。
//!
//! 判据：if 没有 else，then 里只有这一条 for；for 的初值是计数器 = 整数常数 c0，守卫与「循环条件里的计数器换成 c0」是同一个比较
//! （两边按整数边界规范化：`n >= 1`、`0 < n`、`n > 0` 是同一个；不等号另一侧去掉宽度转换后结构相同），守卫不读计数器。
//! 去掉守卫后首轮测试就是原来那次守卫的求值（初值只写计数器，读到的东西不变），条件为假时一圈都不跑，与原来一样。判据不看名字。

use std::cell::Cell;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionMap,
    SemanticExpressionWalk, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_equality::StructuredEquality as StructuredEqualityLocal;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structured_liveness::StructuredLiveness;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredRedundantForGuardPass : IStructuredResugaringPass`。
pub struct StructuredRedundantForGuardPass;

impl Default for StructuredRedundantForGuardPass {
    fn default() -> Self {
        Self
    }
}

impl StructuredRedundantForGuardPass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredRedundantForGuardPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let changed = Cell::new(false);
        let result = {
            let liveness = StructuredLiveness::new(&body);
            Self::visit_block(&body, &liveness, &changed)
        };
        if changed.get() {
            Box::new(result)
        } else {
            body
        }
    }
}

/// C# `FirstTest` 返回的 `Func<SemanticExpression, bool>` 的结构化等价面。
struct FirstTest {
    counter_id: i32,
    operand: Arc<SemanticExpression>,
    upper: bool,
    bound: i64,
}

impl StructuredRedundantForGuardPass {
    fn visit_block(
        block: &StructuredStatement,
        liveness: &StructuredLiveness<'_>,
        changed: &Cell<bool>,
    ) -> StructuredStatement {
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
                    .map(|statement| Self::statement(statement, liveness, changed))
                    .collect::<Vec<_>>(),
            ),
            evidence: evidence.clone(),
        }
    }

    fn statement(
        original: &StructuredStatement,
        liveness: &StructuredLiveness<'_>,
        changed: &Cell<bool>,
    ) -> StructuredStatement {
        let statement =
            StructuredRewrite::map_children(original, JumpScope::root(None), &|child, _scope| {
                Self::visit_block(child, liveness, changed)
            });
        if let Some(unguarded) = Self::trailing_continue_guard(&statement, original, liveness) {
            changed.set(true);
            return unguarded;
        }

        // `if (c) { for … }`，或臂删空之后的 `if (!c) { } else { for … }`（守卫是条件的否定）。
        let (guard, loop_stmt) = Self::guard_and_loop(&statement);
        if let (Some(guard), Some(loop_stmt)) = (&guard, &loop_stmt)
            && let Some(is_first_test) = Self::first_test(loop_stmt, original, liveness)
        {
            if is_first_test.is_first_test(guard) {
                changed.set(true);
                return loop_stmt.clone();
            }

            // `if (A && B) { for … }`，B 是首轮测试（RFShard 末尾的 `type == ByMesh && shards.Count >= 1`）：A 为真时 for 自己测 B，只留 A。
            if let SemanticExpressionKind::Binary {
                operator,
                left: kept,
                right: last,
            } = &guard.kind
                && operator.as_ref() == "&&"
                && is_first_test.is_first_test(last)
            {
                changed.set(true);
                return StructuredStatement::If {
                    condition: kept.clone(),
                    then: Box::new(StructuredStatementFactory::block([loop_stmt.clone()])),
                    otherwise: None,
                    evidence: statement.evidence().clone(),
                };
            }
        }

        statement
    }

    fn guard_and_loop(
        statement: &StructuredStatement,
    ) -> (Option<Arc<SemanticExpression>>, Option<StructuredStatement>) {
        match statement {
            StructuredStatement::If {
                condition: test,
                then,
                otherwise,
                ..
            } => {
                let then_empty = is_empty_block(then);
                let else_empty = otherwise
                    .as_ref()
                    .is_some_and(|other| is_empty_block(other));
                let else_none_or_empty = otherwise.is_none() || else_empty;
                if else_none_or_empty && let Some(only) = single_for(then) {
                    return (Some(test.clone()), Some(only));
                }
                if then_empty
                    && let Some(other_block) = otherwise
                    && let Some(only) = single_for(other_block)
                    && let Some(negated) = Self::negated(test)
                {
                    return (Some(negated), Some(only));
                }
                (None, None)
            }
            _ => (None, None),
        }
    }

    /// 判断一个条件是不是 for 的首轮测试：初值是计数器 = 整数常数 c0，循环条件里的计数器换成 c0 之后与它是同一个比较（按整数边界规范化）。
    /// 不是这种 for 时给 null。
    fn first_test(
        loop_stmt: &StructuredStatement,
        site: &StructuredStatement,
        liveness: &StructuredLiveness<'_>,
    ) -> Option<FirstTest> {
        let StructuredStatement::For {
            initializer,
            condition,
            extra_initializers,
            ..
        } = loop_stmt
        else {
            return None;
        };
        if !extra_initializers.is_empty() {
            return None;
        }
        let SemanticStatementKind::Assign {
            target,
            value: start,
        } = &initializer.kind
        else {
            return None;
        };
        let SemanticExpressionKind::Local { id: counter_id, .. } = &target.kind else {
            return None;
        };
        let counter_id = *counter_id;
        if !matches!(start.kind, SemanticExpressionKind::Constant { .. }) {
            return None;
        }
        let first = SemanticConstants::try_int64(start)?;
        if liveness.live_after(site, counter_id) {
            return None;
        }

        let mapped = SemanticExpressionMap::map(condition.clone(), &|node| {
            if matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == counter_id) {
                let mut replaced = (**start).clone();
                if let SemanticExpressionKind::Constant { value, .. } = &mut replaced.kind {
                    *value = ConstValue::I64(first);
                }
                Arc::new(replaced)
            } else {
                node
            }
        });
        let tested = Self::canonical(&mapped)?;
        if !Self::is_side_effect_free_bound(&tested.operand) {
            return None;
        }

        Some(FirstTest {
            counter_id,
            operand: tested.operand,
            upper: tested.upper,
            bound: tested.bound,
        })
    }

    /// 去掉重复求值前必须确保边界表达式本身无副作用：去掉 `if (GetCount() >= 1)` 会少调一次 `GetCount()`。
    /// 仅放行纯值/字段/数组访问、纯运算与标准集合/字符串/Span 的 `Count`/`Length` getter。
    fn is_side_effect_free_bound(expression: &SemanticExpression) -> bool {
        match &expression.kind {
            SemanticExpressionKind::Constant { .. }
            | SemanticExpressionKind::Local { .. }
            | SemanticExpressionKind::Parameter { .. } => true,
            SemanticExpressionKind::Field { receiver, .. } => match receiver {
                None => true,
                Some(receiver) => Self::is_side_effect_free_bound(receiver),
            },
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                Self::is_side_effect_free_bound(array)
                    && Self::is_side_effect_free_bound(index)
                    && second
                        .as_ref()
                        .is_none_or(|second| Self::is_side_effect_free_bound(second))
                    && (extra_indices.is_empty()
                        || extra_indices.iter().all(Self::is_side_effect_free_bound))
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                !matches!(
                    operator.as_ref(),
                    "++" | "--"
                        | "post++"
                        | "post--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ) && Self::is_side_effect_free_bound(operand)
            }
            SemanticExpressionKind::Binary { left, right, .. } => {
                Self::is_side_effect_free_bound(left) && Self::is_side_effect_free_bound(right)
            }
            SemanticExpressionKind::Call {
                method,
                receiver,
                arguments,
                ..
            } => {
                arguments.is_empty()
                    && method
                        .as_ref()
                        .is_some_and(Self::is_pure_collection_count_getter)
                    && receiver
                        .as_ref()
                        .is_none_or(|receiver| Self::is_side_effect_free_bound(receiver))
            }
            _ => false,
        }
    }

    fn is_pure_collection_count_getter(method: &khymics_core::model::MethodKey) -> bool {
        if !matches!(method.name.as_ref(), "get_Count" | "get_Length") {
            return false;
        }

        let ns = method.declaring_type.namespace.as_ref();
        let type_name = method.declaring_type.name.as_ref();
        (ns == "System"
            && matches!(
                type_name,
                "String" | "Array" | "Span`1" | "ReadOnlySpan`1" | "Memory`1" | "ReadOnlyMemory`1"
            ))
            || (matches!(
                ns,
                "System.Collections"
                    | "System.Collections.Generic"
                    | "System.Collections.ObjectModel"
            ) && matches!(
                type_name,
                "List`1"
                    | "Dictionary`2"
                    | "HashSet`1"
                    | "Queue`1"
                    | "Stack`1"
                    | "LinkedList`1"
                    | "SortedList`2"
                    | "SortedDictionary`2"
                    | "SortedSet`1"
                    | "ArrayList"
                    | "Hashtable"
                    | "Collection`1"
                    | "ReadOnlyCollection`1"
            ))
    }

    /// 循环体以 `if (G) continue; for (…) { … }` 结尾、G 是这个 for 首轮测试的反面：G 成立时 continue 与 for 一圈不跑都落到这一圈的末尾，
    /// 守卫多余（g2 SeaWaterPlane.AddGridVertices 的 `if (coords.Count < 1) continue; for (int j = 0; j < coords.Count; j++)`，
    /// 内层 for 旋转留下的守卫写成了 continue）。`if (A || G) continue;` 只留 A。只认 for 就是循环体本身的最后一句：
    /// 嵌在别的块里时，continue 还跳过那个块后面的语句，落出去却不跳。
    fn trailing_continue_guard(
        statement: &StructuredStatement,
        original: &StructuredStatement,
        liveness: &StructuredLiveness<'_>,
    ) -> Option<StructuredStatement> {
        let body = loop_body(statement)?;
        let original_body = loop_body(original)?;
        let statements = block_statements(body);
        if statements.len() < 2 || original_body_statements_len(original_body) != statements.len() {
            return None;
        }
        let inner = &statements[statements.len() - 1];
        let guard_stmt = &statements[statements.len() - 2];
        let StructuredStatement::If {
            condition: skip,
            then: guard_then,
            otherwise: None,
            ..
        } = guard_stmt
        else {
            return None;
        };
        let guard_then_statements = block_statements(guard_then);
        if !(guard_then_statements.len() == 1
            && matches!(
                guard_then_statements[0],
                StructuredStatement::Continue { .. }
            ))
        {
            return None;
        }
        if !matches!(inner, StructuredStatement::For { .. }) {
            return None;
        }
        let original_last =
            &block_statements(original_body)[block_statements(original_body).len() - 1];
        let is_first_test = Self::first_test(inner, original_last, liveness)?;

        let before: Vec<StructuredStatement> = statements[..statements.len() - 2].to_vec();
        let new_statements: Vec<StructuredStatement> = if let Some(entered) = Self::negated(skip)
            && is_first_test.is_first_test(&entered)
        {
            let mut all = before;
            all.push(inner.clone());
            all
        } else if let SemanticExpressionKind::Binary {
            operator,
            left: kept,
            right: last,
        } = &skip.kind
            && operator.as_ref() == "||"
            && let Some(entered_last) = Self::negated(last)
            && is_first_test.is_first_test(&entered_last)
        {
            let mut all = before;
            let mut new_guard = guard_stmt.clone();
            if let StructuredStatement::If { condition, .. } = &mut new_guard {
                *condition = kept.clone();
            }
            all.push(new_guard);
            all.push(inner.clone());
            all
        } else {
            return None;
        };

        let rebuilt_body = StructuredStatement::Block {
            statements: Arc::from(new_statements),
            evidence: body.evidence().clone(),
        };
        Some(with_loop_body(statement, rebuilt_body))
    }

    /// 一侧是整数常数的大小比较规范成「X < k」（Upper）或「X > k」（!Upper）；X 去掉宽度转换。别的给 null。
    fn canonical(expression: &Arc<SemanticExpression>) -> Option<Canonical> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &expression.kind
        else {
            return None;
        };
        if !matches!(operator.as_ref(), "<" | "<=" | ">" | ">=") {
            return None;
        }
        if is_float_or_managed(&left.ty) || is_float_or_managed(&right.ty) {
            return None;
        }

        let peeled_right = Self::peel(right);
        let peeled_left = Self::peel(left);
        let (operand, op, constant): (Option<Arc<SemanticExpression>>, Arc<str>, i64) =
            if matches!(peeled_right.kind, SemanticExpressionKind::Constant { .. })
                && let Some(k) = SemanticConstants::try_int64(&peeled_right)
            {
                (Some(Self::peel(left)), operator.clone(), k)
            } else if matches!(peeled_left.kind, SemanticExpressionKind::Constant { .. })
                && let Some(j) = SemanticConstants::try_int64(&peeled_left)
            {
                (Some(Self::peel(right)), Self::mirror(operator), j)
            } else {
                (None, operator.clone(), 0)
            };
        // 无符号比较（`(uint)n > 0` 是 n != 0）与有符号的不是同一个区间；浮点（`0.5f >= 1` ≠ `0 < 0.5f`）和 Nullable 亦不能按整数边界折叠。
        let operand = operand?;
        if matches!(operand.kind, SemanticExpressionKind::Constant { .. })
            || is_float_or_managed(&operand.ty)
            || SemanticExpressionWalk::all(Some(expression)).iter().any(|node| {
                !matches!(node.kind, SemanticExpressionKind::Constant { .. })
                    && (matches!(&node.ty, TypeConstraint::Integer { width, signedness: Signedness::Unsigned, .. } if *width > 1)
                        || matches!(node.ty, TypeConstraint::Float { .. }))
            })
        {
            return None;
        }

        match op.as_ref() {
            "<" => Some(Canonical {
                operand,
                upper: true,
                bound: constant,
            }),
            "<=" if constant < i64::MAX => Some(Canonical {
                operand,
                upper: true,
                bound: constant + 1,
            }),
            ">" => Some(Canonical {
                operand,
                upper: false,
                bound: constant,
            }),
            ">=" if constant > i64::MIN => Some(Canonical {
                operand,
                upper: false,
                bound: constant - 1,
            }),
            _ => None,
        }
    }

    /// 大小比较的否定（整数上 `!(a < b)` 就是 `a >= b`）；别的给 null。
    fn negated(expression: &Arc<SemanticExpression>) -> Option<Arc<SemanticExpression>> {
        let SemanticExpressionKind::Binary { operator, .. } = &expression.kind else {
            return None;
        };
        let new_op = match operator.as_ref() {
            "<" => ">=",
            "<=" => ">",
            ">" => "<=",
            ">=" => "<",
            _ => return None,
        };
        let mut negated = (**expression).clone();
        if let SemanticExpressionKind::Binary { operator, .. } = &mut negated.kind {
            *operator = Arc::from(new_op);
        }
        Some(Arc::new(negated))
    }

    fn mirror(op: &Arc<str>) -> Arc<str> {
        match op.as_ref() {
            "<" => Arc::from(">"),
            "<=" => Arc::from(">="),
            ">" => Arc::from("<"),
            ">=" => Arc::from("<="),
            _ => op.clone(),
        }
    }

    /// 去掉有符号的加宽（符号扩展、到更宽有符号整数的转换）：比较的值不变。
    fn peel(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
            && matches!(operator.as_ref(), "sign_extend" | "cast" | "int_convert")
            && let TypeConstraint::Integer {
                width: outer,
                signedness: outer_signedness,
                ..
            } = &expression.ty
            && *outer_signedness != Signedness::Unsigned
            && let TypeConstraint::Integer {
                width: inner,
                signedness: inner_signedness,
                ..
            } = &operand.ty
            && *inner_signedness != Signedness::Unsigned
            && outer >= inner
        {
            return Self::peel(operand);
        }
        expression.clone()
    }
}

impl FirstTest {
    fn is_first_test(&self, candidate: &Arc<SemanticExpression>) -> bool {
        if SemanticExpressionWalk::all(Some(candidate)).iter().any(|node| {
            matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == self.counter_id)
        }) {
            return false;
        }
        let Some(guarded) = StructuredRedundantForGuardPass::canonical(candidate) else {
            return false;
        };
        StructuredRedundantForGuardPass::is_side_effect_free_bound(&guarded.operand)
            && guarded.upper == self.upper
            && guarded.bound == self.bound
            && StructuredEqualityLocal::same(Some(&guarded.operand), Some(&self.operand))
    }
}

/// C# `Canonical` 返回的 `(Operand, Upper, Bound)`。
struct Canonical {
    operand: Arc<SemanticExpression>,
    upper: bool,
    bound: i64,
}

fn is_float_or_managed(ty: &TypeConstraint) -> bool {
    matches!(
        ty,
        TypeConstraint::Float { .. }
            | TypeConstraint::ManagedValue { .. }
            | TypeConstraint::ManagedReference { .. }
    )
}

fn is_empty_block(statement: &StructuredStatement) -> bool {
    matches!(statement, StructuredStatement::Block { statements, .. } if statements.is_empty())
}

fn single_for(block: &StructuredStatement) -> Option<StructuredStatement> {
    let statements = block_statements(block);
    if statements.len() == 1 && matches!(statements[0], StructuredStatement::For { .. }) {
        Some(statements[0].clone())
    } else {
        None
    }
}

fn block_statements(block: &StructuredStatement) -> Vec<StructuredStatement> {
    match block {
        StructuredStatement::Block { statements, .. } => statements.to_vec(),
        _ => Vec::new(),
    }
}

fn loop_body(statement: &StructuredStatement) -> Option<&StructuredStatement> {
    match statement {
        StructuredStatement::While { body, .. }
        | StructuredStatement::DoWhile { body, .. }
        | StructuredStatement::For { body, .. }
        | StructuredStatement::ForEach { body, .. } => Some(body),
        _ => None,
    }
}

fn original_body_statements_len(body: &StructuredStatement) -> usize {
    block_statements(body).len()
}

fn with_loop_body(
    statement: &StructuredStatement,
    new_body: StructuredStatement,
) -> StructuredStatement {
    match statement {
        StructuredStatement::While {
            condition,
            evidence,
            ..
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(new_body),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            condition,
            evidence,
            ..
        } => StructuredStatement::DoWhile {
            body: Box::new(new_body),
            condition: condition.clone(),
            evidence: evidence.clone(),
        },
        StructuredStatement::For {
            initializer,
            condition,
            iterator,
            evidence,
            extra_initializers,
            extra_iterators,
            ..
        } => StructuredStatement::For {
            initializer: initializer.clone(),
            condition: condition.clone(),
            iterator: iterator.clone(),
            body: Box::new(new_body),
            evidence: evidence.clone(),
            extra_initializers: extra_initializers.clone(),
            extra_iterators: extra_iterators.clone(),
        },
        StructuredStatement::ForEach {
            item,
            collection,
            evidence,
            typed_item,
            ..
        } => StructuredStatement::ForEach {
            item: item.clone(),
            collection: collection.clone(),
            body: Box::new(new_body),
            evidence: evidence.clone(),
            typed_item: *typed_item,
        },
        other => other.clone(),
    }
}
