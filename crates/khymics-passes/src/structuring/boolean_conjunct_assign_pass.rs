//! Port of `Khymics.Decompiler/Structuring/BooleanConjunctAssignPass.cs` (599 lines):
//! 把「条件为真写 0/1，否则写 0」收成一次逻辑与。
//!
//! il2cpp 把 `bool x = a != null && b != null` 编成：
//! `if (a != null) x = (b != null) ? 1 : 0; else x = 0`。
//! 两边都是布尔值时，源码写的就是短路与，不是两次赋值。随后的
//! `x & 1`、`(c ? 1 : 0) & x` 也是同一套 0/1 习惯，一并收掉。
//!
//! 整数 `if (c) n = k; else n = 0` 不收——那是 `c ? k : 0`，不是逻辑运算。

use std::collections::HashSet;
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::condition_merge_pass::ConditionMergePass;
use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `BooleanConjunctAssignPass : IStructuredResugaringPass`。
pub struct BooleanConjunctAssignPass;

impl Default for BooleanConjunctAssignPass {
    fn default() -> Self {
        Self
    }
}

impl BooleanConjunctAssignPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_block(
        block: &StructuredStatement,
        bool_locals: &mut HashSet<i32>,
    ) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return block.clone();
        };
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            if matches!(statement, StructuredStatement::Label { .. }) {
                // 任意 goto 可带非布尔值落到标签处：在汇合标签处保守清空 boolLocals。
                bool_locals.clear();
                output.push(statement.clone());
                continue;
            }

            let rewritten = Self::rewrite_statement(statement, bool_locals);
            if let StructuredStatement::Block {
                statements: nested, ..
            } = &rewritten
            {
                for item in nested.iter() {
                    output.push(item.clone());
                    Self::remember(item, bool_locals);
                }
                continue;
            }

            output.push(rewritten.clone());
            Self::remember(&rewritten, bool_locals);
        }

        StructuredStatementFactory::block(output)
    }

    fn rewrite_statement(
        statement: &StructuredStatement,
        bool_locals: &mut HashSet<i32>,
    ) -> StructuredStatement {
        match statement {
            StructuredStatement::Semantic {
                statement: semantic,
                evidence,
            } => StructuredStatement::Semantic {
                statement: Self::rewrite_semantic(semantic, bool_locals),
                evidence: evidence.clone(),
            },
            StructuredStatement::Block { .. } => Self::rewrite_block(statement, bool_locals),
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                let cond = Self::rewrite_expression(condition.clone(), bool_locals);
                let mut then_locals = bool_locals.clone();
                let then_block = Self::rewrite_block(then, &mut then_locals);
                let mut else_locals = bool_locals.clone();
                let else_block = otherwise
                    .as_ref()
                    .map(|otherwise| Self::rewrite_block(otherwise, &mut else_locals));
                let candidate = StructuredStatement::If {
                    condition: cond,
                    then: Box::new(then_block),
                    otherwise: else_block.map(Box::new),
                    evidence: evidence.clone(),
                };
                let merged = Self::conjunct(&candidate, bool_locals);
                if merged != *statement && !matches!(merged, StructuredStatement::If { .. }) {
                    return merged;
                }

                // 汇合点处仅保留两条分支均仍为布尔的局部。
                bool_locals.retain(|id| then_locals.contains(id));
                bool_locals.retain(|id| else_locals.contains(id));
                merged
            }
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                // 循环体可能在下一轮覆写局部为非布尔值：进入循环前先杀死循环体内所有被写局部。
                Self::kill_written_locals(body, bool_locals);
                let cond = Self::rewrite_expression(condition.clone(), bool_locals);
                let mut body_locals = bool_locals.clone();
                let body = Self::rewrite_block(body, &mut body_locals);
                StructuredStatement::While {
                    condition: cond,
                    body: Box::new(body),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                Self::kill_written_locals(body, bool_locals);
                let mut body_locals = bool_locals.clone();
                let body = Self::rewrite_block(body, &mut body_locals);
                let cond = Self::rewrite_expression(condition.clone(), bool_locals);
                StructuredStatement::DoWhile {
                    condition: cond,
                    body: Box::new(body),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::For {
                initializer,
                condition,
                iterator,
                body,
                evidence,
                extra_initializers,
                extra_iterators,
            } => {
                Self::kill_written_locals(statement, bool_locals);
                let cond = Self::rewrite_expression(condition.clone(), bool_locals);
                let mut body_locals = bool_locals.clone();
                let body = Self::rewrite_block(body, &mut body_locals);
                StructuredStatement::For {
                    initializer: initializer.clone(),
                    condition: cond,
                    iterator: iterator.clone(),
                    body: Box::new(body),
                    evidence: evidence.clone(),
                    extra_initializers: extra_initializers.clone(),
                    extra_iterators: extra_iterators.clone(),
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let collection = Self::rewrite_expression(collection.clone(), bool_locals);
                Self::kill_written_locals(statement, bool_locals);
                let mut body_locals = bool_locals.clone();
                let body = Self::rewrite_block(body, &mut body_locals);
                StructuredStatement::ForEach {
                    item: item.clone(),
                    collection,
                    body: Box::new(body),
                    evidence: evidence.clone(),
                    typed_item: *typed_item,
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let init = Self::rewrite_expression(initializer.clone(), bool_locals);
                if let SemanticExpressionKind::Local { id, .. } = &resource.kind {
                    bool_locals.remove(id);
                }
                let original_body = (**body).clone();
                let mut body_locals = bool_locals.clone();
                let body = Self::rewrite_block(body, &mut body_locals);
                Self::kill_written_locals(&original_body, bool_locals);
                StructuredStatement::Using {
                    resource: resource.clone(),
                    initializer: init,
                    body: Box::new(body),
                    evidence: evidence.clone(),
                    is_lock: *is_lock,
                }
            }
            StructuredStatement::Switch {
                selector,
                cases,
                default,
                evidence,
            } => {
                let cases: Vec<StructuredStatement> = cases
                    .iter()
                    .map(|item| {
                        if let StructuredStatement::SwitchCase {
                            matches,
                            body,
                            evidence,
                            includes_default,
                        } = item
                        {
                            let mut body_locals = bool_locals.clone();
                            StructuredStatement::SwitchCase {
                                matches: matches.clone(),
                                body: Box::new(Self::rewrite_block(body, &mut body_locals)),
                                evidence: evidence.clone(),
                                includes_default: *includes_default,
                            }
                        } else {
                            item.clone()
                        }
                    })
                    .collect();
                let mut default_locals = bool_locals.clone();
                let fallback = Self::rewrite_block(default, &mut default_locals);
                Self::kill_written_locals(statement, bool_locals);
                StructuredStatement::Switch {
                    selector: selector.clone(),
                    cases: Arc::from(cases),
                    default: Box::new(fallback),
                    evidence: evidence.clone(),
                }
            }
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
                let mut body_locals = bool_locals.clone();
                let rewritten_body = Self::rewrite_block(body, &mut body_locals);
                Self::kill_written_locals(body, bool_locals);
                let mut handler_locals = bool_locals.clone();
                let rewritten_handler = Self::rewrite_block(handler, &mut handler_locals);
                let rewritten_catches: Arc<[_]> = if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| super::structured_ast::CatchClause {
                                body: {
                                    let mut clause_locals = bool_locals.clone();
                                    Box::new(Self::rewrite_block(&clause.body, &mut clause_locals))
                                },
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause
                                    .filter
                                    .clone()
                                    .map(|f| Self::rewrite_expression(f, bool_locals)),
                            })
                            .collect::<Vec<_>>(),
                    )
                };
                Self::kill_written_locals(statement, bool_locals);
                let rewritten_finally = finally.as_ref().map(|fin| {
                    let mut fin_locals = bool_locals.clone();
                    Box::new(Self::rewrite_block(fin, &mut fin_locals))
                });
                StructuredStatement::Try {
                    body: Box::new(rewritten_body),
                    handler: Box::new(rewritten_handler),
                    evidence: evidence.clone(),
                    exception: exception.clone(),
                    catch_type: catch_type.clone(),
                    is_finally: *is_finally,
                    catches: rewritten_catches,
                    finally: rewritten_finally,
                    is_fault: *is_fault,
                }
            }
            other => other.clone(),
        }
    }

    fn conjunct(
        conditional: &StructuredStatement,
        bool_locals: &HashSet<i32>,
    ) -> StructuredStatement {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            evidence,
        } = conditional
        else {
            return conditional.clone();
        };
        let Some((then_target, then_value)) = Self::try_sole_assign(then) else {
            return conditional.clone();
        };
        let Some((else_target, else_value)) = Self::try_sole_assign(otherwise) else {
            return conditional.clone();
        };
        if !Self::is_boolean(condition, bool_locals)
            || !Self::same_storage(&then_target, &else_target)
            || Self::is_non_boolean_value_type(&then_target.ty)
            || Self::is_non_boolean_value_type(&else_target.ty)
        {
            return conditional.clone();
        }

        let then_zero = Self::is_literal(&then_value, 0);
        let else_zero = Self::is_literal(&else_value, 0);
        if then_zero == else_zero {
            return conditional.clone();
        }

        let taken = if then_zero {
            else_value.clone()
        } else {
            then_value.clone()
        };
        let Some(flag) = Self::try_boolean(&taken, bool_locals) else {
            return conditional.clone();
        };

        let condition = if then_zero {
            StructuredStatementFactory::negate(condition)
        } else {
            condition.clone()
        };
        let value = match flag {
            None => condition,
            Some(flag) => Self::and(
                condition,
                flag,
                then_value.evidence.union(&else_value.evidence),
            ),
        };
        StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: then_target,
                    value,
                },
                evidence: evidence.clone(),
            },
            evidence: evidence.clone(),
        }
    }

    fn try_sole_assign(
        block: &StructuredStatement,
    ) -> Option<(Arc<SemanticExpression>, Arc<SemanticExpression>)> {
        let StructuredStatement::Block { statements, .. } = block else {
            return None;
        };
        if statements.len() != 1 {
            return None;
        }
        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = &statements[0]
        else {
            return None;
        };
        Some((target.clone(), value.clone()))
    }

    fn rewrite_semantic(
        statement: &SemanticStatement,
        bool_locals: &HashSet<i32>,
    ) -> SemanticStatement {
        match &statement.kind {
            SemanticStatementKind::Assign { target, value } => SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: Self::rewrite_expression(value.clone(), bool_locals),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Expression { value } => SemanticStatement {
                kind: SemanticStatementKind::Expression {
                    value: Self::rewrite_expression(value.clone(), bool_locals),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Return { value: Some(value) } => SemanticStatement {
                kind: SemanticStatementKind::Return {
                    value: Some(Self::rewrite_expression(value.clone(), bool_locals)),
                },
                evidence: statement.evidence.clone(),
            },
            SemanticStatementKind::Throw {
                value,
                runtime_raised,
                is_rethrow,
            } => SemanticStatement {
                kind: SemanticStatementKind::Throw {
                    value: Self::rewrite_expression(value.clone(), bool_locals),
                    runtime_raised: *runtime_raised,
                    is_rethrow: *is_rethrow,
                },
                evidence: statement.evidence.clone(),
            },
            _ => statement.clone(),
        }
    }

    fn rewrite_expression(
        expression: Arc<SemanticExpression>,
        bool_locals: &HashSet<i32>,
    ) -> Arc<SemanticExpression> {
        let rewritten = match &expression.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } => {
                let mut next = (*expression).clone();
                next.kind = SemanticExpressionKind::Binary {
                    operator: operator.clone(),
                    left: Self::rewrite_expression(left.clone(), bool_locals),
                    right: Self::rewrite_expression(right.clone(), bool_locals),
                };
                Arc::new(next)
            }
            SemanticExpressionKind::Unary { operator, operand } => {
                let mut next = (*expression).clone();
                next.kind = SemanticExpressionKind::Unary {
                    operator: operator.clone(),
                    operand: Self::rewrite_expression(operand.clone(), bool_locals),
                };
                Arc::new(next)
            }
            SemanticExpressionKind::Call {
                receiver,
                arguments,
                ..
            } => {
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::Call {
                    receiver: next_receiver,
                    arguments: next_arguments,
                    ..
                } = &mut next.kind
                {
                    *next_receiver = receiver
                        .clone()
                        .map(|receiver| Self::rewrite_expression(receiver, bool_locals));
                    *next_arguments = Arc::from(
                        arguments
                            .iter()
                            .map(|argument| {
                                (*Self::rewrite_expression(Arc::new(argument.clone()), bool_locals))
                                    .clone()
                            })
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(next)
            }
            SemanticExpressionKind::RuntimeIntrinsic { arguments, .. } => {
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::RuntimeIntrinsic {
                    arguments: next_arguments,
                    ..
                } = &mut next.kind
                {
                    *next_arguments = Arc::from(
                        arguments
                            .iter()
                            .map(|argument| {
                                (*Self::rewrite_expression(Arc::new(argument.clone()), bool_locals))
                                    .clone()
                            })
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(next)
            }
            SemanticExpressionKind::Field {
                key,
                receiver: Some(receiver),
                is_static,
            } => {
                let mut next = (*expression).clone();
                next.kind = SemanticExpressionKind::Field {
                    key: key.clone(),
                    receiver: Some(Self::rewrite_expression(receiver.clone(), bool_locals)),
                    is_static: *is_static,
                };
                Arc::new(next)
            }
            SemanticExpressionKind::ArrayElement {
                array,
                index,
                second,
                extra_indices,
            } => {
                let mut next = (*expression).clone();
                next.kind = SemanticExpressionKind::ArrayElement {
                    array: Self::rewrite_expression(array.clone(), bool_locals),
                    index: Self::rewrite_expression(index.clone(), bool_locals),
                    second: second
                        .clone()
                        .map(|trailing| Self::rewrite_expression(trailing, bool_locals)),
                    extra_indices: if extra_indices.is_empty() {
                        extra_indices.clone()
                    } else {
                        Arc::from(
                            extra_indices
                                .iter()
                                .map(|extra| {
                                    (*Self::rewrite_expression(
                                        Arc::new(extra.clone()),
                                        bool_locals,
                                    ))
                                    .clone()
                                })
                                .collect::<Vec<_>>(),
                        )
                    },
                };
                Arc::new(next)
            }
            SemanticExpressionKind::NewObject { arguments, .. } => {
                let mut next = (*expression).clone();
                if let SemanticExpressionKind::NewObject {
                    arguments: next_arguments,
                    ..
                } = &mut next.kind
                {
                    *next_arguments = Arc::from(
                        arguments
                            .iter()
                            .map(|argument| {
                                (*Self::rewrite_expression(Arc::new(argument.clone()), bool_locals))
                                    .clone()
                            })
                            .collect::<Vec<_>>(),
                    );
                }
                Arc::new(next)
            }
            _ => expression.clone(),
        };

        if let Some((condition, when_true_is_one)) = Self::try_select_bits(&rewritten)
            && Self::is_boolean(&condition, bool_locals)
        {
            return if when_true_is_one {
                condition
            } else {
                StructuredStatementFactory::negate(&condition)
            };
        }

        if let SemanticExpressionKind::Unary { operator, operand } = &rewritten.kind
            && matches!(
                operator.as_ref(),
                "zero_extend" | "sign_extend" | "truncate" | "int_convert" | "uint_convert"
            )
            && Self::is_boolean(operand, bool_locals)
        {
            return operand.clone();
        }

        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &rewritten.kind
        else {
            return rewritten;
        };
        if !matches!(operator.as_ref(), "&" | "|" | "^") {
            return rewritten;
        }
        let operator = operator.clone();
        let left = left.clone();
        let right = right.clone();

        if matches!(operator.as_ref(), "&" | "^")
            && Self::is_literal(&right, 1)
            && Self::is_boolean(&left, bool_locals)
        {
            return if operator.as_ref() == "&" {
                left
            } else {
                StructuredStatementFactory::negate(&left)
            };
        }

        if matches!(operator.as_ref(), "&" | "^")
            && Self::is_literal(&left, 1)
            && Self::is_boolean(&right, bool_locals)
        {
            return if operator.as_ref() == "&" {
                right
            } else {
                StructuredStatementFactory::negate(&right)
            };
        }

        // 仅当右操作数绝无副作用且不会抛异常时，非短路 `a & b` / `a | b` 才等价于短路 `a && b` / `a || b`；
        // 否则会把 `flag |= TryApply();` 错改写成短路 `||` 导致跳过 `TryApply()` 的副作用！
        if matches!(operator.as_ref(), "&" | "|")
            && Self::is_boolean(&left, bool_locals)
            && Self::is_boolean(&right, bool_locals)
            && Self::is_pure_and_non_throwing(&right)
        {
            let mut next = (*rewritten).clone();
            if let SemanticExpressionKind::Binary { operator, .. } = &mut next.kind {
                *operator = Arc::from(if operator.as_ref() == "&" { "&&" } else { "||" });
            }
            next.ty = Self::bool_ty(&rewritten.evidence);
            return Arc::new(next);
        }

        rewritten
    }

    fn is_pure_and_non_throwing(expression: &Arc<SemanticExpression>) -> bool {
        CoreWalk::all(Some(expression))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Constant { .. }
                | SemanticExpressionKind::Local { .. }
                | SemanticExpressionKind::Parameter { .. } => true,
                SemanticExpressionKind::Binary { operator, .. } => {
                    !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u")
                }
                SemanticExpressionKind::Unary { operator, .. } => !matches!(
                    operator.as_ref(),
                    "cast"
                        | "unbox"
                        | "++"
                        | "--"
                        | "pre_inc"
                        | "post_inc"
                        | "pre_dec"
                        | "post_dec"
                ),
                // 静态字段读可能触发 .cctor 静态构造函数，不能跨短路省略！
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } if matches!(receiver.ty, TypeConstraint::ManagedValue { .. }) => true,
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } if matches!(
                    &receiver.kind,
                    SemanticExpressionKind::Parameter { index: -1, .. }
                ) =>
                {
                    true
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    matches!(name.as_ref(), "ssa.select" | "cselect" | "Default")
                }
                _ => false,
            })
    }

    /// 0/1 选择或已经是布尔的值。字面量 1 表示恒真（合成 `c && true` 时丢掉），用 `None` 表示。
    /// 外层 `None` 表示不是布尔值。
    fn try_boolean(
        expression: &Arc<SemanticExpression>,
        bool_locals: &HashSet<i32>,
    ) -> Option<Option<Arc<SemanticExpression>>> {
        let current = Self::peel_conversions(expression);
        if Self::is_literal(&current, 1) {
            return Some(None);
        }

        if let Some((condition, when_true_is_one)) = Self::try_select_bits(&current)
            && Self::is_boolean(&condition, bool_locals)
        {
            return Some(Some(if when_true_is_one {
                condition
            } else {
                StructuredStatementFactory::negate(&condition)
            }));
        }

        if !Self::is_boolean(&current, bool_locals) {
            return None;
        }

        Some(Some(current))
    }

    fn is_non_boolean_value_type(ty: &TypeConstraint) -> bool {
        matches!(ty, TypeConstraint::Enum { .. })
            || matches!(
                ty,
                TypeConstraint::ManagedValue { ty, .. } if ty.name.as_ref() != "Boolean"
            )
    }

    fn try_select_bits(expression: &SemanticExpression) -> Option<(Arc<SemanticExpression>, bool)> {
        if Self::is_non_boolean_value_type(&expression.ty) {
            return None;
        }
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return None;
        };
        if name.as_ref() != "ssa.select" || arguments.len() != 3 {
            return None;
        }
        let true_value = Self::is_literal_value(&arguments[1])?;
        let false_value = Self::is_literal_value(&arguments[2])?;
        if true_value == false_value
            || !matches!(true_value, 0 | 1)
            || !matches!(false_value, 0 | 1)
        {
            return None;
        }
        Some((Arc::new(arguments[0].clone()), true_value == 1))
    }

    fn peel_conversions(expression: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = expression.clone();
        for _ in 0..4 {
            if let SemanticExpressionKind::Unary { operator, operand } = &current.kind
                && !matches!(operator.as_ref(), "!" | "~")
            {
                current = operand.clone();
            } else {
                return current;
            }
        }
        current
    }

    fn is_boolean(expression: &SemanticExpression, bool_locals: &HashSet<i32>) -> bool {
        Self::is_boolean_valued(expression)
            || matches!(&expression.kind, SemanticExpressionKind::Local { id, .. } if bool_locals.contains(id))
    }

    /// NOTE(port): 已回接共享 ConditionMergePass::is_boolean_valued（P3-12）。
    fn is_boolean_valued(condition: &SemanticExpression) -> bool {
        ConditionMergePass::is_boolean_valued(condition)
    }

    fn remember(statement: &StructuredStatement, bool_locals: &mut HashSet<i32>) {
        // 通过 &/ref/out 按地址传出的局部可能被写入非 0/1 整数值，立即失效。
        if let StructuredStatement::Semantic {
            statement: semantic,
            ..
        } = statement
        {
            for expr in CoreWalk::all_statement(semantic) {
                Self::invalidate_by_ref_or_call(&expr, bool_locals);
            }
        }

        let StructuredStatement::Semantic {
            statement:
                SemanticStatement {
                    kind: SemanticStatementKind::Assign { target, value },
                    ..
                },
            ..
        } = statement
        else {
            return;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return;
        };
        let id = *id;

        if Self::is_boolean(value, bool_locals) {
            bool_locals.insert(id);
        } else {
            // 流敏感失效：同一局部被改写成非布尔整数（如 `x = GetCount()`）后必须移出 boolLocals，
            // 否则后续 `x & 1` / `x ^ 1` 会被错误改写为 `x` / `!x`！
            bool_locals.remove(&id);
        }
    }

    fn invalidate_by_ref_or_call(expr: &Arc<SemanticExpression>, bool_locals: &mut HashSet<i32>) {
        match &expr.kind {
            SemanticExpressionKind::Unary { operator, operand }
                if matches!(operator.as_ref(), "&" | "ref" | "out") =>
            {
                if let SemanticExpressionKind::Local { id, .. } = &operand.kind {
                    bool_locals.remove(id);
                }
            }
            SemanticExpressionKind::Call {
                arguments,
                parameter_types,
                ..
            } => {
                for (i, argument) in arguments.iter().enumerate() {
                    if let SemanticExpressionKind::Local { id, .. } = &argument.kind
                        && !parameter_types.is_empty()
                        && i < parameter_types.len()
                        && matches!(
                            &parameter_types[i],
                            TypeConstraint::ManagedByRef { direction, .. }
                                if *direction != khymics_core::ir::ByRefDirection::In
                        )
                    {
                        bool_locals.remove(id);
                    }
                }
            }
            _ => {}
        }
    }

    fn kill_written_locals(statement: &StructuredStatement, bool_locals: &mut HashSet<i32>) {
        if bool_locals.is_empty() {
            return;
        }

        for sem in StructuredExpressionWalk::semantics(statement) {
            if let SemanticStatementKind::Assign { target, .. } = &sem.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                bool_locals.remove(id);
            }

            for expr in CoreWalk::all_statement(&sem) {
                Self::invalidate_by_ref_or_call(&expr, bool_locals);
            }
        }

        for node in StructuredExpressionWalk::all(statement) {
            if let SemanticExpressionKind::Local { id, .. } = &node.kind
                && StructuredLocalWrites::writes(statement, *id)
            {
                bool_locals.remove(id);
            }
        }
    }

    fn and(
        left: Arc<SemanticExpression>,
        right: Arc<SemanticExpression>,
        evidence: khymics_core::evidence::EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression {
            kind: SemanticExpressionKind::Binary {
                operator: Arc::from("&&"),
                left: left.clone(),
                right: right.clone(),
            },
            ty: Self::bool_ty(&evidence),
            evidence: evidence.union(&left.evidence).union(&right.evidence),
        })
    }

    fn bool_ty(evidence: &khymics_core::evidence::EvidenceSet) -> TypeConstraint {
        TypeConstraint::Integer {
            width: 1,
            signedness: Signedness::Unsigned,
            evidence: evidence.clone(),
            is_character: false,
            is_zero_literal: false,
        }
    }

    fn is_literal(expression: &SemanticExpression, expected: i64) -> bool {
        Self::is_literal_value(expression) == Some(expected)
    }

    fn is_literal_value(expression: &SemanticExpression) -> Option<i64> {
        let SemanticExpressionKind::Constant { value, .. } = &expression.kind else {
            return None;
        };
        if let ConstValue::Bool(flag) = value {
            return Some(if *flag { 1 } else { 0 });
        }
        SemanticConstants::try_int64(expression)
    }

    fn same_storage(left: &SemanticExpression, right: &SemanticExpression) -> bool {
        match (&left.kind, &right.kind) {
            (
                SemanticExpressionKind::Local { id: a, .. },
                SemanticExpressionKind::Local { id: b, .. },
            ) => a == b,
            (
                SemanticExpressionKind::Field {
                    key: a_key,
                    is_static: a_static,
                    receiver: a_receiver,
                },
                SemanticExpressionKind::Field {
                    key: b_key,
                    is_static: b_static,
                    receiver: b_receiver,
                },
            ) => {
                a_key == b_key
                    && a_static == b_static
                    && match (a_receiver, b_receiver) {
                        (None, None) => true,
                        (Some(a_recv), Some(b_recv)) => Self::same_storage(a_recv, b_recv),
                        _ => false,
                    }
            }
            (
                SemanticExpressionKind::Parameter { index: a, .. },
                SemanticExpressionKind::Parameter { index: b, .. },
            ) => a == b,
            _ => false,
        }
    }
}

impl IStructuredResugaringPass for BooleanConjunctAssignPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let _ = context;
        Box::new(Self::rewrite_block(&body, &mut HashSet::new()))
    }
}
