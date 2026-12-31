//! Port of `Khymics.Decompiler/Structuring/StructuredAwaitGuardPass.cs` (182 lines):
//! `awaiter.IsCompleted` 被内联（UniTask 的 `source != null && source.GetStatus(token) == Pending`）时，状态机折回之后还留着判断：
//! `r = null; if (task.source != null && …) { r = await task; }`。同步完成的那条路（`GetResult` 同样内联）是 await 自己的一部分，留着就成了完成时 r 为 null。
//! 条件只读 await 的那颗值类型任务上的东西（它的字段是私有的，源码写不了）时，这个 if 就是 await 本身：写回 `r = await task;`，同步那条臂、前面给 r 的占位都不要了。

use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, InlinedAccessorKind, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredAwaitGuardPass : IStructuredResugaringPass`。
pub struct StructuredAwaitGuardPass;

impl IStructuredResugaringPass for StructuredAwaitGuardPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if StructuredExpressionWalk::all(&body)
            .iter()
            .any(|node| matches!(node.kind, SemanticExpressionKind::Await { .. }))
        {
            Box::new(Self::block(&body))
        } else {
            body
        }
    }
}

impl StructuredAwaitGuardPass {
    fn block(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for original in statements.iter() {
            let statement =
                StructuredRewrite::map_children(original, JumpScope::root(None), &|child, _| {
                    Self::block(child)
                });
            // NOTE(port): C# 以 `!ReferenceEquals(statement, original)` 判变；Rust 值语义以结构不等判。
            changed |= statement != *original;
            let awaited = Self::awaited_then(&statement);
            if let Some((inside, awaited_statement)) = awaited {
                if let Some(task) = Self::awaited_task(inside)
                    && let Some(condition) = Self::if_condition(&statement)
                    && Self::only_reads(&condition, &task, false)
                    && Self::is_droppable_sync_else_arm(
                        Self::if_otherwise(&statement),
                        inside,
                        &task,
                    )
                {
                    // 前面那句 `r = null` 只是给同步那条路的占位。
                    if let SemanticStatementKind::Assign { target: result, .. } = &inside.kind
                        && let SemanticExpressionKind::Local { id: result_id, .. } = &result.kind
                        && !output.is_empty()
                        && Self::is_seed_assignment(output.last().expect("非空"), *result_id)
                    {
                        output.pop();
                    }

                    output.push(awaited_statement);
                    changed = true;
                    continue;
                }
            }

            output.push(statement);
        }

        if changed {
            StructuredStatement::Block {
                statements: Arc::from(output),
                evidence: evidence.clone(),
            }
        } else {
            block.clone()
        }
    }

    /// C# `statement is If { Then.Statements: [Semantic { Statement: var inside } awaited] }`：
    /// 返回 (inside, awaited) 两份引用（`awaited` 为克隆备用，见 `block`）。
    fn awaited_then(
        statement: &StructuredStatement,
    ) -> Option<(&SemanticStatement, StructuredStatement)> {
        let StructuredStatement::If { then, .. } = statement else {
            return None;
        };
        let StructuredStatement::Block { statements, .. } = &**then else {
            return None;
        };
        if statements.len() != 1 {
            return None;
        }
        let StructuredStatement::Semantic {
            statement: inside, ..
        } = &statements[0]
        else {
            return None;
        };
        Some((inside, statements[0].clone()))
    }

    fn if_condition(statement: &StructuredStatement) -> Option<Arc<SemanticExpression>> {
        let StructuredStatement::If { condition, .. } = statement else {
            return None;
        };
        Some(condition.clone())
    }

    fn if_otherwise(statement: &StructuredStatement) -> Option<&StructuredStatement> {
        let StructuredStatement::If { otherwise, .. } = statement else {
            return None;
        };
        otherwise.as_deref()
    }

    /// 输出末句是不是给同一结果局部的占位种子（`r = null` / `r = default` 一类），
    /// 与 C# 内联在 `Block` 的输出末句试探同口径。
    fn is_seed_assignment(statement: &StructuredStatement, result_id: i32) -> bool {
        let StructuredStatement::Semantic {
            statement: earlier_stmt,
            ..
        } = statement
        else {
            return false;
        };
        let SemanticStatementKind::Assign {
            target: earlier,
            value: seed,
        } = &earlier_stmt.kind
        else {
            return false;
        };
        let SemanticExpressionKind::Local { id: earlier_id, .. } = &earlier.kind else {
            return false;
        };
        if *earlier_id != result_id {
            return false;
        }
        // `seed is RuntimeIntrinsic { Name: "Default" or "Uninitialized" }`
        // 或 `seed is Constant constant && (constant.Value is null || TryInt64(constant, out bits) && bits == 0)`。
        // `&&` 比 `||` 紧，括号按 C# 原样写全。
        (matches!(&seed.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. }
            if matches!(name.as_ref(), "Default" | "Uninitialized")))
            || (matches!(&seed.kind, SemanticExpressionKind::Constant { value, .. }
                if matches!(value, ConstValue::Null)
                    || crate::semantics::semantic_constants::SemanticConstants::try_int64(seed)
                        == Some(0)))
    }

    fn awaited_task(statement: &SemanticStatement) -> Option<Arc<SemanticExpression>> {
        let await_expr: &Arc<SemanticExpression> = match &statement.kind {
            SemanticStatementKind::Assign { value, .. } => value,
            SemanticStatementKind::Expression { value } => value,
            _ => return None,
        };
        let SemanticExpressionKind::Await { expression } = &await_expr.kind else {
            return None;
        };
        // C# `Local { Type: TypeConstraint.ManagedValue }`：`Type` 在 Rust 是表达式的 `ty` 面（不在 kind 里）。
        if matches!(expression.kind, SemanticExpressionKind::Local { .. })
            && matches!(expression.ty, TypeConstraint::ManagedValue { .. })
        {
            Some(expression.clone())
        } else {
            None
        }
    }

    /// 同步完成臂（else）只能包含纯读取 `task` 并写入同一个 await 结果局部的赋值（或不可见语句），
    /// 绝不删除带任意调用、静态/堆字段写、新对象分配或写入其它局部的用户 else 分支！
    fn is_droppable_sync_else_arm(
        else_block: Option<&StructuredStatement>,
        awaited_statement: &SemanticStatement,
        task: &Arc<SemanticExpression>,
    ) -> bool {
        let Some(else_block) = else_block else {
            return true;
        };
        let StructuredStatement::Block {
            statements: else_statements,
            ..
        } = else_block
        else {
            return false;
        };

        let result_local_id = match &awaited_statement.kind {
            SemanticStatementKind::Assign { target, .. } => match &target.kind {
                SemanticExpressionKind::Local { id, .. } => Some(*id),
                _ => None,
            },
            _ => None,
        };
        for item in else_statements.iter() {
            if super::structured_continuation::StructuredContinuation::is_invisible(item) {
                continue;
            }

            let StructuredStatement::Semantic { statement, .. } = item else {
                return false;
            };
            let SemanticStatementKind::Assign { target, value } = &statement.kind else {
                return false;
            };
            let SemanticExpressionKind::Local { id: target_id, .. } = &target.kind else {
                return false;
            };
            let Some(result_local_id) = result_local_id else {
                return false;
            };
            if *target_id != result_local_id || !Self::only_reads(value, task, true) {
                return false;
            }
        }

        true
    }

    /// 白名单校验：表达式只能是对该值类型任务 `task` 的无副作用协议检查（局部本身、实例字段、常量、纯比较/逻辑/位运算、
    /// 以及已知的 awaiter 协议查询 `get_IsCompleted`/`GetStatus`/`UnsafeGetStatus`/`GetResult`）。
    /// 严格禁止任意用户调用（如 `if (ShouldAwait(vt))`）、静态字段访问、对象/数组分配、数组索引与带副作用运算！
    fn only_reads(
        expression: &SemanticExpression,
        task: &Arc<SemanticExpression>,
        allow_constant_only: bool,
    ) -> bool {
        fn check(
            expr: &SemanticExpression,
            task: &Arc<SemanticExpression>,
            saw_task: &mut bool,
        ) -> bool {
            match &expr.kind {
                SemanticExpressionKind::Constant { .. } => true,
                SemanticExpressionKind::Local { id, .. } => {
                    let SemanticExpressionKind::Local { id: task_id, .. } = &task.kind else {
                        return false;
                    };
                    if id != task_id {
                        return false;
                    }
                    *saw_task = true;
                    true
                }
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver: Some(receiver),
                    ..
                } => check(receiver, task, saw_task),
                SemanticExpressionKind::Unary { operator, operand }
                    if !matches!(
                        operator.as_ref(),
                        "++" | "--"
                            | "post++"
                            | "post--"
                            | "pre_inc"
                            | "post_inc"
                            | "pre_dec"
                            | "post_dec"
                    ) =>
                {
                    check(operand, task, saw_task)
                }
                SemanticExpressionKind::Binary {
                    operator,
                    left,
                    right,
                } if !matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") => {
                    check(left, task, saw_task) && check(right, task, saw_task)
                }
                SemanticExpressionKind::RuntimeIntrinsic {
                    name, arguments, ..
                } if matches!(
                    name.as_ref(),
                    "Default"
                        | "Uninitialized"
                        | "load.unknown"
                        | "load.compound_part"
                        | "ssa.select"
                        | "cselect"
                ) =>
                {
                    for arg in arguments.iter() {
                        if !check(arg, task, saw_task) {
                            return false;
                        }
                    }
                    true
                }
                SemanticExpressionKind::Call {
                    receiver: Some(receiver),
                    ..
                } if StructuredAwaitGuardPass::is_awaiter_protocol_query(expr) => {
                    if !check(receiver, task, saw_task) {
                        return false;
                    }
                    let SemanticExpressionKind::Call { arguments, .. } = &expr.kind else {
                        return false;
                    };
                    for arg in arguments.iter() {
                        if !check(arg, task, saw_task) {
                            return false;
                        }
                    }
                    true
                }
                _ => false,
            }
        }

        let mut saw_task = false;
        if !check(expression, task, &mut saw_task) {
            return false;
        }

        allow_constant_only || saw_task
    }

    fn is_awaiter_protocol_query(call: &SemanticExpression) -> bool {
        let SemanticExpressionKind::Call {
            inlined_accessor,
            arguments,
            method,
            display_name,
            ..
        } = &call.kind
        else {
            return false;
        };
        if *inlined_accessor == InlinedAccessorKind::Getter && arguments.is_empty() {
            return true;
        }

        let name: Arc<str> = match method {
            Some(method) => method.name.clone(),
            None => display_name.clone(),
        };
        let simple: &str = match name.rfind('.') {
            Some(dot) => &name[dot + 1..],
            None => &name,
        };
        matches!(
            simple,
            "get_IsCompleted"
                | "IsCompleted"
                | "GetStatus"
                | "UnsafeGetStatus"
                | "GetResult"
                | "get_Result"
        )
    }
}
