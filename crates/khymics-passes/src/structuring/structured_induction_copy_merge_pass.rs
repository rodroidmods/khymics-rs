//! Port of `Khymics.Decompiler/Structuring/StructuredInductionCopyMergePass.cs` (227 lines):
//! 把 async / 迭代器循环里成对的计数器收成一个。
//!
//! 状态机把循环变量提升成字段（`<i>5__2`），机器码另在寄存器里留一份副本给循环条件和下标用。折回宿主之后是
//! `long c = 0; int i = 0; while ((int)c < n) { …c…; c = i + 1; i = (int)c; }`，源码只有一个
//! `for (int i = 0; i < n; i++)`。两者初值相同，latch 先算 `c = i + 1` 再写回 `i = c`，所以每次进入循环头时 c 与 i 相等，
//! 体里读 c 就是读 i：把读换成 i（连同包在外面的位宽转换），latch 收成 `i = i + 1`，删掉 c 的初值。
//!
//! 判据只用数据流：c 只在循环前的初值和 latch 里写、循环之外不再读；i 只在初值和 latch 里写；初值是同一个常量，
//! 初值到循环之间不碰 c。不绑名字、类型或 Unity 版本。
//!
//! C# 类声明为 `public sealed class StructuredInductionCopyMergePass : IStructuredResugaringPass`
//! （无 `IControlFlowRewrite` 标记），故 Rust 只实现 `IStructuredResugaringPass`。
//!
//! NOTE(port): C# `Replace` 里的 `ReferenceEquals(unary.Operand, variable)` 在 Rust 侧以
//! `Arc::ptr_eq` 表达：写入的 `variable` 是同一块 `Arc` 分配，替换后的读节点与它同一指针，
//! 与 C# 引用身份一致（不以结构相等近似）。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionRewrite,
    SemanticStatement, SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_local_writes::StructuredLocalWrites;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredInductionCopyMergePass`（`IStructuredResugaringPass`）。
pub struct StructuredInductionCopyMergePass;

impl Default for StructuredInductionCopyMergePass {
    fn default() -> Self {
        Self
    }
}

impl StructuredInductionCopyMergePass {
    pub fn new() -> Self {
        Self
    }
}

impl IStructuredResugaringPass for StructuredInductionCopyMergePass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Box::new(rewrite_block(&body, &body))
    }
}

/// C# `RewriteBlock(block, method)`。
fn rewrite_block(block: &StructuredStatement, method: &StructuredStatement) -> StructuredStatement {
    let StructuredStatement::Block { statements, .. } = block else {
        return block.clone();
    };
    let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
    for statement in statements.iter() {
        let current = rewrite_nested(statement, method);
        if let StructuredStatement::While { .. } = &current
            && let Some((merged, copy_init)) = try_merge(&current, &output, method)
        {
            output.remove(copy_init);
            output.push(merged);
            continue;
        }
        output.push(current);
    }
    StructuredStatementFactory::block(output)
}

/// C# `RewriteNested(statement, method)`。
fn rewrite_nested(
    statement: &StructuredStatement,
    method: &StructuredStatement,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Block { .. } => rewrite_block(statement, method),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: condition.clone(),
            then: Box::new(rewrite_block(then, method)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(rewrite_block(otherwise, method))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: condition.clone(),
            body: Box::new(rewrite_block(body, method)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(rewrite_block(body, method)),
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
            body: Box::new(rewrite_block(body, method)),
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
            body: Box::new(rewrite_block(body, method)),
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
            body: Box::new(rewrite_block(body, method)),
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
                            body: Box::new(rewrite_block(body, method)),
                            evidence: case_evidence.clone(),
                            includes_default: *includes_default,
                        },
                        other => other.clone(),
                    })
                    .collect::<Vec<_>>(),
            ),
            default: Box::new(rewrite_block(default, method)),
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
            body: Box::new(rewrite_block(body, method)),
            handler: Box::new(rewrite_block(handler, method)),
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

/// 一句整句赋值 `target = value`（连同包装语句的证据）。
fn assign_of(
    statement: &StructuredStatement,
) -> Option<(
    Arc<SemanticExpression>,
    Arc<SemanticExpression>,
    EvidenceSet,
)> {
    let StructuredStatement::Semantic {
        statement: semantic,
        evidence,
    } = statement
    else {
        return None;
    };
    let SemanticStatementKind::Assign { target, value } = &semantic.kind else {
        return None;
    };
    Some((target.clone(), value.clone(), evidence.clone()))
}

/// 局部编号（`SemanticExpression.Local { Id }` 的 `Id`）；不是局部时 None。
fn local_id(expression: &SemanticExpression) -> Option<i32> {
    match &expression.kind {
        SemanticExpressionKind::Local { id, .. } => Some(*id),
        _ => None,
    }
}

/// C# `TryMerge(loop, preceding, method, out merged, out copyInit)`。
fn try_merge(
    loop_stmt: &StructuredStatement,
    preceding: &[StructuredStatement],
    method: &StructuredStatement,
) -> Option<(StructuredStatement, usize)> {
    let StructuredStatement::While {
        condition,
        body,
        evidence: loop_evidence,
    } = loop_stmt
    else {
        return None;
    };
    let StructuredStatement::Block { statements, .. } = body.as_ref() else {
        return None;
    };
    if statements.len() < 2 {
        return None;
    }
    let (copy_target, next, step_evidence) = assign_of(&statements[statements.len() - 2])?;
    let (variable_target, write_back, back_evidence) =
        assign_of(&statements[statements.len() - 1])?;
    let copy_id = local_id(&copy_target)?;
    let variable_id = local_id(&variable_target)?;
    if copy_id == variable_id {
        return None;
    }
    let written_id = local_id(peel(&write_back))?;
    if written_id != copy_id || !is_plus_one(peel(&next), variable_id) {
        return None;
    }

    // 体里（latch 之外）、条件里都不写 c 和 i。
    let rest =
        StructuredStatementFactory::block(statements[..statements.len() - 2].iter().cloned());
    let without_latch = StructuredStatement::While {
        condition: condition.clone(),
        body: Box::new(rest.clone()),
        evidence: loop_evidence.clone(),
    };
    if StructuredLocalWrites::writes(&without_latch, copy_id)
        || StructuredLocalWrites::writes(&without_latch, variable_id)
    {
        return None;
    }

    // 循环之外不再读 c：整个方法里 c 的出现次数 = 循环里的 + 初值那一次。
    let total = StructuredExpressionWalk::count_locals(method)
        .get(&copy_id)
        .copied()
        .unwrap_or(0);
    let inside = StructuredExpressionWalk::count_locals(loop_stmt)
        .get(&copy_id)
        .copied()
        .unwrap_or(0);
    if total != inside + 1 {
        return None;
    }

    // 初值：循环之前最后一次写 c、最后一次写 i 都是同一个常量，中间不碰 c。
    let (copy_init, copy_value) = try_init(preceding, copy_id)?;
    let (_, variable_value) = try_init(preceding, variable_id)?;
    if copy_value != variable_value {
        return None;
    }
    for index in (copy_init + 1)..preceding.len() {
        if StructuredExpressionWalk::count_locals(&preceding[index]).contains_key(&copy_id) {
            return None;
        }
    }

    let variable_arc: Arc<SemanticExpression> = variable_target.clone();
    let variable_ty = variable_arc.ty.clone();
    let increment = SemanticExpression {
        kind: SemanticExpressionKind::Binary {
            operator: Arc::from("+"),
            left: variable_arc.clone(),
            right: Arc::new(SemanticExpression {
                kind: SemanticExpressionKind::Constant {
                    value: ConstValue::I32(1),
                    written_to_register: false,
                },
                ty: variable_ty.clone(),
                evidence: step_evidence.clone(),
            }),
        },
        ty: variable_ty,
        evidence: step_evidence.clone(),
    };
    let StructuredStatement::Block {
        statements: rest_statements,
        ..
    } = &rest
    else {
        unreachable!("StructuredStatementFactory::block 恒为 Block")
    };
    let mut merged_statements: Vec<StructuredStatement> = rest_statements
        .iter()
        .map(|item| substitute_statement(item, copy_id, &variable_arc))
        .collect();
    merged_statements.push(StructuredStatement::Semantic {
        statement: SemanticStatement {
            kind: SemanticStatementKind::Assign {
                target: variable_arc.clone(),
                value: Arc::new(increment),
            },
            evidence: back_evidence.clone(),
        },
        evidence: back_evidence.clone(),
    });
    let merged = StructuredStatement::While {
        condition: substitute_expression(condition, copy_id, &variable_arc),
        body: Box::new(StructuredStatementFactory::block(merged_statements)),
        evidence: loop_evidence.clone(),
    };

    // 体里有这里不改写的结构（for / foreach / using / switch / try）又读了 c：不收。
    if StructuredExpressionWalk::count_locals(&merged).contains_key(&copy_id) {
        return None;
    }
    Some((merged, copy_init))
}

/// <summary>循环前最后一次写 `id` 的语句：必须是 <c>id = 常量</c>。</summary>
fn try_init(preceding: &[StructuredStatement], id: i32) -> Option<(usize, i64)> {
    for index in (0..preceding.len()).rev() {
        if !StructuredLocalWrites::writes(&preceding[index], id) {
            continue;
        }
        let (target, initial, _) = assign_of(&preceding[index])?;
        if local_id(&target) != Some(id) {
            return None;
        }
        let value = SemanticConstants::try_int64(peel(&initial))?;
        return Some((index, value));
    }
    None
}

fn is_plus_one(expression: &SemanticExpression, variable: i32) -> bool {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &expression.kind
    else {
        return false;
    };
    if operator.as_ref() != "+" {
        return false;
    }
    (is_one(left) && local_id(peel(right)) == Some(variable))
        || (is_one(right) && local_id(peel(left)) == Some(variable))
}

fn is_one(expression: &SemanticExpression) -> bool {
    SemanticConstants::try_int64(peel(expression)) == Some(1)
}

/// <summary>位宽转换：c 与 i 只差在寄存器宽度上。</summary>
fn peel(expression: &SemanticExpression) -> &SemanticExpression {
    if let SemanticExpressionKind::Unary { operator, operand } = &expression.kind
        && matches!(
            operator.as_ref(),
            "truncate" | "zero_extend" | "sign_extend" | "int_convert" | "cast"
        )
    {
        return peel(operand);
    }
    expression
}

fn substitute_statement(
    statement: &StructuredStatement,
    copy: i32,
    variable: &Arc<SemanticExpression>,
) -> StructuredStatement {
    match statement {
        StructuredStatement::Semantic {
            statement: semantic,
            evidence,
        } => StructuredStatement::Semantic {
            statement: semantic_statement_substitute(semantic, copy, variable),
            evidence: evidence.clone(),
        },
        StructuredStatement::Block { statements, .. } => StructuredStatementFactory::block(
            statements
                .iter()
                .map(|item| substitute_statement(item, copy, variable)),
        ),
        StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence,
        } => StructuredStatement::If {
            condition: substitute_expression(condition, copy, variable),
            then: Box::new(substitute_statement(then, copy, variable)),
            otherwise: otherwise
                .as_ref()
                .map(|otherwise| Box::new(substitute_statement(otherwise, copy, variable))),
            evidence: evidence.clone(),
        },
        StructuredStatement::While {
            condition,
            body,
            evidence,
        } => StructuredStatement::While {
            condition: substitute_expression(condition, copy, variable),
            body: Box::new(substitute_statement(body, copy, variable)),
            evidence: evidence.clone(),
        },
        StructuredStatement::DoWhile {
            body,
            condition,
            evidence,
        } => StructuredStatement::DoWhile {
            body: Box::new(substitute_statement(body, copy, variable)),
            condition: substitute_expression(condition, copy, variable),
            evidence: evidence.clone(),
        },
        // 别的结构里出现 c 时不在这里改（TryMerge 之前已经按出现次数核过；这里只会遇到上面几种）。
        _ => statement.clone(),
    }
}

fn semantic_statement_substitute(
    statement: &SemanticStatement,
    copy: i32,
    variable: &Arc<SemanticExpression>,
) -> SemanticStatement {
    SemanticExpressionRewrite::statement(statement, &|node| replace(node, copy, variable), false)
}

fn substitute_expression(
    expression: &Arc<SemanticExpression>,
    copy: i32,
    variable: &Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    SemanticExpressionRewrite::expression(
        expression.clone(),
        &|node| replace(node, copy, variable),
        false,
    )
}

/// <summary>
/// 读 c 换成读 i；c 外面那层转到 i 的宽度的转换随之变成恒等，一并去掉。重写是自底向上的：轮到转换时它里面已经是 i。
/// </summary>
fn replace(
    node: Arc<SemanticExpression>,
    copy: i32,
    variable: &Arc<SemanticExpression>,
) -> Arc<SemanticExpression> {
    match &node.kind {
        SemanticExpressionKind::Local { id, .. } if *id == copy => variable.clone(),
        SemanticExpressionKind::Unary { operator, operand }
            if matches!(
                operator.as_ref(),
                "truncate" | "zero_extend" | "sign_extend" | "int_convert" | "cast"
            ) && Arc::ptr_eq(operand, variable)
                && same_width(&node.ty, &variable.ty) =>
        {
            variable.clone()
        }
        _ => node,
    }
}

fn same_width(left: &TypeConstraint, right: &TypeConstraint) -> bool {
    matches!(left, TypeConstraint::Integer { width: a, .. } if matches!(right, TypeConstraint::Integer { width: b, .. } if a == b))
}
