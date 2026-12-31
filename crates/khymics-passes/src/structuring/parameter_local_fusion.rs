//! Port of `Khymics.Decompiler/Structuring/ParameterLocalFusion.cs`
//! (279 lines): 体一开头就是 `x = p`（按值形参拷进局部）、之后 p 再没人读：
//! x 就是 p 本身的后续版本，源码里写的是给形参重新赋值。把 x 全部写回 p、删掉这句拷贝。
//!
//! 拷贝之外，体顶层（只执行一次）的 `x = E(p)` 同理：p 只在这一句里读（之前之后都不再出现），
//! x 在这句之前没出现过——x 就是 p 改过之后的值。在循环、分支里的不收。
//!
//! NOTE(port): C# `internal static class ParameterLocalFusion` 落为
//! `pub struct ParameterLocalFusion` + `pub fn apply`（同兄弟静态 helper 惯例）。
//! `Lambda.StructuredBody` 已落地：`declares_or_captures` 同时检查
//! `BodyStatements` 与结构化体。

use std::sync::Arc;

use khymics_core::ir::{
    SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk as CoreWalk,
    SemanticStatement, SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_labels::StructuredLabels;

/// C# `ParameterLocalFusion`（internal static）。
pub struct ParameterLocalFusion;

impl ParameterLocalFusion {
    pub fn apply(body: &StructuredStatement) -> StructuredStatement {
        let mut current = body.clone();
        for (local, parameter) in Self::leading_copies(body) {
            let SemanticExpressionKind::Parameter {
                index: parameter_index,
                name: parameter_name,
                ..
            } = &parameter.kind
            else {
                continue;
            };
            if *parameter_index < 0
                || parameter_name.as_ref() == "this"
                || matches!(
                    parameter.ty,
                    TypeConstraint::ManagedByRef { .. } | TypeConstraint::Unknown { .. }
                )
                || !TypeConstraintShape::same(Some(&local.ty), Some(&parameter.ty))
            {
                continue;
            }
            let SemanticExpressionKind::Local { id: local_id, .. } = &local.kind else {
                continue;
            };
            if !Self::can_fuse(&current, *local_id, *parameter_index) {
                continue;
            }
            let copy = SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: Arc::new(local.clone()),
                    value: Arc::new(parameter.clone()),
                },
                evidence: local.evidence.clone(),
            };
            current = Self::remove(&current, &copy);
            current = Self::remove_declaration(&current, *local_id);
            let parameter_arc = parameter.clone();
            current = StructuredExpressionMap::map_block(
                &current,
                &|expression: Arc<SemanticExpression>| {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && *id == *local_id
                    {
                        let mut replaced = parameter_arc.clone();
                        replaced.evidence = expression.evidence.clone();
                        Arc::new(replaced)
                    } else {
                        expression
                    }
                },
                None::<&fn(&SemanticStatement) -> SemanticStatement>,
            );
        }
        Self::versions(&current)
    }

    /// 体顶层的 `x = E(p)`：p 只在这一句里出现、x 在这句之前没出现过（作用域提升补的声明除外）。
    fn versions(body: &StructuredStatement) -> StructuredStatement {
        let mut current = body.clone();
        // 含 goto / 标签的方法体可能向回跳到 `x = E(p)` 之前重读已改写的形参 `p`。
        if StructuredLabels::contains_jump_or_label(&current) {
            return current;
        }

        let mut index: usize = 0;
        loop {
            let StructuredStatement::Block { statements, .. } = &current else {
                return current;
            };
            if index >= statements.len() {
                return current;
            }
            let statement = &statements[index];
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                index += 1;
                continue;
            };
            let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                index += 1;
                continue;
            };
            let SemanticExpressionKind::Local { id: local_id, .. } = &target.kind else {
                index += 1;
                continue;
            };
            let local_id = *local_id;
            let mentioned_before = statements[..index].iter().any(|prior| {
                !Self::is_declaration(prior).is_some() && Self::mentions(prior, local_id)
            });
            if mentioned_before || Self::declares_or_captures(&current, local_id) {
                index += 1;
                continue;
            }

            // 只认 lambda 体外的形参：见 C# 注释。
            let occurrences_in = |stmt: &StructuredStatement, parameter_index: i32| -> usize {
                StructuredExpressionWalk::all(stmt)
                    .iter()
                    .filter(|node| {
                        matches!(&node.kind, SemanticExpressionKind::Parameter { index: read, .. } if *read == parameter_index)
                    })
                    .count()
            };
            let current_ref = current.clone();
            let stmt_ref = statements[index].clone();
            let parameter = Self::outside_lambdas(value).into_iter().find(|candidate| {
                let SemanticExpressionKind::Parameter {
                    index: candidate_index,
                    ..
                } = &candidate.kind
                else {
                    return false;
                };
                *candidate_index >= 0
                    && !matches!(
                        candidate.ty,
                        TypeConstraint::ManagedByRef { .. } | TypeConstraint::Unknown { .. }
                    )
                    && TypeConstraintShape::same(Some(&target.ty), Some(&candidate.ty))
                    && occurrences_in(&current_ref, *candidate_index)
                        == occurrences_in(&stmt_ref, *candidate_index)
            });
            let Some(parameter) = parameter else {
                index += 1;
                continue;
            };

            // 这句就是一次拷贝（前面还有别的语句，不算开头的形参拷贝）：写回之后成了 p = p，不留。
            if matches!(value.kind, SemanticExpressionKind::Parameter { .. }) {
                let StructuredStatement::Block {
                    statements: stmts,
                    evidence,
                } = &current
                else {
                    return current;
                };
                let mut kept: Vec<StructuredStatement> = stmts.iter().cloned().collect();
                kept.remove(index);
                current = StructuredStatement::Block {
                    statements: Arc::from(kept),
                    evidence: evidence.clone(),
                };
            }

            current = Self::remove_declaration(&current, local_id);
            let parameter_owned = (*parameter).clone();
            current = StructuredExpressionMap::map_block(
                &current,
                &|expression: Arc<SemanticExpression>| {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && *id == local_id
                    {
                        let mut replaced = parameter_owned.clone();
                        replaced.evidence = expression.evidence.clone();
                        Arc::new(replaced)
                    } else {
                        expression
                    }
                },
                None::<&fn(&SemanticStatement) -> SemanticStatement>,
            );
            // 删了前面的声明，位置变了：从头再看（每次收掉一个局部，有限）。
            index = 0;
        }
    }

    /// 表达式里不在 lambda 体里的节点（lambda 本身算，它的体不算）。
    fn outside_lambdas(expression: &SemanticExpression) -> Vec<Arc<SemanticExpression>> {
        let mut output: Vec<Arc<SemanticExpression>> = vec![Arc::new(expression.clone())];
        if matches!(expression.kind, SemanticExpressionKind::Lambda { .. }) {
            return output;
        }
        for child in CoreWalk::children(expression) {
            output.extend(Self::outside_lambdas(&child));
        }
        output
    }

    fn mentions(statement: &StructuredStatement, local: i32) -> bool {
        StructuredExpressionWalk::all(statement).iter().any(
            |node| matches!(&node.kind, SemanticExpressionKind::Local { id, .. } if *id == local),
        )
    }

    /// 方法一进来就执行的那几句形参拷贝：体开头的，以及开头那条 try 的体开头的。
    fn leading_copies(
        block: &StructuredStatement,
    ) -> Vec<(SemanticExpression, SemanticExpression)> {
        let mut result: Vec<(SemanticExpression, SemanticExpression)> = Vec::new();
        let StructuredStatement::Block { statements, .. } = block else {
            return result;
        };
        for statement in statements.iter() {
            if Self::is_declaration(statement).is_some() {
                continue;
            }
            match statement {
                StructuredStatement::Semantic { statement: sem, .. } => {
                    if let SemanticStatementKind::Assign { target, value } = &sem.kind
                        && matches!(target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(value.kind, SemanticExpressionKind::Parameter { .. })
                    {
                        result.push(((**target).clone(), (**value).clone()));
                        continue;
                    }
                    return result;
                }
                StructuredStatement::Try { body, .. } => {
                    result.extend(Self::leading_copies(body));
                    return result;
                }
                StructuredStatement::Block { .. } => {
                    result.extend(Self::leading_copies(statement));
                    return result;
                }
                _ => return result,
            }
        }
        result
    }

    /// 删掉 `LeadingCopies` 找到的那一句（同一条路径上的第一处）。
    fn remove(block: &StructuredStatement, copy: &SemanticStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        for (index, statement) in statements.iter().enumerate() {
            match statement {
                StructuredStatement::Semantic { statement: sem, .. }
                    if matches!(sem.kind, SemanticStatementKind::Assign { .. }) =>
                {
                    if StructuralEquality::equal_statement(sem, copy) {
                        let mut kept: Vec<StructuredStatement> =
                            statements.iter().cloned().collect();
                        kept.remove(index);
                        return StructuredStatement::Block {
                            statements: Arc::from(kept),
                            evidence: evidence.clone(),
                        };
                    }
                    if let SemanticStatementKind::Assign { value, .. } = &sem.kind
                        && (matches!(value.kind, SemanticExpressionKind::Parameter { .. })
                            || Self::is_declaration(statement).is_some())
                    {
                        continue;
                    }
                    return block.clone();
                }
                StructuredStatement::Semantic { .. } => return block.clone(),
                StructuredStatement::Try {
                    body,
                    handler,
                    evidence: try_evidence,
                    exception,
                    catch_type,
                    is_finally,
                    catches,
                    finally,
                    is_fault,
                } if Self::is_declaration(statement).is_none() => {
                    let mut kept: Vec<StructuredStatement> = statements.iter().cloned().collect();
                    kept[index] = StructuredStatement::Try {
                        body: Box::new(Self::remove(body, copy)),
                        handler: handler.clone(),
                        evidence: try_evidence.clone(),
                        exception: exception.clone(),
                        catch_type: catch_type.clone(),
                        is_finally: *is_finally,
                        catches: catches.clone(),
                        finally: finally.clone(),
                        is_fault: *is_fault,
                    };
                    return StructuredStatement::Block {
                        statements: Arc::from(kept),
                        evidence: evidence.clone(),
                    };
                }
                StructuredStatement::Block { .. } => {
                    let mut kept: Vec<StructuredStatement> = statements.iter().cloned().collect();
                    kept[index] = Self::remove(statement, copy);
                    return StructuredStatement::Block {
                        statements: Arc::from(kept),
                        evidence: evidence.clone(),
                    };
                }
                _ => {
                    if Self::is_declaration(statement).is_some() {
                        continue;
                    }
                    return block.clone();
                }
            }
        }
        block.clone()
    }

    /// 作用域提升补的声明（`x = Default()` / `Uninitialized()`）。
    fn is_declaration(statement: &StructuredStatement) -> Option<i32> {
        let StructuredStatement::Semantic { statement: sem, .. } = statement else {
            return None;
        };
        let SemanticStatementKind::Assign { target, value } = &sem.kind else {
            return None;
        };
        let SemanticExpressionKind::Local { id, .. } = &target.kind else {
            return None;
        };
        if matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if matches!(name.as_ref(), "Default" | "Uninitialized") && arguments.is_empty())
        {
            Some(*id)
        } else {
            None
        }
    }

    /// 体开头那段声明里给 `local` 的那一句。
    fn remove_declaration(block: &StructuredStatement, local: i32) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        for (index, statement) in statements.iter().enumerate() {
            let Some(declared) = Self::is_declaration(statement) else {
                break;
            };
            if declared == local {
                let mut kept: Vec<StructuredStatement> = statements.iter().cloned().collect();
                kept.remove(index);
                return StructuredStatement::Block {
                    statements: Arc::from(kept),
                    evidence: evidence.clone(),
                };
            }
        }
        block.clone()
    }

    /// 形参只在那一句拷贝里出现一次；局部不由 foreach / using / catch 声明、不进 lambda。
    fn can_fuse(body: &StructuredStatement, local: i32, parameter: i32) -> bool {
        let reads = StructuredExpressionWalk::all(body)
            .iter()
            .filter(|expression| {
                matches!(&expression.kind, SemanticExpressionKind::Parameter { index: read, .. } if *read == parameter)
            })
            .count();
        reads == 1 && !Self::declares_or_captures(body, local)
    }

    /// x 由 foreach / using / catch 声明，或出现在 lambda 里。
    fn declares_or_captures(statement: &StructuredStatement, local: i32) -> bool {
        match statement {
            StructuredStatement::ForEach {
                item: Some(item), ..
            } if matches!(&item.kind, SemanticExpressionKind::Local { id, .. } if *id == local) => {
                return true;
            }
            StructuredStatement::Using { resource, .. } if matches!(&resource.kind, SemanticExpressionKind::Local { id, .. } if *id == local) =>
            {
                return true;
            }
            StructuredStatement::Try {
                exception, catches, ..
            } => {
                let exception_hit = exception.as_ref().is_some_and(|caught| {
                    matches!(&caught.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                });
                let catch_hit = catches.iter().any(|clause| {
                    clause.exception.as_ref().is_some_and(|caught| {
                        matches!(&caught.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    })
                });
                if exception_hit || catch_hit {
                    return true;
                }
            }
            _ => {}
        }

        for expression in StructuredExpressionWalk::all(statement) {
            if let SemanticExpressionKind::Lambda { structured_body, .. } = &expression.kind {
                let body_captures = expression.body_statements().iter().any(|inner_statement| {
                    CoreWalk::all_statement(inner_statement).iter().any(|inner| {
                        matches!(&inner.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    })
                });
                let structured_captures = structured_body.as_deref().is_some_and(|structured| {
                    StructuredExpressionWalk::all(structured).iter().any(|inner| {
                        matches!(&inner.kind, SemanticExpressionKind::Local { id, .. } if *id == local)
                    })
                });
                if body_captures || structured_captures {
                    return true;
                }
            }
        }

        match statement {
            StructuredStatement::Block { statements, .. } => statements
                .iter()
                .any(|item| Self::declares_or_captures(item, local)),
            StructuredStatement::If {
                then, otherwise, ..
            } => {
                Self::declares_or_captures(then, local)
                    || otherwise
                        .as_ref()
                        .is_some_and(|item| Self::declares_or_captures(item, local))
            }
            StructuredStatement::While { body, .. }
            | StructuredStatement::DoWhile { body, .. }
            | StructuredStatement::For { body, .. }
            | StructuredStatement::ForEach { body, .. }
            | StructuredStatement::Using { body, .. } => Self::declares_or_captures(body, local),
            StructuredStatement::Switch { cases, default, .. } => {
                cases.iter().any(|item| {
                    if let StructuredStatement::SwitchCase { body, .. } = item {
                        Self::declares_or_captures(body, local)
                    } else {
                        false
                    }
                }) || Self::declares_or_captures(default, local)
            }
            StructuredStatement::Try { body, handler, .. } => {
                Self::declares_or_captures(body, local)
                    || Self::declares_or_captures(handler, local)
            }
            _ => false,
        }
    }
}
