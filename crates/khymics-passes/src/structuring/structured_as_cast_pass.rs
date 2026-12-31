//! Port of `Khymics.Decompiler/Structuring/StructuredAsCastPass.cs` (142 lines):
//! 密封类的 <c>isinst</c> 被 il2cpp 内联成比一下类指针：<c>x as string</c> 成了 <c>(x is string) ? x : null</c>，前面还多一道判空（读类指针之前要先判）：
//! <c>if (x != null) y = (x is string) ? x : null; else y = null;</c>（Firebase 的 <c>SdkVersion</c>）。两种写法都是一次 <c>as</c>：
//! 判不成立和 x 为空的结果都是 null。写回之后局部的每个赋值都是这个类型（或 null）时，局部就是这个类型，不再是装它的 object：
//! 读出来当 string 用（<c>return y ?? "unknown"</c>）才编得过。

use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, TypeConstraint,
};

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_substitution::SemanticSubstitution;

use super::flow_equivalence::StructuralEquality;
use super::structured_ast::StructuredStatement;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_jump_scopes::{JumpScope, StructuredRewrite};
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredAsCastPass : IStructuredResugaringPass`。
pub struct StructuredAsCastPass;

impl IStructuredResugaringPass for StructuredAsCastPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        if !StructuredExpressionWalk::all(&body).iter().any(|expression| {
            matches!(&expression.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as")
        }) {
            return body;
        }

        let none: Option<&fn(&SemanticStatement) -> SemanticStatement> = None;
        let selects = StructuredExpressionMap::map_block(&body, &Self::select, none);
        let guards = Self::guarded(&selects);
        let candidates = Self::candidates(&guards);
        if candidates.is_empty() {
            Box::new(guards)
        } else {
            Box::new(StructuredExpressionMap::map_block(
                &guards,
                &|expression: Arc<SemanticExpression>| {
                    if let SemanticExpressionKind::Local { id, .. } = &expression.kind
                        && let Some(ty) = candidates.get(id)
                    {
                        let mut rewritten = (*expression).clone();
                        rewritten.ty = ty.clone();
                        return Arc::new(rewritten);
                    }
                    expression
                },
                none,
            ))
        }
    }
}

impl StructuredAsCastPass {
    /// C# `Select`。
    fn select(expression: Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &expression.kind
        else {
            return expression;
        };
        if arguments.len() != 3 || !SemanticSubstitution::is_select(name) {
            return expression;
        }
        let condition = &arguments[0];
        let first = &arguments[1];
        let second = &arguments[2];

        // 判型成立才选 x：(x as T) != null ? x : null。
        if let Some((cast, positive)) = Self::test(condition) {
            let (taken, other) = if positive {
                (first, second)
            } else {
                (second, first)
            };
            if Self::is_null(other)
                && !matches!(&taken.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as")
                && cast_operand(cast) == Some(taken)
            {
                return Arc::new((**cast).clone());
            }
        }

        // x 不为空才做 as：x != null ? (x as T) : null。
        if let Some((tested, non_null)) = Self::null_test(condition) {
            let (cast, none) = if non_null {
                (first, second)
            } else {
                (second, first)
            };
            if Self::is_null(none)
                && cast_operand(cast)
                    .is_some_and(|inner| StructuralEquality::equal_expression(inner, tested))
            {
                return Arc::new(cast.clone());
            }
        }

        expression
    }

    /// <summary><c>(x as T) != null</c>：返回那个 as，<paramref name="positive"/> 说条件成立时是不是判型成立。</summary>
    fn test(condition: &SemanticExpression) -> Option<(&Arc<SemanticExpression>, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if operator.as_ref() != "==" && operator.as_ref() != "!=" {
            return None;
        }
        let positive = operator.as_ref() == "!=";
        if matches!(&left.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as")
            && Self::is_null(right)
        {
            Some((left, positive))
        } else {
            None
        }
    }

    /// C# `NullTest`。
    fn null_test(condition: &SemanticExpression) -> Option<(&SemanticExpression, bool)> {
        let SemanticExpressionKind::Binary {
            operator,
            left,
            right,
        } = &condition.kind
        else {
            return None;
        };
        if operator.as_ref() != "==" && operator.as_ref() != "!=" {
            return None;
        }
        let non_null = operator.as_ref() == "!=";
        if Self::is_null(right) {
            Some((left, non_null))
        } else {
            None
        }
    }

    /// C# `IsNull`。
    fn is_null(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression) == Some(0)
    }

    /// <summary><c>if (x != null) y = x as T; else y = null;</c>。</summary>
    fn guarded(block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence,
        } = block
        else {
            return block.clone();
        };
        let mut changed = false;
        let mut output: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            let mut rewritten = Self::nested(statement);
            if let StructuredStatement::If {
                condition,
                then,
                otherwise: Some(otherwise),
                evidence: conditional_evidence,
            } = &rewritten
                && let Some((tested, non_null)) = Self::null_test(condition)
            {
                let single_assign = |arm: &StructuredStatement| -> Option<SemanticStatement> {
                    let StructuredStatement::Block { statements, .. } = arm else {
                        return None;
                    };
                    if statements.len() != 1 {
                        return None;
                    }
                    match &statements[0] {
                        StructuredStatement::Semantic { statement, .. } => {
                            if matches!(statement.kind, SemanticStatementKind::Assign { .. }) {
                                Some(statement.clone())
                            } else {
                                None
                            }
                        }
                        _ => None,
                    }
                };
                if let (Some(first), Some(second)) = (single_assign(then), single_assign(otherwise))
                {
                    let SemanticStatementKind::Assign {
                        target: first_target,
                        value: first_value,
                    } = &first.kind
                    else {
                        unreachable!("checked above")
                    };
                    let SemanticStatementKind::Assign {
                        target: second_target,
                        value: second_value,
                    } = &second.kind
                    else {
                        unreachable!("checked above")
                    };
                    let (taken_target, taken_value, other_target, other_value) = if non_null {
                        (first_target, first_value, second_target, second_value)
                    } else {
                        (second_target, second_value, first_target, first_value)
                    };
                    if cast_operand(taken_value)
                        .is_some_and(|inner| StructuralEquality::equal_expression(inner, tested))
                        && Self::is_null(other_value)
                        && matches!(&taken_target.kind, SemanticExpressionKind::Local { .. })
                        && matches!(&other_target.kind, SemanticExpressionKind::Local { id, .. } if matches!(&taken_target.kind, SemanticExpressionKind::Local { id: taken_id, .. } if taken_id == id))
                    {
                        let taken_statement = if non_null { first } else { second };
                        rewritten = StructuredStatement::Semantic {
                            statement: taken_statement,
                            evidence: conditional_evidence.clone(),
                        };
                    }
                }
            }
            changed |= rewritten != *statement;
            output.push(rewritten);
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

    /// C# `Nested`。
    fn nested(statement: &StructuredStatement) -> StructuredStatement {
        StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
            Self::guarded(child)
        })
    }

    /// C# `Assignments`：返回各 Assign 的语义语句。
    fn assignments(statement: &StructuredStatement) -> Vec<SemanticStatement> {
        match statement {
            StructuredStatement::Semantic { statement, .. }
                if matches!(statement.kind, SemanticStatementKind::Assign { .. }) =>
            {
                vec![statement.clone()]
            }
            StructuredStatement::Block { statements, .. } => {
                statements.iter().flat_map(Self::assignments).collect()
            }
            StructuredStatement::For {
                initializer,
                iterator,
                body,
                ..
            } => {
                let mut output = vec![initializer.clone(), iterator.clone()];
                output.extend(Self::assignments(body));
                output
            }
            _ => children(statement)
                .iter()
                .flat_map(Self::assignments)
                .collect(),
        }
    }

    /// <summary>每个赋值都是同一个类型的 as（或 null）、至少有一个 as、声明得更宽的局部。</summary>
    fn candidates(body: &StructuredStatement) -> HashMap<i32, TypeConstraint> {
        let mut types: HashMap<i32, TypeConstraint> = HashMap::new();
        let mut rejected: HashSet<i32> = HashSet::new();
        for assign in Self::assignments(body) {
            let SemanticStatementKind::Assign { target, value } = &assign.kind else {
                continue;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                continue;
            };
            if matches!(&value.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "as")
                && matches!(&value.ty, TypeConstraint::ManagedReference { .. })
            {
                let cast = value.ty.clone();
                if types.get(id).is_some_and(|earlier| earlier != &cast) {
                    rejected.insert(*id);
                }
                types.insert(*id, cast);
            } else if !Self::is_null(value) {
                rejected.insert(*id);
            }
        }

        for id in &rejected {
            types.remove(id);
        }

        let wider: HashSet<i32> = StructuredExpressionWalk::all(body)
            .iter()
            .filter_map(|local| match &local.kind {
                SemanticExpressionKind::Local { id, .. }
                    if matches!(&local.ty, TypeConstraint::ManagedReference { ty: Some(key), .. } if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object") =>
                {
                    Some(*id)
                }
                _ => None,
            })
            .collect();
        types.retain(|id, _| wider.contains(id));
        types
    }
}

fn cast_operand(expression: &SemanticExpression) -> Option<&SemanticExpression> {
    match &expression.kind {
        SemanticExpressionKind::Unary { operator, operand } if operator.as_ref() == "as" => {
            Some(operand)
        }
        _ => None,
    }
}

fn children(statement: &StructuredStatement) -> Vec<StructuredStatement> {
    let collected: RefCell<Vec<StructuredStatement>> = RefCell::new(Vec::new());
    StructuredRewrite::map_children(statement, JumpScope::root(None), &|child, _| {
        collected.borrow_mut().push(child.clone());
        child.clone()
    });
    collected.into_inner()
}
