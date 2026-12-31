//! Port of `Khymics.Decompiler/Structuring/StructuredIfElseSelectPass.cs`
//! (292 lines): 两臂各只给同一个局部赋一次值的 if / else 写回条件表达式。
//!
//! `if (c) { x = a; } else { x = b; }` → `x = c ? a : b;`。
//! 一臂已经是条件表达式的不收（不造嵌套的 ?:），lambda、声明占位不收。
//! 放在结构化的最后几趟：前面各趟把 select 当作 csel 那样两臂都已算好、没有副作用的值。
//!
//! NOTE(port): C# 条件表达式 `?:` 本身不出现在 Rust 表达式位，统一走 `if` / `else`
//! 计算字段；`Runner` 的层级元组 `(lookup, context)` 落为
//! `Option<(Arc<dyn IInstanceFieldLookup + Send + Sync>, TypeKey)>`。

use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticStatement,
    SemanticStatementKind, TypeConstraint, TypeConstraintShape,
};
use khymics_core::model::TypeKey;

use crate::semantics::semantic_constants::SemanticConstants;
use crate::semantics::semantic_resolvers::IInstanceFieldLookup;

use super::structured_ast::StructuredStatement;
use super::structured_continuation::StructuredContinuation;
use super::structured_equality::StructuredEquality;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `StructuredIfElseSelectPass : IStructuredResugaringPass`。
pub struct StructuredIfElseSelectPass;

impl Default for StructuredIfElseSelectPass {
    fn default() -> Self {
        Self
    }
}

type Hierarchy = Option<(Arc<dyn IInstanceFieldLookup>, TypeKey)>;

struct Runner {
    hierarchy: Hierarchy,
}

impl Runner {
    fn run(
        &self,
        body: &StructuredStatement,
        return_type: Option<TypeConstraint>,
    ) -> StructuredStatement {
        self.whole_body_return(&self.block(body), return_type.as_ref())
    }

    fn joined_type(&self, left: &TypeConstraint, right: &TypeConstraint) -> Option<TypeConstraint> {
        let left_key = match left {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        };
        let right_key = match right {
            TypeConstraint::ManagedReference { ty: Some(key), .. } => Some(key.clone()),
            _ => None,
        };
        if let (Some(left_key), Some(right_key)) = (&left_key, &right_key) {
            if left_key == right_key {
                return Some(left.clone());
            }
            let Some((lookup, context)) = &self.hierarchy else {
                return None;
            };
            let common: Option<TypeKey> =
                if lookup.is_assignable_to(left_key, right_key, Some(context)) == Some(true) {
                    Some(right_key.clone())
                } else if lookup.is_assignable_to(right_key, left_key, Some(context)) == Some(true)
                {
                    Some(left_key.clone())
                } else {
                    lookup.common_supertype(&[left_key.clone(), right_key.clone()], Some(context))
                };
            return common.map(|key| TypeConstraint::ManagedReference {
                ty: Some(key),
                evidence: left.evidence().union(right.evidence()),
            });
        }
        // 非引用类型：仅当两臂类型一致（或一侧为 Unknown）时才允许合并。
        if matches!(left, TypeConstraint::Unknown { .. }) {
            return Some(right.clone());
        }
        if matches!(right, TypeConstraint::Unknown { .. })
            || TypeConstraintShape::same(Some(left), Some(right))
        {
            return Some(left.clone());
        }
        None
    }

    /// 校验三元表达式两臂右值本身在 C# 下类型兼容且不会改变装箱类型。
    fn arms_compatible(
        &self,
        when_true: &SemanticExpression,
        when_false: &SemanticExpression,
        target_type: &TypeConstraint,
    ) -> bool {
        if Self::is_null(when_true) || Self::is_null(when_false) {
            return true;
        }
        if self.joined_type(&when_true.ty, &when_false.ty).is_some() {
            return true;
        }
        // 同宽度整数字面量与整数/枚举目标（如 `c ? 1 : flag`）在非 object 目标上合法。
        let target_is_object = matches!(
            target_type,
            TypeConstraint::ManagedReference {
                ty: Some(key), ..
            } if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object"
        );
        let either_const_or_default = matches!(
            when_true.kind,
            SemanticExpressionKind::Constant { .. }
        ) || matches!(&when_true.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default")
            || matches!(when_false.kind, SemanticExpressionKind::Constant { .. })
            || matches!(&when_false.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if name.as_ref() == "Default");
        !target_is_object
            && either_const_or_default
            && matches!(
                target_type,
                TypeConstraint::Integer { .. }
                    | TypeConstraint::Float { .. }
                    | TypeConstraint::Enum { .. }
            )
    }

    fn whole_body_return(
        &self,
        body: &StructuredStatement,
        return_type: Option<&TypeConstraint>,
    ) -> StructuredStatement {
        let StructuredStatement::Block {
            statements,
            evidence: body_evidence,
        } = body
        else {
            return body.clone();
        };
        if let Some(TypeConstraint::ManagedValue { ty, .. }) = return_type {
            if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Void" {
                return body.clone();
            }
        }
        if statements.is_empty() {
            return body.clone();
        }
        // body.Statements is [If { Then.Statements: [taken], Condition: condition } conditional, .. rest]
        let StructuredStatement::If {
            condition,
            then,
            otherwise,
            evidence: conditional_evidence,
        } = &statements[0]
        else {
            return body.clone();
        };
        let StructuredStatement::Block {
            statements: then_statements,
            ..
        } = &**then
        else {
            return body.clone();
        };
        if then_statements.len() != 1 {
            return body.clone();
        }
        let taken = &then_statements[0];
        let rest = &statements[1..];
        // (conditional.Else is { Statements: [_] } ? rest.Length != 0
        //  : rest.Length != 1 || conditional.Else is { Statements.IsEmpty: false })
        let else_single_arm: Option<&StructuredStatement> = match otherwise.as_deref() {
            Some(StructuredStatement::Block {
                statements: else_statements,
                ..
            }) if else_statements.len() == 1 => Some(&else_statements[0]),
            _ => None,
        };
        let shape_bad = if else_single_arm.is_some() {
            !rest.is_empty()
        } else {
            rest.len() != 1
                || matches!(
                    otherwise.as_deref(),
                    Some(StructuredStatement::Block { statements, .. }) if !statements.is_empty()
                )
        };
        if shape_bad {
            return body.clone();
        }
        let fallen_owned: StructuredStatement;
        let fallen: &StructuredStatement = if let Some(arm) = else_single_arm {
            arm
        } else {
            fallen_owned = rest[0].clone();
            &fallen_owned
        };
        let Some(returned_true) = Self::return_value(taken) else {
            return body.clone();
        };
        let Some(returned_false) = Self::return_value(fallen) else {
            return body.clone();
        };
        if !Self::selectable(&returned_true) || !Self::selectable(&returned_false) {
            return body.clone();
        }
        let when_true = Self::unwrap_return_cast(&returned_true);
        let when_false = Self::unwrap_return_cast(&returned_false);
        let effective_owned: Option<TypeConstraint>;
        let effective_return: &TypeConstraint = match return_type {
            Some(return_type) => return_type,
            None => {
                effective_owned = self.joined_type(&when_true.ty, &when_false.ty);
                match &effective_owned {
                    Some(ty) => ty,
                    None => return body.clone(),
                }
            }
        };
        if matches!(
            effective_return,
            TypeConstraint::ManagedReference { ty: Some(key), .. }
                if key.namespace.as_ref() == "System" && key.name.as_ref() == "Object"
        ) && !matches!(when_true.ty, TypeConstraint::Unknown { .. })
            && !matches!(when_false.ty, TypeConstraint::Unknown { .. })
            && !(matches!(when_true.ty, TypeConstraint::ManagedReference { .. })
                && matches!(when_false.ty, TypeConstraint::ManagedReference { .. }))
            && !TypeConstraintShape::same(Some(&when_true.ty), Some(&when_false.ty))
        {
            return body.clone();
        }

        let truth_true = Self::truth(&when_true, effective_return);
        let truth_false = Self::truth(&when_false, effective_return);
        let value: Arc<SemanticExpression> = match (truth_true, truth_false) {
            (None, Some(false)) if Self::is_boolean_expression(&when_true) => Self::binary(
                "&&",
                condition,
                &when_true,
                effective_return,
                conditional_evidence,
            ),
            (Some(false), None) if Self::is_boolean_expression(&when_false) => Self::binary(
                "&&",
                &StructuredStatementFactory::negate(condition),
                &when_false,
                effective_return,
                conditional_evidence,
            ),
            (Some(true), None) if Self::is_boolean_expression(&when_false) => Self::binary(
                "||",
                condition,
                &when_false,
                effective_return,
                conditional_evidence,
            ),
            (None, Some(true)) if Self::is_boolean_expression(&when_true) => Self::binary(
                "||",
                &StructuredStatementFactory::negate(condition),
                &when_true,
                effective_return,
                conditional_evidence,
            ),
            _ => Self::select(
                condition,
                &when_true,
                &when_false,
                effective_return,
                conditional_evidence,
            ),
        };
        let _ = body_evidence;
        StructuredStatement::Block {
            statements: Arc::from(vec![StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Return { value: Some(value) },
                    evidence: conditional_evidence.clone(),
                },
                evidence: conditional_evidence.clone(),
            }]),
            evidence: body_evidence.clone(),
        }
    }

    fn return_value(statement: &StructuredStatement) -> Option<Arc<SemanticExpression>> {
        let StructuredStatement::Semantic { statement, .. } = statement else {
            return None;
        };
        if let SemanticStatementKind::Return { value: Some(value) } = &statement.kind {
            Some(value.clone())
        } else {
            None
        }
    }

    fn unwrap_return_cast(value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        if let SemanticExpressionKind::RuntimeIntrinsic {
            name, arguments, ..
        } = &value.kind
            && name.as_ref() == "abi.return_cast"
            && arguments.len() == 1
            && matches!(arguments[0].kind, SemanticExpressionKind::Constant { .. })
        {
            return Arc::new(arguments[0].clone());
        }
        value.clone()
    }

    fn is_boolean_expression(arm: &SemanticExpression) -> bool {
        matches!(&arm.ty, TypeConstraint::Integer { width: 1, .. })
            || matches!(
                &arm.ty,
                TypeConstraint::ManagedValue { ty, .. }
                    if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean"
            )
            || matches!(&arm.kind, SemanticExpressionKind::Binary { operator, .. } if matches!(operator.as_ref(), "==" | "!=" | "<" | "<=" | ">" | ">=" | "<u" | "<=u" | ">u" | ">=u" | "&&" | "||"))
            || matches!(&arm.kind, SemanticExpressionKind::Unary { operator, .. } if operator.as_ref() == "!")
    }

    fn truth(arm: &SemanticExpression, effective_return: &TypeConstraint) -> Option<bool> {
        let is_bool_return = matches!(effective_return, TypeConstraint::Integer { width: 1, .. })
            || matches!(
                effective_return,
                TypeConstraint::ManagedValue { ty, .. }
                    if ty.namespace.as_ref() == "System" && ty.name.as_ref() == "Boolean"
            );
        if !is_bool_return {
            return None;
        }
        let SemanticExpressionKind::Constant { value, .. } = &arm.kind else {
            return None;
        };
        match value {
            ConstValue::Bool(flag) => Some(*flag),
            _ => match SemanticConstants::try_int64(arm) {
                Some(0) => Some(false),
                Some(1) => Some(true),
                _ => None,
            },
        }
    }

    fn binary(
        operator: &str,
        left: &Arc<SemanticExpression>,
        right: &Arc<SemanticExpression>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::Binary {
                operator: Arc::from(operator),
                left: left.clone(),
                right: right.clone(),
            },
            ty.clone(),
            evidence.clone(),
        ))
    }

    fn select(
        condition: &Arc<SemanticExpression>,
        when_true: &Arc<SemanticExpression>,
        when_false: &Arc<SemanticExpression>,
        ty: &TypeConstraint,
        evidence: &EvidenceSet,
    ) -> Arc<SemanticExpression> {
        Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("ssa.select"),
                arguments: Arc::from(vec![
                    (**condition).clone(),
                    (**when_true).clone(),
                    (**when_false).clone(),
                ]),
                access: None,
                is_slot_address: false,
                access_width: 0,
                structure_return: None,
                calls_resolved_method: false,
                float_registers: Arc::from(Vec::<SemanticExpression>::new()),
                argument_registers: Arc::from(Vec::<Arc<str>>::new()),
                usage_method: None,
                usage_field: None,
            },
            ty.clone(),
            evidence.clone(),
        ))
    }

    fn block(&self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return self.statement(block);
        };
        let mut changed = false;
        let mut rewritten: Vec<StructuredStatement> = Vec::with_capacity(statements.len());
        for statement in statements.iter() {
            let next = self.statement(statement);
            if &next != statement {
                changed = true;
            }
            if matches!(statement, StructuredStatement::If { .. })
                && let StructuredStatement::Semantic {
                    statement: next_sem,
                    ..
                } = &next
                && let SemanticStatementKind::Assign {
                    target: written_target,
                    ..
                } = &next_sem.kind
                && let SemanticExpressionKind::Local { id: written_id, .. } = &written_target.kind
                && !rewritten.is_empty()
                && let StructuredStatement::Semantic {
                    statement: prev_sem,
                    ..
                } = &rewritten[rewritten.len() - 1]
                && let SemanticStatementKind::Assign {
                    target: declared_target,
                    value: declared_value,
                } = &prev_sem.kind
                && let SemanticExpressionKind::Local {
                    id: declared_id, ..
                } = &declared_target.kind
                && matches!(&declared_value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, arguments, .. } if name.as_ref() == "Uninitialized" && arguments.is_empty())
                && declared_id == written_id
            {
                rewritten.pop();
            }
            rewritten.push(next);
        }
        if changed {
            StructuredStatementFactory::block(rewritten)
        } else {
            block.clone()
        }
    }

    fn statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::If {
                condition,
                then,
                otherwise: Some(otherwise),
                evidence,
            } => {
                let new_then = self.block(then);
                let new_other = self.block(otherwise);
                if let (Some(first), Some(second)) =
                    (Self::single(&new_then), Self::single(&new_other))
                    && let SemanticStatementKind::Assign {
                        target: first_target,
                        value: when_true,
                    } = &first.kind
                    && let SemanticStatementKind::Assign {
                        target: second_target,
                        value: when_false,
                    } = &second.kind
                    && let SemanticExpressionKind::Local { id: first_id, .. } = &first_target.kind
                    && let SemanticExpressionKind::Local { id: second_id, .. } = &second_target.kind
                    && first_id == second_id
                    && Self::selectable(when_true)
                    && Self::selectable(when_false)
                    && let Some(joined) = self.joined_type(&first_target.ty, &second_target.ty)
                    && self.arms_compatible(when_true, when_false, &joined)
                {
                    if let Some(same) = Self::null_pass_through(condition, when_true, when_false) {
                        return StructuredStatement::Semantic {
                            statement: SemanticStatement {
                                kind: SemanticStatementKind::Assign {
                                    target: first_target.clone(),
                                    value: same,
                                },
                                evidence: evidence.clone(),
                            },
                            evidence: evidence.clone(),
                        };
                    }
                    let select = Self::select(condition, when_true, when_false, &joined, evidence);
                    let mut new_target = (**first_target).clone();
                    new_target.ty = joined;
                    return StructuredStatement::Semantic {
                        statement: SemanticStatement {
                            kind: SemanticStatementKind::Assign {
                                target: Arc::new(new_target),
                                value: select,
                            },
                            evidence: evidence.clone(),
                        },
                        evidence: evidence.clone(),
                    };
                }
                if new_then != **then || new_other != **otherwise {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(new_then),
                        otherwise: Some(Box::new(new_other)),
                        evidence: evidence.clone(),
                    }
                } else {
                    statement.clone()
                }
            }
            StructuredStatement::If {
                condition,
                then,
                otherwise: None,
                evidence,
            } => {
                let only = self.block(then);
                if only != **then {
                    StructuredStatement::If {
                        condition: condition.clone(),
                        then: Box::new(only),
                        otherwise: None,
                        evidence: evidence.clone(),
                    }
                } else {
                    statement.clone()
                }
            }
            StructuredStatement::Block { .. } => self.block(statement),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => {
                let new_body = self.block(body);
                if new_body != **body {
                    StructuredStatement::While {
                        condition: condition.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                    }
                } else {
                    statement.clone()
                }
            }
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => {
                let new_body = self.block(body);
                if new_body != **body {
                    StructuredStatement::DoWhile {
                        body: Box::new(new_body),
                        condition: condition.clone(),
                        evidence: evidence.clone(),
                    }
                } else {
                    statement.clone()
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
                let new_body = self.block(body);
                if new_body != **body {
                    StructuredStatement::For {
                        initializer: initializer.clone(),
                        condition: condition.clone(),
                        iterator: iterator.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        extra_initializers: extra_initializers.clone(),
                        extra_iterators: extra_iterators.clone(),
                    }
                } else {
                    statement.clone()
                }
            }
            StructuredStatement::ForEach {
                item,
                collection,
                body,
                evidence,
                typed_item,
            } => {
                let new_body = self.block(body);
                if new_body != **body {
                    StructuredStatement::ForEach {
                        item: item.clone(),
                        collection: collection.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        typed_item: *typed_item,
                    }
                } else {
                    statement.clone()
                }
            }
            StructuredStatement::Using {
                resource,
                initializer,
                body,
                evidence,
                is_lock,
            } => {
                let new_body = self.block(body);
                if new_body != **body {
                    StructuredStatement::Using {
                        resource: resource.clone(),
                        initializer: initializer.clone(),
                        body: Box::new(new_body),
                        evidence: evidence.clone(),
                        is_lock: *is_lock,
                    }
                } else {
                    statement.clone()
                }
            }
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
                        .map(|item| {
                            if let StructuredStatement::SwitchCase {
                                matches,
                                body,
                                evidence,
                                includes_default,
                            } = item
                            {
                                StructuredStatement::SwitchCase {
                                    matches: matches.clone(),
                                    body: Box::new(self.block(body)),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                }
                            } else {
                                item.clone()
                            }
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
                catches: if catches.is_empty() {
                    catches.clone()
                } else {
                    Arc::from(
                        catches
                            .iter()
                            .map(|clause| super::structured_ast::CatchClause {
                                body: Box::new(self.block(&clause.body)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally.as_ref().map(|fin| Box::new(self.block(fin))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    /// 块里唯一一句可见语句是赋值时返回它。
    fn single(block: &StructuredStatement) -> Option<SemanticStatement> {
        let StructuredStatement::Block { statements, .. } = block else {
            return None;
        };
        let visible: Vec<&StructuredStatement> = statements
            .iter()
            .filter(|item| !StructuredContinuation::is_invisible(item))
            .collect();
        if visible.len() != 1 {
            return None;
        }
        if let StructuredStatement::Semantic { statement, .. } = visible[0]
            && matches!(statement.kind, SemanticStatementKind::Assign { .. })
        {
            Some(statement.clone())
        } else {
            None
        }
    }

    fn selectable(value: &SemanticExpression) -> bool {
        !matches!(value.kind, SemanticExpressionKind::Lambda { .. })
            && !matches!(&value.kind, SemanticExpressionKind::RuntimeIntrinsic { name, .. } if matches!(name.as_ref(), "ssa.select" | "cselect" | "Uninitialized"))
    }

    fn is_null(expression: &SemanticExpression) -> bool {
        matches!(
            &expression.kind,
            SemanticExpressionKind::Constant {
                value: ConstValue::Null,
                ..
            }
        ) || SemanticConstants::try_int64(expression).is_some_and(|zero| zero == 0)
    }
}

impl StructuredIfElseSelectPass {
    fn rewrite_core(
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let hierarchy: Hierarchy = context
            .field_lookup
            .clone()
            .map(|lookup| (lookup, context.semantic.method.declaring_type.clone()));
        let runner = Runner { hierarchy };
        Box::new(runner.run(&body, context.body_return_type()))
    }
}

/// `x == null ? null : x` / `x != null ? x : null` 两臂得到的都是 x。
fn null_pass_through_impl(
    condition: &Arc<SemanticExpression>,
    when_true: &Arc<SemanticExpression>,
    when_false: &Arc<SemanticExpression>,
) -> Option<Arc<SemanticExpression>> {
    let SemanticExpressionKind::Binary {
        operator,
        left,
        right,
    } = &condition.kind
    else {
        return None;
    };
    if !matches!(operator.as_ref(), "==" | "!=") {
        return None;
    }
    let tested: &Arc<SemanticExpression> = if Runner::is_null(right) {
        left
    } else if Runner::is_null(left) {
        right
    } else {
        return None;
    };
    if !matches!(
        tested.kind,
        SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
    ) || !matches!(tested.ty, TypeConstraint::ManagedReference { .. })
    {
        return None;
    }
    let (on_null, on_value) = if operator.as_ref() == "==" {
        (when_true, when_false)
    } else {
        (when_false, when_true)
    };
    if Runner::is_null(on_null) && StructuredEquality::same(Some(on_value), Some(tested)) {
        Some(on_value.clone())
    } else {
        None
    }
}

impl Runner {
    fn null_pass_through(
        condition: &Arc<SemanticExpression>,
        when_true: &Arc<SemanticExpression>,
        when_false: &Arc<SemanticExpression>,
    ) -> Option<Arc<SemanticExpression>> {
        null_pass_through_impl(condition, when_true, when_false)
    }
}

impl IStructuredResugaringPass for StructuredIfElseSelectPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        Self::rewrite_core(body, context)
    }
}
