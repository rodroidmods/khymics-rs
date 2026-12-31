//! Port of `Khymics.Decompiler/Structuring/NullCoalesceAssignPass.cs`
//! (324 lines): φ 的恒等拷贝臂。
//!
//! `if (x != null) { y = x; } else { y = E; }`（两种极性）就是源码里的 `y = x ?? E`。
//! 两臂各恰好一句、写同一个局部，一臂的值就是被判空的那个引用；E 不受限。
//! 收成 `y = select(x != null, x, E)`，发射层写成 `x ?? E`。
//! 一臂是 x 的引用转换、另一臂是 null 时就是 castclass 本身：`y = (T)x`。
//!
//! NOTE(port): C# `TryNullTest` 的 `out Func<EvidenceSet, SemanticExpression> notNull`
//! 在 Rust 落为封闭枚举 `NotNullTest::build(evidence)`（裸比较面直接构造 `!=` 二元式，
//! 重载运算符面克隆原调用并改名 `op_Inequality`），行为与原 lambda 一致。

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use khymics_core::evidence::EvidenceSet;
use khymics_core::ir::{
    ConstValue, SemanticExpression, SemanticExpressionKind, SemanticExpressionWalk,
    SemanticStatement, SemanticStatementKind, Signedness, TypeConstraint,
};
use khymics_core::model::MethodKey;

use crate::semantics::semantic_constants::SemanticConstants;

use super::structured_ast::StructuredStatement;
use super::structured_equality::StructuredEquality;
use super::structured_expression_map::StructuredExpressionMap;
use super::structured_expression_walk::StructuredExpressionWalk;
use super::structured_statement_factory::StructuredStatementFactory;
use super::structuring_options::{IStructuredResugaringPass, StructuredResugaringContext};

/// C# `NullCoalesceAssignPass : IStructuredResugaringPass`。
pub struct NullCoalesceAssignPass;

impl Default for NullCoalesceAssignPass {
    fn default() -> Self {
        Self
    }
}

impl NullCoalesceAssignPass {
    pub fn new() -> Self {
        Self
    }

    fn rewrite_core(
        body: Box<StructuredStatement>,
        _context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        // 整棵树里每个局部出现的次数（含赋值目标、嵌套 lambda 体）。
        let occurrences: RefCell<HashMap<i32, i32>> = RefCell::new(HashMap::new());
        let _ = StructuredExpressionMap::map_block(
            &body,
            &|expression: Arc<SemanticExpression>| {
                if let SemanticExpressionKind::Local { id, .. } = &expression.kind {
                    let mut counts = occurrences.borrow_mut();
                    *counts.entry(*id).or_insert(0) += 1;
                }
                expression
            },
            None::<&fn(&SemanticStatement) -> SemanticStatement>,
        );
        let occurrences = occurrences.into_inner();

        let mut assigned: HashMap<i32, Vec<Arc<SemanticExpression>>> = HashMap::new();
        for statement in StructuredExpressionWalk::semantics(&body) {
            if let SemanticStatementKind::Assign { target, value } = &statement.kind
                && let SemanticExpressionKind::Local { id, .. } = &target.kind
            {
                assigned.entry(*id).or_default().push(value.clone());
            }
        }

        let rewriter = Rewriter {
            occurrences,
            assigned,
        };
        Box::new(rewriter.rewrite_block(&body))
    }

    fn is_pure(expression: &SemanticExpression) -> bool {
        let wrapped = Arc::new(expression.clone());
        SemanticExpressionWalk::all(Some(&wrapped))
            .iter()
            .all(|node| match &node.kind {
                SemanticExpressionKind::Call { .. }
                | SemanticExpressionKind::NewObject { .. }
                | SemanticExpressionKind::NewArray { .. }
                | SemanticExpressionKind::Await { .. }
                | SemanticExpressionKind::Dereference { .. }
                | SemanticExpressionKind::ArrayElement { .. }
                | SemanticExpressionKind::StackAlloc { .. }
                | SemanticExpressionKind::Lambda { .. } => false,
                SemanticExpressionKind::Binary { operator, .. }
                    if matches!(operator.as_ref(), "/" | "%" | "/u" | "%u") =>
                {
                    false
                }
                SemanticExpressionKind::Unary { operator, .. }
                    if matches!(
                        operator.as_ref(),
                        "++" | "--"
                            | "post++"
                            | "post--"
                            | "pre_inc"
                            | "post_inc"
                            | "pre_dec"
                            | "post_dec"
                            | "cast"
                            | "unbox"
                            | "box"
                    ) =>
                {
                    false
                }
                SemanticExpressionKind::Field {
                    is_static: true, ..
                } => false,
                SemanticExpressionKind::Field {
                    is_static: false,
                    receiver,
                    ..
                } => {
                    // Receiver 不是 Parameter{-1} 也不是 ManagedValue 型的才算不纯（None 接收者按 C# 模式算不纯）。
                    match receiver {
                        Some(receiver) => {
                            let is_this_parameter = matches!(
                                &receiver.kind,
                                SemanticExpressionKind::Parameter { index: -1, .. }
                            );
                            is_this_parameter
                                || matches!(receiver.ty, TypeConstraint::ManagedValue { .. })
                        }
                        None => false,
                    }
                }
                SemanticExpressionKind::RuntimeIntrinsic { name, .. } => {
                    name.starts_with("metadata.")
                        || matches!(
                            name.as_ref(),
                            "ssa.select"
                                | "cselect"
                                | "Default"
                                | "Uninitialized"
                                | "ptr.add"
                                | "ptr.subtract"
                                | "arm64.add"
                                | "arm64.sub"
                        )
                }
                _ => true,
            })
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

    /// 被判空的值要能重复求值：局部或形参。
    fn is_pure_reference(expression: &SemanticExpression) -> bool {
        matches!(
            expression.kind,
            SemanticExpressionKind::Local { .. } | SemanticExpressionKind::Parameter { .. }
        )
    }
}

/// C# `TryNullTest` 的 `notNull` 造条件面。
enum NotNullTest {
    /// 裸引用比较：`tested != null`（证据取调用方传入的那份）。
    Binary { tested: Arc<SemanticExpression> },
    /// 重载运算符：原调用改名 `op_Inequality`，实参 `(tested, null)`。
    Call {
        original: Arc<SemanticExpression>,
        method: Option<MethodKey>,
        display_name: Arc<str>,
        tested: Arc<SemanticExpression>,
        null_constant: Arc<SemanticExpression>,
    },
}

impl NotNullTest {
    fn build(&self, evidence: &EvidenceSet) -> Arc<SemanticExpression> {
        match self {
            NotNullTest::Binary { tested } => Arc::new(SemanticExpression::new(
                SemanticExpressionKind::Binary {
                    operator: Arc::from("!="),
                    left: tested.clone(),
                    right: Arc::new(SemanticExpression::new(
                        SemanticExpressionKind::Constant {
                            value: ConstValue::Null,
                            written_to_register: false,
                        },
                        tested.ty.clone(),
                        evidence.clone(),
                    )),
                },
                TypeConstraint::Integer {
                    width: 1,
                    signedness: Signedness::Unsigned,
                    evidence: evidence.clone(),
                    is_character: false,
                    is_zero_literal: false,
                },
                evidence.clone(),
            )),
            NotNullTest::Call {
                original,
                method,
                display_name,
                tested,
                null_constant,
            } => {
                let mut rewritten = (**original).clone();
                if let SemanticExpressionKind::Call {
                    method: slot_method,
                    display_name: slot_name,
                    arguments,
                    ..
                } = &mut rewritten.kind
                {
                    *slot_method = method.clone();
                    *slot_name = display_name.clone();
                    *arguments = Arc::from(vec![(**tested).clone(), (**null_constant).clone()]);
                }
                Arc::new(rewritten)
            }
        }
    }
}

/// C# `Rewriter`（私有嵌套类）。
struct Rewriter {
    occurrences: HashMap<i32, i32>,
    assigned: HashMap<i32, Vec<Arc<SemanticExpression>>>,
}

impl Rewriter {
    fn rewrite_block(&self, block: &StructuredStatement) -> StructuredStatement {
        let StructuredStatement::Block { statements, .. } = block else {
            return self.rewrite_statement(block);
        };
        StructuredStatementFactory::block(
            statements
                .iter()
                .map(|statement| self.rewrite_statement(statement)),
        )
    }

    fn rewrite_statement(&self, statement: &StructuredStatement) -> StructuredStatement {
        match statement {
            StructuredStatement::If {
                condition,
                then,
                otherwise,
                evidence,
            } => {
                if let Some(coalesced) = self.try_coalesce(statement) {
                    return coalesced;
                }
                StructuredStatement::If {
                    condition: condition.clone(),
                    then: Box::new(self.rewrite_block(then)),
                    otherwise: otherwise
                        .as_ref()
                        .map(|item| Box::new(self.rewrite_block(item))),
                    evidence: evidence.clone(),
                }
            }
            StructuredStatement::Block { .. } => self.rewrite_block(statement),
            StructuredStatement::While {
                condition,
                body,
                evidence,
            } => StructuredStatement::While {
                condition: condition.clone(),
                body: Box::new(self.rewrite_block(body)),
                evidence: evidence.clone(),
            },
            StructuredStatement::DoWhile {
                body,
                condition,
                evidence,
            } => StructuredStatement::DoWhile {
                body: Box::new(self.rewrite_block(body)),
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
                body: Box::new(self.rewrite_block(body)),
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
                body: Box::new(self.rewrite_block(body)),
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
                body: Box::new(self.rewrite_block(body)),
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
                                    body: Box::new(self.rewrite_block(body)),
                                    evidence: evidence.clone(),
                                    includes_default: *includes_default,
                                }
                            } else {
                                item.clone()
                            }
                        })
                        .collect::<Vec<_>>(),
                ),
                default: Box::new(self.rewrite_block(default)),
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
                body: Box::new(self.rewrite_block(body)),
                handler: Box::new(self.rewrite_block(handler)),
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
                                body: Box::new(self.rewrite_block(&clause.body)),
                                evidence: clause.evidence.clone(),
                                exception: clause.exception.clone(),
                                catch_type: clause.catch_type.clone(),
                                filter: clause.filter.clone(),
                            })
                            .collect::<Vec<_>>(),
                    )
                },
                finally: finally
                    .as_ref()
                    .map(|fin| Box::new(self.rewrite_block(fin))),
                is_fault: *is_fault,
            },
            _ => statement.clone(),
        }
    }

    fn try_coalesce(&self, conditional: &StructuredStatement) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            then,
            otherwise: Some(otherwise),
            ..
        } = conditional
        else {
            return None;
        };
        let then_assign = self.arm_assign(then)?;
        let else_assign = self.arm_assign(otherwise)?;
        let (then_target, _) = assign_parts(&then_assign);
        let (else_target, _) = assign_parts(&else_assign);
        if !StructuredEquality::same(Some(then_target), Some(else_target)) {
            return None;
        }
        let (tested, null_is_true, not_null) = Self::try_null_test(condition)?;
        let resolved = |value: &Arc<SemanticExpression>| self.resolved(value);
        Self::cast_of_tested(
            conditional,
            &then_assign,
            &else_assign,
            then_target,
            &tested,
            null_is_true,
            &resolved,
        )
        .or_else(|| {
            if let SemanticExpressionKind::Local { .. } = &then_target.kind {
                Self::coalesce(
                    conditional,
                    &then_assign,
                    &else_assign,
                    then_target,
                    &tested,
                    null_is_true,
                    &not_null,
                )
            } else {
                None
            }
        })
    }

    /// 只赋值过一次的局部看它的值（`T a = (T)x; if (x != null) f = a; else f = null;`）。
    fn resolved(&self, value: &Arc<SemanticExpression>) -> Arc<SemanticExpression> {
        let mut current = value.clone();
        for _depth in 0..4 {
            let SemanticExpressionKind::Local { id, .. } = &current.kind else {
                break;
            };
            let Some(values) = self.assigned.get(id) else {
                break;
            };
            if values.len() != 1 {
                break;
            }
            let only = &values[0];
            let eligible = matches!(only.kind, SemanticExpressionKind::Local { .. })
                || matches!(&only.kind, SemanticExpressionKind::Unary { operator, .. } if matches!(operator.as_ref(), "cast" | "as"));
            if !eligible {
                break;
            }
            current = only.clone();
        }
        current
    }

    /// 臂的最后一句赋值；前面只许有别处完全没人提到的纯赋值，它们随 if 一起消失。
    fn arm_assign(&self, block: &StructuredStatement) -> Option<SemanticStatement> {
        let StructuredStatement::Block { statements, .. } = block else {
            return None;
        };
        if statements.is_empty() {
            return None;
        }
        let last = &statements[statements.len() - 1];
        let StructuredStatement::Semantic {
            statement: last_sem,
            ..
        } = last
        else {
            return None;
        };
        if !matches!(last_sem.kind, SemanticStatementKind::Assign { .. }) {
            return None;
        }
        for statement in statements.iter().take(statements.len() - 1) {
            let StructuredStatement::Semantic { statement: sem, .. } = statement else {
                return None;
            };
            let SemanticStatementKind::Assign { target, value } = &sem.kind else {
                return None;
            };
            let SemanticExpressionKind::Local { id, .. } = &target.kind else {
                return None;
            };
            if self.occurrences.get(id).copied().unwrap_or(0) != 1
                || !NullCoalesceAssignPass::is_pure(value)
            {
                return None;
            }
        }
        Some(last_sem.clone())
    }

    /// castclass 的判空：`if (x != null) y = (T)x; else y = null;`——收成 `y = (T)x;`。
    fn cast_of_tested(
        conditional: &StructuredStatement,
        then_assign: &SemanticStatement,
        else_assign: &SemanticStatement,
        target: &Arc<SemanticExpression>,
        tested: &Arc<SemanticExpression>,
        null_is_true: bool,
        resolved: &dyn Fn(&Arc<SemanticExpression>) -> Arc<SemanticExpression>,
    ) -> Option<StructuredStatement> {
        let StructuredStatement::If {
            condition,
            evidence: if_evidence,
            ..
        } = conditional
        else {
            return None;
        };
        let (_, then_value) = assign_parts(then_assign);
        let (_, else_value) = assign_parts(else_assign);
        let (converted, fallback) = if null_is_true {
            (else_value, then_value)
        } else {
            (then_value, else_value)
        };
        if !matches!(condition.kind, SemanticExpressionKind::Binary { .. }) {
            return None;
        }
        if NullCoalesceAssignPass::is_null(fallback) == false {
            return None;
        }
        if !NullCoalesceAssignPass::is_pure_reference(tested) {
            return None;
        }
        let converted_resolved = resolved(converted);
        let arm_matches = if let SemanticExpressionKind::Unary {
            operator, operand, ..
        } = &converted_resolved.kind
            && matches!(operator.as_ref(), "cast" | "as")
            && matches!(
                converted_resolved.ty,
                TypeConstraint::ManagedReference { .. }
            ) {
            StructuredEquality::same(Some(&resolved(operand)), Some(&resolved(tested)))
        } else {
            !matches!(target.kind, SemanticExpressionKind::Local { .. })
                && StructuredEquality::same(Some(&resolved(converted)), Some(&resolved(tested)))
        };
        if !arm_matches {
            return None;
        }
        let evidence = if_evidence
            .union(&then_assign.evidence)
            .union(&else_assign.evidence);
        Some(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: target.clone(),
                    value: converted.clone(),
                },
                evidence: evidence.clone(),
            },
            evidence,
        })
    }

    fn coalesce(
        conditional: &StructuredStatement,
        then_assign: &SemanticStatement,
        else_assign: &SemanticStatement,
        target: &Arc<SemanticExpression>,
        tested: &Arc<SemanticExpression>,
        null_is_true: bool,
        not_null: &NotNullTest,
    ) -> Option<StructuredStatement> {
        if !matches!(tested.ty, TypeConstraint::ManagedReference { .. })
            || !NullCoalesceAssignPass::is_pure_reference(tested)
        {
            return None;
        }
        let StructuredStatement::If {
            condition,
            evidence: if_evidence,
            ..
        } = conditional
        else {
            return None;
        };
        let (_, then_value) = assign_parts(then_assign);
        let (_, else_value) = assign_parts(else_assign);
        // `!= null`：then 臂抄 x；`== null`：else 臂抄 x。
        let (same, fallback) = if null_is_true {
            (else_value, then_value)
        } else {
            (then_value, else_value)
        };
        if !StructuredEquality::same(Some(same), Some(tested)) {
            return None;
        }
        let evidence = if_evidence
            .union(&then_assign.evidence)
            .union(&else_assign.evidence);
        let result_type = if matches!(target.ty, TypeConstraint::ManagedReference { .. }) {
            target.ty.clone()
        } else {
            tested.ty.clone()
        };
        let mut new_target = (**target).clone();
        new_target.ty = result_type.clone();
        let new_target = Arc::new(new_target);
        // 另一臂写 null：`x ?? null` 就是 x。只认裸引用比较。
        if NullCoalesceAssignPass::is_null(fallback)
            && matches!(condition.kind, SemanticExpressionKind::Binary { .. })
        {
            return Some(StructuredStatement::Semantic {
                statement: SemanticStatement {
                    kind: SemanticStatementKind::Assign {
                        target: new_target,
                        value: tested.clone(),
                    },
                    evidence: evidence.clone(),
                },
                evidence,
            });
        }
        let select = Arc::new(SemanticExpression::new(
            SemanticExpressionKind::RuntimeIntrinsic { operation: None,
                name: Arc::from("ssa.select"),
                arguments: Arc::from(vec![
                    (*not_null.build(&evidence)).clone(),
                    (**tested).clone(),
                    (**fallback).clone(),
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
            result_type,
            evidence.clone(),
        ));
        Some(StructuredStatement::Semantic {
            statement: SemanticStatement {
                kind: SemanticStatementKind::Assign {
                    target: new_target,
                    value: select,
                },
                evidence: evidence.clone(),
            },
            evidence,
        })
    }

    /// 判空的两种写法：裸引用比较与重载运算符（见 C# 注释）。
    fn try_null_test(
        condition: &Arc<SemanticExpression>,
    ) -> Option<(Arc<SemanticExpression>, bool, NotNullTest)> {
        match &condition.kind {
            SemanticExpressionKind::Binary {
                operator,
                left,
                right,
            } if matches!(operator.as_ref(), "==" | "!=") => {
                let tested = if NullCoalesceAssignPass::is_null(right) {
                    left.clone()
                } else if NullCoalesceAssignPass::is_null(left) {
                    right.clone()
                } else {
                    return None;
                };
                let null_is_true = operator.as_ref() == "==";
                Some((tested.clone(), null_is_true, NotNullTest::Binary { tested }))
            }
            SemanticExpressionKind::Call {
                method,
                display_name,
                arguments,
                ..
            } if arguments.len() == 2
                && matches!(
                    method
                        .as_ref()
                        .map(|key| key.name.as_ref())
                        .unwrap_or(display_name.as_ref()),
                    "op_Equality" | "op_Inequality"
                ) =>
            {
                let (left, right) = (
                    &Arc::new(arguments[0].clone()),
                    &Arc::new(arguments[1].clone()),
                );
                let tested = if NullCoalesceAssignPass::is_null(right) {
                    left.clone()
                } else if NullCoalesceAssignPass::is_null(left) {
                    right.clone()
                } else {
                    return None;
                };
                let method_name = method
                    .as_ref()
                    .map(|key| key.name.as_ref())
                    .unwrap_or(display_name.as_ref())
                    .to_string();
                let null_is_true = method_name == "op_Equality";
                let null_constant = Arc::new(SemanticExpression::new(
                    SemanticExpressionKind::Constant {
                        value: ConstValue::Null,
                        written_to_register: false,
                    },
                    tested.ty.clone(),
                    condition.evidence.clone(),
                ));
                let inequality = method.as_ref().map(|key| {
                    let mut renamed = key.clone();
                    renamed.name = Arc::from("op_Inequality");
                    renamed.token = None;
                    renamed
                });
                let new_display: Arc<str> =
                    Arc::from(display_name.replace("op_Equality", "op_Inequality"));
                Some((
                    tested.clone(),
                    null_is_true,
                    NotNullTest::Call {
                        original: condition.clone(),
                        method: inequality,
                        display_name: new_display,
                        tested,
                        null_constant,
                    },
                ))
            }
            _ => None,
        }
    }
}

fn assign_parts(
    statement: &SemanticStatement,
) -> (&Arc<SemanticExpression>, &Arc<SemanticExpression>) {
    let SemanticStatementKind::Assign { target, value } = &statement.kind else {
        unreachable!("arm_assign 保证 Assign")
    };
    (target, value)
}

impl IStructuredResugaringPass for NullCoalesceAssignPass {
    fn rewrite(
        &self,
        body: Box<StructuredStatement>,
        context: &StructuredResugaringContext,
    ) -> Box<StructuredStatement> {
        let _ = context;
        Self::rewrite_core(body, context)
    }
}
